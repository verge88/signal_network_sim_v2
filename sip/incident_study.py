"""Paired, simulation-only evaluation of SIP incident classification."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, recall_score
from .train_incidents import CLASSES, FEATURES, TRAIN_SEEDS, simulate
from .sip_sim_v4_claude import (
    AttackScenario, AttackType, AttackerSophistication, FaultScenario, FaultType,
    NormalScenario, NormalEventType, SIPSimulator, SimulationConfig, NodeType, NodeRole, SIPScenarioInjector,
)

OUT = Path("results/sip-study")
TEST = tuple(range(401, 413))
SIP = [c for c in FEATURES if c.startswith(("obs_", "var_obs_"))]
KIE = [c for c in FEATURES if c not in SIP]
GROUPS = {"sip": SIP, "kie": KIE, "full": FEATURES,
          "no_ack": [c for c in FEATURES if c != "cu_ack_closure_mismatch"]}
PAIRS = [("traffic_spike", "signaling_dos"), ("packet_loss", "proxy_compromise"),
         ("maintenance", "service_failure")]


class StudyInjector(SIPScenarioInjector):
    def get_normal_overrides(self, event):
        params = super().get_normal_overrides(event)
        if event.event_type == NormalEventType.TRAFFIC_SPIKE:
            # Include large benign flash crowds in the symptom-overlap challenge.
            params["base_rate_mult"] = 2 + 4 * event.intensity
        return params


class StudySim(SIPSimulator):
    """Fixed additive link delay in ms, with a separate background jitter stream."""
    def _apply_maintenance(self, events):
        super()._apply_maintenance(events)
        self.tick += 1
        for link in self.topology.links.values():
            delta = self.noise.uniform(0, self.jitter)
            link.maintenance_delay_mult += delta / link.propagation_delay_ms

    def _apply_link_fault(self, nid, fault):
        if fault.fault_type != FaultType.LINK_DELAY:
            return super()._apply_link_fault(nid, fault)
        ms, shape = self.profiles[fault.start_interval]
        if shape == "ramp":
            ms *= (self.tick - fault.start_interval + 1) / (fault.end_interval - fault.start_interval)
        for key, link in self.topology.links.items():
            if nid in key:
                link.maintenance_delay_mult += ms / link.propagation_delay_ms


def cohort(seed, block=None, simulator=StudySim):
    rng = np.random.default_rng(seed)
    if block is None:
        block = TEST.index(seed)
    load = [0.7, 1.4][block % 2]
    jitter = [0.3, 3.0][(block // 2) % 2]
    cfg = SimulationConfig(seed=seed, n_proxy=3 + block % 3, n_ua_gw=4 + block % 4)
    attacks, normal, faults, profiles = [], [], [], {}
    sim = simulator(cfg, attacks, normal, faults)
    sim.injector = StudyInjector(sim.rng)
    sim.tick, sim.noise, sim.jitter, sim.profiles = -1, np.random.default_rng(seed+10000), jitter, profiles
    slaves = [n for n in sim.topology.nodes.values() if n.role == NodeRole.SLAVE]
    for node in slaves:
        node.base_rate *= load
    schedule = [(s, int(rng.integers(5, 16)), 0, "step") for s in
                ["signaling_dos", "traffic_spike", "maintenance", "service_failure",
                 "packet_loss", "register_hijack", "register_bruteforce", "spit",
                 "presence_surge", "reroute"] for _ in range(2)]
    schedule += [("link_delay", d, ms, shape) for d in (3, 12) for ms in (0.5, 2, 5, 10, 25, 50)
                 for shape in ("step", "ramp")]
    rng.shuffle(schedule)
    # Persistent compromise is evaluated in a separate final episode.
    schedule.append(("proxy_compromise", int(rng.integers(10, 20)), 0, "step"))
    end = 180
    episodes = []
    for i, (name, duration, ms, shape) in enumerate(schedule):
        start = end + int(rng.integers(3, 9))
        end = start + duration
        eligible = slaves
        if name.startswith("register_"):
            eligible = [n for n in slaves if n.node_type == NodeType.REGISTRAR]
        if name in ("proxy_compromise", "packet_loss"):
            eligible = [n for n in slaves if n.node_type == NodeType.PROXY]
        nid = int(rng.choice([n.node_id for n in eligible]))
        target = [nid]
        if name in {v.value for v in AttackType}:
            label = "attack"
            attacks.append(AttackScenario(AttackType(name), target, start, end,
                           rng.uniform(2, 9), list(AttackerSophistication)[block % 3],
                           rng.uniform(.06, .20)))
        elif name in {v.value for v in FaultType}:
            label = "technical_fault"
            faults.append(FaultScenario(FaultType(name), target, start, end, rng.uniform(.05, .95)))
            profiles[start] = (ms, shape)
        else:
            label = "normal"
            normal.append(NormalScenario(NormalEventType(name), target, start, end, rng.uniform(2, 9)))
        episodes.append(dict(seed=seed, episode=i, node_id=nid, start=start, end=end,
                             scenario=name, label=label, ms=ms, shape=shape, duration=duration,
                             load=load, jitter=jitter))
    sim.n_intervals = end
    sim.run()
    records = sim.to_dataframe()
    cols = ["node_id", "interval", *FEATURES]
    if "probe_rtt_ms" in records:
        cols.append("probe_rtt_ms")
    df = records[cols].copy()
    df["seed"], df["episode"], df["truth"] = seed, -1, "normal"
    for e in episodes:
        mask = (df.node_id == e["node_id"]) & df.interval.between(e["start"], e["end"]-1)
        df.loc[mask, ["episode", "truth"]] = [e["episode"], e["label"]]
    return df, episodes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.concat([simulate(seed) for seed in TRAIN_SEEDS])
    models = {}
    for key, cols in GROUPS.items():
        rf = RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
                                    class_weight="balanced_subsample", random_state=42, n_jobs=2)
        models[key] = rf.fit(train[cols], train.incident)
    intervals, events, recalls, false_alarms = [], [], [], []
    for seed in TEST:
        df, episodes = cohort(seed)
        for key, cols in GROUPS.items():
            df[key] = models[key].predict(df[cols])
            for label, score in zip(CLASSES, recall_score(df.truth, df[key], labels=CLASSES, average=None)):
                recalls.append(dict(seed=seed, model=key, target=label, recall=score))
            comp = df.episode == episodes[-1]["episode"]
            recalls.append(dict(seed=seed, model=key, target="proxy_compromise",
                                recall=(df.loc[comp,key]=="attack").mean()))
        # Alarm starts on second consecutive equal non-normal prediction at a node.
        df = df.sort_values(["node_id", "interval"])
        prev = df.groupby("node_id").full.shift()
        prev2 = df.groupby("node_id").full.shift(2)
        df["alarm"] = (df.full != "normal") & (df.full == prev) & (df.full != prev2)
        normal = df.truth == "normal"
        false_alarms.append((int((df.alarm & normal).sum()), int(normal.sum())))
        for e in episodes:
            g = df[df.episode == e["episode"]]
            correct = g.full.eq(e["label"])
            hits = g.loc[correct & correct.shift(fill_value=False), "interval"]
            e.update(detected=bool(len(hits)), latency_s=int((hits.iloc[0]-e["start"]+1)*20) if len(hits) else None,
                     messages=g.obs_total_messages.mean(), timeout=g.obs_txn_timeout_ratio.mean())
            events.append(e)
        intervals.append(df[["seed","node_id","interval","truth","episode",*GROUPS,"alarm"]])
        print("completed seed",seed,flush=True)
    df = pd.concat(intervals, ignore_index=True)
    ev = pd.DataFrame(events)
    ev.to_csv(OUT/"episodes.csv",index=False)
    df.to_csv(OUT/"predictions.csv.gz",index=False)
    rec = pd.DataFrame(recalls)
    rec.to_csv(OUT/"seed-recall.csv",index=False)
    rng = np.random.default_rng(5151)
    draws = rng.integers(len(TEST),size=(10000,len(TEST)))
    deltas = []
    for target, sub in rec.groupby("target"):
        p = sub.pivot(index="seed",columns="model",values="recall")
        for key in ("sip","kie","no_ack"):
            diff = (p.full-p[key]).to_numpy()
            ci = np.quantile(diff[draws].mean(axis=1), [.025,.975])
            deltas.append([target,key,diff.mean(),*ci])
    def stats(sub):
        lat = sub.latency_s.dropna()
        return dict(total=len(sub), detected=int(sub.detected.sum()),
                    median_s=float(lat.median()) if len(lat) else None,
                    p95_s=float(lat.quantile(.95)) if len(lat) else None)
    delay = ev[ev.scenario=="link_delay"]
    delay.groupby(["ms","duration","shape","load","jitter"]).agg(
        episodes=("detected","size"), detected=("detected","sum"), median_s=("latency_s","median")
    ).to_csv(OUT/"delay-grid.csv")
    pairs = []
    for left,right in PAIRS:
        a,b = ev[ev.scenario==left], ev[ev.scenario==right]
        # Nearest eligible pairs without replacement, within a factor of 1.5 in
        # message volume and 2 percentage points in transaction timeout fraction.
        candidates = []
        for i,x in a.iterrows():
            for j,y in b.iterrows():
                vol = abs(np.log(max(1,x.messages)/max(1,y.messages)))
                gap = abs(x.timeout-y.timeout)
                if vol <= np.log(1.5) and gap <= .02:
                    candidates.append((vol/np.log(1.5)+gap/.02,i,j))
        used = set()
        for dist,i,j in sorted(candidates):
            if i in used or j in used: continue
            used.update([i,j])
            pairs.append(dict(pair=left+"/"+right, a_seed=int(ev.at[i,"seed"]), a_episode=int(ev.at[i,"episode"]),
                              b_seed=int(ev.at[j,"seed"]), b_episode=int(ev.at[j,"episode"]), distance=dist))
    pd.DataFrame(pairs).to_csv(OUT/"matched-pairs.csv",index=False)
    indexed = df.set_index(["seed","episode"]).sort_index()
    pair_results = {}
    for left,right in PAIRS:
        name = left+"/"+right
        selected = [p for p in pairs if p["pair"]==name]
        keys = [(p[side+"_seed"],p[side+"_episode"]) for p in selected for side in ("a","b")]
        rows = indexed.loc[keys] if keys else df.iloc[:0]
        pair_results[name] = dict(pairs=len(selected), matrix=confusion_matrix(rows.truth,rows.full,labels=CLASSES).tolist())
    def ratio_ci(counts):
        totals = np.asarray(counts, dtype=float)[draws].sum(axis=1)
        return np.quantile(totals[:,0] / totals[:,1], [.025,.975]).tolist()

    incident_counts = []
    for seed in TEST:
        group = ev[(ev.seed == seed) & (ev.label != "normal")]
        incident_counts.append((group.detected.sum(), len(group)))
    fa_ci = (np.array(ratio_ci(false_alarms)) * 86400 / 20).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for (duration,shape), group in delay.groupby(["duration","shape"]):
        curve = group.groupby("ms").agg(prob=("detected","mean"), latency=("latency_s","median"))
        label = f"{duration*20}s, {shape}"
        axes[0].plot(curve.index, curve.prob, marker="o", label=label)
        axes[1].plot(curve.index, curve.latency, marker="o", label=label)
    axes[0].set_ylabel("Fraction of episodes detected")
    axes[1].set_ylabel("Median detection time (s), detected only")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Peak added one-way link delay (ms)")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.savefig(OUT/"delay-response.png",dpi=180)
    plt.close(fig)
    fa, exposure = np.sum(false_alarms,axis=0).tolist()
    report = dict(train_seeds=TRAIN_SEEDS,test_seeds=TEST,feature_sets=GROUPS,classes=CLASSES,
        matrices={k:confusion_matrix(df.truth,df[k],labels=CLASSES).tolist() for k in GROUPS},
        paired_recall_deltas=deltas, matched_pairs=pair_results,
        incident_detection_ci=ratio_ci(incident_counts), false_alarm_rate_ci=fa_ci,
        incidents=stats(ev[ev.label!="normal"]),
        by_scenario={k:stats(g) for k,g in ev[ev.label!="normal"].groupby("scenario")},
        delay={str(k):stats(g) for k,g in delay.groupby("ms")},false_alarms=fa,
        normal_node_days=exposure*20/86400, false_alarms_per_node_day=fa/(exposure*20/86400))
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    print("STUDY_RESULT",json.dumps({k:v for k,v in report.items() if k!="feature_sets"}),flush=True)

if __name__ == "__main__":
    main()
