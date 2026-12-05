"""V19: replace report cache stall with partial Diameter interface unavailability.
Offline defensive simulator evaluation. Unknown mechanism detection is
distinct from correctly attributing it to a technical fault.
"""
import argparse,json,hashlib
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import diameter_fault_diagnosis_v13 as Q
import diameter_fault_diagnosis_v16 as Old
import diameter_fault_diagnosis_v17 as Prior
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score,confusion_matrix
P,V,T,J,B,R,G=Q.P,Q.V,Q.T,Q.J,Q.B,Q.R,Q.G
RUNS=range(1,6)
NEW_FAULT="partial_interface_outage"
FAULTS=tuple(NEW_FAULT if f=="report_cache_stall" else f for f in P.FAULTS)
ATTACKS,CLASSES,OUTPUTS=P.ATTACKS,P.CLASSES,P.OUTPUTS
TRAIN=B.TRAIN
CAL=B.CAL
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
MODES=("standard","weak","off","mid","transition")
CONDS=("nominal","intermittent","fast","fast_weak","fast_mid","fast_off","fast_transition")
NAMES=Prior.NAMES+("Nonexclusive evidence",)
BUDGET=R.RESERVE

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 200100+100*min(PHASES.index(phase),len(TRAIN)+len(CAL))+run

def schedule(config):
    """Reuse the non-overlapping episode allocation, not the cache mechanism."""
    events,attacks,normals=P.schedule(config)
    events=[replace(e,fault=NEW_FAULT) if e.fault=="report_cache_stall" else e for e in events]
    assert set(e.fault for e in events if e.fault!="none")==set(FAULTS)
    return events,attacks,normals

def outage_active(mode,elapsed):
    """Partial service availability with deterministic recovery cycles.
    The fast mode is held out from TRAIN and CAL.
    """
    assert elapsed>=0
    if mode=="nominal":return True
    if mode=="intermittent":return elapsed%20<12
    if mode=="fast":return elapsed%5<3
    raise ValueError(mode)

def attenuate_interface(node,override_params,strength):
    """Abstract local service unavailability before traffic generation.
    Suppress the dominant configured interface, preserve other interface
    expected rates and existing scenario composition overrides. No
    control-report or link loss is injected by this mechanism.
    """
    assert .0<=strength<=1.
    params=dict(override_params or {})
    configured=dict(node.interface_dist)
    target=sorted(configured,key=lambda k:(-configured[k],k))[0]
    offered=dict(configured);offered.update(params.get("iface_dist",{}))
    initial=sum(offered.values())
    assert initial>0 and offered[target]>0
    # 25–90% unavailable share at severity 0–1.
    offered[target]*=1-(.25+.65*strength)
    remaining=sum(offered.values())/initial
    params["base_rate_mult"]=params.get("base_rate_mult",1.)*remaining
    params["iface_dist"]=offered
    return params

class InterfaceTraffic(P.FaultTraffic):
    def __init__(self,topo,config,owner,mode):
        super().__init__(topo,config,owner)
        self.mode=mode
    def generate_node_traffic(self,node,interval_idx,override_params=None):
        f=self.owner.active_faults.get(node.node_id)
        if f is not None and f.fault==NEW_FAULT and outage_active(self.mode,interval_idx-f.start):
            override_params=attenuate_interface(node,override_params,f.strength)
        return super().generate_node_traffic(node,interval_idx,override_params)

def omit_family(events,held):
    """Remove fault mechanism before simulator construction.
    Keep the attack component of mixed events, preserving its schedule.
    """
    assert held in FAULTS
    return [replace(e,fault="none") if e.fault==held else e
            for e in events if not(e.fault==held and e.attack=="none")]

def world(run,phase,profile,held):
    config=P.S.SimulationConfig(seed=seed_for(run,phase),duration_hours=P.HOURS)
    P.S.apply_external_calibration(config,str(profile))
    events,attacks,normals=schedule(config)
    if phase not in TEST:events=omit_family(events,held)
    sim=R.MultiTapSimulator(config,events,attacks,normals)
    mode=Q.condition(phase)
    sim.traffic_gen=InterfaceTraffic(sim.topology,config,sim,mode)
    # Cache stalls no longer exist; keep one report-generation engine in every view.
    sim.cu_engine=G.AuditedConstant(sim.topology,config,sim)
    sim.run()
    d=sim.to_dataframe().sort_values(["node_id","interval"]).reset_index(drop=True)
    P.validate_compromise_state(d)
    d["fault_type"]="none";d["episode_id"]=-1
    for e in events:
        m=d.node_id.eq(e.node)&d.interval.ge(e.start)&d.interval.lt(e.stop)
        assert int(m.sum())==e.stop-e.start
        assert d.loc[m,"episode_id"].eq(-1).all()
        assert d.loc[m,"attack_type"].eq(e.attack).all()
        d.loc[m,"fault_type"]=e.fault;d.loc[m,"episode_id"]=e.eid
    a=d.attack_type.ne("none");f=d.fault_type.ne("none")
    d["cause"]=np.where(a&f,"mixed",np.where(a,"attack",np.where(f,"fault","normal")))
    assert (d.episode_id.ge(0)==d.cause.ne("normal")).all()
    assert set(d.cause)==set(P.CLASSES)
    assert set(d.loc[f,"fault_type"])==set(FAULTS)-(set() if phase in TEST else {held})
    print("WORLD",run,held,phase,config.seed,len(d),d.cause.value_counts().to_dict(),flush=True)
    return d,events

DIAG=("standard","weak","off")

def views(d,modes):
    x=pd.concat([V.extract(d),T.dynamics(d)],axis=1)
    keep=d.interval.ge(P.WARMUP)
    for t in modes:yield t,R.view(d,x,t).loc[keep].reset_index(drop=True)

def evidence(d,mode):
    """No-generation fraction in trailing valid paired observations.
    Require at least 8 pairs in 20 or 24 in 60 windows. No missing
    report/monitor observation is interpreted as missing generation.
    """
    assert mode in DIAG
    observed=(d.diag_event if mode=="standard" else d.diag_weak_event if mode=="weak"
              else pd.Series(np.nan,index=d.index)).astype(float)
    pair=observed.notna()&d.cu_delivered.eq(1)&d.integrity_check.eq(1)
    segment=(d.node_id.ne(d.node_id.shift())|d.interval.ne(d.interval.shift()+1)).cumsum()
    misses=(1-observed).where(pair,0.)
    out=[]
    for w,minimum in ((20,8),(60,24)):
        count=pair.astype(float).groupby(segment,sort=False).transform(lambda z:z.rolling(w,min_periods=1).sum())
        m=misses.groupby(segment,sort=False).transform(lambda z:z.rolling(w,min_periods=1).sum())
        out.append((m/count.clip(lower=1)).where((count>=minimum)&pair,-1.).to_numpy())
    return np.maximum(*out)

def strict_threshold(values,allowed):
    """For strict > threshold; ties conservative, score -1 unavailable."""
    v=np.asarray(values,float)
    if not np.isfinite(v).all() or allowed<0:raise ValueError("invalid calibration")
    if len(v)<=allowed:return 0.
    return float(max(0.,np.sort(v)[len(v)-allowed-1]))

# Tap-only attack head: no CU reports, CU/tap residuals, simulator
# state, scenario labels at inference, or report-generation evidence.
TAP_COLS=("tap_total","tap_io","tap_sample_count",
          "tap_share_s6a","tap_share_gx","tap_share_rx","tap_share_s13","tap_share_other",
          "tap_z_total","tap_z_io","tap_mean_total_5","tap_mean_total_20",
          "tap_mean_io_5","tap_mean_io_20")
MIXED_BUDGET=.01

def fit_tap(train,seed):
    xx=[];yy=[]
    for d,z in train:
        keep=z.tap_available.eq(1)
        if not keep.any():continue
        xx.append(z.loc[keep,list(TAP_COLS)])
        yy.append(d.loc[keep,"cause"].isin(("attack","mixed")).to_numpy())
    x=pd.concat(xx,ignore_index=True);y=np.concatenate(yy)
    assert y.any() and (~y).any()
    m=HistGradientBoostingClassifier(max_iter=100,learning_rate=.07,max_leaf_nodes=15,min_samples_leaf=35,
          l2_regularization=7,early_stopping=False,random_state=seed)
    m.fit(x,y.astype(int),sample_weight=compute_sample_weight("balanced",y))
    return m

def tap_score(m,z):
    out=np.full(len(z),-1.)
    keep=z.tap_available.eq(1).to_numpy()
    if keep.any():out[keep]=m.predict_proba(z.loc[keep,list(TAP_COLS)])[:,1]
    return out

def candidates(result):
    # All additional fault-only assignments of V17 are disputed by V18,
    # including the ones originating from an uncertain alarm.
    return (result[Prior.NAMES[3]]=="fault")&(result[Prior.NAMES[2]]!="fault")

def calibrate(items):
    policy=Prior.calibrate([(p,s,y) for p,s,a,y in items])
    th=.8
    for p,s,a,y in items:
        result=Prior.decide(p,s,policy)
        change=candidates(result)
        for truth in ("normal","attack","fault"):
            group=y==truth
            allowed=int(np.floor(MIXED_BUDGET*group.sum()))
            th=max(th,strict_threshold(a[change&group],allowed))
    policy["tap_mixed"]=th
    return policy

def decide(p,s,a,policy):
    result=Prior.decide(p,s,policy)
    change=candidates(result)
    parent=result[Prior.NAMES[2]]
    pred=parent.copy()
    # Strong independent traffic attack evidence and generation-fault
    # evidence may support mixed. Otherwise abstain rather than rule out
    # attack. Explicit pending hypotheses are stored separately.
    pred[change]="uncertain"
    pred[change&(a>policy["tap_mixed"])]="mixed"
    result[NAMES[4]]=pred
    pending=change&(pred=="uncertain")
    np.testing.assert_array_equal(pred=="normal",parent=="normal")
    np.testing.assert_array_equal(pred=="fault",parent=="fault")
    assert np.all(pred[parent=="mixed"]=="mixed")
    assert np.all(~pending|(pred=="uncertain"))
    return result,pending

def hypothesis_flags(pred,pending):
    """Confirmed labels remain distinct from unresolved hypotheses.
    A generic uncertain label makes no positive cause assertion."""
    attack_confirmed=np.isin(pred,("attack","mixed"))
    fault_confirmed=np.isin(pred,("fault","mixed"))
    return attack_confirmed|pending,fault_confirmed|pending

def evaluate(d,pred,events,model,run):
    """Same original metrics, with V19 fault-family list."""
    y=d.cause.to_numpy();alert=pred!="normal";truth=y!="normal";accepted=alert&(pred!="uncertain")
    metrics=dict(run=run,model=model,normal_fpr=float(alert[~truth].mean()),
        anomaly_recall=float(alert[truth].mean()),macro_f1=f1_score(y,pred,labels=list(CLASSES),average="macro",zero_division=0),
        accepted_precision=float(np.mean(y[accepted]==pred[accepted])) if accepted.any() else np.nan,
        uncertain_rate=float(np.mean(pred[truth]=="uncertain")),
        fault_as_attack=float(np.mean(pred[y=="fault"]=="attack")),
        attack_as_fault=float(np.mean(pred[y=="attack"]=="fault")),
        fault_recall=float(np.mean(pred[y=="fault"]=="fault")),
        attack_recall=float(np.mean(pred[y=="attack"]=="attack")),
        mixed_recall=float(np.mean(pred[y=="mixed"]=="mixed")))
    per=[]
    for typ in CLASSES[1:]:
        keep=y==typ
        per.append(dict(run=run,model=model,family="cause",type=typ,windows=int(keep.sum()),
            detected=float(alert[keep].mean()),correct=float(np.mean(pred[keep]==typ)),uncertain=float(np.mean(pred[keep]=="uncertain"))))
    for label,values in (("attack_type",[a.value for a in ATTACKS]),("fault_type",FAULTS)):
        for t in values:
            keep=d[label].eq(t).to_numpy()
            expected=y[keep]
            per.append(dict(run=run,model=model,family=label,type=t,windows=int(keep.sum()),
                detected=float(alert[keep].mean()),correct=float(np.mean(pred[keep]==expected)),uncertain=float(np.mean(pred[keep]=="uncertain"))))
    ep=[]
    for e in events:
        keep=d.episode_id.eq(e.eid).to_numpy()
        q=pred[keep];kind=y[keep][0]
        any3=pd.Series(q!="normal").rolling(3,min_periods=3).sum().eq(3).to_numpy()
        typed3=pd.Series(q==kind).rolling(3,min_periods=3).sum().eq(3).to_numpy()
        idx=np.flatnonzero(any3);idt=np.flatnonzero(typed3)
        ep.append(dict(run=run,model=model,episode=e.eid,cause=kind,attack=e.attack,fault=e.fault,
            windows=len(q),detected=bool(len(idx)),correct=bool(len(idt)),
            delay_s=float(idx[0]*15) if len(idx) else np.nan))
    return metrics,per,ep,confusion_matrix(y,pred,labels=list(OUTPUTS))


def experiment(run,held,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    manifest=[];train=[]
    def record(phase,e):
        manifest.append(dict(phase=phase,seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
    for phase in TRAIN:
        d,e=world(run,phase,profile,held);record(phase,e)
        dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        for t,z in views(d,MODES[:3]):train.append((dd,z))
    cols=list(train[0][1].columns)
    models=V.fit_dual(train,cols,run)
    tap=fit_tap(train,run)
    del train
    def score(z):return V.score_dual(models,z,cols)
    cal=[];domains=[]
    for phase in CAL:
        d,e=world(run,phase,profile,held);record(phase,e)
        dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        ev={a:evidence(d,a)[d.interval.ge(P.WARMUP).to_numpy()] for a in DIAG}
        for t,z in views(d,MODES):
            p=score(z);traffic=tap_score(tap,z)
            for a,s in ev.items():
                cal.append((p,s,traffic,dd.cause.to_numpy()));domains.append((phase,t,a))
    policy=calibrate(cal)
    calibration=[]
    for (p,s,traffic,y),(phase,t,a) in zip(cal,domains):
        result,pending=decide(p,s,traffic,policy)
        for n,pred in result.items():
            fpr=float(np.mean(pred[y=="normal"]!="normal"))
            assert fpr<=BUDGET+1e-12
            base_pred=V.dual_decide(p,policy["base"])
            if n==NAMES[2]:
                attack=y=="attack"
                assert np.mean((pred[attack]=="fault")&(base_pred[attack]!="fault"))<=.01+1e-12
            parent=result[NAMES[2]]
            extra={}
            for truth in ("attack","mixed"):
                group=y==truth
                extra[truth]=float(np.mean((pred[group]=="fault")&(parent[group]!="fault")))
                if n==NAMES[3]:assert extra[truth]<=2*Prior.CHANGE_BUDGET+1e-12
                if n==NAMES[4]:assert extra[truth]==0.
            add_mixed={}
            for truth in ("normal","attack","fault"):
                group=y==truth
                add_mixed[truth]=float(np.mean((pred[group]=="mixed")&(parent[group]!="mixed")))
                if n==NAMES[4]:assert add_mixed[truth]<=MIXED_BUDGET+1e-12
            calibration.append(dict(run=run,held=held,model=n,phase=phase,sensor=t,diagnostic=a,fpr=fpr,
                                    added_attack_as_fault=extra["attack"],added_mixed_as_fault=extra["mixed"],
                                    added_normal_as_mixed=add_mixed["normal"],added_attack_as_mixed=add_mixed["attack"],added_fault_as_mixed=add_mixed["fault"]))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(policy,indent=2))
    joblib.dump(dict(models=models,tap=tap,tap_cols=TAP_COLS,cols=cols,policy=policy,held=held),out/"model.joblib",compress=2)
    del cal
    rows=[];episodes=[];cm=[];reference=None
    for phase in TEST:
        d,e=world(run,phase,profile,held);record(phase,e)
        dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        identity=dd[["node_id","interval","node_type","cause","attack_type","fault_type","episode_id"]]
        if reference is None:reference=(identity.copy(),e)
        else:pd.testing.assert_frame_equal(reference[0],identity);assert reference[1]==e
        y=dd.cause.to_numpy();unknown=dd.fault_type.eq(held).to_numpy()
        pure=unknown&(y=="fault");mixed=unknown&(y=="mixed")
        known=(y!="normal")&~unknown
        assert pure.any() and mixed.any() and known.any()
        ev={a:evidence(d,a)[d.interval.ge(P.WARMUP).to_numpy()] for a in DIAG}
        for t,z in views(d,MODES if phase=="test_fast" else ("standard",)):
            p=score(z);traffic=tap_score(tap,z)
            modes=("standard","weak","off") if phase=="test_fast" and t=="off" else ("standard","weak") if phase=="test_fast" and t=="transition" else ("standard",)
            for a in modes:
                cond=Q.condition(phase) if t=="standard" else "fast_"+t
                if a!="standard":cond+="_diag_"+a
                result,pending=decide(p,ev[a],traffic,policy)
                if a=="off":
                    for pred in result.values():np.testing.assert_array_equal(pred,result[NAMES[0]])
                    assert not pending.any()
                for n,pred in result.items():
                    unresolved=pending if n==NAMES[4] else np.zeros(len(pred),dtype=bool)
                    ah,fh=hypothesis_flags(pred,unresolved)
                    m,_,ep,c=evaluate(dd,pred,e,n,run)
                    m.update(J.operational(dd,pred));B.episode_conflict(dd,pred,ep)
                    m.update(held=held,condition=cond,known_recall=float(np.mean(pred[known]!="normal")),
                        unknown_recall=float(np.mean(pred[unknown]!="normal")),
                        unknown_pure_recall=float(np.mean(pred[pure]!="normal")),
                        unknown_mixed_recall=float(np.mean(pred[mixed]!="normal")),
                        unknown_pure_fault_recall=float(np.mean(pred[pure]=="fault")),
                        unknown_mixed_correct=float(np.mean(pred[mixed]=="mixed")),
                        unknown_pure_as_attack=float(np.mean(pred[pure]=="attack")),
                        unknown_uncertain=float(np.mean(pred[unknown]=="uncertain")),
                        unknown_windows=int(unknown.sum()),
                        unknown_pure_fault_hypothesis=float(np.mean(fh[pure])),
                        unknown_mixed_both_hypotheses=float(np.mean((ah&fh)[mixed])),
                        unknown_mixed_attack_retained=float(np.mean(ah[mixed])),
                        pure_fault_attack_hypothesis=float(np.mean(ah[pure])),
                        pending_unknown_pure=float(np.mean(unresolved[pure])),
                        pending_unknown_mixed=float(np.mean(unresolved[mixed])),
                        pending_normal=float(np.mean(unresolved[y=="normal"])),
                        pending_all=float(np.mean(unresolved)),
                        unknown_episode_recall=float(np.mean([q["detected"] for q in ep if q["fault"]==held])),
                        unknown_episode_correct=float(np.mean([q["exclusive_correct"] for q in ep if q["fault"]==held])))
                    rows.append(m)
                    for q in ep:
                        q.update(held=held,condition=cond,unknown=q["fault"]==held)
                    episodes+=ep
                    for i,k in enumerate(P.OUTPUTS):
                        for j,l in enumerate(P.OUTPUTS):cm.append(dict(run=run,held=held,model=n,condition=cond,truth=k,predicted=l,count=int(c[i,j])))
    assert len({m["seed"] for m in manifest})==7
    assert all(e["fault"]!=held for m in manifest if m["phase"] not in TEST for e in m["episodes"])
    (out/"manifest.json").write_text(json.dumps(dict(run=run,held=held,hours=P.HOURS,calibration_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),worlds=manifest),indent=2))
    for n,r in (("metrics",rows),("episodes",episodes),("confusion",cm)):
        pd.DataFrame(r).to_csv(out/(n+".csv"),index=False)
    print("METRICS V19\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--held",choices=FAULTS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.held,q.calibration,q.out)
