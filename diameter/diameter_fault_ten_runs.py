"""Ten independent 3150-hour validation blocks of one frozen final detector."""
import argparse,json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import diameter_fault_final as J
E,F,R,V,D,Old=J.E,J.F,J.R,J.V,J.D,J.Old
FAMILIES,REPEATS,PRIMARY,CLASSES,HOURS=J.FAMILIES,J.REPEATS,J.PRIMARY,J.CLASSES,J.HOURS
TRIALS=tuple(range(1,11))
N_JOBS=J.N_JOBS
N_TEST=J.N_TEST
N_VIEWS=J.N_VIEWS
ORIGINAL_SEEDS={J.seed("test",f,r,i) for f in FAMILIES for r in REPEATS for i in range(len(R.TEST_PHASES))}
previous_seeds=J.previous_seeds
parent=J.parent
RAW=("metrics","families","episodes","confusion","attacks","roles")

def seed(trial,family,rep,index):
    assert trial in TRIALS and rep in REPEATS and 0<=index<len(R.TEST_PHASES)
    return 10000000+100000*trial+1000*FAMILIES.index(family)+10*rep+index

def evaluate_block(profile,model,rep,family,out,trial):
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads((model.parent/"manifest.json").read_text())
    assert V.digest(model)==m["model_sha256"] and V.digest(profile)==m["profile_sha256"]
    assert m["primary"]==PRIMARY
    b=joblib.load(model);rows=[];families=[];episodes=[];confusion=[];attacks=[];roles=[];worlds=[]
    forbidden=previous_seeds(m)
    for i,phase in enumerate(R.TEST_PHASES):
        ss=seed(trial,family,rep,i);assert ss not in forbidden and ss not in ORIGINAL_SEEDS
        modes=V.MODES if phase=="test_fast" else ("standard",)
        for mode,frame,events,base,extra in R.views(ss,phase,family,profile,modes):
            y=frame.cause.to_numpy()
            if mode==modes[0]:
                worlds.append(dict(seed=ss,phase=phase,hours=HOURS,episodes=[asdict(x) for x in events]))
            obs=E.observe(frame,base,extra,b,check=(i==0 and mode=="standard"))
            ctx=dict(trial=trial,replicate=rep,test_family=family,condition=phase,sensor=mode,seed=ss)
            normal=y=="normal";role=frame.node_type.astype(str).to_numpy()
            ft=frame.fault_type.to_numpy();at=frame.attack_type.to_numpy()
            for name,z in [(PRIMARY,E.predict(obs,b["final_policies"][PRIMARY]))]:
                q,_,ep,c=V.H.evaluate(frame,z,events,name,rep)
                par=parent(obs,b,name)
                q.update(fault_alert_recall=float(np.mean(z[y=="fault"]!="normal")),
                    baseline_fpr=float(np.mean(par[normal]!="normal")),
                    additional_fpr=float(np.mean((par[normal]=="normal")&(z[normal]!="normal"))),
                    normal_windows=int(normal.sum()),false_alarms=int(np.sum(normal&(z!="normal"))),
                    fault_windows=int(np.sum(y=="fault")),fault_correct=int(np.sum((y=="fault")&(z=="fault"))),
                    mixed_as_fault=float(np.mean(z[y=="mixed"]=="fault")))
                assert abs(q["baseline_fpr"]+q["additional_fpr"]-q["normal_fpr"])<1e-10
                rows.append(dict(**ctx,**q))
                for f in (*V.KNOWN,family):
                    mask=(ft==f)&(y=="fault")
                    assert mask.any()
                    families.append(dict(**ctx,model=name,type=f,windows=int(mask.sum()),
                        correct=float(np.mean(z[mask]=="fault")),detected=float(np.mean(z[mask]!="normal"))))
                for f in sorted(set(at)-{"none"}):
                    mask=(at==f)&(y=="attack")
                    if mask.any():
                        attacks.append(dict(**ctx,model=name,type=f,windows=int(mask.sum()),
                            correct=float(np.mean(z[mask]=="attack")),detected=float(np.mean(z[mask]!="normal"))))
                for rr in np.unique(role):
                    mask=(role==rr)&normal
                    if mask.any():
                        roles.append(dict(**ctx,model=name,role=rr,normal_windows=int(mask.sum()),
                            false_alarms=int(np.sum(mask&(z!="normal"))),normal_fpr=float(np.mean(z[mask]!="normal"))))
                episodes.extend(dict(**ctx,**e) for e in ep)
                for k,truth in enumerate(CLASSES):
                    for j,pred in enumerate(CLASSES):
                        confusion.append(dict(**ctx,model=name,truth=truth,predicted=pred,count=int(c[k,j])))
    for name,q in (("metrics",rows),("families",families),("episodes",episodes),("confusion",confusion),("attacks",attacks),("roles",roles)):
        pd.DataFrame(q).to_csv(out/(name+".csv"),index=False)
    assert len(worlds)==len(R.TEST_PHASES)
    (out/"manifest.json").write_text(json.dumps(dict(model_sha256=m["model_sha256"],profile_sha256=m["profile_sha256"],
        family=family,replicate=rep,trial=trial,worlds=worlds),indent=2))

def evaluate(profile,model,rep,family,out):
    for trial in TRIALS:
        evaluate_block(profile,model,rep,family,out/("trial_%02d"%trial),trial)
        print("BLOCK_COMPLETE",trial,family,rep,flush=True)

def summarize_runs(frame,keys,fields):
    """Exactly ten independently seeded full-size block estimates per cell."""
    assert not frame.duplicated(["trial",*keys]).any()
    assert set(frame.trial)==set(TRIALS)
    if keys:
        assert frame.groupby(keys,dropna=False).trial.nunique().eq(len(TRIALS)).all()
        groups=frame.groupby(keys,dropna=False,sort=True)
    else:
        groups=frame.assign(all="all").groupby("all")
    pieces=[]
    for field in fields:
        q=groups[field].agg(["mean","std","min","max","count"])
        # NaN delays, if no detections, must not be silently treated as zero.
        assert q["count"].eq(len(TRIALS)).all(),field
        q=q.rename(columns={k:field+"_"+k for k in q.columns})
        pieces.append(q)
    result=pd.concat(pieces,axis=1).reset_index()
    return result if keys else result.drop(columns="all")

def build_tables(data,cal):
    m,e,c=data["metrics"],data["episodes"],data["confusion"]
    fields=["fault_recall","fault_alert_recall","attack_recall","mixed_recall","anomaly_recall","macro_f1",
            "fault_as_attack","attack_as_fault","mixed_as_fault","uncertain_rate"]
    by=m.groupby("trial")
    summary=by[fields].mean()
    summary["mean_fpr"]=by.normal_fpr.mean()
    summary["max_fpr"]=by.normal_fpr.max()
    summary["min_fault_recall"]=by.fault_recall.min()
    summary["baseline_fpr"]=by.baseline_fpr.mean()
    summary["max_baseline_fpr"]=by.baseline_fpr.max()
    summary["additional_fpr"]=by.additional_fpr.mean()
    summary["views_ge_1pct"]=by.normal_fpr.apply(lambda x:int((x>=.01).sum()))
    summary["views_lt_1pct_fraction"]=1-summary.views_ge_1pct/N_VIEWS
    worst=m.groupby(["trial","test_family","replicate"]).normal_fpr.max().rename("max_fpr").reset_index()
    summary["jobs_ge_1pct"]=worst.groupby("trial").max_fpr.apply(lambda x:int((x>=.01).sum()))
    summary["jobs_lt_1pct_fraction"]=1-summary.jobs_ge_1pct/N_JOBS
    # Standard views count each physical realization once.
    standard=m[m.sensor.eq("standard")]
    summary["unique_normal_windows"]=standard.groupby("trial").normal_windows.sum()
    summary["unique_fault_windows"]=standard.groupby("trial").fault_windows.sum()
    summary["false_alarms_standard"]=standard.groupby("trial").false_alarms.sum()
    summary["pooled_standard_fpr"]=summary.false_alarms_standard/summary.unique_normal_windows
    summary["joint_target"]=((summary.fault_recall>=.90)&(summary.max_fpr<.01)).astype(int)
    summary["all_targets"]=(summary.joint_target.eq(1)&(summary.attack_recall>=.90)&(summary.mixed_recall>=.80)).astype(int)
    summary=summary.reset_index()
    run={"summary":summary}
    run["fault_windows"]=data["families"].groupby(["trial","type"])[["correct","detected"]].mean().reset_index()
    run["attack_windows"]=data["attacks"].groupby(["trial","type"])[["correct","detected"]].mean().reset_index()
    run["fault_episodes"]=e[e.cause.eq("fault")].groupby(["trial","fault"])[["correct","detected"]].mean().reset_index()
    for name in ("fault_windows","fault_episodes"):
        run[name+"_macro"]=run[name].groupby("trial")[["correct","detected"]].mean().reset_index()
    cond=m.groupby(["trial","condition","sensor"])
    run["conditions"]=cond[fields+["normal_fpr"]].mean().join(cond.normal_fpr.max().rename("max_fpr")).reset_index()
    run["scenario_groups"]=m.groupby(["trial","test_family"])[fields+["normal_fpr"]].mean().reset_index()
    rg=data["roles"].groupby(["trial","role"])
    run["role_fpr"]=rg.agg(mean_fpr=("normal_fpr","mean"),max_fpr=("normal_fpr","max"),false_alarms=("false_alarms","sum"),normal_windows=("normal_windows","sum")).reset_index()
    cm=c[c.sensor.eq("standard")].groupby(["trial","truth","predicted"])["count"].sum().rename("count").reset_index()
    cm=cm[cm.truth.ne("uncertain")].copy()
    cm["row_fraction"]=cm["count"]/cm.groupby(["trial","truth"])["count"].transform("sum")
    assert np.isfinite(cm.row_fraction).all()
    run["confusion_standard"]=cm
    summary["unique_node_windows"]=cm.groupby("trial")["count"].sum().reindex(summary.trial).to_numpy()
    es=e.groupby(["trial","cause"]).agg(detected=("detected","mean"),correct=("correct","mean"),episodes=("episode","size")).reset_index()
    run["episode_summary"]=es
    # Latencies use only detected episodes from standard observations.
    delay=e[e.sensor.eq("standard") & e.detected.eq(True) & e.delay_s.notna()]
    run["episode_delay"]=delay.groupby(["trial","cause"]).delay_s.agg(median_delay_s="median",p95_delay_s=lambda x:x.quantile(.95),detected_count="size").reset_index()
    run["fpr_distribution"]=worst.groupby("trial").max_fpr.agg(median="median",p95=lambda x:x.quantile(.95),p99=lambda x:x.quantile(.99),maximum="max").reset_index()
    # Full empirical CDFs on the same predetermined grid. Independent unit is a trial.
    grid=np.linspace(0,max(.02,float(worst.max_fpr.max())*1.02),201)
    run["fpr_cdf"]=pd.DataFrame([dict(trial=t,fpr=x,probability=float(np.mean(worst.loc[worst.trial.eq(t),"max_fpr"]<=x))) for t in TRIALS for x in grid])
    keys={"summary":[],"fault_windows":["type"],"fault_episodes":["fault"],"fault_windows_macro":[],"fault_episodes_macro":[],
          "attack_windows":["type"],"conditions":["condition","sensor"],"scenario_groups":["test_family"],"role_fpr":["role"],
          "confusion_standard":["truth","predicted"],"episode_summary":["cause"],"episode_delay":["cause"],"fpr_distribution":[],"fpr_cdf":["fpr"]}
    tables={n:summarize_runs(q,keys[n],[k for k in q.columns if k not in ["trial",*keys[n]]]) for n,q in run.items()}
    tables["worst"]=worst
    tables["exceedances"]=m[m.normal_fpr.ge(.01)][["trial","test_family","replicate","condition","sensor","seed","normal_fpr","baseline_fpr","additional_fpr","false_alarms","normal_windows"]]
    tables["calibration_fixed"]=cal[cal.model.eq(PRIMARY)].drop(columns="model")
    return run,tables

def summarize(root,trained,out):
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads((trained/"manifest.json").read_text())
    assert m["primary"]==PRIMARY
    assert V.digest(trained/"model.joblib")==m["model_sha256"] and V.digest(trained/"calibration_profile.json")==m["profile_sha256"]
    paths=sorted(root.glob("*/trial_*/manifest.json"));assert len(paths)==len(TRIALS)*N_JOBS,len(paths)
    manifests=[json.loads(p.read_text()) for p in paths]
    assert {(q["trial"],q["family"],q["replicate"]) for q in manifests}=={(t,f,r) for t in TRIALS for f in FAMILIES for r in REPEATS}
    assert {q["model_sha256"] for q in manifests}=={m["model_sha256"]}
    assert {q["profile_sha256"] for q in manifests}=={m["profile_sha256"]}
    seeds=[w["seed"] for q in manifests for w in q["worlds"]]
    assert len(seeds)==len(set(seeds))==len(TRIALS)*N_TEST
    assert not set(seeds)&(previous_seeds(m)|ORIGINAL_SEEDS)
    for t in TRIALS:
        assert sum(w["hours"] for q in manifests if q["trial"]==t for w in q["worlds"])==3150
    data={name:pd.concat([pd.read_csv(p.parent/(name+".csv")) for p in paths],ignore_index=True) for name in RAW}
    q=data["metrics"]
    assert len(q)==len(TRIALS)*N_VIEWS and set(q.model)=={PRIMARY}
    assert not q.duplicated(["trial","test_family","replicate","condition","sensor"]).any()
    assert q.groupby("trial").size().eq(N_VIEWS).all()
    assert np.allclose(q.normal_fpr,q.false_alarms/q.normal_windows)
    assert np.allclose(q.fault_recall,q.fault_correct/q.fault_windows)
    assert len(data["confusion"])==len(q)*len(CLASSES)**2
    for name,frame in data.items():
        assert set(frame.model)=={PRIMARY} and set(frame.trial)==set(TRIALS)
    run,tables=build_tables(data,pd.read_csv(trained/"calibration.csv"))
    raw=out/"raw";raw.mkdir(exist_ok=True)
    for n,frame in data.items():frame.drop(columns="model").to_csv(raw/(n+".csv.gz"),index=False,compression="gzip")
    for n,frame in run.items():frame.to_csv(out/("runs_"+n+".csv"),index=False,encoding="utf-8-sig")
    for n,frame in tables.items():frame.to_csv(out/(n+".csv"),index=False,encoding="utf-8-sig")
    # Keep the actual fixed policy and hashes, not the historical comparison arms.
    protocol=dict(trials=len(TRIALS),worlds_per_trial=N_TEST,test_hours_per_trial=3150,
        total_test_worlds=len(seeds),total_test_hours=len(seeds)*HOURS,views_per_trial=N_VIEWS,
        total_views=len(TRIALS)*N_VIEWS,jobs_per_trial=N_JOBS,unique_seeds=len(seeds),
        model_sha256=m["model_sha256"],profile_sha256=m["profile_sha256"],fixed_policy=m["policies"][PRIMARY],
        known_families=list(V.KNOWN)+list(FAMILIES),seed_formula="10000000+100000*trial+1000*family_index+10*replicate+phase_index",
        statistics="One metric per 3150-hour trial; arithmetic mean and sample SD (ddof=1), n=10. Not a confidence interval.",
        limits="Fixed trained model and calibration; not ten independently retrained models. Known families only; no real testbed. Sensor views within a world dependent.")
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2))
    (raw/"test_manifests.json").write_text(json.dumps(manifests,separators=(",",":")))
    print("TEN_RUN_PROTOCOL",json.dumps({k:v for k,v in protocol.items() if k!="fixed_policy"}),flush=True)
    print("TEN_RUN_SUMMARY\n",run["summary"].to_string(index=False),flush=True)
    for n in ("summary","fault_windows","fault_episodes","attack_windows","conditions","episode_delay"):
        print("TEN_RUN_"+n.upper()+"_STATS\n",tables[n].to_string(index=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("test","summarize"))
    p.add_argument("--profile",type=Path);p.add_argument("--model",type=Path)
    p.add_argument("--replicate",type=int,choices=REPEATS);p.add_argument("--family",choices=FAMILIES)
    p.add_argument("--root",type=Path);p.add_argument("--trained",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.stage=="test":evaluate(a.profile,a.model,a.replicate,a.family,a.out)
    else:summarize(a.root,a.trained,a.out)
