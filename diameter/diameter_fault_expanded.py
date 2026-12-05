"""Expanded frozen-head validation and baseline FPR recalibration.
No new physical mechanisms or head training. CAL and TEST seeds disjoint.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import diameter_fault_fpr as Old
F,R,V=Old.F,Old.R,Old.V
D=V.D
FAMILIES=V.NEW
REPEATS=range(1,11)
PHASES=Old.PHASES
PROFILES={"recal_0065":(.0065,.0025,.0015),"recal_0085":(.0085,.0035,.002)}
NAMES=("v27","balanced","previous_high_recall","robust_008",*PROFILES)
def seed(split,family,rep,index):
    return {"cal":810000,"test":820000}[split]+1000*FAMILIES.index(family)+10*rep+index

def persistence(v,g):
    """Current and at least three of last five margins, same contiguous node."""
    v=np.asarray(v,float);g=np.asarray(g)
    q=np.full((len(v),5),-np.inf);q[:,0]=v
    for lag in range(1,5):
        q[lag:,lag]=np.where(g[lag:]==g[:-lag],v[:-lag],-np.inf)
    return np.minimum(v,np.partition(q,2,axis=1)[:,2])

def observe(frame,base,extra,b,check=False):
    # Direct equivalent of the baseline decision chain: the V26 split
    # gate and structural profile, without computing unused matched arms.
    incumbent=b["incumbent"];original=incumbent["baseline"]
    policy=original["policy"];split=policy["previous"]["previous"]["split"]
    p=D.V.score_dual(original["models"],base,original["cols"])
    signals=D.structural_score(frame,base,original["templates"])
    role=frame.node_type.astype(str).to_numpy()
    tap=D.H.tap_score(original["tap"],base)
    z=D.V24.split_decide(p,split)
    prior=D.profile_alert(z,signals,role,policy["profile"])
    candidate=(prior=="uncertain")&(tap>=0)&(tap<=policy["attack_max"])&(signals[2]>policy["cause"])
    prior[candidate]="fault"
    if check:np.testing.assert_array_equal(prior,R.original_predict(frame,base,original))
    margins=[]
    for name,v in zip(D.CHANNELS,signals):
        th=np.array([policy["profile"][name].get(str(k),1.) for k in role])
        margins.append(np.where(v>=0,v-th,-np.inf))
    margin=np.maximum.reduce(margins)
    # Finite sentinel only for unavailable scores; never alerts at cutoff >=0.
    margin=np.where(np.isfinite(margin),margin,-2.)
    held=persistence(margin,F.blocks(frame).to_numpy())
    held=np.where(np.isfinite(held),held,-2.)
    x,fault=F.design(frame,base,extra,incumbent)
    collapse=b["heads"]["collapse"].predict_proba(x)[:,1]
    mixed=b["heads"]["mixed"].predict_proba(x)[:,1]
    avg=F.rolling(pd.Series(collapse,index=frame.index),F.blocks(frame),4,2,"mean").to_numpy()
    return dict(base=prior,p=p,margin=margin,confirmed=held,tap=tap,joint=signals[2],
        fault=fault,collapse=collapse,persistent_collapse=np.fmax(collapse,avg),mixed=mixed)

def baseline_predict(b,policy):
    z=D.V24.split_decide(b["p"],policy["split"])
    z[(z=="normal")&(b[policy["method"]]>policy["margin_gate"])]="uncertain"
    use=(z=="uncertain")&(b["tap"]>=0)&(b["tap"]<=policy["attack_max"])&(b["joint"]>policy["cause"])
    z[use]="fault"
    return z

def fit_baseline(batches,original,cap,mlcap):
    inherited=original["previous"]["previous"]["split"]
    normal=[b["cause"]=="normal" for b in batches]
    best=None
    for frac in (.25,.50,.75):
        gates=dict(inherited)
        for k,name,part in ((0,"attack_gate",frac),(1,"fault_gate",1-frac)):
            gates[name]=max(inherited[name],max(Old.cut(b["p"][m,k],int(np.floor(mlcap*part*m.sum()))) for b,m in zip(batches,normal)))
        split=[D.V24.split_decide(b["p"],gates) for b in batches]
        room=[int(np.floor(cap*m.sum()))-int(np.sum(m&(z!="normal"))) for m,z in zip(normal,split)]
        assert min(room)>=0
        for method in ("margin","confirmed"):
            gate=max(0.,max(Old.cut(b[method][m&(z=="normal")],k) for b,m,z,k in zip(batches,normal,split,room)))
            policy=dict(split=gates,method=method,margin_gate=gate,
                cause=original["cause"],attack_max=original["attack_max"])
            ar=[];fr=[];mr=[];fps=[]
            for b,m in zip(batches,normal):
                z=baseline_predict(b,policy);y=b["cause"]
                fpr=float(np.mean(z[m]!="normal"));assert fpr<=cap+1e-12
                fps.append(fpr);ar.append(float(np.mean(z[y=="attack"]=="attack")))
                fr.append(float(np.mean(z[y=="fault"]!="normal")));mr.append(float(np.mean(z[y=="mixed"]!="normal")))
            key=(float(np.mean(ar))>=.90,.50*np.mean(ar)+.30*np.mean(fr)+.20*np.mean(mr),-max(fps))
            if best is None or key>best[0]:
                best=(key,dict(policy,cal_max_fpr=max(fps),cal_mean_attack_recall=float(np.mean(ar)),
                    cal_mean_fault_detection=float(np.mean(fr)),cal_mean_mixed_detection=float(np.mean(mr))))
    return best[1]

def predict(b,p):
    q=dict(b,base=baseline_predict(b,p["baseline"]))
    return Old.predict(q,p["additional"])

def results(obs,b):
    prior=F.predict(obs,b)
    result={k:prior[k] for k in ("v27","balanced","previous_high_recall")}
    result["robust_008"]=Old.predict(obs,b["robust_policies"]["robust_008"])
    result.update({k:predict(obs,p) for k,p in b["expanded_policies"].items()})
    return result

def fit(source,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads((source.parent/"manifest.json").read_text())
    assert V.digest(source)==m["model_sha256"] and V.digest(profile)==m["profile_sha256"]
    b=joblib.load(source);batches=[];seeds=[]
    for family in FAMILIES:
        for rep in (1,2):
            for i,phase in enumerate(PHASES):
                ss=seed("cal",family,rep,i);seeds.append(ss)
                for mode,frame,_,base,extra in R.views(ss,phase,family,profile,V.MODES):
                    batches.append(dict(**observe(frame,base,extra,b,check=not batches),
                        cause=frame.cause.to_numpy(),collapse_truth=frame.fault_type.eq(F.COLLAPSE).to_numpy(),
                        episode=frame.episode_id.to_numpy(),family=family,phase=phase,sensor=mode,seed=ss))
    assert len(seeds)==30 and len(set(seeds))==30 and len(batches)==150
    original=b["incumbent"]["baseline"]["policy"]
    mix={k:v for k,v in b["policies"]["balanced"].items() if k in ("mixed_method","mixed_gate")}
    b["expanded_policies"]={}
    for name,(cap,basecap,mlcap) in PROFILES.items():
        p=fit_baseline(batches,original,basecap,mlcap)
        q=[dict(t,base=baseline_predict(t,p)) for t in batches]
        add=Old.calibrate(q,cap,mix)
        assert add["cal_baseline_over_cap"]==0 and add["cal_max_fpr"]<=cap+1e-12
        b["expanded_policies"][name]=dict(baseline=p,additional=add)
        del q
    joblib.dump(b,out/"model.joblib",compress=3)
    manifest=dict(source_sha256=V.digest(source),model_sha256=V.digest(out/"model.joblib"),
                  profile_sha256=V.digest(profile),calibration_seeds=seeds,source_manifest=m,
                  policies=b["expanded_policies"])
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    rows=[]
    for q in batches:
        y=q["cause"]
        result=results(q,b)
        for name,z in result.items():
            rows.append(dict(model=name,family=q["family"],phase=q["phase"],sensor=q["sensor"],seed=q["seed"],
                normal_fpr=float(np.mean(z[y=="normal"]!="normal")),fault_recall=float(np.mean(z[y=="fault"]=="fault"))))
    pd.DataFrame(rows).to_csv(out/"calibration.csv",index=False)
    print("EXPANDED_CALIBRATION",json.dumps(b["expanded_policies"]),flush=True)

def evaluate(profile,model,rep,family,out):
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads((model.parent/"manifest.json").read_text())
    assert V.digest(model)==m["model_sha256"] and V.digest(profile)==m["profile_sha256"]
    b=joblib.load(model);rows=[];families=[];episodes=[]
    for i,phase in enumerate(R.TEST_PHASES):
        s=seed("test",family,rep,i)
        assert s not in m["calibration_seeds"]
        assert s not in m["source_manifest"]["calibration_seeds"]
        assert s not in m["source_manifest"]["source_manifest"]["training_world_seeds"]+m["source_manifest"]["source_manifest"]["calibration_world_seeds"]
        modes=V.MODES if phase=="test_fast" else ("standard",)
        for mode,frame,events,base,extra in R.views(s,phase,family,profile,modes):
            y=frame.cause.to_numpy();obs=observe(frame,base,extra,b,check=(i==0 and mode=="standard"))
            result=results(obs,b)
            ctx=dict(replicate=rep,test_family=family,condition=phase,sensor=mode,seed=s)
            for name,z in result.items():
                q,_,ep,_=V.H.evaluate(frame,z,events,name,rep)
                q["fault_alert_recall"]=float(np.mean(z[y=="fault"]!="normal"))
                parent=baseline_predict(obs,b["expanded_policies"][name]["baseline"]) if name in PROFILES else obs["base"]
                q["baseline_fpr"]=float(np.mean(parent[y=="normal"]!="normal"))
                q["additional_fpr"]=float(np.mean((parent[y=="normal"]=="normal")&(z[y=="normal"]!="normal")))
                assert abs(q["baseline_fpr"]+q["additional_fpr"]-q["normal_fpr"])<1e-10
                rows.append(dict(**ctx,**q))
                for f in (*V.KNOWN,family):
                    mask=frame.fault_type.eq(f).to_numpy()&(y=="fault")
                    families.append(dict(**ctx,model=name,type=f,windows=int(mask.sum()),
                        correct=float(np.mean(z[mask]=="fault")),detected=float(np.mean(z[mask]!="normal"))))
                episodes.extend(dict(**ctx,**e) for e in ep)
    for name,q in (("metrics",rows),("families",families),("episodes",episodes)):
        pd.DataFrame(q).to_csv(out/(name+".csv"),index=False)
    (out/"manifest.json").write_text(json.dumps(dict(model_sha256=m["model_sha256"],family=family,replicate=rep,seed=[seed("test",family,rep,i) for i in range(3)]),indent=2))

def summarize(root,out):
    out.mkdir(parents=True,exist_ok=True);data={}
    for name in ("metrics","families","episodes"):
        parts=sorted(root.glob(f"*/{name}.csv"))
        assert len(parts)==50,(name,len(parts))
        data[name]=pd.concat([pd.read_csv(x) for x in parts],ignore_index=True)
        data[name].to_csv(out/(name+".csv"),index=False)
    m=data["metrics"]
    assert not m.duplicated(["model","test_family","replicate","condition","sensor"]).any()
    assert len(m)==50*7*len(NAMES),len(m)
    assert set(m.model)==set(NAMES)
    summary=m.groupby("model").agg(fault_recall=("fault_recall","mean"),min_fault_recall=("fault_recall","min"),
        fault_alert_recall=("fault_alert_recall","mean"),attack_recall=("attack_recall","mean"),
        mixed_recall=("mixed_recall","mean"),mean_fpr=("normal_fpr","mean"),max_fpr=("normal_fpr","max"),
        views_ge_1pct=("normal_fpr",lambda v:int((v>=.01).sum())),
        max_baseline_fpr=("baseline_fpr","max"),mean_baseline_fpr=("baseline_fpr","mean"))
    worst=m.groupby(["model","test_family","replicate"]).normal_fpr.max()
    summary["jobs_ge_1pct"]=worst.ge(.01).groupby("model").sum()
    summary["joint_target"]=(summary.fault_recall>=.90)&(summary.max_fpr<.01)
    f=data["families"].groupby(["model","type"])[["correct","detected"]].mean()
    e=data["episodes"].loc[lambda q:q.cause.eq("fault")].groupby(["model","fault"])[["correct","detected"]].mean()
    cond=m.groupby(["model","condition","sensor"])[["fault_recall","normal_fpr"]].agg(["mean","max","min"])
    # Cluster bootstrap on complete replicate jobs within each scenario family.
    rng=np.random.default_rng(830000);ci=[]
    job=m.groupby(["model","test_family","replicate"])[["fault_recall","normal_fpr"]].mean()
    for name in NAMES:
        q=job.loc[name];arr=[]
        for f0 in FAMILIES:
            v=q.loc[f0].to_numpy();assert len(v)==10
            arr.append(v[rng.integers(0,len(v),size=(2000,len(v)))].mean(axis=1))
        samples=np.mean(arr,axis=0)
        ci.append(dict(model=name,recall_lo=np.quantile(samples[:,0],.025),recall_hi=np.quantile(samples[:,0],.975),
            fpr_lo=np.quantile(samples[:,1],.025),fpr_hi=np.quantile(samples[:,1],.975)))
    ci=pd.DataFrame(ci).set_index("model");summary=summary.join(ci)
    for name,table in (("summary",summary),("worst",worst),("fault_windows",f),("fault_episodes",e),("conditions",cond)):
        table.to_csv(out/(name+".csv"))
    print("EXPANDED_TEST_SUMMARY\n",summary.to_string(),flush=True)
    print("EXPANDED_FAULT_WINDOWS\n",f.to_string(),flush=True)
    print("EXPANDED_FAULT_EPISODES\n",e.to_string(),flush=True)
    print("EXPANDED_WORST\n",worst.to_string(),flush=True)
    manifests=[json.loads(p.read_text()) for p in root.glob("*/manifest.json")]
    assert len(manifests)==50 and len({v["model_sha256"] for v in manifests})==1
    assert len({s for v in manifests for s in v["seed"]})==150

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("stage",choices=("fit","test","summarize"))
    a.add_argument("--source",type=Path);a.add_argument("--profile",type=Path);a.add_argument("--model",type=Path)
    a.add_argument("--replicate",type=int,choices=REPEATS);a.add_argument("--family",choices=FAMILIES)
    a.add_argument("--root",type=Path);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args()
    if q.stage=="fit":fit(q.source,q.profile,q.out)
    elif q.stage=="test":evaluate(q.profile,q.model,q.replicate,q.family,q.out)
    else:summarize(q.root,q.out)
