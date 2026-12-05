"""Robust FPR recalibration of frozen Diameter refinement heads.
Known nine families, fresh CAL and TEST seeds, no head refitting.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import diameter_fault_refinement as F
R=F.recall
V=F.V
FAMILIES=V.NEW
PROFILES={"robust_006":.006,"robust_008":.008,"robust_009":.009}
REPEATS=range(1,4)
PHASES=("cal_nominal","cal_inter","test_fast")

def seed(split,family,rep,index):
    return {"cal":710000,"test":720000}[split]+1000*FAMILIES.index(family)+10*rep+index

def evidence(b,p):
    return (b["fault"]>p["fault_gate"]) | (b[p["collapse_method"]]>p["collapse_gate"])

def predict(b,p):
    return R.add_fault_evidence(b["base"],evidence(b,p),b[p["mixed_method"]]>p["mixed_gate"])

def cut(v,k):
    assert k>=0 and np.isfinite(v).all()
    # With no scores or all scores affordable, allow any positive score.
    return R.threshold_for(v,k) if len(v)>k else 0.

def calibrate(batches,cap,mixed):
    """Allocate normal alarm room separately in every world/sensor view.
    Keep baseline alerts, so a baseline already over cap is an explicit
    infeasible constraint, not hidden by averaging or negative budgets."""
    normals=[b["cause"]=="normal" for b in batches]
    baseline=[int(np.sum(n&(b["base"]!="normal"))) for b,n in zip(batches,normals)]
    room=[max(0,int(np.floor(cap*n.sum()))-u) for n,u in zip(normals,baseline)]
    eligible=[n&(b["base"]=="normal") for b,n in zip(batches,normals)]
    best=None
    for channel in ("collapse","persistent_collapse"):
        for frac in (0.,.05,.10,.20,.35,.50,.65,.80,1.):
            cg=1. if frac==0. else max(cut(b[channel][m],int(np.floor(k*frac))) for b,m,k in zip(batches,eligible,room))
            remaining=[m&(b[channel]<=cg) for b,m in zip(batches,eligible)]
            used=[int(np.sum(m&(b[channel]>cg))) for b,m in zip(batches,eligible)]
            fg=1. if frac==1. else max(cut(b["fault"][m],k-u) for b,m,k,u in zip(batches,remaining,room,used))
            p=dict(fault_gate=fg,collapse_method=channel,collapse_gate=cg,**mixed)
            recalls=[];hits=total=0;fprs=[]
            for b,n,k,u in zip(batches,normals,room,baseline):
                z=predict(b,p)
                added=int(np.sum(n&(b["base"]=="normal")&(z!="normal")))
                assert added<=k
                assert int(np.sum(n&(z!="normal")))<=max(u,int(np.floor(cap*n.sum())))
                fprs.append(float(np.mean(z[n]!="normal")))
                recalls.append(float(np.mean(z[b["cause"]=="fault"]=="fault")))
                h,t=F.collapse_episodes(b,z=="fault");hits+=h;total+=t
            mean=float(np.mean(recalls));episode=hits/max(total,1)
            rank=(mean>=.90,.80*mean+.20*episode,mean,-max(fprs))
            if best is None or rank>best[0]:
                best=(rank,dict(p,cal_budget=cap,cal_mean_fault_recall=mean,
                    cal_min_fault_recall=min(recalls),cal_mean_fpr=float(np.mean(fprs)),
                    cal_max_fpr=max(fprs),cal_collapse_episode_recall=episode,
                    cal_baseline_over_cap=sum(u>int(np.floor(cap*n.sum())) for u,n in zip(baseline,normals))))
    return best[1]

def fit(source,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads((source.parent/"manifest.json").read_text())
    assert V.digest(source)==m["model_sha256"] and V.digest(profile)==m["profile_sha256"]
    b=joblib.load(source)
    batches=[];seeds=[]
    for f in FAMILIES:
        for index,phase in enumerate(PHASES):
            s=seed("cal",f,0,index);seeds.append(s)
            for mode,frame,_,base,extra in R.views(s,phase,f,profile,V.MODES):
                batches.append(dict(**F.observe(frame,base,extra,b),cause=frame.cause.to_numpy(),
                    collapse_truth=frame.fault_type.eq(F.COLLAPSE).to_numpy(),
                    episode=frame.episode_id.to_numpy(),family=f,phase=phase,sensor=mode,seed=s))
    mix={k:v for k,v in b["policies"]["balanced"].items() if k in ("mixed_method","mixed_gate")}
    b["robust_policies"]={name:calibrate(batches,cap,mix) for name,cap in PROFILES.items()}
    joblib.dump(b,out/"model.joblib",compress=3)
    manifest=dict(source_sha256=V.digest(source),model_sha256=V.digest(out/"model.joblib"),
                  profile_sha256=V.digest(profile),calibration_seeds=seeds,source_manifest=m,
                  policies=b["robust_policies"])
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    rows=[]
    for q in batches:
        y=q["cause"]
        result=F.predict(q,b)
        result.update({k:predict(q,p) for k,p in b["robust_policies"].items()})
        for name,z in result.items():
            rows.append(dict(model=name,family=q["family"],phase=q["phase"],sensor=q["sensor"],seed=q["seed"],
                normal_fpr=float(np.mean(z[y=="normal"]!="normal")),fault_recall=float(np.mean(z[y=="fault"]=="fault"))))
    pd.DataFrame(rows).to_csv(out/"calibration.csv",index=False)
    print("ROBUST_CALIBRATION",json.dumps(b["robust_policies"]),flush=True)

def evaluate(profile,model,rep,family,out):
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads((model.parent/"manifest.json").read_text())
    assert V.digest(model)==m["model_sha256"] and V.digest(profile)==m["profile_sha256"]
    b=joblib.load(model);rows=[];families=[];episodes=[]
    for i,phase in enumerate(R.TEST_PHASES):
        s=seed("test",family,rep,i)
        assert s not in m["calibration_seeds"]
        assert s not in m["source_manifest"]["training_world_seeds"]+m["source_manifest"]["calibration_world_seeds"]
        modes=V.MODES if phase=="test_fast" else ("standard",)
        for mode,frame,events,base,extra in R.views(s,phase,family,profile,modes):
            y=frame.cause.to_numpy();obs=F.observe(frame,base,extra,b)
            result=F.predict(obs,b)
            result.update({k:predict(obs,p) for k,p in b["robust_policies"].items()})
            ctx=dict(replicate=rep,test_family=family,condition=phase,sensor=mode,seed=s)
            for name,z in result.items():
                q,_,ep,_=V.H.evaluate(frame,z,events,name,rep)
                q["fault_alert_recall"]=float(np.mean(z[y=="fault"]!="normal"))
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
        assert len(parts)==15,(name,len(parts))
        data[name]=pd.concat([pd.read_csv(x) for x in parts],ignore_index=True)
        data[name].to_csv(out/(name+".csv"),index=False)
    m=data["metrics"]
    assert not m.duplicated(["model","test_family","replicate","condition","sensor"]).any()
    assert len(m)==15*7*8,len(m)
    summary=m.groupby("model").agg(fault_recall=("fault_recall","mean"),min_fault_recall=("fault_recall","min"),
        fault_alert_recall=("fault_alert_recall","mean"),attack_recall=("attack_recall","mean"),
        mixed_recall=("mixed_recall","mean"),mean_fpr=("normal_fpr","mean"),max_fpr=("normal_fpr","max"),
        views_ge_1pct=("normal_fpr",lambda v:int((v>=.01).sum())))
    worst=m.groupby(["model","test_family","replicate"]).normal_fpr.max()
    summary["jobs_ge_1pct"]=worst.ge(.01).groupby("model").sum()
    summary["joint_target"]=(summary.fault_recall>=.90)&(summary.max_fpr<.01)
    f=data["families"].groupby(["model","type"])[["correct","detected"]].mean()
    e=data["episodes"].loc[lambda q:q.cause.eq("fault")].groupby(["model","fault"])[["correct","detected"]].mean()
    cond=m.groupby(["model","condition","sensor"])[["fault_recall","normal_fpr"]].agg(["mean","max","min"])
    for name,table in (("summary",summary),("worst",worst),("fault_windows",f),("fault_episodes",e),("conditions",cond)):
        table.to_csv(out/(name+".csv"))
    print("ROBUST_TEST_SUMMARY\n",summary.to_string(),flush=True)
    print("ROBUST_FAULT_WINDOWS\n",f.to_string(),flush=True)
    print("ROBUST_FAULT_EPISODES\n",e.to_string(),flush=True)
    print("ROBUST_WORST\n",worst.to_string(),flush=True)
    manifests=[json.loads(p.read_text()) for p in root.glob("*/manifest.json")]
    assert len(manifests)==15 and len({v["model_sha256"] for v in manifests})==1
    assert len({s for v in manifests for s in v["seed"]})==45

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
