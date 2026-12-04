"""Second pilot: cause-specific heads and fresh-report diversity.
Offline synthetic diagnostic evaluation. No new attack mechanisms.
"""
import argparse,json,hashlib
from collections import Counter,deque
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
import diameter_fault_diagnosis as P
RUNS=range(1,6)
PHASES=("train_a","train_b","cal_a","cal_b","test")
NAMES=("HGB v1 matched","HGB robust CAL","Dual heads KIE","Dual heads diversity")
BUDGET=.008
CROSS=.05

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 97100+100*PHASES.index(phase)+run

def world(run,phase,profile):
    config=P.S.SimulationConfig(seed=seed_for(run,phase),duration_hours=P.HOURS)
    P.S.apply_external_calibration(config,str(profile))
    events,attacks,normals=P.schedule(config)
    sim=P.FaultSimulator(config,events,attacks,normals);sim.run()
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
    assert set(d.loc[f,"fault_type"])==set(P.FAULTS)
    print("WORLD",run,phase,config.seed,len(d),d.cause.value_counts().to_dict(),flush=True)
    return d,events

def recurrence_detail(d):
    """Report diversity and run length over valid observations only.
    Invalid polls do not contribute a repeated sample. Reset at data gaps.
    Full report and command-profile fingerprints are compared separately.
    """
    assert not d.duplicated(["node_id","interval"]).any()
    assert d[["node_id","interval"]].equals(d[["node_id","interval"]].sort_values(["node_id","interval"]))
    valid=d.cu_delivered.eq(1)&d.integrity_check.eq(1)
    names=[];values=[]
    for group,cols in (("profile",P.PROFILE_COLUMNS),("full",P.REPORT)):
        keys=pd.util.hash_pandas_object(d[list(cols)].round(9),index=False).to_numpy()
        ok=(valid&np.isfinite(d[list(cols)]).all(axis=1)).to_numpy()
        for w in (10,30,60):
            out=np.full((len(d),4),np.nan,dtype=np.float32)
            hist=deque();freq=Counter();prev=None;run=0
            node=d.node_id.to_numpy();times=d.interval.to_numpy()
            for i,(n,t) in enumerate(zip(node,times)):
                if i==0 or n!=node[i-1] or t!=times[i-1]+1:
                    hist.clear();freq.clear();prev=None;run=0
                while hist and hist[0][0]<=t-w:
                    _,k=hist.popleft();freq[k]-=1
                    if not freq[k]:del freq[k]
                if not ok[i]:
                    prev=None;run=0
                    continue
                k=int(keys[i]);run=run+1 if prev==k else 1;prev=k
                repeated=float(k in freq)
                hist.append((t,k));freq[k]+=1
                if len(hist)>=max(3,w//5):
                    out[i]=[len(freq)/len(hist),max(freq.values())/len(hist),min(run,w)/w,repeated]
            for j,s in enumerate(("unique_fraction","dominant_fraction","run_fraction","previously_seen")):
                names.append(f"diversity_{group}_{w}_{s}");values.append(out[:,j])
    return pd.DataFrame(np.column_stack(values),columns=names,index=d.index)

def extract(d):
    x=P.features(d)
    z=pd.concat([x,recurrence_detail(d)],axis=1)
    assert z.columns.is_unique
    return z

def load(run,phase,profile):
    d,e=world(run,phase,profile);x=extract(d)
    keep=d.interval.ge(P.WARMUP)
    return d.loc[keep].reset_index(drop=True),x.loc[keep].reset_index(drop=True),e

def fit_dual(train,cols,seed):
    x=pd.concat([z[1][cols] for z in train],ignore_index=True)
    y=np.concatenate([z[0].cause for z in train])
    models={}
    for kind in ("attack","fault"):
        target=np.isin(y,(kind,"mixed")).astype(int)
        m=HistGradientBoostingClassifier(max_iter=100,learning_rate=.07,max_leaf_nodes=15,min_samples_leaf=35,
          l2_regularization=7,early_stopping=False,random_state=seed)
        m.fit(x,target,sample_weight=compute_sample_weight("balanced",target))
        models[kind]=m
    return models

def score_dual(models,x,cols):
    return np.column_stack([models[k].predict_proba(x[cols])[:,1] for k in ("attack","fault")])

def gate(p):
    return np.max(p,axis=1)

def dual_decide(p,policy):
    a,f=p[:,0],p[:,1]
    alert=gate(p)>policy["gate"]
    out=np.full(len(p),"normal",dtype=object);out[alert]="uncertain"
    ah=a>=policy["attack_high"];fh=f>=policy["fault_high"]
    al=a<=policy["attack_low"];fl=f<=policy["fault_low"]
    out[alert&ah&fl]="attack";out[alert&fh&al]="fault";out[alert&ah&fh]="mixed"
    return out

def robust_gate(scores,ys,budget=BUDGET):
    return max(P.anomaly_threshold(p,y,budget) for p,y in zip(scores,ys))

def quality(pred,ys):
    """Calibration-only selection: cross-confusion bound per domain;
    maximize worst then mean macro F1 for nonnormal causes.
    Uncertain outcomes are counted as missed attributions.
    """
    qualities=[];coverage=[]
    for z,y in zip(pred,ys):
        if np.mean(z[y=="fault"]=="attack")>CROSS+1e-12:return None
        if np.mean(z[y=="attack"]=="fault")>CROSS+1e-12:return None
        vals=[]
        for k in P.CLASSES[1:]:
            hit=np.sum((y==k)&(z==k));den=np.sum(y==k)+np.sum(z==k)
            vals.append(2*hit/max(den,1))
        qualities.append(float(np.mean(vals)))
        coverage.append(float(np.mean(np.isin(z[y!="normal"],P.CLASSES[1:]))))
    return (min(qualities),float(np.mean(qualities)),float(np.mean(coverage)))

def dual_calibrate(ps,ys):
    ys=[np.asarray(y) for y in ys]
    g=robust_gate([gate(p) for p in ps],ys)
    best=None
    for a in (.35,.5,.65,.8,.9,.95,1.01):
        for f in (.35,.5,.65,.8,.9,.95,1.01):
            for frac in (.35,.6,.85):
                policy=dict(gate=g,attack_high=a,fault_high=f,
                    attack_low=min(a*frac,.49),fault_low=min(f*frac,.49))
                q=quality([dual_decide(p,policy) for p in ps],ys)
                if q is not None and (best is None or q>best[0]):best=(q,policy)
    assert best is not None
    return best[1]

def robust_multi(ps,ys):
    ys=[np.asarray(y) for y in ys]
    score=[P.conditional(p)[0] for p in ps];g=robust_gate(score,ys)
    best=None
    for a in (.4,.5,.65,.8,.9,.95,1.01):
        for f in (.4,.5,.65,.8,.9,.95,1.01):
            for m in (.4,.55,.7,.85,.95,1.01):
                policy=dict(anomaly=g,cause=dict(attack=a,fault=f,mixed=m))
                q=quality([P.decide(p,policy) for p in ps],ys)
                if q is not None and (best is None or q>best[0]):best=(q,policy)
    assert best is not None
    return best[1]

def experiment(run,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    train=[];manifest=[]
    for phase in PHASES[:2]:
        d,x,e=load(run,phase,profile);train.append((d,x))
        manifest.append(dict(phase=phase,seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
    full=list(train[0][1].columns);base=[k for k in full if not k.startswith("diversity_")]
    assert len(full)-len(base)==24
    old=P.fit_hgb(train,base,run)
    dual=fit_dual(train,base,run);extended=fit_dual(train,full,run)
    del train
    def scores(x):
        p=P.proba(old,x,base)
        return {NAMES[0]:p,NAMES[1]:p,NAMES[2]:score_dual(dual,x,base),NAMES[3]:score_dual(extended,x,full)}
    cal={n:[] for n in NAMES};ys=[]
    for phase in PHASES[2:4]:
        d,x,e=load(run,phase,profile);ys.append(d.cause.to_numpy())
        for n,p in scores(x).items():cal[n].append(p)
        manifest.append(dict(phase=phase,seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
    policies={NAMES[0]:P.calibrate_cause(cal[NAMES[0]][0],ys[0]),NAMES[1]:robust_multi(cal[NAMES[1]],ys)}
    for n in NAMES[2:]:policies[n]=dual_calibrate(cal[n],ys)
    def decide(n,p):
        return (P.decide if n in NAMES[:2] else dual_decide)(p,policies[n])
    calibration=[]
    for n in NAMES:
        for i,(p,y) in enumerate(zip(cal[n],ys)):
            z=decide(n,p)
            fpr=float(np.mean(z[y=="normal"]!="normal"))
            cross_f=float(np.mean(z[y=="fault"]=="attack"))
            cross_a=float(np.mean(z[y=="attack"]=="fault"))
            if n!=NAMES[0]:
                assert fpr<=BUDGET+1e-12 and max(cross_f,cross_a)<=CROSS+1e-12
            calibration.append(dict(model=n,phase=PHASES[i+2],fpr=fpr,fault_as_attack=cross_f,attack_as_fault=cross_a))
    (out/"policy.json").write_text(json.dumps(policies,indent=2))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    joblib.dump(dict(old=old,dual=dual,extended=extended,base=base,full=full,policies=policies),out/"model.joblib",compress=2)
    del cal,ys,d,x
    d,x,e=load(run,"test",profile)
    manifest.append(dict(phase="test",seed=seed_for(run,"test"),episodes=[asdict(v) for v in e]))
    assert len({m["seed"] for m in manifest})==5
    (out/"manifest.json").write_text(json.dumps(dict(run=run,hours=P.HOURS,
        calibration_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),worlds=manifest),indent=2))
    rows=[];per=[];ep=[];cm=[]
    for n,p in scores(x).items():
        z=decide(n,p)
        m,t,v,c=P.evaluate(d,z,e,n,run)
        # Separate pure fault / attack results, not conflated with mixed.
        for label,types,cause in (("attack_type",[a.value for a in P.ATTACKS],"attack"),("fault_type",P.FAULTS,"fault")):
            for typ in types:
                keep=d[label].eq(typ)&d.cause.eq(cause)
                assert keep.any()
                t.append(dict(run=run,model=n,family="pure_"+label,type=typ,windows=int(keep.sum()),
                    detected=float(np.mean(z[keep]!="normal")),correct=float(np.mean(z[keep]==cause)),uncertain=float(np.mean(z[keep]=="uncertain"))))
        rows.append(m);per+=t;ep+=v
        for i,k in enumerate(P.OUTPUTS):
            for j,l in enumerate(P.OUTPUTS):cm.append(dict(run=run,model=n,truth=k,predicted=l,count=int(c[i,j])))
    for n,r in (("metrics",rows),("per_type",per),("episodes",ep),("confusion",cm)):
        pd.DataFrame(r).to_csv(out/(n+".csv"),index=False)
    print("METRICS V2\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.calibration,q.out)
