"""v5: balanced specialist training and cause-specific calibration.
Offline synthetic diagnostic evaluation, no new attack mechanisms.
"""
import argparse,json,hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
import diameter_fault_diagnosis as P
import diameter_fault_diagnosis_v2 as V
import diameter_fault_diagnosis_v3 as T
import diameter_fault_diagnosis_v4 as J
RUNS=range(1,11)
TRAIN=T.TRAIN
CAL=("cal_nominal","cal_nominal_b","cal_inter")
TEST=J.TEST
PHASES=TRAIN+CAL+TEST
NAMES=("Subtype matched","Separate thresholds","Balanced specialists")
CONDS=J.CONDS
MIXED_FP=.10

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 100100+100*min(PHASES.index(phase),6)+run

def condition(phase):
    return J.condition(phase)

def world(run,phase,profile):
    config=P.S.SimulationConfig(seed=seed_for(run,phase),duration_hours=P.HOURS)
    P.S.apply_external_calibration(config,str(profile))
    events,attacks,normals=P.schedule(config)
    sim=P.FaultSimulator(config,events,attacks,normals)
    if condition(phase)=="intermittent":sim.cu_engine=T.IntermittentControl(sim.topology,config,sim)
    if condition(phase)=="fast":sim.cu_engine=J.FastRefreshControl(sim.topology,config,sim)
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
    assert set(d.loc[f,"fault_type"])==set(P.FAULTS)
    print("WORLD",run,phase,config.seed,len(d),d.cause.value_counts().to_dict(),flush=True)
    return d,events

def load(run,phase,profile):
    d,e=world(run,phase,profile)
    x=pd.concat([V.extract(d),T.dynamics(d)],axis=1)
    assert x.columns.is_unique
    keep=d.interval.ge(P.WARMUP)
    return d.loc[keep].reset_index(drop=True),x.loc[keep].reset_index(drop=True),e

def subtype_weights(meta,y):
    """Equal episode mass within a subtype pair; normal has half of
    negative mass. Within each binary class blend this with ordinary
    balanced row weights. Metadata is used only for training weights.
    """
    y=np.asarray(y,dtype=bool)
    pair=meta.attack_type.astype(str)+"|"+meta.fault_type.astype(str)
    ep=pd.Series(list(zip(meta.world,meta.episode_id)),index=meta.index)
    w=np.zeros(len(y),dtype=float)
    for cls in (False,True):
        mask=y==cls
        categories=sorted(pair[mask].unique())
        normal="none|none"
        non=[k for k in categories if k!=normal]
        for k in categories:
            ids=np.flatnonzero(mask&pair.eq(k).to_numpy())
            if k==normal:
                mass=.5 if non else 1.
                w[ids]=mass/len(ids)
            else:
                mass=(.5 if normal in categories else 1.)/len(non)
                counts=ep.iloc[ids].value_counts()
                w[ids]=mass/len(counts)/ep.iloc[ids].map(counts).to_numpy(dtype=float)
        assert np.isclose(w[mask].sum(),1.)
        w[mask]*=len(y)/2
    return .5*w+.5*compute_sample_weight("balanced",y)

def fit_balanced(train,cols,seed):
    x=pd.concat([q[1][cols] for q in train],ignore_index=True)
    meta=pd.concat([q[0][["attack_type","fault_type","episode_id"]].assign(world=i)
                    for i,q in enumerate(train)],ignore_index=True)
    a=meta.attack_type.to_numpy();f=meta.fault_type.to_numpy()
    targets={"compromise":a=="node_compromise","other_attack":(a!="none")&(a!="node_compromise"),
             "cache":f=="report_cache_stall","other_fault":(f!="none")&(f!="report_cache_stall")}
    models={}
    for name,y in targets.items():
        assert y.any() and (~y).any()
        m=HistGradientBoostingClassifier(max_iter=100,learning_rate=.07,max_leaf_nodes=15,min_samples_leaf=35,
            l2_regularization=7,early_stopping=False,random_state=seed)
        m.fit(x,y.astype(int),sample_weight=subtype_weights(meta,y));models[name]=m
    return models

def decide(p,policy):
    a,f=p.T
    alert=V.gate(p)>policy["gate"]
    mixed=(a>=policy["mixed_attack"])&(f>=policy["mixed_fault"])
    pure_a=(a>=policy["attack_high"])&(f<=policy["fault_low"])&~mixed
    pure_f=(f>=policy["fault_high"])&(a<=policy["attack_low"])&~mixed
    out=np.full(len(p),"normal",dtype=object);out[alert]="uncertain"
    out[alert&pure_a]="attack";out[alert&pure_f]="fault";out[alert&mixed]="mixed"
    return out

def masks(d):
    y=d.cause.to_numpy()
    c=d.attack_type.eq("node_compromise").to_numpy()
    k=d.fault_type.eq("report_cache_stall").to_numpy()
    return [(y=="attack")&c,(y=="attack")&~c,(y=="fault")&k,(y=="fault")&~k,y=="mixed"]

def objective(zs,ds):
    scores=[];f1=[];rec=[]
    for z,d in zip(zs,ds):
        y=d.cause.to_numpy()
        if J.mixed_error(z,y)>MIXED_FP+1e-12:return None
        q=V.quality([z],[y])
        if q is None:return None
        vals=[float(np.mean(z[m]==y[m])) for m in masks(d)]
        assert all(m.any() for m in masks(d))
        scores.append(float(np.mean(vals)));f1.append(q[0]);rec.extend(vals)
    # A balanced score across hard subtypes and mixed, not window mass.
    return (min(scores),float(np.mean(scores)),min(f1),float(np.mean(rec)))

def valid_policy(p):
    return p["attack_low"]<p["attack_high"] and p["fault_low"]<p["fault_high"]

def calibrate(ps,ds,old=None):
    ys=[d.cause.to_numpy() for d in ds]
    g=V.robust_gate([V.gate(p) for p in ps],ys)
    if old is None:old=V.dual_calibrate(ps,ys)
    init=dict(old,mixed_attack=old["attack_high"],mixed_fault=old["fault_high"])
    init["gate"]=g
    disabled=dict(gate=g,attack_high=1.01,fault_high=1.01,attack_low=0.,fault_low=0.,mixed_attack=1.01,mixed_fault=1.01)
    best=None
    def consider(p):
        nonlocal best
        if not valid_policy(p):return
        q=objective([decide(s,p) for s in ps],ds)
        if q is not None and (best is None or q>best[0]):best=(q,dict(p))
    consider(disabled);consider(init)
    # Initial mixed threshold grid plus a feasible pure-only policy.
    for a in (.35,.5,.65,.8,.9,.95,1.01):
        for f in (.35,.5,.65,.8,.9,.95,1.01):
            consider(dict(init,mixed_attack=a,mixed_fault=f))
    for a in (.5,.7,.9,1.01):
        for f in (.5,.7,.9,1.01):
            consider(dict(disabled,attack_high=a,fault_high=f,attack_low=.25,fault_low=.25))
    grid={k:(.2,.35,.5,.65,.8,.9,.95,1.01) for k in ("attack_high","fault_high","mixed_attack","mixed_fault")}
    grid.update({k:(0.,.05,.15,.25,.35,.45,.55,.65) for k in ("attack_low","fault_low")})
    for _ in range(3):
        before=best[0]
        for k,values in grid.items():
            anchor=dict(best[1])
            for v in values:consider(dict(anchor,**{k:v}))
        if best[0]==before:break
    return best[1]

def episode_conflict(d,z,episodes):
    # A correct 3-window confirmation does not excuse a contradictory
    # 3-window confirmation in the same episode. Retrospective metric.
    for q in episodes:
        keep=d.episode_id.eq(q["episode"]).to_numpy()
        pred=z[keep];truth=q["cause"]
        wrong=any(pd.Series(pred==k).rolling(3,min_periods=3).sum().eq(3).any()
                  for k in P.CLASSES[1:] if k!=truth)
        q["wrong_confirmed"]=bool(wrong)
        q["exclusive_correct"]=bool(q["correct"] and not wrong)

def experiment(run,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    train=[];manifest=[]
    def record(phase,e):
        manifest.append(dict(phase=phase,condition=condition(phase),seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
    for phase in TRAIN:
        d,x,e=load(run,phase,profile);train.append((d,x));record(phase,e)
    full=list(train[0][1].columns)
    specialists=T.fit_subtypes(train,full,run)
    balanced=fit_balanced(train,full,run)
    del train
    def scores(x):
        p=T.fuse(specialists,x,full)
        return {NAMES[0]:p,NAMES[1]:p,NAMES[2]:T.fuse(balanced,x,full)}
    cal={n:[] for n in NAMES};ds=[]
    for phase in CAL:
        d,x,e=load(run,phase,profile);ds.append(d[["cause","attack_type","fault_type"]].copy());record(phase,e)
        for n,p in scores(x).items():cal[n].append(p)
    ys=[d.cause.to_numpy() for d in ds]
    policies={NAMES[0]:V.dual_calibrate(cal[NAMES[0]],ys)}
    policies[NAMES[1]]=calibrate(cal[NAMES[1]],ds,policies[NAMES[0]])
    policies[NAMES[2]]=calibrate(cal[NAMES[2]],ds)
    def decision(n,p):
        return (V.dual_decide if n==NAMES[0] else decide)(p,policies[n])
    calibration=[]
    for n in NAMES:
        for i,(p,y) in enumerate(zip(cal[n],ys)):
            z=decision(n,p)
            fpr=float(np.mean(z[y=="normal"]!="normal"));cross_f=float(np.mean(z[y=="fault"]=="attack"));cross_a=float(np.mean(z[y=="attack"]=="fault"))
            mix=J.mixed_error(z,y)
            assert fpr<=V.BUDGET+1e-12 and max(cross_f,cross_a)<=V.CROSS+1e-12
            if n!=NAMES[0]:assert mix<=MIXED_FP+1e-12
            calibration.append(dict(run=run,model=n,phase=CAL[i],condition=condition(CAL[i]),fpr=fpr,fault_as_attack=cross_f,attack_as_fault=cross_a,pure_as_mixed_max=mix))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(policies,indent=2))
    joblib.dump(dict(specialists=specialists,balanced=balanced,full=full,policies=policies),out/"model.joblib",compress=2)
    del cal,ys,ds,d,x
    rows=[];per=[];ep=[];cm=[];reference=None
    for phase in TEST:
        d,x,e=load(run,phase,profile);record(phase,e)
        identity=d[["node_id","interval","node_type","cause","attack_type","fault_type","episode_id"]]
        if reference is None:reference=(identity.copy(),e)
        else:
            pd.testing.assert_frame_equal(reference[0],identity);assert reference[1]==e
        cond=condition(phase)
        for n,p in scores(x).items():
            z=decision(n,p);m,t,v,c=P.evaluate(d,z,e,n,run)
            m.update(J.operational(d,z));m["condition"]=cond
            episode_conflict(d,z,v)
            m["exclusive_episode_recall"]=float(np.mean([q["exclusive_correct"] for q in v]))
            m["conflicting_episode_rate"]=float(np.mean([q["wrong_confirmed"] for q in v]))
            for label,types,cause in (("attack_type",[a.value for a in P.ATTACKS],"attack"),("fault_type",P.FAULTS,"fault")):
                for typ in types:
                    keep=d[label].eq(typ)&d.cause.eq(cause);assert keep.any()
                    t.append(dict(run=run,model=n,family="pure_"+label,type=typ,windows=int(keep.sum()),
                        detected=float(np.mean(z[keep]!="normal")),correct=float(np.mean(z[keep]==cause)),uncertain=float(np.mean(z[keep]=="uncertain"))))
            for q in t+v:q["condition"]=cond
            rows.append(m);per+=t;ep+=v
            for i,k in enumerate(P.OUTPUTS):
                for j,l in enumerate(P.OUTPUTS):cm.append(dict(run=run,condition=cond,model=n,truth=k,predicted=l,count=int(c[i,j])))
    assert len({m["seed"] for m in manifest})==7
    (out/"manifest.json").write_text(json.dumps(dict(run=run,hours=P.HOURS,
        calibration_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),worlds=manifest),indent=2))
    for n,r in (("metrics",rows),("per_type",per),("episodes",ep),("confusion",cm)):
        pd.DataFrame(r).to_csv(out/(n+".csv"),index=False)
    print("METRICS V5\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.calibration,q.out)
