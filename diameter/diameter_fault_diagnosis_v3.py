"""Diameter fault diagnosis v3: specialized evidence and intermittent cache.
Offline symbolic simulations; existing attack generator is unchanged.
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
RUNS=range(1,6)
TRAIN=("train_a","train_b","train_inter")
CAL=("cal_nominal","cal_inter")
TEST=("test_nominal","test_inter")
PHASES=TRAIN+CAL+TEST
NAMES=("Dual diversity matched","Dual dynamics","Subtype fusion")
CONDS=("nominal","intermittent")

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 98100+100*min(PHASES.index(phase),5)+run

def condition(phase):
    return "intermittent" if phase.endswith("_inter") else "nominal"

class IntermittentControl(P.FaultControl):
    """Stalled cache occasionally refreshes from the current local report.
    No extra diagnostics or hidden event flags are supplied to classifiers.
    Separate RNG; the same topology, scenarios and severity are retained.
    """
    def __init__(self,topo,config,owner):
        super().__init__(topo,config,owner)
        self.refresh_rng=np.random.default_rng(config.seed+870000)
    def poll_slave(self,master_id,slave_id,true_traffic,node,interval_idx):
        f=self.owner.active_faults.get(slave_id)
        if f is not None and f.fault=="report_cache_stall":
            if slave_id not in self.cached or self.refresh_rng.random()<.12:
                self.cached[slave_id]=self._honest_report(true_traffic)
        return super().poll_slave(master_id,slave_id,true_traffic,node,interval_idx)

def world(run,phase,profile):
    config=P.S.SimulationConfig(seed=seed_for(run,phase),duration_hours=P.HOURS)
    P.S.apply_external_calibration(config,str(profile))
    events,attacks,normals=P.schedule(config)
    sim=P.FaultSimulator(config,events,attacks,normals)
    if condition(phase)=="intermittent":sim.cu_engine=IntermittentControl(sim.topology,config,sim)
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

def dynamics(d):
    """Only valid, delivered report changes. Past valid sample may be
    separated by at most 3 intervals; long gaps are not evidence of stasis.
    Three observable distances, current values and trailing mean/near-zero
    fraction over 10 and 30 intervals, plus profile-vs-count contrast.
    """
    valid=d.cu_delivered.eq(1)&d.integrity_check.eq(1)
    seg=(d.node_id.ne(d.node_id.shift())|d.interval.ne(d.interval.shift()+1)).cumsum()
    counts=list(P.REPORT[:6]);profile=list(P.PROFILE_COLUMNS)
    cols=counts+profile+["obs_entropy","obs_inbound_outbound_ratio","obs_n_unique_peers"]
    raw=d[cols].astype(float).where(valid)
    prev=raw.groupby(seg,sort=False).ffill().groupby(seg,sort=False).shift(1)
    times=d.interval.where(valid).groupby(seg,sort=False).ffill().groupby(seg,sort=False).shift(1)
    use=valid&(d.interval-times).between(1,3)
    distances={
        "counts":(np.log1p(raw[counts].clip(lower=0))-np.log1p(prev[counts].clip(lower=0))).abs().mean(axis=1),
        "profile":(raw[profile]-prev[profile]).abs().mean(axis=1),
        "stats":((raw[cols[-3:]]-prev[cols[-3:]]).abs()/(1+prev[cols[-3:]].abs())).mean(axis=1),
    }
    out={}
    for name,v in distances.items():
        v=v.where(use);out["dyn_"+name]=v
        for w in (10,30):
            out[f"dyn_{name}_mean{w}"]=v.groupby(seg,sort=False).transform(lambda s:s.rolling(w,min_periods=max(3,w//4)).mean())
            equal=v.le(1e-8).astype(float).where(v.notna())
            out[f"dyn_{name}_stable{w}"]=equal.groupby(seg,sort=False).transform(lambda s:s.rolling(w,min_periods=max(3,w//4)).mean())
    out["dyn_profile_count_contrast"]=(out["dyn_profile_stable30"]-out["dyn_counts_stable30"])
    return pd.DataFrame(out,index=d.index).where(valid,axis=0).astype(np.float32)

def load(run,phase,profile):
    d,e=world(run,phase,profile)
    x=pd.concat([V.extract(d),dynamics(d)],axis=1)
    assert x.columns.is_unique
    keep=d.interval.ge(P.WARMUP)
    return d.loc[keep].reset_index(drop=True),x.loc[keep].reset_index(drop=True),e

def fit_subtypes(train,cols,seed):
    x=pd.concat([q[1][cols] for q in train],ignore_index=True)
    a=np.concatenate([q[0].attack_type for q in train])
    f=np.concatenate([q[0].fault_type for q in train])
    targets={"compromise":a=="node_compromise","other_attack":(a!="none")&(a!="node_compromise"),
             "cache":f=="report_cache_stall","other_fault":(f!="none")&(f!="report_cache_stall")}
    models={}
    for name,y in targets.items():
        assert y.any() and (~y).any()
        m=HistGradientBoostingClassifier(max_iter=100,learning_rate=.07,max_leaf_nodes=15,min_samples_leaf=35,
          l2_regularization=7,early_stopping=False,random_state=seed)
        m.fit(x,y.astype(int),sample_weight=compute_sample_weight("balanced",y))
        models[name]=m
    return models

def fuse(models,x,cols):
    p={k:m.predict_proba(x[cols])[:,1] for k,m in models.items()}
    return np.column_stack([np.maximum(p["compromise"],p["other_attack"]),np.maximum(p["cache"],p["other_fault"])])

def experiment(run,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    train=[];manifest=[]
    def record(phase,e):
        manifest.append(dict(phase=phase,condition=condition(phase),seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
    for phase in TRAIN:
        d,x,e=load(run,phase,profile);train.append((d,x));record(phase,e)
    full=list(train[0][1].columns);base=[k for k in full if not k.startswith("dyn_")]
    assert len(full)-len(base)==16
    old=V.fit_dual(train,base,run)
    dual=V.fit_dual(train,full,run)
    specialists=fit_subtypes(train,full,run)
    del train
    def scores(x):
        return {NAMES[0]:V.score_dual(old,x,base),NAMES[1]:V.score_dual(dual,x,full),NAMES[2]:fuse(specialists,x,full)}
    cal={n:[] for n in NAMES};ys=[]
    for phase in CAL:
        d,x,e=load(run,phase,profile);ys.append(d.cause.to_numpy());record(phase,e)
        for n,p in scores(x).items():cal[n].append(p)
    policies={n:V.dual_calibrate(cal[n],ys) for n in NAMES}
    calibration=[]
    for n in NAMES:
        for i,(p,y) in enumerate(zip(cal[n],ys)):
            z=V.dual_decide(p,policies[n])
            fpr=float(np.mean(z[y=="normal"]!="normal"));cross_f=float(np.mean(z[y=="fault"]=="attack"));cross_a=float(np.mean(z[y=="attack"]=="fault"))
            assert fpr<=V.BUDGET+1e-12 and max(cross_f,cross_a)<=V.CROSS+1e-12
            calibration.append(dict(run=run,model=n,condition=condition(CAL[i]),fpr=fpr,fault_as_attack=cross_f,attack_as_fault=cross_a))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(policies,indent=2))
    joblib.dump(dict(old=old,dual=dual,specialists=specialists,base=base,full=full,policies=policies),out/"model.joblib",compress=2)
    del cal,ys,d,x
    rows=[];per=[];ep=[];cm=[];reference=None
    for phase in TEST:
        d,x,e=load(run,phase,profile);record(phase,e)
        identity=d[["node_id","interval","node_type","cause","attack_type","fault_type","episode_id"]]
        if reference is None:reference=(identity.copy(),e)
        else:
            pd.testing.assert_frame_equal(reference[0],identity);assert reference[1]==e
        cond=condition(phase)
        for n,p in scores(x).items():
            z=V.dual_decide(p,policies[n]);m,t,v,c=P.evaluate(d,z,e,n,run)
            m["condition"]=cond
            for label,types,cause in (("attack_type",[a.value for a in P.ATTACKS],"attack"),("fault_type",P.FAULTS,"fault")):
                for typ in types:
                    keep=d[label].eq(typ)&d.cause.eq(cause);assert keep.any()
                    t.append(dict(run=run,model=n,family="pure_"+label,type=typ,windows=int(keep.sum()),
                        detected=float(np.mean(z[keep]!="normal")),correct=float(np.mean(z[keep]==cause)),uncertain=float(np.mean(z[keep]=="uncertain"))))
            for q in t+v:q["condition"]=cond
            rows.append(m);per+=t;ep+=v
            for i,k in enumerate(P.OUTPUTS):
                for j,l in enumerate(P.OUTPUTS):cm.append(dict(run=run,condition=cond,model=n,truth=k,predicted=l,count=int(c[i,j])))
    assert len({m["seed"] for m in manifest})==6
    (out/"manifest.json").write_text(json.dumps(dict(run=run,hours=P.HOURS,
        calibration_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),worlds=manifest),indent=2))
    for n,r in (("metrics",rows),("per_type",per),("episodes",ep),("confusion",cm)):
        pd.DataFrame(r).to_csv(out/(n+".csv"),index=False)
    print("METRICS V3\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.calibration,q.out)
