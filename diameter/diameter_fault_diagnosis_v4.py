"""v4: separate joint evidence, causal temporal aggregation, held-out cache condition.
Offline synthetic diagnostic experiment. No new attack mechanism.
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
RUNS=range(1,6)
TRAIN=T.TRAIN
CAL=T.CAL
TEST=T.TEST+("test_fast",)
PHASES=TRAIN+CAL+TEST
NAMES=("Subtype matched","Joint evidence","Temporal joint")
CONDS=("nominal","intermittent","fast")
MIXED_FP=.10

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 99100+100*min(PHASES.index(phase),5)+run

def condition(phase):
    return "fast" if phase=="test_fast" else T.condition(phase)

class FastRefreshControl(P.FaultControl):
    """Held-out synthetic cache fault variation, never TRAIN/CAL."""
    def __init__(self,topo,config,owner):
        super().__init__(topo,config,owner)
        self.refresh_rng=np.random.default_rng(config.seed+870000)
    def poll_slave(self,master_id,slave_id,true_traffic,node,interval_idx):
        f=self.owner.active_faults.get(slave_id)
        if f is not None and f.fault=="report_cache_stall":
            if slave_id not in self.cached or self.refresh_rng.random()<.35:
                self.cached[slave_id]=self._honest_report(true_traffic)
        return super().poll_slave(master_id,slave_id,true_traffic,node,interval_idx)

def world(run,phase,profile):
    config=P.S.SimulationConfig(seed=seed_for(run,phase),duration_hours=P.HOURS)
    P.S.apply_external_calibration(config,str(profile))
    events,attacks,normals=P.schedule(config)
    sim=P.FaultSimulator(config,events,attacks,normals)
    if condition(phase)=="intermittent":sim.cu_engine=T.IntermittentControl(sim.topology,config,sim)
    if condition(phase)=="fast":sim.cu_engine=FastRefreshControl(sim.topology,config,sim)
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

def fit_joint(train,cols,seed):
    x=pd.concat([q[1][cols] for q in train],ignore_index=True)
    y=np.concatenate([q[0].cause.eq("mixed").to_numpy() for q in train])
    assert y.any() and (~y).any()
    m=HistGradientBoostingClassifier(max_iter=100,learning_rate=.07,max_leaf_nodes=15,min_samples_leaf=35,
        l2_regularization=7,early_stopping=False,random_state=seed)
    return m.fit(x,y.astype(int),sample_weight=compute_sample_weight("balanced",y))

def groups(d):
    assert not d.duplicated(["node_id","interval"]).any()
    assert d[["node_id","interval"]].equals(d[["node_id","interval"]].sort_values(["node_id","interval"]))
    return (d.node_id.ne(d.node_id.shift())|d.interval.ne(d.interval.shift()+1)).cumsum()

def temporal(d,p):
    # Current and preceding four windows only; reset at node/gap.
    g=groups(d)
    return pd.DataFrame(p,index=d.index).groupby(g,sort=False).transform(
        lambda s:s.rolling(5,min_periods=1).mean()).to_numpy()

def joint_gate(p):
    return p.max(axis=1)

def decide(p,policy):
    a,f,j=p.T
    alert=joint_gate(p)>policy["gate"]
    out=np.full(len(p),"normal",dtype=object)
    out[alert]="uncertain"
    # Direct joint evidence must corroborate at least moderate evidence
    # of each cause; no hard override based on one head alone.
    mixed=(j>=policy["joint_high"])&(a>=policy["support"])&(f>=policy["support"])
    pure_a=(a>=policy["attack_high"])&(f<=policy["fault_low"])&(j<policy["joint_high"])
    pure_f=(f>=policy["fault_high"])&(a<=policy["attack_low"])&(j<policy["joint_high"])
    out[alert&pure_a]="attack";out[alert&pure_f]="fault";out[alert&mixed]="mixed"
    return out

def mixed_error(z,y):
    return max(float(np.mean(z[y=="attack"]=="mixed")),float(np.mean(z[y=="fault"]=="mixed")))

def calibrate(ps,ys):
    ys=[np.asarray(y) for y in ys]
    g=V.robust_gate([joint_gate(p) for p in ps],ys)
    best=None
    for a in (.35,.55,.75,.9,1.01):
        for f in (.35,.55,.75,.9,1.01):
            for j in (.35,.55,.75,.9,1.01):
                for frac in (.45,.85):
                    for support in (.2,.45):
                        policy=dict(gate=g,attack_high=a,fault_high=f,
                            attack_low=min(a*frac,.49),fault_low=min(f*frac,.49),
                            joint_high=j,support=support)
                        zs=[decide(p,policy) for p in ps]
                        if any(mixed_error(z,y)>MIXED_FP+1e-12 for z,y in zip(zs,ys)):continue
                        q=V.quality(zs,ys)
                        if q is not None and (best is None or q>best[0]):best=(q,policy)
    assert best is not None
    return best[1]

def operational(d,z):
    # Evaluate false confirmation windows and false notice starts.
    # Three consecutive abnormal windows, irrespective of cause.
    g=groups(d);alert=pd.Series(z!="normal",index=d.index)
    confirm=alert.groupby(g,sort=False).transform(lambda s:s.rolling(3,min_periods=3).sum()).eq(3)
    starts=confirm&~confirm.groupby(g,sort=False).shift(1,fill_value=False)
    normal=d.cause.eq("normal")
    node_days=len(d)*15/86400
    return dict(confirmed_normal_fpr=float(confirm[normal].mean()),
        false_notices_per_node_day=float((starts&normal).sum()/node_days),
        pure_attack_as_mixed=float(np.mean(z[d.cause.eq("attack")]=="mixed")),
        pure_fault_as_mixed=float(np.mean(z[d.cause.eq("fault")]=="mixed")),
        mixed_as_attack=float(np.mean(z[d.cause.eq("mixed")]=="attack")),
        mixed_as_fault=float(np.mean(z[d.cause.eq("mixed")]=="fault")))

def experiment(run,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    train=[];manifest=[]
    def record(phase,e):
        manifest.append(dict(phase=phase,condition=condition(phase),seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
    for phase in TRAIN:
        d,x,e=load(run,phase,profile);train.append((d,x));record(phase,e)
    full=list(train[0][1].columns)
    specialists=T.fit_subtypes(train,full,run)
    joint=fit_joint(train,full,run)
    del train
    def scores(d,x):
        p=T.fuse(specialists,x,full)
        q=np.column_stack([p,joint.predict_proba(x[full])[:,1]])
        return {NAMES[0]:p,NAMES[1]:q,NAMES[2]:temporal(d,q)}
    cal={n:[] for n in NAMES};ys=[]
    for phase in CAL:
        d,x,e=load(run,phase,profile);ys.append(d.cause.to_numpy());record(phase,e)
        for n,p in scores(d,x).items():cal[n].append(p)
    policies={NAMES[0]:V.dual_calibrate(cal[NAMES[0]],ys)}
    for n in NAMES[1:]:policies[n]=calibrate(cal[n],ys)
    def decision(n,p):
        return (V.dual_decide if n==NAMES[0] else decide)(p,policies[n])
    calibration=[]
    for n in NAMES:
        for i,(p,y) in enumerate(zip(cal[n],ys)):
            z=decision(n,p)
            fpr=float(np.mean(z[y=="normal"]!="normal"));cross_f=float(np.mean(z[y=="fault"]=="attack"));cross_a=float(np.mean(z[y=="attack"]=="fault"))
            mix=mixed_error(z,y)
            assert fpr<=V.BUDGET+1e-12 and max(cross_f,cross_a)<=V.CROSS+1e-12
            if n!=NAMES[0]:assert mix<=MIXED_FP+1e-12
            calibration.append(dict(run=run,model=n,condition=condition(CAL[i]),fpr=fpr,fault_as_attack=cross_f,attack_as_fault=cross_a,pure_as_mixed_max=mix))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(policies,indent=2))
    joblib.dump(dict(specialists=specialists,joint=joint,full=full,policies=policies),out/"model.joblib",compress=2)
    del cal,ys,d,x
    rows=[];per=[];ep=[];cm=[];reference=None
    for phase in TEST:
        d,x,e=load(run,phase,profile);record(phase,e)
        identity=d[["node_id","interval","node_type","cause","attack_type","fault_type","episode_id"]]
        if reference is None:reference=(identity.copy(),e)
        else:
            pd.testing.assert_frame_equal(reference[0],identity);assert reference[1]==e
        cond=condition(phase)
        for n,p in scores(d,x).items():
            z=decision(n,p);m,t,v,c=P.evaluate(d,z,e,n,run)
            m.update(operational(d,z));m["condition"]=cond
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
    print("METRICS V4\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.calibration,q.out)
