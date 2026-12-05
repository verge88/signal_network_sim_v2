"""V15: leave one entire technical fault family out of TRAIN and CAL.
Offline defensive simulator evaluation. Unknown mechanism detection is
distinct from correctly attributing it to a technical fault.
"""
import argparse,json,hashlib
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
import diameter_fault_diagnosis_v13 as Q
P,V,T,J,B,R,G=Q.P,Q.V,Q.T,Q.J,Q.B,Q.R,Q.G
RUNS=range(1,6)
FAULTS=P.FAULTS
TRAIN=B.TRAIN
CAL=B.CAL
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
MODES=("standard","weak","off","mid","transition")
CONDS=("nominal","intermittent","fast","fast_weak","fast_mid","fast_off","fast_transition")
NAMES=("Known supervised","Benign novelty","Hybrid")
BUDGET=R.RESERVE

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 160100+100*min(PHASES.index(phase),len(TRAIN)+len(CAL))+run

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
    events,attacks,normals=P.schedule(config)
    if phase not in TEST:events=omit_family(events,held)
    sim=R.MultiTapSimulator(config,events,attacks,normals)
    kind={"nominal":G.AuditedConstant,"intermittent":G.AuditedIntermittent,"fast":G.AuditedFast}[Q.condition(phase)]
    sim.cu_engine=kind(sim.topology,config,sim)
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

def views(d,modes):
    x=pd.concat([V.extract(d),T.dynamics(d)],axis=1)
    keep=d.interval.ge(P.WARMUP)
    for t in modes:yield t,R.view(d,x,t).loc[keep].reset_index(drop=True)

def finite(x,med):
    x=np.asarray(x,float)
    return np.where(np.isfinite(x),x,med)

def fit_novelty(train,cols,seed):
    x=pd.concat([z.loc[d.cause.eq("normal"),cols] for d,z in train],ignore_index=True)
    x=x.replace([np.inf,-np.inf],np.nan)
    med=x.median().fillna(0.).to_numpy()
    a=finite(x,med)
    # Missingness is an observable feature; do not make missing numeric values into fault truth.
    missing=x.isna().to_numpy(dtype=float)
    a=np.column_stack([a,missing])
    m=IsolationForest(n_estimators=160,max_samples=512,max_features=.8,random_state=seed,n_jobs=2)
    m.fit(a)
    return m,med

def novelty_score(model,med,x,cols):
    a=x[cols].to_numpy(dtype=float);missing=~np.isfinite(a)
    return -model.score_samples(np.column_stack([finite(a,med),missing.astype(float)]))

def calibrate(items):
    ps=[p for p,s,y in items];ys=[y for p,s,y in items]
    base=G.reserve(ps,ys)
    def gate(budget,kind):
        return max(P.anomaly_threshold(V.gate(p) if kind=="supervised" else s,y,budget)
                   for p,s,y in items)
    return dict(base=base,novelty=gate(BUDGET,"novelty"),
                hybrid_supervised=max(base["gate"],gate(BUDGET/2,"supervised")),
                hybrid_novelty=gate(BUDGET/2,"novelty"))

def decide(p,s,policy):
    supervised=V.dual_decide(p,policy["base"])
    novelty=np.full(len(s),"normal",dtype=object)
    novelty[s>policy["novelty"]]="uncertain"
    hybrid=V.dual_decide(p,dict(policy["base"],gate=policy["hybrid_supervised"]))
    hybrid[(hybrid=="normal")&(s>policy["hybrid_novelty"])]="uncertain"
    return dict(zip(NAMES,(supervised,novelty,hybrid)))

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
    novel,med=fit_novelty(train,cols,run)
    del train
    def score(z):return V.score_dual(models,z,cols),novelty_score(novel,med,z,cols)
    cal=[];domains=[]
    for phase in CAL:
        d,e=world(run,phase,profile,held);record(phase,e)
        dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        for t,z in views(d,MODES):
            cal.append((*score(z),dd.cause.to_numpy()));domains.append((phase,t))
    policy=calibrate(cal)
    calibration=[]
    for (p,s,y),(phase,t) in zip(cal,domains):
        for n,pred in decide(p,s,policy).items():
            fpr=float(np.mean(pred[y=="normal"]!="normal"))
            assert fpr<=BUDGET+1e-12
            calibration.append(dict(run=run,held=held,model=n,phase=phase,sensor=t,fpr=fpr))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(policy,indent=2))
    joblib.dump(dict(models=models,novelty=novel,median=med,cols=cols,policy=policy,held=held),out/"model.joblib",compress=2)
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
        for t,z in views(d,MODES if phase=="test_fast" else ("standard",)):
            cond=Q.condition(phase) if t=="standard" else "fast_"+t
            for n,pred in decide(*score(z),policy).items():
                m,_,ep,c=P.evaluate(dd,pred,e,n,run)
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
    print("METRICS V15\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--held",choices=FAULTS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.held,q.calibration,q.out)
