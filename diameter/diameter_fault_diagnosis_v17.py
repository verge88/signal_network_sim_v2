"""V17: risk-constrained fault attribution with independent generation evidence.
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
P,V,T,J,B,R,G=Q.P,Q.V,Q.T,Q.J,Q.B,Q.R,Q.G
RUNS=range(1,6)
FAULTS=P.FAULTS
TRAIN=B.TRAIN
CAL=B.CAL
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
MODES=("standard","weak","off","mid","transition")
CONDS=("nominal","intermittent","fast","fast_weak","fast_mid","fast_off","fast_transition")
NAMES=("Known supervised","Evidence alert","Evidence diagnosis","Constrained attribution")
BUDGET=R.RESERVE

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 180100+100*min(PHASES.index(phase),len(TRAIN)+len(CAL))+run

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

# The two change branches share a 1% incremental false-fault budget
# per truth class and CAL view. Allocate 0.5% to each, conservatively.
CHANGE_BUDGET=.005

def calibrate(items):
    policy=Old.calibrate(items)
    thresholds={"attack":policy["evidence_cause"],"uncertain":policy["evidence_cause"]}
    for p,s,y in items:
        result=Old.decide(p,s,policy)
        alert=result[Old.NAMES[1]]
        parent=result[Old.NAMES[2]]
        for k in thresholds:
            candidates=(alert==k)&(parent!="fault")
            for truth in ("attack","mixed"):
                group=y==truth
                # Budget measured against all windows of that truth class,
                # not just the predicted subclass. No fitting on TEST.
                allowed=int(np.floor(CHANGE_BUDGET*group.sum()))
                thresholds[k]=max(thresholds[k],strict_threshold(s[group&candidates],allowed))
    policy["reattribute"]=thresholds
    return policy

def decide(p,s,policy):
    result=Old.decide(p,s,policy)
    alert=result[Old.NAMES[1]]
    parent=result[Old.NAMES[2]]
    out=parent.copy()
    for k,t in policy["reattribute"].items():
        change=(alert==k)&(parent!="fault")&(s>t)
        out[change]="fault"
    # No attack/mixed hypothesis is overwritten without additional evidence.
    # An existing mixed diagnosis is never erased.
    np.testing.assert_array_equal(out=="normal",parent=="normal")
    assert np.all((out==parent)|(out=="fault"))
    assert np.all(out[parent=="mixed"]=="mixed")
    result[NAMES[3]]=out
    return result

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
    del train
    def score(z):return V.score_dual(models,z,cols)
    cal=[];domains=[]
    for phase in CAL:
        d,e=world(run,phase,profile,held);record(phase,e)
        dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        ev={a:evidence(d,a)[d.interval.ge(P.WARMUP).to_numpy()] for a in DIAG}
        for t,z in views(d,MODES):
            p=score(z)
            for a,s in ev.items():
                cal.append((p,s,dd.cause.to_numpy()));domains.append((phase,t,a))
    policy=calibrate(cal)
    calibration=[]
    for (p,s,y),(phase,t,a) in zip(cal,domains):
        result=decide(p,s,policy)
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
                if n==NAMES[3]:assert extra[truth]<=2*CHANGE_BUDGET+1e-12
            calibration.append(dict(run=run,held=held,model=n,phase=phase,sensor=t,diagnostic=a,fpr=fpr,
                                    added_attack_as_fault=extra["attack"],added_mixed_as_fault=extra["mixed"]))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(policy,indent=2))
    joblib.dump(dict(models=models,cols=cols,policy=policy,held=held),out/"model.joblib",compress=2)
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
            p=score(z)
            modes=("standard","weak","off") if phase=="test_fast" and t=="off" else ("standard","weak") if phase=="test_fast" and t=="transition" else ("standard",)
            for a in modes:
                cond=Q.condition(phase) if t=="standard" else "fast_"+t
                if a!="standard":cond+="_diag_"+a
                result=decide(p,ev[a],policy)
                if a=="off":
                    for pred in result.values():np.testing.assert_array_equal(pred,result[NAMES[0]])
                for n,pred in result.items():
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
    print("METRICS V17\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--held",choices=FAULTS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.held,q.calibration,q.out)
