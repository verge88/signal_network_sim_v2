"""V13: expanded domain and role-conditioned conservative anomaly gates.
Defensive simulator evaluation; no new attack mechanisms.
"""
import argparse,json,hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import diameter_fault_diagnosis_v12 as L
P,V,T,J,B,R,G=L.P,L.V,L.T,L.J,L.B,L.R,L.G
RUNS=range(1,11)
TRAIN=B.TRAIN
BASE_CAL=B.CAL
CAL=BASE_CAL+("cal_extra_nominal","cal_extra_inter")
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
NAMES=("Reserve matched","Expanded global","Expanded role")
MODES=("standard","weak","off","mid","transition")
CONDS=("nominal","intermittent","fast","fast_weak","fast_mid","fast_off","fast_transition")
BUDGET=R.RESERVE
MIN_NORMAL=300

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 140100+100*min(PHASES.index(phase),len(TRAIN)+len(CAL))+run

def condition(phase):return J.condition(phase)

def world(run,phase,profile):
    config=P.S.SimulationConfig(seed=seed_for(run,phase),duration_hours=P.HOURS)
    P.S.apply_external_calibration(config,str(profile))
    events,attacks,normals=P.schedule(config)
    sim=R.MultiTapSimulator(config,events,attacks,normals)
    kind={"nominal":G.AuditedConstant,"intermittent":G.AuditedIntermittent,"fast":G.AuditedFast}[condition(phase)]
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
    assert set(d.loc[f,"fault_type"])==set(P.FAULTS)
    print("WORLD",run,phase,config.seed,len(d),d.cause.value_counts().to_dict(),flush=True)
    return d,events

def scores(models,x,cols):
    return L.base_scores(models,x,cols)[0]

def threshold(s):
    s=np.asarray(s,float)
    if not len(s) or not np.isfinite(s).all():raise ValueError("invalid calibration scores")
    k=int(np.floor(BUDGET*len(s)))
    return float(np.sort(s)[len(s)-k-1])

def fit_gates(items,base):
    """items are (scores, truth, configured node role), CAL only."""
    global_gate=max([base["gate"]]+[threshold(V.gate(p)[y=="normal"]) for p,y,role in items])
    roles=sorted(set(str(k) for _,_,role in items for k in np.unique(role)))
    gates={};support={}
    for k in roles:
        samples=[V.gate(p)[(y=="normal")&(role==k)] for p,y,role in items]
        support[k]=[int(len(s)) for s in samples]
        if min(support[k])<MIN_NORMAL:gates[k]=global_gate
        else:gates[k]=max([base["gate"]]+[threshold(s) for s in samples])
    return dict(global_gate=global_gate,role_gates=gates,support=support,base_gate=base["gate"])

def decide(p,roles,base,gates):
    z=V.dual_decide(p,base)
    s=V.gate(p)
    g=z.copy();g[s<=gates["global_gate"]]="normal"
    h=z.copy()
    th=np.array([gates["role_gates"].get(str(k),gates["global_gate"]) for k in roles])
    h[s<=th]="normal"
    for pred in (g,h):
        assert np.all((pred==z)|(pred=="normal"))
    return dict(zip(NAMES,(z,g,h)))

def experiment(run,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    manifest=[];sensor=[]
    def record(phase,e):
        manifest.append(dict(phase=phase,condition=condition(phase),seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
    def views(d,phase,modes):
        x=pd.concat([V.extract(d),T.dynamics(d)],axis=1)
        keep=d.interval.ge(P.WARMUP)
        for t in modes:
            z=R.view(d,x,t).loc[keep].reset_index(drop=True)
            sensor.append(dict(run=run,phase=phase,condition=condition(phase),sensor=t,
                available=float(z.tap_available.mean()),mean_sample_count=float(np.expm1(z.tap_sample_count.astype(float)).mean())))
            yield t,z
    train=[]
    for phase in TRAIN:
        d,e=world(run,phase,profile);record(phase,e);dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        for t,z in views(d,phase,MODES[:3]):train.append((dd,z))
    cols=list(train[0][1].columns)
    models=T.fit_subtypes(train,cols,run)
    del train
    cal=[];domains=[]
    for phase in CAL:
        d,e=world(run,phase,profile);record(phase,e);dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        for t,z in views(d,phase,MODES):
            cal.append((scores(models,z,cols),dd.cause.to_numpy(),dd.node_type.astype(str).to_numpy()))
            domains.append((phase,t))
    ids=[i for i,(phase,t) in enumerate(domains) if phase in BASE_CAL and t in MODES[:3]]
    base=G.reserve([cal[i][0] for i in ids],[cal[i][1] for i in ids])
    gates=fit_gates(cal,base)
    calibration=[]
    for i,(p,y,role) in enumerate(cal):
        for n,pred in decide(p,role,base,gates).items():
            fpr=float(np.mean(pred[y=="normal"]!="normal"))
            enforced=n!=NAMES[0] or i in ids
            if enforced:assert fpr<=BUDGET+1e-12
            if n==NAMES[2]:
                for k in np.unique(role):
                    m=(y=="normal")&(role==k)
                    if m.any() and min(gates["support"][str(k)])>=MIN_NORMAL:
                        assert np.mean(pred[m]!="normal")<=BUDGET+1e-12
            calibration.append(dict(run=run,model=n,phase=domains[i][0],sensor=domains[i][1],
                enforced=enforced,target_fpr=BUDGET,fpr=fpr,
                fault_as_attack=float(np.mean(pred[y=="fault"]=="attack")),
                attack_as_fault=float(np.mean(pred[y=="attack"]=="fault"))))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(dict(base=base,gates=gates),indent=2))
    joblib.dump(dict(models=models,cols=cols,base=base,gates=gates),out/"model.joblib",compress=2)
    del cal
    rows=[];per=[];ep=[];cm=[];byrole=[];reference=None
    for phase in TEST:
        d,e=world(run,phase,profile);record(phase,e);test=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        identity=test[["node_id","interval","node_type","cause","attack_type","fault_type","episode_id"]]
        if reference is None:reference=(identity.copy(),e)
        else:pd.testing.assert_frame_equal(reference[0],identity);assert reference[1]==e
        role=test.node_type.astype(str).to_numpy()
        for t,z in views(d,phase,MODES if phase=="test_fast" else ("standard",)):
            cond=condition(phase) if t=="standard" else "fast_"+t
            result=decide(scores(models,z,cols),role,base,gates)
            for n,pred in result.items():
                m,tables,episodes,c=P.evaluate(test,pred,e,n,run)
                m["refined_fraction"]=float(np.mean(pred!=result[NAMES[0]]))
                m.update(J.operational(test,pred));m["condition"]=cond
                B.episode_conflict(test,pred,episodes)
                m["exclusive_episode_recall"]=float(np.mean([q["exclusive_correct"] for q in episodes]))
                m["conflicting_episode_rate"]=float(np.mean([q["wrong_confirmed"] for q in episodes]))
                for label,types,cause in (("attack_type",[a.value for a in P.ATTACKS],"attack"),("fault_type",P.FAULTS,"fault")):
                    for typ in types:
                        k=test[label].eq(typ)&test.cause.eq(cause);assert k.any()
                        tables.append(dict(run=run,model=n,family="pure_"+label,type=typ,windows=int(k.sum()),
                            detected=float(np.mean(pred[k]!="normal")),correct=float(np.mean(pred[k]==cause)),uncertain=float(np.mean(pred[k]=="uncertain"))))
                for q in tables+episodes:q["condition"]=cond
                rows.append(m);per+=tables;ep+=episodes
                for i,k in enumerate(P.OUTPUTS):
                    for j,l in enumerate(P.OUTPUTS):cm.append(dict(run=run,condition=cond,model=n,truth=k,predicted=l,count=int(c[i,j])))
                for k in np.unique(role):
                    normal=(role==k)&test.cause.eq("normal").to_numpy()
                    abnormal=(role==k)&test.cause.ne("normal").to_numpy()
                    byrole.append(dict(run=run,model=n,condition=cond,role=k,normal_windows=int(normal.sum()),abnormal_windows=int(abnormal.sum()),
                        fpr=float(np.mean(pred[normal]!="normal")) if normal.any() else np.nan,
                        anomaly_recall=float(np.mean(pred[abnormal]!="normal")) if abnormal.any() else np.nan))
    assert len({m["seed"] for m in manifest})==9
    (out/"manifest.json").write_text(json.dumps(dict(run=run,hours=P.HOURS,
        calibration_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),worlds=manifest),indent=2))
    for n,r in (("metrics",rows),("per_type",per),("episodes",ep),("confusion",cm),("sensor",sensor),("roles",byrole)):
        pd.DataFrame(r).to_csv(out/(n+".csv"),index=False)
    print("METRICS V13\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.calibration,q.out)
