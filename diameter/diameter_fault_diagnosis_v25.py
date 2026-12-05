"""V25: persistent empirical-tail profiles and node-stratified calibration.
No new attack mechanisms; unchanged V19 physical simulation.
"""
import argparse,json,hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import diameter_fault_diagnosis_v19 as H
import diameter_fault_diagnosis_v22 as Old
import diameter_fault_diagnosis_v21 as V21
import diameter_fault_diagnosis_v23 as V23
import diameter_fault_diagnosis_v24 as V24
P,V,T,J,B,R,G,Q=H.P,H.V,H.T,H.J,H.B,H.R,H.G,H.Q
FAULTS=H.FAULTS
RUNS=range(1,6)
TRAIN=B.TRAIN
BASE_CAL=B.CAL
CAL=BASE_CAL+("cal_extra_nominal","cal_extra_inter")
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
MODES=H.MODES
NAMES=("Known supervised","V22 matched","Split gate","V24 matched","Tail alert","Node robust alert","Node robust diagnosis")
BUDGET=R.RESERVE
RESERVE=.0015
CAUSE_BUDGET=.01
INTERFACES=("s6a","gx","rx","s13","other")
REPORT_COUNTS=["obs_"+k+"_count" for k in INTERFACES]
TAP_SHARES=["tap_share_"+k for k in INTERFACES]
schedule,omit_family,InterfaceTraffic=H.schedule,H.omit_family,H.InterfaceTraffic

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 260100+100*min(PHASES.index(phase),len(TRAIN)+len(CAL))+run

def world(run,phase,profile,held):
    config=P.S.SimulationConfig(seed=seed_for(run,phase),duration_hours=P.HOURS)
    P.S.apply_external_calibration(config,str(profile))
    events,attacks,normals=schedule(config)
    if phase not in TEST:events=omit_family(events,held)
    sim=R.MultiTapSimulator(config,events,attacks,normals)
    mode=Q.condition(phase)
    sim.traffic_gen=InterfaceTraffic(sim.topology,config,sim,mode)
    # Cache stalls no longer exist; keep one report-generation engine in every view.
    sim.cu_engine=G.AuditedConstant(sim.topology,config,sim)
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


# Use unchanged supervised gate from matched V24.
groups=Old.groups
ML_BUDGET=V24.ML_BUDGET
PROFILE_BUDGET=BUDGET-ML_BUDGET
MIN_ROLE=300
MIN_NODE=300
DISABLED=20.
CHANNELS=("cu","tap","joint")
FRACTIONS=(.40,.20,.40)
NODE_BUDGET=.003

def tail_scores(values,reference):
    """Conservative empirical upper-tail rarity; missing is -1.
    Reference is sorted benign TRAIN observations only; ties stay common."""
    v=np.asarray(values,float);out=np.full(len(v),-1.)
    if len(reference)<MIN_ROLE:return out
    keep=np.isfinite(v)&(v>=0)
    pos=np.searchsorted(reference,v[keep],side="left")
    out[keep]=-np.log10((len(reference)-pos+1.)/(len(reference)+1.))
    return out

def fit_reference(train,modes):
    parts={}
    for d,z in train:
        role=d.node_type.astype(str).to_numpy();g=groups(d)
        # Exclude histories touching abnormal TRAIN windows.
        clean=d.cause.eq("normal").astype(int).groupby(g,sort=False).transform(
            lambda v:v.rolling(120,min_periods=120).sum()).eq(120).to_numpy()
        absolute=Old.multimode_score(d,z,modes)
        local=V23.local_score(d,z)
        for family,signals in (("global",absolute),("local",local)):
            for name,v in zip(CHANNELS,signals):
                for k in np.unique(role):
                    q=v[clean&(role==k)&np.isfinite(v)&(v>=0)]
                    if len(q):parts.setdefault((family,name,str(k)),[]).append(q)
    result={k:np.sort(np.concatenate(v)) for k,v in parts.items() if sum(map(len,v))>=MIN_ROLE}
    assert result
    return result

def persistent(v,g):
    """At least half of recent valid observations must be rare.
    No instantaneous maximum; reset on node/gap, require current valid."""
    valid=np.isfinite(v)&(v>=0)
    x=pd.Series(np.where(valid,v,np.nan))
    out=[]
    for span,support in ((5,3),(10,6),(20,12)):
        q=x.groupby(g,sort=False).transform(lambda a:a.rolling(span,min_periods=support).median()).to_numpy()
        out.append(np.where(valid&np.isfinite(q),q,-1.))
    return np.maximum.reduce(out)

def rarity(absolute,local,role,g,reference):
    scores=[]
    for name,c,l in zip(CHANNELS,absolute,local):
        a=np.full(len(role),-1.);b=a.copy()
        for k in np.unique(role):
            idx=role==k
            a[idx]=tail_scores(c[idx],reference.get(("global",name,str(k)),[]))
            b[idx]=tail_scores(l[idx],reference.get(("local",name,str(k)),[]))
        # Persistent global novelty or simultaneous global/local rarity.
        # Neither mechanism can infer a missing channel as evidence.
        scores.append(np.maximum(persistent(a,g),np.minimum(a,b)))
    return tuple(scores)

def threshold_vector(role,thresholds):
    return np.array([thresholds.get(str(k),DISABLED) for k in role])

def profile_alert(parent,signals,role,thresholds):
    z=np.asarray(parent,dtype=object).copy()
    exceed=np.zeros(len(z),dtype=bool)
    for name,v in zip(CHANNELS,signals):
        exceed|=v>threshold_vector(role,thresholds[name])
    z[(z=="normal")&exceed]="uncertain"
    return z

def calibrate(items,domains):
    previous=V24.calibrate([q[0]+(q[-1],) for q in items],domains)
    policy=dict(previous=previous,role={k:{} for k in CHANNELS},node={k:{} for k in CHANNELS},cause=0.,attack_max=.35)
    roles=sorted(set(str(k) for _,_,role,_,_ in items for k in np.unique(role)))
    for role in roles:
        for old,signals,r,node,y in items:
            mask=(r==role)&(y=="normal")
            if mask.sum()<MIN_ROLE:
                for q in policy["role"].values():q[role]=DISABLED
                break
            z=V24.split_decide(old[0][0][0][0],previous["split"])
            for name,v,frac in zip(CHANNELS,signals,FRACTIONS):
                q=policy["role"][name]
                q[role]=max(q.get(role,0.),H.strict_threshold(v[mask&(z=="normal")],int(np.floor(PROFILE_BUDGET*frac*mask.sum()))))
    policy["node"]={k:dict(v) for k,v in policy["role"].items()}
    # Learn no node identifier or per-node threshold. Increase role threshold
    # to the worst supported normal node in each CAL view.
    for old,signals,r,node,y in items:
        z=V24.split_decide(old[0][0][0][0],previous["split"])
        for n in np.unique(node):
            mask=(node==n)&(y=="normal")
            if mask.sum()<MIN_NODE:continue
            k=str(r[mask][0])
            assert (r[mask]==k).all()
            for name,v,frac in zip(CHANNELS,signals,FRACTIONS):
                q=policy["node"][name]
                q[k]=max(q.get(k,DISABLED),H.strict_threshold(v[mask&(z=="normal")],int(np.floor(NODE_BUDGET*frac*mask.sum()))))
    for old,signals,r,node,y in items:
        z=profile_alert(V24.split_decide(old[0][0][0][0],previous["split"]),signals,r,policy["node"])
        attack=old[0][0][0][4]
        candidate=(z=="uncertain")&(attack>=0)&(attack<=policy["attack_max"])
        for truth in ("attack","mixed","normal"):
            group=y==truth
            budget=.001 if truth=="normal" else CAUSE_BUDGET
            policy["cause"]=max(policy["cause"],H.strict_threshold(signals[2][candidate&group],int(np.floor(budget*group.sum()))))
    return policy

def decide(old,signals,role,node,policy):
    prior=V24.decide(*old,policy["previous"])
    split=prior[V24.NAMES[3]]
    role_alert=profile_alert(split,signals,role,policy["role"])
    node_alert=profile_alert(split,signals,role,policy["node"])
    pred=node_alert.copy();attack=old[0][0][0][4]
    candidate=(node_alert=="uncertain")&(attack>=0)&(attack<=policy["attack_max"])&(signals[2]>policy["cause"])
    pred[candidate]="fault"
    assert np.all((role_alert==split)|((split=="normal")&(role_alert=="uncertain")))
    assert np.all((node_alert==role_alert)|(node_alert==split))
    np.testing.assert_array_equal(pred=="normal",node_alert=="normal")
    assert np.all(pred[node_alert=="attack"]=="attack") and np.all(pred[node_alert=="mixed"]=="mixed")
    result=dict(zip(NAMES,(prior[V24.NAMES[0]],prior[V24.NAMES[1]],split,prior[V24.NAMES[5]],role_alert,node_alert,pred)))
    for v in result.values():assert set(np.unique(v)).issubset(P.OUTPUTS)
    return result

def audit_scores(run,held,phase,view,scores,y,unknown,policy):
    old,signals,role,node=scores
    rows=[]
    for name,v in zip(CHANNELS,signals):
        th=threshold_vector(role,policy["node"][name])
        for r in np.unique(role):
            for kind,mask in (("normal",y=="normal"),("unknown_pure",unknown&(y=="fault")),("unknown_mixed",unknown&(y=="mixed"))):
                mask=mask&(role==r)
                if not mask.any():continue
                u=v[mask];valid=u[u>=0]
                rows.append(dict(run=run,held=held,phase=phase,view=view,role=r,channel=name,truth=kind,
                    threshold=float(th[mask][0]),n=len(u),available=float(np.mean(u>=0)),exceed=float(np.mean(u>th[mask])),
                    median=float(np.median(valid)) if len(valid) else np.nan,
                    q95=float(np.quantile(valid,.95)) if len(valid) else np.nan,
                    maximum=float(np.max(valid)) if len(valid) else np.nan))
    return rows

def experiment(run,held,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    manifest=[];train=[]
    def record(phase,e):
        manifest.append(dict(phase=phase,seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
    for phase in TRAIN:
        d,e=world(run,phase,profile,held);record(phase,e)
        dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        for t,z in H.views(d,MODES[:3]):train.append((dd,z))
    cols=list(train[0][1].columns)
    models=V.fit_dual(train,cols,run)
    tap=H.fit_tap(train,run)
    centers=V21.fit_profile(train)
    modes=Old.fit_modes(train,run)
    tail_reference=fit_reference(train,modes)
    del train
    def score(dd,z):
        role=dd.node_type.astype(str).to_numpy()
        v21=(V.score_dual(models,z,cols),*V21.profile_score(dd,z,centers),H.tap_score(tap,z),groups(dd))
        v22=(v21,*Old.multimode_score(dd,z,modes),role)
        v23=(v22,*V23.local_score(dd,z),role)
        v24=(v23,*V24.channel_accumulation(dd,z,modes),role)
        signals=rarity(v22[1:4],v23[1:4],role,groups(dd),tail_reference)
        return v24,signals,role,dd.node_id.to_numpy()
    cal=[];domains=[]
    for phase in CAL:
        d,e=world(run,phase,profile,held);record(phase,e)
        dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        for t,z in H.views(d,MODES):
            cal.append((*score(dd,z),dd.cause.to_numpy()));domains.append((phase,t))
    policy=calibrate(cal,domains)
    calibration=[];audit=[]
    for item,(phase,t) in zip(cal,domains):
        old,signals,role,node,y=item;result=decide(old,signals,role,node,policy)
        audit+=audit_scores(run,held,phase,t,item[:-1],y,np.zeros(len(y),dtype=bool),policy)
        for n,pred in result.items():
            fpr=float(np.mean(pred[y=="normal"]!="normal"))
            enforced=n!=NAMES[0] or phase in BASE_CAL
            if enforced:assert fpr<=BUDGET+1e-12
            if n==NAMES[2]:assert fpr<=ML_BUDGET+1e-12
            if n==NAMES[5]:
                for nid in np.unique(node):
                    q=(node==nid)&(y=="normal")
                    if q.sum()>=MIN_NODE:assert np.mean((pred[q]!="normal")&(result[NAMES[2]][q]=="normal"))<=NODE_BUDGET+1e-12
            added={}
            for truth in ("attack","mixed","normal"):
                g=y==truth
                added[truth]=float(np.mean((pred[g]=="fault")&(result[NAMES[5]][g]!="fault")))
                if n==NAMES[6]:assert added[truth]<=(.001 if truth=="normal" else CAUSE_BUDGET)+1e-12
            calibration.append(dict(run=run,held=held,model=n,phase=phase,sensor=t,fpr=fpr,enforced=enforced,
                added_attack_as_fault=added["attack"],added_mixed_as_fault=added["mixed"],added_normal_as_fault=added["normal"],
                attack_gate=policy["previous"]["split"]["attack_gate"],fault_gate=policy["previous"]["split"]["fault_gate"]))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(dict(policy=policy,centers=centers,modes={k:v.tolist() for k,v in modes.items()}),indent=2))
    joblib.dump(dict(models=models,tap=tap,cols=cols,policy=policy,centers=centers,modes=modes,reference=tail_reference,held=held),out/"model.joblib",compress=2)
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
        active=pure.copy()
        if held==H.NEW_FAULT:
            active=np.zeros(len(dd),dtype=bool)
            for ev in e:
                if ev.fault==held and ev.attack=="none":
                    k=dd.episode_id.eq(ev.eid).to_numpy()
                    active[k]=[H.outage_active(Q.condition(phase),int(i)-ev.start) for i in dd.loc[k,"interval"]]
        assert active.any() and np.all(~active|pure)
        for t,z in H.views(d,MODES if phase=="test_fast" else ("standard",)):
            cond=Q.condition(phase) if t=="standard" else "fast_"+t
            scores=score(dd,z)
            result=decide(*scores,policy)
            audit+=audit_scores(run,held,phase,t,scores,y,unknown,policy)
            for n,pred in result.items():
                m,_,ep,c=H.evaluate(dd,pred,e,n,run)
                m.update(J.operational(dd,pred));B.episode_conflict(dd,pred,ep)
                pure_ep=[q for q in ep if q["fault"]==held and q["cause"]=="fault"]
                mixed_ep=[q for q in ep if q["fault"]==held and q["cause"]=="mixed"]
                assert len(pure_ep)==3 and len(mixed_ep)==1
                m.update(held=held,condition=cond,known_recall=float(np.mean(pred[known]!="normal")),
                    unknown_recall=float(np.mean(pred[unknown]!="normal")),
                    unknown_pure_recall=float(np.mean(pred[pure]!="normal")),
                    unknown_active_pure_recall=float(np.mean(pred[active]!="normal")),
                    unknown_active_pure_fault_recall=float(np.mean(pred[active]=="fault")),
                    unknown_mixed_recall=float(np.mean(pred[mixed]!="normal")),
                    unknown_pure_fault_recall=float(np.mean(pred[pure]=="fault")),
                    unknown_mixed_correct=float(np.mean(pred[mixed]=="mixed")),
                    unknown_pure_as_attack=float(np.mean(pred[pure]=="attack")),
                    unknown_uncertain=float(np.mean(pred[unknown]=="uncertain")),
                    unknown_windows=int(unknown.sum()),
                    unknown_episode_recall=float(np.mean([q["detected"] for q in pure_ep+mixed_ep])),
                    unknown_episode_correct=float(np.mean([q["exclusive_correct"] for q in pure_ep+mixed_ep])),
                    pure_episode_recall=float(np.mean([q["detected"] for q in pure_ep])),
                    pure_episode_correct=float(np.mean([q["exclusive_correct"] for q in pure_ep])))
                rows.append(m)
                for q in ep:q.update(held=held,condition=cond,unknown=q["fault"]==held)
                episodes+=ep
                for i,k in enumerate(P.OUTPUTS):
                    for j,l in enumerate(P.OUTPUTS):cm.append(dict(run=run,held=held,model=n,condition=cond,truth=k,predicted=l,count=int(c[i,j])))
    assert len({m["seed"] for m in manifest})==9
    assert all(e["fault"]!=held for m in manifest if m["phase"] not in TEST for e in m["episodes"])
    (out/"manifest.json").write_text(json.dumps(dict(run=run,held=held,hours=P.HOURS,calibration_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),worlds=manifest),indent=2))
    for n,r in (("metrics",rows),("episodes",episodes),("confusion",cm),("score_audit",audit)):
        pd.DataFrame(r).to_csv(out/(n+".csv"),index=False)
    print("METRICS V25\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--held",choices=FAULTS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.held,q.calibration,q.out)
