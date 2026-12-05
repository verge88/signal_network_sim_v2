"""V26: structural selective interface attenuation with joint-channel corroboration.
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
import diameter_fault_diagnosis_v25 as V25
P,V,T,J,B,R,G,Q=H.P,H.V,H.T,H.J,H.B,H.R,H.G,H.Q
FAULTS=H.FAULTS
RUNS=range(1,6)
TRAIN=B.TRAIN
BASE_CAL=B.CAL
CAL=BASE_CAL+("cal_extra_nominal","cal_extra_inter")
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
MODES=H.MODES
NAMES=("Known supervised","Split gate","V22 matched","V25 matched","Structural alert","Structural diagnosis")
BUDGET=R.RESERVE
RESERVE=.0015
CAUSE_BUDGET=.01
INTERFACES=("s6a","gx","rx","s13","other")
REPORT_COUNTS=["obs_"+k+"_count" for k in INTERFACES]
TAP_SHARES=["tap_share_"+k for k in INTERFACES]
schedule,omit_family,InterfaceTraffic=H.schedule,H.omit_family,H.InterfaceTraffic

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 270100+100*min(PHASES.index(phase),len(TRAIN)+len(CAL))+run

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


# No held-family samples used to build the structural alternative.
# The alternative is a mechanistic prior: one interface loses a fraction
# of traffic while the ratios of the remaining interfaces stay similar.
groups=Old.groups
ML_BUDGET=V24.ML_BUDGET
PROFILE_BUDGET=BUDGET-ML_BUDGET
MIN_ROLE=300
CHANNELS=("cu","tap","joint")
FRACTIONS=(.35,.15,.50)
MIN_SHARE=.15

def benign_templates(modes):
    """Expand benign modes by convex interpolations in probability space.
    Ordinary transitions between normal modes should not be anomalies."""
    out={}
    for role,root in modes.items():
        p=np.asarray(root,float)**2
        p=p/np.maximum(p.sum(axis=1,keepdims=True),1e-12)
        q=[p]
        for frac in (.25,.5,.75):
            q.append((frac*p[:,None,:]+(1-frac)*p[None,:,:]).reshape(-1,p.shape[1]))
        out[role]=np.unique(np.round(np.concatenate(q),8),axis=0)
        out[role]/=out[role].sum(axis=1,keepdims=True)
    return out

def structural_distance(x,templates):
    """x: square-root composition per window and span.
    For each candidate interface i compare benign and selectively
    attenuated fits. The fitted share is observed, not injected strength.
    Improvement is zero for ordinary changes in aggregate load."""
    x=np.asarray(x,float);p=np.asarray(templates,float)
    assert x.ndim==2 and p.ndim==2 and x.shape[1]==p.shape[1]
    result=np.full(x.shape,-1.)
    keep=np.isfinite(x).all(axis=1)
    if not keep.any() or not len(p):return result
    idx=np.flatnonzero(keep)
    root=np.sqrt(p)
    # Chunk to limit memory, independent of order.
    for off in range(0,len(idx),512):
        ii=idx[off:off+512];u=x[ii];obs=u*u
        base=np.sqrt(np.maximum(0.,np.min(np.sum((u[:,None,:]-root[None,:,:])**2,axis=2)/2.,axis=1)))
        for k in range(p.shape[1]):
            eligible=(p[:,k]>=MIN_SHARE)&(p[:,k]<.999)
            if not eligible.any():continue
            pp=p[eligible]
            cur=obs[:,k,None]
            drop=(pp[None,:,k]-cur)/np.maximum(pp[None,:,k],1e-12)
            # Other interface proportions must be compatible with a benign mode.
            factor=(1.-cur)/np.maximum(1.-pp[None,:,k],1e-12)
            alt=pp[None,:,:]*factor[:,:,None]
            alt[:,:,k]=cur
            dist=np.sqrt(np.maximum(0.,np.sum((u[:,None,:]-np.sqrt(np.clip(alt,0.,1.)))**2,axis=2)/2.))
            gain=np.maximum(0.,base[:,None]-dist)
            # Reward explained deviation and degree of selective decline.
            score=np.where(drop>=.05,gain*np.sqrt(np.clip(drop,0.,1.)),0.)
            result[ii,k]=score.max(axis=1)
    return result

def structural_score(d,z,templates):
    cu,tap=Old.channel_compositions(d,z)
    role=d.node_type.astype(str).to_numpy()
    a=np.full(cu.shape,-1.);b=a.copy()
    for k in np.unique(role):
        if str(k) not in templates:continue
        idx=role==k;pr=templates[str(k)]
        for t in range(cu.shape[1]):
            a[idx,t,:]=structural_distance(cu[idx,t,:],pr)
            b[idx,t,:]=structural_distance(tap[idx,t,:],pr)
    # Match both the candidate interface and the observation span.
    return a.max(axis=(1,2)),b.max(axis=(1,2)),np.minimum(a,b).max(axis=(1,2))

def profile_alert(parent,signals,role,thresholds):
    z=np.asarray(parent,dtype=object).copy()
    exceed=np.zeros(len(z),dtype=bool)
    for name,v in zip(CHANNELS,signals):
        th=np.array([thresholds[name].get(str(k),1.) for k in role])
        exceed|=v>th
    z[(z=="normal")&exceed]="uncertain"
    return z

def calibrate(items,domains):
    previous=V25.calibrate([q[0]+(q[-1],) for q in items],domains)
    policy=dict(previous=previous,profile={k:{} for k in CHANNELS},cause=0.,attack_max=.35)
    roles=sorted(set(str(k) for _,_,role,_,_ in items for k in np.unique(role)))
    for role in roles:
        for old,signals,r,node,y in items:
            mask=(r==role)&(y=="normal")
            if mask.sum()<MIN_ROLE:
                for q in policy["profile"].values():q[role]=1.
                break
            split=V25.decide(*old,previous)[V25.NAMES[2]]
            for name,v,frac in zip(CHANNELS,signals,FRACTIONS):
                q=policy["profile"][name]
                q[role]=max(q.get(role,0.),H.strict_threshold(v[mask&(split=="normal")],int(np.floor(PROFILE_BUDGET*frac*mask.sum()))))
    for old,signals,r,node,y in items:
        split=V25.decide(*old,previous)[V25.NAMES[2]]
        z=profile_alert(split,signals,r,policy["profile"])
        attack=old[0][0][0][0][4]
        candidate=(z=="uncertain")&(attack>=0)&(attack<=policy["attack_max"])
        for truth in ("attack","mixed","normal"):
            group=y==truth
            budget=.001 if truth=="normal" else CAUSE_BUDGET
            policy["cause"]=max(policy["cause"],H.strict_threshold(signals[2][candidate&group],int(np.floor(budget*group.sum()))))
    return policy

def decide(old,signals,role,node,policy):
    prior=V25.decide(*old,policy["previous"])
    split=prior[V25.NAMES[2]]
    alert=profile_alert(split,signals,role,policy["profile"])
    pred=alert.copy();attack=old[0][0][0][0][4]
    candidate=(alert=="uncertain")&(attack>=0)&(attack<=policy["attack_max"])&(signals[2]>policy["cause"])
    pred[candidate]="fault"
    assert np.all((alert==split)|((split=="normal")&(alert=="uncertain")))
    np.testing.assert_array_equal(pred=="normal",alert=="normal")
    assert np.all(pred[alert=="attack"]=="attack") and np.all(pred[alert=="mixed"]=="mixed")
    result=dict(zip(NAMES,(prior[V25.NAMES[0]],split,prior[V25.NAMES[1]],prior[V25.NAMES[6]],alert,pred)))
    for v in result.values():assert set(np.unique(v)).issubset(P.OUTPUTS)
    return result

def audit_scores(run,held,phase,view,scores,y,unknown,policy):
    old,signals,role,node=scores
    rows=[]
    for name,v in zip(CHANNELS,signals):
        th=np.array([policy["profile"][name].get(str(k),1.) for k in role])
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
    tail_reference=V25.fit_reference(train,modes)
    templates=benign_templates(modes)
    del train
    def score(dd,z):
        role=dd.node_type.astype(str).to_numpy()
        v21=(V.score_dual(models,z,cols),*V21.profile_score(dd,z,centers),H.tap_score(tap,z),groups(dd))
        v22=(v21,*Old.multimode_score(dd,z,modes),role)
        v23=(v22,*V23.local_score(dd,z),role)
        v24=(v23,*V24.channel_accumulation(dd,z,modes),role)
        signals=V25.rarity(v22[1:4],v23[1:4],role,groups(dd),tail_reference)
        node=dd.node_id.to_numpy()
        v25=(v24,signals,role,node)
        return v25,structural_score(dd,z,templates),role,node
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
            if n==NAMES[1]:assert fpr<=ML_BUDGET+1e-12
            added={}
            for truth in ("attack","mixed","normal"):
                g=y==truth
                added[truth]=float(np.mean((pred[g]=="fault")&(result[NAMES[4]][g]!="fault")))
                if n==NAMES[5]:assert added[truth]<=(.001 if truth=="normal" else CAUSE_BUDGET)+1e-12
            calibration.append(dict(run=run,held=held,model=n,phase=phase,sensor=t,fpr=fpr,enforced=enforced,
                added_attack_as_fault=added["attack"],added_mixed_as_fault=added["mixed"],added_normal_as_fault=added["normal"],
                attack_gate=policy["previous"]["previous"]["split"]["attack_gate"],fault_gate=policy["previous"]["previous"]["split"]["fault_gate"]))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(dict(policy=policy,centers=centers,modes={k:v.tolist() for k,v in modes.items()}),indent=2))
    joblib.dump(dict(models=models,tap=tap,cols=cols,policy=policy,centers=centers,modes=modes,reference=tail_reference,templates=templates,held=held),out/"model.joblib",compress=2)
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
    print("METRICS V26\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--held",choices=FAULTS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.held,q.calibration,q.out)
