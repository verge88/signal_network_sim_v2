"""V22: multimodal benign composition profiles and role-stratified calibration.
No new attack mechanisms; unchanged V19 physical simulation.
"""
import argparse,json,hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import diameter_fault_diagnosis_v19 as H
import diameter_fault_diagnosis_v21 as Old
from sklearn.cluster import MiniBatchKMeans
P,V,T,J,B,R,G,Q=H.P,H.V,H.T,H.J,H.B,H.R,H.G,H.Q
FAULTS=H.FAULTS
RUNS=range(1,6)
TRAIN=B.TRAIN
BASE_CAL=B.CAL
CAL=BASE_CAL+("cal_extra_nominal","cal_extra_inter")
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
MODES=H.MODES
NAMES=("Known supervised","Robust gate","V21 matched","Multimode alert","Multimode diagnosis")
BUDGET=R.RESERVE
RESERVE=.0015
CAUSE_BUDGET=.01
INTERFACES=("s6a","gx","rx","s13","other")
REPORT_COUNTS=["obs_"+k+"_count" for k in INTERFACES]
TAP_SHARES=["tap_share_"+k for k in INTERFACES]
schedule,omit_family,InterfaceTraffic=H.schedule,H.omit_family,H.InterfaceTraffic

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 230100+100*min(PHASES.index(phase),len(TRAIN)+len(CAL))+run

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


# A role's normal traffic need not be unimodal: rerouting and ordinary
# load variations can change interface composition. Fit normal modes
# from TRAIN only, without scenario metadata or node identity.
SPANS=((6,4),(18,12),(30,20))
MIN_ROLE=300
groups=Old.groups

def compositions(shares,weights,group):
    x=np.asarray(shares,float);w=np.asarray(weights,float)
    valid=np.isfinite(x).all(axis=1)&(x>=0).all(axis=1)&np.isfinite(w)&(w>0)&(x.sum(axis=1)>0)
    x=np.where(valid[:,None],x,0.)
    # Normalize by the sum of interface counts rather than noisy reported total.
    x=x/np.maximum(x.sum(axis=1,keepdims=True),1e-12)
    w=np.where(valid,w,0.)
    numerator=pd.DataFrame(x*w[:,None])
    result=[]
    for span,support in SPANS:
        den=pd.Series(w).groupby(group,sort=False).transform(lambda z:z.rolling(span,min_periods=1).sum()).to_numpy()
        count=pd.Series(valid.astype(float)).groupby(group,sort=False).transform(lambda z:z.rolling(span,min_periods=1).sum()).to_numpy()
        sums=numerator.groupby(group,sort=False).transform(lambda z:z.rolling(span,min_periods=1).sum()).to_numpy()
        mean=sums/np.maximum(den[:,None],1e-12)
        # Exclude insufficient counts, instead of treating absent observations as deficits.
        mask=valid&(count>=support)&(den>=100.)
        result.append(np.where(mask[:,None],np.sqrt(np.clip(mean,0.,1.)),np.nan))
    return np.stack(result,axis=1)

def channel_compositions(d,z):
    group=groups(d)
    total=z.obs_total_messages.to_numpy(float)
    cu=z[REPORT_COUNTS].to_numpy(float)
    cw=np.where(z.valid_report.eq(1).to_numpy(),total,0.)
    tap=z[TAP_SHARES].to_numpy(float)
    tw=np.where(z.tap_available.eq(1).to_numpy(),np.expm1(z.tap_sample_count.to_numpy(float)),0.)
    return compositions(cu,cw,group),compositions(tap,tw,group)

def fit_modes(train,seed):
    rows={}
    # CU is the common normal reference; sensor quality is handled by
    # channel-specific CAL thresholds. Use each TRAIN world once.
    seen=set()
    for d,z in train:
        key=id(d)
        if key in seen:continue
        seen.add(key)
        c,_=channel_compositions(d,z)
        g=groups(d)
        benign=d.cause.eq("normal").astype(int).groupby(g,sort=False).transform(
            lambda v:v.rolling(30,min_periods=30).sum()).eq(30).to_numpy()
        roles=d.node_type.astype(str).to_numpy()
        for role in np.unique(roles):
            v=c[(roles==role)&benign].reshape(-1,len(INTERFACES))
            v=v[np.isfinite(v).all(axis=1)]
            if len(v):rows.setdefault(str(role),[]).append(v)
    modes={}
    for role,parts in rows.items():
        v=np.concatenate(parts)
        if len(v)<MIN_ROLE:continue
        m=MiniBatchKMeans(n_clusters=8,random_state=seed,n_init=3,batch_size=1024,max_iter=100)
        m.fit(v)
        q=m.cluster_centers_
        q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
        modes[role]=q
    assert modes
    return modes

def distances(x,roles,modes):
    out=np.full(x.shape[:2],-1.)
    for role,centers in modes.items():
        idx=np.flatnonzero(roles==role)
        if not len(idx):continue
        v=x[idx]
        valid=np.isfinite(v).all(axis=2)
        q=np.where(valid[:,:,None],v,0.)
        # Hellinger distance to the nearest benign prototype.
        d=np.sqrt(np.maximum(0.,np.sum((q[:,:,None,:]-centers[None,None,:,:])**2,axis=3)/2.))
        out[idx]=np.where(valid,d.min(axis=2),-1.)
    return out

def multimode_score(d,z,modes):
    c,t=channel_compositions(d,z);roles=d.node_type.astype(str).to_numpy()
    a=distances(c,roles,modes);b=distances(t,roles,modes)
    return a.max(axis=1),b.max(axis=1),np.minimum(a,b).max(axis=1)

def role_threshold(values,roles,mask,thresholds):
    return np.array([thresholds.get(str(k),1.) for k in roles])

def profile_alert(z,c,t,roles,policy):
    # Use a variable-width object array even for fixed-width string callers.
    out=np.asarray(z,dtype=object).copy()
    cu=role_threshold(c,roles,z=="normal",policy["cu"])
    tap=role_threshold(t,roles,z=="normal",policy["tap"])
    out[(z=="normal")&((c>cu)|(t>tap))]="uncertain"
    return out

def calibrate(items,domains):
    previous=Old.calibrate([q[0]+(q[-1],) for q in items],domains)
    policy=dict(previous=previous,cu={},tap={},cause=.0,attack_max=.35)
    roles=sorted(set(str(k) for _,_,_,_,role,_ in items for k in np.unique(role)))
    for role in roles:
        for p,c,t,j,r,y in items:
            group=(r==role)&(y=="normal")
            if group.sum()<MIN_ROLE:
                policy["cu"][role]=policy["tap"][role]=1.
                break
            z=V.dual_decide(p[0],previous["robust"])
            # Global remaining budget is not allocated by arbitrary role count:
            # enforce per-role profile increment of 0.1% each channel.
            allowed=int(np.floor(.001*group.sum()))
            for name,v in (("cu",c),("tap",t)):
                policy[name][role]=max(policy[name].get(role,0.),H.strict_threshold(v[group&(z=="normal")],allowed))
    for p,c,t,j,role,y in items:
        z=profile_alert(V.dual_decide(p[0],previous["robust"]),c,t,role,policy)
        candidate=(z=="uncertain")&(p[4]>=0)&(p[4]<=policy["attack_max"])
        for truth in ("attack","mixed","normal"):
            group=y==truth
            budget=.001 if truth=="normal" else CAUSE_BUDGET
            policy["cause"]=max(policy["cause"],H.strict_threshold(j[candidate&group],int(np.floor(budget*group.sum()))))
    return policy

def decide(old,c,t,j,role,policy):
    prior=Old.decide(*old,policy["previous"])
    base=prior[Old.NAMES[0]];robust=prior[Old.NAMES[1]]
    matched=prior[Old.NAMES[4]]
    alert=profile_alert(robust,c,t,role,policy)
    pred=alert.copy()
    attack=old[4]
    candidate=(alert=="uncertain")&(attack>=0)&(attack<=policy["attack_max"])&(j>policy["cause"])
    pred[candidate]="fault"
    assert np.all((alert==robust)|((robust=="normal")&(alert=="uncertain")))
    np.testing.assert_array_equal(pred=="normal",alert=="normal")
    assert np.all(pred[alert=="attack"]=="attack") and np.all(pred[alert=="mixed"]=="mixed")
    result=dict(zip(NAMES,(base,robust,matched,alert,pred)))
    for value in result.values():assert set(np.unique(value)).issubset(P.OUTPUTS)
    return result

def audit_scores(run,held,phase,view,scores,y,unknown,policy):
    old,c,t,j,role=scores
    rows=[]
    for name,v,th in (("cu",c,role_threshold(c,role,None,policy["cu"])),
                      ("tap",t,role_threshold(t,role,None,policy["tap"])),
                      ("joint",j,np.full(len(j),policy["cause"]))):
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
    centers=Old.fit_profile(train)
    modes=fit_modes(train,run)
    del train
    def score(dd,z):
        old=(V.score_dual(models,z,cols),*Old.profile_score(dd,z,centers),H.tap_score(tap,z),groups(dd))
        return old,*multimode_score(dd,z,modes),dd.node_type.astype(str).to_numpy()
    cal=[];domains=[]
    for phase in CAL:
        d,e=world(run,phase,profile,held);record(phase,e)
        dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        for t,z in H.views(d,MODES):
            cal.append((*score(dd,z),dd.cause.to_numpy()));domains.append((phase,t))
    policy=calibrate(cal,domains)
    calibration=[];audit=[]
    for item,(phase,t) in zip(cal,domains):
        old,c,tap_s,j,role,y=item;result=decide(old,c,tap_s,j,role,policy)
        audit+=audit_scores(run,held,phase,t,item[:-1],y,np.zeros(len(y),dtype=bool),policy)
        for n,pred in result.items():
            fpr=float(np.mean(pred[y=="normal"]!="normal"))
            enforced=n!=NAMES[0] or phase in BASE_CAL
            if enforced:assert fpr<=BUDGET+1e-12
            if n==NAMES[1]:assert fpr<=RESERVE+1e-12
            added={}
            for truth in ("attack","mixed","normal"):
                g=y==truth
                added[truth]=float(np.mean((pred[g]=="fault")&(result[NAMES[3]][g]!="fault")))
                if n==NAMES[4]:assert added[truth]<=(.001 if truth=="normal" else CAUSE_BUDGET)+1e-12
            calibration.append(dict(run=run,held=held,model=n,phase=phase,sensor=t,fpr=fpr,enforced=enforced,
                added_attack_as_fault=added["attack"],added_mixed_as_fault=added["mixed"],added_normal_as_fault=added["normal"]))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(dict(policy=policy,centers=centers,modes={k:v.tolist() for k,v in modes.items()}),indent=2))
    joblib.dump(dict(models=models,tap=tap,cols=cols,policy=policy,centers=centers,modes=modes,held=held),out/"model.joblib",compress=2)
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
    print("METRICS V22\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--held",choices=FAULTS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.held,q.calibration,q.out)
