"""V23: causal local interface rate and composition contrast.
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
P,V,T,J,B,R,G,Q=H.P,H.V,H.T,H.J,H.B,H.R,H.G,H.Q
FAULTS=H.FAULTS
RUNS=range(1,6)
TRAIN=B.TRAIN
BASE_CAL=B.CAL
CAL=BASE_CAL+("cal_extra_nominal","cal_extra_inter")
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
MODES=H.MODES
NAMES=("Known supervised","Robust gate","V22 matched","Local alert","Combined alert","Combined diagnosis")
BUDGET=R.RESERVE
RESERVE=.0015
CAUSE_BUDGET=.01
INTERFACES=("s6a","gx","rx","s13","other")
REPORT_COUNTS=["obs_"+k+"_count" for k in INTERFACES]
TAP_SHARES=["tap_share_"+k for k in INTERFACES]
schedule,omit_family,InterfaceTraffic=H.schedule,H.omit_family,H.InterfaceTraffic

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 240100+100*min(PHASES.index(phase),len(TRAIN)+len(CAL))+run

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


# Delayed history is causal and excludes the most recent 30 windows.
# It is not assumed to be clean; long incidents can contaminate it.
groups=Old.groups
MIN_ROLE=300
SPANS=((3,2),(8,5),(18,12))

def local_contrast(shares,rate,weights,group):
    x=np.asarray(shares,float);rate=np.asarray(rate,float);w=np.asarray(weights,float)
    valid=np.isfinite(x).all(axis=1)&(x>=0).all(axis=1)&(x.sum(axis=1)>0)&np.isfinite(rate)&(rate>0)&np.isfinite(w)&(w>0)
    x=np.where(valid[:,None],x,0.)
    x=x/np.maximum(x.sum(axis=1,keepdims=True),1e-12)
    w=np.where(valid,w,0.)
    rate=np.where(valid,rate,0.)
    mass=pd.DataFrame(x*w[:,None])
    volume=pd.DataFrame(x*rate[:,None])
    def roll(x,span,lag=0):
        v=pd.DataFrame(x)
        if lag:v=v.groupby(group,sort=False).shift(lag).fillna(0.)
        return v.groupby(group,sort=False).transform(lambda q:q.rolling(span,min_periods=1).sum()).to_numpy()
    def summary(span,lag=0):
        den=roll(w,span,lag)[:,0]
        n=roll(valid.astype(float),span,lag)[:,0]
        comp=roll(mass,span,lag)/np.maximum(den[:,None],1e-12)
        avg=roll(volume,span,lag)/np.maximum(n[:,None],1.)
        return den,n,comp,avg
    bd,bn,bp,br=summary(90,30)
    ref=(bn>=40)&(bd>=200.)
    out=[]
    for span,support in SPANS:
        den,n,p,r=summary(span)
        share=(bp-p)/np.maximum(bp,.15)
        absolute=(br-r)/np.maximum(br,1.)
        score=np.clip(np.minimum(share,absolute),0.,1.)
        ok=valid&ref&(n>=support)&(den>=60.)
        out.append(np.where(ok[:,None]&(bp>=.15),score,-1.))
    return np.stack(out,axis=1)

def local_score(d,z):
    g=groups(d)
    total=z.obs_total_messages.to_numpy(float)
    cu=z[REPORT_COUNTS].to_numpy(float)
    cw=np.where(z.valid_report.eq(1).to_numpy(),total,0.)
    tap=z[TAP_SHARES].to_numpy(float)
    tw=np.where(z.tap_available.eq(1).to_numpy(),np.expm1(z.tap_sample_count.to_numpy(float)),0.)
    tr=np.expm1(z.tap_total.to_numpy(float))
    c=local_contrast(cu,total,cw,g)
    t=local_contrast(tap,tr,tw,g)
    return c.max(axis=(1,2)),t.max(axis=(1,2)),np.minimum(c,t).max(axis=(1,2))

def strength(c,t,j,role,policy):
    margins=[]
    for name,v in (("cu",c),("tap",t),("joint",j)):
        th=np.array([policy["local"][name].get(str(k),1.) for k in role])
        margins.append(np.where(v>=0,v-th,-1.))
    return np.maximum.reduce(margins)

def with_alert(parent,s,cut):
    z=np.asarray(parent,dtype=object).copy()
    z[(z=="normal")&(s>cut)]="uncertain"
    return z

def calibrate(items,domains):
    previous=Old.calibrate([q[0]+(q[-1],) for q in items],domains)
    policy=dict(previous=previous,local={k:{} for k in ("cu","tap","joint")},extra=0.,cause=.20,attack_max=.35)
    roles=sorted(set(str(k) for _,_,_,_,role,_ in items for k in np.unique(role)))
    for role in roles:
        for old,c,t,j,r,y in items:
            group=(r==role)&(y=="normal")
            if group.sum()<MIN_ROLE:
                for q in policy["local"].values():q[role]=1.
                break
            robust=V.dual_decide(old[0][0],previous["previous"]["robust"])
            for name,v,fraction in (("cu",c,.0007),("tap",t,.0007),("joint",j,.0006)):
                q=policy["local"][name]
                q[role]=max(q.get(role,0.),H.strict_threshold(v[group&(robust=="normal")],int(np.floor(fraction*group.sum()))))
    for old,c,t,j,role,y in items:
        matched=Old.decide(*old,previous)[Old.NAMES[4]]
        normal=y=="normal"
        allowed=int(np.floor(BUDGET*normal.sum()))-int(np.sum(normal&(matched!="normal")))
        assert allowed>=0
        score=strength(c,t,j,role,policy)
        policy["extra"]=max(policy["extra"],H.strict_threshold(score[normal&(matched=="normal")],allowed))
    for old,c,t,j,role,y in items:
        matched=Old.decide(*old,previous)[Old.NAMES[4]]
        alert=with_alert(matched,strength(c,t,j,role,policy),policy["extra"])
        attack=old[0][4]
        candidate=(alert=="uncertain")&(attack>=0)&(attack<=policy["attack_max"])
        for truth in ("attack","mixed","normal"):
            group=y==truth
            budget=.001 if truth=="normal" else CAUSE_BUDGET
            policy["cause"]=max(policy["cause"],H.strict_threshold(j[candidate&group],int(np.floor(budget*group.sum()))))
    return policy

def decide(old,c,t,j,role,policy):
    prior=Old.decide(*old,policy["previous"])
    base=prior[Old.NAMES[0]];robust=prior[Old.NAMES[1]]
    matched=prior[Old.NAMES[4]]
    s=strength(c,t,j,role,policy)
    local=with_alert(robust,s,0.)
    combined=with_alert(matched,s,policy["extra"])
    pred=combined.copy();attack=old[0][4]
    candidate=(combined=="uncertain")&(attack>=0)&(attack<=policy["attack_max"])&(j>policy["cause"])
    pred[candidate]="fault"
    assert np.all((combined==matched)|((matched=="normal")&(combined=="uncertain")))
    np.testing.assert_array_equal(pred=="normal",combined=="normal")
    assert np.all(pred[combined=="attack"]=="attack") and np.all(pred[combined=="mixed"]=="mixed")
    result=dict(zip(NAMES,(base,robust,matched,local,combined,pred)))
    for v in result.values():assert set(np.unique(v)).issubset(P.OUTPUTS)
    return result

def audit_scores(run,held,phase,view,scores,y,unknown,policy):
    old,c,t,j,role=scores
    rows=[]
    for name,v in (("cu",c),("tap",t),("joint",j)):
        th=np.array([policy["local"][name].get(str(k),1.) for k in role])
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
    del train
    def score(dd,z):
        role=dd.node_type.astype(str).to_numpy()
        v21=(V.score_dual(models,z,cols),*V21.profile_score(dd,z,centers),H.tap_score(tap,z),groups(dd))
        v22=(v21,*Old.multimode_score(dd,z,modes),role)
        return v22,*local_score(dd,z),role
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
                added[truth]=float(np.mean((pred[g]=="fault")&(result[NAMES[4]][g]!="fault")))
                if n==NAMES[5]:assert added[truth]<=(.001 if truth=="normal" else CAUSE_BUDGET)+1e-12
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
    print("METRICS V23\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--held",choices=FAULTS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.held,q.calibration,q.out)
