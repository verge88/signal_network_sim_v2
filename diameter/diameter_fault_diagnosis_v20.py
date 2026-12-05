"""V20: benign interface-share profile, expanded calibration, held-out faults.
No new attack mechanisms; unchanged V19 physical simulation.
"""
import argparse,json,hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import diameter_fault_diagnosis_v19 as H
P,V,T,J,B,R,G,Q=H.P,H.V,H.T,H.J,H.B,H.R,H.G,H.Q
FAULTS=H.FAULTS
RUNS=range(1,6)
TRAIN=B.TRAIN
BASE_CAL=B.CAL
CAL=BASE_CAL+("cal_extra_nominal","cal_extra_inter")
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
MODES=H.MODES
NAMES=("Known supervised","Robust gate","Profile alert","Profile diagnosis")
BUDGET=R.RESERVE
RESERVE=.0015
CAUSE_BUDGET=.01
INTERFACES=("s6a","gx","rx","s13","other")
REPORT_COUNTS=["obs_"+k+"_count" for k in INTERFACES]
TAP_SHARES=["tap_share_"+k for k in INTERFACES]
schedule,omit_family,InterfaceTraffic=H.schedule,H.omit_family,H.InterfaceTraffic

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 210100+100*min(PHASES.index(phase),len(TRAIN)+len(CAL))+run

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


def fit_profile(train):
    """Normal TRAIN only. Role strata, not learned node IDs or scenario flags."""
    frames=[]
    for d,z in train:
        keep=d.cause.eq("normal")&z.valid_report.eq(1)&z.obs_total_messages.gt(0)
        q=z.loc[keep,REPORT_COUNTS].div(z.loc[keep,"obs_total_messages"],axis=0)
        q=q.replace([np.inf,-np.inf],np.nan).dropna()
        q["role"]=d.loc[q.index,"node_type"].astype(str)
        frames.append(q)
    x=pd.concat(frames,ignore_index=True)
    assert len(x)>0
    centers={}
    for role,g in x.groupby("role"):
        if len(g)>=300:centers[str(role)]=g[REPORT_COUNTS].median().tolist()
    centers["__default__"]=x[REPORT_COUNTS].median().tolist()
    assert all(np.isfinite(v).all() and max(v)>=.15 for v in centers.values())
    return centers

def share_deficits(shares,weights,group,center):
    """Current and trailing 3/12/30-window weighted means, all causal.
    Missing current observations are unavailable even if history exists.
    No baseline updates from anomalous TEST traffic.
    """
    x=np.asarray(shares,float);w=np.asarray(weights,float)
    valid=np.isfinite(x).all(axis=1)&np.isfinite(w)&(w>0)
    w=np.where(valid,w,0.)
    numerator=pd.DataFrame(np.where(valid[:,None],x,0.)*w[:,None])
    result=[]
    for span,support in ((1,1),(3,2),(12,5),(30,12)):
        den=pd.Series(w).groupby(group,sort=False).transform(lambda z:z.rolling(span,min_periods=1).sum()).to_numpy()
        count=pd.Series(valid.astype(float)).groupby(group,sort=False).transform(lambda z:z.rolling(span,min_periods=1).sum()).to_numpy()
        sums=numerator.groupby(group,sort=False).transform(lambda z:z.rolling(span,min_periods=1).sum()).to_numpy()
        mean=sums/np.maximum(den[:,None],1e-12)
        deficit=(center-mean)/np.maximum(center,.15)
        mask=valid&(count>=support)&(den>=8.)
        result.append(np.where(mask[:,None]&(center>=.15),np.clip(deficit,0.,1.),-1.))
    return np.stack(result,axis=1)

def profile_score(d,z,centers):
    roles=d.node_type.astype(str).to_numpy()
    center=np.array([centers.get(k,centers["__default__"]) for k in roles])
    node=d.node_id.to_numpy();t=d.interval.to_numpy()
    group=np.cumsum(np.r_[True,(node[1:]!=node[:-1])|(t[1:]!=t[:-1]+1)])
    total=z.obs_total_messages.to_numpy(float)
    cu=z[REPORT_COUNTS].to_numpy(float)/np.maximum(total[:,None],1.)
    cw=np.where(z.valid_report.eq(1).to_numpy(),total,0.)
    tap=z[TAP_SHARES].to_numpy(float)
    tw=np.where(z.tap_available.eq(1).to_numpy(),np.expm1(z.tap_sample_count.to_numpy(float)),0.)
    c=share_deficits(cu,cw,group,center)
    a=share_deficits(tap,tw,group,center)
    # Agreement must refer to the same interface AND trailing window.
    score=np.maximum(c,a).max(axis=(1,2))
    joint=np.minimum(c,a).max(axis=(1,2))
    return score,joint

def calibrate(items,domains):
    """All policies frozen before TEST; per-view empirical constraints."""
    ids=[i for i,(phase,t) in enumerate(domains) if phase in BASE_CAL]
    base=G.reserve([items[i][0] for i in ids],[items[i][-1] for i in ids])
    robust=max([base["gate"]]+[P.anomaly_threshold(V.gate(p),y,RESERVE) for p,s,j,a,y in items])
    gate=dict(base,gate=robust)
    profile=0.
    for p,s,j,a,y in items:
        z=V.dual_decide(p,gate);normal=y=="normal"
        allowed=int(np.floor(BUDGET*normal.sum()))-int(np.sum(normal&(z!="normal")))
        assert allowed>=0
        profile=max(profile,H.strict_threshold(s[normal&(z=="normal")],allowed))
    # Strong corroboration, and a low independent traffic attack score.
    # This is a conservative fault hypothesis, not proof of no attack.
    cause=profile
    for p,s,j,a,y in items:
        z=V.dual_decide(p,gate)
        z[(z=="normal")&(s>profile)]="uncertain"
        candidate=(z=="uncertain")&(a>=0)&(a<=.35)
        for truth in ("attack","mixed","normal"):
            group=y==truth
            budget=.001 if truth=="normal" else CAUSE_BUDGET
            allowed=int(np.floor(budget*group.sum()))
            cause=max(cause,H.strict_threshold(j[candidate&group],allowed))
    return dict(base=base,robust=gate,profile=profile,cause=cause,attack_max=.35)

def decide(p,s,j,a,policy):
    base=V.dual_decide(p,policy["base"])
    robust=V.dual_decide(p,policy["robust"])
    alert=robust.copy();alert[(robust=="normal")&(s>policy["profile"])]="uncertain"
    pred=alert.copy()
    candidate=(alert=="uncertain")&(a>=0)&(a<=policy["attack_max"])&(j>policy["cause"])
    pred[candidate]="fault"
    assert np.all((robust==base)|(robust=="normal"))
    assert np.all((alert==robust)|((robust=="normal")&(alert=="uncertain")))
    np.testing.assert_array_equal(pred=="normal",alert=="normal")
    assert np.all(pred[alert=="attack"]=="attack") and np.all(pred[alert=="mixed"]=="mixed")
    return dict(zip(NAMES,(base,robust,alert,pred)))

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
    centers=fit_profile(train)
    del train
    def score(dd,z):return V.score_dual(models,z,cols),*profile_score(dd,z,centers),H.tap_score(tap,z)
    cal=[];domains=[]
    for phase in CAL:
        d,e=world(run,phase,profile,held);record(phase,e)
        dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        for t,z in H.views(d,MODES):
            cal.append((*score(dd,z),dd.cause.to_numpy()));domains.append((phase,t))
    policy=calibrate(cal,domains)
    calibration=[]
    for item,(phase,t) in zip(cal,domains):
        p,s,j,a,y=item;result=decide(p,s,j,a,policy)
        for n,pred in result.items():
            fpr=float(np.mean(pred[y=="normal"]!="normal"))
            enforced=n!=NAMES[0] or phase in BASE_CAL
            if enforced:assert fpr<=BUDGET+1e-12
            if n==NAMES[1]:assert fpr<=RESERVE+1e-12
            added={}
            for truth in ("attack","mixed","normal"):
                g=y==truth
                added[truth]=float(np.mean((pred[g]=="fault")&(result[NAMES[2]][g]!="fault")))
                if n==NAMES[3]:assert added[truth]<=(.001 if truth=="normal" else CAUSE_BUDGET)+1e-12
            calibration.append(dict(run=run,held=held,model=n,phase=phase,sensor=t,fpr=fpr,enforced=enforced,
                added_attack_as_fault=added["attack"],added_mixed_as_fault=added["mixed"],added_normal_as_fault=added["normal"]))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(dict(policy=policy,centers=centers),indent=2))
    joblib.dump(dict(models=models,tap=tap,cols=cols,policy=policy,centers=centers,held=held),out/"model.joblib",compress=2)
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
    for n,r in (("metrics",rows),("episodes",episodes),("confusion",cm)):
        pd.DataFrame(r).to_csv(out/(n+".csv"),index=False)
    print("METRICS V20\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--held",choices=FAULTS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.held,q.calibration,q.out)
