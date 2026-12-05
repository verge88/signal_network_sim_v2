"""v12: episode-consistent causal temporal evidence with a frozen anomaly gate.
Offline defensive diagnostic study. No new attack mechanisms.
"""
import argparse,json,hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import diameter_fault_diagnosis as P
import diameter_fault_diagnosis_v2 as V
import diameter_fault_diagnosis_v3 as T
import diameter_fault_diagnosis_v4 as J
import diameter_fault_diagnosis_v5 as B
import diameter_fault_diagnosis_v8 as R
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

RUNS=range(1,11)
TRAIN=B.TRAIN
CAL=B.CAL
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
NAMES=("Reserve matched","Temporal evidence","Episode-consistent temporal")
CONDS=("nominal","intermittent","fast","fast_weak","fast_mid","fast_off","fast_transition",
       "fast_off_diag_weak","fast_off_diag_off","fast_transition_diag_weak")
BASE_VIEWS=(("standard","standard"),("weak","standard"),("off","standard"))
AUG_VIEWS=BASE_VIEWS+(("standard","weak"),("weak","weak"),("off","weak"),
                      ("standard","off"),("weak","off"),("off","off"))

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 130100+100*min(PHASES.index(phase),6)+run

def condition(phase):return J.condition(phase)

import diameter_fault_diagnosis_v9 as G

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

def diagnostic(d,mode):
    return G.diagnostic(d,mode)

def hard_masks(d):
    comp=d.attack_type.eq("node_compromise").to_numpy()
    cache=d.fault_type.eq("report_cache_stall").to_numpy()
    y=d.cause.to_numpy()
    return [(y=="attack")&comp,(y=="fault")&cache,(y=="mixed")&(comp|cache)]

def fit_refiner(train,cols,seed):
    # TRAIN labels select relevant samples only; no such filtering on CAL/TEST.
    xs=[];ys=[]
    for d,x in train:
        mask=np.logical_or.reduce(hard_masks(d))
        xs.append(x.loc[mask,cols]);ys.append(d.loc[mask,"cause"].to_numpy())
    x=pd.concat(xs,ignore_index=True);y=np.concatenate(ys)
    assert set(y)==set(P.CLASSES[1:])
    m=HistGradientBoostingClassifier(max_iter=100,learning_rate=.07,max_leaf_nodes=15,min_samples_leaf=25,
        l2_regularization=7,early_stopping=False,random_state=seed)
    return m.fit(x,y,sample_weight=compute_sample_weight("balanced",y))

def base_scores(models,x,cols):
    h={k:m.predict_proba(x[cols])[:,1] for k,m in models.items()}
    p=np.column_stack([np.maximum(h["compromise"],h["other_attack"]),np.maximum(h["cache"],h["other_fault"])])
    hard=np.maximum(h["compromise"],h["cache"])
    other=np.maximum(h["other_attack"],h["other_fault"])
    return p,hard,other

def payload(z,models,refs,base,full):
    p,h,o=base_scores(models,z,base)
    usable=(z.diag_available.eq(1)&z.diag_availability_20.ge(.5)).to_numpy()
    return p,h,o,usable,{}

def refine(z,h,o,usable,candidate,confidence,policy):
    out=z.copy()
    if not policy["enabled"]:return out
    # Gate frozen: no new alerts; unchanged on diagnostic unavailability.
    m=(z!="normal")&usable&(h>=policy["dominance"]*o)&(confidence>=policy["confidence"])
    if policy["scope"]=="uncertain":m&=z=="uncertain"
    out[m]=candidate[m]
    return out

def cause_f1(z,y):
    return float(np.mean([2*np.sum((y==k)&(z==k))/max(1,np.sum(y==k)+np.sum(z==k)) for k in P.CLASSES[1:]]))

def calibration_policy(items):
    # Calibration records already contain frozen base decisions. Constraints
    # protect direct cross-errors, false mixed decisions, and overall F1.
    disabled=dict(enabled=False,dominance=1.,confidence=1.01,scope="uncertain")
    ref=[]
    for item in items:
        z,h,o,u,k,c,y,masks=item
        ref.append((cause_f1(z,y),J.mixed_error(z,y)))
    def quality(policy):
        vals=[];overall=[]
        for item,(base_f1,base_mix) in zip(items,ref):
            z,h,o,u,k,c,y,masks=item
            pred=refine(z,h,o,u,k,c,policy)
            assert np.array_equal(pred=="normal",z=="normal")
            if max(np.mean(pred[y=="fault"]=="attack"),np.mean(pred[y=="attack"]=="fault"))>V.CROSS+1e-12:return None
            if J.mixed_error(pred,y)>base_mix+.02+1e-12:return None
            f1=cause_f1(pred,y)
            if f1<base_f1-.005-1e-12:return None
            vals.append(float(np.mean([np.mean(pred[m]==y[m]) for m in masks if m.any()])))
            overall.append(f1)
        return (min(vals),float(np.mean(vals)),min(overall),float(np.mean(overall)))
    best=(quality(disabled),disabled)
    assert best[0] is not None
    for dominance in (.75,1.,1.25,1.5):
        for confidence in (.6,.75,.9,.95):
            for scope in ("uncertain","all"):
                policy=dict(enabled=True,dominance=dominance,confidence=confidence,scope=scope)
                q=quality(policy)
                if q is not None and q>best[0]:best=(q,policy)
    return best[1]


def temporal_counts(z,p,node,interval,frozen,horizon):
    """Count high head scores in trailing, contiguous abnormal windows.
    Neither labels, future windows nor another node enter the calculation.
    A normal decision or an interval gap resets the history.
    """
    z=np.asarray(z);p=np.asarray(p);node=np.asarray(node);interval=np.asarray(interval)
    if horizon<1 or p.shape!=(len(z),2) or len(node)!=len(z) or len(interval)!=len(z):
        raise ValueError("invalid temporal inputs")
    alert=z!="normal"
    high=(p>=np.array([frozen["attack_high"],frozen["fault_high"]]))&alert[:,None]
    counts=high.astype(np.int16)
    contiguous=alert.copy()
    for lag in range(1,min(horizon,len(z))):
        contiguous[lag:] &= ((node[lag:]==node[:-lag])&
                             (interval[lag:]-interval[:-lag]==lag)&alert[:-lag])
        contiguous[:lag]=False
        counts[lag:]+=high[:-lag]*contiguous[lag:,None]
    return counts

def temporal_decide(z,counts,policy):
    out=z.copy()
    if not policy["enabled"]:return out
    a,f=counts.T
    minimum=policy["votes"]
    candidate=np.full(len(z),"uncertain",dtype=object)
    candidate[(a>=minimum)&(f==0)]="attack"
    candidate[(f>=minimum)&(a==0)]="fault"
    candidate[(a>=minimum)&(f>=minimum)]="mixed"
    change=(z=="uncertain")&(candidate!="uncertain")
    if policy["scope"]=="mixed_upgrade":
        change|=np.isin(z,["attack","fault"])&(candidate=="mixed")
    out[change]=candidate[change]
    return out

def temporal_policy(items,frozen):
    """Select on CAL only; disabled is a valid candidate.
    Protect each quality view and optimize worst/mean balanced cause recall.
    """
    disabled=dict(enabled=False,horizon=1,votes=1,scope="uncertain")
    def score(predictions):
        worst=[];overall=[]
        for pred,(z,p,node,interval,y,masks) in zip(predictions,items):
            if not np.array_equal(pred=="normal",z=="normal"):raise AssertionError("gate changed")
            if max(np.mean(pred[y=="fault"]=="attack"),np.mean(pred[y=="attack"]=="fault"))>V.CROSS+1e-12:return None
            if J.mixed_error(pred,y)>J.mixed_error(z,y)+.01+1e-12:return None
            f1=cause_f1(pred,y)
            if f1<cause_f1(z,y)-.002-1e-12:return None
            # Include all causes and the difficult compromise/cache/mixed groups.
            groups=[y==k for k in P.CLASSES[1:]]+list(masks)
            worst.append(float(np.mean([np.mean(pred[m]==y[m]) for m in groups if m.any()])))
            overall.append(f1)
        return (min(worst),float(np.mean(worst)),min(overall),float(np.mean(overall)))
    best=(score([item[0] for item in items]),disabled)
    assert best[0] is not None
    for horizon in (3,5,9):
        counts=[temporal_counts(z,p,node,interval,frozen,horizon)
                for z,p,node,interval,y,masks in items]
        for votes in (1,2,3):
            for scope in ("uncertain","mixed_upgrade"):
                policy=dict(enabled=True,horizon=horizon,votes=votes,scope=scope)
                q=score([temporal_decide(item[0],count,policy) for item,count in zip(items,counts)])
                if q is not None and q>best[0]:best=(q,policy)
    return best[1]


def stable_decide(z,counts,node,interval,policy):
    """Causal persistence check for proposed refinements; no episode IDs."""
    raw=temporal_decide(z,counts,policy)
    if not policy["enabled"]:return raw
    node=np.asarray(node);interval=np.asarray(interval)
    # Require the proposed cause to persist before changing a label.
    # Raw proposals are not recursively fed back.
    ready=np.ones(len(z),dtype=bool)
    for lag in range(1,policy["persistence"]):
        ready[:lag]=False
        ready[lag:]&=(node[lag:]==node[:-lag])&(interval[lag:]-interval[:-lag]==lag)&(raw[lag:]==raw[:-lag])
    out=z.copy()
    out[ready]=raw[ready]
    return out

def episode_quality(pred,y,eid):
    """CAL or retrospective evaluation only; same 3-window rule as V11."""
    pred=np.asarray(pred);y=np.asarray(y);eid=np.asarray(eid)
    episodes=np.unique(eid[eid>=0])
    if not len(episodes):raise ValueError("no calibration episodes")
    if len(pred)<3:return 0.,0.
    valid=(eid[2:]>=0)&(eid[2:]==eid[1:-1])&(eid[2:]==eid[:-2])
    typed=valid&(pred[2:]==pred[1:-1])&(pred[2:]==pred[:-2])&np.isin(pred[2:],P.CLASSES[1:])
    right=np.unique(eid[2:][typed&(pred[2:]==y[2:])])
    wrong=np.unique(eid[2:][typed&(pred[2:]!=y[2:])])
    return len(np.setdiff1d(right,wrong))/len(episodes),len(wrong)/len(episodes)

def stable_policy(items,frozen):
    disabled=dict(enabled=False,horizon=1,votes=1,scope="uncertain",persistence=1)
    reference=[(episode_quality(z,y,eid),cause_f1(z,y),J.mixed_error(z,y))
               for z,p,node,interval,y,masks,eid in items]
    def score(predictions):
        balance=[];f1s=[];exclusive=[];conflict=[]
        for pred,item,ref in zip(predictions,items,reference):
            z,p,node,interval,y,masks,eid=item
            (base_ex,base_conf),base_f1,base_mix=ref
            if not np.array_equal(pred=="normal",z=="normal"):raise AssertionError("gate changed")
            if max(np.mean(pred[y=="fault"]=="attack"),np.mean(pred[y=="attack"]=="fault"))>V.CROSS+1e-12:return None
            if J.mixed_error(pred,y)>base_mix+.01+1e-12:return None
            f1=cause_f1(pred,y)
            if f1<base_f1-.002-1e-12:return None
            ex,co=episode_quality(pred,y,eid)
            if ex<base_ex-1e-12 or co>base_conf+1e-12:return None
            groups=[y==k for k in P.CLASSES[1:]]+list(masks)
            balance.append(float(np.mean([np.mean(pred[m]==y[m]) for m in groups if m.any()])))
            f1s.append(f1);exclusive.append(ex);conflict.append(co)
        return (min(balance),float(np.mean(balance)),min(exclusive),-max(conflict),min(f1s),float(np.mean(f1s)))
    best=(score([item[0] for item in items]),disabled)
    assert best[0] is not None
    for horizon in (3,5,9):
        counts=[temporal_counts(z,p,node,interval,frozen,horizon)
                for z,p,node,interval,y,masks,eid in items]
        for votes in (1,2,3):
            for scope in ("uncertain","mixed_upgrade"):
                for persistence in (1,2,3):
                    policy=dict(enabled=True,horizon=horizon,votes=votes,scope=scope,persistence=persistence)
                    q=score([stable_decide(item[0],count,item[2],item[3],policy)
                             for item,count in zip(items,counts)])
                    if q is not None and q>best[0]:best=(q,policy)
    return best[1]

def experiment(run,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    manifest=[];sensor=[]
    def record(phase,e):
        manifest.append(dict(phase=phase,condition=condition(phase),seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
    def views(d,x,modes,keep):
        traffic={m:R.view(d,x,m).loc[keep].reset_index(drop=True) for m in set(t for t,_ in modes)}
        diag={m:diagnostic(d,m).loc[keep].reset_index(drop=True) for m in set(a for _,a in modes)}
        for t,a in modes:
            z=pd.concat([traffic[t],diag[a]],axis=1)
            assert z.columns.is_unique
            yield t,a,z
    def sensor_record(phase,t,a,z):
        sensor.append(dict(run=run,phase=phase,condition=condition(phase),sensor=t,diagnostic=a,
            available=float(z.tap_available.mean()),diag_available=float(z.diag_available.mean()),
            mean_sample_count=float(np.expm1(z.tap_sample_count.astype(float)).mean())))
    train=[]
    for phase in TRAIN:
        d,e=world(run,phase,profile);x=pd.concat([V.extract(d),T.dynamics(d)],axis=1);record(phase,e)
        keep=d.interval.ge(P.WARMUP);dd=d.loc[keep].reset_index(drop=True)
        for t,a,z in views(d,x,AUG_VIEWS,keep):
            sensor_record(phase,t,a,z)
            if a=="standard":train.append((dd,z))
    full=list(train[0][1].columns);base=[k for k in full if not k.startswith("diag_")]
    assert len(full)-len(base)==13
    models=T.fit_subtypes(train,base,run)
    refs={}
    del train
    def scores(z):return payload(z,models,refs,base,full)
    cal=[];ys=[];domains=[];masks=[];keys=[];eids=[]
    for phase in CAL:
        d,e=world(run,phase,profile);x=pd.concat([V.extract(d),T.dynamics(d)],axis=1);record(phase,e);keep=d.interval.ge(P.WARMUP)
        for t,a,z in views(d,x,AUG_VIEWS,keep):
            sensor_record(phase,t,a,z);ys.append(d.loc[keep,"cause"].to_numpy());domains.append((phase,t,a))
            masks.append(hard_masks(d.loc[keep]));cal.append(scores(z))
            keys.append((d.loc[keep,"node_id"].to_numpy(),d.loc[keep,"interval"].to_numpy()))
            eids.append(d.loc[keep,"episode_id"].to_numpy())
    ids=[i for i,(_,t,a) in enumerate(domains) if a=="standard"]
    frozen=G.reserve([cal[i][0] for i in ids],[ys[i] for i in ids])
    original=[V.dual_decide(item[0],frozen) for item in cal]
    temporal_items=[(z,item[0],*key,y,m) for z,item,key,y,m in zip(original,cal,keys,ys,masks)]
    items=[(*item,eid) for item,eid in zip(temporal_items,eids)]
    policies={NAMES[1]:temporal_policy(temporal_items,frozen),NAMES[2]:stable_policy(items,frozen)}
    def decisions(item,key):
        p,h,o,u,q=item;z=V.dual_decide(p,frozen)
        result={NAMES[0]:z}
        for n in NAMES[1:]:
            pol=policies[n];counts=temporal_counts(z,p,*key,frozen,pol["horizon"])
            result[n]=temporal_decide(z,counts,pol) if n==NAMES[1] else stable_decide(z,counts,*key,pol)
            np.testing.assert_array_equal(result[n]=="normal",z=="normal")
        return result
    calibration=[]
    for i,(item,y) in enumerate(zip(cal,ys)):
        for n,z in decisions(item,keys[i]).items():
            fpr=float(np.mean(z[y=="normal"]!="normal"));cross_f=float(np.mean(z[y=="fault"]=="attack"));cross_a=float(np.mean(z[y=="attack"]=="fault"))
            assert fpr<=R.RESERVE+1e-12 and max(cross_f,cross_a)<=V.CROSS+1e-12
            ex,co=episode_quality(z,y,eids[i]);bex,bco=episode_quality(original[i],y,eids[i])
            if n==NAMES[2]:assert ex>=bex-1e-12 and co<=bco+1e-12
            calibration.append(dict(run=run,model=n,phase=domains[i][0],sensor=domains[i][1],diagnostic=domains[i][2],
                exclusive_episode_recall=ex,conflicting_episode_rate=co,base_exclusive_episode_recall=bex,base_conflicting_episode_rate=bco,
                enforced=True,target_fpr=R.RESERVE,fpr=fpr,fault_as_attack=cross_f,attack_as_fault=cross_a,
                pure_as_mixed_max=J.mixed_error(z,y),refined_fraction=float(np.mean(z!=original[i]))))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(dict(frozen=frozen,refiners=policies),indent=2))
    joblib.dump(dict(models=models,refiners=refs,base=base,full=full,frozen=frozen,policies=policies),out/"model.joblib",compress=2)
    del cal,ys,d,x,z,items,temporal_items,original,masks,keys,eids
    rows=[];per=[];ep=[];cm=[];reference=None
    for phase in TEST:
        d,e=world(run,phase,profile);record(phase,e);x=pd.concat([V.extract(d),T.dynamics(d)],axis=1);keep=d.interval.ge(P.WARMUP)
        identity=d.loc[keep,["node_id","interval","node_type","cause","attack_type","fault_type","episode_id"]]
        if reference is None:reference=(identity.copy(),e)
        else:pd.testing.assert_frame_equal(reference[0],identity);assert reference[1]==e
        test=d.loc[keep].reset_index(drop=True)
        modes=(("standard","standard"),("weak","standard"),("mid","standard"),("off","standard"),("transition","standard"),
               ("off","weak"),("off","off"),("transition","weak")) if phase=="test_fast" else (("standard","standard"),)
        baseline={};temporal_reference={}
        key=(test.node_id.to_numpy(),test.interval.to_numpy())
        for t,a,z in views(d,x,modes,keep):
            cond=condition(phase) if t=="standard" else "fast_"+t
            if a!="standard":cond+="_diag_"+a
            sensor_record(phase,t,a,z)
            result=decisions(scores(z),key)
            if t not in baseline:baseline[t]=result[NAMES[0]].copy()
            else:np.testing.assert_array_equal(result[NAMES[0]],baseline[t])
            for n in NAMES[1:]:
                if (t,n) not in temporal_reference:temporal_reference[t,n]=result[n].copy()
                else:np.testing.assert_array_equal(result[n],temporal_reference[t,n])
            for n,pred in result.items():
                m,tables,v,c=P.evaluate(test,pred,e,n,run)
                m["refined_fraction"]=float(np.mean(pred!=result[NAMES[0]]))
                m.update(J.operational(test,pred));m["condition"]=cond
                B.episode_conflict(test,pred,v)
                m["exclusive_episode_recall"]=float(np.mean([q["exclusive_correct"] for q in v]))
                m["conflicting_episode_rate"]=float(np.mean([q["wrong_confirmed"] for q in v]))
                for label,types,cause in (("attack_type",[a.value for a in P.ATTACKS],"attack"),("fault_type",P.FAULTS,"fault")):
                    for typ in types:
                        k=test[label].eq(typ)&test.cause.eq(cause);assert k.any()
                        tables.append(dict(run=run,model=n,family="pure_"+label,type=typ,windows=int(k.sum()),
                            detected=float(np.mean(pred[k]!="normal")),correct=float(np.mean(pred[k]==cause)),uncertain=float(np.mean(pred[k]=="uncertain"))))
                for q in tables+v:q["condition"]=cond
                rows.append(m);per+=tables;ep+=v
                for i,k in enumerate(P.OUTPUTS):
                    for j,l in enumerate(P.OUTPUTS):cm.append(dict(run=run,condition=cond,model=n,truth=k,predicted=l,count=int(c[i,j])))
    assert len({m["seed"] for m in manifest})==7
    (out/"manifest.json").write_text(json.dumps(dict(run=run,hours=P.HOURS,
        calibration_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),worlds=manifest),indent=2))
    for n,r in (("metrics",rows),("per_type",per),("episodes",ep),("confusion",cm),("sensor",sensor)):
        pd.DataFrame(r).to_csv(out/(n+".csv"),index=False)
    print("METRICS V12\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.calibration,q.out)
