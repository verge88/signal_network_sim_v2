"""v8: conservative calibration and role-specific anomaly gates.
Offline defensive diagnostic sensitivity experiment; no new attacks.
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
import diameter_fault_diagnosis_v6 as S
RUNS=range(1,11)
TRAIN=B.TRAIN
CAL=B.CAL
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
NAMES=("Subtype matched","Robust matched","Reserve global","Reserve role")
RESERVE=.0035
CONDS=("nominal","intermittent","fast","fast_weak","fast_mid","fast_off","fast_transition")
TRAIN_MODES=("standard","weak","off")
PREFIX={"standard":"tap_","weak":"weak_","mid":"mid_","off":"off_"}

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 106100+100*min(PHASES.index(phase),6)+run

def condition(phase):
    return J.condition(phase)

class MultiTapSimulator(S.TapSimulator):
    def __init__(self,config,events,attacks,normals):
        super().__init__(config,events,attacks,normals)
        self.mid_tap=S.SampledTap(config.seed+930000,rate=.10,weak=True)
    def _build_record(self,t,sid,node,master_id,true_traffic,cu_result,attack_type,event_type):
        traffic={k:true_traffic[k] for k in (*S.COUNTS,"inbound_outbound_ratio")}
        out=super()._build_record(t,sid,node,master_id,true_traffic,cu_result,attack_type,event_type)
        out.update({"mid_"+k:v for k,v in self.mid_tap.measure(sid,traffic).items()})
        return out

def world(run,phase,profile):
    config=P.S.SimulationConfig(seed=seed_for(run,phase),duration_hours=P.HOURS)
    P.S.apply_external_calibration(config,str(profile))
    events,attacks,normals=P.schedule(config)
    sim=MultiTapSimulator(config,events,attacks,normals)
    if condition(phase)=="intermittent":sim.cu_engine=T.IntermittentControl(sim.topology,config,sim)
    if condition(phase)=="fast":sim.cu_engine=J.FastRefreshControl(sim.topology,config,sim)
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

def view(d,x,mode):
    """Use identical v6 schema. Complete outage removes all sensor
    observations, not the CU data. Sensor mode is not a predictor.
    """
    assert mode in (*PREFIX,"transition")
    if mode=="standard":
        v=S.tap_features(d)
    elif mode=="weak":
        v=S.tap_features(d,True)
    elif mode=="transition":
        # Independent, deterministic sensor-service schedule. The four
        # counterfactual sensor streams are spliced BEFORE feature extraction.
        q=d.copy()
        segment=(d.interval.to_numpy()//80)%4
        for k in S.FIELDS:
            q["tap_"+k]=np.select([segment==0,segment==1,segment==2],
                [d["tap_"+k],d["mid_"+k],d["weak_"+k]],default=np.nan)
        v=S.tap_features(q)
    else:
        q=d.copy()
        for k in S.FIELDS:q["tap_"+k]=d["mid_"+k] if mode=="mid" else np.nan
        v=S.tap_features(q)
    z=pd.concat([x,v],axis=1)
    assert z.columns.is_unique
    return z

def routing(d,x):
    """Fixed causal rule: use enhanced model only when a current sensor
    measurement exists and at least half the last 20 are available.
    No knowledge of configured mode, scenario, or actual sampling rate.
    """
    available=x.tap_available.eq(1)
    g=J.groups(d)
    fraction=available.astype(float).groupby(g,sort=False).transform(lambda s:s.rolling(20,min_periods=1).mean())
    return (available&fraction.ge(.5)).to_numpy()

def route(p_base,p_enh,mask):
    return np.where(np.asarray(mask)[:,None],p_enh,p_base)

def reserve_policies(ps,ys,roles,old):
    scores=[V.gate(p) for p in ps]
    global_gate=max(old["gate"],V.robust_gate(scores,ys,RESERVE))
    by_role={}
    for role in sorted(set(np.concatenate(roles))):
        cuts=[]
        for p,y,r in zip(scores,ys,roles):
            m=(r==role)&(y=="normal")
            if m.any():cuts.append(P.anomaly_threshold(p[m],y[m],RESERVE))
        by_role[str(role)]=max(old["gate"],max(cuts,default=global_gate))
    return dict(old,gate=global_gate),dict(old,role_gates=by_role,default_gate=global_gate)

def decide(p,policy,roles):
    # The cause thresholds are inherited unchanged. Gate tightening can
    # only suppress previous abnormal decisions, never change their cause.
    if "role_gates" not in policy:return V.dual_decide(p,policy)
    z=V.dual_decide(p,policy)
    cuts=np.array([policy["role_gates"].get(str(r),policy["default_gate"]) for r in roles])
    z[V.gate(p)<=cuts]="normal"
    return z

def experiment(run,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    manifest=[];sensor=[]
    def record(phase,e):
        manifest.append(dict(phase=phase,condition=condition(phase),seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
    def base_features(d):
        return pd.concat([V.extract(d),T.dynamics(d)],axis=1)
    def make_view(d,x,mode,keep):
        z=view(d,x,mode)
        mask=routing(d,z)[keep.to_numpy()]
        return z.loc[keep].reset_index(drop=True),mask
    def sensor_record(phase,mode,z,mask):
        sensor.append(dict(run=run,phase=phase,condition=condition(phase),sensor=mode,
            available=float(z.tap_available.mean()),route_fraction=float(mask.mean()),
            mean_sample_count=float(np.expm1(z.tap_sample_count.astype(float)).mean())))
    train=[];augmented=[]
    for phase in TRAIN:
        d,e=world(run,phase,profile);x=base_features(d);record(phase,e)
        keep=d.interval.ge(P.WARMUP);dd=d.loc[keep].reset_index(drop=True)
        for mode in TRAIN_MODES:
            z,mask=make_view(d,x,mode,keep);sensor_record(phase,mode,z,mask)
            augmented.append((dd,z))
            if mode=="standard":train.append((dd,z))
    full=list(train[0][1].columns);base=[k for k in full if not k.startswith(("tap_","res_"))]
    assert len(full)-len(base)==37
    m_base=T.fit_subtypes(train,base,run)
    m_rob=T.fit_subtypes(augmented,full,run)
    del train,augmented
    def scores(z,mask):
        a=T.fuse(m_base,z,base);c=T.fuse(m_rob,z,full)
        return dict(zip(NAMES,[a,c,c,c]))
    cal={n:[] for n in NAMES};ys=[];domains=[];roles=[]
    for phase in CAL:
        d,e=world(run,phase,profile);x=base_features(d);record(phase,e);keep=d.interval.ge(P.WARMUP)
        for mode in TRAIN_MODES:
            z,mask=make_view(d,x,mode,keep);sensor_record(phase,mode,z,mask)
            ys.append(d.loc[keep,"cause"].to_numpy());roles.append(d.loc[keep,"node_type"].to_numpy());domains.append((phase,mode))
            for n,p in scores(z,mask).items():cal[n].append(p)
    ids=[i for i,(_,mode) in enumerate(domains) if mode=="standard"]
    policies={NAMES[0]:V.dual_calibrate([cal[NAMES[0]][i] for i in ids],[ys[i] for i in ids]),
              NAMES[1]:V.dual_calibrate(cal[NAMES[1]],ys)}
    policies[NAMES[2]],policies[NAMES[3]]=reserve_policies(cal[NAMES[1]],ys,roles,policies[NAMES[1]])
    calibration=[]
    for n in NAMES:
        for i,(p,y) in enumerate(zip(cal[n],ys)):
            z=decide(p,policies[n],roles[i])
            fpr=float(np.mean(z[y=="normal"]!="normal"));cross_f=float(np.mean(z[y=="fault"]=="attack"));cross_a=float(np.mean(z[y=="attack"]=="fault"))
            enforced=True
            target=RESERVE if n in NAMES[2:] else V.BUDGET
            assert fpr<=target+1e-12 and max(cross_f,cross_a)<=V.CROSS+1e-12
            if n==NAMES[3]:
                for r in np.unique(roles[i]):
                    m=(roles[i]==r)&(y=="normal")
                    if m.any():assert np.mean(z[m]!="normal")<=RESERVE+1e-12
            calibration.append(dict(run=run,model=n,phase=domains[i][0],sensor=domains[i][1],enforced=enforced,target_fpr=target,
                fpr=fpr,fault_as_attack=cross_f,attack_as_fault=cross_a,pure_as_mixed_max=J.mixed_error(z,y)))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(policies,indent=2))
    joblib.dump(dict(base_model=m_base,robust=m_rob,base=base,full=full,policies=policies),out/"model.joblib",compress=2)
    del cal,ys,roles,d,x,z
    rows=[];per=[];ep=[];cm=[];reference=None
    for phase in TEST:
        d,e=world(run,phase,profile);record(phase,e);x=base_features(d);keep=d.interval.ge(P.WARMUP)
        identity=d.loc[keep,["node_id","interval","node_type","cause","attack_type","fault_type","episode_id"]]
        if reference is None:reference=(identity.copy(),e)
        else:
            pd.testing.assert_frame_equal(reference[0],identity);assert reference[1]==e
        test=d.loc[keep].reset_index(drop=True)
        for mode in (("standard","weak","mid","off","transition") if phase=="test_fast" else ("standard",)):
            cond=condition(phase) if mode=="standard" else "fast_"+mode
            z,mask=make_view(d,x,mode,keep);sensor_record(phase,mode,z,mask)
            result=scores(z,mask)
            if phase=="test_fast":
                if mode=="standard":baseline=result[NAMES[0]].copy()
                else:np.testing.assert_array_equal(result[NAMES[0]],baseline)
            if mode=="off":
                assert not mask.any()
                np.testing.assert_array_equal(result[NAMES[3]],result[NAMES[1]])
            for n,p in result.items():
                pred=decide(p,policies[n],test.node_type.to_numpy());m,t,v,c=P.evaluate(test,pred,e,n,run)
                m.update(J.operational(test,pred));m["condition"]=cond
                B.episode_conflict(test,pred,v)
                m["exclusive_episode_recall"]=float(np.mean([q["exclusive_correct"] for q in v]))
                m["conflicting_episode_rate"]=float(np.mean([q["wrong_confirmed"] for q in v]))
                for label,types,cause in (("attack_type",[a.value for a in P.ATTACKS],"attack"),("fault_type",P.FAULTS,"fault")):
                    for typ in types:
                        k=test[label].eq(typ)&test.cause.eq(cause);assert k.any()
                        t.append(dict(run=run,model=n,family="pure_"+label,type=typ,windows=int(k.sum()),
                            detected=float(np.mean(pred[k]!="normal")),correct=float(np.mean(pred[k]==cause)),uncertain=float(np.mean(pred[k]=="uncertain"))))
                for role in sorted(test.node_type.unique()):
                    k=test.node_type.eq(role)&test.cause.eq("normal")
                    if k.any():
                        t.append(dict(run=run,model=n,family="normal_role",type=role,windows=int(k.sum()),
                            detected=float(np.mean(pred[k]!="normal")),correct=float(np.mean(pred[k]=="normal")),uncertain=float(np.mean(pred[k]=="uncertain"))))
                for q in t+v:q["condition"]=cond
                rows.append(m);per+=t;ep+=v
                for i,k in enumerate(P.OUTPUTS):
                    for j,l in enumerate(P.OUTPUTS):cm.append(dict(run=run,condition=cond,model=n,truth=k,predicted=l,count=int(c[i,j])))
    assert len({m["seed"] for m in manifest})==7
    (out/"manifest.json").write_text(json.dumps(dict(run=run,hours=P.HOURS,
        calibration_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),worlds=manifest),indent=2))
    for n,r in (("metrics",rows),("per_type",per),("episodes",ep),("confusion",cm),("sensor",sensor)):
        pd.DataFrame(r).to_csv(out/(n+".csv"),index=False)
    print("METRICS V8\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.calibration,q.out)
