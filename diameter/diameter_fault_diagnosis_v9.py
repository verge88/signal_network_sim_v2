"""v9: noisy independent observation of actual report-generation activity.
Offline defensive simulation. No scenario labels or compromise flags in monitor.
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

RUNS=range(1,11)
TRAIN=B.TRAIN
CAL=B.CAL
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
NAMES=("Reserve matched","Generation evidence","Robust generation")
CONDS=("nominal","intermittent","fast","fast_weak","fast_mid","fast_off","fast_transition",
       "fast_off_diag_weak","fast_off_diag_off","fast_transition_diag_weak")
BASE_VIEWS=(("standard","standard"),("weak","standard"),("off","standard"))
AUG_VIEWS=BASE_VIEWS+(("standard","weak"),("weak","weak"),("off","weak"),
                      ("standard","off"),("weak","off"),("off","off"))

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 108100+100*min(PHASES.index(phase),6)+run

def condition(phase):return J.condition(phase)

class ActivitySensor:
    """Abstract trusted instrumentation of actual computation events.
    No knowledge of cache state, cause, delivered payload or scenario.
    Binary observation corrupted by asymmetric miss/false-event noise
    and Markov burst loss. Independent per-node random streams.
    """
    def __init__(self,seed,weak=False):
        self.seed=seed;self.weak=weak;self.rng={};self.down={}
    def measure(self,node,generated):
        if node not in self.rng:
            self.rng[node]=np.random.default_rng(np.random.SeedSequence([self.seed,int(node)]))
            self.down[node]=False
        rng=self.rng[node]
        if self.down[node]:
            self.down[node]=rng.random()>(.25 if self.weak else .65)
        else:
            self.down[node]=rng.random()<(.08 if self.weak else .02)
        if self.down[node]:return np.nan
        # A non-event can be observed falsely; a real event can be missed.
        prob=(.80 if self.weak else .95) if generated else (.18 if self.weak else .05)
        return float(rng.random()<prob)

class GenerationAudit:
    """Observe invocation of the existing report calculation, not the
    fault schedule. Cached retrieval bypasses calculation in FaultControl.
    A new computation is NOT proof that the report uses current input
    or that it is truthful; the compromised generator can compute too.
    """
    def __init__(self,topo,config,owner):
        super().__init__(topo,config,owner)
        self.invocations=0
        self.audit_standard=ActivitySensor(config.seed+950000)
        self.audit_weak=ActivitySensor(config.seed+960000,True)
    def _honest_report(self,true):
        self.invocations+=1
        return super()._honest_report(true)
    def poll_slave(self,master_id,slave_id,true_traffic,node,interval_idx):
        before=self.invocations
        result=super().poll_slave(master_id,slave_id,true_traffic,node,interval_idx)
        generated=self.invocations>before
        result["diag_event"]=self.audit_standard.measure(slave_id,generated)
        result["diag_weak_event"]=self.audit_weak.measure(slave_id,generated)
        return result

class AuditedConstant(GenerationAudit,P.FaultControl):pass
class AuditedIntermittent(GenerationAudit,T.IntermittentControl):pass
class AuditedFast(GenerationAudit,J.FastRefreshControl):pass

def world(run,phase,profile):
    config=P.S.SimulationConfig(seed=seed_for(run,phase),duration_hours=P.HOURS)
    P.S.apply_external_calibration(config,str(profile))
    events,attacks,normals=P.schedule(config)
    sim=R.MultiTapSimulator(config,events,attacks,normals)
    kind={"nominal":AuditedConstant,"intermittent":AuditedIntermittent,"fast":AuditedFast}[condition(phase)]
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
    """Causal local history, current availability and report-computation
    agreement; no actual counter, true activity bit or scenario flags.
    A lost report does not count as a failed computation.
    """
    assert mode in ("standard","weak","off")
    v=(d.diag_event if mode=="standard" else d.diag_weak_event if mode=="weak"
       else pd.Series(np.nan,index=d.index)).astype(float)
    g=J.groups(d)
    delivered=d.cu_delivered.eq(1)&d.integrity_check.eq(1)
    avail=v.notna()
    pair=delivered&avail
    miss=(1-v).where(pair)
    out={"diag_available":avail.astype(float),"diag_event_observed":v,
         "diag_pair":pair.astype(float),"diag_no_generation":miss}
    for w in (5,20,60):
        for name,z in (("availability",avail.astype(float)),("activity",v),("miss",miss)):
            out[f"diag_{name}_{w}"]=z.groupby(g,sort=False).transform(
                lambda s:s.rolling(w,min_periods=max(2,w//5)).mean())
    return pd.DataFrame(out,index=d.index).astype(np.float32)

def reserve(ps,ys):
    old=V.dual_calibrate(ps,ys)
    return dict(old,gate=max(old["gate"],V.robust_gate([V.gate(p) for p in ps],ys,R.RESERVE)))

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
    train=[];augmented=[]
    for phase in TRAIN:
        d,e=world(run,phase,profile);x=pd.concat([V.extract(d),T.dynamics(d)],axis=1);record(phase,e)
        keep=d.interval.ge(P.WARMUP);dd=d.loc[keep].reset_index(drop=True)
        for t,a,z in views(d,x,AUG_VIEWS,keep):
            sensor_record(phase,t,a,z);augmented.append((dd,z))
            if a=="standard":train.append((dd,z))
    full=list(train[0][1].columns);base=[k for k in full if not k.startswith("diag_")]
    assert len(full)-len(base)==13
    models={NAMES[0]:T.fit_subtypes(train,base,run),
            NAMES[1]:T.fit_subtypes(train,full,run),
            NAMES[2]:T.fit_subtypes(augmented,full,run)}
    del train,augmented
    def scores(z):
        return {n:T.fuse(models[n],z,base if n==NAMES[0] else full) for n in NAMES}
    cal={n:[] for n in NAMES};ys=[];domains=[]
    for phase in CAL:
        d,e=world(run,phase,profile);x=pd.concat([V.extract(d),T.dynamics(d)],axis=1);record(phase,e);keep=d.interval.ge(P.WARMUP)
        for t,a,z in views(d,x,AUG_VIEWS,keep):
            sensor_record(phase,t,a,z);ys.append(d.loc[keep,"cause"].to_numpy());domains.append((phase,t,a))
            for n,p in scores(z).items():cal[n].append(p)
    ids=[i for i,(_,t,a) in enumerate(domains) if a=="standard"]
    policies={}
    for n in NAMES:
        ix=ids if n!=NAMES[2] else list(range(len(ys)))
        policies[n]=reserve([cal[n][i] for i in ix],[ys[i] for i in ix])
    calibration=[]
    for n in NAMES:
        for i,(p,y) in enumerate(zip(cal[n],ys)):
            z=V.dual_decide(p,policies[n])
            fpr=float(np.mean(z[y=="normal"]!="normal"));cross_f=float(np.mean(z[y=="fault"]=="attack"));cross_a=float(np.mean(z[y=="attack"]=="fault"))
            enforced=n!=NAMES[1] or domains[i][2]=="standard"
            if enforced:assert fpr<=R.RESERVE+1e-12 and max(cross_f,cross_a)<=V.CROSS+1e-12
            calibration.append(dict(run=run,model=n,phase=domains[i][0],sensor=domains[i][1],diagnostic=domains[i][2],
                enforced=enforced,target_fpr=R.RESERVE,fpr=fpr,fault_as_attack=cross_f,attack_as_fault=cross_a,
                pure_as_mixed_max=J.mixed_error(z,y)))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(policies,indent=2))
    joblib.dump(dict(models=models,base=base,full=full,policies=policies),out/"model.joblib",compress=2)
    del cal,ys,d,x,z
    rows=[];per=[];ep=[];cm=[];reference=None
    for phase in TEST:
        d,e=world(run,phase,profile);record(phase,e);x=pd.concat([V.extract(d),T.dynamics(d)],axis=1);keep=d.interval.ge(P.WARMUP)
        identity=d.loc[keep,["node_id","interval","node_type","cause","attack_type","fault_type","episode_id"]]
        if reference is None:reference=(identity.copy(),e)
        else:pd.testing.assert_frame_equal(reference[0],identity);assert reference[1]==e
        test=d.loc[keep].reset_index(drop=True)
        modes=(("standard","standard"),("weak","standard"),("mid","standard"),("off","standard"),("transition","standard"),
               ("off","weak"),("off","off"),("transition","weak")) if phase=="test_fast" else (("standard","standard"),)
        baseline={}
        for t,a,z in views(d,x,modes,keep):
            cond=condition(phase) if t=="standard" else "fast_"+t
            if a!="standard":cond+="_diag_"+a
            sensor_record(phase,t,a,z)
            result=scores(z)
            if t not in baseline:baseline[t]=result[NAMES[0]].copy()
            else:np.testing.assert_array_equal(result[NAMES[0]],baseline[t])
            for n,p in result.items():
                pred=V.dual_decide(p,policies[n]);m,tables,v,c=P.evaluate(test,pred,e,n,run)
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
    print("METRICS V9\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.calibration,q.out)
