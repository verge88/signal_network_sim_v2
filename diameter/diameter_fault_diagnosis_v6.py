"""v6: independent sampled traffic evidence for defensive fault diagnosis.
The tap is a synthetic measurement of offered traffic, not a real deployment.
It never receives cause labels or compromise/fault flags.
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
RUNS=range(1,11)
TRAIN=B.TRAIN
CAL=B.CAL
TEST=B.TEST
PHASES=TRAIN+CAL+TEST
NAMES=("Subtype matched","Independent traffic","Traffic + consistency")
CONDS=("nominal","intermittent","fast","fast_weak")
COUNTS=("s6a_count","gx_count","rx_count","s13_count","other_count")
FIELDS=("total","s6a","gx","rx","s13","other","io","sample_count")

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 102100+100*min(PHASES.index(phase),6)+run

def condition(phase):
    return J.condition(phase)

class SampledTap:
    """Independent per-node stochastic sensor. A fixed per-node gain,
    time-varying sampling probability and bursty missing observations.
    Direction is a synthetic binomial split of sampled total using the
    offered traffic's modeled inbound/outbound ratio.
    """
    def __init__(self,seed,rate=.20,weak=False):
        self.seed=seed;self.rate=rate;self.weak=weak
        self.rng={};self.gain={};self.down={}
    def measure(self,node,traffic):
        if node not in self.rng:
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,int(node)]))
            self.rng[node]=rng;self.gain[node]=float(rng.lognormal(0,.15 if self.weak else .08));self.down[node]=False
        rng=self.rng[node]
        if self.down[node]:
            self.down[node]=rng.random()>(.25 if self.weak else .60)
        else:
            self.down[node]=rng.random()<(.08 if self.weak else .015)
        if self.down[node]:return {k:np.nan for k in FIELDS}
        prob=float(np.clip(self.rate*self.gain[node]*rng.lognormal(-.5*.12**2,.12),.001,.95))
        counts=np.array([max(0,int(traffic[k])) for k in COUNTS])
        sampled=rng.binomial(counts,prob);n=int(sampled.sum())
        ratio=max(.01,float(traffic["inbound_outbound_ratio"]))
        inbound=int(rng.binomial(n,ratio/(1+ratio)))
        io=(inbound+.5)/(n-inbound+.5) if n>=8 else np.nan
        vals=[n/self.rate,*list(sampled/self.rate),io,float(n)]
        return dict(zip(FIELDS,vals))

class TapSimulator(P.FaultSimulator):
    def __init__(self,config,events,attacks,normals):
        super().__init__(config,events,attacks,normals)
        self.tap=SampledTap(config.seed+910000)
        self.weak_tap=SampledTap(config.seed+920000,rate=.05,weak=True)
    def _build_record(self,t,sid,node,master_id,true_traffic,cu_result,attack_type,event_type):
        # Sensor API accepts only traffic counters and node identifier.
        # Labels are passed only to the original simulator record builder.
        traffic={k:true_traffic[k] for k in (*COUNTS,"inbound_outbound_ratio")}
        observed=self.tap.measure(sid,traffic)
        weak=self.weak_tap.measure(sid,traffic)
        out=super()._build_record(t,sid,node,master_id,true_traffic,cu_result,attack_type,event_type)
        out.update({"tap_"+k:v for k,v in observed.items()})
        out.update({"weak_"+k:v for k,v in weak.items()})
        return out

def world(run,phase,profile):
    config=P.S.SimulationConfig(seed=seed_for(run,phase),duration_hours=P.HOURS)
    P.S.apply_external_calibration(config,str(profile))
    events,attacks,normals=P.schedule(config)
    sim=TapSimulator(config,events,attacks,normals)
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

def tap_features(d,weak=False):
    """Same feature schema under the two sensor quality conditions.
    No event markers, ground-truth fields or absolute node/time identifiers.
    Only fresh valid CU observations may be compared against the tap.
    """
    prefix="weak_" if weak else "tap_"
    z=d[[prefix+k for k in FIELDS]].copy();z.columns=list(FIELDS)
    g=J.groups(d)
    delivered=z.total.notna()
    valid=d.cu_delivered.eq(1)&d.integrity_check.eq(1)&delivered
    out={"tap_available":delivered.astype(float)}
    for k in ("total","io","sample_count"):
        out["tap_"+k]=np.log1p(z[k].clip(lower=0))
    for k in ("s6a","gx","rx","s13","other"):
        out["tap_share_"+k]=(z[k]/z.total.where(z.total>0))
    for k in ("total","io"):
        v=out["tap_"+k]
        past=v.groupby(g,sort=False).shift(1)
        mu=past.groupby(g,sort=False).transform(lambda s:s.rolling(60,min_periods=15).mean())
        sd=past.groupby(g,sort=False).transform(lambda s:s.rolling(60,min_periods=15).std())
        out["tap_z_"+k]=((v-mu)/(sd+.05*mu.abs()+.01)).clip(-30,30)
        for w in (5,20):
            out[f"tap_mean_{k}_{w}"]=v.groupby(g,sort=False).transform(lambda s:s.rolling(w,min_periods=max(2,w//3)).mean())
    # Residuals normalized in log/count-share space; no imputation of losses.
    residuals={}
    for k,report in (("total","obs_total_messages"),("io","obs_inbound_outbound_ratio")):
        residuals[k]=(np.log1p(z[k].clip(lower=0))-np.log1p(d[report].clip(lower=0))).where(valid)
    for k,report in zip(("s6a","gx","rx","s13","other"),P.REPORT[1:6]):
        residuals[k]=(z[k]/z.total.where(z.total>0)-d[report]/d.obs_total_messages.where(d.obs_total_messages>0)).where(valid)
    for k,v in residuals.items():
        out["res_"+k]=v
        for w in (5,20):
            out[f"res_abs_{k}_{w}"]=v.abs().groupby(g,sort=False).transform(lambda s:s.rolling(w,min_periods=max(2,w//3)).mean())
    out["res_comparable"]=valid.astype(float)
    return pd.DataFrame(out,index=d.index).replace([np.inf,-np.inf],np.nan).astype(np.float32)

def experiment(run,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    manifest=[];sensor=[]
    def record(phase,e,d):
        manifest.append(dict(phase=phase,condition=condition(phase),seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
        for weak in (False,True):
            prefix="weak_" if weak else "tap_"
            sensor.append(dict(run=run,phase=phase,condition=condition(phase),sensor="weak" if weak else "standard",
                available=float(d[prefix+"total"].notna().mean()),mean_sample_count=float(d[prefix+"sample_count"].mean())))
    def augment(d,x,weak=False):
        z=pd.concat([x,tap_features(d,weak)],axis=1)
        assert z.columns.is_unique
        return z
    train=[]
    for phase in TRAIN:
        d,e=world(run,phase,profile);x=pd.concat([V.extract(d),T.dynamics(d)],axis=1)
        z=augment(d,x);keep=d.interval.ge(P.WARMUP);record(phase,e,d)
        train.append((d.loc[keep].reset_index(drop=True),z.loc[keep].reset_index(drop=True)))
    full=list(train[0][1].columns)
    base=[k for k in full if not k.startswith(("tap_","res_"))]
    direct=[k for k in full if not k.startswith("res_")]
    cols=dict(zip(NAMES,[base,direct,full]))
    assert len(direct)-len(base)==15 and len(full)-len(direct)==22
    models={n:T.fit_subtypes(train,cols[n],run) for n in NAMES}
    del train
    def scores(x):
        return {n:T.fuse(models[n],x,cols[n]) for n in NAMES}
    cal={n:[] for n in NAMES};ys=[]
    for phase in CAL:
        d,e=world(run,phase,profile);x=pd.concat([V.extract(d),T.dynamics(d)],axis=1)
        z=augment(d,x);keep=d.interval.ge(P.WARMUP);record(phase,e,d)
        ys.append(d.loc[keep,"cause"].to_numpy())
        for n,p in scores(z.loc[keep]).items():cal[n].append(p)
    policies={n:V.dual_calibrate(cal[n],ys) for n in NAMES}
    calibration=[]
    for n in NAMES:
        for i,(p,y) in enumerate(zip(cal[n],ys)):
            z=V.dual_decide(p,policies[n])
            fpr=float(np.mean(z[y=="normal"]!="normal"));cross_f=float(np.mean(z[y=="fault"]=="attack"));cross_a=float(np.mean(z[y=="attack"]=="fault"))
            assert fpr<=V.BUDGET+1e-12 and max(cross_f,cross_a)<=V.CROSS+1e-12
            calibration.append(dict(run=run,model=n,phase=CAL[i],condition=condition(CAL[i]),fpr=fpr,fault_as_attack=cross_f,attack_as_fault=cross_a,pure_as_mixed_max=J.mixed_error(z,y)))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    (out/"policy.json").write_text(json.dumps(policies,indent=2))
    joblib.dump(dict(models=models,cols=cols,policies=policies),out/"model.joblib",compress=2)
    del cal,ys,d,x,z
    rows=[];per=[];ep=[];cm=[];reference=None
    for phase in TEST:
        d,e=world(run,phase,profile);record(phase,e,d)
        x=pd.concat([V.extract(d),T.dynamics(d)],axis=1)
        keep=d.interval.ge(P.WARMUP)
        identity=d.loc[keep,["node_id","interval","node_type","cause","attack_type","fault_type","episode_id"]]
        if reference is None:reference=(identity.copy(),e)
        else:
            pd.testing.assert_frame_equal(reference[0],identity);assert reference[1]==e
        test=d.loc[keep].reset_index(drop=True)
        for weak in ([False,True] if phase=="test_fast" else [False]):
            cond="fast_weak" if weak else condition(phase)
            z=augment(d,x,weak).loc[keep].reset_index(drop=True)
            result=scores(z)
            if phase=="test_fast":
                if not weak:baseline=result[NAMES[0]].copy()
                else:np.testing.assert_array_equal(result[NAMES[0]],baseline)
            for n,p in result.items():
                pred=V.dual_decide(p,policies[n]);m,t,v,c=P.evaluate(test,pred,e,n,run)
                m.update(J.operational(test,pred));m["condition"]=cond
                B.episode_conflict(test,pred,v)
                m["exclusive_episode_recall"]=float(np.mean([q["exclusive_correct"] for q in v]))
                m["conflicting_episode_rate"]=float(np.mean([q["wrong_confirmed"] for q in v]))
                for label,types,cause in (("attack_type",[a.value for a in P.ATTACKS],"attack"),("fault_type",P.FAULTS,"fault")):
                    for typ in types:
                        k=test[label].eq(typ)&test.cause.eq(cause);assert k.any()
                        t.append(dict(run=run,model=n,family="pure_"+label,type=typ,windows=int(k.sum()),
                            detected=float(np.mean(pred[k]!="normal")),correct=float(np.mean(pred[k]==cause)),uncertain=float(np.mean(pred[k]=="uncertain"))))
                for q in t+v:q["condition"]=cond
                rows.append(m);per+=t;ep+=v
                for i,k in enumerate(P.OUTPUTS):
                    for j,l in enumerate(P.OUTPUTS):cm.append(dict(run=run,condition=cond,model=n,truth=k,predicted=l,count=int(c[i,j])))
    assert len({m["seed"] for m in manifest})==7
    (out/"manifest.json").write_text(json.dumps(dict(run=run,hours=P.HOURS,
        calibration_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),worlds=manifest),indent=2))
    for n,r in (("metrics",rows),("per_type",per),("episodes",ep),("confusion",cm),("sensor",sensor)):
        pd.DataFrame(r).to_csv(out/(n+".csv"),index=False)
    print("METRICS V6\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.calibration,q.out)
