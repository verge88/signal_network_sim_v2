"""Diameter fault diagnosis pilot. Offline, symbolic simulation only.
Extends the dissertation's fixed compromise-lifecycle simulator without
changing its existing attack generator or historical experiments.
"""
import argparse
import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score, confusion_matrix, precision_score, recall_score
import diameter_sim_v1 as S
from diameter_report_recurrence import PROFILE_COLUMNS, report_recurrence, validate_compromise_state

FAULTS=("transport_degradation","processing_slowdown","service_overload","report_cache_stall")
CLASSES=("normal","attack","fault","mixed")
OUTPUTS=CLASSES+("uncertain",)
ATTACKS=tuple(a for a in S.AttackType if a!=S.AttackType.NONE)
RUNS=range(1,6)
PHASES=("train_a","train_b","cal","test")
HOURS=6
WARMUP=60

@dataclass(frozen=True)
class Event:
    eid: int
    node: int
    start: int
    stop: int
    attack: str="none"
    fault: str="none"
    strength: float=1.0

def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 96100+100*PHASES.index(phase)+run

def schedule(config):
    rng=np.random.default_rng(config.seed+830000)
    n=int(config.duration_hours*3600/config.interval_s)
    topo=S.DiameterNetworkTopology(config)
    slaves=[i for i,x in topo.nodes.items() if x.role==S.NodeRole.SLAVE]
    endpoints=[i for i in slaves if topo.nodes[i].node_type not in (S.NodeType.DRA,S.NodeType.DEA)]
    occupied={i:[] for i in slaves}
    events=[];attacks=[];normals=[]
    def place(nodes,length):
        for _ in range(5000):
            node=int(rng.choice(nodes));start=int(rng.integers(WARMUP+10,n-length-10))
            if all(start>=b+15 or start+length+15<=a for a,b in occupied[node]):
                occupied[node].append((start,start+length))
                return node,start,start+length
        raise RuntimeError("Cannot place event")
    def add(attack=None,fault=None):
        length=int(rng.integers(70,141) if attack==S.AttackType.NODE_COMPROMISE else rng.integers(30,81))
        roles={
            S.AttackType.SUBSCRIBER_LOCATION_TRACKING:(S.NodeType.MME,),
            S.AttackType.SMS_DATA_INTERCEPTION:(S.NodeType.MME,),
            S.AttackType.SIGNALING_DOS:(S.NodeType.MME,S.NodeType.SGW),
            S.AttackType.FRAUD_PROFILE_MANIPULATION:(S.NodeType.PCRF,S.NodeType.PGW),
        }
        candidates=endpoints if fault else slaves
        if attack in roles:
            candidates=[i for i in candidates if topo.nodes[i].node_type in roles[attack]]
        node,start,stop=place(candidates,length)
        strength=float(rng.uniform(.25,1.0))
        e=Event(len(events),node,start,stop,attack.value if attack else "none",fault or "none",strength)
        events.append(e)
        if attack:attacks.append(S.AttackScenario(attack,[node],start,stop,float(rng.uniform(3,9))))
    for a in ATTACKS:
        for _ in range(2):add(attack=a)
    for f in FAULTS:
        for _ in range(3):add(fault=f)
    for i,f in enumerate(FAULTS):
        add(attack=ATTACKS[(i+config.seed)%len(ATTACKS)],fault=f)
    for et in S.NormalEventType:
        if et==S.NormalEventType.NONE:continue
        for _ in range(2):
            node,start,stop=place(slaves,int(rng.integers(30,71)))
            normals.append(S.NormalScenario(et,[node],start,stop,float(rng.uniform(3,9))))
    return events,attacks,normals

class FaultTraffic(S.DiameterTrafficGenerator):
    def __init__(self,topo,config,owner):
        super().__init__(topo,config);self.owner=owner
        self.day_offset=int(np.random.default_rng(config.seed+840000).integers(0,5760))
    def time_of_day_factor(self,t):
        return super().time_of_day_factor(t+self.day_offset)
    def generate_node_traffic(self,node,interval_idx,override_params=None):
        params=dict(override_params or {})
        f=self.owner.active_faults.get(node.node_id)
        if f and f.fault=="service_overload":
            # Nonmalicious offered load, normal service composition.
            params["base_rate_mult"]=params.get("base_rate_mult",1.)*(1+4*f.strength)
        return super().generate_node_traffic(node,interval_idx,params or None)

class FaultControl(S.DiameterControlUnitEngine):
    def __init__(self,topo,config,owner):
        super().__init__(topo,config);self.owner=owner
        self.cached={}
        self.fault_rng=np.random.default_rng(config.seed+850000)
    def poll_slave(self,master_id,slave_id,true_traffic,node,interval_idx):
        f=self.owner.active_faults.get(slave_id)
        delay=self.cu.processing_delay_ms
        original=self._honest_report
        stalled=f is not None and f.fault=="report_cache_stall"
        try:
            if f and f.fault in ("processing_slowdown","service_overload"):
                scale=180 if f.fault=="processing_slowdown" else 60
                self.cu.processing_delay_ms=delay+scale*f.strength*self.fault_rng.lognormal(-.25,.65)
            if stalled:
                if slave_id not in self.cached and slave_id in self.last_successful_report:
                    self.cached[slave_id]=dict(self.last_successful_report[slave_id])
                if slave_id in self.cached:
                    frozen=self.cached[slave_id]
                    self._honest_report=lambda _ : dict(frozen)
            else:
                self.cached.pop(slave_id,None)
            return super().poll_slave(master_id,slave_id,true_traffic,node,interval_idx)
        finally:
            self.cu.processing_delay_ms=delay
            self._honest_report=original

class FaultSimulator(S.DiameterSimulator):
    def __init__(self,config,events,attacks,normals):
        super().__init__(config,attacks,normals)
        self.events=events;self.active_faults={};self.step=0
        self.traffic_gen=FaultTraffic(self.topology,config,self)
        self.cu_engine=FaultControl(self.topology,config,self)
        self.fault_rng=np.random.default_rng(config.seed+860000)
    def _apply_maintenance(self,active_events):
        super()._apply_maintenance(active_events)
        t=self.step;self.step+=1
        self.active_faults={e.node:e for e in self.events if e.fault!="none" and e.start<=t<e.stop}
        for nid,f in self.active_faults.items():
            if f.fault!="transport_degradation":continue
            variation=self.fault_rng.uniform(.6,1.4)
            for (a,b),link in self.topology.links.items():
                if nid in (a,b):
                    link.maintenance_loss_mult*=1+600*f.strength*variation
                    link.maintenance_delay_mult*=1+12*f.strength*variation

def world(run,phase,profile):
    config=S.SimulationConfig(seed=seed_for(run,phase),duration_hours=HOURS)
    S.apply_external_calibration(config,str(profile))
    events,attacks,normals=schedule(config)
    sim=FaultSimulator(config,events,attacks,normals);sim.run()
    d=sim.to_dataframe().sort_values(["node_id","interval"]).reset_index(drop=True)
    validate_compromise_state(d)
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
    assert set(d.cause)==set(CLASSES)
    assert set(d.loc[f,"fault_type"])==set(FAULTS)
    print("WORLD",run,phase,config.seed,len(d),d.cause.value_counts().to_dict(),flush=True)
    return d,events

REPORT=("obs_total_messages","obs_s6a_count","obs_gx_count","obs_rx_count","obs_s13_count","obs_other_count",
        "obs_entropy","obs_inbound_outbound_ratio","obs_international_fraction","obs_n_unique_peers",
        "obs_s6a_dominance_ratio","obs_s6a_top2_ratio","obs_s6a_gini")+PROFILE_COLUMNS
CONTROL=("cu_delivered","cu_rtt_delay_ms","integrity_check","consecutive_cu_losses","cu_response_time_jitter",
         "cu_staleness","cu_consistency_error")
def features(d):
    # Explicit observable allowlist. No ground truth, scenario, fault flags,
    # modeled one-way delay/loss probability or exact processing time.
    assert not d.duplicated(["node_id","interval"]).any()
    assert d[["node_id","interval"]].equals(d[["node_id","interval"]].sort_values(["node_id","interval"]))
    node=d.node_id
    delivered=d.cu_delivered.eq(1)
    valid=delivered&d.integrity_check.eq(1)
    x=d[list(REPORT+CONTROL)].astype(float).copy()
    x.loc[~valid,list(REPORT)+["cu_consistency_error"]]=np.nan
    x.loc[~delivered,["cu_rtt_delay_ms","integrity_check"]]=np.nan
    x["valid_report"]=valid.astype(float)
    for typ in S.NodeType:
        x["role_"+typ.name]=d.node_type.eq(typ.name).astype(float)
    seg=(node.ne(node.shift())|d.interval.ne(d.interval.shift()+1)).cumsum()
    for col in ("cu_delivered","valid_report","cu_rtt_delay_ms","cu_staleness","obs_total_messages",
                "obs_inbound_outbound_ratio","obs_entropy"):
        v=x[col]
        for w in (5,20,60):
            x[col+"_mean"+str(w)]=v.groupby(seg,sort=False).transform(lambda s:s.rolling(w,min_periods=max(2,w//3)).mean())
        old=v.groupby(seg,sort=False).shift(1)
        mu=old.groupby(seg,sort=False).transform(lambda s:s.rolling(60,min_periods=15).mean())
        sd=old.groupby(seg,sort=False).transform(lambda s:s.rolling(60,min_periods=15).std())
        x[col+"_z"]=(v-mu).div(sd+.05*mu.abs()+.01).clip(-30,30)
    for col in ("obs_total_messages","obs_inbound_outbound_ratio","cu_rtt_delay_ms"):
        med=x[col].groupby([d.interval,d.zone_id]).transform("median")
        x[col+"_zone_delta"]=x[col]-med
    rec=d[["node_id","interval","cu_delivered",*PROFILE_COLUMNS]].copy()
    rec["cu_delivered"]=valid.astype(int)
    x["report_recurrence"]=report_recurrence(rec)
    assert x.columns.is_unique
    return x.replace([np.inf,-np.inf],np.nan)

def anomaly_threshold(score,y,budget=.01):
    normal=np.asarray(score)[np.asarray(y)=="normal"]
    assert len(normal)
    # Strict >, with ties always conservative.
    k=int(np.floor(budget*len(normal)))
    return float(np.sort(normal)[max(0,len(normal)-k-1)])

def fit_hgb(train,cols,seed):
    x=pd.concat([q[1][cols] for q in train],ignore_index=True)
    y=np.concatenate([q[0].cause for q in train])
    m=HistGradientBoostingClassifier(max_iter=100,learning_rate=.07,max_leaf_nodes=15,min_samples_leaf=35,
        l2_regularization=7,early_stopping=False,random_state=seed)
    m.fit(x,y,sample_weight=compute_sample_weight("balanced",y))
    return m

def proba(m,x,cols):
    p=m.predict_proba(x[cols]);return pd.DataFrame(p,columns=m.classes_,index=x.index)[list(CLASSES)].to_numpy()

def conditional(p):
    score=1-p[:,0]
    q=p[:,1:]/np.maximum(score[:,None],1e-12)
    return score,np.argmax(q,axis=1),q.max(axis=1)

def calibrate_cause(p,y):
    score,kind,confidence=conditional(p);cut=anomaly_threshold(score,y)
    y=np.asarray(y); thresholds={}
    for i,name in enumerate(CLASSES[1:]):
        allowed=[]
        for t in np.linspace(.50,.99,50):
            mask=(score>cut)&(kind==i)&(confidence>=t)
            if mask.sum()>=20 and np.mean(y[mask]==name)>=.90:allowed.append(float(t))
        thresholds[name]=min(allowed,default=1.01)
    return dict(anomaly=cut,cause=thresholds)

def decide(p,policy):
    score,kind,confidence=conditional(p)
    out=np.full(len(p),"normal",dtype=object)
    alert=score>policy["anomaly"];out[alert]="uncertain"
    for i,name in enumerate(CLASSES[1:]):
        mask=alert&(kind==i)&(confidence>=policy["cause"][name])
        out[mask]=name
    return out

def legacy_fit(train,cols,seed):
    # Matched reimplementation of RF + historical recurrence branch;
    # train on pure attack and normal only, with the same observable inputs.
    xs=[];ys=[]
    for d,x in train:
        keep=d.cause.isin(("normal","attack"))
        xs.append(x.loc[keep,cols]);ys.append(d.loc[keep,"cause"].eq("attack").to_numpy())
    x=pd.concat(xs);y=np.concatenate(ys)
    im=SimpleImputer(strategy="median",keep_empty_features=True).fit(x)
    m=RandomForestClassifier(n_estimators=100,max_depth=16,min_samples_leaf=10,n_jobs=2,
        random_state=seed,class_weight="balanced_subsample").fit(im.transform(x),y)
    return m,im

def legacy_scores(m,im,x,cols):
    return m.predict_proba(im.transform(x[cols]))[:,1],x.report_recurrence.to_numpy()

def legacy_cal(a,r,y):
    y=np.asarray(y);normal=y=="normal";pos=y=="attack"
    best=None
    for allocation in np.linspace(0,.01,21):
        u=anomaly_threshold(a,y,allocation);v=anomaly_threshold(r,y,.01-allocation)
        pred=(a>u)|(r>v);fpr=float(pred[normal].mean())
        if fpr>.010000001:continue
        key=(float(pred[pos].mean()),-fpr)
        if best is None or key>best[0]:best=(key,u,v)
    assert best is not None
    return dict(general=best[1],recurrence=best[2])

def evaluate(d,pred,events,model,run):
    y=d.cause.to_numpy();alert=pred!="normal";truth=y!="normal";accepted=alert&(pred!="uncertain")
    metrics=dict(run=run,model=model,normal_fpr=float(alert[~truth].mean()),
        anomaly_recall=float(alert[truth].mean()),macro_f1=f1_score(y,pred,labels=list(CLASSES),average="macro",zero_division=0),
        accepted_precision=float(np.mean(y[accepted]==pred[accepted])) if accepted.any() else np.nan,
        uncertain_rate=float(np.mean(pred[truth]=="uncertain")),
        fault_as_attack=float(np.mean(pred[y=="fault"]=="attack")),
        attack_as_fault=float(np.mean(pred[y=="attack"]=="fault")),
        fault_recall=float(np.mean(pred[y=="fault"]=="fault")),
        attack_recall=float(np.mean(pred[y=="attack"]=="attack")),
        mixed_recall=float(np.mean(pred[y=="mixed"]=="mixed")))
    per=[]
    for typ in CLASSES[1:]:
        keep=y==typ
        per.append(dict(run=run,model=model,family="cause",type=typ,windows=int(keep.sum()),
            detected=float(alert[keep].mean()),correct=float(np.mean(pred[keep]==typ)),uncertain=float(np.mean(pred[keep]=="uncertain"))))
    for label,values in (("attack_type",[a.value for a in ATTACKS]),("fault_type",FAULTS)):
        for t in values:
            keep=d[label].eq(t).to_numpy()
            expected=y[keep]
            per.append(dict(run=run,model=model,family=label,type=t,windows=int(keep.sum()),
                detected=float(alert[keep].mean()),correct=float(np.mean(pred[keep]==expected)),uncertain=float(np.mean(pred[keep]=="uncertain"))))
    ep=[]
    for e in events:
        keep=d.episode_id.eq(e.eid).to_numpy()
        q=pred[keep];kind=y[keep][0]
        any3=pd.Series(q!="normal").rolling(3,min_periods=3).sum().eq(3).to_numpy()
        typed3=pd.Series(q==kind).rolling(3,min_periods=3).sum().eq(3).to_numpy()
        idx=np.flatnonzero(any3);idt=np.flatnonzero(typed3)
        ep.append(dict(run=run,model=model,episode=e.eid,cause=kind,attack=e.attack,fault=e.fault,
            windows=len(q),detected=bool(len(idx)),correct=bool(len(idt)),
            delay_s=float(idx[0]*15) if len(idx) else np.nan))
    return metrics,per,ep,confusion_matrix(y,pred,labels=list(OUTPUTS))

def experiment(run,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    train=[];manifest=[]
    for phase in PHASES[:2]:
        d,e=world(run,phase,profile);x=features(d);keep=d.interval.ge(WARMUP)
        train.append((d.loc[keep].reset_index(drop=True),x.loc[keep].reset_index(drop=True)))
        manifest.append(dict(phase=phase,seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
    cols=list(train[0][1].columns);assert list(train[1][1].columns)==cols
    base=[c for c in cols if c!="report_recurrence"]
    models={"HGB without recurrence":fit_hgb(train,base,run),"HGB fault-aware":fit_hgb(train,cols,run)}
    rf,im=legacy_fit(train,base,run);del train
    d,e=world(run,"cal",profile);x=features(d);keep=d.interval.ge(WARMUP);d=d.loc[keep];x=x.loc[keep]
    policies={name:calibrate_cause(proba(m,x,base if name=="HGB without recurrence" else cols),d.cause) for name,m in models.items()}
    for name,m in models.items():
        p=proba(m,x,base if name=="HGB without recurrence" else cols)
        assert np.mean(decide(p,policies[name])[d.cause.eq("normal")]!="normal")<=.010000001
    a,r=legacy_scores(rf,im,x,base);legacy=legacy_cal(a,r,d.cause)
    assert np.mean(((a>legacy["general"])|(r>legacy["recurrence"]))[d.cause.eq("normal")])<=.010000001
    policies["RF + recurrence"]=legacy
    manifest.append(dict(phase="cal",seed=seed_for(run,"cal"),episodes=[asdict(v) for v in e]))
    (out/"policy.json").write_text(json.dumps(policies,indent=2))
    joblib.dump(dict(models=models,rf=rf,im=im,cols=cols,base=base,policies=policies),out/"model.joblib",compress=2)
    del d,x
    # The test realization is generated only after the policies are frozen.
    d,e=world(run,"test",profile);x=features(d);keep=d.interval.ge(WARMUP);d=d.loc[keep];x=x.loc[keep]
    manifest.append(dict(phase="test",seed=seed_for(run,"test"),episodes=[asdict(v) for v in e]))
    assert len({m["seed"] for m in manifest})==4
    (out/"manifest.json").write_text(json.dumps(dict(run=run,hours=HOURS,
        calibration_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),worlds=manifest),indent=2))
    pred={name:decide(proba(m,x,base if name=="HGB without recurrence" else cols),policies[name]) for name,m in models.items()}
    a,r=legacy_scores(rf,im,x,base)
    pred["RF + recurrence"]=np.where((a>legacy["general"])|(r>legacy["recurrence"]),"attack","normal")
    rows=[];per=[];ep=[];cm=[]
    for name,p in pred.items():
        m,t,v,c=evaluate(d,p,e,name,run);rows.append(m);per+=t;ep+=v
        for i,k in enumerate(OUTPUTS):
            for j,l in enumerate(OUTPUTS):
                cm.append(dict(run=run,model=name,truth=k,predicted=l,count=int(c[i,j])))
    for name,rows_ in (("metrics",rows),("per_type",per),("episodes",ep),("confusion",cm)):
        pd.DataFrame(rows_).to_csv(out/(name+".csv"),index=False)
    print("METRICS\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args();experiment(q.run,q.calibration,q.out)
