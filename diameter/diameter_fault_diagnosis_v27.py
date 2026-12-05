"""V27: prospective evaluation of V26 on five new mechanisms.
Original four families in TRAIN/CAL; all novel mechanisms TEST-only.
"""
import argparse,json,hashlib
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import diameter_fault_diagnosis_v26 as D
H,P,V,T,J,B,R,G,Q=D.H,D.P,D.V,D.T,D.J,D.B,D.R,D.G,D.Q
TRAIN,CAL,TEST,PHASES,MODES=D.TRAIN,D.CAL,D.TEST,D.PHASES,D.MODES
RUNS=range(1,6)
NAMES=D.NAMES
KNOWN=D.FAULTS
NEW=("service_activity_collapse","routing_misallocation","command_mix_shift","cu_integrity_fault","cu_loss_only")
def seed_for(run,phase):
    assert run in RUNS and phase in PHASES
    return 280100+100*min(PHASES.index(phase),len(TRAIN)+len(CAL))+run

def schedule(config,novel=None):
    events,attacks,normals=H.schedule(config)
    if novel is None:return events,attacks,normals
    assert novel in NEW
    rng=np.random.default_rng(config.seed+2830000)
    topo=P.S.DiameterNetworkTopology(config)
    endpoints=[i for i,x in topo.nodes.items() if x.role==P.S.NodeRole.SLAVE
               and x.node_type not in (P.S.NodeType.DRA,P.S.NodeType.DEA)]
    candidates=[i for i,e in enumerate(events) if e.fault=="none" and e.node in endpoints]
    idx=int(rng.choice(candidates))
    events[idx]=replace(events[idx],fault=novel)
    occupied={i:[] for i in endpoints}
    for e in events:
        if e.node in occupied:occupied[e.node].append((e.start,e.stop))
    for e in normals:
        for i in e.target_nodes:
            if i in occupied:occupied[i].append((e.start_interval,e.end_interval))
    n=int(config.duration_hours*3600/config.interval_s)
    for _ in range(3):
        length=int(rng.integers(30,81))
        for attempt in range(5000):
            node=int(rng.choice(endpoints));start=int(rng.integers(P.WARMUP+10,n-length-10))
            stop=start+length
            if all(start>=b+15 or stop+15<=a for a,b in occupied[node]):
                occupied[node].append((start,stop))
                events.append(P.Event(len(events),node,start,stop,"none",novel,float(rng.uniform(.25,1.))))
                break
        else:raise RuntimeError("Cannot place new fault")
    assert set(e.fault for e in events if e.fault!="none")==set(KNOWN)|{novel}
    assert len([e for e in events if e.fault==novel and e.attack=="none"])==3
    assert len([e for e in events if e.fault==novel and e.attack!="none"])==1
    return events,attacks,normals

def changed_traffic(node,params,fault,strength):
    p=dict(params or {})
    assert .0<=strength<=1.
    if fault=="service_activity_collapse":
        p["base_rate_mult"]=p.get("base_rate_mult",1.)*(1-(.65+.30*strength))
    elif fault=="routing_misallocation":
        weights=dict(node.interface_dist);weights.update(p.get("iface_dist",{}))
        positive=sorted((k for k in weights if weights[k]>0),key=lambda k:(-weights[k],k))
        if len(positive)>=2:
            a,b=positive[:2];delta=weights[a]*(.20+.50*strength)
            weights[a]-=delta;weights[b]+=delta
            p["iface_dist"]=weights
    elif fault=="command_mix_shift":
        weights=dict(node.interface_dist);weights.update(p.get("iface_dist",{}))
        candidates=[(weights.get("S6a",0.),"s6a_dist",node.s6a_command_dist),
                    (weights.get("Gx",0.),"gx_dist",node.gx_command_dist)]
        _,key,configured=max(candidates,key=lambda x:x[0])
        q=dict(configured);q.update(p.get(key,{}))
        positive=sorted((k for k in q if q[k]>0),key=lambda k:(-q[k],k))
        if len(positive)>=2:
            a,b=positive[:2];delta=q[a]*(.30+.55*strength)
            q[a]-=delta;q[b]+=delta;p[key]=q
    return p

class ExtraTraffic(H.InterfaceTraffic):
    def generate_node_traffic(self,node,interval_idx,override_params=None):
        f=self.owner.active_faults.get(node.node_id)
        if f and f.fault in NEW and H.outage_active(self.mode,interval_idx-f.start):
            override_params=changed_traffic(node,override_params,f.fault,f.strength)
        return super().generate_node_traffic(node,interval_idx,override_params)

class ExtraControl(G.AuditedConstant):
    def __init__(self,topo,config,owner,mode):
        super().__init__(topo,config,owner);self.mode=mode;self.extra_loss=0.
    def _path_impairment(self,path):
        delay,loss=super()._path_impairment(path)
        return delay,1-(1-loss)*(1-self.extra_loss)
    def poll_slave(self,master_id,slave_id,true_traffic,node,interval_idx):
        f=self.owner.active_faults.get(slave_id)
        old=self.cu.integrity_background_fail_prob
        try:
            if f and f.fault in NEW and H.outage_active(self.mode,interval_idx-f.start):
                if f.fault=="cu_integrity_fault":
                    self.cu.integrity_background_fail_prob=1-(1-old)*(1-(.20+.65*f.strength))
                if f.fault=="cu_loss_only":self.extra_loss=.12+.48*f.strength
            return super().poll_slave(master_id,slave_id,true_traffic,node,interval_idx)
        finally:
            self.cu.integrity_background_fail_prob=old;self.extra_loss=0.

def world(run,phase,profile,novel=None):
    assert (novel is None)==(phase not in TEST)
    return simulate_world(seed_for(run,phase),phase,profile,novel,run=run)


def simulate_world(seed,phase,profile,novel=None,*,run=None):
    config=P.S.SimulationConfig(seed=seed,duration_hours=P.HOURS)
    P.S.apply_external_calibration(config,str(profile))
    events,attacks,normals=schedule(config,novel)
    sim=R.MultiTapSimulator(config,events,attacks,normals)
    mode=Q.condition(phase)
    sim.traffic_gen=(H.InterfaceTraffic if novel is None else ExtraTraffic)(sim.topology,config,sim,mode)
    # Cache stalls no longer exist; keep one report-generation engine in every view.
    sim.cu_engine=G.AuditedConstant(sim.topology,config,sim) if novel is None else ExtraControl(sim.topology,config,sim,mode)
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
    assert set(d.loc[f,"fault_type"])==set(KNOWN)|({novel} if novel else set())
    print("WORLD",run,novel,phase,config.seed,len(d),d.cause.value_counts().to_dict(),flush=True)
    return d,events


def score(dd,z,b):
    role=dd.node_type.astype(str).to_numpy();node=dd.node_id.to_numpy()
    v21=(V.score_dual(b["models"],z,b["cols"]),*D.V21.profile_score(dd,z,b["centers"]),H.tap_score(b["tap"],z),D.groups(dd))
    v22=(v21,*D.Old.multimode_score(dd,z,b["modes"]),role)
    v23=(v22,*D.V23.local_score(dd,z),role)
    v24=(v23,*D.V24.channel_accumulation(dd,z,b["modes"]),role)
    signals=D.V25.rarity(v22[1:4],v23[1:4],role,D.groups(dd),b["reference"])
    v25=(v24,signals,role,node)
    return v25,D.structural_score(dd,z,b["templates"]),role,node

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def fit(run,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    manifest=[];train=[]
    def record(phase,e):
        assert not any(v.fault in NEW for v in e)
        manifest.append(dict(phase=phase,seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
    for phase in TRAIN:
        d,e=world(run,phase,profile);record(phase,e)
        dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        for t,z in H.views(d,MODES[:3]):train.append((dd,z))
    cols=list(train[0][1].columns)
    models=V.fit_dual(train,cols,run)
    tap=H.fit_tap(train,run)
    centers=D.V21.fit_profile(train)
    modes=D.Old.fit_modes(train,run)
    tail_reference=D.V25.fit_reference(train,modes)
    templates=D.benign_templates(modes)
    del train
    b=dict(models=models,tap=tap,cols=cols,centers=centers,modes=modes,reference=tail_reference,templates=templates)
    cal=[];domains=[]
    for phase in CAL:
        d,e=world(run,phase,profile);record(phase,e)
        dd=d.loc[d.interval.ge(P.WARMUP)].reset_index(drop=True)
        for t,z in H.views(d,MODES):
            cal.append((*score(dd,z,b),dd.cause.to_numpy()));domains.append((phase,t))
    policy=D.calibrate(cal,domains);b['policy']=policy
    calibration=[]
    for item,(phase,t) in zip(cal,domains):
        old,signals,role,node,y=item;result=D.decide(old,signals,role,node,policy)
        for n,pred in result.items():
            fpr=float(np.mean(pred[y=="normal"]!="normal"))
            enforced=n!=NAMES[0] or phase in D.BASE_CAL
            if enforced:assert fpr<=D.BUDGET+1e-12
            if n==NAMES[1]:assert fpr<=D.ML_BUDGET+1e-12
            added={}
            for truth in ("attack","mixed","normal"):
                g=y==truth
                added[truth]=float(np.mean((pred[g]=="fault")&(result[NAMES[4]][g]!="fault")))
                if n==NAMES[5]:assert added[truth]<=(.001 if truth=="normal" else D.CAUSE_BUDGET)+1e-12
            calibration.append(dict(run=run,model=n,phase=phase,sensor=t,fpr=fpr,enforced=enforced,
                added_attack_as_fault=added["attack"],added_mixed_as_fault=added["mixed"],added_normal_as_fault=added["normal"],
                attack_gate=policy["previous"]["previous"]["split"]["attack_gate"],fault_gate=policy["previous"]["previous"]["split"]["fault_gate"]))
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    joblib.dump(b,out/"model.joblib",compress=2)
    (out/"policy.json").write_text(json.dumps(policy,indent=2))
    (out/"train_manifest.json").write_text(json.dumps(dict(run=run,known=list(KNOWN),hours=P.HOURS,
        calibration_sha256=digest(profile),model_sha256=digest(out/"model.joblib"),worlds=manifest),indent=2))

def evaluate(run,held,profile,model,out):
    out.mkdir(parents=True,exist_ok=True)
    trained=json.loads((model/"train_manifest.json").read_text())
    assert trained["run"]==run and trained["calibration_sha256"]==digest(profile)
    assert trained["model_sha256"]==digest(model/"model.joblib")
    assert all(e["fault"] not in NEW for w in trained["worlds"] for e in w["episodes"])
    b=joblib.load(model/"model.joblib")
    audit=[];manifest=[]
    def record(phase,e):
        manifest.append(dict(phase=phase,seed=seed_for(run,phase),episodes=[asdict(v) for v in e]))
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
        if held in NEW:
            active=np.zeros(len(dd),dtype=bool)
            for ev in e:
                if ev.fault==held and ev.attack=="none":
                    k=dd.episode_id.eq(ev.eid).to_numpy()
                    active[k]=[H.outage_active(Q.condition(phase),int(i)-ev.start) for i in dd.loc[k,"interval"]]
        assert active.any() and np.all(~active|pure)
        for t,z in H.views(d,MODES if phase=="test_fast" else ("standard",)):
            cond=Q.condition(phase) if t=="standard" else "fast_"+t
            scores=score(dd,z,b)
            result=D.decide(*scores,b['policy'])
            audit+=D.audit_scores(run,held,phase,t,scores,y,unknown,b['policy'])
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
    assert len({m["seed"] for m in manifest})==1
    assert digest(model/"model.joblib")==trained["model_sha256"]
    (out/"manifest.json").write_text(json.dumps(dict(run=run,held=held,hours=P.HOURS,calibration_sha256=digest(profile),model_sha256=trained['model_sha256'],worlds=manifest),indent=2))
    for n,r in (("metrics",rows),("episodes",episodes),("confusion",cm),("score_audit",audit)):
        pd.DataFrame(r).to_csv(out/(n+".csv"),index=False)
    print("METRICS V27\n",pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("stage",choices=("fit","test"))
    a.add_argument("--run",type=int,choices=RUNS,required=True)
    a.add_argument("--held",choices=NEW);a.add_argument("--model",type=Path)
    a.add_argument("--calibration",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args()
    if q.stage=="fit":fit(q.run,q.calibration,q.out)
    else:
        assert q.held and q.model
        evaluate(q.run,q.held,q.calibration,q.model,q.out)
