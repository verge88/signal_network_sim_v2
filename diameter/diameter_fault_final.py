"""Final prospective validation of frozen Diameter heads, 3150 TEST hours.
Primary operating point fixed before TEST. No TEST-driven policy selection.
"""
import argparse,json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import diameter_fault_expanded as E
F,R,V,D,Old=E.F,E.R,E.V,E.D,E.Old
FAMILIES=V.NEW
REPEATS=range(1,36)
CAL_REPEATS=(1,2)
PHASES=E.PHASES
STRICT={"final_0045":(.0045,.0020,.0012),"final_0055":(.0055,.0025,.0015)}
PRIMARY="final_0045"
REFERENCE="recal_0065"
NAMES=E.NAMES+tuple(STRICT)
CLASSES=V.P.OUTPUTS
HOURS=V.P.HOURS
N_JOBS=len(FAMILIES)*len(REPEATS)
N_TEST=N_JOBS*len(R.TEST_PHASES)
N_CAL=len(FAMILIES)*len(CAL_REPEATS)*len(PHASES)
N_VIEWS=N_JOBS*(len(R.TEST_PHASES)-1+len(V.MODES))

def seed(split,family,rep,index):
    assert rep in (CAL_REPEATS if split=="cal" else REPEATS)
    return {"cal":910000,"test":920000}[split]+1000*FAMILIES.index(family)+10*rep+index

def previous_seeds(m):
    result=set()
    for k,v in m.items():
        if isinstance(v,dict):result.update(previous_seeds(v))
        elif k.endswith("_seeds") and isinstance(v,list):result.update(int(x) for x in v)
    return result

def results(obs,b):
    z=E.results(obs,b)
    z.update({name:E.predict(obs,p) for name,p in b["final_policies"].items()})
    assert set(z)==set(NAMES)
    return z

def parent(obs,b,name):
    policies=b["final_policies"] if name in STRICT else b["expanded_policies"]
    return E.baseline_predict(obs,policies[name]["baseline"]) if name in policies else obs["base"]

def fit(source,profile,out):
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads((source.parent/"manifest.json").read_text())
    assert V.digest(source)==m["model_sha256"] and V.digest(profile)==m["profile_sha256"]
    b=joblib.load(source);batches=[];worlds=[]
    earlier=previous_seeds(m)
    for family in FAMILIES:
        for rep in CAL_REPEATS:
            for i,phase in enumerate(PHASES):
                ss=seed("cal",family,rep,i);assert ss not in earlier
                for mode,frame,events,base,extra in R.views(ss,phase,family,profile,V.MODES):
                    if mode==V.MODES[0]:
                        worlds.append(dict(family=family,phase=phase,replicate=rep,seed=ss,hours=HOURS,episodes=[asdict(x) for x in events]))
                    batches.append(dict(**E.observe(frame,base,extra,b,check=not batches),
                        cause=frame.cause.to_numpy(),collapse_truth=frame.fault_type.eq(F.COLLAPSE).to_numpy(),
                        episode=frame.episode_id.to_numpy(),family=family,phase=phase,sensor=mode,seed=ss))
    assert len(worlds)==N_CAL and len(batches)==N_CAL*len(V.MODES)
    original=b["incumbent"]["baseline"]["policy"]
    mix={k:v for k,v in b["policies"]["balanced"].items() if k in ("mixed_method","mixed_gate")}
    b["final_policies"]={}
    for name,(cap,basecap,mlcap) in STRICT.items():
        p=E.fit_baseline(batches,original,basecap,mlcap)
        q=[dict(t,base=E.baseline_predict(t,p)) for t in batches]
        add=Old.calibrate(q,cap,mix)
        assert add["cal_baseline_over_cap"]==0 and add["cal_max_fpr"]<=cap+1e-12
        b["final_policies"][name]=dict(baseline=p,additional=add)
        del q
    joblib.dump(b,out/"model.joblib",compress=3)
    manifest=dict(source_sha256=V.digest(source),model_sha256=V.digest(out/"model.joblib"),
        profile_sha256=V.digest(profile),calibration_seeds=[w["seed"] for w in worlds],source_manifest=m,
        primary=PRIMARY,reference=REFERENCE,policies=b["final_policies"],calibration_worlds=worlds)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    rows=[]
    for q in batches:
        y=q["cause"]
        for name,z in results(q,b).items():
            fpr=float(np.mean(z[y=="normal"]!="normal"))
            if name in STRICT:assert fpr<=STRICT[name][0]+1e-12
            rows.append(dict(model=name,family=q["family"],phase=q["phase"],sensor=q["sensor"],seed=q["seed"],
                normal_fpr=fpr,fault_recall=float(np.mean(z[y=="fault"]=="fault")),
                attack_recall=float(np.mean(z[y=="attack"]=="attack")),mixed_recall=float(np.mean(z[y=="mixed"]=="mixed"))))
    pd.DataFrame(rows).to_csv(out/"calibration.csv",index=False)
    print("FINAL_CALIBRATION",json.dumps(b["final_policies"]),flush=True)

def evaluate(profile,model,rep,family,out):
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads((model.parent/"manifest.json").read_text())
    assert V.digest(model)==m["model_sha256"] and V.digest(profile)==m["profile_sha256"]
    assert m["primary"]==PRIMARY
    b=joblib.load(model);rows=[];families=[];episodes=[];confusion=[];attacks=[];roles=[];worlds=[]
    forbidden=previous_seeds(m)
    for i,phase in enumerate(R.TEST_PHASES):
        ss=seed("test",family,rep,i);assert ss not in forbidden
        modes=V.MODES if phase=="test_fast" else ("standard",)
        for mode,frame,events,base,extra in R.views(ss,phase,family,profile,modes):
            y=frame.cause.to_numpy()
            if mode==modes[0]:
                worlds.append(dict(seed=ss,phase=phase,hours=HOURS,episodes=[asdict(x) for x in events]))
            obs=E.observe(frame,base,extra,b,check=(i==0 and mode=="standard"))
            ctx=dict(replicate=rep,test_family=family,condition=phase,sensor=mode,seed=ss)
            normal=y=="normal";role=frame.node_type.astype(str).to_numpy()
            ft=frame.fault_type.to_numpy();at=frame.attack_type.to_numpy()
            for name,z in results(obs,b).items():
                q,_,ep,c=V.H.evaluate(frame,z,events,name,rep)
                par=parent(obs,b,name)
                q.update(fault_alert_recall=float(np.mean(z[y=="fault"]!="normal")),
                    baseline_fpr=float(np.mean(par[normal]!="normal")),
                    additional_fpr=float(np.mean((par[normal]=="normal")&(z[normal]!="normal"))),
                    normal_windows=int(normal.sum()),false_alarms=int(np.sum(normal&(z!="normal"))),
                    fault_windows=int(np.sum(y=="fault")),fault_correct=int(np.sum((y=="fault")&(z=="fault"))),
                    mixed_as_fault=float(np.mean(z[y=="mixed"]=="fault")))
                assert abs(q["baseline_fpr"]+q["additional_fpr"]-q["normal_fpr"])<1e-10
                rows.append(dict(**ctx,**q))
                for f in (*V.KNOWN,family):
                    mask=(ft==f)&(y=="fault")
                    assert mask.any()
                    families.append(dict(**ctx,model=name,type=f,windows=int(mask.sum()),
                        correct=float(np.mean(z[mask]=="fault")),detected=float(np.mean(z[mask]!="normal"))))
                for f in sorted(set(at)-{"none"}):
                    mask=(at==f)&(y=="attack")
                    if mask.any():
                        attacks.append(dict(**ctx,model=name,type=f,windows=int(mask.sum()),
                            correct=float(np.mean(z[mask]=="attack")),detected=float(np.mean(z[mask]!="normal"))))
                for rr in np.unique(role):
                    mask=(role==rr)&normal
                    if mask.any():
                        roles.append(dict(**ctx,model=name,role=rr,normal_windows=int(mask.sum()),
                            false_alarms=int(np.sum(mask&(z!="normal"))),normal_fpr=float(np.mean(z[mask]!="normal"))))
                episodes.extend(dict(**ctx,**e) for e in ep)
                for k,truth in enumerate(CLASSES):
                    for j,pred in enumerate(CLASSES):
                        confusion.append(dict(**ctx,model=name,truth=truth,predicted=pred,count=int(c[k,j])))
    for name,q in (("metrics",rows),("families",families),("episodes",episodes),("confusion",confusion),("attacks",attacks),("roles",roles)):
        pd.DataFrame(q).to_csv(out/(name+".csv"),index=False)
    assert len(worlds)==len(R.TEST_PHASES)
    (out/"manifest.json").write_text(json.dumps(dict(model_sha256=m["model_sha256"],profile_sha256=m["profile_sha256"],
        family=family,replicate=rep,worlds=worlds),indent=2))

def bootstrap(m):
    """Paired, stratified resampling of complete replicate jobs.
    Resample identical indices for all arms; keep all sensor views together.
    """
    fields=["fault_recall","normal_fpr","attack_recall","mixed_recall","macro_f1"]
    job=m.groupby(["model","test_family","replicate"])[fields].mean()
    rng=np.random.default_rng(930000);chunks=[]
    for f in FAMILIES:
        x=np.stack([job.loc[(n,f)].reindex(REPEATS).to_numpy() for n in NAMES],axis=1)
        assert x.shape==(len(REPEATS),len(NAMES),len(fields)) and np.isfinite(x).all()
        idx=rng.integers(0,len(REPEATS),size=(4000,len(REPEATS)))
        chunks.append(x[idx].mean(axis=1))
    v=np.mean(chunks,axis=0);ref=NAMES.index(REFERENCE)
    ci=[];delta=[]
    for i,name in enumerate(NAMES):
        a=v[:,i,:];d=a-v[:,ref,:]
        for j,k in enumerate(fields):
            lo,hi=np.quantile(a[:,j],[.025,.975])
            dl,dh=np.quantile(d[:,j],[.025,.975])
            ci.append(dict(model=name,metric=k,lo=lo,hi=hi))
            delta.append(dict(model=name,reference=REFERENCE,metric=k,
                mean_delta=float(m.loc[m.model.eq(name),k].mean()-m.loc[m.model.eq(REFERENCE),k].mean()),lo=dl,hi=dh))
    return pd.DataFrame(ci),pd.DataFrame(delta)

def summarize(root,trained,out):
    out.mkdir(parents=True,exist_ok=True)
    model=json.loads((trained/"manifest.json").read_text())
    cal=pd.read_csv(trained/"calibration.csv")
    folders=sorted(root.glob("*/manifest.json"));assert len(folders)==N_JOBS
    manifests=[json.loads(p.read_text()) for p in folders]
    assert {(v["family"],v["replicate"]) for v in manifests}=={(f,r) for f in FAMILIES for r in REPEATS}
    assert {v["model_sha256"] for v in manifests}=={model["model_sha256"]}
    assert {v["profile_sha256"] for v in manifests}=={model["profile_sha256"]}
    test_seeds=[w["seed"] for v in manifests for w in v["worlds"]]
    assert len(test_seeds)==len(set(test_seeds))==N_TEST
    assert not set(test_seeds)&previous_seeds(model)
    assert sum(w["hours"] for v in manifests for w in v["worlds"])==N_TEST*HOURS>=3000
    data={}
    for name in ("metrics","families","episodes","confusion","attacks","roles"):
        parts=[p.parent/(name+".csv") for p in folders]
        data[name]=pd.concat([pd.read_csv(x) for x in parts],ignore_index=True)
    m,e,c=data["metrics"],data["episodes"],data["confusion"]
    assert len(m)==N_VIEWS*len(NAMES)
    assert not m.duplicated(["model","test_family","replicate","condition","sensor"]).any()
    assert set(m.model)==set(NAMES) and set(m.seed)==set(test_seeds)
    assert len(c)==len(m)*len(CLASSES)**2
    assert np.allclose(m.normal_fpr,m.false_alarms/m.normal_windows)
    assert np.allclose(m.fault_recall,m.fault_correct/m.fault_windows)
    assert len(cal)==N_CAL*len(V.MODES)*len(NAMES)
    for n,(cap,_,_) in STRICT.items():assert cal.loc[cal.model.eq(n),"normal_fpr"].max()<=cap+1e-12
    summary=m.groupby("model").agg(fault_recall=("fault_recall","mean"),min_fault_recall=("fault_recall","min"),
        fault_alert_recall=("fault_alert_recall","mean"),attack_recall=("attack_recall","mean"),
        mixed_recall=("mixed_recall","mean"),anomaly_recall=("anomaly_recall","mean"),
        macro_f1=("macro_f1","mean"),mean_fpr=("normal_fpr","mean"),max_fpr=("normal_fpr","max"),
        views_ge_1pct=("normal_fpr",lambda v:int((v>=.01).sum())),
        max_baseline_fpr=("baseline_fpr","max"),mean_baseline_fpr=("baseline_fpr","mean"),
        mean_additional_fpr=("additional_fpr","mean"),
        fault_as_attack=("fault_as_attack","mean"),attack_as_fault=("attack_as_fault","mean"),
        mixed_as_fault=("mixed_as_fault","mean"),uncertain_rate=("uncertain_rate","mean"))
    worst=m.groupby(["model","test_family","replicate"]).normal_fpr.max().rename("max_fpr")
    summary["jobs_ge_1pct"]=worst.ge(.01).groupby("model").sum()
    summary["joint_target"]=(summary.fault_recall>=.90)&(summary.max_fpr<.01)
    summary["all_targets"]=summary.joint_target&(summary.attack_recall>=.90)&(summary.mixed_recall>=.80)
    summary["primary"]=summary.index==PRIMARY
    f=data["families"].groupby(["model","type"])[["correct","detected"]].mean()
    ep=e[e.cause.eq("fault")].groupby(["model","fault"])[["correct","detected"]].mean()
    a=data["attacks"].groupby(["model","type"])[["correct","detected"]].mean()
    cond=m.groupby(["model","condition","sensor"])[["fault_recall","normal_fpr","attack_recall","mixed_recall"]].agg(["mean","max","min"])
    cond.columns=["_".join(v) for v in cond.columns]
    group=m.groupby(["model","test_family"])[["fault_recall","normal_fpr","attack_recall","mixed_recall","macro_f1"]].mean()
    roles=data["roles"].groupby(["model","role"]).agg(mean_fpr=("normal_fpr","mean"),max_fpr=("normal_fpr","max"),
        false_alarms=("false_alarms","sum"),normal_windows=("normal_windows","sum"))
    # Counts on standard observations only: no re-counting the fast world across sensors.
    cm=c[c.sensor.eq("standard")].groupby(["model","truth","predicted"])["count"].sum().rename("count").reset_index()
    cm["row_fraction"]=cm["count"]/cm.groupby(["model","truth"])["count"].transform("sum").replace(0,np.nan)
    es=e.groupby(["model","cause"]).agg(detected=("detected","mean"),correct=("correct","mean"),
        median_delay_s=("delay_s","median"),p95_delay_s=("delay_s",lambda v:v.quantile(.95)),episodes=("episode","size"))
    ci,delta=bootstrap(m)
    for metric,label in (("fault_recall","recall"),("normal_fpr","fpr")):
        d0=ci[ci.metric.eq(metric)].set_index("model")[["lo","hi"]].rename(columns={"lo":label+"_lo","hi":label+"_hi"})
        summary=summary.join(d0)
    cal_sum=cal.groupby("model").agg(mean_fpr=("normal_fpr","mean"),max_fpr=("normal_fpr","max"),fault_recall=("fault_recall","mean"))
    budget=pd.DataFrame([dict(model=n,total_cap=v[0],baseline_cap=v[1],ml_cap=v[2]) for n,v in STRICT.items()])
    worst_views=m[m.normal_fpr.ge(.01)][["model","test_family","replicate","condition","sensor","seed","normal_fpr","baseline_fpr","additional_fpr","false_alarms","normal_windows"]]
    tables=dict(summary=summary.reset_index(),fault_windows=f.reset_index(),fault_episodes=ep.reset_index(),
        attack_windows=a.reset_index(),conditions=cond.reset_index(),scenario_groups=group.reset_index(),role_fpr=roles.reset_index(),
        confusion_standard=cm,episode_summary=es.reset_index(),confidence_intervals=ci,paired_deltas=delta,
        worst=worst.reset_index(),exceedances=worst_views,calibration_summary=cal_sum.reset_index(),budgets=budget)
    tables["definitions"]=pd.DataFrame([
        ("FPR","Доля нормальных интервалов, классифицированных как аномальные."),
        ("fault_recall","Доля чистых интервалов сбоя с решением «сбой»."),
        ("fault_alert_recall","Доля чистых интервалов сбоя с любым аномальным решением."),
        ("attack_recall / mixed_recall","Доля интервалов истинного класса с правильным решением."),
        ("mean / max","Среднее по тестовым режимам / максимум по режимам."),
        ("macro_f1","Макро-F1 четырёх истинных классов; неопределённые решения учитываются как ошибки."),
        ("correct / detected","На уровне интервалов — доли правильных / любых аномальных решений; на уровне эпизодов — три последовательных соответствующих решения."),
        ("delay_s","Секунды от начала эпизода; только обнаруженные эпизоды."),
        ("lo / hi","95%-й парный стратифицированный кластерный бутстреп-интервал."),
        ("mean_delta","Разность долей относительно Recal 0065; в Excel показана в процентных пунктах."),
        ("confusion_standard","Матрица ошибок только штатных наблюдений всех 525 реализаций."),
        ("Ограничение","Все девять семейств представлены в обучении; не LOFO. Режимы наблюдения одной реализации зависимы."),
    ],columns=["Показатель","Определение"])
    for name,q in dict(**data,calibration=cal,**tables).items():q.to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(out/"diameter_final_tables.xlsx",engine="openpyxl") as wr:
        for name,q in tables.items():
            q.to_excel(wr,sheet_name=name,index=False)
            sh=wr.sheets[name];sh.freeze_panes="B2";sh.auto_filter.ref=sh.dimensions
            for cells in sh.columns:
                title=str(cells[0].value);width=min(48,max(13,len(title)+2,max((len(str(cell.value)) for cell in cells[1:] if isinstance(cell.value,str)),default=0)+2))
                sh.column_dimensions[cells[0].column_letter].width=width
                fraction=("recall" in title or "fpr" in title or title in ("correct","detected","macro_f1","row_fraction","fault_as_attack","attack_as_fault","mixed_as_fault","uncertain_rate","lo","hi","mean_delta","total_cap","baseline_cap","ml_cap")) and title not in ("views_ge_1pct","jobs_ge_1pct")
                for cell in cells[1:]:
                    if isinstance(cell.value,float):cell.number_format="0.0000%" if fraction else "0.0000"
                    if name=="definitions":
                        from openpyxl.styles import Alignment
                        cell.alignment=Alignment(wrap_text=True,vertical="top")
            if name=="definitions":
                sh.column_dimensions["A"].width=32;sh.column_dimensions["B"].width=100
                for row in range(2,sh.max_row+1):sh.row_dimensions[row].height=32
    protocol=dict(primary=PRIMARY,reference=REFERENCE,calibration_worlds=N_CAL,test_worlds=N_TEST,
        test_hours=N_TEST*HOURS,calibration_hours=N_CAL*HOURS,total_hours=(N_TEST+N_CAL)*HOURS,
        test_jobs=N_JOBS,paired_views=N_VIEWS,models=list(NAMES),known_families=list(V.KNOWN)+list(FAMILIES),
        model_sha256=model["model_sha256"],profile_sha256=model["profile_sha256"],
        episode_definition="3 consecutive 15-s windows; detected and correct need not be exclusive; delay from scheduled onset",
        confidence_intervals="4000 paired stratified cluster bootstrap draws; complete replicate jobs; conditional on frozen trained heads",
        primary_selection="fixed before TEST; no post-test winner substituted",
        limitations="All nine families seen in original training; no LOFO, real testbed or generalization to arbitrary mechanisms. Paired sensor views are not independent. TEST cap not guaranteed.")
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2))
    (out/"test_manifests.json").write_text(json.dumps(manifests,indent=2))
    (out/"training_manifest.json").write_text(json.dumps(model,indent=2))
    print("FINAL_PROTOCOL",json.dumps(protocol),flush=True)
    print("FINAL_TEST_SUMMARY\n",summary.to_string(),flush=True)
    print("FINAL_FAULT_WINDOWS\n",f.to_string(),flush=True)
    print("FINAL_FAULT_EPISODES\n",ep.to_string(),flush=True)
    print("FINAL_PRIMARY_EXCEEDANCES\n",worst_views[worst_views.model.eq(PRIMARY)].to_string(index=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("stage",choices=("fit","test","summarize"))
    a.add_argument("--source",type=Path);a.add_argument("--profile",type=Path);a.add_argument("--model",type=Path)
    a.add_argument("--replicate",type=int,choices=REPEATS);a.add_argument("--family",choices=FAMILIES)
    a.add_argument("--root",type=Path);a.add_argument("--trained",type=Path);a.add_argument("--out",type=Path,required=True)
    q=a.parse_args()
    if q.stage=="fit":fit(q.source,q.profile,q.out)
    elif q.stage=="test":evaluate(q.profile,q.model,q.replicate,q.family,q.out)
    else:summarize(q.root,q.trained,q.out)
