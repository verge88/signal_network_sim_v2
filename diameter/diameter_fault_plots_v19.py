"""V19: aggregate each excluded family separately; no pseudo-replication."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FAULTS=("transport_degradation","processing_slowdown","service_overload","partial_interface_outage")
NAMES=("Known supervised","Evidence alert","Evidence diagnosis","Constrained attribution","Nonexclusive evidence")
TEST=("test_nominal","test_inter","test_fast")
def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True);a.add_argument("--out",type=Path,required=True);q=a.parse_args()
    o=q.out;o.mkdir(parents=True,exist_ok=True)
    folders=[q.root/f"diameter-fault19-{f}-{r}" for f in FAULTS for r in range(1,6)]
    data={n:pd.concat([pd.read_csv(x/(n+".csv")) for x in folders],ignore_index=True) for n in ("metrics","episodes","confusion","calibration")}
    m,e,c,cal=(data[k] for k in ("metrics","episodes","confusion","calibration"))
    assert len(m)==1000 and len(e)==26000 and len(c)==25000 and len(cal)==4500
    assert not m.duplicated(["run","held","condition","model"]).any()
    assert (cal.fpr<=.0035+1e-12).all()
    qcal=cal[cal.model.eq(NAMES[3])]
    assert (qcal[["added_attack_as_fault","added_mixed_as_fault"]]<=.01+1e-12).all().all()
    q18=cal[cal.model.eq(NAMES[4])]
    assert (q18[["added_attack_as_fault","added_mixed_as_fault"]]==0).all().all()
    assert (q18[["added_normal_as_mixed","added_attack_as_mixed","added_fault_as_mixed"]]<=.01+1e-12).all().all()
    for metric in ("mixed_as_fault","attack_as_fault","unknown_pure_fault_recall"):
        p=m.pivot(index=["held","run","condition"],columns="model",values=metric)
        np.testing.assert_allclose(p[NAMES[4]],p[NAMES[2]],rtol=0,atol=1e-12)
    for metric in ("normal_fpr","anomaly_recall","unknown_pure_recall","unknown_episode_recall"):
        p=m.pivot(index=["held","run","condition"],columns="model",values=metric)
        for n in NAMES[2:]:np.testing.assert_allclose(p[NAMES[1]],p[n],rtol=0,atol=1e-12)
        assert (p[NAMES[1]]>=p[NAMES[0]]-1e-12).all()
    for metric in [k for k in m if k not in ("run","held","condition","model")]:
        p=m[m.condition.eq("fast_off_diag_off")].pivot(index=["held","run"],columns="model",values=metric)
        for n in NAMES[1:]:np.testing.assert_allclose(p[n],p[NAMES[0]],rtol=0,atol=1e-12,equal_nan=True)
    manifests=[json.loads((x/"manifest.json").read_text()) for x in folders]
    assert len({v["calibration_sha256"] for v in manifests})==1
    assert len({w["seed"] for v in manifests for w in v["worlds"]})==35
    for v in manifests:
        assert all(e["fault"]!=v["held"] for w in v["worlds"] if w["phase"] not in TEST for e in w["episodes"])
    for r in range(1,6):
        refs=[v for v in manifests if v["run"]==r]
        for phase in TEST:
            schedules=[next(w["episodes"] for w in v["worlds"] if w["phase"]==phase) for v in refs]
            assert all(x==schedules[0] for x in schedules)
    keys=["held","condition","model"]
    metrics=[k for k in m if k not in ("run",*keys)]
    summary=m.groupby(keys)[metrics].agg(["mean","std"])
    summary.columns=["_".join(v) for v in summary.columns];summary=summary.reset_index()
    worst=m.groupby(["held","run","model"],as_index=False).agg(max_fpr=("normal_fpr","max"),min_unknown=("unknown_recall","min"),min_known=("known_recall","min"),min_unknown_episode=("unknown_episode_recall","min"))
    worst["budget_all"]=worst.max_fpr.le(.01)
    paired=[]
    for (f,cond),g in m.groupby(["held","condition"]):
        for k in ("unknown_recall","unknown_pure_recall","unknown_pure_fault_recall","unknown_episode_recall","unknown_episode_correct","known_recall","normal_fpr","unknown_pure_as_attack","attack_as_fault","mixed_as_fault","unknown_pure_fault_hypothesis","unknown_mixed_both_hypotheses","unknown_mixed_attack_retained","pending_unknown_pure","pure_fault_attack_hypothesis"):
            p=g.pivot(index="run",columns="model",values=k)
            for n in NAMES[1:]:
                ref=NAMES[3] if n==NAMES[4] else NAMES[2] if n==NAMES[3] else NAMES[0]
                v=(p[n]-p[ref]).to_numpy()
                rng=np.random.default_rng(20261205)
                lo,hi=np.quantile(v[rng.integers(0,len(v),size=(10000,len(v)))].mean(axis=1),[.025,.975])
                paired.append(dict(held=f,condition=cond,metric=k,model=n,reference=ref,mean_delta=v.mean(),ci_low=lo,ci_high=hi,n=len(v)))
    delta=pd.DataFrame(paired)
    for n,z in dict(**data,summary=summary,per_run_worst=worst,paired=delta).items():z.to_csv(o/(n+".csv"),index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(o/"diameter_fault_diagnosis_v19.xlsx",engine="openpyxl") as wr:
        for n,z in dict(summary=summary,worst=worst,paired=delta,episodes=e,calibration=cal,raw=m).items():z.to_excel(wr,sheet_name=n,index=False)
    print("FAULT19_SUMMARY\n",summary.to_string(index=False),flush=True)
    print("PER RUN WORST\n",worst.to_string(index=False),flush=True)
    for metric,label in (("unknown_recall","Обнаружение неизвестного сбоя"),("unknown_pure_fault_recall","Распознавание причины"),("unknown_episode_recall","Обнаружение эпизодов"),("normal_fpr","Ложные срабатывания"),("unknown_pure_fault_hypothesis","Гипотеза технического сбоя"),("unknown_mixed_both_hypotheses","Сохранение обеих гипотез"),("mixed_as_fault","Смешанное событие как чистый сбой")):
        fig,axes=plt.subplots(2,2,figsize=(12,8),sharey=True)
        for f,ax in zip(FAULTS,axes.flat):
            z=summary[summary.held.eq(f)].pivot(index="condition",columns="model",values=metric+"_mean")
            z[list(NAMES)].mul(100).plot.bar(ax=ax,color=["#eeeeee","#bbbbbb","#888888","#555555","#222222"],edgecolor="black")
            ax.set_title({"transport_degradation":"Деградация транспорта","processing_slowdown":"Замедление обработки","service_overload":"Перегрузка службы","partial_interface_outage":"Частичный отказ интерфейса"}[f]);ax.set_ylabel("%");ax.set_xlabel("");ax.tick_params(axis="x",labelrotation=30);ax.legend(fontsize=7)
        fig.suptitle(label);fig.tight_layout()
        for ext in ("png","svg","pdf"):fig.savefig(o/(metric+"."+ext),dpi=300)
        plt.close(fig)
if __name__=="__main__":main()
