"""V27: aggregate each excluded family separately; no pseudo-replication."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FAULTS=("service_activity_collapse","routing_misallocation","command_mix_shift","cu_integrity_fault","cu_loss_only")
NAMES=("Known supervised","Split gate","V22 matched","V25 matched","Structural alert","Structural diagnosis")
TEST=("test_nominal","test_inter","test_fast")
def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True);a.add_argument("--out",type=Path,required=True);q=a.parse_args()
    o=q.out;o.mkdir(parents=True,exist_ok=True)
    folders=[q.root/f"diameter-fault27-{f}-{r}" for f in FAULTS for r in range(1,6)]
    models=[q.root/f"diameter-fault27-model-{r}" for r in range(1,6)]
    data={n:pd.concat([pd.read_csv(x/(n+".csv")) for x in folders],ignore_index=True) for n in ("metrics","episodes","confusion","score_audit")}
    data["calibration"]=pd.concat([pd.read_csv(x/"calibration.csv") for x in models],ignore_index=True)
    m,e,c,cal=(data[k] for k in ("metrics","episodes","confusion","calibration"))
    assert len(m)==1050 and len(e)==30450 and len(c)==26250 and len(cal)==750
    assert not m.duplicated(["run","held","condition","model"]).any()
    assert (cal.loc[cal.enforced.astype(bool),"fpr"]<=.0035+1e-12).all()
    assert (cal.loc[cal.model.eq(NAMES[1]),"fpr"]<=.002+1e-12).all()
    q20=cal[cal.model.eq(NAMES[5])]
    assert (q20[["added_attack_as_fault","added_mixed_as_fault"]]<=.01+1e-12).all().all()
    assert (q20.added_normal_as_fault<=.001+1e-12).all()
    for metric in ("normal_fpr","anomaly_recall","unknown_pure_recall","unknown_episode_recall","pure_episode_recall"):
        p=m.pivot(index=["held","run","condition"],columns="model",values=metric)
        np.testing.assert_allclose(p[NAMES[4]],p[NAMES[5]],rtol=0,atol=1e-12)
        assert (p[NAMES[4]]>=p[NAMES[1]]-1e-12).all()
    manifests=[json.loads((x/"manifest.json").read_text()) for x in folders]
    fit=[json.loads((x/"train_manifest.json").read_text()) for x in models]
    assert len({v["calibration_sha256"] for v in manifests+fit})==1
    assert len({w["seed"] for v in manifests+fit for w in v["worlds"]})==45
    assert sum(len(v["worlds"]) for v in manifests+fit)==115
    for f in fit:
        assert all(e["fault"] not in FAULTS for w in f["worlds"] for e in w["episodes"])
    for v in manifests:
        f=next(x for x in fit if x["run"]==v["run"])
        assert v["model_sha256"]==f["model_sha256"]
        assert not {w["seed"] for w in v["worlds"]}&{w["seed"] for w in f["worlds"]}
        assert all({e["fault"] for e in w["episodes"] if e["fault"]!="none"}==set(f["known"])|{v["held"]} for w in v["worlds"])
    for r in range(1,6):
        refs=[v for v in manifests if v["run"]==r]
        for phase in TEST:
            schedules=[[dict(e,fault="novel") if e["fault"]==v["held"] else e
                for e in next(w["episodes"] for w in v["worlds"] if w["phase"]==phase)] for v in refs]
            assert all(x==schedules[0] for x in schedules)
    keys=["held","condition","model"]
    metrics=[k for k in m if k not in ("run",*keys)]
    summary=m.groupby(keys)[metrics].agg(["mean","std"])
    summary.columns=["_".join(v) for v in summary.columns];summary=summary.reset_index()
    worst=m.groupby(["held","run","model"],as_index=False).agg(max_fpr=("normal_fpr","max"),min_unknown=("unknown_recall","min"),min_known=("known_recall","min"),min_unknown_episode=("unknown_episode_recall","min"))
    worst["budget_all"]=worst.max_fpr.le(.01)
    paired=[]
    for (f,cond),g in m.groupby(["held","condition"]):
        for k in ("unknown_recall","unknown_pure_recall","unknown_active_pure_recall","unknown_pure_fault_recall","unknown_episode_recall","unknown_episode_correct","pure_episode_recall","pure_episode_correct","known_recall","normal_fpr","unknown_pure_as_attack","attack_as_fault","mixed_as_fault","macro_f1"):
            p=g.pivot(index="run",columns="model",values=k)
            for n in NAMES[1:]:
                ref=NAMES[0] if n in NAMES[1:3] else NAMES[1] if n in NAMES[3:5] else NAMES[4]
                v=(p[n]-p[ref]).to_numpy()
                rng=np.random.default_rng(20261205)
                lo,hi=np.quantile(v[rng.integers(0,len(v),size=(10000,len(v)))].mean(axis=1),[.025,.975])
                paired.append(dict(held=f,condition=cond,metric=k,model=n,reference=ref,mean_delta=v.mean(),ci_low=lo,ci_high=hi,n=len(v)))
    delta=pd.DataFrame(paired)
    for n,z in dict(**data,summary=summary,per_run_worst=worst,paired=delta).items():z.to_csv(o/(n+".csv"),index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(o/"diameter_fault_diagnosis_v27.xlsx",engine="openpyxl") as wr:
        for n,z in dict(summary=summary,worst=worst,paired=delta,episodes=e,calibration=cal,score_audit=data["score_audit"],raw=m).items():z.to_excel(wr,sheet_name=n,index=False)
    print("FAULT27_SUMMARY\n",summary.to_string(index=False),flush=True)
    print("PER RUN WORST\n",worst.to_string(index=False),flush=True)
    au=data["score_audit"]
    zz=au[au.phase.str.startswith("test")]
    print("PROFILE AUDIT\n",zz.groupby(["held","phase","view","channel","truth"])[["available","exceed","median","q95","threshold"]].mean().reset_index().to_string(index=False),flush=True)
    for metric,label in (("unknown_recall","Обнаружение неизвестного сбоя"),("unknown_pure_fault_recall","Распознавание причины"),("unknown_episode_recall","Обнаружение эпизодов"),("normal_fpr","Ложные срабатывания"),("pure_episode_recall","Обнаружение чистых эпизодов"),("unknown_active_pure_recall","Обнаружение активных окон отказа"),("mixed_as_fault","Смешанное событие как чистый сбой")):
        fig,axes=plt.subplots(3,2,figsize=(12,12),sharey=True)
        axes.flat[-1].set_visible(False)
        for f,ax in zip(FAULTS,axes.flat):
            z=summary[summary.held.eq(f)].pivot(index="condition",columns="model",values=metric+"_mean")
            z[list(NAMES)].mul(100).plot.bar(ax=ax,color=["#eeeeee","#cccccc","#aaaaaa","#888888","#555555","#222222"],edgecolor="black")
            ax.set_title({"service_activity_collapse":"Падение активности узла","routing_misallocation":"Ошибочное распределение нагрузки","command_mix_shift":"Изменение состава команд","cu_integrity_fault":"Нарушение целостности КИЕ","cu_loss_only":"Потери КИЕ без роста задержки"}[f]);ax.set_ylabel("%");ax.set_xlabel("");ax.tick_params(axis="x",labelrotation=30);ax.legend(fontsize=7)
        fig.suptitle(label);fig.tight_layout()
        for ext in ("png","svg","pdf"):fig.savefig(o/(metric+"."+ext),dpi=300)
        plt.close(fig)
if __name__=="__main__":main()
