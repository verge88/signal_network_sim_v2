"""Aggregate paired v14 tests by condition, without pooling paired worlds."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ORDER=["Reserve matched","Expanded global","Expanded role","Global temporal","Role temporal"]
CONDS=["nominal","intermittent","fast","fast_weak","fast_mid","fast_off","fast_transition"]
def stats(d,group,cols):
    z=d.groupby(group)[cols].agg(["mean","std"])
    z.columns=["_".join(v) for v in z.columns]
    return z.reset_index()
def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True);a.add_argument("--out",type=Path,required=True);q=a.parse_args()
    o=q.out;o.mkdir(parents=True,exist_ok=True)
    data={n:pd.concat([pd.read_csv(q.root/f"diameter-fault14-{r}"/(n+".csv")) for r in range(1,11)],ignore_index=True) for n in ("metrics","per_type","episodes","confusion","calibration","sensor","roles")}
    m,t,e,c,cal=(data[k] for k in ("metrics","per_type","episodes","confusion","calibration"))
    assert len(m)==350 and len(e)==9100 and len(c)==8750 and len(cal)==1250
    assert not m.duplicated(["run","model","condition"]).any()
    assert m.groupby(["model","condition"]).run.nunique().eq(10).all()
    for metric in ("normal_fpr","anomaly_recall"):
        x=m.pivot(index=["run","condition"],columns="model",values=metric)
        for n in ORDER[1:]:assert (x[n]<=x[ORDER[0]]+1e-12).all()
    for metric in ("normal_fpr","anomaly_recall","confirmed_normal_fpr","false_notices_per_node_day"):
        x=m.pivot(index=["run","condition"],columns="model",values=metric)
        for new,parent in zip(ORDER[3:],ORDER[1:3]):
            np.testing.assert_allclose(x[new],x[parent],rtol=0,atol=1e-12)
    z=cal[cal.model.isin(ORDER[3:])]
    assert (z.exclusive_episode_recall>=z.parent_exclusive-1e-12).all()
    assert (z.conflicting_episode_rate<=z.parent_conflicting+1e-12).all()
    enforced=cal[cal.enforced.astype(bool)]
    assert (enforced.fpr<=enforced.target_fpr+1e-12).all()
    assert (cal[["fault_as_attack","attack_as_fault"]].min()>=0).all()
    manifests=[json.loads((q.root/f"diameter-fault14-{r}"/"manifest.json").read_text()) for r in range(1,11)]
    assert len({v["calibration_sha256"] for v in manifests})==1
    assert len({w["seed"] for v in manifests for w in v["worlds"]})==90
    sensor=stats(data["sensor"],["phase","condition","sensor"],["available","mean_sample_count"])
    print("SENSOR\n",sensor.to_string(index=False),flush=True)
    role_summary=stats(data["roles"],["model","condition","role"],["fpr","anomaly_recall"])
    keys=["model","condition"]
    summary=stats(m,keys,[k for k in m if k not in ("run",*keys)])
    p=stats(t,keys+["family","type"],["detected","correct","uncertain"])
    ep=e.groupby(["run",*keys,"cause"],as_index=False).agg(detected=("detected","mean"),correct=("correct","mean"),exclusive_correct=("exclusive_correct","mean"),wrong_confirmed=("wrong_confirmed","mean"),delay_s=("delay_s","mean"))
    es=stats(ep,keys+["cause"],["detected","correct","exclusive_correct","wrong_confirmed","delay_s"])
    cm=c.groupby(keys+["truth","predicted"],as_index=False)["count"].sum()
    delta=[]
    for cond in CONDS:
        for metric in ("normal_fpr","anomaly_recall","macro_f1","fault_as_attack","attack_as_fault","fault_recall","attack_recall","mixed_recall","exclusive_episode_recall","conflicting_episode_rate"):
            z=m[m.condition.eq(cond)].pivot(index="run",columns="model",values=metric)
            for new,ref in ((ORDER[1],ORDER[0]),(ORDER[2],ORDER[1]),(ORDER[3],ORDER[1]),(ORDER[4],ORDER[2]),(ORDER[4],ORDER[3]),(ORDER[4],ORDER[0])):
                v=(z[new]-z[ref]).to_numpy()
                rng=np.random.default_rng(20261204)
                boot=v[rng.integers(0,len(v),size=(10000,len(v)))].mean(axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
                pv=float(wilcoxon(v,alternative="two-sided").pvalue) if np.any(v!=0) else 1.
                delta.append(dict(condition=cond,metric=metric,model=new,reference=ref,mean_delta=v.mean(),sd=v.std(ddof=1),minimum=v.min(),maximum=v.max(),ci_low=lo,ci_high=hi,p_raw=pv))
    d=pd.DataFrame(delta)
    d["p_holm"]=1.
    for _,g in d.groupby(["condition","metric"]):
        idx=g.sort_values("p_raw").index
        adjusted=np.minimum(1,np.maximum.accumulate(d.loc[idx,"p_raw"].to_numpy()*np.arange(len(idx),0,-1)))
        d.loc[idx,"p_holm"]=adjusted
    worst=m.groupby(["run","model"],as_index=False).agg(worst_recall=("anomaly_recall","min"),worst_f1=("macro_f1","min"),worst_fault=("fault_recall","min"),worst_attack=("attack_recall","min"),worst_mixed=("mixed_recall","min"),max_fpr=("normal_fpr","max"))
    worst["budget_all"]=worst.max_fpr.le(.01)
    worst.to_csv(o/"per_run_worst.csv",index=False)
    print("PER RUN WORST\n",worst.to_string(index=False),flush=True)
    ws=stats(worst,["model"],[k for k in worst if k not in ("run","model")])
    for n,z in dict(**data,summary=summary,per_type_summary=p,episode_summary=es,confusion_sum=cm,paired=d,worst=ws,sensor_summary=sensor,role_summary=role_summary).items():z.to_csv(o/(n+".csv"),index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(o/"diameter_fault_diagnosis_v14.xlsx",engine="openpyxl") as wr:
        for n,z in dict(summary=summary,per_type=p,episodes=es,confusion=cm,paired=d,worst=ws,calibration=cal,sensor=sensor,roles=role_summary,raw=m).items():z.to_excel(wr,sheet_name=n,index=False)
    print("FAULT14_SUMMARY\n",summary.to_string(index=False),flush=True)
    print("PURE TYPES\n",p[p.family.str.startswith("pure_")].to_string(index=False),flush=True)
    print("EPISODES\n",es.to_string(index=False),flush=True)
    print("WORST\n",ws.to_string(index=False),flush=True)
    print("PAIRED\n",d.to_string(index=False),flush=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
    def save(fig,name):
        fig.tight_layout()
        for ext in ("png","svg","pdf"):fig.savefig(o/(name+"."+ext),dpi=600)
        plt.close(fig)
    def bars(cols,labels,name):
        fig,axes=plt.subplots(3,4,figsize=(16,11),sharey=True)
        for ax,cond in zip(axes.flat,CONDS):
            z=summary[summary.condition.eq(cond)].set_index("model")
            for i,n in enumerate(ORDER):
                y=[100*z.loc[n,k+"_mean"] for k in cols];err=[100*z.loc[n,k+"_std"] for k in cols]
                ax.bar(np.arange(len(cols))+(i-2)*.16,y,.16,yerr=err,capsize=2,color=["#eeeeee","#bbbbbb","#888888","#555555","#222222"][i],edgecolor="black",label=n)
            ax.set_title({"nominal":"Постоянное","intermittent":"Прерывистое","fast":"Частое обновление (TEST)","fast_weak":"Ослабленный контроль (TEST)","fast_mid":"10% выборка (TEST)","fast_off":"Нет наблюдения (TEST)","fast_transition":"Смена качества (TEST)","fast_off_diag_weak":"Нет трафика / слабая диагностика","fast_off_diag_off":"Оба канала недоступны","fast_transition_diag_weak":"Смена качества / слабая диагностика"}[cond]);ax.set_xticks(range(len(cols)),labels)
        axes.flat[0].set_ylabel("%");axes.flat[6].legend(fontsize=7)
        [ax.set_visible(False) for ax in axes.flat[len(CONDS):]]
        save(fig,name)
    bars(["attack_recall","fault_recall","mixed_recall"],["Атака","Сбой","Оба"],"43_cause_recall")
    bars(["fault_as_attack","attack_as_fault","uncertain_rate"],["Сбой → атака","Атака → сбой","Неясно"],"44_attribution_errors")
    bars(["normal_fpr","confirmed_normal_fpr"],["FPR","После подтверждения"],"45_false_alarms")
    bars(["pure_attack_as_mixed","pure_fault_as_mixed","mixed_as_attack","mixed_as_fault"],["А→Оба","С→Оба","Оба→А","Оба→С"],"47_mixed_errors")
    bars(["exclusive_episode_recall","conflicting_episode_rate"],["Однозначно","Противоречие"],"48_episode_diagnosis")
    bars(["refined_fraction"],["Уточнено"],"49_refinement_fraction")
    fig,axes=plt.subplots(3,4,figsize=(16,11))
    labels=["normal","attack","fault","mixed","uncertain"]
    for ax,cond in zip(axes.flat,CONDS):
        v=cm[cm.model.eq(ORDER[-1])&cm.condition.eq(cond)].pivot(index="truth",columns="predicted",values="count").reindex(index=labels[:4],columns=labels).to_numpy()
        z=100*v/np.maximum(v.sum(axis=1,keepdims=True),1)
        ax.imshow(z,cmap="Greys",vmin=0,vmax=100)
        for i in range(4):
            for j in range(5):ax.text(j,i,f"{z[i,j]:.1f}",ha="center",va="center",color="white" if z[i,j]>55 else "black")
        ax.set_xticks(range(5),["Норма","Атака","Сбой","Оба","Неясно"]);ax.set_yticks(range(4),["Норма","Атака","Сбой","Оба"])
        ax.set_title(cond);ax.set_xlabel("Решение")
    axes.flat[0].set_ylabel("Фактическое состояние")
    [ax.set_visible(False) for ax in axes.flat[len(CONDS):]]
    save(fig,"46_confusion")
if __name__=="__main__":main()
