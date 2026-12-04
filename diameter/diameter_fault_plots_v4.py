"""Aggregate paired v4 tests by condition, without pooling paired worlds."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ORDER=["Subtype matched","Joint evidence","Temporal joint"]
CONDS=["nominal","intermittent","fast"]
def stats(d,group,cols):
    z=d.groupby(group)[cols].agg(["mean","std"])
    z.columns=["_".join(v) for v in z.columns]
    return z.reset_index()
def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True);a.add_argument("--out",type=Path,required=True);q=a.parse_args()
    o=q.out;o.mkdir(parents=True,exist_ok=True)
    data={n:pd.concat([pd.read_csv(q.root/f"diameter-fault4-{r}"/(n+".csv")) for r in range(1,6)],ignore_index=True) for n in ("metrics","per_type","episodes","confusion","calibration")}
    m,t,e,c,cal=(data[k] for k in ("metrics","per_type","episodes","confusion","calibration"))
    assert len(m)==45 and len(e)==1170 and len(c)==1125 and len(cal)==30
    assert not m.duplicated(["run","model","condition"]).any()
    assert m.groupby(["model","condition"]).run.nunique().eq(5).all()
    assert (cal.fpr<=.008+1e-12).all()
    assert (cal[["fault_as_attack","attack_as_fault"]]<=.05+1e-12).all().all()
    assert (cal.loc[cal.model.ne(ORDER[0]),"pure_as_mixed_max"]<=.10+1e-12).all()
    manifests=[json.loads((q.root/f"diameter-fault4-{r}"/"manifest.json").read_text()) for r in range(1,6)]
    assert len({v["calibration_sha256"] for v in manifests})==1
    assert len({w["seed"] for v in manifests for w in v["worlds"]})==30
    keys=["model","condition"]
    summary=stats(m,keys,[k for k in m if k not in ("run",*keys)])
    p=stats(t,keys+["family","type"],["detected","correct","uncertain"])
    ep=e.groupby(["run",*keys,"cause"],as_index=False).agg(detected=("detected","mean"),correct=("correct","mean"),delay_s=("delay_s","mean"))
    es=stats(ep,keys+["cause"],["detected","correct","delay_s"])
    cm=c.groupby(keys+["truth","predicted"],as_index=False)["count"].sum()
    delta=[]
    for cond in CONDS:
        for metric in ("normal_fpr","anomaly_recall","macro_f1","fault_as_attack","attack_as_fault","fault_recall","attack_recall","mixed_recall"):
            z=m[m.condition.eq(cond)].pivot(index="run",columns="model",values=metric)
            for new,ref in ((ORDER[1],ORDER[0]),(ORDER[2],ORDER[1]),(ORDER[2],ORDER[0])):
                v=z[new]-z[ref]
                delta.append(dict(condition=cond,metric=metric,model=new,reference=ref,mean_delta=v.mean(),sd=v.std(),minimum=v.min(),maximum=v.max()))
    d=pd.DataFrame(delta)
    worst=m.groupby(["run","model"],as_index=False).agg(worst_recall=("anomaly_recall","min"),worst_f1=("macro_f1","min"),worst_fault=("fault_recall","min"),worst_attack=("attack_recall","min"),worst_mixed=("mixed_recall","min"),max_fpr=("normal_fpr","max"))
    worst["budget_all"]=worst.max_fpr.le(.01)
    ws=stats(worst,["model"],[k for k in worst if k not in ("run","model")])
    for n,z in dict(**data,summary=summary,per_type_summary=p,episode_summary=es,confusion_sum=cm,paired=d,worst=ws).items():z.to_csv(o/(n+".csv"),index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(o/"diameter_fault_diagnosis_v4.xlsx",engine="openpyxl") as wr:
        for n,z in dict(summary=summary,per_type=p,episodes=es,confusion=cm,paired=d,worst=ws,calibration=cal,raw=m).items():z.to_excel(wr,sheet_name=n,index=False)
    print("FAULT4_SUMMARY\n",summary.to_string(index=False),flush=True)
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
        fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
        for ax,cond in zip(axes,CONDS):
            z=summary[summary.condition.eq(cond)].set_index("model")
            for i,n in enumerate(ORDER):
                y=[100*z.loc[n,k+"_mean"] for k in cols];err=[100*z.loc[n,k+"_std"] for k in cols]
                ax.bar(np.arange(len(cols))+(i-1)*.25,y,.25,yerr=err,capsize=2,color=["#dddddd","#888888","#222222"][i],edgecolor="black",label=n)
            ax.set_title({"nominal":"Постоянное","intermittent":"Прерывистое","fast":"Частое обновление (TEST)"}[cond]);ax.set_xticks(range(len(cols)),labels)
        axes[0].set_ylabel("%");axes[-1].legend(fontsize=7)
        save(fig,name)
    bars(["attack_recall","fault_recall","mixed_recall"],["Атака","Сбой","Оба"],"08_cause_recall")
    bars(["fault_as_attack","attack_as_fault","uncertain_rate"],["Сбой → атака","Атака → сбой","Неясно"],"09_attribution_errors")
    bars(["normal_fpr","confirmed_normal_fpr"],["FPR","После подтверждения"],"10_false_alarms")
    bars(["pure_attack_as_mixed","pure_fault_as_mixed","mixed_as_attack","mixed_as_fault"],["А→Оба","С→Оба","Оба→А","Оба→С"],"12_mixed_errors")
    fig,axes=plt.subplots(1,3,figsize=(13,4.2))
    labels=["normal","attack","fault","mixed","uncertain"]
    for ax,cond in zip(axes,CONDS):
        v=cm[cm.model.eq(ORDER[-1])&cm.condition.eq(cond)].pivot(index="truth",columns="predicted",values="count").reindex(index=labels[:4],columns=labels).to_numpy()
        z=100*v/np.maximum(v.sum(axis=1,keepdims=True),1)
        ax.imshow(z,cmap="Greys",vmin=0,vmax=100)
        for i in range(4):
            for j in range(5):ax.text(j,i,f"{z[i,j]:.1f}",ha="center",va="center",color="white" if z[i,j]>55 else "black")
        ax.set_xticks(range(5),["Норма","Атака","Сбой","Оба","Неясно"]);ax.set_yticks(range(4),["Норма","Атака","Сбой","Оба"])
        ax.set_title(cond);ax.set_xlabel("Решение")
    axes[0].set_ylabel("Фактическое состояние")
    save(fig,"11_confusion")
if __name__=="__main__":main()
