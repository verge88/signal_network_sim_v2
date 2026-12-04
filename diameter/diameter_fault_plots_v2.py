"""Aggregate independent pilots, no model selection on TEST."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True);a.add_argument("--out",type=Path,required=True);q=a.parse_args()
    o=q.out;o.mkdir(parents=True,exist_ok=True)
    names=("metrics","per_type","episodes","confusion")
    data={n:pd.concat([pd.read_csv(q.root/f"diameter-fault2-{r}"/(n+".csv")) for r in range(1,6)],ignore_index=True) for n in names}
    m=data["metrics"];t=data["per_type"];e=data["episodes"];c=data["confusion"]
    assert len(m)==20 and len(e)==520 and len(c)==500
    assert not m.duplicated(["run","model"]).any()
    assert m.groupby("model").run.nunique().eq(5).all()
    summary=m.groupby("model").agg({k:["mean","std"] for k in m if k not in ("run","model")})
    summary.columns=["_".join(v) for v in summary.columns];summary=summary.reset_index()
    p=t.groupby(["model","family","type"])[["detected","correct","uncertain"]].agg(["mean","std"])
    p.columns=["_".join(v) for v in p.columns];p=p.reset_index()
    ep=e.groupby(["run","model","cause"],as_index=False).agg(detected=("detected","mean"),correct=("correct","mean"),delay_s=("delay_s","mean"))
    es=ep.groupby(["model","cause"])[["detected","correct","delay_s"]].agg(["mean","std"])
    es.columns=["_".join(v) for v in es.columns];es=es.reset_index()
    cm=c.groupby(["model","truth","predicted"],as_index=False)["count"].sum()
    delta=[]
    for metric in ("normal_fpr","anomaly_recall","macro_f1","fault_as_attack","attack_as_fault","fault_recall","attack_recall","mixed_recall"):
        z=m.pivot(index="run",columns="model",values=metric)
        for ref in ("Dual heads KIE","HGB robust CAL","HGB v1 matched"):
            v=z["Dual heads diversity"]-z[ref]
            delta.append(dict(metric=metric,reference=ref,mean_delta=v.mean(),sd=v.std(),minimum=v.min(),maximum=v.max()))
    d=pd.DataFrame(delta)
    for n,z in dict(**data,summary=summary,per_type_summary=p,episode_summary=es,confusion_sum=cm,paired=d).items():
        z.to_csv(o/(n+".csv"),index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(o/"diameter_fault_diagnosis_v2.xlsx",engine="openpyxl") as wr:
        for n,z in dict(summary=summary,per_type=p,episodes=es,confusion=cm,paired=d,raw=m).items():z.to_excel(wr,sheet_name=n,index=False)
    print("FAULT2_SUMMARY\n",summary.to_string(index=False),flush=True)
    print("PER_TYPE\n",p.to_string(index=False),flush=True)
    print("EPISODES\n",es.to_string(index=False),flush=True)
    print("PAIRED\n",d.to_string(index=False),flush=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    order=["HGB v1 matched","HGB robust CAL","Dual heads KIE","Dual heads diversity"]
    def bars(z,cols,labels,filename):
        fig,ax=plt.subplots(figsize=(8,4))
        for i,name in enumerate(order):
            s=z.set_index("model").loc[name]
            y=np.array([s[k+"_mean"]*100 for k in cols]);err=np.array([s[k+"_std"]*100 for k in cols])
            ax.bar(np.arange(len(cols))+(i-1.5)*.2,y,.2,yerr=err,capsize=2,color=["#eeeeee","#aaaaaa","#666666","#222222"][i],edgecolor="black",label=name)
        ax.set_xticks(range(len(cols)),labels);ax.set_ylabel("%");ax.legend(fontsize=8);fig.tight_layout()
        for ext in ("png","svg","pdf"):fig.savefig(o/(filename+"."+ext),dpi=600)
        plt.close(fig)
    bars(summary,["attack_recall","fault_recall","mixed_recall"],["Атака","Сбой","Совместно"],"01_diagnosis_recall")
    bars(summary,["fault_as_attack","attack_as_fault","uncertain_rate"],["Сбой → атака","Атака → сбой","Неопределённость"],"02_attribution_errors")
    fig,ax=plt.subplots(figsize=(6.3,4.6))
    labels=["normal","attack","fault","mixed","uncertain"]
    v=cm[cm.model.eq("Dual heads diversity")].pivot(index="truth",columns="predicted",values="count").reindex(index=labels[:4],columns=labels).to_numpy()
    z=100*v/np.maximum(v.sum(axis=1,keepdims=True),1)
    ax.imshow(z,cmap="Greys",vmin=0,vmax=100)
    for i in range(4):
        for j in range(5):ax.text(j,i,f"{z[i,j]:.1f}",ha="center",va="center",color="white" if z[i,j]>55 else "black")
    ax.set_xticks(range(5),["Норма","Атака","Сбой","Оба","Неясно"]);ax.set_yticks(range(4),["Норма","Атака","Сбой","Оба"])
    ax.set_xlabel("Решение");ax.set_ylabel("Фактическое состояние");fig.tight_layout()
    for ext in ("png","svg","pdf"):fig.savefig(o/("03_confusion."+ext),dpi=600)
    plt.close(fig)
if __name__=="__main__":main()
