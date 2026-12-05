"""Final fault experiment figures, using the existing Diameter print style.
Entry point: diameter_generate_plots.py --fault-final-dir SUMMARY.
No re-training, score reconstruction or fabricated ROC/learning curves.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plot_diameter_print import apply_style,Out
LABELS={
    "v27":"V27","balanced":"Сбалансированный","previous_high_recall":"Высокая полнота",
    "robust_008":"Robust 008","recal_0065":"Recal 0065","recal_0085":"Recal 0085",
    "final_0045":"Final 0045","final_0055":"Final 0055",
    "processing_slowdown":"Замедление обработки","service_overload":"Перегрузка службы",
    "transport_degradation":"Деградация транспорта","partial_interface_outage":"Частичный отказ интерфейса",
    "service_activity_collapse":"Падение активности узла","routing_misallocation":"Ошибка маршрутизации",
    "command_mix_shift":"Нарушение состава команд","cu_integrity_fault":"Нарушение целостности КИЕ",
    "cu_loss_only":"Потери КИЕ без роста задержки","normal":"Норма","attack":"Атака","fault":"Сбой",
    "mixed":"Смешанное событие","uncertain":"Неопределённость",
    "location_tracking":"Отслеживание","sms_data_interception":"Перехват SMS/данных",
    "signaling_dos":"Сигнальный DoS","fraud_profile":"Изменение профиля","node_compromise":"Компрометация узла",
    "test_nominal":"Постоянный","test_inter":"Прерывистый","test_fast":"Быстро меняющийся",
    "standard":"Штатное","weak":"Ослабленное","mid":"Среднее","off":"Отключено","transition":"Переменное"
}
def label(x):return LABELS.get(x,x)
def generate(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);apply_style();save=Out(str(out))
    p=json.loads((root/"protocol.json").read_text());order=p["models"];primary=p["primary"];reference=p["reference"]
    def read(n):return pd.read_csv(root/(n+".csv"))
    s=read("summary").set_index("model").reindex(order)
    m=read("metrics");e=read("episodes");w=read("worst")
    f=read("fault_windows");ep=read("fault_episodes");att=read("attack_windows")
    ci=read("confidence_intervals");delta=read("paired_deltas");cond=read("conditions")
    captions={}
    def finish(fig,name,caption):
        fig.tight_layout();save(fig,name);captions[name]=caption
    def model_axis(ax,vertical=False):
        if vertical:ax.set_yticks(range(len(order)),[label(x) for x in order])
        else:ax.set_xticks(range(len(order)),[label(x) for x in order],rotation=28,ha="right")
    gray=["#dedede" if n!=primary else "#555555" for n in order]
    hatches=["//","..","xx","\\\\","++","oo","////","--"]
    # 01: cause comparison
    fig,ax=plt.subplots(figsize=(7.1,3.8));x=np.arange(len(order));width=.24
    for i,(k,t,h) in enumerate((("attack_recall","Атака","//"),("fault_recall","Сбой",".."),("mixed_recall","Смешанное","xx"))):
        ax.bar(x+(i-1)*width,s[k]*100,width,color=["#e6e6e6","#999999","#444444"][i],edgecolor="black",linewidth=.5,hatch=h,label=t)
    ax.set_ylabel("Полнота, %");ax.set_ylim(0,104);model_axis(ax);ax.legend(ncol=3,loc="lower center")
    finish(fig,"01_cause_recall","Полнота классификации атак, технических неисправностей и смешанных событий по моделям.")
    # 02: FPR means and maxima, log scale not needed
    fig,ax=plt.subplots(figsize=(7.1,3.8))
    ax.bar(x-.18,s.mean_fpr*100,.36,color="#bdbdbd",edgecolor="black",label="Средний FPR")
    ax.bar(x+.18,s.max_fpr*100,.36,color="#555555",edgecolor="black",hatch="//",label="Максимальный FPR")
    ax.axhline(1,color="black",linestyle="--",label="Предел 1 %");model_axis(ax);ax.set_ylabel("FPR, %");ax.legend()
    finish(fig,"02_fpr","Средняя и максимальная доля ложных срабатываний по тестовым режимам.")
    # 03: operating points (not ROC)
    fig,ax=plt.subplots(figsize=(7.1,3.5))
    for i,n in enumerate(order):
        ax.scatter(s.loc[n,"max_fpr"]*100,s.loc[n,"fault_recall"]*100,marker=["o","s","^","D","v","P","X","*"][i],
            facecolors="black" if n==primary else "white",edgecolors="black",s=35,label=label(n))
    ax.axvline(1,color="black",linestyle="--");ax.axhline(90,color="black",linestyle=":")
    ax.set_xlabel("Максимальный FPR, %");ax.set_ylabel("Полнота классификации сбоев, %");ax.legend(ncol=2,loc="best")
    finish(fig,"03_operating_points","Рабочие точки методов по полноте классификации сбоев и максимальному FPR; не ROC-кривая.")
    # 04/05/06: heatmaps, annotated
    def heat(data,index,col,value,name,caption):
        z=data.pivot(index=index,columns=col,values=value).reindex(columns=order)*100
        fig,ax=plt.subplots(figsize=(7.1,4.4));a=z.to_numpy()
        im=ax.imshow(a,vmin=0,vmax=100,cmap="Greys",aspect="auto")
        ax.set_yticks(range(len(z)),[label(k) for k in z.index]);model_axis(ax)
        for i in range(len(z)):
            for j in range(len(order)):
                v=a[i,j]
                if np.isfinite(v):ax.text(j,i,f"{v:.1f}",ha="center",va="center",fontsize=6.7,color="white" if v>65 else "black")
        fig.colorbar(im,ax=ax,label="%",fraction=.033,pad=.02)
        finish(fig,name,caption)
    heat(f,"type","model","correct","04_fault_windows","Правильная классификация причины по девяти семействам неисправностей, на уровне интервалов.")
    heat(ep,"fault","model","correct","05_fault_episodes","Правильная классификация чистых эпизодов технических неисправностей (три последовательных интервала).")
    heat(att,"type","model","correct","06_attack_windows","Правильная классификация чистых атак по типам, на уровне интервалов.")
    # 07: CI on mean recall
    fig,ax=plt.subplots(figsize=(7.1,3.5));q=ci[ci.metric.eq("fault_recall")].set_index("model").reindex(order)
    y=s.fault_recall.to_numpy()*100;lo=q.lo.to_numpy()*100;hi=q.hi.to_numpy()*100
    ax.errorbar(y,np.arange(len(order)),xerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],fmt="o",color="black",capsize=3)
    ax.axvline(90,color="black",ls="--");model_axis(ax,True);ax.invert_yaxis();ax.set_xlabel("Полнота классификации сбоев, %")
    finish(fig,"07_fault_recall_ci","Средняя полнота и 95%-е стратифицированные кластерные бутстреп-интервалы.")
    # 08: worst distribution by job
    fig,ax=plt.subplots(figsize=(7.1,3.7))
    series=[w.loc[w.model.eq(n),"max_fpr"].to_numpy()*100 for n in order]
    bp=ax.boxplot(series,positions=np.arange(len(order)),patch_artist=True,showfliers=True)
    for i,box in enumerate(bp["boxes"]):box.set_facecolor(gray[i]);box.set_edgecolor("black")
    ax.axhline(1,color="black",ls="--");model_axis(ax);ax.set_ylabel("Максимальный FPR в задании, %")
    finish(fig,"08_job_fpr_distribution","Распределение максимального FPR по независимым группам реализаций (175 заданий на метод).")
    # 09: empirical CDF
    fig,ax=plt.subplots(figsize=(7.1,3.7))
    for i,n in enumerate(order):
        v=np.sort(series[i]);ax.step(v,np.arange(1,len(v)+1)/len(v),where="post",label=label(n),color=["#111111","#777777","#444444","#aaaaaa"][i%4],ls=["-","--",":","-."][i//2%4])
    ax.axvline(1,color="black",ls="--");ax.set_xlabel("Максимальный FPR в задании, %");ax.set_ylabel("Эмпирическая доля заданий");ax.legend(ncol=2)
    finish(fig,"09_job_fpr_cdf","Эмпирические функции распределения максимального FPR по заданиям.")
    # 10: conditions for primary and reference
    q=cond[cond.model.isin([primary,reference])].copy()
    q["view"]=q.condition.map(label)+" / "+q.sensor.map(label)
    fig,ax=plt.subplots(figsize=(7.1,3.8));piv=q.pivot(index="view",columns="model",values="fault_recall_mean")
    u=np.arange(len(piv))
    for i,n in enumerate((reference,primary)):ax.barh(u+(i-.5)*.36,piv[n]*100,.36,color=["#cccccc","#555555"][i],edgecolor="black",label=label(n))
    ax.set_yticks(u,piv.index);ax.set_xlim(0,104);ax.set_xlabel("Полнота классификации сбоев, %");ax.legend()
    finish(fig,"10_sensor_recall","Чувствительность к режиму неисправности и доступности независимого наблюдения.")
    # 11: condition FPR
    fig,ax=plt.subplots(figsize=(7.1,3.8));piv=q.pivot(index="view",columns="model",values="normal_fpr_max")
    u=np.arange(len(piv))
    for i,n in enumerate((reference,primary)):ax.barh(u+(i-.5)*.36,piv[n]*100,.36,color=["#cccccc","#555555"][i],edgecolor="black",label=label(n))
    ax.set_yticks(u,piv.index);ax.axvline(1,color="black",ls="--");ax.set_xlabel("Максимальный FPR, %");ax.legend()
    finish(fig,"11_sensor_fpr","Максимальный FPR по режимам наблюдения для основного и контрольного вариантов.")
    # 12: confusion matrix standard-only, percentages by row
    cm=read("confusion_standard");classes=["normal","attack","fault","mixed","uncertain"]
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.8))
    for ax,n in zip(axes,(reference,primary)):
        z=cm[cm.model.eq(n)].pivot(index="truth",columns="predicted",values="row_fraction").reindex(index=classes[:4],columns=classes)*100
        a=z.to_numpy();ax.imshow(a,vmin=0,vmax=100,cmap="Greys",aspect="auto")
        ax.set_title(label(n));ax.set_xticks(range(5),[label(k) for k in classes],rotation=45,ha="right");ax.set_yticks(range(4),[label(k) for k in classes[:4]])
        for i in range(4):
            for j in range(5):ax.text(j,i,f"{a[i,j]:.1f}",ha="center",va="center",fontsize=6.5,color="white" if a[i,j]>65 else "black")
        ax.set_xlabel("Решение");ax.set_ylabel("Истинное состояние")
    finish(fig,"12_confusion","Нормированные матрицы ошибок, только штатный режим наблюдения каждой из 525 реализаций; строки в процентах.")
    # 13: false-alarm decomposition
    fig,ax=plt.subplots(figsize=(7.1,3.5));base=s.mean_baseline_fpr*100
    ax.bar(x,base,color="#bdbdbd",edgecolor="black",label="Исходный каскад")
    ax.bar(x,s.mean_additional_fpr*100,bottom=base,color="#555555",edgecolor="black",hatch="//",label="Дополнительные модули")
    model_axis(ax);ax.set_ylabel("Средний FPR, %");ax.axhline(1,color="black",ls="--");ax.legend()
    finish(fig,"13_fpr_components","Разложение среднего FPR на вклад исходного каскада и дополнительных модулей.")
    # 14: latency conditional on detected episodes
    q=e[(e.sensor=="standard")&(e.cause=="fault")&(e.detected==True)&e.delay_s.notna()]
    fig,ax=plt.subplots(figsize=(7.1,3.6))
    arrays=[q.loc[q.model.eq(n),"delay_s"].to_numpy() for n in order]
    ax.boxplot(arrays,positions=np.arange(len(order)),showfliers=False);model_axis(ax);ax.set_ylabel("Задержка обнаружения, с")
    finish(fig,"14_episode_delay","Задержка от начала чистого эпизода до трёх последовательных тревог; только обнаруженные эпизоды, штатный режим.")
    # 15: paired differences, not independent arm CIs
    q=delta[(delta.metric=="fault_recall")&(delta.model!=reference)].set_index("model")
    fig,ax=plt.subplots(figsize=(7.1,3.5));ns=[n for n in order if n!=reference];q=q.reindex(ns)
    y=q.mean_delta.to_numpy()*100;lo=q.lo.to_numpy()*100;hi=q.hi.to_numpy()*100
    ax.errorbar(y,np.arange(len(ns)),xerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],fmt="o",color="black",capsize=3)
    ax.axvline(0,color="black",ls="--");ax.set_yticks(range(len(ns)),[label(n) for n in ns]);ax.invert_yaxis()
    ax.set_xlabel("Изменение полноты, процентные пункты")
    finish(fig,"15_paired_recall_delta","Парные различия полноты относительно Recal 0065 с 95%-ми кластерными бутстреп-интервалами.")
    # 16: calibration vs independent test
    cal=read("calibration_summary").set_index("model").reindex(order)
    fig,ax=plt.subplots(figsize=(7.1,3.5))
    ax.bar(x-.18,cal.max_fpr*100,.36,color="#cccccc",edgecolor="black",label="Калибровка")
    ax.bar(x+.18,s.max_fpr*100,.36,color="#555555",edgecolor="black",label="Тест")
    ax.axhline(1,color="black",ls="--");model_axis(ax);ax.set_ylabel("Максимальный FPR, %");ax.legend()
    finish(fig,"16_cal_test_fpr","Максимальный FPR на калибровке и независимом тесте.")
    (out/"captions.md").write_text("# Подписи к рисункам\n\n"+"\n\n".join(f"**{n}** — {v}" for n,v in captions.items()),encoding="utf-8")
    (out/"manifest.json").write_text(json.dumps(dict(protocol=p,figures=captions,formats=["png","pdf","svg"],dpi=600),ensure_ascii=False,indent=2),encoding="utf-8")
    assert len(save.saved)==16
    assert all((out/(n+"."+ext)).stat().st_size>0 for n in save.saved for ext in ("png","pdf","svg"))
    return save.saved
