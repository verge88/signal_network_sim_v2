"""Publication package for ten final-detector trials; shared print generator."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_diameter_print import apply_style,Out
from diameter_fault_final_plots import LABELS
from docx import Document
from docx.shared import Cm,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.utils import get_column_letter

LABELS=dict(LABELS,**{
    "routing_misallocation":"Ошибка распределения нагрузки",
    "uncertain":"Неопределённость",
    "MME":"MME","HSS":"HSS","PCRF":"PCRF","PGW":"P-GW","SGW":"S-GW",
    "fault_recall":"Классификация неисправностей","fault_alert_recall":"Обнаружение неисправностей",
    "attack_recall":"Классификация атак","mixed_recall":"Классификация смешанных событий",
    "anomaly_recall":"Обнаружение аномалий","macro_f1":"Macro-F1",
    "fault_as_attack":"Сбой → атака","attack_as_fault":"Атака → сбой","mixed_as_fault":"Смешанное → сбой",
    "uncertain_rate":"Доля неопределённых решений","mean_fpr":"Средний FPR","max_fpr":"Максимальный FPR",
    "min_fault_recall":"Минимальная полнота классификации сбоев","baseline_fpr":"FPR исходного каскада",
    "max_baseline_fpr":"Максимальный FPR исходного каскада","additional_fpr":"FPR дополнительных модулей",
    "views_ge_1pct":"Режимы с FPR ≥ 1%","views_lt_1pct_fraction":"Доля режимов с FPR < 1%",
    "jobs_ge_1pct":"Группы с FPR ≥ 1%","jobs_lt_1pct_fraction":"Доля групп с FPR < 1%",
    "unique_normal_windows":"Нормальные узло-интервалы (штатное наблюдение)",
    "unique_fault_windows":"Узло-интервалы чистых сбоев (штатное наблюдение)",
    "unique_node_windows":"Все узло-интервалы (штатное наблюдение)",
    "false_alarms_standard":"Ложные тревоги (штатное наблюдение)","pooled_standard_fpr":"Объединённый FPR штатного наблюдения",
    "joint_target":"Доля прогонов: полнота сбоев ≥ 90%, max FPR < 1%",
    "all_targets":"Доля прогонов: все целевые ограничения",
    "correct":"Классификация","detected":"Обнаружение","normal_fpr":"Средний FPR",
    "median_delay_s":"Медиана задержки, с","p95_delay_s":"95-й процентиль задержки, с",
    "episodes":"Эпизоды","detected_count":"Обнаруженные эпизоды",
    "count":"Число интервалов","row_fraction":"Доля в истинном классе",
    "median":"Медиана FPR","p95":"95-й процентиль FPR","p99":"99-й процентиль FPR","maximum":"Максимум FPR",
    "false_alarms":"Ложные тревоги","normal_windows":"Нормальные интервалы",
    "probability":"Эмпирическая доля"
})
def label(v):return LABELS.get(v,str(v))
def read(root,name):return pd.read_csv(root/(name+".csv"))
def fraction(k):
    return ("recall" in k or "fpr" in k or k in ("fault_as_attack","attack_as_fault","mixed_as_fault","uncertain_rate","correct","detected","row_fraction","joint_target","all_targets","views_lt_1pct_fraction","jobs_lt_1pct_fraction","median","p95","p99","maximum","probability")) and k!="macro_f1"
def num(x,k):
    if fraction(k):return f"{100*x:.4f}".replace(".",",")
    if k=="macro_f1":return f"{x:.4f}".replace(".",",")
    return f"{x:.2f}".replace(".",",")
def pm(row,k):
    return num(row[k+"_mean"],k)+" ± "+num(row[k+"_std"],k)
def unit(k):return " (%)" if fraction(k) else ""
def name(k):return label(k)+unit(k)

TABLES=[
 ("summary","Сводные показатели эффективности",[],[]),
 ("fault_windows","Обнаружение и классификация технических неисправностей (интервалы)",["type"],["detected","correct"]),
 ("fault_episodes","Обнаружение и классификация чистых эпизодов неисправностей",["fault"],["detected","correct"]),
 ("attack_windows","Обнаружение и классификация атак",["type"],["detected","correct"]),
 ("fault_windows_macro","Макроусреднение по девяти семействам (интервалы)",[],["detected","correct"]),
 ("fault_episodes_macro","Макроусреднение по девяти семействам (эпизоды)",[],["detected","correct"]),
 ("conditions","Устойчивость классификации при изменении условий наблюдения",["condition","sensor"],["fault_recall","attack_recall","mixed_recall","normal_fpr","max_fpr"]),
 ("scenario_groups","Результаты по группам сценариев",["test_family"],["fault_recall","attack_recall","mixed_recall","normal_fpr","macro_f1"]),
 ("role_fpr","Ложные тревоги по функциональному назначению узлов",["role"],["mean_fpr","max_fpr","false_alarms","normal_windows"]),
 ("episode_summary","Результаты на уровне эпизодов по причинам",["cause"],["detected","correct","episodes"]),
 ("episode_delay","Задержка обнаружения (штатное наблюдение, только обнаруженные эпизоды)",["cause"],["median_delay_s","p95_delay_s","detected_count"]),
 ("fpr_distribution","Распределение максимумов FPR по группам",[],["median","p95","p99","maximum"]),
 ("confusion_standard","Матрица ошибок в штатном режиме",["truth","predicted"],["row_fraction","count"])
]
KEY_LABEL={"type":"Семейство","fault":"Неисправность","condition":"Режим","sensor":"Наблюдение",
           "test_family":"Группа сценариев","role":"Тип узла","cause":"Причина","truth":"Истинное состояние","predicted":"Решение"}
def display_table(q,keys,fields):
    if not fields:fields=[k[:-5] for k in q if k.endswith("_mean")]
    if not keys:
        return pd.DataFrame([{"Показатель":name(k),"Среднее ± СКО":pm(q.iloc[0],k),"Минимум":num(q.iloc[0][k+"_min"],k),"Максимум":num(q.iloc[0][k+"_max"],k)} for k in fields])
    return pd.DataFrame([{**{KEY_LABEL[k]:label(row[k]) for k in keys},**{name(k):pm(row,k) for k in fields}} for _,row in q.iterrows()])

def make_tables(root):
    p=json.loads((root/"protocol.json").read_text())
    d=Document();section=d.sections[0]
    section.page_width=Cm(21);section.page_height=Cm(29.7);section.left_margin=Cm(2.5);section.right_margin=Cm(1.7)
    section.top_margin=Cm(2);section.bottom_margin=Cm(2)
    normal=d.styles["Normal"];normal.font.name="Times New Roman";normal.font.size=Pt(12)
    normal.paragraph_format.space_after=Pt(5)
    normal.paragraph_format.line_spacing=1.15
    for level in ("Heading 1","Heading 2"):d.styles[level].font.name="Times New Roman"
    d.add_heading("Результаты исследования детектора Diameter",0)
    d.add_paragraph("Десять независимых тестовых прогонов по 3150 ч каждый (31 500 ч, 5250 шестичасовых реализаций). "
        "В каждом прогоне 175 групп и 1225 режимов наблюдения. Модель и пороги фиксированы. "
        "Все таблицы с оценками вариабельности содержат среднее арифметическое и выборочное СКО по десяти полным прогонам, "
        "а не по интервалам наблюдения; СКО не является доверительным интервалом.")
    s=read(root,"summary").iloc[0];runs=read(root,"runs_summary")
    d.add_heading("Текст для раздела 4.3 и выводов",1)
    d.add_paragraph("При исследовании использованы десять непересекающихся наборов начальных состояний генераторов случайных чисел. "
        "При неизменных параметрах детектора средняя полнота классификации технических неисправностей составила "
        +pm(s,"fault_recall")+" %, атак — "+pm(s,"attack_recall")+" %, смешанных событий — "+pm(s,"mixed_recall")
        +" %. Средняя доля ложных срабатываний составила "+pm(s,"mean_fpr")+" %. "
        "Среднее и СКО максимального FPR, рассчитанного отдельно для каждого прогона, равны "+pm(s,"max_fpr")
        +" %, наибольшее наблюдаемое значение среди всех режимов — "+num(s["max_fpr_max"],"max_fpr")+" %. "
        "Ограничение максимального FPR менее 1 % выполнено в "+str(int((runs.max_fpr<.01).sum()))+" из десяти прогонов.")
    d.add_paragraph("Результаты относятся к известным при обучении семействам неисправностей. "
        "Оценена устойчивость фиксированной обученной модели к вариациям имитационных реализаций; "
        "не исследована изменчивость повторного обучения и не подтверждена работоспособность на реальной сети.")
    def add_table(title,df):
        d.add_paragraph(title)
        t=d.add_table(rows=1,cols=len(df.columns));t.style="Table Grid"
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for j,k in enumerate(df.columns):t.rows[0].cells[j].text=str(k)
        for row in df.itertuples(index=False,name=None):
            cells=t.add_row().cells
            for j,value in enumerate(row):cells[j].text=str(value)
        for i,row in enumerate(t.rows):
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.space_after=Pt(2);para.paragraph_format.line_spacing=1
                    for rr in para.runs:rr.font.name="Times New Roman";rr.font.size=Pt(9 if len(df.columns)>5 else 10);rr.bold=(i==0)
        d.add_paragraph()
    with pd.ExcelWriter(root/"Diameter_таблицы_10_прогонов.xlsx",engine="openpyxl") as wr:
        for i,(n,title,keys,fields) in enumerate(TABLES,1):
            q=read(root,n);display=display_table(q,keys,fields)
            add_table(f"Таблица {i} — {title}",display)
            display.to_excel(wr,sheet_name=f"{i:02d}_{n}"[:31],index=False)
        # Numerical tables remain fully editable, unlike the formatted ± cells.
        for n in ("summary","fault_windows","fault_episodes","attack_windows","conditions","scenario_groups","role_fpr","confusion_standard","episode_summary","episode_delay","fpr_distribution","fault_windows_macro","fault_episodes_macro"):
            read(root,"runs_"+n).to_excel(wr,sheet_name=("runs_"+n)[:31],index=False)
        read(root,"exceedances").to_excel(wr,sheet_name="Превышения FPR",index=False)
        read(root,"calibration_fixed").to_excel(wr,sheet_name="Фиксированная калибровка",index=False)
        pd.DataFrame([{"Параметр":k,"Значение":str(v)} for k,v in p.items() if k not in ("fixed_policy",)]).to_excel(wr,sheet_name="Протокол",index=False)
        for ws in wr.sheets.values():
            ws.freeze_panes="B2";ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:
                header=col[0];header.font=Font(name="Arial",bold=True,color="FFFFFF")
                header.fill=PatternFill("solid",fgColor="444444");header.alignment=Alignment(wrap_text=True,vertical="center")
                ws.column_dimensions[get_column_letter(header.column)].width=min(52,max(15,max(len(str(c.value or "")) for c in col)+2))
                for cell in col[1:]:
                    if isinstance(cell.value,float):cell.number_format="0.000000"
    d.add_heading("Сведения о фиксированной калибровке",1)
    cal=read(root,"calibration_fixed")
    d.add_paragraph("Калибровка не повторялась; для её показателей СКО по десяти тестовым прогонам не вычисляется. "
        f"Число калибровочных режимов: {len(cal)}. Средний FPR: {100*cal.normal_fpr.mean():.4f} %, максимальный FPR: {100*cal.normal_fpr.max():.4f} %.")
    d.add_heading("Места обновления диссертации",1)
    d.add_paragraph("В § 4.1 заменить объём выборки и описание статистической обработки; в § 4.3 использовать таблицы и рисунки данного комплекта. "
        "В § 4.8, § 4.9, § 4.11, заключении и приложении Б согласовать показатели с десятью прогонами. "
        "Архитектура и формулы § 3.5.3 не меняются. Номера таблиц в этом комплекте локальные; при вставке согласовать нумерацию и ссылки.")
    d.save(root/"Diameter_текст_и_таблицы_10_прогонов.docx")

def generate(root):
    root=Path(root);out=root/"figures";out.mkdir(exist_ok=True);apply_style();save=Out(str(out));caps={}
    s=read(root,"summary").iloc[0];runs=read(root,"runs_summary")
    def finish(fig,n,cap):
        fig.tight_layout();save(fig,n);caps[n]=cap
    def pct(q,k):return q[k+"_mean"].to_numpy()*100,q[k+"_std"].to_numpy()*100
    def grouped(q,keys,fields,n,cap):
        labs=[" / ".join(label(row[k]) for k in keys) for _,row in q.iterrows()]
        fig,ax=plt.subplots(figsize=(7.1,max(3.0,.38*len(q)+1.2)))
        y=np.arange(len(q));width=.7/len(fields)
        for i,k in enumerate(fields):
            a,b=pct(q,k)
            ax.barh(y+(i-(len(fields)-1)/2)*width,a,height=width,xerr=b,color=["#d4d4d4","#666666","#999999"][i],edgecolor="black",linewidth=.5,capsize=2,label=label(k))
        ax.set_yticks(y,labs);ax.invert_yaxis();ax.set_xlabel("Полнота, %");ax.set_xlim(0,105);ax.legend(loc="lower right",ncol=min(2,len(fields)))
        finish(fig,n,cap)
    # 01 overall recall
    k=["anomaly_recall","attack_recall","fault_recall","fault_alert_recall","mixed_recall"]
    fig,ax=plt.subplots(figsize=(7.1,3.3));y=np.arange(len(k))
    ax.errorbar([100*s[v+"_mean"] for v in k],y,xerr=[100*s[v+"_std"] for v in k],fmt="o",color="black",capsize=3)
    ax.set_yticks(y,[label(v) for v in k]);ax.invert_yaxis();ax.set_xlabel("Полнота, %");ax.set_xlim(0,105)
    finish(fig,"01_cause_recall","Полнота обнаружения и классификации причин нарушений (среднее ± СКО, n = 10).")
    grouped(read(root,"fault_windows"),["type"],["detected","correct"],"02_fault_windows","Обнаружение и классификация неисправностей по семействам (интервалы; среднее ± СКО).")
    grouped(read(root,"attack_windows"),["type"],["detected","correct"],"03_attack_windows","Обнаружение и классификация атак по семействам (среднее ± СКО).")
    cm=read(root,"confusion_standard");truth=["normal","attack","fault","mixed"];pred=truth+["uncertain"]
    a=cm.pivot(index="truth",columns="predicted",values="row_fraction_mean").reindex(index=truth,columns=pred)*100
    b=cm.pivot(index="truth",columns="predicted",values="row_fraction_std").reindex(index=truth,columns=pred)*100
    fig,ax=plt.subplots(figsize=(7.1,3.6));im=ax.imshow(a,cmap="Greys",vmin=0,vmax=100,aspect="auto")
    ax.set_xticks(range(len(pred)),[label(x) for x in pred],rotation=25,ha="right");ax.set_yticks(range(len(truth)),[label(x) for x in truth])
    for i in range(len(truth)):
        for j in range(len(pred)):ax.text(j,i,f"{a.iloc[i,j]:.2f}\n± {b.iloc[i,j]:.2f}",ha="center",va="center",fontsize=7,color="white" if a.iloc[i,j]>65 else "black")
    ax.set_xlabel("Решение");ax.set_ylabel("Истинное состояние");fig.colorbar(im,ax=ax,label="%")
    finish(fig,"04_confusion","Матрица ошибок, нормированная внутри каждого прогона по истинному классу (штатное наблюдение; среднее ± СКО, %).")
    grouped(read(root,"fault_episodes"),["fault"],["detected","correct"],"05_fault_episodes","Обнаружение и классификация эпизодов неисправностей (среднее ± СКО).")
    c=read(root,"fpr_cdf");x=c.fpr.to_numpy()*100;a=c.probability_mean.to_numpy();b=c.probability_std.to_numpy()
    fig,ax=plt.subplots(figsize=(7.1,3.5))
    ax.plot(x,a,color="black",label="Средняя ЭФР");ax.fill_between(x,np.clip(a-b,0,1),np.clip(a+b,0,1),color="#bdbdbd",label="± СКО (ограничено [0; 1])")
    ax.axvline(1,color="black",ls="--");ax.set_xlabel("Максимальный FPR в группе, %");ax.set_ylabel("Эмпирическая доля групп");ax.legend()
    finish(fig,"06_fpr_cdf","Средняя эмпирическая функция распределения максимального FPR и межпрогонное СКО.")
    q=read(root,"conditions")
    grouped(q,["condition","sensor"],["fault_recall","attack_recall","mixed_recall"],"07_sensor_recall","Полнота классификации по режимам наблюдения (среднее ± СКО).")
    def fpr_plot(q,keys,n,cap):
        fig,ax=plt.subplots(figsize=(7.1,max(3.0,.4*len(q)+1.2)));y=np.arange(len(q))
        for i,k in enumerate(("mean_fpr" if "mean_fpr_mean" in q else "normal_fpr","max_fpr")):
            a,b=pct(q,k);ax.barh(y+(i-.5)*.34,a,.34,xerr=b,color=["#cccccc","#555555"][i],edgecolor="black",capsize=2,label=label(k))
        ax.set_yticks(y,[" / ".join(label(row[k]) for k in keys) for _,row in q.iterrows()]);ax.invert_yaxis()
        ax.axvline(1,color="black",ls="--");ax.set_xlabel("FPR, %");ax.legend()
        finish(fig,n,cap)
    fpr_plot(q,["condition","sensor"],"08_sensor_fpr","Средний и максимальный FPR по условиям наблюдения (среднее ± СКО по прогонам).")
    d=read(root,"episode_delay");fig,ax=plt.subplots(figsize=(7.1,3.4));y=np.arange(len(d))
    for i,k in enumerate(("median_delay_s","p95_delay_s")):
        ax.barh(y+(i-.5)*.34,d[k+"_mean"],.34,xerr=d[k+"_std"],color=["#cccccc","#555555"][i],edgecolor="black",capsize=2,label=label(k))
    ax.set_yticks(y,[label(v) for v in d.cause]);ax.invert_yaxis();ax.set_xlabel("Задержка, с");ax.legend()
    finish(fig,"09_delay","Медиана и 95-й процентиль задержки обнаружения по прогонам (среднее ± СКО; обнаруженные эпизоды, штатный режим).")
    cal=read(root,"calibration_fixed")
    fig,ax=plt.subplots(figsize=(5.4,3.4));x=np.arange(2);a=[100*cal.normal_fpr.mean(),100*cal.normal_fpr.max()]
    b=[100*s.mean_fpr_mean,100*s.max_fpr_mean];sd=[100*s.mean_fpr_std,100*s.max_fpr_std]
    ax.bar(x-.18,a,.36,color="#ccc",edgecolor="black",label="Фиксированная калибровка")
    ax.bar(x+.18,b,.36,yerr=sd,color="#555",edgecolor="black",capsize=3,label="Тест: среднее ± СКО")
    ax.set_xticks(x,["Средний","Максимальный"]);ax.axhline(1,ls="--",color="black");ax.set_ylabel("FPR, %");ax.legend()
    finish(fig,"10_cal_test","FPR фиксированной калибровки и десяти тестовых прогонов. Калибровка не повторялась.")
    fpr_plot(read(root,"role_fpr"),["role"],"11_role_fpr","FPR по типам узлов (среднее ± СКО по прогонам).")
    fig,ax=plt.subplots(figsize=(5.7,3.4));k=["baseline_fpr","additional_fpr","mean_fpr"]
    ax.bar(np.arange(3),[100*s[v+"_mean"] for v in k],yerr=[100*s[v+"_std"] for v in k],color=["#ddd","#999","#555"],edgecolor="black",capsize=3)
    ax.set_xticks(range(3),["Исходный\nкаскад","Дополнительные\nмодули","Итоговый\nдетектор"]);ax.set_ylabel("FPR, %")
    finish(fig,"12_components","Вклад составляющих в FPR (среднее ± СКО; СКО суммы вычисляется отдельно).")
    fig,ax=plt.subplots(figsize=(7.1,3.4));ax.plot(runs.trial,runs.max_fpr*100,"o-",color="black",label="Максимальный")
    ax.plot(runs.trial,runs.mean_fpr*100,"s--",color="#666",label="Средний");ax.axhline(1,ls=":",color="black");ax.set_xticks(runs.trial)
    ax.set_xlabel("Номер независимого прогона");ax.set_ylabel("FPR, %");ax.legend()
    finish(fig,"13_run_fpr","Средний и максимальный FPR каждого из десяти независимых прогонов.")
    fig,ax=plt.subplots(figsize=(7.1,3.4))
    for k,m,ls in (("fault_recall","o","-"),("attack_recall","s","--"),("mixed_recall","^",":")):
        ax.plot(runs.trial,runs[k]*100,marker=m,ls=ls,color="black",label=label(k))
    ax.set_xticks(runs.trial);ax.set_xlabel("Номер независимого прогона");ax.set_ylabel("Полнота, %");ax.set_ylim(0,105);ax.legend()
    finish(fig,"14_run_recall","Полнота классификации причин по десяти независимым прогонам.")
    (out/"captions.md").write_text("# Подписи к рисункам\n\n"+"\n\n".join(f"**{n}** — {v}" for n,v in caps.items()),encoding="utf-8")
    assert len(save.saved)==14
    assert all((out/(n+"."+ext)).stat().st_size>0 for n in save.saved for ext in ("png","pdf","svg"))
    make_tables(root)
    print("TEN_RUN_PACKAGE_COMPLETE",len(save.saved),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True)
    generate(p.parse_args().root)
