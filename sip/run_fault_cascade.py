"""Fresh-seed comparison, open-set and attribution metrics kept separate."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sip_fault_robust import generate_robust, ExtraFault
from sip_fault_detector import FaultAwareDetector, CLASSES
from sip_fault_cascade import CascadeDetector
from run_fault_robustness import incident_metrics

SPLITS = {"train": tuple(range(2101,2107)), "validation": tuple(range(2201,2204)),
          "transfer": tuple(range(2301,2305)), "unseen": tuple(range(2401,2405))}


def load(seeds, regime, exclude=None):
    return pd.concat([generate_robust(s, regime, evidence=True,
                                    exclude_fault=exclude) for s in seeds],
                     ignore_index=True)


def summarize(test, pred, alarm, out, tag):
    y = test.incident_class.to_numpy()
    norm = y == "normal"
    accepted = pred != "unknown"
    df = test[["run_id","node_id","interval","incident_class","fault_type",
               "attack_type"]].copy()
    df["prediction"], df["alarm"] = pred, alarm
    df.to_csv(out / f"{tag}_predictions.csv", index=False)
    incidents = incident_metrics(test, pred)
    incidents.to_csv(out / f"{tag}_incidents.csv", index=False)
    # Binary incident detection irrespective of cause, using same grouping.
    temp = test.copy()
    temp.loc[~norm,"incident_class"] = "anomaly"
    det = incident_metrics(temp, np.where(alarm,"anomaly","normal"))
    det.to_csv(out / f"{tag}_alarm_incidents.csv", index=False)
    return dict(macro_f1=float(f1_score(y,pred,labels=list(CLASSES),average="macro")),
                coverage=float(accepted.mean()),
                normal_alarm_rate=float(alarm[norm].mean()),
                normal_rejection_rate=float((pred[norm]=="unknown").mean()),
                anomaly_recall=float(alarm[~norm].mean()),
                incident_alarm_recall=float(det.detected.mean()),
                incident_exact_recall=float(incidents.detected.mean()),
                fault_as_attack_rate=float((pred[y=="fault"]=="attack").mean()),
                per_class={c:dict(support=int((y==c).sum()),
                    recall=float((pred[y==c]==c).mean()),
                    alarm_recall=float(alarm[y==c].mean()),
                    coverage=float(accepted[y==c].mean())) for c in CLASSES},
                held_out={f:dict(support=int(m.sum()),
                    alarm_recall=float(alarm[m].mean()),
                    exact_fault_recall=float((pred[m]=="fault").mean()),
                    unknown_rate=float((pred[m]=="unknown").mean()),
                    attack_rate=float((pred[m]=="attack").mean()),
                    normal_rate=float((pred[m]=="normal").mean()))
                    for f in sorted(set(test.fault_type)-{"none"})
                    if (m:=test.fault_type.eq(f).to_numpy()).any()})


def validation_matched_alarm(model, validation, target_fpr=.01):
    """Thresholds selected on normal validation observations only.

    For the cascade, the hard availability check is retained. If the
    availability floor alone exceeds target_fpr, disclose infeasibility.
    A percentile of scores is selected among non-hard-alert rows using
    the remaining false-alarm budget. No test threshold is fitted.
    """
    normal=validation.loc[validation.incident_class=="normal"]
    score, hard=alarm_score(model,normal)
    budget=int(np.floor(target_fpr*len(normal)))-int(hard.sum())
    values=np.sort(score[~hard])[::-1]
    threshold=(np.inf if budget<0 else -np.inf if budget>=len(values)
               else float(values[budget]))
    actual=float((hard | (score>threshold)).mean())
    return threshold,actual,budget>=0


def alarm_score(model, df):
    cause=model.cause if isinstance(model,CascadeDetector) else model
    p=cause.predict_proba(df)
    normal_idx=list(cause.model.classes_).index("normal")
    score=1-p[:,normal_idx]
    hard=np.zeros(len(df),bool)
    if isinstance(model,CascadeDetector):
        if model.use_availability:
            hard=np.logical_or.reduce(model.evidence_flags(df))
        if model.use_open:
            # Convert open-set score to a monotonic [0,1] scale relative
            # to its frozen normal-reference threshold.
            raw=model.anomaly_score(df)
            relative=np.clip(raw/max(model.open_threshold,1e-9)*.5,0,1)
            score=np.maximum(score,relative)
    return score,hard


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="sip_fault_cascade_results")
    parser.add_argument("--exclude-fault",default=None)
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    data={k:load(v,"development" if k in ("train","validation") else k,
                 args.exclude_fault) for k,v in SPLITS.items()}
    for f in ExtraFault:
        assert f.value not in set(data["train"].fault_type)
        assert f.value not in set(data["validation"].fault_type)
    if args.exclude_fault:
        assert args.exclude_fault not in set(data["train"].fault_type)
        assert args.exclude_fault not in set(data["validation"].fault_type)
    train,val=data["train"],data["validation"]
    models={
        "hgb":FaultAwareDetector(use_ticd=False).fit(train).calibrate(val),
        "ticd_hgb":FaultAwareDetector(use_ticd=True).fit(train).calibrate(val),
        "cascade_no_evidence":CascadeDetector(use_evidence=False).fit(train).calibrate(val),
        "cascade_no_open":CascadeDetector(use_open=False).fit(train).calibrate(val),
        "cascade_no_availability":CascadeDetector(use_availability=False).fit(train).calibrate(val),
        "cascade":CascadeDetector().fit(train).calibrate(val),
    }
    results={"splits":SPLITS,"excluded":args.exclude_fault,
             "rows":{k:len(v) for k,v in data.items()}}
    for name,model in models.items():
        joblib.dump(model,out/f"{name}.joblib")
        threshold, val_fpr, feasible=validation_matched_alarm(model,val)
        results[name]={"matched_alarm_calibration":dict(
            threshold=float(threshold) if np.isfinite(threshold) else None,
            validation_fpr=val_fpr,target_fpr=.01,feasible=bool(feasible))}
        for split in ("transfer","unseen"):
            test=data[split]
            pred=model.predict(test)
            if isinstance(model,CascadeDetector):
                detail=model.predict_details(test)
                alarm=detail["alarm"]
            else:
                alarm=model.predict(test,abstain=False)!="normal"
            results[name][split]=summarize(test,pred,alarm,out,f"{name}_{split}")
            score,hard=alarm_score(model,test)
            matched=hard | (score>threshold)
            norm=test.incident_class.eq("normal").to_numpy()
            results[name][split]["matched_alarm"]={
                "test_fpr":float(matched[norm].mean()),
                "anomaly_recall":float(matched[~norm].mean()),
                "held_out_recall":{f.value:float(matched[m].mean())
                    for f in ExtraFault
                    if (m:=test.fault_type.eq(f.value).to_numpy()).any()}}
            pd.DataFrame({"run_id":test.run_id,"node_id":test.node_id,
                          "interval":test.interval,"matched_alarm":matched,
                          "score":score}).to_csv(out/f"{name}_{split}_matched.csv",index=False)
    (out/"metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
