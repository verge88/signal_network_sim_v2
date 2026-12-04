"""Evidence-matched comparison and leave-one-fault-family-out protocol."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sip_fault_sim import FaultType
from sip_fault_robust import ExtraFault, generate_robust
from sip_fault_detector import FaultAwareDetector
from sip_fault_cascade import CascadeDetector
from sip_fault_diagnosis import (DiagnosticCascade, EvidenceAttributor,
                                 add_causal_history)
from run_fault_cascade import summarize, alarm_score, validation_matched_alarm

FAMILIES = tuple(x.value for x in (*FaultType, *ExtraFault))
SPLITS = {"train":tuple(range(3101,3107)), "validation":tuple(range(3201,3204)),
          "test":tuple(range(3301,3305))}
SYMPTOMS = {"service_outage":"symptom_sip_silence",
            "cu_endpoint_failure":"symptom_cu_path",
            "counter_snapshot_failure":"symptom_stale_window"}


def load(seeds, regime, exclude=None):
    raw = pd.concat([generate_robust(s,regime,evidence=True,exclude_fault=exclude)
                     for s in seeds],ignore_index=True)
    return add_causal_history(raw)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="sip_fault_diagnosis_results")
    parser.add_argument("--exclude",choices=FAMILIES,default=None)
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    train=load(SPLITS["train"],"development_all",args.exclude)
    val=load(SPLITS["validation"],"development_all",args.exclude)
    test=load(SPLITS["test"],"unseen")
    for x in (train,val):
        assert set(x.fault_type)-{"none"} == set(FAMILIES)-({args.exclude} if args.exclude else set())
    assert set(test.fault_type)-{"none"} == set(FAMILIES)
    candidates={
        "legacy_hgb":FaultAwareDetector(use_ticd=False),
        "legacy_ticd_hgb":FaultAwareDetector(use_ticd=True),
        "legacy_cascade":CascadeDetector(),
        "evidence_hgb":EvidenceAttributor(use_ticd=False),
        "evidence_ticd_hgb":EvidenceAttributor(use_ticd=True),
        "diagnostic_cascade":DiagnosticCascade(),
        "diagnostic_no_ticd":DiagnosticCascade(use_ticd=False),
    }
    # Keep LOFO computationally bounded; each fold uses the same three
    # primary methods and a test set that never enters fit/calibration.
    if args.exclude:
        candidates={k:v for k,v in candidates.items() if k in (
            "evidence_hgb","diagnostic_cascade","diagnostic_no_ticd")}
    results={"excluded":args.exclude,"splits":SPLITS,
             "rows":dict(train=len(train),validation=len(val),test=len(test)),
             "models":{}}
    y=test.incident_class.to_numpy()
    norm=y=="normal"
    for name,model in candidates.items():
        model.fit(train).calibrate(val)
        pred=model.predict(test)
        if isinstance(model,CascadeDetector):
            detail=model.predict_details(test)
            alarm=detail["alarm"]
        else:
            detail={}
            alarm=model.predict(test,abstain=False)!="normal"
        report=summarize(test,pred,alarm,out,name)
        # Report held-out fault-only windows separately; mixed events do not
        # belong in the denominator of exact fault-only attribution.
        if args.exclude:
            m=test.fault_type.eq(args.exclude).to_numpy() & (y=="fault")
            report["excluded_fault_only"]={
                "support":int(m.sum()),"alarm_recall":float(alarm[m].mean()),
                "exact_fault_recall":float((pred[m]=="fault").mean()),
                "unknown_rate":float((pred[m]=="unknown").mean()),
                "attack_rate":float((pred[m]=="attack").mean()),
                "normal_rate":float((pred[m]=="normal").mean())}
        threshold,vfpr,feasible=validation_matched_alarm(model,val)
        score,hard=alarm_score(model,test)
        matched=hard | (score>threshold)
        report["matched_alarm"]={"validation_fpr":vfpr,"feasible":bool(feasible),
            "test_fpr":float(matched[norm].mean()),
            "recall":float(matched[~norm].mean())}
        if args.exclude:
            report["matched_alarm"]["excluded_fault_recall"]=float(matched[m].mean())
        if "symptom_cu_path" in detail:
            report["operational_symptoms"]={}
            for family,key in SYMPTOMS.items():
                m=test.fault_type.eq(family).to_numpy() & (y=="fault")
                flag=detail[key]
                report["operational_symptoms"][family]={
                    "support":int(m.sum()),"symptom_recall":float(flag[m].mean()),
                    "normal_flag_rate":float(flag[norm].mean()),
                    "attack_flag_rate":float(flag[y=="attack"].mean())}
            pd.DataFrame({k:v for k,v in detail.items() if k.startswith("symptom_") or
                          k in ("review","alarm","prediction")}).assign(
                run_id=test.run_id,node_id=test.node_id,interval=test.interval
            ).to_csv(out/f"{name}_symptoms.csv",index=False)
        results["models"][name]=report
        joblib.dump(model,out/f"{name}.joblib")
    (out/"metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
