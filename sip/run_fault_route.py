"""Fresh-seed equal-observation comparison and family holdout protocol."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sip_fault_detector import CLASSES
from sip_fault_diagnosis import DiagnosticCascade, EvidenceAttributor
from sip_fault_multilabel import MultiLabelDetector
from run_fault_diagnosis import FAMILIES
from sip_fault_diagnosis import add_causal_history
from sip_fault_pairs import generate_pairs, TRAIN_PAIRS, TEST_PAIRS
from sip_fault_guard import GuardedMultiLabel
from sip_fault_temporal import TemporalAttributor,TemporalMultiLabel,TemporalGuard,prepare
from sip_fault_temporal_pairs import PAIR_SPLITS
from sip_fault_stable import StableDetector,prepare_stable
from sip_fault_joint import JointStableDetector
from sip_fault_route_detector import RouteJointDetector
from sip_route_evidence import generate_route,ROUTE_FEATURES
from sip_fault_stable_pairs import generate_stable,CAPACITIES
from run_fault_cascade import summarize, alarm_score, validation_matched_alarm

SPLITS={"train":tuple(range(9101,9109)),"validation":tuple(range(9201,9207)),
        "test":tuple(range(9301,9317))}


def heads_from_prediction(pred):
    a=np.where(pred=="unknown",-1,np.isin(pred,["attack","mixed"]).astype(int))
    f=np.where(pred=="unknown",-1,np.isin(pred,["fault","mixed"]).astype(int))
    return a,f


def head_metrics(y,pred):
    pos=y==1; neg=~pos
    return dict(recall=float((pred[pos]==1).mean()),
                false_positive_rate=float((pred[neg]==1).mean()),
                positive_rejection=float((pred[pos]==-1).mean()),
                negative_rejection=float((pred[neg]==-1).mean()),
                precision=float((y[pred==1]==1).mean()) if (pred==1).any() else 0.)


def load(seeds,split,exclude=None,profile='standard'):
    return prepare_stable(pd.concat([generate_route(s,split,exclude,profile)
                              for s in seeds],ignore_index=True))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="sip_fault_route_results")
    parser.add_argument("--exclude",choices=FAMILIES,default=None)
    parser.add_argument("--profile",choices=["standard","ambiguous"],default="standard")
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    train=load(SPLITS["train"],"train",args.exclude)
    val=load(SPLITS["validation"],"validation",args.exclude)
    test=load(SPLITS["test"],"test",profile=args.profile)
    for x in (train,val):
        assert set(x.fault_type)-{"none"}==set(FAMILIES)-({args.exclude} if args.exclude else set())
    assert len(set(sum(SPLITS.values(),())))==sum(map(len,SPLITS.values()))
    models={"joint":JointStableDetector(),
            "route_flow":RouteJointDetector(route_mode="flow"),
            "route_full":RouteJointDetector(),
            "route_full_no_ticd":RouteJointDetector(use_ticd=False)}
    if not args.exclude or args.exclude=="routing_misconfig":
        models["route_full_no_route_guard"]=RouteJointDetector(route_guard=False)
        models["route_full_no_guard"]=RouteJointDetector(use_guard=False)
    results={"excluded":args.exclude,"splits":SPLITS,
             "rows":{k:len(v) for k,v in (("train",train),("validation",val),("test",test))},
             "pair_splits":{k:[[a.value,f.value] for a,f in v if k=="test" or f.value!=args.exclude] for k,v in PAIR_SPLITS.items()}, "capacity_schedule":CAPACITIES,"test_profile":args.profile,"models":{}}
    y=test.incident_class.to_numpy();norm=y=="normal"
    ya=test.is_attack.to_numpy();yf=test.is_fault.to_numpy()
    for name,model in models.items():
        model.fit(train).calibrate(val)
        if isinstance(model,MultiLabelDetector):
            d=model.predict_details(test)
            pred,alarm=d["prediction"],d["alarm"]
            a,f=d["attack_state"],d["fault_state"]
            matched=d["matched_alarm"]
            calibration=dict(thresholds=model.thresholds.tolist(),margin=model.margin,
                 validation_fpr=model.validation_alarm_fpr,
                 alarm_budget_feasible=model.alarm_budget_feasible,
                 security_constraint_feasible=model.validation_security_constraint_feasible,
                 validation_fault_security_rate=model.validation_fault_security_rate,
                 validation_coverage=model.validation_coverage)
        else:
            pred=model.predict(test)
            alarm=(model.predict_details(test)["alarm"] if isinstance(model,DiagnosticCascade)
                   else model.predict(test,abstain=False)!="normal")
            a,f=heads_from_prediction(pred)
            t,vfpr,feasible=validation_matched_alarm(model,val)
            score,hard=alarm_score(model,test)
            matched=hard|(score>t)
            calibration=dict(validation_fpr=vfpr,alarm_budget_feasible=bool(feasible))
            d={}
        if isinstance(model,GuardedMultiLabel):
            calibration["guard"]=model.guard_validation
        if isinstance(model,MultiLabelDetector):
            calibration["heads"]=model.head_calibration
        if isinstance(model,StableDetector):
            calibration["stable_alarm"]=model.stable_calibration
            calibration["final"]=model.final_calibration
        if isinstance(model,JointStableDetector):
            calibration["joint"]=model.joint_calibration
        report=summarize(test,pred,alarm,out,name)
        report["routing_specific"]={}
        for label,mask in (
            ("pure_proxy_compromise",test.attack_type.eq("proxy_compromise").to_numpy()&(y=="attack")),
            ("pure_routing_misconfig",test.fault_type.eq("routing_misconfig").to_numpy()&(y=="fault")),
            ("mixed_routing",test.fault_type.eq("routing_misconfig").to_numpy()&(y=="mixed")),
            ("benign_proxy_reroute",test.node_type.eq("PROXY").to_numpy()&test.normal_event.eq("reroute").to_numpy()&norm)):
            if mask.any():
                report["routing_specific"][label]=dict(support=int(mask.sum()),
                    alarm_recall=float(alarm[mask].mean()),
                    exact_recall=float((pred[mask]==y[mask]).mean()),
                    security_positive=float((a[mask]==1).mean()),
                    fault_positive=float((f[mask]==1).mean()),
                    unknown=float((pred[mask]=="unknown").mean()),
                    flow_observed=float(test.route_policy_residual.notna().to_numpy()[mask].mean()),
                    config_observed=float(test.route_config_policy_residual.notna().to_numpy()[mask].mean()))
        if "gate_deferred" in d:
            report["gate_deferral"]={c:float(d["gate_deferred"][y==c].mean()) for c in CLASSES}
        # Run-level paired summaries for subsequent clustered comparison.
        report["per_run"]={}
        for run,g in test.groupby("run_id"):
            ix=g.index.to_numpy()
            yr=y[ix]
            pr=pred[ix]
            ar=alarm[ix]
            from sklearn.metrics import f1_score
            report["per_run"][str(run)]={
                "macro_f1":float(f1_score(yr,pr,labels=list(CLASSES),average="macro")),
                "alarm_recall":float(ar[yr!="normal"].mean()),
                "fpr":float(ar[yr=="normal"].mean()),
                "mixed_recall":float((pr[yr=="mixed"]=="mixed").mean()),
                "fault_false_security":float((a[ix][yr=="fault"]==1).mean())}
        if "security_deferred" in d:
            report["guard_deferral"]={
                c:float(d["security_deferred"][y==c].mean()) for c in CLASSES}
        report["mixed_by_pair"]={}
        for (at,ft),g in test.loc[y=="mixed"].groupby(["attack_type","fault_type"]):
            ix=g.index.to_numpy()
            report["mixed_by_pair"][at+"+"+ft]={
                "support":int(len(ix)),"exact_recall":float((pred[ix]=="mixed").mean()),
                "alarm_recall":float(alarm[ix].mean()),
                "security_recall":float((a[ix]==1).mean()),
                "fault_recall":float((f[ix]==1).mean())}
        report["attack_head"]=head_metrics(ya,a)
        report["fault_head"]=head_metrics(yf,f)
        report["mixed_partial"]={"attack_recall":float((a[y=="mixed"]==1).mean()),
                                  "fault_recall":float((f[y=="mixed"]==1).mean()),
                                  "both_recall":float(((a==1)&(f==1))[y=="mixed"].mean())}
        report["fault_only_false_security"]=float((a[y=="fault"]==1).mean())
        report["attack_only_false_fault"]=float((f[y=="attack"]==1).mean())
        report["calibration"]=calibration
        report["matched_alarm"]={"test_fpr":float(matched[norm].mean()),
                                 "recall":float(matched[~norm].mean())}
        if args.exclude:
            m=test.fault_type.eq(args.exclude).to_numpy()&(y=="fault")
            report["excluded_fault_only"]={"support":int(m.sum()),
                 "alarm_recall":float(alarm[m].mean()),
                 "matched_alarm_recall":float(matched[m].mean()),
                 "fault_head_recall":float((f[m]==1).mean()),
                 "exact_fault_recall":float((pred[m]=="fault").mean()),
                 "false_security":float((a[m]==1).mean()),
                 "unknown_rate":float((pred[m]=="unknown").mean()),
                 "normal_rate":float((pred[m]=="normal").mean())}
        pd.DataFrame(dict(run_id=test.run_id,node_id=test.node_id,interval=test.interval,
             incident_class=y,attack_target=ya,fault_target=yf,
             attack_state=a,fault_state=f,prediction=pred,alarm=alarm,matched_alarm=matched,
             **{k:test[k].to_numpy() for k in ROUTE_FEATURES},
             **{k:d[k] for k in ("attack_score","fault_score","anomaly_score","security_deferred","security_support","security_distance","gate_deferred") if k in d})
             ).to_csv(out/f"{name}_heads.csv",index=False)
        joblib.dump(model,out/f"{name}.joblib")
        results["models"][name]=report
    (out/"metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
