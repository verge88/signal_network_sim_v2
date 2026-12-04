"""Reproducible, run-disjoint train/validation/test evaluation."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, average_precision_score)
from sip_fault_sim import generate_run
from sip_fault_detector import FaultAwareDetector, CLASSES, OBSERVATIONS

SPLITS = {"train": (101, 102, 103, 104, 105, 106),
          "validation": (201, 202, 203),
          "test": (301, 302, 303, 304)}


def load_runs(seeds):
    return pd.concat([generate_run(s) for s in seeds], ignore_index=True)


def evaluate(model, test, out, name):
    y = test["incident_class"].to_numpy()
    forced = model.predict(test, abstain=False)
    pred = model.predict(test)
    p = model.predict_proba(test)
    accepted = pred != "unknown"
    labels = [*CLASSES, "unknown"]
    pd.DataFrame(confusion_matrix(y, pred, labels=labels),
                 index=labels, columns=labels).to_csv(out / f"{name}_confusion.csv")
    pd.DataFrame(classification_report(
        y, pred, labels=list(CLASSES), output_dict=True,
        zero_division=0)).T.to_csv(out / f"{name}_report.csv")
    diagnostics = test[["run_id", "interval", "node_id", "incident_class",
                        "attack_type", "fault_type", "normal_event"]].copy()
    diagnostics["prediction"] = pred
    diagnostics["forced_prediction"] = forced
    diagnostics["confidence"] = p.max(axis=1)
    diagnostics.to_csv(out / f"{name}_predictions.csv", index=False)
    rows = []
    for field in ("attack_type", "fault_type"):
        for subtype in sorted(set(test[field]) - {"none"}):
            mask = test[field].eq(subtype).to_numpy()
            exact = pred[mask] == y[mask]
            rows.append(dict(kind=field, subtype=subtype,
                             support=int(mask.sum()), exact_recall=float(exact.mean()),
                             unknown_rate=float((pred[mask] == "unknown").mean())))
    pd.DataFrame(rows).to_csv(out / f"{name}_subtypes.csv", index=False)
    # Class-level exact recall counts rejected cases as errors.
    result = dict(threshold=model.threshold,
                  coverage=float(accepted.mean()),
                  forced_macro_f1=float(f1_score(y, forced, labels=list(CLASSES),
                                                 average="macro")),
                  selective_macro_f1=float(f1_score(y, pred, labels=list(CLASSES),
                                                    average="macro")),
                  accepted_accuracy=float((pred[accepted] == y[accepted]).mean())
                  if accepted.any() else None,
                  per_class={c: dict(support=int((y == c).sum()),
                                    recall=float((pred[y == c] == c).mean()),
                                    coverage=float(accepted[y == c].mean()))
                             for c in CLASSES},
                  false_alarm_rate=float(np.isin(pred[y == "normal"],
                                                ["attack", "fault", "mixed"]).mean()),
                  fault_as_attack_rate=float((pred[y == "fault"] == "attack").mean()),
                  attack_as_fault_rate=float((pred[y == "attack"] == "fault").mean()),
                  anomaly_average_precision=float(average_precision_score(
                      y != "normal", 1 - p[:, list(model.model.classes_).index("normal")])))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="sip_fault_results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    assert len(set(sum(SPLITS.values(), ()))) == sum(map(len, SPLITS.values()))
    train, val, test = [load_runs(s) for s in SPLITS.values()]
    summary = {"splits": SPLITS, "features": OBSERVATIONS,
               "rows": [len(train), len(val), len(test)]}
    for name, hybrid in (("hgb", False), ("ticd_hgb", True)):
        model = FaultAwareDetector(use_ticd=hybrid).fit(train).calibrate(val)
        summary[name] = evaluate(model, test, out, name)
        joblib.dump(model, out / f"{name}.joblib")
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
