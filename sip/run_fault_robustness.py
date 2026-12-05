"""Locked development splits and new transfer/unknown-family tests."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sip_fault_robust import generate_robust, ExtraFault
from sip_fault_detector import FaultAwareDetector
from run_fault_experiment import evaluate

SPLITS = {
    "train": (1101, 1102, 1103, 1104, 1105, 1106),
    "validation": (1201, 1202, 1203),
    "transfer": (1301, 1302, 1303, 1304),
    "unseen": (1401, 1402, 1403, 1404),
}


def incident_metrics(df, pred, interval_s=20):
    """First correct decision within each contiguous labeled incident."""
    work = df[["run_id", "node_id", "interval", "incident_class",
               "attack_type", "fault_type"]].copy()
    work["prediction"] = pred
    work = work.sort_values(["run_id", "node_id", "interval"])
    records = []
    for (run, node), group in work.groupby(["run_id", "node_id"]):
        keys = ["incident_class", "attack_type", "fault_type"]
        boundaries = group[keys].ne(group[keys].shift()).any(axis=1)
        boundaries |= group.interval.diff().ne(1)
        for _, event in group.groupby(boundaries.cumsum()):
            first = event.iloc[0]
            if first.incident_class == "normal":
                continue
            correct = event.loc[event.prediction == first.incident_class]
            records.append(dict(run_id=int(run), node_id=int(node),
                start=int(first.interval), cause=first.incident_class,
                attack_type=first.attack_type, fault_type=first.fault_type,
                length=len(event), detected=not correct.empty,
                delay_s=None if correct.empty else
                int((correct.interval.iloc[0] - first.interval) * interval_s)))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="sip_fault_robust_results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    for split, seeds in SPLITS.items():
        regime = "development" if split in ("train", "validation") else split
        data[split] = pd.concat([generate_robust(s, regime) for s in seeds],
                                ignore_index=True)
    all_seeds = sum(SPLITS.values(), ())
    assert len(set(all_seeds)) == len(all_seeds)
    unseen = {x.value for x in ExtraFault}
    assert not unseen.intersection(data["train"].fault_type)
    assert not unseen.intersection(data["validation"].fault_type)
    assert unseen.issubset(data["unseen"].fault_type)
    results = {"splits": SPLITS, "rows": {k: len(v) for k, v in data.items()}}
    for name, hybrid in (("hgb", False), ("ticd_hgb", True)):
        model = FaultAwareDetector(use_ticd=hybrid).fit(data["train"]).calibrate(data["validation"])
        joblib.dump(model, out / f"{name}.joblib")
        results[name] = {}
        for split in ("transfer", "unseen"):
            test = data[split]
            tag = f"{name}_{split}"
            pred = model.predict(test)
            report = evaluate(model, test, out, tag)
            incidents = incident_metrics(test, pred)
            incidents.to_csv(out / f"{tag}_incidents.csv", index=False)
            report["incident_recall"] = {
                c: float(g.detected.mean()) for c, g in incidents.groupby("cause")}
            report["median_delay_detected_s"] = {
                c: float(g.delay_s.median()) if g.detected.any() else None
                for c, g in incidents.groupby("cause")}
            report["held_out_faults"] = {}
            for f in sorted(unseen):
                mask = test.fault_type.eq(f).to_numpy()
                if mask.any():
                    report["held_out_faults"][f] = {
                        "support": int(mask.sum()),
                        "fault_recall": float((pred[mask] == "fault").mean()),
                        "unknown_rate": float((pred[mask] == "unknown").mean()),
                        "attack_rate": float((pred[mask] == "attack").mean()),
                        "miss_as_normal": float((pred[mask] == "normal").mean())}
            results[name][split] = report
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
