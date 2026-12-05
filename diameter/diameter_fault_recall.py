"""Train a fault specialist on all nine simulated Diameter fault families."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import diameter_fault_diagnosis_v27 as previous

P = previous.P
FAMILIES = previous.KNOWN + previous.NEW
TRAIN_VIEWS = ("standard", "weak", "off")
TEST_PHASES = ("test_nominal", "test_inter", "test_fast")
BASELINE = "Structural diagnosis"
TARGET = 0.90
FPR_POLICIES = {"low_fpr": 0.01, "moderate_fpr": 0.03}
CALIBRATION_RECALL_TARGET = 0.94
ATTACK_RELABEL_BUDGET = 0.025
BASE_COLUMNS = (
    "obs_total_messages", "obs_entropy", "obs_inbound_outbound_ratio",
    "obs_n_unique_peers", "obs_s6a_dominance_ratio", "obs_s6a_top2_ratio",
    "obs_s6a_gini", "cu_rtt_delay_ms", "cu_response_time_jitter",
) + P.PROFILE_COLUMNS


def seed_for(split, family, replicate=0, condition=0):
    return (
        {"train": 510000, "cal": 520000, "test": 530000}[split]
        + 100 * previous.NEW.index(family) + 10 * replicate + condition
    )


def trailing_mean(values, segments, span, minimum):
    return values.groupby(segments, sort=False).transform(
        lambda group: group.rolling(span, min_periods=minimum).mean()
    )


def relative_telemetry(data, features):
    """Use only received observations and each node's commissioning history."""
    valid = features["valid_report"].eq(1)
    raw = features[list(BASE_COLUMNS)].copy()
    raw["obs_total_messages"] = np.log1p(raw["obs_total_messages"].clip(lower=0))
    counts = features[list(P.REPORT[1:6])]
    shares = counts.div(counts.sum(axis=1, min_count=1).replace(0, np.nan), axis=0)
    raw = raw.join(shares.add_suffix("_share"))
    raw["report_received"] = features["cu_delivered"]
    raw["valid_report_fraction"] = valid.astype(float)
    raw["report_integrity"] = features["integrity_check"]

    node = data["node_id"]
    segments = (node.ne(node.shift()) | data["interval"].ne(data["interval"].shift() + 1)).cumsum()
    warm = data["interval"].lt(P.WARMUP)
    reference = raw.loc[warm].groupby(node[warm], sort=False).median()
    center = reference.reindex(node.to_numpy()).set_axis(raw.index)
    deviations = raw - center
    signals = {
        f"relative_{col}_{span}": trailing_mean(deviations[col], segments, span, minimum)
        for col in deviations
        for span, minimum in ((4, 2), (12, 4), (24, 8))
    }
    for col in ("obs_total_messages", "obs_s6a_dominance_ratio", "cu_rtt_delay_ms"):
        recent = trailing_mean(deviations[col], segments, 5, 2).abs()
        signals[f"relative_{col}_absolute_12"] = trailing_mean(recent, segments, 12, 4)
    return pd.DataFrame(signals, index=data.index).astype(np.float32)


def views(seed, phase, family, profile, modes):
    data, events = previous.simulate_world(seed, phase, profile, family)
    keep = data["interval"].ge(P.WARMUP)
    frame = data.loc[keep].reset_index(drop=True)
    physical = pd.concat([previous.V.extract(data), previous.T.dynamics(data)], axis=1)
    relative = relative_telemetry(data, physical).loc[keep].reset_index(drop=True)
    for mode in modes:
        baseline = previous.R.view(data, physical, mode).loc[keep].reset_index(drop=True)
        yield mode, frame, events, baseline, relative


def augment(base, relative):
    return pd.concat([base, relative], axis=1).astype(np.float32)


def specialist_scores(model, features, frame):
    window = model.predict_proba(features)[:, 1]
    segments = (frame["node_id"].ne(frame["node_id"].shift()) |
                frame["interval"].ne(frame["interval"].shift() + 1)).cumsum()
    series = pd.Series(window, index=frame.index)
    smoothed = trailing_mean(series, segments, 3, 2)
    recent = smoothed.groupby(segments, sort=False).transform(
        lambda group: group.rolling(8, min_periods=1).max()
    )
    return {"window": window, "persistent": np.fmax(window, recent.to_numpy())}


def add_fault_evidence(baseline, evidence, mixed_evidence):
    """Retain attack evidence when the specialist also detects a fault."""
    prediction = baseline.copy()
    has_attack = np.isin(baseline, ("attack", "mixed"))
    prediction[evidence & ~has_attack] = "fault"
    prediction[mixed_evidence & (baseline == "attack")] = "mixed"
    return prediction


def threshold_for(values, allowed):
    """Gate uses strict greater-than, including ties at the budget boundary."""
    if len(values) <= allowed:
        return -1.0
    boundary = len(values) - 1 - allowed
    return float(np.partition(values, boundary)[boundary])


def recall_gate(batches, method):
    positive_count = 0
    known_count = 0
    pending = []
    for batch in batches:
        fault = batch["cause"] == "fault"
        baseline = batch["baseline"]
        positive_count += int(fault.sum())
        known_count += int((fault & (baseline == "fault")).sum())
        pending.append(batch[method][fault & np.isin(baseline, ("normal", "uncertain"))])
    scores = np.concatenate(pending)
    needed = min(len(scores), max(0, int(np.ceil(CALIBRATION_RECALL_TARGET * positive_count)) - known_count))
    if not needed:
        return 1.0
    return float(np.nextafter(threshold_for(scores, needed - 1), -np.inf))


def calibrate(batches):
    """Select temporal scoring and thresholds on calibration worlds only."""
    candidates = {name: [] for name in (*FPR_POLICIES, "high_recall")}
    for method in ("window", "persistent"):
        attack_gate = -1.0
        for batch in batches:
            attack = batch["cause"] == "attack"
            new_mixed = attack & (batch["baseline"] == "attack")
            attack_gate = max(attack_gate, threshold_for(
                batch[method][new_mixed], int(ATTACK_RELABEL_BUDGET * attack.sum())
            ))
        gates = {"high_recall": recall_gate(batches, method)}
        for name, normal_cap in FPR_POLICIES.items():
            gate = -1.0
            for batch in batches:
                normal = batch["cause"] == "normal"
                normal_room = max(0, int(normal_cap * normal.sum()) -
                                  int((normal & (batch["baseline"] != "normal")).sum()))
                gate = max(gate, threshold_for(
                    batch[method][normal & (batch["baseline"] == "normal")], normal_room
                ))
            gates[name] = gate
        for name, gate in gates.items():
            recalls, false_alarms, normal_count = [], 0, 0
            for batch in batches:
                scores = batch[method]
                pred = add_fault_evidence(batch["baseline"], scores > gate, scores > attack_gate)
                cause = batch["cause"]
                recalls.append(float(np.mean(pred[cause == "fault"] == "fault")))
                normal_count += int((cause == "normal").sum())
                false_alarms += int(((cause == "normal") & (pred != "normal")).sum())
            recall = float(np.mean(recalls))
            fpr = false_alarms / normal_count
            if name == "high_recall" and recall >= TARGET:
                rank = (True, -fpr, recall)
            else:
                rank = (False, recall, -fpr)
            candidates[name].append((rank, {
                "method": method, "threshold": gate, "attack_threshold": attack_gate,
                "calibration_fault_recall": recall, "calibration_normal_fpr": fpr,
                "normal_fpr_budget": FPR_POLICIES.get(name),
                "attack_relabel_budget": ATTACK_RELABEL_BUDGET,
            }))
    return {name: max(options, key=lambda option: option[0])[1]
            for name, options in candidates.items()}


def original_predict(frame, features, baseline):
    return previous.D.decide(*previous.score(frame, features, baseline), baseline["policy"])[BASELINE]


def train(profile, baseline_path, out):
    out.mkdir(parents=True, exist_ok=True)
    parts, labels, subtypes = [], [], []
    for family in previous.NEW:
        for index, phase in enumerate(("train_a", "train_inter")):
            seed = seed_for("train", family, condition=index)
            for _, frame, _, base, extra in views(seed, phase, family, profile, TRAIN_VIEWS):
                parts.append(augment(base, extra))
                labels.append(frame["cause"].to_numpy())
                subtypes.append(frame["fault_type"].to_numpy())
    features = pd.concat(parts, ignore_index=True)
    del parts
    target = np.isin(np.concatenate(labels), ("fault", "mixed"))
    family = np.concatenate(subtypes)
    if set(family[target]) != set(FAMILIES):
        raise ValueError("Missing fault families in model training")
    weights = np.full(len(target), 0.5 / (~target).sum())
    for name in FAMILIES:
        mask = target & (family == name)
        weights[mask] = 0.5 / (len(FAMILIES) * mask.sum())
    specialist = HistGradientBoostingClassifier(
        max_iter=160, learning_rate=0.075, max_leaf_nodes=31, min_samples_leaf=30,
        l2_regularization=4.0, early_stopping=False, random_state=510000,
    )
    specialist.fit(features, target, sample_weight=weights * len(target))
    del features
    baseline = joblib.load(baseline_path)
    batches = []
    for index, family in enumerate(previous.NEW):
        phase = "cal_nominal" if index % 2 == 0 else "cal_inter"
        for mode, frame, _, base, extra in views(
            seed_for("cal", family, condition=index % 2), phase, family, profile, TRAIN_VIEWS
        ):
            batches.append({
                "cause": frame["cause"].to_numpy(),
                "baseline": original_predict(frame, base, baseline),
                **specialist_scores(specialist, augment(base, extra), frame),
            })
    policies = calibrate(batches)
    bundle = {"baseline": baseline, "specialist": specialist, "policies": policies}
    joblib.dump(bundle, out / "model.joblib", compress=3)
    manifest = {
        "fault_families": list(FAMILIES), "policies": policies,
        "baseline_sha256": previous.digest(baseline_path),
        "calibration_profile_sha256": previous.digest(profile),
        "model_sha256": previous.digest(out / "model.joblib"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("CALIBRATION", json.dumps(policies), flush=True)


def predict(frame, base_features, extra, bundle):
    baseline = original_predict(frame, base_features, bundle["baseline"])
    scores = specialist_scores(bundle["specialist"], augment(base_features, extra), frame)
    result = {"v27": baseline}
    for name, policy in bundle["policies"].items():
        evidence = scores[policy["method"]]
        result[name] = add_fault_evidence(baseline, evidence > policy["threshold"],
                                          evidence > policy["attack_threshold"])
    return result


def evaluate(profile, model_path, replicate, novel, out):
    out.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(model_path)
    metrics, families, episodes, confusion = [], [], [], []
    for index, phase in enumerate(TEST_PHASES):
        modes = previous.MODES if phase == "test_fast" else ("standard",)
        seed = seed_for("test", novel, replicate, index)
        for mode, frame, events, base, extra in views(seed, phase, novel, profile, modes):
            context = {"replicate": replicate, "test_family": novel, "condition": phase,
                       "sensor": mode, "seed": seed}
            y = frame["cause"].to_numpy()
            for model, pred in predict(frame, base, extra, bundle).items():
                row, _, episode, matrix = previous.H.evaluate(frame, pred, events, model, replicate)
                row["fault_alert_recall"] = float(np.mean(pred[y == "fault"] != "normal"))
                metrics.append({**context, **row})
                for fault in (*previous.KNOWN, novel):
                    mask = frame["fault_type"].eq(fault).to_numpy() & (y == "fault")
                    families.append({
                        **context, "model": model, "type": fault, "windows": int(mask.sum()),
                        "correct": float(np.mean(pred[mask] == "fault")),
                        "detected": float(np.mean(pred[mask] != "normal")),
                        "uncertain": float(np.mean(pred[mask] == "uncertain")),
                    })
                episodes.extend({**context, **entry} for entry in episode)
                for i, truth in enumerate(P.OUTPUTS):
                    for j, guess in enumerate(P.OUTPUTS):
                        confusion.append({**context, "model": model, "truth": truth,
                                          "prediction": guess, "windows": int(matrix[i, j])})
    for name, rows in (("metrics", metrics), ("families", families),
                       ("episodes", episodes), ("confusion", confusion)):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)


def summarize(root, out):
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name in ("metrics", "families", "episodes", "confusion"):
        parts = sorted(root.glob(f"*/{name}.csv"))
        if len(parts) != 3 * len(previous.NEW):
            raise ValueError(f"{name}: expected 15 test jobs, found {len(parts)}")
        tables[name] = pd.concat([pd.read_csv(path) for path in parts], ignore_index=True)
        tables[name].to_csv(out / f"{name}.csv", index=False)
    metrics = tables["metrics"]
    rates = ["fault_recall", "fault_alert_recall", "attack_recall", "mixed_recall", "normal_fpr"]
    summary = metrics.groupby("model")[rates].mean()
    summary["fault_recall_90_met"] = summary["fault_recall"].ge(TARGET)
    summary.to_csv(out / "summary.csv")
    strata = metrics.groupby(["model", "condition", "sensor"])[rates].mean()
    strata.to_csv(out / "conditions.csv")
    pure = tables["episodes"].loc[lambda rows: rows["cause"].eq("fault")]
    report = pure.groupby(["model", "fault"])[["detected", "correct"]].mean()
    report.to_csv(out / "fault_episodes.csv")
    print("DIAMETER_SUMMARY\n", summary.to_string(), flush=True)
    print("DIAMETER_EPISODES\n", report.to_string(), flush=True)
    if not summary.drop(index="v27")["fault_recall_90_met"].any():
        print("::warning::90% held-out fault classification recall was not met.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("--profile", required=True, type=Path)
    fit.add_argument("--baseline", required=True, type=Path)
    test = commands.add_parser("test")
    test.add_argument("--profile", required=True, type=Path)
    test.add_argument("--model", required=True, type=Path)
    test.add_argument("--replicate", required=True, type=int, choices=range(1, 4))
    test.add_argument("--family", required=True, choices=previous.NEW)
    summary = commands.add_parser("summarize")
    summary.add_argument("--root", required=True, type=Path)
    for command in (fit, test, summary):
        command.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "fit":
        train(args.profile, args.baseline, args.out)
    elif args.command == "test":
        evaluate(args.profile, args.model, args.replicate, args.family, args.out)
    else:
        summarize(args.root, args.out)
