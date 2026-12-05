"""Refine Diameter attribution and sustained activity-loss detection."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

import diameter_fault_recall as recall

V = recall.previous
COLLAPSE = "service_activity_collapse"
TEST_FAMILIES = V.NEW
PROFILES = {"balanced": (0.01, 0.01), "sensitive": (0.025, 0.02)}
TRAIN_PHASES = ("train_a", "train_inter", "test_fast")
CAL_PHASES = ("cal_nominal", "cal_inter", "test_fast")
FAMILY_INDEX = {name: index for index, name in enumerate(TEST_FAMILIES)}


def seed_for(split, family, replicate, phase_index):
    return {"fit": 610000, "cal": 620000, "test": 630000}[split] + (
        1000 * FAMILY_INDEX[family] + 10 * replicate + phase_index
    )


def blocks(frame):
    return (frame["node_id"].ne(frame["node_id"].shift()) |
            frame["interval"].ne(frame["interval"].shift() + 1)).cumsum()


def rolling(series, segment, width, minimum, operation):
    return series.groupby(segment, sort=False).transform(
        lambda group: getattr(group.rolling(width, min_periods=minimum), operation)()
    )


def activity_features(frame, base):
    """Causal contrasts within a node and across contemporaneous nodes."""
    features = {}
    groups = blocks(frame)
    volumes = {
        "cu": np.log1p(base["obs_total_messages"].clip(lower=0)),
        "tap": base["tap_total"],
    }
    for source, volume in volumes.items():
        past = rolling(volume, groups, 72, 24, "median").groupby(groups, sort=False).shift(12)
        drop = (past - volume).clip(-4, 4)
        cohort = drop.groupby(frame["interval"], sort=False).transform("median")
        features[f"{source}_drop"] = drop
        features[f"{source}_local_drop"] = drop - cohort
        for width, minimum in ((4, 2), (10, 4), (20, 7)):
            for kind, signal in (
                ("drop", drop),
                ("local_drop", drop - cohort),
                ("deep_fraction", drop.ge(1.05).astype(float).where(drop.notna())),
            ):
                features[f"{source}_{kind}_{width}"] = rolling(signal, groups, width, minimum, "mean")
            features[f"{source}_drop_range_{width}"] = (
                rolling(drop, groups, width, minimum, "max") -
                rolling(drop, groups, width, minimum, "min")
            )
    features["cross_channel_drop"] = np.minimum(features["cu_drop"], features["tap_drop"])
    return pd.DataFrame(features, index=frame.index, dtype=np.float32)


def design(frame, base, extra, incumbent):
    old_features = recall.augment(base, extra)
    fault_score = incumbent["specialist"].predict_proba(old_features)[:, 1]
    old = incumbent["baseline"]
    attack_score = old["models"]["attack"].predict_proba(base[old["cols"]])[:, 1]
    scores = pd.DataFrame({"incumbent_fault": fault_score, "incumbent_attack": attack_score}, index=frame.index)
    groups = blocks(frame)
    for name in ("incumbent_fault", "incumbent_attack"):
        for width in (4, 12):
            scores[f"{name}_mean_{width}"] = rolling(scores[name], groups, width, 2, "mean")
    x = pd.concat([old_features, activity_features(frame, base), scores], axis=1).astype(np.float32)
    return x, fault_score


def train_worlds():
    for family in TEST_FAMILIES:
        repetitions = 3 if family == COLLAPSE else 1
        for replicate in range(repetitions):
            for phase_index, phase in enumerate(TRAIN_PHASES):
                yield family, phase, seed_for("fit", family, replicate, phase_index)


def calibration_worlds():
    for family in TEST_FAMILIES:
        for phase_index in range(3 if family == COLLAPSE else 1):
            index = phase_index if family == COLLAPSE else FAMILY_INDEX[family] % len(CAL_PHASES)
            yield family, CAL_PHASES[index], seed_for("cal", family, 0, index)


def fit_heads(profile, incumbent):
    rng = np.random.default_rng(610000)
    collapse_x, collapse_y, mixed_x, mixed_y = [], [], [], []
    for family, phase, seed in train_worlds():
        for _, frame, _, base, extra in recall.views(seed, phase, family, profile, ("standard", "off")):
            x, _ = design(frame, base, extra, incumbent)
            y = frame["cause"].to_numpy()
            pure_collapse = (y == "fault") & frame["fault_type"].eq(COLLAPSE).to_numpy()
            normal_rows = np.flatnonzero(y == "normal")
            sampled = rng.choice(normal_rows, size=min(6000, len(normal_rows)), replace=False)
            keep = np.r_[np.flatnonzero(y != "normal"), sampled]
            collapse_x.append(x.iloc[keep])
            collapse_y.append(pure_collapse[keep])
            attack_rows = np.isin(y, ("attack", "mixed"))
            mixed_x.append(x.loc[attack_rows])
            mixed_y.append(y[attack_rows] == "mixed")
    models = {}
    for name, parts, labels in (("collapse", collapse_x, collapse_y), ("mixed", mixed_x, mixed_y)):
        x = pd.concat(parts, ignore_index=True)
        parts.clear()
        y = np.concatenate(labels)
        head = HistGradientBoostingClassifier(
            max_iter=140, max_leaf_nodes=23, learning_rate=0.075, min_samples_leaf=35,
            l2_regularization=7.0, early_stopping=False, random_state=610000,
        )
        head.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
        models[name] = head
    return models


def observe(frame, base, extra, bundle):
    incumbent = bundle["incumbent"]
    x, fault = design(frame, base, extra, incumbent)
    collapse = bundle["heads"]["collapse"].predict_proba(x)[:, 1]
    mix = bundle["heads"]["mixed"].predict_proba(x)[:, 1]
    held = rolling(pd.Series(collapse, index=frame.index), blocks(frame), 4, 2, "mean")
    return {
        "base": recall.original_predict(frame, base, incumbent["baseline"]),
        "fault": fault,
        "collapse": collapse,
        "persistent_collapse": np.fmax(collapse, held.to_numpy()),
        "mixed": mix,
    }


def calibration_data(profile, bundle):
    batches = []
    for family, phase, seed in calibration_worlds():
        for _, frame, _, base, extra in recall.views(seed, phase, family, profile, recall.TRAIN_VIEWS):
            batches.append({
                **observe(frame, base, extra, bundle), "cause": frame["cause"].to_numpy(),
                "collapse_truth": frame["fault_type"].eq(COLLAPSE).to_numpy(),
                "episode": frame["episode_id"].to_numpy(),
            })
    return batches


def collapse_episodes(batch, flags):
    ids = np.where((batch["cause"] == "fault") & batch["collapse_truth"], batch["episode"], -1)
    count = len(np.unique(ids[ids >= 0]))
    sustained = flags[2:] & flags[1:-1] & flags[:-2] & (ids[2:] == ids[:-2]) & (ids[2:] >= 0)
    return len(np.unique(ids[2:][sustained])), count


def fault_gates(batches, normal_budget):
    untouched = [(b["cause"] == "normal") & (b["base"] == "normal") for b in batches]
    normal_count = sum(np.count_nonzero(b["cause"] == "normal") for b in batches)
    normal_room = max(0, int(normal_budget * normal_count) -
                      (normal_count - sum(np.count_nonzero(mask) for mask in untouched)))
    best = None
    for channel in ("collapse", "persistent_collapse"):
        for reserve in (0.0, 0.1, 0.25, 0.45, 0.65, 0.85):
            normal_scores = np.concatenate([b[channel][mask] for b, mask in zip(batches, untouched)])
            collapse_gate = recall.threshold_for(normal_scores, int(reserve * normal_room)) if reserve else 1.0
            remaining = [mask & (b[channel] <= collapse_gate) for b, mask in zip(batches, untouched)]
            used = len(normal_scores) - sum(np.count_nonzero(mask) for mask in remaining)
            gate = recall.threshold_for(
                np.concatenate([b["fault"][mask] for b, mask in zip(batches, remaining)]),
                normal_room - used,
            )
            faults = []
            episodes_hit = episodes_total = 0
            for b in batches:
                flags = ((b["base"] == "fault") | (b["fault"] > gate) | (b[channel] > collapse_gate))
                flags &= ~np.isin(b["base"], ("attack", "mixed"))
                faults.append(float(np.mean(flags[b["cause"] == "fault"])))
                hit, total = collapse_episodes(b, flags)
                episodes_hit += hit
                episodes_total += total
            recall_score = float(np.mean(faults))
            activity_recall = episodes_hit / episodes_total
            rank = (recall_score >= 0.94, 0.75 * recall_score + 0.25 * activity_recall, recall_score)
            if best is None or rank > best[0]:
                best = (rank, {
                    "fault_gate": gate, "collapse_method": channel, "collapse_gate": collapse_gate,
                    "cal_fault_recall": recall_score, "cal_collapse_episode_recall": activity_recall,
                    "cal_normal_fpr_budget": normal_budget,
                })
    return best[1]


def mixed_gate(batches, attack_budget):
    eligible = [(b["cause"] == "attack") & (b["base"] == "attack") for b in batches]
    attack_count = sum(np.count_nonzero(b["cause"] == "attack") for b in batches)
    allowed = int(attack_budget * attack_count)
    candidates = []
    for method in ("mixed", "fault"):
        gate = recall.threshold_for(
            np.concatenate([b[method][mask] for b, mask in zip(batches, eligible)]), allowed
        )
        recall_score = float(np.mean([
            np.mean(((b["base"] == "mixed") | ((b["base"] == "attack") & (b[method] > gate)))
                    [b["cause"] == "mixed"])
            for b in batches
        ]))
        candidates.append((recall_score, method, gate))
    score, method, gate = max(candidates)
    return {"mixed_method": method, "mixed_gate": gate, "cal_mixed_recall": score,
            "cal_attack_relabel_budget": attack_budget}


def predict(observation, bundle):
    base = observation["base"]
    result = {"v27": base}
    incumbent = bundle["incumbent"]
    for name in ("high_recall", "moderate_fpr"):
        policy = incumbent["policies"][name]
        if policy["method"] != "window":
            raise ValueError("Incumbent comparison requires its frozen window policy")
        result["previous_" + name] = recall.add_fault_evidence(
            base, observation["fault"] > policy["threshold"], observation["fault"] > policy["attack_threshold"]
        )
    for name, policy in bundle["policies"].items():
        evidence = ((observation["fault"] > policy["fault_gate"]) |
                    (observation[policy["collapse_method"]] > policy["collapse_gate"]))
        result[name] = recall.add_fault_evidence(
            base, evidence, observation[policy["mixed_method"]] > policy["mixed_gate"]
        )
    return result


def fit(profile, incumbent_path, output):
    output.mkdir(parents=True, exist_ok=True)
    incumbent = joblib.load(incumbent_path)
    bundle = {"incumbent": incumbent, "heads": fit_heads(profile, incumbent)}
    batches = calibration_data(profile, bundle)
    bundle["policies"] = {name: {**fault_gates(batches, normal), **mixed_gate(batches, attack)}
                          for name, (normal, attack) in PROFILES.items()}
    joblib.dump(bundle, output / "model.joblib", compress=3)
    manifest = {
        "policies": bundle["policies"], "training_world_seeds": [seed for _, _, seed in train_worlds()],
        "calibration_world_seeds": [seed for _, _, seed in calibration_worlds()],
        "model_sha256": V.digest(output / "model.joblib"), "incumbent_sha256": V.digest(incumbent_path),
        "profile_sha256": V.digest(profile),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("DIAMETER_CALIBRATION", json.dumps(bundle["policies"]), flush=True)


def evaluate(profile, model_path, replicate, family, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((model_path.parent / "manifest.json").read_text())
    if V.digest(model_path) != manifest["model_sha256"] or V.digest(profile) != manifest["profile_sha256"]:
        raise ValueError("Test model or simulation profile does not match the training manifest")
    bundle = joblib.load(model_path)
    metrics, families, episodes, confusion = [], [], [], []
    for index, phase in enumerate(recall.TEST_PHASES):
        modes = V.MODES if phase == "test_fast" else ("standard",)
        seed = seed_for("test", family, replicate, index)
        if seed in manifest["training_world_seeds"] or seed in manifest["calibration_world_seeds"]:
            raise ValueError("Test seed reused from training or calibration")
        for mode, frame, events, base, extra in recall.views(seed, phase, family, profile, modes):
            context = {"replicate": replicate, "test_family": family, "condition": phase,
                       "sensor": mode, "seed": seed}
            y = frame["cause"].to_numpy()
            for model, pred in predict(observe(frame, base, extra, bundle), bundle).items():
                row, _, episode, matrix = V.H.evaluate(frame, pred, events, model, replicate)
                row["fault_alert_recall"] = float(np.mean(pred[y == "fault"] != "normal"))
                metrics.append({**context, **row})
                for fault in (*V.KNOWN, family):
                    mask = frame["fault_type"].eq(fault).to_numpy() & (y == "fault")
                    families.append({**context, "model": model, "type": fault, "windows": int(mask.sum()),
                                     "correct": float(np.mean(pred[mask] == "fault")),
                                     "detected": float(np.mean(pred[mask] != "normal"))})
                episodes.extend({**context, **entry} for entry in episode)
                for i, truth in enumerate(recall.P.OUTPUTS):
                    for j, guess in enumerate(recall.P.OUTPUTS):
                        confusion.append({**context, "model": model, "truth": truth,
                                          "prediction": guess, "windows": int(matrix[i, j])})
    for name, rows in (("metrics", metrics), ("families", families),
                       ("episodes", episodes), ("confusion", confusion)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("fit")
    training.add_argument("--profile", required=True, type=Path)
    training.add_argument("--incumbent", required=True, type=Path)
    test = commands.add_parser("test")
    test.add_argument("--profile", required=True, type=Path)
    test.add_argument("--model", required=True, type=Path)
    test.add_argument("--family", required=True, choices=TEST_FAMILIES)
    test.add_argument("--replicate", required=True, type=int, choices=range(1, 4))
    summary = commands.add_parser("summarize")
    summary.add_argument("--root", required=True, type=Path)
    for command in (training, test, summary):
        command.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "fit":
        fit(args.profile, args.incumbent, args.out)
    elif args.command == "test":
        evaluate(args.profile, args.model, args.replicate, args.family, args.out)
    else:
        recall.summarize(args.root, args.out)
