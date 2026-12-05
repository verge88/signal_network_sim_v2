"""Train and evaluate a three-class classifier on independent SIP simulations."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from .sip_sim_v4_claude import (
    AttackScenario, AttackType, AttackerSophistication, FaultScenario, FaultType,
    NormalEventType, NormalScenario, SIPSimulator, SimulationConfig,
)

CLASSES = ["normal", "attack", "technical_fault"]
# Only measurements available from SIP reports and control-unit observations.
FEATURES = [
    "obs_total_messages", "obs_entropy", "obs_ratio_invite", "obs_ratio_register",
    "obs_ratio_subscribe", "obs_ratio_notify", "obs_ratio_resp_401_407",
    "obs_ratio_resp_5xx", "obs_ratio_resp_2xx", "obs_international_fraction",
    "obs_n_unique_destinations", "obs_method_dominance_ratio",
    "obs_inbound_outbound_ratio", "obs_invite_ack_ratio",
    "obs_invite_frac_retransmitted", "obs_invite_mean_retransmits",
    "obs_txn_timeout_ratio", "obs_dialog_completion_ratio", "obs_dangling_dialog_ratio",
    "cu_ack_closure_mismatch", "cu_txn_state_consistency_error",
    "cu_rtt_delay_ms", "cu_delivered", "cu_response_time_jitter",
    "consecutive_cu_losses", "var_obs_total_messages", "var_obs_entropy",
]
TRAIN_SEEDS = (13, 23, 36, 47, 59, 71)
TEST_SEEDS = (83, 96, 109)


def simulate(seed):
    rng = np.random.default_rng(seed)
    attacks, faults, normal_events = [], [], []
    # Match the default topology. Use eligible node roles for existing attacks.
    eligible = {
        AttackType.SIGNALING_DOS: list(range(2, 13)),
        AttackType.REGISTER_HIJACK: [5, 6],
        AttackType.REGISTER_BRUTEFORCE: [5, 6],
        AttackType.SPIT: [7, 8, 9, 10],
        AttackType.PROXY_COMPROMISE: [2, 3, 4],
    }
    order = list(eligible)[:-1]
    rng.shuffle(order)
    # Compromise persists in the simulator, so schedule it through the final interval.
    order.append(AttackType.PROXY_COMPROMISE)
    fault_order = list(FaultType)
    rng.shuffle(fault_order)
    benign_order = [e for e in NormalEventType if e != NormalEventType.NONE]
    rng.shuffle(benign_order)
    end = 0
    for i, attack in enumerate(order):
        start = end + int(rng.integers(3, 9))
        end = start + int(rng.integers(18, 30))
        attacked = rng.choice(eligible[attack], 2, replace=False).tolist()
        remaining = sorted(set(range(2, 13)) - set(attacked))
        affected = rng.choice(remaining, 4, replace=False).tolist()
        attacks.append(AttackScenario(
            attack, attacked, start, end, intensity=rng.uniform(4, 9),
            sophistication=list(AttackerSophistication)[seed % 3],
            covert_redirect_fraction=rng.uniform(0.08, 0.22),
        ))
        faults.append(FaultScenario(fault_order[i % len(fault_order)], affected[:2],
                                    start, end, severity=rng.uniform(0.15, 1)))
        normal_events.append(NormalScenario(benign_order[i % len(benign_order)],
                                            affected[2:], start, end, intensity=5))
    config = SimulationConfig(seed=seed, duration_hours=end / 180)
    sim = SIPSimulator(config, attacks, normal_events, faults)
    sim.run()
    df = sim.to_dataframe()
    df["incident"] = np.select(
        [df.attack_type != "none", df.fault_type != "none"],
        ["attack", "technical_fault"], default="normal",
    )
    df["scenario"] = np.select(
        [df.incident == "attack", df.incident == "technical_fault"],
        [df.attack_type, df.fault_type], default=df.normal_event,
    )
    return df


def train(output):
    output.mkdir(parents=True, exist_ok=True)
    train_data = pd.concat([simulate(seed) for seed in TRAIN_SEEDS], ignore_index=True)
    model = RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
                                   class_weight="balanced_subsample", random_state=42, n_jobs=2)
    model.fit(train_data[FEATURES], train_data.incident)
    test = pd.concat([simulate(seed) for seed in TEST_SEEDS], ignore_index=True)
    predicted = model.predict(test[FEATURES])
    scores = classification_report(test.incident, predicted, labels=CLASSES,
                                   output_dict=True, zero_division=0)
    by_scenario = {}
    for scenario, group in test.groupby("scenario"):
        preds = predicted[group.index]
        by_scenario[scenario] = {"expected": group.incident.iloc[0], "rows": len(group),
                                 "predicted": pd.Series(preds).value_counts().to_dict()}
    report = {
        "train_seeds": TRAIN_SEEDS, "test_seeds": TEST_SEEDS,
        "train_rows": len(train_data), "test_rows": len(test),
        "sklearn_version": sklearn.__version__, "features": FEATURES, "classes": CLASSES,
        "metrics": scores, "confusion_matrix": confusion_matrix(
            test.incident, predicted, labels=CLASSES).tolist(), "by_scenario": by_scenario,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump(model, output / "sip_incident.joblib", compress=3)
    print(classification_report(test.incident, predicted, labels=CLASSES, digits=3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/sip-incidents"))
    train(parser.parse_args().output)
