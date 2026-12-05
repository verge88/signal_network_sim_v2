"""Paired evaluation of a SIP Random Forest with causal RTT history."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from .incident_study import cohort
from .train_incidents import CLASSES, FEATURES, TRAIN_SEEDS, simulate

AUGMENT = tuple(range(701, 709))
HOLDOUT = tuple(range(901, 913))
HISTORY = ["rtt_excess_ms", "rtt_excess_scaled", "rtt_excess_mean3_ms"]
COLUMNS = {"original": FEATURES, "augmented": FEATURES, "history": FEATURES + HISTORY}


def feature_frame(frame):
    """One simulation/capture, one row per node and 20 s interval."""
    data = frame.sort_values(["node_id", "interval"]).reset_index(drop=True).copy()
    if data.duplicated(["node_id", "interval"]).any():
        raise ValueError("Duplicate node/interval. Process each capture separately.")
    # Restart history at gaps. A missing reply has unknown RTT, not a zero RTT.
    gap = data.groupby("node_id").interval.diff().ne(1)
    segment = gap.cumsum()
    rtt = data.cu_rtt_delay_ms.where(data.cu_delivered.eq(1))
    past = rtt.groupby(segment).shift()
    def rolling(fn):
        return past.groupby(segment).transform(lambda v: fn(v.rolling(36, min_periods=6)))
    median = rolling(lambda w: w.median())
    spread = rolling(lambda w: w.quantile(.75)) - rolling(lambda w: w.quantile(.25))
    excess = rtt - median
    data[HISTORY[0]] = excess
    data[HISTORY[1]] = excess / spread.clip(lower=.25)
    data[HISTORY[2]] = excess.groupby(segment).transform(lambda v: v.rolling(3, min_periods=2).mean())
    data[HISTORY] = data[HISTORY].fillna(0)
    return data


def fit(rows, columns):
    model = RandomForestClassifier(n_estimators=160, min_samples_leaf=2,
                                   class_weight="balanced_subsample", random_state=42, n_jobs=2)
    return model.fit(rows[columns], rows.truth)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    old, raw_training = [], []
    for seed in TRAIN_SEEDS:
        frame = simulate(seed).rename(columns={"incident": "truth"})
        raw_training.append(frame[FEATURES + ['truth']])
        old.append(feature_frame(frame))
    original = pd.concat(old, ignore_index=True)
    models = {"original": fit(pd.concat(raw_training), FEATURES)}
    added = [feature_frame(cohort(seed, block=i)[0]) for i, seed in enumerate(AUGMENT)]
    train = pd.concat([original, *added], ignore_index=True)
    for name in ("augmented", "history"):
        models[name] = fit(train, COLUMNS[name])
    joblib.dump(models["history"], out/"rf_history.joblib", compress=3)
    episodes, counts, windows = [], [], []
    for i, seed in enumerate(HOLDOUT):
        raw, events = cohort(seed, block=i)
        frame = feature_frame(raw)
        for name, model in models.items():
            pred = pd.Series(model.predict(frame[COLUMNS[name]]), index=frame.index)
            prior = pred.groupby(frame.node_id).shift()
            prior2 = pred.groupby(frame.node_id).shift(2)
            alarm = pred.ne("normal") & pred.eq(prior) & pred.ne(prior2)
            normal = frame.truth.eq("normal")
            counts.append(dict(model=name,seed=seed, alarms=int((alarm & normal).sum()),
                               normal_windows=int(normal.sum())))
            windows.append((name, confusion_matrix(frame.truth, pred, labels=CLASSES)))
            for e in events:
                if e["label"] == "normal":
                    continue
                group = frame[frame.episode == e["episode"]]
                correct = pred.loc[group.index].eq(e["label"])
                hit = group.loc[correct & correct.shift(fill_value=False),"interval"]
                episodes.append(dict(**e, model=name, detected=bool(len(hit)),
                                     seconds=int((hit.iloc[0]-e["start"]+1)*20) if len(hit) else None))
        print("evaluated", seed, flush=True)
    ev, alarms = pd.DataFrame(episodes), pd.DataFrame(counts)
    ev.to_csv(out/"episodes.csv",index=False)
    alarms.to_csv(out/"false_alarms.csv",index=False)
    result = {}
    for name in models:
        group = ev[ev.model==name]
        fa = alarms[alarms.model==name]
        result[name] = dict(
            matrix=sum(m for k,m in windows if k==name).tolist(),
            by_scenario=group.groupby("scenario").detected.agg(["sum","size"]).to_dict("index"),
            delay=group[group.scenario=="link_delay"].groupby("ms").detected.agg(["sum","size"]).to_dict("index"),
            alarms=int(fa.alarms.sum()), normal_node_days=float(fa.normal_windows.sum()/4320),
            median_seconds=float(group.seconds.median()), p95_seconds=float(group.seconds.quantile(.95)))
    delta = {}
    draws = np.random.default_rng(42).integers(len(HOLDOUT),size=(10000,len(HOLDOUT)))
    for label in ["attack","technical_fault"]:
        g = ev[ev.label==label].groupby(["seed","model"]).detected.mean().unstack()
        for control in ["original","augmented"]:
            d = (g.history-g[control]).to_numpy()
            delta[label+" vs "+control] = [d.mean(), *np.quantile(d[draws].mean(axis=1), [.025,.975])]
    report = dict(train_seeds=TRAIN_SEEDS, augmentation_seeds=AUGMENT, test_seeds=HOLDOUT,
                  classes=CLASSES, features=COLUMNS, evaluation=result, paired_recall_delta=delta)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("RF_RESULT", json.dumps(report),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("results/rf-history"))
    parser.add_argument("--predict",type=Path,help="CSV for one capture including node_id and interval")
    parser.add_argument("--model",type=Path,default=Path("results/rf-history/rf_history.joblib"))
    args = parser.parse_args()
    if args.predict:
        data = feature_frame(pd.read_csv(args.predict))
        model = joblib.load(args.model)
        data["prediction"] = model.predict(data[model.feature_names_in_])
        args.out.mkdir(parents=True, exist_ok=True)
        data[["node_id","interval","prediction"]].to_csv(args.out/"predictions.csv",index=False)
    else:
        run(args.out)
