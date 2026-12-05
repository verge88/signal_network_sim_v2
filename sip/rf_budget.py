"""Evaluate frozen RF thresholds under a common calibration false alarm budget."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from .rf_history import AUGMENT, COLUMNS, FEATURES, TRAIN_SEEDS, cohort, feature_frame, fit, simulate

OUT = Path("results/rf-budget")
BUDGET = 0.10  # sustained false alarm starts per normal node-day
CAL = tuple(range(1101, 1113))
TEST = tuple(range(1301, 1313))
GRID = [0.0, *np.arange(.45, 1, .025).round(3), 1.0, 1.01]


def train():
    rows = [simulate(seed).rename(columns={"incident": "truth"}) for seed in TRAIN_SEEDS]
    original = fit(pd.concat(rows), FEATURES)
    samples = [feature_frame(frame) for frame in rows]
    for i, seed in enumerate(AUGMENT):
        samples.append(feature_frame(cohort(seed, block=i)[0]))
    data = pd.concat(samples)
    return {"original": original, **{k: fit(data, COLUMNS[k]) for k in ("augmented", "history")}}


def score(model, frame):
    proba = model.predict_proba(frame[model.feature_names_in_])
    winner = proba.argmax(axis=1)
    return model.classes_[winner], proba.max(axis=1)


def evaluate(frame, events, winner, confidence, threshold):
    pred = np.where(confidence >= threshold, winner, "normal")
    node = frame.node_id.to_numpy()
    truth = frame.truth.to_numpy()
    ep = frame.episode.to_numpy()
    same = np.zeros(len(pred), dtype=bool)
    same[1:] = (pred[1:] == pred[:-1]) & (node[1:] == node[:-1])
    starts = same & ~np.r_[False, same[:-1]] & (pred != "normal")
    false = int((starts & (truth == "normal")).sum())
    hit = same & (pred == truth) & (pred != "normal") & (ep == np.r_[-1, ep[:-1]])
    found = set(ep[hit])
    counts = dict(false=false, normal=int((truth=="normal").sum()))
    for name in ("attack", "technical_fault", "link_delay"):
        ids = {e["episode"] for e in events if name in (e["label"], e["scenario"])}
        counts[name] = len(ids & found)
        counts[name+"_n"] = len(ids)
    return counts


def measure(models, seeds, thresholds):
    rows = []
    for i,seed in enumerate(seeds):
        raw, events = cohort(seed,block=i)
        frame = feature_frame(raw)
        for key, model in models.items():
            winner, confidence = score(model,frame)
            for threshold in thresholds[key]:
                rows.append(dict(seed=seed, model=key, threshold=threshold,
                                 **evaluate(frame,events,winner,confidence,threshold)))
        print("evaluated",seed,flush=True)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    models = train()
    cal = measure(models,CAL,{k:GRID for k in models})
    cal.to_csv(OUT/"calibration.csv",index=False)
    totals = cal.groupby(["model","threshold"],as_index=False).sum(numeric_only=True)
    totals["rate"] = totals.false * 4320 / totals.normal
    totals["objective"] = (totals.attack/totals.attack_n + totals.technical_fault/totals.technical_fault_n)/2
    # Maximize macro episode recall subject to the budget; break ties by lower
    # false alarm rate, then lower threshold. 1.01 disables all alarms.
    chosen = totals[totals.rate<=BUDGET].sort_values(
        ["objective","rate","threshold"],ascending=[False,True,True]).drop_duplicates("model")
    thresholds = chosen.set_index("model").threshold.to_dict()
    for name,model in models.items():
        joblib.dump(dict(model=model,threshold=thresholds[name]),OUT/(name+".joblib"),compress=3)
    print("FROZEN",thresholds,flush=True)
    test = measure(models,TEST,{k:[v] for k,v in thresholds.items()})
    test.to_csv(OUT/"held-out.csv",index=False)
    results = {}
    for key,g in test.groupby("model"):
        sums = g.sum(numeric_only=True)
        results[key] = {k:int(sums[k]) for k in ["false","normal","attack","attack_n","technical_fault","technical_fault_n","link_delay","link_delay_n"]}
        results[key]["threshold"] = thresholds[key]
        results[key]["test_rate"] = sums.false*4320/sums.normal
        results[key]["cal_rate"] = float(chosen.loc[chosen.model==key,"rate"].iloc[0])
    draws = np.random.default_rng(42).integers(len(TEST),size=(10000,len(TEST)))
    paired = {}
    p = (test.assign(recall=test.technical_fault/test.technical_fault_n)
         .pivot(index="seed",columns="model",values="recall"))
    for name in ("original","augmented"):
        d = (p.history-p[name]).to_numpy()
        paired[name] = [d.mean(),*np.quantile(d[draws].mean(axis=1),[.025,.975])]
    report = dict(budget=BUDGET,calibration=CAL,test=TEST,results=results,paired_fault_delta=paired)
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    print("BUDGET_RESULT",json.dumps(report),flush=True)

if __name__ == "__main__":
    main()
