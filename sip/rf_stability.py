"""Long-exposure validation for a frozen SIP RF; thresholds fixed before testing."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2
from .rf_budget import GRID, evaluate, feature_frame, score, cohort

OUT = Path("results")
PREVIOUS = .625
BUDGET = .10
RESERVE = .05


def collect(stage, shard):
    bundle = joblib.load("source/history.joblib")
    assert np.isclose(bundle["threshold"], PREVIOUS)
    thresholds = GRID if stage == "cal" else sorted({PREVIOUS, float((OUT/"threshold.txt").read_text())})
    rows = []
    first = 2101 if stage == "cal" else 3101
    for block in range(shard*12,(shard+1)*12):
        seed = first + block
        raw, events = cohort(seed,block=block)
        data = feature_frame(raw)
        winner, confidence = score(bundle["model"],data)
        for t in thresholds:
            rows.append(dict(seed=seed,threshold=t,**evaluate(data,events,winner,confidence,t)))
        print("completed",seed,flush=True)
    pd.DataFrame(rows).to_csv(OUT/f"{stage}-{shard}.csv",index=False)


def summarize(stage):
    paths = sorted(OUT.glob(stage+"-*.csv"))
    if len(paths)!=4:
        raise ValueError("Four shards required")
    rows = pd.concat([pd.read_csv(p) for p in paths])
    if not rows.groupby("threshold").seed.nunique().eq(48).all() or rows.duplicated(["seed","threshold"]).any():
        raise ValueError("Incomplete or duplicated simulation")
    totals = rows.groupby("threshold").sum(numeric_only=True)
    totals["days"] = totals.normal/4320
    totals["rate"] = totals.false/totals.days
    totals["upper95_poisson"] = chi2.ppf(.95,2*(totals.false+1))/(2*totals.days)
    totals["objective"] = (totals.attack/totals.attack_n + totals.technical_fault/totals.technical_fault_n)/2
    totals.to_csv(OUT/f"{stage}-totals.csv")
    if stage=="cal":
        ok = totals[(totals.index>=PREVIOUS) & (totals.rate<=RESERVE) & (totals.upper95_poisson<=BUDGET)]
        chosen = ok.reset_index().sort_values(["objective","rate","threshold"],ascending=[False,True,True]).iloc[0].threshold
        (OUT/"threshold.txt").write_text(str(chosen))
        print("CALIBRATION",totals.loc[[PREVIOUS,chosen]].to_json(orient="records"),chosen)
    else:
        chosen = float((OUT/"threshold.txt").read_text())
        model = joblib.load("source/history.joblib")
        model["threshold"] = chosen
        joblib.dump(model,OUT/"history-calibrated.joblib",compress=3)
        print("FINAL_RESULT",totals.reset_index().to_json(orient="records"),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["cal","test"])
    parser.add_argument("--shard",type=int,choices=range(4))
    a=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.shard is None:
        summarize(a.stage)
    else:
        collect(a.stage,a.shard)
