"""RF with a commissioned per-node RTT reference. First 120 intervals must be healthy."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from .rf_history import feature_frame, COLUMNS, fit, cohort
from .rf_budget import evaluate, score

OUT = Path("results")
EXTRA = ["delta_ref","above_ref","range_units","peer_delta","mean3","mean6","min3","max3"]


def features(raw):
    f = feature_frame(raw)
    r = f.cu_rtt_delay_ms.where(f.cu_delivered.eq(1))
    ref = r.where(f.interval < 120).groupby(f.node_id).agg(["median","min","max","count"])
    if ref["count"].min()<60:
        raise ValueError("insufficient commissioning telemetry")
    span = f.node_id.map(ref["max"]-ref["min"]).clip(lower=.1)
    f["delta_ref"] = r-f.node_id.map(ref["median"])
    f["above_ref"] = (r-f.node_id.map(ref["max"]))/span
    f["range_units"] = f.delta_ref/span
    f["peer_delta"] = f.range_units-f.groupby("interval").range_units.transform("median")
    for col,n,op in [("mean3",3,"mean"),("mean6",6,"mean"),("min3",3,"min"),("max3",3,"max")]:
        f[col] = f.groupby("node_id").range_units.transform(lambda x:getattr(x.rolling(n,min_periods=1),op)())
    f[EXTRA]=f[EXTRA].fillna(0)
    return f[f.interval>=120].reset_index(drop=True)


def main(stage,shard):
    OUT.mkdir(exist_ok=True)
    if stage=="fit":
        rows=[features(cohort(4001+i,block=i)[0]) for i in range(16)]
        joblib.dump(fit(pd.concat(rows),COLUMNS["history"]+EXTRA),OUT/"model.joblib",compress=3)
        return
    if shard is not None:
        model=joblib.load(OUT/"model.joblib")
        grid=np.arange(.35,1,.025).round(3) if stage=="cal" else [float((OUT/"threshold.txt").read_text())]
        rows=[]
        for i in range(shard*8,(shard+1)*8):
            seed=(5001 if stage=="cal" else 6001)+i
            raw,ev=cohort(seed,block=i)
            f=features(raw)
            winner,conf=score(model,f)
            for t in grid:
                rows.append(dict(seed=seed,t=t,**evaluate(f,ev,winner,conf,t)))
        pd.DataFrame(rows).to_csv(OUT/f"{stage}-{shard}.csv",index=False)
        return
    rows=pd.concat([pd.read_csv(OUT/f"{stage}-{i}.csv") for i in range(6)])
    sums=rows.groupby("t").sum(numeric_only=True)
    sums["rate"]=sums.false*4320/sums.normal
    sums["recall"]=sums.technical_fault/sums.technical_fault_n
    sums.to_csv(OUT/f"{stage}-totals.csv")
    if stage=="cal":
        ok=sums[sums.rate<=.10]
        if ok.empty: ok=sums[sums.rate==sums.rate.min()]
        t=ok.sort_values(["recall","attack","rate"],ascending=[False,False,True]).index[0]
        (OUT/"threshold.txt").write_text(str(t))
        print("CHOSEN",t,ok.loc[t].to_json())
    else:
        print("FINAL_RESULT",sums.reset_index().to_json(orient="records"))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["fit","cal","test"])
    p.add_argument("--shard",type=int)
    args=p.parse_args()
    main(args.stage,args.shard)
