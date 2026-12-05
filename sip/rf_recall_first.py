"""Choose the lowest calibration alarm rate reaching 92% recall (or 90%)."""
import sys
import pandas as pd
from .rf_probe_target import OUT, features, joblib, cohort, score, evaluate, main

if sys.argv[1]=="freeze":
    df=pd.concat([pd.read_csv(OUT/f"cal-{i}.csv") for i in range(6)]).groupby("t").sum(numeric_only=True)
    df["recall"]=df.technical_fault/df.technical_fault_n
    target=min(.92,df.recall.max())
    ok=df[df.recall>=target].sort_values(["false","attack"],ascending=[True,False])
    (OUT/"threshold.txt").write_text(str(ok.index[0]))
    print("CAL",ok.iloc[0].to_json(),ok.index[0])
else:
    shard=int(sys.argv[-1])
    model=joblib.load(OUT/"model.joblib")
    t=float((OUT/"threshold.txt").read_text())
    rows=[]
    for i in range(shard*8,(shard+1)*8):
        raw,ev=cohort(11001+i,block=i,simulator=__import__("sip.rf_probe_target",fromlist=["ProbeSim"]).ProbeSim)
        f=features(raw)
        winner,conf=score(model,f)
        rows.append(dict(seed=11001+i,t=t,**evaluate(f,ev,winner,conf,t)))
    pd.DataFrame(rows).to_csv(OUT/f"test-{shard}.csv",index=False)
