import sys,csv,json
import numpy as np
P=sys.argv[1]
cells={}
for i in range(4):
    with open(f"out/{P}-{i}.csv") as f:
        for r in csv.DictReader(f):
            k=(int(r['seed']),r['case'],r['mode'])
            assert k not in cells and r['profile']==P
            cells[k]=r
assert len(cells)==192
idx=np.random.default_rng(746).integers(0,32,(5000,32))
with open(f"out/{P}-summary.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow("case online hold trend oh lo_oh hi_oh ot lo_ot hi_ot flips with_flips hold_ticks trend_ticks".split())
    for k in ("down","cycle"):
        def a(m,z):return np.array([int(cells[s,k,m][z]) for s in range(63701,63733)])
        q=[100*a(m,"ok")/a(m,"n") for m in ("online","hold","trend")]
        values=[x.mean() for x in q]
        for x in q[1:]:
            delta=q[0]-x
            values.extend([delta.mean(),*np.percentile(delta[idx].mean(axis=1),[2.5,97.5])])
        flips=a("online","flips")
        values.extend([flips.mean(),(flips>0).sum(),a("online","hold").mean(),a("online","trend").mean()])
        record=[k,*[round(float(z),6) for z in values]]
        w.writerow(record)
        print("PAIR|"+P+"|"+json.dumps(record,separators=(",",":")))
