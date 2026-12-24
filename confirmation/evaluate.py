"""Paired seed-resampled effects. Scenarios stay paired within every seed."""
import csv,sys,json
from pathlib import Path
import numpy as np
from controller import MODES
P=sys.argv[1]
cells={}
for i in range(4):
    with open(f"out/{P}-{i}.csv") as f:
        for r in csv.DictReader(f):
            assert r["profile"]==P
            key=(r["scenario"],int(r["rate"]),int(r["H"]),int(r["reserve"]),int(r["other"]))
            unit=(int(r["seed"]),r["mode"])
            dest=cells.setdefault(key,{})
            assert unit not in dest
            dest[unit]=r
assert len(cells)==12 and all(len(c)==160 for c in cells.values())
seeds=list(range(63201,63233))
idx=np.random.default_rng(625).integers(0,32,(5000,32))
rows=[]
def summarize(key,q,bits):
    row=dict(zip(["case","rate","H","reserve","other"],key))
    for mode in MODES:
        row[mode]=q[mode].mean()
        row[mode+"_bits"]=bits[mode].mean()
    for a,b in [("joint","fixed"),("joint","bare"),("joint","share"),("dual","fixed"),("dual","bare"),("dual","share"),("dual","joint"),("share","fixed")]:
        delta=q[a]-q[b]
        k=a+"_"+b
        row[k]=delta.mean()
        row[k+"_lo"],row[k+"_hi"]=np.percentile(delta[idx].mean(axis=1),[2.5,97.5])
    row["traffic_pct"]=100*(1-row["joint_bits"]/row["fixed_bits"])
    row["dual_save"]=100*(1-row["dual_bits"]/row["fixed_bits"])
    return row
static=[]
for key,cell in sorted(cells.items()):
    def val(mode,k):
        return np.array([float(cell[s,mode][k]) for s in seeds])
    q={a:100*val(a,"success")/val(a,"n") for a in MODES}
    bits={a:val(a,"bits") for a in MODES}
    for a in MODES:
        assert np.array_equal(val(a,"n"),val("bare","n"))
        assert ((q[a]>=0)&(q[a]<=100)).all()
    if key[0]=="static":static.append((q,bits))
    row=summarize(key,q,bits)
    for mode in MODES[1:]:
        for k in ("polls","routed","switches","fast","slow"):
            row[mode+"_"+k]=val(mode,k).mean()
    rows.append(row)
assert len(static)==8
def pool(i):
    return {a:np.mean([s[i][a] for s in static],axis=0) for a in MODES}
avg=summarize(("mean",0,0,0,0),pool(0),pool(1))
for mode in MODES:
    avg[mode+"_J"]=min(s[0][mode].mean() for s in static)
rows.append(avg)
with open(f"out/{P}_results.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    w.writeheader();w.writerows(rows)
for row in rows:
    print("PAIR|"+P+"|"+json.dumps({k:round(float(v),6) if not isinstance(v,str) else v for k,v in row.items()},separators=(",",":")))
