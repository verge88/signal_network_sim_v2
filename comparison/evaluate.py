"""Paired seed-resampled effects. Scenarios stay paired within every seed."""
import csv,sys,json
from pathlib import Path
import numpy as np
from controller import MODES
P=sys.argv[1]
cells={}
for i in range(8):
    with open(f"out/{P}-{i}.csv") as f:
        for r in csv.DictReader(f):
            assert r["profile"]==P
            key=(r["scenario"],int(r["rate"]),int(r["H"]),int(r["reserve"]),int(r["other"]))
            unit=(int(r["seed"]),r["mode"])
            dest=cells.setdefault(key,{})
            assert unit not in dest
            dest[unit]=r
assert len(cells)==12 and all(len(c)==32*len(MODES) for c in cells.values())
seeds=list(range(63301,63333))
idx=np.random.default_rng(625).integers(0,32,(5000,32))
rows=[]
def summarize(key,values):
    q,bits,share=values
    for j,m in enumerate(MODES[1:],1):
        diff=q[0]-q[j]
        lo,hi=np.percentile(diff[idx].mean(axis=1),[2.5,97.5])
        vals=[q[0].mean(),q[j].mean(),diff.mean(),lo,hi,bits[0].mean(),bits[j].mean(),share[0].mean(),share[j].mean()]
        record=[*key,m,*[round(float(z),7) for z in vals]]
        rows.append(record)
        print("PAIR|"+P+"|"+json.dumps(record,separators=(",",":")))
static=[]
for key,cell in sorted(cells.items()):
    def val(k):
        return np.array([[float(cell[s,mode][k]) for s in seeds] for mode in MODES])
    n=val("n")
    assert (n==n[0]).all() and (n>0).all()
    q=100*val("success")/n
    assert np.all((q>=0)&(q<=100))
    values=np.array([q,val("bits"),100*val("diverted")/val("offered")])
    summarize(key,values)
    if key[0]=="static":static.append(values)
assert len(static)==8
summarize(("mean",0,0,0,0),np.mean(static,axis=0))
assert len(rows)==104
with open(f"out/{P}-summary.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow("case rate H reserve other mode dual_pct ref_pct delta_pp lo hi dual_bits ref_bits dual_spare_pct ref_spare_pct".split())
    w.writerows(rows)
