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
seeds=list(range(63401,63433))
idx=np.random.default_rng(625).integers(0,32,(5000,32))
rows=[]
def summarize(key,values):
    q,bits,changed,samples=values
    for i,j in [(0,j) for j in range(1,len(MODES))]+[(6,7)]:
        diff=q[i]-q[j]
        lo,hi=np.percentile(diff[idx].mean(axis=1),[2.5,97.5])
        vals=[q[i].mean(),q[j].mean(),diff.mean(),lo,hi,bits[i].mean(),bits[j].mean(),changed[i].mean(),changed[j].mean(),samples[i].mean(),samples[j].mean()]
        record=[*key,MODES[i],MODES[j],*[round(float(z),7) for z in vals]]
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
    aux=[val("bits"),val("changed"),val("samples")]
    values=np.array([q,*aux])
    summarize(key,values)
    if key[0]=="static":static.append(values)
    if key[0] in ("up","down"):
        n20=val("n20")
        assert (n20==n20[0]).all() and (n20>0).all()
        summarize((key[0]+"20",*key[1:]),np.array([100*val("ok20")/n20,*aux]))
assert len(static)==8
summarize(("mean",0,0,0,0),np.mean(static,axis=0))
assert len(rows)==120
with open(f"out/{P}-summary.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow("case rate H reserve other method reference q_pct ref_pct delta_pp lo hi bits ref_bits changes ref_changes samples ref_samples".split())
    w.writerows(rows)
