"""Calibrate on 12 downshift seeds only. Evaluate the locked rule on 20 disjoint seeds."""
import csv,sys,json
from pathlib import Path
import numpy as np
P=sys.argv[1]
cells={}
for i in range(16 if P=="SS7" else 8):
    with open(f"out/{P}-{i}.csv") as f:
        for r in csv.DictReader(f):
            assert r["profile"]==P
            key=(r["case"],int(r["lag"]),int(r["loss"]),int(r["bytes"]),r["arm"])
            seed=int(r["seed"])
            dest=cells.setdefault(key,{})
            assert seed not in dest and 0<=int(r["ok"])<=int(r["n"])
            dest[seed]=100*int(r["ok"])/int(r["n"])
assert len(cells)==105 and all(set(c)==set(range(63501,63533)) for c in cells.values())
train=range(63501,63513)
test=range(63513,63533)
def q(kind,cell,arm,seeds):
    if arm=="base":cell=(0,0,0)
    return np.array([cells[kind,*cell,arm][s] for s in seeds])
arms=["base","hold","trend"]
def select(values):
    b,h,t=values
    if max(h,t)<=b+.10:return "base"
    if h>b+.10 and t<=h+.10:return "hold"
    return "trend"
assert select([80,81,81.05])=="hold" and select([80,80,81])=="trend" and select([80,80.03,80.09])=="base"
rules={}
for kind,*cell,arm in sorted(cells):
    if kind=="down" and arm=="hold":
        rules[tuple(cell)]=select([q(kind,cell,a,train).mean() for a in arms])
assert len(rules)==45
idx=np.random.default_rng(726).integers(0,20,(5000,20))
rows=[]
def report(key,x):
    b,h,t,a=x
    values=[v.mean() for v in x]
    for diff in (t-h,a-b,a-h,a-t):
        lo,hi=np.percentile(diff[idx].mean(axis=1),[2.5,97.5])
        values.extend([diff.mean(),lo,hi])
    record=[*key,*[round(float(z),6) for z in values]]
    rows.append(record)
    print("PAIR|"+P+"|"+json.dumps(record,separators=(",",":")))
for kind in ("down","up","steady"):
    group=[]
    for cell,mode in rules.items():
        if (kind,*cell,"hold") not in cells:continue
        x=np.array([q(kind,cell,m,test) for m in arms+[mode]])
        report((kind,*cell,mode),x)
        group.append(x)
    assert len(group)==(45 if kind=="down" else 3)
    report((kind,0,0,0,"mean"),np.mean(group,axis=0))
assert len(rows)==54
with open(f"out/{P}-summary.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow("case lag_ticks loss_pct bytes mode base hold trend auto th th_lo th_hi ab ab_lo ab_hi ah ah_lo ah_hi at at_lo at_hi".split())
    w.writerows(rows)
