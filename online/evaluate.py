"""Paired block bootstrap; all contrasts use the same seed indices."""
import csv,sys,json
import numpy as np
P=sys.argv[1]
cells={}
for i in range(16 if P=="SS7" else 8):
    with open(f"out/{P}-{i}.csv") as f:
        for r in csv.DictReader(f):
            assert r["profile"]==P
            key=(r["case"],int(r["lag"]),r["arm"])
            seed=int(r["seed"])
            dest=cells.setdefault(key,{})
            assert seed not in dest and 0<=int(r["ok"])<=int(r["n"])
            dest[seed]=r
seeds=range(63601,63633)
assert len(cells)==60 and all(set(c)==set(seeds) for c in cells.values())
idx=np.random.default_rng(746).integers(0,32,(5000,32))
rows=[]
def report(key,x):
    b,f,o,u,*overhead=x
    values=[v.mean() for v in x[:4]]
    for diff in (o-b,o-f,o-u):
        lo,hi=np.percentile(diff[idx].mean(axis=1),[2.5,97.5])
        values.extend([diff.mean(),lo,hi])
    values.extend(v.mean() for v in overhead)
    record=[*key,*[round(float(z),6) for z in values]]
    rows.append(record)
    print("PAIR|"+P+"|"+json.dumps(record,separators=(",",":")))
for kind in ("steady","down","up","cycle","burst","normal"):
    group=[]
    for lag,loss,cost in [(1,0,16),(4,10,16),(6,30,64)]:
        def val(arm,k):
            c=cells[kind,0 if arm=="base" else lag,arm]
            return np.array([int(c[s][k]) for s in seeds])
        arms=["base","fixed","online","uncapped"]
        for a in arms:assert np.array_equal(val(a,"n"),val("base","n"))
        q=[100*val(a,"ok")/val(a,"n") for a in arms]
        duty=[100*val(a,"sent")/val(a,"ticks") for a in ["online","uncapped"]]
        total=[(val(a,"bits")+8*cost*val(a,"sent"))/1000 for a in arms]
        extra=[val("online",k) for k in ("sent","switches","hold","trend","stale")]
        x=np.array([*q,*duty,*total,*extra])
        group.append(x)
        report((kind,lag,loss,cost),x)
    report((kind,0,0,0),np.mean(group,axis=0))
assert len(rows)==24
with open(f"out/{P}-summary.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow("case lag loss bytes base fixed online uncapped ob ob_lo ob_hi of of_lo of_hi ou ou_lo ou_hi online_duty uncapped_duty base_kbit fixed_kbit online_kbit uncapped_kbit sent switches hold trend stale".split())
    w.writerows(rows)
