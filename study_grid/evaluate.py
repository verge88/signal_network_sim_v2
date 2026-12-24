"""CAL selection and held-out paired validation. Run after collecting four shards."""
import csv,sys,json
import numpy as np
from pathlib import Path
from itertools import product
P=sys.argv[1]
def write(name,rows):
    with open(f"out/{P}_{name}.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def read():
    for i in range(4):
        with open(f"out/{P}-{i}.csv") as f:
            for r in csv.DictReader(f):
                assert r.pop("profile")==P
                yield [float(x) if x else np.inf for x in r.values()]
data=np.array(list(read()))
assert data.shape==(2400,18)
seed,norm,rate,H,res,main,h,m,start,n,b,k,u,pre,post,D,left,load=data.T
assert len(set(map(tuple,data[:,[0,1,2,3,4,6,7]])))==2400
assert np.all((0<=u)&(u<=n)) and np.all(u-k==pre+post)
f=left/n
gain=(u-k)*100/n
cost=(b-k)*100/n
net=gain-cost
Q=100*u/n
A=norm==0
cal=seed<=62412
cells=list(product(sorted(set(rate)),[60,120],sorted(set(res))))
pol=list(product([10,20,30],[1,2]))
def group(c):
    a,d,r=c
    return A&(rate==a)&(H==d)&(res==r)
def metric(mask,key):
    assert mask.sum()
    return float(key[mask].mean())
def screen(split,p):
    x,y=p
    j=split&(h==x)&(m==y)
    false=max(metric(j&~A&(rate==r),D<H) for r in set(rate))
    late=max(metric(j&group(c),(D<0)|(D>45)) for c in cells)
    peak=float(max(load[j]))
    worst=min(metric(j&group(c),Q) for c in cells)
    return dict(h=x,m=y,J=worst,false=false,late=late,peak=peak,feasible=bool(false<=.1 and late<=.2 and peak<=.1))
rank=[screen(cal,p) for p in pol]
best=max(rank,key=lambda x:(x["feasible"],x["J"],-x["peak"]))
choice=best["h"],best["m"]
# Freeze calibration before computing test statistics.
g={}
for a,d,r in cells:
    x=cal&group((a,120,r))&(h==10)&(m==1)
    assert x.sum()==12
    g[a,r]=metric(x,gain)/metric(x,f) if f[x].sum() else None
Path(f"out/{P}_frozen.json").write_text(json.dumps(dict(CAL=rank,selected=best,g={str(t):v for t,v in g.items()}),indent=2))
test=[screen(~cal,p) for p in pol]
write("policies",[dict(split=s,**v) for s,rows in [("CAL",rank),("TEST",test)] for v in rows])
rng=np.random.default_rng(62399)
indices=rng.integers(0,28,size=(5000,28))
rows=[]
for a,d,r in cells:
    for x,y in pol:
        mask=(~cal)&group((a,d,r))&(h==x)&(m==y)
        ids=np.where(mask)[0];ids=ids[np.argsort(seed[ids])]
        assert np.array_equal(seed[ids],np.arange(62413,62441))
        def avg(z):return metric(mask,z)
        ci=np.percentile(net[ids][indices].mean(axis=1),[2.5,97.5])
        pred=g[a,r]*avg(f) if g[a,r] is not None else None
        rows.append(dict(rate=a,H=d,reserve=r,h=x,m=y,bare=avg(100*b/n),poll=avg(100*k/n),
                     managed=avg(Q),cost=avg(cost),gain=avg(gain),net=avg(net),lo=ci[0],hi=ci[1],
                     early=avg(D<0),miss=avg(D>=H),late=avg((D<0)|(D>45)),fraction=avg(f),
                     pred_gain=pred,err=None if pred is None else pred-avg(gain),
                     spill_pp=avg(pre*100/n),spill_freq=avg(pre!=0),window_fail=avg((D<0)|(D>x*y+7)),
                     abs_spill=avg(abs(pre)*100/n),nominal_delay=x*(y-.5)+7,
                     delay_if_valid=metric(mask&(D>=0)&(D<H),D) if (mask&(D>=0)&(D<H)).any() else None,violation=avg(abs(gain)>100*f+1e-8),peak=max(load[mask])))
write("cells",rows)
def brief(row):
    return {k:round(float(v),5) if v is not None and type(v)!=bool else v for k,v in row.items()}
sel=[v for v in rows if (v["h"],v["m"])==choice]
errors=[abs(v["err"]) for v in rows if v["err"] is not None and (v["H"],v["h"],v["m"])!=(120,10,1)]
out=dict(profile=P,cal=brief(best),test=brief(test[pol.index(choice)]),policies=[brief(v) for v in test],
         cells=len(errors),mae=round(float(np.mean(errors)),5) if errors else None,
         maxerr=round(max(errors),5) if errors else None,
         neg=sum(v["net"]<0 for v in rows),selected=[brief(v) for v in sel],
         minnet=brief(min(sel,key=lambda v:v["net"])),maxnet=brief(max(sel,key=lambda v:v["net"])))
Path(f"out/{P}_summary.json").write_text(json.dumps(out,indent=2))
# First 4 calibration-reference conditions excluded from delay-transfer error
for part in [0,1]:
    def by(field):
        return [v for v in rows if v["reserve"]==sorted(set(res))[part] and (v["H"],v["h"],v["m"])!=(120,10,1) and v["err"] is not None]
    valid=by(part)
    if valid:out["reserve"+str(part)]=dict(mae=np.mean([abs(v["err"]) for v in valid]),maxerr=max(abs(v["err"]) for v in valid))
# Transfer of paired effects across durations and m, plus audit of assumptions.
assert np.all((left>=0)&(left<=n))
assert np.all((seed>=62401)&(seed<=62440))
assert all(sum((seed==s)&(norm==1))==12 for s in set(seed))
for key in ["selected","minnet","maxnet"]:out.pop(key)
out["coeff"]=[g[key] for key in sorted(g)]
out["spill_n"]=int(np.sum((pre!=0)&~cal&A))
out["window_fail_n"]=int(np.sum(((D<0)|(D>h*m+7))&~cal&A))
out["viol_n"]=int(np.sum((abs(gain)>100*f+1e-8)&~cal&A))
out["n_test"]=int(np.sum(~cal&A))
out["early_n"]=int(np.sum((D<0)&~cal&A))
out["miss_n"]=int(np.sum((D>=H)&~cal&A))
out["delay_effect"]={}
for x,y in pol:
    mask=(~cal)&A&(h==x)&(m==y)
    out["delay_effect"][str(x)+"-"+str(y)]=dict(avgnet=metric(mask,net),avgcost=metric(mask,cost),
        valid_delay=metric(mask&(D>=0)&(D<H),D) if (mask&(D>=0)&(D<H)).any() else None,
        avgnet_by_reserve=[metric(mask&(res==r),net) for r in sorted(set(res))])
Path(f"out/{P}_assessment.json").write_text(json.dumps(out,indent=2))
for k,v in out.items():print("STAT|"+P+"|"+k+"|"+json.dumps(v,separators=(",",":")))
for row in rows:print("CELL|"+P+"|"+json.dumps(brief(row),separators=(",",":")))

