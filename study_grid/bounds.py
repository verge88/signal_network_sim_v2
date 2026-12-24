"""Secondary, exploratory audit of (2.25) and (2.27) on the same saved pairs.
Extrema on CAL are empirical only. They are NOT population bounds.
"""
import csv,itertools,sys,json
P=sys.argv[1]
def read():
    for i in range(4):
        for row in csv.DictReader(open(f"out/{P}-{i}.csv")):
            assert row.pop("profile")==P
            r={k:float(v) if v else float('inf') for k,v in row.items()}
            if r["normal"]:continue
            n=r['n'];left=r['remaining']
            r.update(c=100*(r['bare']-r['poll'])/n,net=100*(r['managed']-r['bare'])/n,
                     g=100*r['post_delta']/left if left else None,
                     f=left/n,spill=100*r['pre_delta']/n)
            assert abs(r["net"]+r["c"]-r["spill"]-r["f"]*(r["g"] or 0))<1e-8
            yield r
rows=list(read())
assert len(rows)==1920
checks=[]
for rate,res in sorted(set((r['rate'],r['reserve']) for r in rows)):
    subset=[r for r in rows if r['rate']==rate and r['reserve']==res]
    cal=[r for r in subset if r['seed']<=62412]
    assert len(cal)==144
    C=max([0]+[r['c'] for r in cal])
    g=min((r['g'] for r in cal if r['g'] is not None),default=0)
    # No analytic peak load bound inferred from the averaged measured load.
    for r in subset:
        if r['seed']<=62412:continue
        L=r['m']*r['h']+7
        screened=g>C and L<r['H']*(1-C/g)
        timing=0<=r['switch']<=L
        bounded=r['c']<=C+1e-10 and r['g'] is not None and r['g']>=g-1e-10
        discrete=r['f']>=1-L/r['H']-1e-10
        stable=r['pre_delta']==0
        applies=screened and timing and bounded and discrete and stable
        if applies:assert r['net']>0
        checks.append({**r,"Cupper":C,"glower":g,"screen":int(screened),"timing":int(timing),
             "bounded":int(bounded),"discrete":int(discrete),"stable":int(stable),
             "applies":int(applies),"benefit":int(r["net"]>0)})
    z=[r for r in checks if (r['rate'],r['reserve'])==(rate,res)]
    assert len(z)==336
    print("BOUND|"+P+"|"+json.dumps(dict(rate=rate,reserve=res,C=C,g=g,
          screen=sum(r['screen'] for r in z),qualified=sum(r['applies'] for r in z),
          positive=sum(r["screen"]*r["benefit"] for r in z),
          nonpositive=sum(1-r["benefit"] for r in z),peak=max(r['load'] for r in z))))
with open(f"out/{P}_bounds.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=checks[0]);w.writeheader();w.writerows(checks)
