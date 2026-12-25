"""Generate all policies from the same exogenous requests, no tuning."""
from pathlib import Path
import csv,sys,json,itertools
from adapter import run,LOAD,RESERVE,MAIN
from controller import MODES,tests
P=sys.argv[1]
i=int(sys.argv[2])
tests()
assert 0<=i<8
Path("out").mkdir(exist_ok=True)
low,high=RESERVE
cases=[("static",r,H,R,R) for r,H,R in itertools.product(LOAD,(60,120),RESERVE)]
cases.extend([("down",max(LOAD),120,high,low),("up",max(LOAD),120,low,high)])
cases.extend(("nominal",r,120,high,high) for r in LOAD)
with open(f"out/{P}-{i}.csv","w",newline="") as f,open(f"out/{P}-{i}.jsonl","w") as log:
    w=csv.writer(f)
    w.writerow("profile seed scenario rate H reserve other mode onset n success offered diverted polls bits enabled samples changed eligible change n20 ok20".split())
    for seed in range(63401+i,63433,8):
        for kind,rate,H,reserve,other in cases:
            for mode in MODES:
                start,ts,y,meta,change=run(seed,rate,H,reserve,other,mode,kind=="nominal")
                if mode=="predict":
                    ref=(start,ts,change)
                    alarm=meta['first']
                assert (start,ts,change)==ref and abs(len(ts)-rate*H)<=1 and len(y)==len(ts)
                assert meta["polls"]==len(meta["trace"])
                assert meta["first"]==alarm
                if mode in ("wrr","least","dual"):assert not meta["changed"]
                early=[v for t,v in zip(ts,y) if change<=t<change+20]
                if kind in ("up","down"):assert abs(len(early)-20*rate)<=1
                w.writerow([P,seed,kind,rate,H,reserve,other,mode,start,len(ts),sum(y),meta['offered'],meta['diverted'],meta['polls'],meta['bits'],meta['first'],meta['samples'],meta['changed'],meta['eligible'],change,len(early),sum(early)])
                log.write(json.dumps([seed,kind,rate,H,reserve,other,mode,meta["trace"],meta["audit"] if kind in ("up","down") else []])+"\n")
        print(seed,flush=True)
