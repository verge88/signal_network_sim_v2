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
    w.writerow("profile seed scenario rate H reserve other mode onset n success offered diverted polls bits enabled".split())
    for seed in range(63301+i,63333,8):
        for kind,rate,H,reserve,other in cases:
            for mode in MODES:
                start,ts,y,meta=run(seed,rate,H,reserve,other,mode,kind=="nominal")
                if mode=="dual":
                    ref=(start,ts)
                    alarm=meta['first']
                assert (start,ts)==ref and abs(len(ts)-rate*H)<=1 and len(y)==len(ts)
                assert meta["polls"]==len(meta["trace"])
                if mode.startswith("always_"):
                    assert meta["polls"]==meta["bits"]==0 and meta["first"]==0
                else:assert meta["first"]==alarm
                w.writerow([P,seed,kind,rate,H,reserve,other,mode,start,len(ts),sum(y),meta['offered'],meta['diverted'],meta['polls'],meta['bits'],meta['first']])
                log.write(json.dumps([seed,kind,rate,H,reserve,other,mode,meta["trace"]])+"\n")
        print(seed,flush=True)
