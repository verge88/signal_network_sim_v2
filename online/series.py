"""Previous rule fixed on 63501..63512. No calibration on these 32 streams."""
import csv,json,sys
from pathlib import Path
from adapter import run,LOAD,RESERVE
from controller import STEP,tests
P=sys.argv[1]
i=int(sys.argv[2])
tests()
shards=16 if P=="SS7" else 8
assert 0<=i<shards
Path("out").mkdir(exist_ok=True)
low,high=RESERVE
links=[(1,0,16),(4,10,16),(6,30,64)]
with open(f"out/{P}-{i}.csv","w",newline="") as f,open(f"out/{P}-{i}.jsonl","w") as log:
    w=csv.writer(f)
    w.writerow("profile seed case lag loss bytes arm n ok bits sent ticks erased stale changed alarm onset switches hold trend".split())
    for seed in range(63601+i,63633,shards):
        for kind,reserve,other in (("down",high,low),("up",low,high),("steady",low,low),("cycle",high,low),("burst",low,low),("normal",high,high)):
            modes=[(0,0,0,"base")]+[(*cell,m) for cell in links for m in ("fixed","online","uncapped")]
            for lag,loss,cost,arm in modes:
                charge=int(8*cost/STEP)
                start,ts,y,d,change=run(seed,max(LOAD),120,reserve,other,(arm,lag,loss),kind=="normal",charge,kind)
                assert len(ts)==len(y) and len(ts)>0
                if kind!="burst":assert abs(len(ts)-120*max(LOAD))<=1
                if arm=="base":
                    ref=(start,ts,change)
                    assert d["sent"]==0 and d["changed"]==0
                else:
                    assert (start,ts,change)==ref
                    if arm=="fixed":assert d["sent"]==d["ticks"]
                    if loss==0:assert d["erased"]==0
                assert d["ticks"]==int((start+123)/STEP)
                w.writerow([P,seed,kind,lag,loss,cost,arm,len(y),sum(y),d["bits"],d["sent"],d["ticks"],d["erased"],d["stale"],d["changed"],d["first"],start,len(d["events"]),d["hold"],d["trend"]])
                if arm in ("online","uncapped"):
                    log.write(json.dumps([seed,kind,lag,arm,d["events"]])+"\n")
        print(seed,flush=True)
