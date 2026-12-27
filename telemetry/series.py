"""Run one baseline per seed and scenario. No policy sees change times or outcomes."""
from pathlib import Path
import csv,sys,itertools
from adapter import run,LOAD,RESERVE
from controller import STEP,tests
P=sys.argv[1]
i=int(sys.argv[2])
tests()
shards=16 if P=="SS7" else 8
assert 0<=i<shards
Path("out").mkdir(exist_ok=True)
low,high=RESERVE
grid=list(itertools.product((1,2,3,4,6),(0,10,30),(0,16,64)))
transfer=[(1,0,16),(4,10,16),(6,30,64)]
with open(f"out/{P}-{i}.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow("profile seed case lag loss bytes arm n ok bits sent erased stale changed alarm onset change".split())
    for seed in range(63501+i,63533,shards):
        for kind,reserve,other in (("down",high,low),("up",low,high),("steady",low,low)):
            modes=[(0,0,0,"base")]+[(*cell,m) for cell in (grid if kind=="down" else transfer) for m in ("hold","trend")]
            for lag,loss,cost,arm in modes:
                charge=int(8*cost/STEP)
                start,ts,y,d,change=run(seed,max(LOAD),120,reserve,other,(arm,lag,loss),False,charge)
                assert len(ts)==len(y) and abs(len(ts)-120*max(LOAD))<=1
                if arm=="base":
                    ref=(start,ts,change)
                    assert d["sent"]==0 and d["changed"]==0
                else:
                    assert (start,ts,change)==ref
                    check=(d["sent"],d["erased"],d["stale"],d["first"])
                    if arm=="hold":pair=check
                    else:assert pair==check
                    assert d["sent"]==int((start+123)/STEP)
                    if loss==0:assert d["erased"]==0
                w.writerow([P,seed,kind,lag,loss,cost,arm,len(y),sum(y),d["bits"],d["sent"],d["erased"],d["stale"],d["changed"],d["first"],start,change])
        print(seed,flush=True)
