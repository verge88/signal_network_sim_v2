import sys,csv
from pathlib import Path
from controller import tests
from adapter import run,LOAD,RESERVE
P,i=sys.argv[1],int(sys.argv[2])
tests()
Path("out").mkdir(exist_ok=True)
low,high=RESERVE
with open(f"out/{P}-{i}.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow("profile seed case mode n ok hold trend flips sent erased switches".split())
    for seed in range(63701+i,63733,4):
        for kind in ("down","cycle"):
            for mode in ("online","hold","trend"):
                start,ts,y,d,change=run(seed,max(LOAD),120,high,low,(mode,2,30),False,512,kind)
                if mode=="online":ref=(start,ts,change)
                assert (start,ts,change)==ref and len(ts)==len(y)
                if mode!="online":assert d['flips']==0
                w.writerow([P,seed,kind,mode,len(y),sum(y),d['hold'],d['trend'],d['flips'],d['sent'],d['erased'],len(d['events'])])
