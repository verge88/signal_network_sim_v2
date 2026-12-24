"""Paired raw outputs. No training or tuning in this file."""
from pathlib import Path
import csv,sys,itertools
from adapter import run,LOAD,RESERVE,MAIN
P=sys.argv[1]
i=int(sys.argv[2])
assert 0<=i<4
Path("out").mkdir(exist_ok=True)
with open(f"out/{P}-{i}.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow("profile seed normal rate H reserve main h m start n bare poll managed pre_delta post_delta switch remaining load".split())
    for seed in range(62401+i,62441,4):
        for normal in (0,1):
            for rate,H,reserve in itertools.product(LOAD,[120] if normal else [60,120],RESERVE[-1:] if normal else RESERVE):
                def replay(h,m):
                    return run(seed,rate,H,reserve,h,m,normal)
                t0,_,times,bare,_=replay(0,0)
                assert abs(len(times)-rate*H)<=1
                for h in (10,20,30):
                    start,_,ts,poll,_=replay(h,0)
                    assert ts==times and t0==start
                    for m in (1,2):
                        st,sw,tt,y,load=replay(h,m)
                        assert ts==tt and st==start and len(poll)==len(y)==len(bare)
                        k=sum(sw is None or t<sw for t in times)
                        pre=sum(y[:k])-sum(poll[:k])
                        post=sum(y[k:])-sum(poll[k:])
                        assert pre+post==sum(y)-sum(poll)
                        if k==len(times):assert y==poll
                        w.writerow([P,seed,normal,rate,H,reserve,MAIN,h,m,start,len(ts),sum(bare),sum(poll),sum(y),pre,post,"" if sw is None else sw-start,len(ts)-k,load])
        print(P,seed,flush=True)
