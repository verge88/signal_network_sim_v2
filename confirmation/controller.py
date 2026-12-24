"""Causal poll scheduling and rate-aware dispatch. All quantities in s and bit/s."""
from collections import Counter
import math

MODES=("bare","fixed","share","joint","dual")

class Control:
    def __init__(self,mode,unit_bits):
        self.mode=mode
        self.unit=unit_bits
        self.hist=Counter()
        self.last=0
        self.periods=[]
        self.first=None
        self.active=False
        self.pending=[]
        self.ratio=0.
        self.credit=0.
        self.moves=0
        self.trace=[]
    def due(self,t,wait,alternate=0.):
        if self.mode=="bare":return False
        period=10
        if self.mode in ("joint","dual"):
            period=5 if wait>=.20 else (10 if wait>=.05 else 30)
        if self.mode=="dual" and self.active:
            period=5 if alternate>=.20 else (10 if wait>=.05 else 30)
        if t-self.last<period:return False
        self.periods.append(t-self.last)
        self.last=t
        return True
    def decide(self,t,hit,spare):
        # t is observation time; decision at t+2, applied at t+7.
        demand=sum(self.hist[k] for k in range(t-10,t))*self.unit/10
        self.active=self.active or hit
        target=0.
        if self.active:
            target=1.
            if self.mode in ("share","joint","dual"):
                target=min(1.,.80*spare/max(1.,demand))
                target=math.floor(20*target+1.e-10)/20
                if abs(target-self.ratio)<.099 and target>self.ratio and self.ratio>0:
                    target=self.ratio
        self.pending.append((t+7,target))
        self.trace.append([t,int(hit),spare,demand,target])
    def route(self,now,relevant=True):
        if relevant:self.hist[int(now)]+=1
        while self.pending and self.pending[0][0]<=now:
            at,w=self.pending.pop(0)
            if w!=self.ratio:
                if self.first is None:self.first=at
                self.ratio=w
                self.moves+=1
        if not relevant:return 0
        self.credit+=self.ratio
        if self.credit>=1-1.e-10:
            self.credit-=1
            return 1
        return 0
    def summary(self,bits):
        return dict(first=self.first,polls=len(self.periods),fast=self.periods.count(5),
                    slow=self.periods.count(30),moves=self.moves,bits=bits,trace=self.trace)

def tests():
    c=Control("joint",1000)
    assert not c.due(5,0) and c.due(10,.1) and c.due(15,.2) and not c.due(20,0)
    for i in range(100):assert c.route(i/10)==0
    c.decide(10,True,5000)
    assert c.route(16.99)==0
    assert sum(c.route(17+i/10) for i in range(100))==40
    c.decide(30,True,0)
    assert not c.route(37)
    assert c.first==17 and c.moves==2
    assert not Control("bare",1).due(30,1)
    assert not Control("fixed",1).due(5,1)

    d=Control("dual",100)
    assert d.due(5,.25)
    d.decide(5,True,100)
    assert not d.due(10,.25,0)
    assert d.due(15,.25,0)
    assert d.due(20,0,.25)
    assert not d.due(25,0,0)
