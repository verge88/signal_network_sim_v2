"""Causal poll scheduling and rate-aware dispatch. All quantities in s and bit/s."""
from collections import Counter
import math

MODES=("bare","fixed","share","joint","dual")

class Original:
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

def regression():
    c=Original("joint",1000)
    assert not c.due(5,0) and c.due(10,.1) and c.due(15,.2) and not c.due(20,0)
    for i in range(100):assert c.route(i/10)==0
    c.decide(10,True,5000)
    assert c.route(16.99)==0
    assert sum(c.route(17+i/10) for i in range(100))==40
    c.decide(30,True,0)
    assert not c.route(37)
    assert c.first==17 and c.moves==2
    assert not Original("bare",1).due(30,1)
    assert not Original("fixed",1).due(5,1)

    d=Original("dual",100)
    assert d.due(5,.25)
    d.decide(5,True,100)
    assert not d.due(10,.25,0)
    assert d.due(15,.25,0)
    assert d.due(20,0,.25)
    assert not d.due(25,0,0)

import random
BASE=("ecmp","wrr","least","delay")
MODES=("dual",)+BASE+tuple("always_"+a for a in BASE)

class Reference(Original):
    def __init__(self,mode,unit_bits,seed,total_bits,caps):
        self.always=mode.startswith("always_")
        super().__init__("bare" if self.always else "dual",unit_bits)
        self.rule=mode.removeprefix("always_")
        self.rng=random.Random(921732+seed)
        self.volume=total_bits
        self.caps=self.last_sample=caps
        self.balance=0.
        self.offered=self.diverted=0
        self.enabled=0 if self.always else None
    def sample(self,main,reserve):
        # At time t we only use the previous sample, taken at t-5.
        self.caps,self.last_sample=self.last_sample,(main,reserve)
    def decide(self,t,hit,spare):
        if hit and self.enabled is None:self.enabled=t+7
        super().decide(t,hit,spare)
    def dispatch(self,t,free,relevant=True):
        if self.rule=="dual":
            result=super().route(t,relevant)
        elif not relevant:return 0
        else:
            self.hist[int(t)]+=1
            coin=self.rng.getrandbits(1) if self.rule=="ecmp" else None
            if self.enabled is None or t<self.enabled:result=0
            elif self.rule=="ecmp":result=coin
            elif self.rule=="wrr":
                self.balance+=self.caps[1]/sum(self.caps)
                result=int(self.balance>=1-1.e-10)
                self.balance-=result
            else:
                def score(j):
                    a,b=max(0.,free[2*j]-t),max(0.,free[2*j+1]-t)
                    if self.rule=="least":return max(a,b)
                    assert self.rule=="delay"
                    return a+b+self.volume/self.caps[j]
                result=int(score(1)<score(0))
        self.offered+=int(relevant)
        self.diverted+=result
        return result
    def summary(self,bits):
        if self.rule=="dual":assert self.first==self.enabled
        return dict(first=self.enabled,polls=len(self.periods),bits=bits,
                    offered=self.offered,diverted=self.diverted,
                    trace=[x[:3] for x in self.trace])

def baseline_tests():
    regression()
    for arm in BASE:
        c=Reference(arm,100,1,200,(300,100))
        c.decide(10,True,100)
        assert not c.dispatch(16.99,(19,19,0,0))
        n=sum(c.dispatch(17,(19,19,0,0)) for _ in range(100))
        if arm=="wrr":assert n==25
        if arm=="ecmp":assert 30<n<70
        if arm in ("least","delay"):assert n==100
        assert not c.dispatch(17,(19,19,0,0),False)
        c.sample(200,20)
        assert c.caps==(300,100)
        c.sample(10,10)
        assert c.caps==(200,20)
        assert not Reference("always_"+arm,100,1,200,(300,100)).due(30,1)

from collections import deque
STEP=.25
MARGIN=.15
MAX_AGE=2.
class Control(Reference):
    """Fixed-rate reports with erasure after transmission and known time stamps."""
    def __init__(self,mode,unit,seed,volume,caps):
        self.arm,self.lag,self.loss=mode
        super().__init__("dual",unit,seed,volume,caps)
        self.pipe=deque()
        self.valid=deque(maxlen=2)
        self.noise=random.Random(826421+seed)
        self.action=None
        self.sent=self.erased=self.changed=self.stale=0
    def measure(self,t,free):
        if self.arm=="base":return
        w=tuple(max(0.,max(free[2*i:2*i+2])-t) for i in range(2))
        self.sent+=1
        if self.noise.random()*100>=self.loss:self.pipe.append((t,w))
        else:self.erased+=1
        while self.pipe and self.pipe[0][0]+self.lag*STEP<=t:
            self.valid.append(self.pipe.popleft())
        self.action=None
        if len(self.valid)<2 or t-self.valid[-1][0]>MAX_AGE:
            self.stale+=1
            return
        (prev,old),(stamp,last)=self.valid
        assert prev<stamp<=t-self.lag*STEP
        h=t-stamp+STEP
        if self.arm=="trend":
            score=[min(1.5,b+h*max(0.,b-a)/(stamp-prev)) for a,b in zip(old,last)]
        else:
            assert self.arm=="hold"
            score=last
        if abs(score[0]-score[1])>=MARGIN:self.action=int(score[1]<score[0])
    def dispatch(self,t,free,relevant=True):
        base=super().dispatch(t,free,relevant)
        if not relevant or self.enabled is None or t<self.enabled or self.action is None:return base
        self.changed+=int(self.action!=base)
        self.diverted+=self.action-base
        return self.action
    def summary(self,bits):
        d=super().summary(bits)
        d.update(sent=self.sent,erased=self.erased,changed=self.changed,stale=self.stale)
        assert 0<=self.erased<=self.sent and 0<=self.diverted<=self.offered
        return d

def tests():
    baseline_tests()
    for arm in ("trend","hold"):
        c=Control((arm,1,0),100,1,200,(300,100))
        c.measure(.25,[0]*4)
        c.loss=100
        c.measure(.5,[0]*4)
        c.loss=0
        c.measure(.75,[.85,0,0,0])
        assert c.action is None
        c.loss=100
        c.measure(1.,[0]*4)
        assert c.action==(1 if arm=="trend" else None)
        assert c.sent==4 and c.erased==2
        for k in range(5,13):c.measure(k*STEP,[0]*4)
        assert c.action is None
        assert c.valid[-1][0]==.75
