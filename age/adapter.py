"""Reduced discrete-event adapter, one FIFO per direction on two paths.
No real endpoints. Read model defaults directly from the checked-out sources.
"""
import ast,sys,random,heapq,itertools,math
from pathlib import Path
P=sys.argv[1]
def constants(path):
    parsed=ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    result={}
    for c in parsed.body:
        if isinstance(c,ast.ClassDef):
            for f in c.body:
                if isinstance(f,ast.AnnAssign) and isinstance(f.value,ast.Constant):
                    result[c.name+"."+f.target.id]=f.value.value
    return result

LOAD=[30,40]
if P=="SBA":
    path="5g/sba_sim_v1.py"
    conf=constants(path)
    assert conf["SbaConfig.lam_base"]==40.
    delay=conf["SbaConfig.et_mean"]
    streams=conf["SbaConfig.max_concurrent_streams"]
    size=800  # engineering assumption, bytes per service leg
    cu,pairs=500,20
    stages=(0,1)
    sys.path.insert(0,"5g")
    from sba_sim_v1 import Http2Connection,PRODUCER_TYPE
    assert PRODUCER_TYPE["nudm-sdm"]=="UDM"
elif P in ("SIP","Diameter"):
    path="sip/sip_sim_v4_claude.py" if P=="SIP" else "diameter/diameter_sim_v1.py"
    conf=constants(path)
    size=conf["SimulationConfig.avg_message_size_bytes"]
    cu=conf["ControlUnitConfig.cu_message_size_bytes"]
    pairs=11 if P=="SIP" else 15
    stages=(0,1,0) if P=="SIP" else (0,1)
    delay=.02
else:
    raise ValueError(P)
REF=size*8*max(LOAD)*stages.count(0)
NOM=2*REF
MAIN=round(.65*REF)
RESERVE=[round(.50*REF),round(1.25*REF)]

from controller import Control,STEP
def run(seed,rate,H,reserve,other,mode,normal,charge,kind):
    mode=(*mode,charge)
    thinning=random.Random(177235+seed)
    assert 0<=charge<min(reserve,other)
    policy=Control(mode,size*8*stages.count(0),seed,size*8*len(stages),(NOM,reserve))
    origin=60+random.Random(seed+99).random()*60
    stop=origin+H
    q=[]
    clock=itertools.count()
    def event(t,fn,*args):heapq.heappush(q,(t,next(clock),fn,args))
    allocation=[reserve]
    free=[0.]*4
    bits=[0]*4
    times=[];good=[]
    if P=="SBA":links=[Http2Connection("main",streams),Http2Connection("spare",streams)]
    def transmit(t,path,direction,b,control):
        ix=2*path+direction
        cap=(allocation[0]-policy.charge*(direction==0)) if path else (NOM if normal or t<origin or t>=stop else MAIN)
        end=max(free[ix],t)+b/cap
        # Same service-at-admission convention as ss7lab; finite work admission.
        if end>t+1.5:return None
        free[ix]=end
        if control:bits[ix]+=b
        return end+.002
    def close(path,sid):
        if P=="SBA":links[path].close_stream(sid)
    def step(t,at,idx,route,sid,sizes,service,j):
        if j==len(stages):
            if idx>=0:good[idx]=int(t-at<=2.)
            close(route,sid)
            return
        done=transmit(t,route,stages[j],sizes[j],False)
        if done is None:
            close(route,sid)
        else:
            nxt=done+(service if j==0 else .002 if j+1<len(stages) else 0)
            event(nxt,step,nxt,at,idx,route,sid,sizes,service,j+1)
    def submit(t,idx,sizes,service):
        route=policy.dispatch(t,free)
        sid=links[route].open_stream(t) if P=="SBA" else 0
        if sid is not None:step(t,t,idx,route,sid,sizes,service,0)
    rng=random.Random(seed)
    for i in range(int((stop+3)*rate)):
        t=(i+rng.random())/rate
        if kind=="burst" and not origin+40<=t<origin+80 and thinning.random()<.25:continue
        idx=-1
        if origin<=t<stop:
            idx=len(times);times.append(t);good.append(0)
        sizes=tuple(round(size*8*rng.uniform(.75,1.25)) for _ in stages)
        event(t,submit,t,idx,sizes,rng.expovariate(1/delay))
    def request(t,arr):
        end=transmit(t,0,0,cu*8,True)
        if end is not None:event(end+.002,response,end+.002,arr)
    def response(t,arr):
        end=transmit(t,0,1,cu*8,True)
        if end is not None:event(end,arr.append,end)
    def decide(t,arr,estimate):
        slow=pairs-sum(1 for v in arr if v-t<=.35)
        policy.decide(t,slow>=math.ceil(.5*pairs),estimate)
    snapshots={0:reserve-policy.charge}
    def tick(t):
        policy.review(t,max(0.,max(free[:2])-t),max(0.,max(free[2:])-t),allocation[0])
        snapshots[t]=allocation[0]-policy.charge
        policy.sample(NOM if normal or t<origin or t>=stop else MAIN,allocation[0])
        if policy.due(t,max(free[:2])-t,max(free[2:])-t):
            arr=[]
            for j in range(pairs):event(t+.002*j,request,t+.002*j,arr)
            event(t+2,decide,t,arr,snapshots[t-5])
    change=origin+H*random.Random(seed+17665).uniform(.25,.75)
    if kind=="cycle":
        event(origin+40,allocation.__setitem__,0,other)
        event(origin+80,allocation.__setitem__,0,reserve)
    elif reserve!=other:event(change,allocation.__setitem__,0,other)
    for t in range(5,int(stop+3)+1,5):event(t,tick,t)
    for k in range(1,int((stop+3)/STEP)+1):event(k*STEP,policy.measure,k*STEP,free)
    while q:
        _,_,fn,args=heapq.heappop(q);fn(*args)
    return origin,times,good,policy.summary(sum(bits)),change
