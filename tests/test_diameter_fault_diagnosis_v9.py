import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v9 as V
import diameter_fault_diagnosis as P
class FaultV9Tests(unittest.TestCase):
    def test_seed_protocol(self):
        seen=[]
        for r in V.RUNS:
            a=[V.seed_for(r,p) for p in V.TRAIN+V.CAL]
            b=[V.seed_for(r,p) for p in V.TEST]
            self.assertEqual(len(set(a+b)),7)
            self.assertEqual(len(set(b)),1)
            seen+=a+b[:1]
            for seed in a+b[:1]:
                cfg=P.S.SimulationConfig(seed=seed,duration_hours=P.HOURS)
                self.assertEqual(len(P.schedule(cfg)[0]),26)
        self.assertEqual(len(set(seen)),70)
    def test_sensor_noise(self):
        a=V.ActivitySensor(1234);b=V.ActivitySensor(1234)
        q=[a.measure(7,i%2==0) for i in range(1000)]
        r=[b.measure(7,i%2==0) for i in range(1000)]
        np.testing.assert_allclose(q,r,equal_nan=True)
        self.assertGreater(np.nanmean(q[::2]),.8)
        self.assertLess(np.nanmean(q[1::2]),.2)
        self.assertGreater(np.isnan(q).sum(),0)
    def test_instrumentation_preserves_base(self):
        for parent,audit in ((P.FaultControl,V.AuditedConstant),(V.T.IntermittentControl,V.AuditedIntermittent),(V.J.FastRefreshControl,V.AuditedFast)):
            c=P.S.SimulationConfig(seed=1234,duration_hours=.25)
            s=P.FaultSimulator(c,[],[],[]);s.cu_engine=parent(s.topology,c,s);s.run()
            c=P.S.SimulationConfig(seed=1234,duration_hours=.25)
            t=P.FaultSimulator(c,[],[],[]);t.cu_engine=audit(t.topology,c,t);t.run()
            a=s.to_dataframe();b=t.to_dataframe()
            pd.testing.assert_frame_equal(a,b[a.columns])
            self.assertTrue(b.diag_event.notna().any())
            self.assertGreater(t.cu_engine.invocations,0)
    def test_cache_activity(self):
        c=P.S.SimulationConfig(seed=1234,duration_hours=.5)
        s=P.FaultSimulator(c,[],[],[])
        node=next(i for i,n in s.topology.nodes.items() if n.role==P.S.NodeRole.SLAVE)
        s.events=[P.Event(0,node,30,90,fault="report_cache_stall")]
        s.cu_engine=V.AuditedConstant(s.topology,c,s)
        s.run()
        d=s.to_dataframe()
        d=d[d.node_id.eq(node)&d.cu_delivered.eq(1)&d.integrity_check.eq(1)]
        before=d.loc[d.interval.lt(30),"diag_event"].dropna()
        stall=d.loc[d.interval.between(35,89),"diag_event"].dropna()
        after=d.loc[d.interval.ge(90),"diag_event"].dropna()
        self.assertGreater(min(len(before),len(stall),len(after)),10)
        self.assertGreater(before.mean(),.7)
        self.assertLess(stall.mean(),.3)
        self.assertGreater(after.mean(),.7)
    def test_features(self):
        n=100
        d=pd.DataFrame(dict(node_id=[1]*50+[2]*50,interval=list(range(50))*2,cu_delivered=1,integrity_check=1,diag_event=1.,diag_weak_event=0.))
        x=V.diagnostic(d,"standard");self.assertEqual(len(x.columns),13)
        self.assertEqual(x.loc[30,"diag_miss_20"],0.)
        q=d.copy();q.loc[20,"cu_delivered"]=0
        self.assertTrue(np.isnan(V.diagnostic(q,"standard").loc[20,"diag_no_generation"]))
        q=d.copy();q.loc[30:,"diag_event"]=0
        pd.testing.assert_frame_equal(x.loc[:29],V.diagnostic(q,"standard").loc[:29])
        q=d.copy();q["fault_type"]="fake";q["is_compromised"]=999
        pd.testing.assert_frame_equal(x,V.diagnostic(q,"standard"))
        z=V.diagnostic(d,"off")
        self.assertTrue(z.diag_event_observed.isna().all())
        self.assertTrue(z.diag_available.eq(0).all())
        self.assertTrue(z.diag_no_generation.isna().all())
        self.assertTrue(np.isnan(x.loc[50,"diag_miss_5"]))
if __name__=="__main__":unittest.main()
