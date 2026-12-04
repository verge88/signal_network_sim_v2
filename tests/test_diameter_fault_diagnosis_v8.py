import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v8 as V
import diameter_fault_diagnosis as P
class FaultV8Tests(unittest.TestCase):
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
        self.assertNotIn("transition",V.TRAIN_MODES)
    def test_reserve(self):
        n=1000
        r=np.array(["MME"]*n+["HSS"]*n)
        y=np.array(["normal"]*(2*n))
        a=np.r_[np.linspace(0,.8,n),np.linspace(0,.4,n)]
        p=np.column_stack([a,a*.01])
        old=dict(gate=.1,attack_high=.2,fault_high=.9,attack_low=.05,fault_low=.05)
        glob,role=V.reserve_policies([p],[y],[r],old)
        self.assertGreater(role["role_gates"]["MME"],role["role_gates"]["HSS"])
        prior=V.decide(p,old,r)
        for policy in (glob,role):
            z=V.decide(p,policy,r)
            self.assertLessEqual(np.mean(z!="normal"),V.RESERVE+1e-12)
            self.assertTrue(np.all((z==prior)|(z=="normal")))
        z=V.decide(p,role,r)
        for typ in np.unique(r):self.assertLessEqual(np.mean(z[r==typ]!="normal"),V.RESERVE+1e-12)
    def test_transition(self):
        n=400
        d=pd.DataFrame(dict(node_id=[1]*n,interval=np.arange(n),cu_delivered=1,integrity_check=1))
        for k in P.REPORT:d[k]=100.
        for prefix,value in (("tap_",100.),("mid_",50.),("weak_",25.)):
            for k in V.S.FIELDS:d[prefix+k]=value
        x=pd.DataFrame({"base":np.arange(n)})
        a=V.view(d,x,"transition")
        self.assertEqual(len(a.columns),38)
        for t,value in [(30,100.),(100,50.),(180,25.),(350,100.)]:
            self.assertAlmostEqual(float(a.loc[t,"tap_total"]),np.log1p(value),places=5)
        self.assertTrue(a.loc[240:319,"tap_total"].isna().all())
        q=d.copy();q.loc[200:,"tap_total"]=999.
        pd.testing.assert_frame_equal(a.loc[:199],V.view(q,x,"transition").loc[:199])
if __name__=="__main__":unittest.main()
