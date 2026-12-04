import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v4 as V
import diameter_fault_diagnosis as P
class FaultV4Tests(unittest.TestCase):
    def test_seed_protocol(self):
        seen=[]
        for r in V.RUNS:
            a=[V.seed_for(r,p) for p in V.TRAIN+V.CAL]
            b=[V.seed_for(r,p) for p in V.TEST]
            self.assertEqual(len(set(a+b)),6)
            self.assertEqual(len(set(b)),1)
            seen+=a+b[:1]
            for seed in a+b[:1]:
                cfg=P.S.SimulationConfig(seed=seed,duration_hours=P.HOURS)
                self.assertEqual(len(P.schedule(cfg)[0]),26)
        self.assertEqual(len(set(seen)),30)
        self.assertNotIn("fast",[V.condition(p) for p in V.TRAIN+V.CAL])
    def test_temporal(self):
        d=pd.DataFrame(dict(node_id=[1,1,1,1,2,2],interval=[0,1,2,5,0,1]))
        p=np.array([[0,0,0],[1,1,1],[.5,.5,.5],[1,1,1],[0,0,0],[1,1,1]])
        z=V.temporal(d,p)
        np.testing.assert_allclose(z[:,0],[0,.5,.5,1,0,.5])
        q=p.copy();q[3:]=0
        np.testing.assert_allclose(V.temporal(d,q)[:3],z[:3])
    def test_decisions(self):
        p=np.array([[.1,.1,.1],[.9,.2,.1],[.2,.9,.1],[.8,.8,.9],[.9,.1,.9]])
        policy=dict(gate=.4,attack_high=.7,fault_high=.7,attack_low=.3,fault_low=.3,joint_high=.7,support=.2)
        self.assertEqual(V.decide(p,policy).tolist(),["normal","attack","fault","mixed","uncertain"])
    def test_calibration(self):
        y=np.array(["normal"]*200+["attack"]*30+["fault"]*30+["mixed"]*30)
        p=np.tile([.05,.05,.05],(len(y),1))
        p[y=="attack"]=[.95,.05,.05];p[y=="fault"]=[.05,.95,.05];p[y=="mixed"]=[.95,.95,.95]
        policy=V.calibrate([p,p],[y,y])
        np.testing.assert_array_equal(V.decide(p,policy),y)
    def test_confirm(self):
        d=pd.DataFrame(dict(node_id=[1]*6+[2]*3,interval=[0,1,2,3,4,5,0,1,2],cause=["normal","normal","normal","attack","fault","mixed","normal","normal","normal"]))
        z=np.array(["attack","attack","attack","attack","fault","mixed","normal","attack","attack"])
        x=V.operational(d,z)
        self.assertAlmostEqual(x["confirmed_normal_fpr"],1/6)
        self.assertAlmostEqual(x["false_notices_per_node_day"],86400/(9*15))
if __name__=="__main__":unittest.main()
