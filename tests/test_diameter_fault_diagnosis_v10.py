import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v10 as V
import diameter_fault_diagnosis as P
class FaultV10Tests(unittest.TestCase):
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
    def test_frozen_gate_and_fallback(self):
        z=np.array(["normal","uncertain","fault","attack","mixed","uncertain"],dtype=object)
        h=np.array([.9,.9,.9,.9,.9,.1]);o=np.array([.1,.1,.1,.1,.1,.9])
        u=np.array([True,True,False,True,True,True])
        k=np.array(["attack","mixed","attack","fault","fault","attack"])
        c=np.array([.99,.99,.99,.99,.5,.99])
        policy=dict(enabled=True,dominance=1.,confidence=.8,scope="all")
        p=V.refine(z,h,o,u,k,c,policy)
        self.assertEqual(p.tolist(),["normal","mixed","fault","fault","mixed","uncertain"])
        np.testing.assert_array_equal(p=="normal",z=="normal")
        np.testing.assert_array_equal(V.refine(z,h,o,np.zeros(len(z),bool),k,c,policy),z)
        policy["scope"]="uncertain"
        self.assertEqual(V.refine(z,h,o,u,k,c,policy).tolist(),["normal","mixed","fault","attack","mixed","uncertain"])
    def test_calibration(self):
        y=np.array(["normal"]*200+["attack"]*30+["fault"]*30+["mixed"]*30)
        z=y.astype(object);z[200:210]="uncertain";z[230:240]="uncertain"
        h=np.full(len(y),.9);o=np.full(len(y),.2);u=np.ones(len(y),bool);c=np.full(len(y),.99)
        k=y.copy();k[y=="normal"]="attack"
        masks=[y==v for v in ("attack","fault","mixed")]
        policy=V.calibration_policy([(z,h,o,u,k,c,y,masks)])
        self.assertTrue(policy["enabled"])
        np.testing.assert_array_equal(V.refine(z,h,o,u,k,c,policy),y)
        bad=np.full(len(y),"attack")
        policy=V.calibration_policy([(z,h,o,u,bad,c,y,masks)])
        # Disabled or only a permitted improvement; constraints always hold.
        p=V.refine(z,h,o,u,bad,c,policy)
        self.assertLessEqual(np.mean(p[y=="fault"]=="attack"),V.V.CROSS+1e-12)
        self.assertTrue(np.all((p=="normal")== (z=="normal")))
    def test_masks(self):
        d=pd.DataFrame(dict(attack_type=["node_compromise","none","node_compromise","none","other"],
            fault_type=["none","report_cache_stall","service_overload","service_overload","report_cache_stall"],
            cause=["attack","fault","mixed","fault","mixed"]))
        masks=V.hard_masks(d)
        self.assertEqual([np.flatnonzero(m).tolist() for m in masks],[[0],[1],[2,4]])
if __name__=="__main__":unittest.main()
