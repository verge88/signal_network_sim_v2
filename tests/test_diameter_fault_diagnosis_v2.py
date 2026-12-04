import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v2 as V
import diameter_fault_diagnosis as P
class FaultV2Tests(unittest.TestCase):
    def test_seed_protocol(self):
        seeds=[V.seed_for(r,p) for r in V.RUNS for p in V.PHASES]
        self.assertEqual(len(set(seeds)),25)
        for seed in seeds:
            cfg=P.S.SimulationConfig(seed=seed,duration_hours=P.HOURS)
            self.assertEqual(len(P.schedule(cfg)[0]),26)
    def test_diversity_causal_and_missing(self):
        n=100;d=pd.DataFrame(dict(node_id=np.repeat([1,2],50),interval=np.tile(np.arange(50),2),cu_delivered=1,integrity_check=1))
        for c in P.REPORT:d[c]=1.
        x=V.recurrence_detail(d);self.assertEqual(len(x.columns),24)
        self.assertAlmostEqual(x.loc[25,"diversity_full_10_unique_fraction"],.1)
        self.assertAlmostEqual(x.loc[25,"diversity_full_10_run_fraction"],1.)
        q=d.copy();q.loc[q.interval>=40,"obs_total_messages"]=2.
        pd.testing.assert_frame_equal(x.loc[d.interval<40],V.recurrence_detail(q).loc[d.interval<40])
        q=d.copy();q.loc[25,"cu_delivered"]=0
        z=V.recurrence_detail(q);self.assertTrue(z.loc[25].isna().all())
        self.assertAlmostEqual(z.loc[26,"diversity_full_10_run_fraction"],.1)
        self.assertTrue(z.loc[50].isna().all())
        q=d.copy();q["fault_type"]="made_up";q["attack_type"]="made_up"
        pd.testing.assert_frame_equal(x,V.recurrence_detail(q))
    def test_decisions(self):
        p=np.array([[.1,.1],[.9,.2],[.2,.9],[.9,.9],[.8,.5]])
        policy=dict(gate=.4,attack_high=.7,fault_high=.7,attack_low=.3,fault_low=.3)
        self.assertEqual(V.dual_decide(p,policy).tolist(),["normal","attack","fault","mixed","uncertain"])
    def test_robust_calibration(self):
        y=np.array(["normal"]*200+["attack"]*30+["fault"]*30+["mixed"]*30)
        ps=[]
        for offset in (.05,.12):
            p=np.full((len(y),2),offset)
            p[y=="attack",0]=.95;p[y=="fault",1]=.95;p[y=="mixed"]=.95
            ps.append(p)
        policy=V.dual_calibrate(ps,[y,y])
        for p in ps:
            z=V.dual_decide(p,policy)
            self.assertTrue(np.array_equal(z,y))
if __name__=="__main__":unittest.main()
