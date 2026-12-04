import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v3 as V
import diameter_fault_diagnosis as P
class FaultV3Tests(unittest.TestCase):
    def test_seed_protocol(self):
        seen=[]
        for r in V.RUNS:
            a=[V.seed_for(r,p) for p in V.TRAIN+V.CAL]
            b=[V.seed_for(r,p) for p in V.TEST]
            self.assertEqual(len(set(a+b)),6)
            self.assertEqual(b[0],b[1])
            seen+=a+b[:1]
            for seed in a+b[:1]:
                cfg=P.S.SimulationConfig(seed=seed,duration_hours=P.HOURS)
                self.assertEqual(len(P.schedule(cfg)[0]),26)
        self.assertEqual(len(set(seen)),30)
    def test_dynamics(self):
        d=pd.DataFrame(dict(node_id=np.repeat([1,2],50),interval=np.tile(np.arange(50),2),cu_delivered=1,integrity_check=1))
        for c in P.REPORT:d[c]=1.
        x=V.dynamics(d);self.assertEqual(len(x.columns),16)
        self.assertAlmostEqual(x.loc[25,"dyn_counts_stable30"],1.)
        self.assertTrue(x.loc[50].isna().all())
        q=d.copy();q.loc[q.interval>=40,"obs_total_messages"]=10.
        pd.testing.assert_frame_equal(x.loc[d.interval<40],V.dynamics(q).loc[d.interval<40])
        q=d.copy();q.loc[20:24,"cu_delivered"]=0
        z=V.dynamics(q)
        self.assertTrue(z.loc[20:24].isna().all().all())
        self.assertTrue(np.isnan(z.loc[25,"dyn_counts"]))
        q=d.copy();q["fault_type"]="made_up";q["attack_type"]="made_up"
        pd.testing.assert_frame_equal(x,V.dynamics(q))
if __name__=="__main__":unittest.main()
