import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v7 as V
import diameter_fault_diagnosis as P
class FaultV7Tests(unittest.TestCase):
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
        self.assertNotIn("mid",V.TRAIN_MODES)
    def test_route_causal(self):
        d=pd.DataFrame(dict(node_id=[1]*25+[2]*3,interval=list(range(25))+[0,1,2]))
        x=pd.DataFrame(dict(tap_available=[0]*15+[1]*10+[1,0,1]))
        mask=V.routing(d,x)
        self.assertFalse(mask[15])
        self.assertTrue(mask[24])
        self.assertTrue(mask[25])
        self.assertFalse(mask[26])
        q=x.copy();q.loc[20:,"tap_available"]=0
        np.testing.assert_array_equal(mask[:20],V.routing(d,q)[:20])
        p=np.tile([.1,.2],(len(d),1));r=np.tile([.8,.9],(len(d),1))
        z=V.route(p,r,mask)
        np.testing.assert_array_equal(z[~mask],p[~mask])
        np.testing.assert_array_equal(z[mask],r[mask])
    def test_view_off(self):
        d=pd.DataFrame(dict(node_id=[1]*80,interval=np.arange(80),cu_delivered=1,integrity_check=1))
        for k in P.REPORT:d[k]=100.
        for prefix in ("tap_","weak_","mid_"):
            for k in V.S.FIELDS:d[prefix+k]=100.
        x=pd.DataFrame({"base":np.arange(80)})
        a=V.view(d,x,"standard");b=V.view(d,x,"off")
        self.assertEqual(list(a.columns),list(b.columns))
        self.assertEqual(len(b.columns),38)
        self.assertFalse(V.routing(d,b).any())
        self.assertTrue(b.tap_total.isna().all())
        self.assertTrue(b.res_total.isna().all())
        pd.testing.assert_series_equal(x.base,b.base)
if __name__=="__main__":unittest.main()
