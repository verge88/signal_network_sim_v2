import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v6 as V
import diameter_fault_diagnosis as P
class FaultV6Tests(unittest.TestCase):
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
        self.assertNotIn("fast",[V.condition(p) for p in V.TRAIN+V.CAL])
    def test_sensor(self):
        traffic={k:100 for k in V.COUNTS};traffic["inbound_outbound_ratio"]=1.
        a=V.SampledTap(345);b=V.SampledTap(345)
        normal=[];weak=[]
        c=V.SampledTap(345,rate=.05,weak=True)
        for t in range(500):
            x=a.measure(7,traffic);y=b.measure(7,traffic)
            np.testing.assert_allclose(list(x.values()),list(y.values()),equal_nan=True)
            normal.append(x["sample_count"]);weak.append(c.measure(7,traffic)["sample_count"])
            if np.isfinite(x["total"]):
                self.assertAlmostEqual(x["total"],sum(x[k] for k in V.FIELDS[1:6]))
        self.assertLess(np.nanmean(weak),np.nanmean(normal))
        self.assertGreater(np.isnan(weak).mean(),np.isnan(normal).mean())
    def test_tap_does_not_change_base_simulator(self):
        cfg=P.S.SimulationConfig(seed=1234,duration_hours=.25)
        sim=P.FaultSimulator(cfg,[],[],[]);sim.run()
        cfg2=P.S.SimulationConfig(seed=1234,duration_hours=.25)
        tap=V.TapSimulator(cfg2,[],[],[]);tap.run()
        a=sim.to_dataframe();b=tap.to_dataframe()
        pd.testing.assert_frame_equal(a,b[a.columns])
        self.assertTrue(b.tap_total.notna().any())
    def test_features(self):
        d=pd.DataFrame(dict(node_id=np.repeat([1,2],80),interval=np.tile(np.arange(80),2),cu_delivered=1,integrity_check=1))
        for k in P.REPORT:d[k]=100.
        for prefix in ("tap_","weak_"):
            for k in V.FIELDS:d[prefix+k]=100.
        x=V.tap_features(d)
        self.assertEqual(len(x.columns),37)
        self.assertEqual(x.loc[30,"res_total"],0.)
        q=d.copy();q.loc[30,"cu_delivered"]=0
        z=V.tap_features(q)
        self.assertTrue(np.isnan(z.loc[30,"res_total"]))
        self.assertEqual(z.loc[30,"res_comparable"],0.)
        q=d.copy();q.loc[q.interval>=60,"tap_total"]=200.
        pd.testing.assert_frame_equal(x.loc[d.interval<60],V.tap_features(q).loc[d.interval<60])
        q=d.copy();q["gt_total_messages"]=9999;q["fault_type"]="fake";q["attack_type"]="fake"
        pd.testing.assert_frame_equal(x,V.tap_features(q))
        self.assertEqual(list(x.columns),list(V.tap_features(d,True).columns))
if __name__=="__main__":unittest.main()
