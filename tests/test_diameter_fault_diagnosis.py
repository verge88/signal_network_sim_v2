import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis as D

class FaultTests(unittest.TestCase):
    def test_schedule(self):
        seeds=[]
        for run in D.RUNS:
            for phase in D.PHASES:
                cfg=D.S.SimulationConfig(seed=D.seed_for(run,phase),duration_hours=D.HOURS)
                events,attacks,normal=D.schedule(cfg)
                seeds.append(cfg.seed)
                self.assertEqual(len(events),26)
                self.assertEqual(len(attacks),14)
                self.assertEqual(len(normal),8)
                for i,e in enumerate(events):
                    for f in events[i+1:]:
                        if e.node==f.node:self.assertTrue(e.stop<=f.start or f.stop<=e.start)
        self.assertEqual(len(set(seeds)),20)

    def test_observation_and_recovery(self):
        cfg=D.S.SimulationConfig(seed=1234,duration_hours=.5)
        attack=D.S.AttackScenario(D.S.AttackType.NODE_COMPROMISE,[7],20,35,5.)
        events=[D.Event(0,7,20,35,attack.attack_type.value),
                D.Event(1,8,20,45,fault="report_cache_stall"),
                D.Event(2,9,20,45,fault="processing_slowdown"),
                D.Event(3,10,20,45,fault="transport_degradation"),
                D.Event(4,11,20,45,fault="service_overload")]
        sim=D.FaultSimulator(cfg,events,[attack],[]);sim.run()
        d=sim.to_dataframe().sort_values(["node_id","interval"]).reset_index(drop=True)
        D.validate_compromise_state(d)
        self.assertTrue(d.loc[d.node_id.eq(7)&d.interval.ge(35),"is_compromised"].eq(0).all())
        slow=d[d.node_id.eq(9)&d.interval.between(20,44)&d.cu_delivered.eq(1)]
        self.assertGreater(len(slow),0)
        self.assertGreater(float(slow.cu_rtt_delay_ms.median()),20)
        normal=d[d.node_id.eq(9)&d.interval.ge(45)&d.cu_delivered.eq(1)]
        self.assertLess(float(normal.cu_rtt_delay_ms.median()),float(slow.cu_rtt_delay_ms.median()))
        cached=d[d.node_id.eq(8)&d.interval.between(20,44)&d.cu_delivered.eq(1)]
        self.assertGreater(len(cached),5)
        self.assertEqual(len(cached[list(D.PROFILE_COLUMNS)].drop_duplicates()),1)
        x=D.features(d)
        q=d.copy()
        q["attack_type"]="arbitrary";q["fault_type"]="arbitrary";q["is_compromised"]=999;q["gt_total_messages"]=999
        pd.testing.assert_frame_equal(x,D.features(q))
        q=d.copy();q.loc[q.interval>=60,"obs_total_messages"]=999999
        pd.testing.assert_frame_equal(x.loc[d.interval<60],D.features(q).loc[d.interval<60])
        missing=d.copy();missing.loc[0,"cu_delivered"]=0
        self.assertTrue(D.features(missing).loc[0,list(D.REPORT)].isna().all())
        self.assertEqual(sim.cu_engine.cu.processing_delay_ms,2.0)

    def test_thresholds(self):
        p=np.array([[.9,.05,.04,.01],[.05,.45,.45,.05],[.02,.92,.05,.01],[.01,.04,.92,.03],[.01,.02,.02,.95]])
        policy=dict(anomaly=.2,cause=dict(attack=.8,fault=.8,mixed=.8))
        self.assertEqual(D.decide(p,policy).tolist(),["normal","uncertain","attack","fault","mixed"])
        y=np.array(["normal"]*100+["fault"]*10)
        v=np.arange(len(y))/len(y)
        cut=D.anomaly_threshold(v,y,.01)
        self.assertLessEqual(np.mean(v[:100]>cut),.01)

if __name__=="__main__":unittest.main()
