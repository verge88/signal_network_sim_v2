import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v5 as V
import diameter_fault_diagnosis as P
class FaultV5Tests(unittest.TestCase):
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
    def test_weights(self):
        d=pd.DataFrame(dict(attack_type=["none"]*5+["node_compromise"]*6,
            fault_type=["none"]*11,world=[0]*11,episode_id=[-1]*5+[1]+[2]*5))
        y=d.attack_type.ne("none").to_numpy()
        w=V.subtype_weights(d,y)
        self.assertTrue(np.all(w>0))
        self.assertAlmostEqual(w[y].sum(),len(y)/2)
        self.assertAlmostEqual(w[~y].sum(),len(y)/2)
        self.assertGreater(w[5],w[6])
    def test_decisions(self):
        p=np.array([[.1,.1],[.9,.2],[.2,.9],[.6,.6],[.8,.4]])
        policy=dict(gate=.4,attack_high=.7,fault_high=.7,attack_low=.3,fault_low=.3,mixed_attack=.55,mixed_fault=.55)
        self.assertEqual(V.decide(p,policy).tolist(),["normal","attack","fault","mixed","uncertain"])
    def test_calibration(self):
        d=pd.DataFrame(dict(cause=["normal"]*200+["attack"]*60+["fault"]*60+["mixed"]*30,
            attack_type=["none"]*200+["node_compromise"]*30+["signaling_dos"]*30+["none"]*60+["node_compromise"]*30,
            fault_type=["none"]*260+["report_cache_stall"]*30+["service_overload"]*30+["report_cache_stall"]*30))
        p=np.full((len(d),2),.05)
        p[d.cause.eq("attack")]=[.95,.05];p[d.cause.eq("fault")]=[.05,.95];p[d.cause.eq("mixed")]=[.8,.8]
        policy=V.calibrate([p,p,p],[d,d,d])
        np.testing.assert_array_equal(V.decide(p,policy),d.cause.to_numpy())
    def test_conflict(self):
        d=pd.DataFrame(dict(episode_id=[0]*6+[1]*3))
        z=np.array(["attack"]*3+["fault"]*3+["fault"]*3)
        e=[dict(episode=0,cause="attack",correct=True),dict(episode=1,cause="fault",correct=True)]
        V.episode_conflict(d,z,e)
        self.assertTrue(e[0]["wrong_confirmed"])
        self.assertFalse(e[0]["exclusive_correct"])
        self.assertTrue(e[1]["exclusive_correct"])
if __name__=="__main__":unittest.main()
