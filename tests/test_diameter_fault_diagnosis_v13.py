import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v13 as V
class FaultV13Tests(unittest.TestCase):
    def test_strict_quantile_ties(self):
        x=np.repeat(.5,1000);x[-2:]=.9
        th=V.threshold(x)
        self.assertEqual(th,.5)
        self.assertLessEqual(np.mean(x>th),V.BUDGET)
    def test_role_gate_and_unknown_fallback(self):
        y=np.array(["normal"]*2000)
        role=np.array(["HSS"]*1000+["MME"]*1000)
        p=np.column_stack([np.r_[np.linspace(0,.8,1000),np.linspace(0,.3,1000)],np.zeros(2000)])
        base=dict(gate=.2,attack_high=.1,fault_high=.1,attack_low=.05,fault_low=.05)
        g=V.fit_gates([(p,y,role)],base)
        self.assertGreater(g["role_gates"]["HSS"],g["role_gates"]["MME"])
        pred=V.decide(p,role,base,g)
        for k in ("HSS","MME"):self.assertLessEqual(np.mean(pred[V.NAMES[2]][role==k]!="normal"),V.BUDGET)
        p=np.array([[.4,0.]])
        pred=V.decide(p,np.array(["unknown"]),base,g)
        self.assertEqual(pred[V.NAMES[2]].tolist(),pred[V.NAMES[1]].tolist())
    def test_low_support_falls_back(self):
        p=np.array([[.5,0.]]*301+[[.9,0.]])
        y=np.repeat("normal",302);role=np.array(["A"]*301+["B"])
        g=V.fit_gates([(p,y,role)],dict(gate=.2))
        self.assertEqual(g["role_gates"]["B"],g["global_gate"])
    def test_no_new_alerts_or_relabel(self):
        base=dict(gate=.4,attack_high=.6,fault_high=.6,attack_low=.3,fault_low=.3)
        p=np.array([[.2,.1],[.7,.1],[.1,.9],[.8,.8],[.5,.5]])
        r=V.decide(p,np.repeat("A",5),base,dict(global_gate=.75,role_gates={"A":.65}))
        self.assertEqual(r[V.NAMES[0]].tolist(),["normal","attack","fault","mixed","uncertain"])
        self.assertEqual(r[V.NAMES[1]].tolist(),["normal","normal","fault","mixed","normal"])
        self.assertEqual(r[V.NAMES[2]].tolist(),["normal","attack","fault","mixed","normal"])
    def test_seeds_disjoint(self):
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={V.L.seed_for(r,p) for r in V.L.RUNS for p in V.L.PHASES}
        self.assertEqual(len(a),90);self.assertFalse(a&b)
        self.assertEqual(V.condition("cal_extra_inter"),"intermittent")
        self.assertEqual(V.condition("cal_extra_nominal"),"nominal")
if __name__=="__main__":unittest.main()
