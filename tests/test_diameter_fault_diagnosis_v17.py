import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v17 as V
class FaultV17Tests(unittest.TestCase):
    def test_strong_evidence_can_resolve_abstention(self):
        p=np.array([[.9,.1],[.9,.1],[.5,.5],[.9,.9],[.1,.1],[.1,.1]])
        s=np.array([.95,.75,.95,.95,-1.,.95])
        base=dict(gate=.4,attack_high=.8,fault_high=.8,attack_low=.2,fault_low=.2)
        policy=dict(base=base,evidence_alert=.5,evidence_cause=.7,
                    reattribute={"attack":.9,"uncertain":.9})
        z=V.decide(p,s,policy)
        self.assertEqual(z[V.NAMES[2]].tolist(),["uncertain","uncertain","fault","mixed","normal","fault"])
        self.assertEqual(z[V.NAMES[3]].tolist(),["fault","uncertain","fault","mixed","normal","fault"])
        np.testing.assert_array_equal(z[V.NAMES[3]]=="normal",z[V.NAMES[2]]=="normal")
    def test_off_and_ties(self):
        p=np.array([[.9,.1],[.9,.1]])
        base=dict(gate=.4,attack_high=.8,fault_high=.8,attack_low=.2,fault_low=.2)
        policy=dict(base=base,evidence_alert=.5,evidence_cause=.7,
                    reattribute={"attack":.9,"uncertain":.9})
        z=V.decide(p,np.array([.9,-1.]),policy)
        self.assertEqual(z[V.NAMES[3]].tolist(),["uncertain","attack"])
    def test_calibration_budget(self):
        p=np.array([[.01,.01]]*400+[[.95,.1]]*400+[[.1,.95]]*400+[[.95,.95]]*400)
        y=np.repeat(["normal","attack","fault","mixed"],400)
        s=np.zeros(len(y));s[400:405]=.9;s[800:1200]=.95;s[1200:1205]=.99
        pol=V.calibrate([(p,s,y)])
        z=V.decide(p,s,pol)
        for k in ("attack","mixed"):
            g=y==k
            self.assertLessEqual(np.mean((z[V.NAMES[3]][g]=="fault")&(z[V.NAMES[2]][g]!="fault")),.01+1e-12)
    def test_fresh_seeds(self):
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={V.Old.seed_for(r,p) for r in V.Old.RUNS for p in V.Old.PHASES}
        self.assertEqual(len(a),35);self.assertFalse(a&b)
if __name__=="__main__":unittest.main()
