import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v18 as V
class FaultV18Tests(unittest.TestCase):
    def setUp(self):
        self.base=dict(gate=.4,attack_high=.8,fault_high=.8,attack_low=.2,fault_low=.2)
        self.pol=dict(base=self.base,evidence_alert=.5,evidence_cause=.7,
                      reattribute={"attack":.9,"uncertain":.9},tap_mixed=.8)
    def test_retains_hypotheses_and_never_adds_fault_only(self):
        p=np.array([[.9,.1],[.9,.1],[.9,.9],[.1,.9],[.1,.1],[.9,.1]])
        s=np.array([.95,.95,.95,.95,-1.,.75]);a=np.array([.99,-1.,.99,.99,.99,.99])
        z,pending=V.decide(p,s,a,self.pol)
        self.assertEqual(z[V.NAMES[4]].tolist(),["mixed","uncertain","mixed","fault","normal","uncertain"])
        self.assertEqual(pending.tolist(),[False,True,False,False,False,False])
        np.testing.assert_array_equal(z[V.NAMES[4]]=="fault",z[V.NAMES[2]]=="fault")
        ah,fh=V.hypothesis_flags(z[V.NAMES[4]],pending)
        self.assertTrue(ah[1] and fh[1])
        self.assertFalse(ah[5] or fh[5])
    def test_ties_and_off(self):
        p=np.array([[.9,.1],[.9,.1]])
        z,h=V.decide(p,np.array([.95,-1.]),np.array([.8,.99]),self.pol)
        self.assertEqual(z[V.NAMES[4]].tolist(),["uncertain","attack"])
        self.assertEqual(h.tolist(),[True,False])
    def test_tap_unavailable(self):
        class Model:
            def predict_proba(self,x):
                self.rows=len(x)
                return np.repeat([[.1,.9]],len(x),axis=0)
        x=pd.DataFrame({c:[1.,1.,1.] for c in V.TAP_COLS})
        x["tap_available"]=[0.,1.,0.];m=Model()
        np.testing.assert_array_equal(V.tap_score(m,x),[-1.,.9,-1.])
        self.assertEqual(m.rows,1)
        self.assertTrue(all(c.startswith("tap_") for c in V.TAP_COLS))
    def test_calibration_budget(self):
        p=np.array([[.01,.01]]*400+[[.95,.1]]*400+[[.1,.95]]*400+[[.95,.95]]*400)
        y=np.repeat(["normal","attack","fault","mixed"],400)
        s=np.zeros(len(y));s[400:405]=.9;s[800:1200]=.95;s[1200:1205]=.99
        a=np.full(len(y),.99);pol=V.calibrate([(p,s,a,y)])
        z,h=V.decide(p,s,a,pol)
        for k in ("normal","attack","fault"):
            g=y==k
            self.assertLessEqual(np.mean((z[V.NAMES[4]][g]=="mixed")&(z[V.NAMES[2]][g]!="mixed")),.01+1e-12)
    def test_seeds_disjoint(self):
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={V.Prior.seed_for(r,p) for r in V.Prior.RUNS for p in V.Prior.PHASES}
        self.assertEqual(len(a),35);self.assertFalse(a&b)
if __name__=="__main__":unittest.main()
