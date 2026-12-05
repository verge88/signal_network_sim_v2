import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_expanded as V
class ExpandedFPRTests(unittest.TestCase):
    def test_persistence(self):
        v=np.array([.8,.8,.8,.1,.8,.8,.8])
        g=np.array([0,0,0,0,1,1,1])
        q=V.persistence(v,g)
        self.assertTrue(np.isneginf(q[0:2]).all())
        self.assertAlmostEqual(q[2],.8)
        self.assertAlmostEqual(q[3],.1)
        self.assertTrue(np.isneginf(q[4:6]).all())
        self.assertAlmostEqual(q[6],.8)
        for i in range(1,len(v)+1):np.testing.assert_array_equal(V.persistence(v[:i],g[:i]),q[:i])
    def test_baseline_recalibration(self):
        n=1000;y=np.repeat(["normal","attack","fault","mixed"],[n,100,100,100])
        p=np.array([[.1,.1]]*n+[[.95,.1]]*100+[[.1,.95]]*100+[[.95,.95]]*100)
        p[:20,1]=.7
        inherited=dict(attack_gate=.5,fault_gate=.5,attack_high=.6,fault_high=.6,attack_low=.2,fault_low=.2)
        original=dict(previous=dict(previous=dict(split=inherited)),cause=.2,attack_max=.35)
        margin=np.zeros(len(y));margin[:15]=.3
        b=dict(cause=y,p=p,margin=margin,confirmed=margin,tap=np.zeros(len(y)),joint=np.zeros(len(y)))
        pol=V.fit_baseline([b],original,.0035,.002)
        z=V.baseline_predict(b,pol)
        self.assertLessEqual(np.mean(z[y=="normal"]!="normal"),.0035)
        for k in ("attack","fault","mixed"):self.assertTrue((z[y==k]==k).all())
    def test_new_seeds(self):
        cal={V.seed("cal",f,r,i) for f in V.FAMILIES for r in (1,2) for i in range(3)}
        tst={V.seed("test",f,r,i) for f in V.FAMILIES for r in V.REPEATS for i in range(3)}
        self.assertEqual(len(cal),30);self.assertEqual(len(tst),150);self.assertFalse(cal&tst)
        self.assertFalse(tst&{V.Old.seed("test",f,r,i) for f in V.FAMILIES for r in V.Old.REPEATS for i in range(3)})
if __name__=="__main__":unittest.main()
