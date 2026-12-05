import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_fpr as V
class RobustFPRTests(unittest.TestCase):
    def batch(self,shift):
        y=np.repeat(["normal","fault","attack","mixed"],[1000,100,100,100])
        base=np.repeat(["normal","normal","attack","mixed"],[1000,100,100,100]).astype(object)
        base[:2]="uncertain"
        f=np.r_[np.linspace(0,.3+shift,1000),np.repeat(.99,100),np.zeros(200)]
        c=np.r_[np.linspace(0,.2+shift,1000),np.repeat(.98,100),np.zeros(200)]
        return dict(cause=y,base=base,fault=f,collapse=c,persistent_collapse=c,mixed=np.zeros(len(y)),
                    collapse_truth=y=="fault",episode=np.where(y=="fault",1,-1))
    def test_per_view_not_pooled(self):
        bs=[self.batch(0.),self.batch(.5)]
        p=V.calibrate(bs,.006,dict(mixed_method="mixed",mixed_gate=.9))
        for b in bs:
            z=V.predict(b,p)
            self.assertLessEqual(np.mean(z[b["cause"]=="normal"]!="normal"),.006)
            self.assertTrue((z[b["cause"]=="fault"]=="fault").all())
            self.assertTrue((z[b["cause"]=="attack"]=="attack").all())
    def test_baseline_over_cap_disclosed(self):
        b=self.batch(0.);b["base"][:9]="uncertain"
        p=V.calibrate([b],.006,dict(mixed_method="mixed",mixed_gate=.9))
        self.assertEqual(p["cal_baseline_over_cap"],1)
        self.assertAlmostEqual(p["cal_max_fpr"],.009)
    def test_seed_separation(self):
        cal={V.seed("cal",f,0,i) for f in V.FAMILIES for i in range(3)}
        tst={V.seed("test",f,r,i) for f in V.FAMILIES for r in V.REPEATS for i in range(3)}
        self.assertEqual(len(cal),15);self.assertEqual(len(tst),45);self.assertFalse(cal&tst)
if __name__=="__main__":unittest.main()
