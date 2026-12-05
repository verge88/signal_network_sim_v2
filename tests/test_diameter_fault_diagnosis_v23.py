import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v23 as V
class FaultV23Tests(unittest.TestCase):
    def test_selective_decline_vs_common_load(self):
        x=np.repeat([[.55,.25,.1,.05,.05]],180,axis=0)
        rate=np.full(180,1000.);w=rate.copy();g=np.zeros(180,dtype=int)
        rate[130:140]=500.;w[130:140]=500.
        x[145:155]=[.2,.5,.15,.1,.05];rate[145:155]=600.;w[145:155]=600.
        z=V.local_contrast(x,rate,w,g)
        self.assertTrue(np.all(z[:39]==-1.))
        self.assertAlmostEqual(z[139,0,0],0.,places=8)
        self.assertGreater(z[151,0,0],.5)
        for n in (80,132,152):
            np.testing.assert_allclose(V.local_contrast(x[:n],rate[:n],w[:n],g[:n]),z[:n])
        g[145:]=1;self.assertTrue(np.all(V.local_contrast(x,rate,w,g)[145:]==-1.))
    def test_missing_and_ties(self):
        x=np.repeat([[.55,.25,.1,.05,.05]],140,axis=0);w=np.full(140,1000.)
        w[-1]=0.
        self.assertTrue(np.all(V.local_contrast(x,np.full(140,1000.),w,np.zeros(140,dtype=int))[-1]==-1.))
        z=V.with_alert(np.array(["normal","normal","attack","mixed"]),np.array([.5,.4,.9,.9]),.4)
        self.assertEqual(z.tolist(),["uncertain","normal","attack","mixed"])
    def test_full_calibration_path(self):
        y=np.repeat(["normal","attack","fault","mixed"],[400,100,100,100]);n=len(y)
        p=np.array([[.05,.05]]*400+[[.95,.1]]*100+[[.1,.95]]*90+[[.05,.05]]*10+[[.95,.95]]*100)
        a=np.full(n,.1);a[(y=="attack")|(y=="mixed")]=.95
        g=np.repeat([0,1,2,3],[400,100,100,100]);role=np.repeat("MME",n)
        zero=np.zeros(n);old21=(p,zero,zero,zero,a,g)
        old22=(old21,zero,zero,zero,role)
        c=zero.copy();c[590:600]=.5
        policy=V.calibrate([(old22,c,c,c,role,y)],[(V.BASE_CAL[0],"standard")])
        z=V.decide(old22,c,c,c,role,policy)
        self.assertEqual(set(z),set(V.NAMES))
        self.assertTrue((z[V.NAMES[2]][590:600]=="normal").all())
        self.assertTrue((z[V.NAMES[3]][590:600]=="uncertain").all())
        self.assertTrue((z[V.NAMES[4]][590:600]=="uncertain").all())
        self.assertTrue((z[V.NAMES[5]][590:600]=="fault").all())
        for pred in z.values():self.assertFalse((pred[y=="normal"]!="normal").any())
        self.assertTrue((z[V.NAMES[5]][y=="attack"]=="attack").all())
        self.assertTrue((z[V.NAMES[5]][y=="mixed"]=="mixed").all())
    def test_seed_disjoint(self):
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={V.Old.seed_for(r,p) for r in V.Old.RUNS for p in V.Old.PHASES}
        self.assertEqual(len(a),45);self.assertFalse(a&b)
if __name__=="__main__":unittest.main()
