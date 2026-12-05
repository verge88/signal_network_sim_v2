import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v25 as V
class FaultV25Tests(unittest.TestCase):
    def test_tail_ties_missing(self):
        ref=np.repeat([0.,.1,.2],100)
        z=V.tail_scores(np.array([-1.,0.,.1,.2,.3]),ref)
        self.assertEqual(z[0],-1.)
        self.assertEqual(z[1],0.)
        self.assertTrue(np.all(np.diff(z)>0))
        self.assertTrue(np.all(V.tail_scores(np.array([.3]),[])==-1))
    def test_persistent_causal_reset(self):
        x=np.array([0.,0.,4.,0.,0.,4.,4.,4.,-1.,4.,4.,4.])
        g=np.array([0]*9+[1]*3)
        z=V.persistent(x,g)
        self.assertEqual(z[2],0.)
        self.assertEqual(z[7],4.)
        self.assertEqual(z[8],-1.)
        self.assertEqual(z[9],-1.)
        for n in range(1,len(x)+1):
            np.testing.assert_allclose(V.persistent(x[:n],g[:n]),z[:n])
    def test_calibration_path(self):
        y=np.repeat(["normal","attack","fault","mixed"],[400,100,100,100]);n=len(y)
        p=np.array([[.05,.05]]*400+[[.95,.1]]*100+[[.1,.95]]*90+[[.05,.05]]*10+[[.95,.95]]*100)
        a=np.full(n,.1);a[(y=="attack")|(y=="mixed")]=.95
        g=np.repeat([0,1,2,3],[400,100,100,100]);role=np.repeat("MME",n)
        zero=np.zeros(n);v21=(p,zero,zero,zero,a,g)
        v22=(v21,zero,zero,zero,role);v23=(v22,zero,zero,zero,role);v24=(v23,zero,zero,zero,role)
        c=zero.copy();c[590:600]=3.
        # one normal node has a rare false positive; per-node constraint
        # can only increase a role threshold.
        node=np.zeros(n,dtype=int)
        policy=V.calibrate([(v24,(c,c,c),role,node,y)],[(V.BASE_CAL[0],"standard")])
        z=V.decide(v24,(c,c,c),role,node,policy)
        self.assertEqual(set(z),set(V.NAMES))
        self.assertTrue((z[V.NAMES[2]][590:600]=="normal").all())
        self.assertTrue((z[V.NAMES[4]][590:600]=="uncertain").all())
        self.assertTrue((z[V.NAMES[6]][590:600]=="fault").all())
        for pred in z.values():self.assertFalse((pred[y=="normal"]!="normal").any())
        self.assertTrue((z[V.NAMES[6]][y=="attack"]=="attack").all())
        self.assertTrue((z[V.NAMES[6]][y=="mixed"]=="mixed").all())
    def test_seed_disjoint(self):
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={V.V24.seed_for(r,p) for r in V.V24.RUNS for p in V.V24.PHASES}
        self.assertEqual(len(a),45);self.assertFalse(a&b)
if __name__=="__main__":unittest.main()
