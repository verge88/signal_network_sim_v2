import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v26 as V
class FaultV26Tests(unittest.TestCase):
    def test_selective_decline(self):
        p=np.array([[.55,.25,.10,.05,.05]])
        x=p.copy();x[0,0]*=.4;x/=x.sum(axis=1,keepdims=True)
        a=V.structural_distance(np.sqrt(x),p)
        self.assertGreater(a[0,0],.1)
        self.assertAlmostEqual(a[0,1],0.,places=12)
        np.testing.assert_array_equal(a[0,2:],-1.)
        benign=V.structural_distance(np.sqrt(p),p)
        np.testing.assert_allclose(benign[0,:2],0.,atol=1e-12)
        np.testing.assert_array_equal(benign[0,2:],-1.)
    def test_benign_interpolation(self):
        p=np.array([[.55,.25,.1,.05,.05],[.45,.35,.1,.05,.05]])
        q=V.benign_templates({"A":np.sqrt(p)})["A"]
        np.testing.assert_allclose(q.sum(axis=1),1.)
        z=V.structural_distance(np.sqrt(p.mean(axis=0,keepdims=True)),q)
        np.testing.assert_allclose(z[0,:2],0.,atol=1e-7)
        np.testing.assert_array_equal(z[0,2:],-1.)
        self.assertTrue((V.structural_distance(np.full((1,5),np.nan),q)==-1).all())
    def test_calibration_path(self):
        y=np.repeat(["normal","attack","fault","mixed"],[400,100,100,100]);n=len(y)
        p=np.array([[.05,.05]]*400+[[.95,.1]]*100+[[.1,.95]]*90+[[.05,.05]]*10+[[.95,.95]]*100)
        a=np.full(n,.1);a[(y=="attack")|(y=="mixed")]=.95
        g=np.repeat([0,1,2,3],[400,100,100,100]);role=np.repeat("MME",n);node=np.zeros(n,dtype=int)
        zero=np.zeros(n);v21=(p,zero,zero,zero,a,g)
        v22=(v21,zero,zero,zero,role);v23=(v22,zero,zero,zero,role);v24=(v23,zero,zero,zero,role)
        v25=(v24,(zero,zero,zero),role,node)
        c=zero.copy();c[590:600]=.3
        policy=V.calibrate([(v25,(c,c,c),role,node,y)],[(V.BASE_CAL[0],"standard")])
        z=V.decide(v25,(c,c,c),role,node,policy)
        self.assertEqual(set(z),set(V.NAMES))
        self.assertTrue((z[V.NAMES[1]][590:600]=="normal").all())
        self.assertTrue((z[V.NAMES[4]][590:600]=="uncertain").all())
        self.assertTrue((z[V.NAMES[5]][590:600]=="fault").all())
        for pred in z.values():self.assertFalse((pred[y=="normal"]!="normal").any())
        self.assertTrue((z[V.NAMES[5]][y=="attack"]=="attack").all())
        self.assertTrue((z[V.NAMES[5]][y=="mixed"]=="mixed").all())
    def test_seed_disjoint(self):
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={V.V25.seed_for(r,p) for r in V.V25.RUNS for p in V.V25.PHASES}
        self.assertEqual(len(a),45);self.assertFalse(a&b)
if __name__=="__main__":unittest.main()
