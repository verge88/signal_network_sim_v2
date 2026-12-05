import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v22 as V
class FaultV22Tests(unittest.TestCase):
    def test_composition_causal_and_normalized(self):
        x=np.repeat([[55.,25.,10.,5.,5.]],12,axis=0);w=np.full(12,100.);g=np.repeat([0,1],6)
        z=V.compositions(x,w,g)
        self.assertTrue(np.isnan(z[:3]).all())
        np.testing.assert_allclose(z[3,0],np.sqrt([.55,.25,.1,.05,.05]))
        self.assertTrue(np.isnan(z[6:9]).all())
        for n in (4,7,10):
            np.testing.assert_allclose(V.compositions(x[:n],w[:n],g[:n]),z[:n],equal_nan=True)
        w[5]=0;self.assertTrue(np.isnan(V.compositions(x,w,g)[5]).all())
    def test_multimodal_distance(self):
        a=np.sqrt([.55,.25,.1,.05,.05]);b=np.sqrt([.45,.35,.1,.05,.05])
        c=np.sqrt([.15,.5,.15,.1,.1])
        x=np.array([[a,b,c],[a,b,c],[a,b,c]])
        z=V.distances(x,np.array(["MME","MME","unseen"]),{"MME":np.array([a,b])})
        np.testing.assert_allclose(z[:2,:2],0.,atol=1e-12)
        self.assertTrue((z[:2,2]>.1).all())
        self.assertTrue((z[2]==-1).all())
    def test_role_gates_and_preservation(self):
        z=np.array(["normal","normal","normal","attack","mixed"])
        c=np.array([.3,.3,.9,.9,.9]);t=np.full(5,-1.)
        role=np.array(["A","B","unknown","A","A"])
        out=V.profile_alert(z,c,t,role,dict(cu={"A":.2,"B":.4},tap={}))
        self.assertEqual(out.tolist(),["uncertain","normal","normal","attack","mixed"])
    def test_calibrate_decide_full_path(self):
        y=np.repeat(["normal","attack","fault","mixed"],[400,100,100,100])
        p=np.array([[.05,.05]]*400+[[.95,.1]]*100+[[.1,.95]]*90+[[.05,.05]]*10+[[.95,.95]]*100)
        n=len(y);c=np.zeros(n);t=np.zeros(n);j=np.zeros(n)
        c[590:600]=t[590:600]=j[590:600]=.4
        a=np.full(n,.1);a[(y=="attack")|(y=="mixed")]=.95
        group=np.repeat([0,1,2,3],[400,100,100,100])
        old=(p,np.zeros(n),np.zeros(n),np.zeros(n),a,group)
        role=np.repeat("MME",n)
        policy=V.calibrate([(old,c,t,j,role,y)],[(V.BASE_CAL[0],"standard")])
        z=V.decide(old,c,t,j,role,policy)
        self.assertEqual(set(z),set(V.NAMES))
        self.assertTrue((z[V.NAMES[1]][590:600]=="normal").all())
        self.assertTrue((z[V.NAMES[3]][590:600]=="uncertain").all())
        self.assertTrue((z[V.NAMES[4]][590:600]=="fault").all())
        self.assertTrue((z[V.NAMES[4]][y=="attack"]=="attack").all())
        self.assertTrue((z[V.NAMES[4]][y=="mixed"]=="mixed").all())
        for pred in z.values():self.assertFalse((pred[y=="normal"]!="normal").any())
    def test_fresh_seeds(self):
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={V.Old.seed_for(r,p) for r in V.Old.RUNS for p in V.Old.PHASES}
        self.assertEqual(len(a),45);self.assertFalse(a&b)
if __name__=="__main__":unittest.main()
