import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v24 as V
class FaultV24Tests(unittest.TestCase):
    def test_split_gate_independent(self):
        p=np.array([[.4,.4],[.9,.1],[.1,.7],[.9,.9],[.1,.5]])
        pol=dict(attack_gate=.8,fault_gate=.6,attack_high=.65,fault_high=.65,attack_low=.2,fault_low=.2)
        self.assertEqual(V.split_decide(p,pol).tolist(),["normal","attack","fault","mixed","normal"])
    def test_profile_preserves_parent(self):
        z=np.array(["normal","normal","normal","attack","mixed","fault"])
        c=np.array([.3,.3,-1.,.9,.9,.9]);t=np.full(6,-1.);j=np.array([.3,.1,-1.,.9,.9,.9])
        role=np.array(["A","B","A","A","A","A"])
        out=V.profile_alert(z,c,t,j,role,dict(profile={"cu":{"A":.5,"B":.5},"tap":{},"joint":{"A":.2,"B":.2}}))
        self.assertEqual(out.tolist(),["uncertain","normal","normal","attack","mixed","fault"])
    def test_full_calibration_path(self):
        y=np.repeat(["normal","attack","fault","mixed"],[400,100,100,100]);n=len(y)
        p=np.array([[.05,.05]]*400+[[.95,.1]]*100+[[.1,.95]]*90+[[.05,.05]]*10+[[.95,.95]]*100)
        a=np.full(n,.1);a[(y=="attack")|(y=="mixed")]=.95
        g=np.repeat([0,1,2,3],[400,100,100,100]);role=np.repeat("MME",n)
        zero=np.zeros(n);v21=(p,zero,zero,zero,a,g)
        v22=(v21,zero,zero,zero,role);v23=(v22,zero,zero,zero,role)
        c=zero.copy();c[590:600]=.5
        policy=V.calibrate([(v23,c,c,c,role,y)],[(V.BASE_CAL[0],"standard")])
        z=V.decide(v23,c,c,c,role,policy)
        self.assertEqual(set(z),set(V.NAMES))
        self.assertTrue((z[V.NAMES[3]][590:600]=="normal").all())
        self.assertTrue((z[V.NAMES[4]][590:600]=="uncertain").all())
        self.assertTrue((z[V.NAMES[5]][590:600]=="fault").all())
        for pred in z.values():self.assertFalse((pred[y=="normal"]!="normal").any())
        self.assertTrue((z[V.NAMES[5]][y=="attack"]=="attack").all())
        self.assertTrue((z[V.NAMES[5]][y=="mixed"]=="mixed").all())
    def test_seed_disjoint(self):
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={V.V23.seed_for(r,p) for r in V.V23.RUNS for p in V.V23.PHASES}
        self.assertEqual(len(a),45);self.assertFalse(a&b)
if __name__=="__main__":unittest.main()
