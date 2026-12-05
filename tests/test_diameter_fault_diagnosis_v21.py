import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v21 as V
class FaultV21Tests(unittest.TestCase):
    def test_smoothing_and_support(self):
        x=np.array([[.2,.5,.15,.1,.05]]*8+[[.55,.25,.1,.05,.05]]*8)
        center=np.repeat([[.55,.25,.1,.05,.05]],16,axis=0)
        w=np.full(16,100.);g=np.repeat([0,1],8)
        z=V.share_deficits(x,w,g,center)
        self.assertTrue(np.all(z[:3]==-1))
        self.assertAlmostEqual(z[3,0,0],(.55-(400*.2+50*.55)/450)/.55)
        self.assertTrue(np.all(z[8:11]==-1))
        for end in (4,8,11,14):
            np.testing.assert_array_equal(V.share_deficits(x[:end],w[:end],g[:end],center[:end]),z[:end])
        w[5]=0.;self.assertTrue(np.all(V.share_deficits(x,w,g,center)[5]==-1))
    def test_confirmation(self):
        z=np.array(["attack","normal","attack","fault","mixed","attack","attack","attack"],dtype=object)
        g=np.array([1]*5+[2]*3)
        v=V.confirm(z,g)
        self.assertEqual(v.tolist(),["normal","normal","normal","fault","mixed","normal","normal","attack"])
        for n in range(1,len(z)+1):
            np.testing.assert_array_equal(V.confirm(z[:n],g[:n]),v[:n])
    def test_separate_channel_gates(self):
        base=dict(gate=.4,attack_high=.8,fault_high=.8,attack_low=.2,fault_low=.2)
        pol=dict(base=base,robust=dict(base,gate=.6),cu=.4,tap=.7,cause=.5,attack_max=.35)
        p=np.array([[.1,.1]]*4+[[.9,.1]]*3+[[.1,.1]])
        c=np.array([.5,-1.,.4,-1.,0.,0.,.9,.9])
        t=np.array([-1.,.8,.7,-1.,0.,0.,.9,.9])
        j=np.array([-1.,-1.,.4,-1.,0.,0.,.9,.9])
        a=np.array([-1.,.1,.1,-1.,.1,.1,.1,.1])
        g=np.zeros(len(p),dtype=int)
        z=V.decide(p,c,t,j,a,g,pol)
        self.assertEqual(z[V.NAMES[3]].tolist(),["uncertain","uncertain","normal","normal","normal","normal","attack","uncertain"])
        self.assertEqual(z[V.NAMES[4]].tolist(),["uncertain","uncertain","normal","normal","normal","normal","attack","fault"])
    def test_fresh_seeds(self):
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={V.Old.seed_for(r,p) for r in V.Old.RUNS for p in V.Old.PHASES}
        self.assertEqual(len(a),45);self.assertFalse(a&b)
if __name__=="__main__":unittest.main()
