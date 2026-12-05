import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v20 as V
class FaultV20Tests(unittest.TestCase):
    def test_deficit_missing_prefix_and_group_reset(self):
        x=np.array([[.55,.25,.1,.05,.05]]*6+[[.20,.50,.15,.1,.05]]*6)
        center=np.repeat([[.55,.25,.1,.05,.05]],12,axis=0)
        w=np.full(12,100.);g=np.repeat([0,1],6)
        r=V.share_deficits(x,w,g,center)
        self.assertAlmostEqual(r[6,0,0],.35/.55)
        self.assertEqual(r[6,1,0],-1.)
        self.assertTrue(np.all(r[:6,:,0]<=1e-12))
        for end in (3,7,10):
            np.testing.assert_array_equal(V.share_deficits(x[:end],w[:end],g[:end],center[:end]),r[:end])
        w[8]=0.;r=V.share_deficits(x,w,g,center)
        self.assertTrue(np.all(r[8]==-1.))
    def test_decision_preserves_attack_and_alarm(self):
        base=dict(gate=.4,attack_high=.8,fault_high=.8,attack_low=.2,fault_low=.2)
        pol=dict(base=base,robust=dict(base,gate=.6),profile=.5,cause=.7,attack_max=.35)
        p=np.array([[.2,.2],[.2,.2],[.9,.1],[.9,.9],[.5,.1],[.1,.9]])
        s=np.array([.9,.9,.9,.9,-1.,.9]);j=np.array([.9,-1.,.9,.9,-1.,.9]);a=np.array([.1,-1.,.1,.1,-1.,.1])
        z=V.decide(p,s,j,a,pol)
        self.assertEqual(z[V.NAMES[1]].tolist(),["normal","normal","attack","mixed","normal","fault"])
        self.assertEqual(z[V.NAMES[2]].tolist(),["uncertain","uncertain","attack","mixed","normal","fault"])
        self.assertEqual(z[V.NAMES[3]].tolist(),["fault","uncertain","attack","mixed","normal","fault"])
    def test_profile_normal_only(self):
        d=pd.DataFrame(dict(cause=["normal"]*310+["fault"]*310,node_type=["MME"]*620))
        z=pd.DataFrame({"valid_report":np.ones(620),"obs_total_messages":np.full(620,100.)})
        for k,a,b in zip(V.REPORT_COUNTS,[55,25,10,5,5],[1,60,20,10,9]):
            z[k]=[a]*310+[b]*310
        p=V.fit_profile([(d,z)])
        np.testing.assert_allclose(p["MME"],[.55,.25,.10,.05,.05])
    def test_seeds_disjoint(self):
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={V.H.seed_for(r,p) for r in V.H.RUNS for p in V.H.PHASES}
        self.assertEqual(len(a),45);self.assertFalse(a&b)
if __name__=="__main__":unittest.main()
