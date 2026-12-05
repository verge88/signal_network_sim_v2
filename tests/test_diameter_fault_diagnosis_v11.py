import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v11 as V
class FaultV11Tests(unittest.TestCase):
    def setUp(self):
        self.frozen=dict(attack_high=.8,fault_high=.8)
        self.policy=dict(enabled=True,horizon=3,votes=1,scope="mixed_upgrade")
    def test_complementary_evidence_and_no_future(self):
        z=np.array(["attack","fault","uncertain","normal","uncertain"],dtype=object)
        p=np.array([[.9,.1],[.1,.9],[.5,.5],[.9,.9],[.1,.1]])
        n=np.zeros(len(z));t=np.arange(len(z))
        c=V.temporal_counts(z,p,n,t,self.frozen,3)
        np.testing.assert_array_equal(c,[[1,0],[1,1],[1,1],[0,0],[0,0]])
        out=V.temporal_decide(z,c,self.policy)
        self.assertEqual(out.tolist(),["attack","mixed","mixed","normal","uncertain"])
        for end in range(1,len(z)+1):
            np.testing.assert_array_equal(c[:end],V.temporal_counts(z[:end],p[:end],n[:end],t[:end],self.frozen,3))
    def test_node_gap_and_normal_reset(self):
        z=np.array(["attack","uncertain","fault","uncertain","uncertain","normal","uncertain"])
        p=np.array([[.9,.1],[.1,.1],[.1,.9],[.1,.1],[.1,.1],[.9,.9],[.1,.1]])
        n=np.array([0,1,1,1,1,1,1]);t=np.array([1,1,2,4,5,6,7])
        c=V.temporal_counts(z,p,n,t,self.frozen,9)
        np.testing.assert_array_equal(c,[[1,0],[0,0],[0,1],[0,0],[0,0],[0,0],[0,0]])
    def test_no_direct_swap_and_disabled(self):
        z=np.array(["normal","attack","fault","mixed","uncertain"],dtype=object)
        c=np.array([[4,4],[0,4],[4,0],[4,0],[4,0]])
        np.testing.assert_array_equal(V.temporal_decide(z,c,self.policy),["normal","attack","fault","mixed","attack"])
        np.testing.assert_array_equal(V.temporal_decide(z,c,dict(enabled=False)),z)
    def test_calibration_prefers_valid_gain(self):
        y=np.array(["normal"]*20+["attack"]*5+["fault"]*5+["mixed"]*5,dtype=object)
        z=y.copy();z[21]="uncertain";z[26]="uncertain";z[31]="uncertain"
        p=np.array([[.1,.1]]*20+[[.95,.1]]*5+[[.1,.95]]*5+[[.95,.95]]*5)
        n=np.repeat(np.arange(4),[20,5,5,5]);t=np.concatenate([np.arange(k) for k in [20,5,5,5]])
        masks=[y==k for k in ("attack","fault","mixed")]
        policy=V.temporal_policy([(z,p,n,t,y,masks)],self.frozen)
        self.assertTrue(policy["enabled"])
        out=V.temporal_decide(z,V.temporal_counts(z,p,n,t,self.frozen,policy["horizon"]),policy)
        np.testing.assert_array_equal(out,y)
    def test_fresh_seed_protocol(self):
        import diameter_fault_diagnosis_v10 as Old
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={Old.seed_for(r,p) for r in Old.RUNS for p in Old.PHASES}
        self.assertEqual(len(a),70);self.assertFalse(a&b)
if __name__=="__main__":unittest.main()
