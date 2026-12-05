import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v12 as V
class FaultV12Tests(unittest.TestCase):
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
        import diameter_fault_diagnosis_v11 as Old
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={Old.seed_for(r,p) for r in Old.RUNS for p in Old.PHASES}
        self.assertEqual(len(a),70);self.assertFalse(a&b)
    def test_persistence_causal(self):
        z=np.array(["attack","fault","uncertain","uncertain","normal","uncertain"],dtype=object)
        c=np.array([[1,0],[1,1],[1,1],[1,1],[0,0],[1,1]])
        n=np.zeros(len(z));t=np.arange(len(z))
        pol=dict(self.policy,persistence=2)
        out=V.stable_decide(z,c,n,t,pol)
        self.assertEqual(out.tolist(),["attack","fault","mixed","mixed","normal","uncertain"])
        for end in range(1,len(z)+1):
            np.testing.assert_array_equal(out[:end],V.stable_decide(z[:end],c[:end],n[:end],t[:end],pol))
    def test_episode_quality(self):
        y=np.array(["attack"]*6+["fault"]*3+["normal"]*3)
        eid=np.array([0]*6+[1]*3+[-1]*3)
        z=np.array(["attack"]*3+["mixed"]*3+["fault"]*3+["mixed"]*3)
        self.assertEqual(V.episode_quality(z,y,eid),(.5,.5))
        self.assertEqual(V.episode_quality(y,y,eid),(1.,0.))
    def test_stable_policy(self):
        y=np.array(["normal"]*5+["attack"]*6+["fault"]*6+["mixed"]*6,dtype=object)
        z=y.copy();z[6]="uncertain";z[12]="uncertain";z[18]="uncertain"
        p=np.array([[.1,.1]]*5+[[.95,.1]]*6+[[.1,.95]]*6+[[.95,.95]]*6)
        n=np.repeat(np.arange(4),[5,6,6,6]);t=np.concatenate([np.arange(k) for k in [5,6,6,6]])
        eid=n-1;masks=[y==k for k in ("attack","fault","mixed")]
        pol=V.stable_policy([(z,p,n,t,y,masks,eid)],self.frozen)
        self.assertTrue(pol["enabled"])
        out=V.stable_decide(z,V.temporal_counts(z,p,n,t,self.frozen,pol["horizon"]),n,t,pol)
        np.testing.assert_array_equal(out,y)
if __name__=="__main__":unittest.main()
