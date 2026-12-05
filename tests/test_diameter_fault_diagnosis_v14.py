import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v14 as V
class FaultV14Tests(unittest.TestCase):
    def test_seed_protocol(self):
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={V.Q.seed_for(r,p) for r in V.Q.RUNS for p in V.Q.PHASES}
        self.assertEqual(len(a),90);self.assertFalse(a&b)
    def test_alarm_invariance_and_prefix(self):
        p=np.array([[.9,.1],[.6,.6],[.1,.9],[.6,.6],[.1,.1],[.6,.6]])
        role=np.array(["A"]*6);node=np.zeros(6);interval=np.arange(6)
        base=dict(gate=.4,attack_high=.8,fault_high=.8,attack_low=.2,fault_low=.2)
        gates=dict(global_gate=.5,role_gates={"A":.7})
        policy=dict(enabled=True,horizon=3,votes=1,scope="mixed_upgrade",persistence=1)
        policies={k:policy for k in V.NAMES[3:]}
        result=V.decide(p,role,node,interval,base,gates,policies)
        for new,parent in zip(V.NAMES[3:],V.NAMES[1:3]):
            np.testing.assert_array_equal(result[new]=="normal",result[parent]=="normal")
        self.assertEqual(result[V.NAMES[3]].tolist(),["attack","attack","mixed","fault","normal","uncertain"])
        for n in range(1,len(p)+1):
            partial=V.decide(p[:n],role[:n],node[:n],interval[:n],base,gates,policies)
            for k in result:np.testing.assert_array_equal(partial[k],result[k][:n])
    def test_policy_calibration_and_fallback(self):
        y=np.array(["normal"]*5+["attack"]*6+["fault"]*6+["mixed"]*6,dtype=object)
        z=y.copy();z[6]="uncertain";z[12]="uncertain";z[18]="uncertain"
        p=np.array([[.1,.1]]*5+[[.95,.1]]*6+[[.1,.95]]*6+[[.95,.95]]*6)
        node=np.repeat(np.arange(4),[5,6,6,6]);interval=np.concatenate([np.arange(k) for k in [5,6,6,6]])
        eid=node-1;masks=[y==k for k in ("attack","fault","mixed")]
        base=dict(attack_high=.8,fault_high=.8)
        pol=V.stable_policy([(z,p,node,interval,y,masks,eid)],base)
        self.assertTrue(pol["enabled"])
        out=V.L.stable_decide(z,V.L.temporal_counts(z,p,node,interval,base,pol["horizon"]),node,interval,pol)
        np.testing.assert_array_equal(out,y)
        z=y.copy();z[5:11]="fault" # intentionally exceeds cross target
        pol=V.stable_policy([(z,p,node,interval,y,masks,eid)],base)
        self.assertFalse(pol["enabled"])
if __name__=="__main__":unittest.main()
