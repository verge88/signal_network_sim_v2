import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v15 as V
class FaultV15Tests(unittest.TestCase):
    def test_exclusion_preserves_attack_component(self):
        for f in V.FAULTS:
            e,a,n=V.P.schedule(V.P.S.SimulationConfig(seed=160101,duration_hours=V.P.HOURS))
            out=V.omit_family(e,f)
            self.assertEqual(len(out),len(e)-3)
            self.assertFalse(any(x.fault==f for x in out))
            self.assertEqual([(x.eid,x.attack,x.node,x.start,x.stop) for x in e if x.attack!="none"],
                             [(x.eid,x.attack,x.node,x.start,x.stop) for x in out if x.attack!="none"])
            self.assertEqual(set(x.fault for x in out if x.fault!="none"),set(V.FAULTS)-{f})
    def test_seed_protocol(self):
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        self.assertEqual(len(a),35)
    def test_novelty_abstains(self):
        p=np.array([[.2,.2],[.9,.1],[.1,.9],[.1,.1]])
        s=np.array([.1,.2,.3,.9])
        base=dict(gate=.4,attack_high=.8,fault_high=.8,attack_low=.2,fault_low=.2)
        policy=dict(base=base,novelty=.5,hybrid_supervised=.5,hybrid_novelty=.6)
        z=V.decide(p,s,policy)
        self.assertEqual(z["Known supervised"].tolist(),["normal","attack","fault","normal"])
        self.assertEqual(z["Benign novelty"].tolist(),["normal","normal","normal","uncertain"])
        self.assertEqual(z["Hybrid"].tolist(),["normal","attack","fault","uncertain"])
    def test_finite(self):
        np.testing.assert_array_equal(V.finite([[np.nan,np.inf],[1,2]],[3,4]),[[3,4],[1,2]])
if __name__=="__main__":unittest.main()
