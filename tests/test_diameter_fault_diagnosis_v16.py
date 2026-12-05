import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"diameter"))
import diameter_fault_diagnosis_v16 as V
class FaultV16Tests(unittest.TestCase):
    def test_evidence_support_and_reset(self):
        d=pd.DataFrame(dict(node_id=[1]*10+[2]*10,interval=list(range(10))*2,
            diag_event=[0.]*10+[1.]*10,diag_weak_event=[np.nan]*20,
            cu_delivered=[1]*20,integrity_check=[1]*20))
        s=V.evidence(d,"standard")
        np.testing.assert_array_equal(s[:7],[-1.]*7)
        np.testing.assert_array_equal(s[7:10],[1.]*3)
        np.testing.assert_array_equal(s[10:17],[-1.]*7)
        np.testing.assert_array_equal(s[17:],[0.]*3)
        np.testing.assert_array_equal(V.evidence(d,"off"),[-1.]*20)
        d.loc[9,"cu_delivered"]=0
        self.assertEqual(V.evidence(d,"standard")[9],-1)
        for end in (7,8,11,19):
            np.testing.assert_array_equal(V.evidence(d.iloc[:end],"standard"),V.evidence(d,"standard")[:end])
    def test_budget_and_ties(self):
        self.assertEqual(V.strict_threshold([.1,.2,.2,.9],1),.2)
        self.assertEqual(V.strict_threshold([.1,.2,.2,.9],0),.9)
        self.assertEqual(V.strict_threshold([],0),0.)
    def test_decisions(self):
        p=np.array([[.2,.2],[.9,.1],[.1,.9],[.9,.9],[.5,.5],[.1,.1]])
        s=np.array([.9,.9,.9,.9,.9,-1.])
        base=dict(gate=.4,attack_high=.8,fault_high=.8,attack_low=.2,fault_low=.2)
        z=V.decide(p,s,dict(base=base,evidence_alert=.5,evidence_cause=.7))
        self.assertEqual(z[V.NAMES[1]].tolist(),["uncertain","attack","fault","mixed","uncertain","normal"])
        self.assertEqual(z[V.NAMES[2]].tolist(),["fault","uncertain","fault","mixed","fault","normal"])
        np.testing.assert_array_equal(z[V.NAMES[1]]=="normal",z[V.NAMES[2]]=="normal")
        off=V.decide(p,np.full(len(p),-1.),dict(base=base,evidence_alert=.5,evidence_cause=.7))
        for v in off.values():np.testing.assert_array_equal(v,off[V.NAMES[0]])
    def test_fresh_seeds(self):
        import diameter_fault_diagnosis_v15 as Old
        a={V.seed_for(r,p) for r in V.RUNS for p in V.PHASES}
        b={Old.seed_for(r,p) for r in Old.RUNS for p in Old.PHASES}
        self.assertEqual(len(a),35);self.assertFalse(a&b)
if __name__=="__main__":unittest.main()
