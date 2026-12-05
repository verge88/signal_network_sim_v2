import unittest
import numpy as np
from sip_fault_joint import joint_search,JointStableDetector
from sip_fault_calibration import diagnosis_metrics
from sip_fault_stable import prepare_stable,LOCAL
from sip_fault_stable_pairs import generate_stable
from sip_fault_detector import OBSERVATIONS
from sip_fault_diagnosis import AUGMENTED
from sip_fault_temporal import TEMPORAL


def unsupported(r,d,s,p,v):
    return s|(d>v[1])|((r<v[0])&(p<v[2]))


class JointTests(unittest.TestCase):
    def test_joint_resolves_intermediate_risk_conflict(self):
        y=np.repeat(["normal","attack","fault","mixed"],20)
        p=np.repeat([[.01,.01],[.85,.01],[.85,.85],[.85,.85]],20,axis=0)
        alarm=y!="normal"
        r=np.where(y=="fault",.1,.9)
        t,m,policy,report=joint_search(p,y,alarm,np.repeat("f",len(y)),
            r,np.ones(len(y)),np.zeros(len(y),bool),[(0.,np.inf,1.01),(.5,np.inf,1.01)],
            unsupported,grid=[(.5,0),(.9,0)])
        # Deferring incorrect security on fault-only cannot transform it
        # into a correct fault diagnosis. Still, the chosen solution
        # retains genuine attack evidence and reports impossible class floor.
        self.assertGreater(report["head_recall"]["attack_pure"],0)
        self.assertGreater(report["head_recall"]["attack_mixed"],0)
        self.assertFalse(report["feasible"])
        self.assertTrue(report["fallback"])
        self.assertTrue(np.all(t+np.asarray(m)<1))

    def test_separable_and_exact_counts(self):
        y=np.repeat(["normal","attack","fault","mixed"],20)
        p=np.repeat([[.01,.01],[.85,.01],[.01,.85],[.85,.85]],20,axis=0)
        t,m,policy,r=joint_search(p,y,y!="normal",np.repeat("f",len(y)),
            np.ones(len(y)),np.ones(len(y)),np.zeros(len(y),bool),
            [(0.,np.inf,1.01)],unsupported,grid=[(.5,0),(.9,0)])
        self.assertTrue(r["feasible"])
        self.assertEqual(r["macro_f1"],1.)
        self.assertGreater(r["candidates_evaluated"],0)

    def test_impossible_and_no_guard(self):
        y=np.repeat(["normal","attack","fault","mixed"],5)
        p=np.zeros((len(y),2))
        _,_,_,r=joint_search(p,y,y!="normal",np.repeat("f",len(y)),
            np.ones(len(y)),np.ones(len(y)),np.zeros(len(y),bool),
            [],unsupported,use_guard=False,grid=[(.5,0)])
        self.assertFalse(r["feasible"])
        self.assertFalse(r["nondegenerate"])
        self.assertEqual(r["retention_denominators"],[0,0])

    def test_trained_gate_and_invariance(self):
        tr=prepare_stable(generate_stable(9501,"train","link_degradation"))
        va=prepare_stable(generate_stable(9502,"validation","link_degradation"))
        m=JointStableDetector().fit(tr).calibrate(va)
        z=va.iloc[:80]
        d=m.predict_details(z)
        self.assertFalse(((d["attack_state"]==1)|(d["fault_state"]==1))[~d["alarm"]].any())
        self.assertFalse((d["prediction"][d["alarm"]]=="normal").any())
        only=z.loc[:,list(OBSERVATIONS)+list(AUGMENTED)+list(TEMPORAL)+list(LOCAL)]
        np.testing.assert_array_equal(m.predict(z),m.predict(only))
        np.testing.assert_array_equal(m.predict(only[:1]),m.predict(only)[:1])
        self.assertAlmostEqual(m.final_calibration["macro_f1"],m.joint_calibration["macro_f1"])


if __name__=="__main__":
    unittest.main()
