import unittest
import numpy as np
from sip_fault_calibration import select_heads,select_guard,apply_gate


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.y=np.repeat(["normal","attack","fault","mixed"],20)
        self.alarm=self.y!="normal"
        self.p=np.repeat([[.01,.01],[.98,.01],[.98,.98],[.98,.98]],20,axis=0)

    def test_conflicting_security_constraint_does_not_disable_attack(self):
        # Fault and mixed scores coincide: FSR <= 5% cannot coexist with
        # correct mixed recognition. Do not select a threshold >= 1.
        t,m,r=select_heads(self.p,self.y,self.alarm,True)
        self.assertTrue(np.all(t+m<1))
        self.assertGreater(r["head_recall"]["attack_pure"],0)
        self.assertGreater(r["head_recall"]["attack_mixed"],0)
        self.assertFalse(r["feasible"])
        self.assertTrue(r["fallback"])

    def test_separable_scores(self):
        p=self.p.copy()
        p[self.y=="fault",0]=.01
        t,m,r=select_heads(p,self.y,self.alarm,True)
        self.assertTrue(r["feasible"])
        self.assertEqual(r["min_class_recall"],1)
        self.assertEqual(r["false_security"],0)

    def test_impossible_scores_reported(self):
        p=np.zeros_like(self.p)
        t,m,r=select_heads(p,self.y,self.alarm,True)
        self.assertFalse(r["feasible"])
        self.assertFalse(r["nondegenerate"])

    def test_guard_does_not_choose_all_defer(self):
        p=self.p.copy()
        p[self.y=="fault",0]=.01
        states=(p>.5).astype(int)
        # One policy rejects all, another retains genuine attacks but
        # conflicts with a hypothetical worst family only if positive.
        r=np.ones(len(p));dist=np.ones(len(p));silence=np.zeros(len(p),bool)
        policy,m=select_guard(self.y,states,self.alarm,np.repeat("f",len(p)),
                r,dist,silence,p[:,0],[(0.,0.,1.01),(0.,np.inf,1.01)],
                lambda r,d,s,p,v:s|(d>v[1]))
        self.assertTrue(m["feasible"])
        self.assertEqual(m["mixed_positive_retention"],1)
        self.assertTrue(np.isinf(policy[1]))

    def test_guard_conflict_retains_activity(self):
        states=(self.p>.5).astype(int)
        r=np.ones(len(states));dist=np.ones(len(states));silence=np.zeros(len(states),bool)
        policy,m=select_guard(self.y,states,self.alarm,np.repeat("f",len(states)),
                r,dist,silence,self.p[:,0],[(0.,0.,1.01),(0.,np.inf,1.01)],
                lambda r,d,s,p,v:s|(d>v[1]))
        self.assertFalse(m["feasible"])
        self.assertGreater(m["attack_positive_retention"],0)
        self.assertGreater(m["mixed_positive_retention"],0)

    def test_zero_denominator_is_not_success(self):
        states=np.zeros_like(self.p,dtype=int)
        r=np.ones(len(states));silence=np.zeros(len(states),bool)
        _,m=select_guard(self.y,states,self.alarm,np.repeat("f",len(states)),
            r,r,silence,self.p[:,0],[(0.,np.inf,1.01)],lambda r,d,s,p,v:s)
        self.assertFalse(m["feasible"])
        self.assertEqual(m["retention_denominators"],[0,0])

    def test_gate_defers_not_negates(self):
        states=np.array([[1,1],[1,0],[0,1]])
        np.testing.assert_array_equal(apply_gate(states,np.array([False,True,False]),True),
                                      [[-1,-1],[1,0],[0,-1]])


if __name__=="__main__":
    unittest.main()
