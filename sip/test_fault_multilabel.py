import unittest
import numpy as np
from sip_fault_multilabel import MultiLabelDetector,combine_states
from sip_fault_detector import OBSERVATIONS
from sip_fault_diagnosis import AUGMENTED,add_causal_history
from sip_fault_robust import generate_robust


class MultiLabelTests(unittest.TestCase):
    def test_decision_table(self):
        a=[0,1,0,1,-1,1,0,0]
        f=[0,0,1,1,0,-1,-1,0]
        alarm=[False]*7+[True]
        np.testing.assert_array_equal(combine_states(a,f,alarm),
             ["normal","attack","fault","mixed","unknown","unknown","unknown","unknown"])

    def test_train_calibrate_and_invariance(self):
        train=add_causal_history(generate_robust(9105,"development_all",evidence=True))
        val=add_causal_history(generate_robust(9106,"development_all",evidence=True))
        m=MultiLabelDetector().fit(train).calibrate(val)
        x=val.iloc[:40].copy()
        only=x.loc[:,list(OBSERVATIONS)+list(AUGMENTED)]
        np.testing.assert_allclose(m.scores(x),m.scores(only))
        np.testing.assert_allclose(m.scores(only[:1]),m.scores(only)[:1])
        np.testing.assert_array_equal(m.predict(x),m.predict(only))
        changed=x.assign(is_attack=1,is_fault=1,incident_class="mixed")
        np.testing.assert_array_equal(m.predict(x),m.predict(changed))
        self.assertEqual(len(m.thresholds),2)
        if m.alarm_budget_feasible:
            self.assertLessEqual(m.validation_alarm_fpr,.01)
        d=m.predict_details(x)
        self.assertFalse(((d["prediction"]=="normal")&d["alarm"]).any())
        self.assertTrue(np.isin(d["attack_state"],[-1,0,1]).all())

    def test_availability_does_not_veto_mixed(self):
        # A simultaneous positive security and fault decision remains mixed,
        # rather than automatically discarding the security evidence.
        np.testing.assert_array_equal(combine_states([1],[1],[True]),["mixed"])


if __name__=="__main__":
    unittest.main()
