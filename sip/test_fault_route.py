import unittest
import numpy as np
import pandas as pd
from sip_route_evidence import generate_route,ROUTE_FEATURES,distribution_shift,compare_distribution
from sip_fault_route_detector import RouteJointDetector
from sip_fault_stable import prepare_stable,LOCAL
from sip_fault_detector import OBSERVATIONS
from sip_fault_temporal import TEMPORAL
from sip_fault_diagnosis import AUGMENTED
from sip_fault_stable_pairs import generate_stable


class RouteTests(unittest.TestCase):
    def test_route_comparison_and_ambiguity(self):
        desired=np.array([.8,.198,.002])
        # Identical installed and observed distributions cannot reveal
        # whether a change was accidental or intentional.
        changed=distribution_shift(desired,.2)
        self.assertAlmostEqual(changed.sum(),1.)
        self.assertGreater(compare_distribution(changed,desired,100)[0],0.)
        self.assertEqual(compare_distribution(changed,changed,100),(0.,0.))

    def test_sidecar_preserves_legacy_observations(self):
        a=generate_route(9601,"test",profile="ambiguous")
        b=generate_stable(9601,"test")
        pd.testing.assert_frame_equal(a.loc[:,list(OBSERVATIONS)],
                                      b.loc[:,list(OBSERVATIONS)])
        self.assertTrue(a.loc[a.route_config_age.gt(0),"route_runtime_residual"].isna().all())
        self.assertTrue(a.loc[a.route_sample_count.lt(8),"route_policy_residual"].isna().all())
        self.assertTrue(a.loc[a.node_type.ne("PROXY"),"route_policy_residual"].isna().all())

    def test_train_inference_and_gate(self):
        tr=prepare_stable(generate_route(9603,"train"))
        va=prepare_stable(generate_route(9604,"validation"))
        m=RouteJointDetector().fit(tr).calibrate(va)
        z=va.iloc[:80]
        only=z.loc[:,list(OBSERVATIONS)+list(AUGMENTED)+list(TEMPORAL)+list(LOCAL)+list(ROUTE_FEATURES)]
        np.testing.assert_array_equal(m.predict(z),m.predict(only))
        np.testing.assert_array_equal(m.predict(only[:1]),m.predict(only)[:1])
        d=m.predict_details(z)
        self.assertFalse(((d["attack_state"]==1)|(d["fault_state"]==1))[~d["alarm"]].any())
        self.assertEqual(m.final_calibration["macro_f1"],m.joint_calibration["macro_f1"])


if __name__=="__main__":
    unittest.main()
