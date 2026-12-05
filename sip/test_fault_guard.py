import unittest
import numpy as np
from sip_fault_pairs import generate_pairs,TRAIN_PAIRS,TEST_PAIRS
from sip_fault_guard import GuardedMultiLabel
from sip_fault_diagnosis import add_causal_history,AUGMENTED
from sip_fault_detector import OBSERVATIONS


class GuardTests(unittest.TestCase):
    def test_disjoint_pairs_and_exclusion(self):
        def pairs(x):
            z=x.loc[x.incident_class.eq("mixed"),["attack_type","fault_type"]]
            return set(map(tuple,z.to_numpy()))
        a=generate_pairs(9201,True,"auth_backend")
        b=generate_pairs(9202,False)
        self.assertNotIn("auth_backend",set(a.fault_type))
        self.assertEqual(pairs(a),{(x.value,y.value) for x,y in TRAIN_PAIRS
                                   if y.value!="auth_backend"})
        self.assertEqual(pairs(b),{(x.value,y.value) for x,y in TEST_PAIRS})
        self.assertFalse(pairs(a)&pairs(b))

    def test_guard_does_not_invent_negative_or_hide_alarm(self):
        tr=add_causal_history(generate_pairs(9203))
        va=add_causal_history(generate_pairs(9204))
        m=GuardedMultiLabel().fit(tr).calibrate(va)
        x=va.iloc[:80].copy()
        raw=super(GuardedMultiLabel,m).predict_details(x)
        d=m.predict_details(x)
        np.testing.assert_array_equal(raw["alarm"],d["alarm"])
        np.testing.assert_array_equal(raw["fault_state"],d["fault_state"])
        self.assertFalse((d["attack_state"][raw["attack_state"]==1]==0).any())
        only=x.loc[:,list(OBSERVATIONS)+list(AUGMENTED)]
        np.testing.assert_array_equal(m.predict(x),m.predict(only))
        np.testing.assert_array_equal(m.predict(only[:1]),m.predict(only)[:1])
        x["ev_sensor_available"]=1
        x["ev_transit_sample"]=0
        self.assertFalse((m.predict_details(x)["attack_state"]==1).any())


if __name__=="__main__":
    unittest.main()
