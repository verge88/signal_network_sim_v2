import unittest
import numpy as np
import pandas as pd
from sip_fault_stable import prepare_stable,StableDetector,LOCAL,budget_threshold
from sip_fault_stable_pairs import generate_stable
from sip_fault_temporal import TEMPORAL
from sip_fault_detector import OBSERVATIONS
from sip_fault_diagnosis import AUGMENTED


class StableTests(unittest.TestCase):
    def test_budget(self):
        score=np.array([.1,.2,.3,.4,.5,.6,.7,.8])
        hard=np.zeros(8,bool);normal=np.ones(8,bool);g=np.repeat([0,1],4)
        t,ok=budget_threshold(score,hard,normal,g,.25)
        self.assertTrue(ok)
        self.assertEqual(t,.7)
        self.assertLessEqual(max((score[g==i]>t).mean() for i in [0,1]),.25)
        hard[:2]=True
        t,ok=budget_threshold(score,hard,normal,g,.25)
        self.assertFalse(ok)
        self.assertTrue(np.isinf(t))

    def test_prefix_and_gate(self):
        tr=generate_stable(9401,"train")
        va=prepare_stable(generate_stable(9402,"validation"))
        x=prepare_stable(tr)
        prefix=tr.loc[tr.interval<25]
        pd.testing.assert_frame_equal(x.loc[prefix.index,list(LOCAL)],
                                prepare_stable(prefix).loc[:,list(LOCAL)])
        m=StableDetector().fit(x).calibrate(va)
        z=va.iloc[:80]
        d=m.predict_details(z)
        self.assertFalse(((d["attack_state"]==1)|(d["fault_state"]==1))[~d["alarm"]].any())
        self.assertFalse((d["prediction"][d["alarm"]]=="normal").any())
        only=z.loc[:,list(OBSERVATIONS)+list(AUGMENTED)+list(TEMPORAL)+list(LOCAL)]
        np.testing.assert_array_equal(m.predict(z),m.predict(only))
        np.testing.assert_array_equal(m.predict(only[:1]),m.predict(only)[:1])
        if m.stable_calibration["feasible"]:
            self.assertLessEqual(m.stable_calibration["worst_run_fpr"],.01)
        bad=z.copy()
        bad["ev_window_age"]=3
        self.assertTrue(m.features._observations(bad)["cu_ack_closure_mismatch"].isna().all())


if __name__=="__main__":
    unittest.main()
