import unittest
import numpy as np
import pandas as pd
from sip_fault_temporal import prepare,TemporalGuard,TEMPORAL,TEMPORAL_SOURCE
from sip_fault_temporal_pairs import generate_split,PAIR_SPLITS
from sip_fault_detector import OBSERVATIONS
from sip_fault_diagnosis import AUGMENTED
from sip_fault_multilabel import MultiLabelDetector


class TemporalTests(unittest.TestCase):
    def test_pair_split_and_prefix_invariance(self):
        for split in PAIR_SPLITS:
            df=generate_split(9301,split,"auth_backend")
            z=df.loc[df.incident_class.eq("mixed"),["attack_type","fault_type"]]
            expected={(a.value,f.value) for a,f in PAIR_SPLITS[split]
                      if split=="test" or f.value!="auth_backend"}
            self.assertEqual(set(map(tuple,z.to_numpy())),expected)
        df=generate_split(9302,"train")
        x=prepare(df)
        prefix=df.loc[df.interval<20]
        pd.testing.assert_frame_equal(x.loc[prefix.index,list(TEMPORAL)],
                                    prepare(prefix).loc[:,list(TEMPORAL)])
        shuffled=df.sample(frac=1,random_state=42)
        pd.testing.assert_frame_equal(x.loc[:,list(TEMPORAL)],
                            prepare(shuffled).sort_index().loc[:,list(TEMPORAL)])
        bad=df.copy()
        bad["cu_delivered"]=0
        self.assertTrue(prepare(bad)[f"hist_{TEMPORAL_SOURCE[0]}_mean"].isna().all())

    def test_guard_contract(self):
        tr=prepare(generate_split(9303,"train"))
        va=prepare(generate_split(9304,"validation"))
        m=TemporalGuard().fit(tr).calibrate(va)
        x=va.iloc[:80]
        raw=MultiLabelDetector.predict_details(m,x)
        d=m.predict_details(x)
        np.testing.assert_array_equal(raw["alarm"],d["alarm"])
        np.testing.assert_array_equal(raw["fault_state"],d["fault_state"])
        self.assertFalse((d["attack_state"][raw["attack_state"]==1]==0).any())
        only=x.loc[:,list(OBSERVATIONS)+list(AUGMENTED)+list(TEMPORAL)]
        np.testing.assert_array_equal(m.predict(x),m.predict(only))
        np.testing.assert_array_equal(m.predict(only[:1]),m.predict(only)[:1])
        self.assertIn("mixed_positive_retention",m.guard_validation)


if __name__=="__main__":
    unittest.main()
