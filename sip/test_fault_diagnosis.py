import unittest
import numpy as np
import pandas as pd
from sip_fault_diagnosis import add_causal_history, DiagnosticCascade, AUGMENTED
from sip_fault_robust import generate_robust
from sip_fault_detector import OBSERVATIONS


class DiagnosisTests(unittest.TestCase):
    def test_causal_history(self):
        df=pd.DataFrame(dict(run_id=[1]*5,node_id=[2]*5,interval=[0,1,2,4,5],
            cu_delivered=[1,0,0,1,0],ev_transit_sample=[4,0,np.nan,0,1],
            ev_sensor_available=[1,1,0,1,1],ev_window_age=[0,0,np.nan,3,0]))
        x=add_causal_history(df)
        np.testing.assert_array_equal(x.ev_recent_cu_losses,[0,1,2,0,1])
        np.testing.assert_array_equal(x.ev_recent_silence,[0,1,1,1,1])
        pd.testing.assert_frame_equal(x.iloc[:3],add_causal_history(df.iloc[:3]))
        shuffled=df.sample(frac=1,random_state=5)
        pd.testing.assert_frame_equal(x,add_causal_history(shuffled).sort_index())

    def test_new_family_exclusion_and_label_invariance(self):
        train=add_causal_history(generate_robust(9101,"development_all",
                    evidence=True,exclude_fault="service_outage"))
        val=add_causal_history(generate_robust(9102,"development_all",
                    evidence=True,exclude_fault="service_outage"))
        self.assertNotIn("service_outage",set(train.fault_type))
        self.assertIn("cu_endpoint_failure",set(train.fault_type))
        model=DiagnosticCascade().fit(train).calibrate(val)
        x=val.iloc[:40].copy()
        d=model.predict_details(x)
        obs=x.loc[:,list(OBSERVATIONS)+list(AUGMENTED)]
        np.testing.assert_array_equal(d["prediction"],model.predict(obs))
        np.testing.assert_array_equal(model.predict(obs[:1]),model.predict(obs)[:1])
        x["cu_staleness"]=3
        x["ev_sensor_available"]=1
        x["ev_transit_sample"]=25
        d=model.predict_details(x)
        self.assertTrue(d["symptom_cu_path"].all())
        self.assertTrue(d["alarm"].all())
        self.assertFalse(np.isin(d["prediction"],["normal","attack","mixed"]).any())


if __name__=="__main__":
    unittest.main()
