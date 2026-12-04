import unittest
import numpy as np
from sip_fault_robust import generate_robust, RobustSimulator, ExtraFault
from sip_fault_sim import FaultScenario
from sip_sim_v4_claude import SimulationConfig
from sip_fault_cascade import CascadeDetector, EVIDENCE
from sip_fault_detector import OBSERVATIONS


class CascadeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train=generate_robust(8101,evidence=True)
        cls.val=generate_robust(8102,evidence=True)
        cls.model=CascadeDetector().fit(cls.train).calibrate(cls.val)

    def test_evidence_and_inference_no_labels(self):
        x=self.val.iloc[:30]
        only=x.loc[:,list(OBSERVATIONS)+list(EVIDENCE)]
        np.testing.assert_array_equal(self.model.predict(x),self.model.predict(only))
        np.testing.assert_array_equal(self.model.predict(only[:1]),self.model.predict(only)[:1])
        np.testing.assert_allclose(self.model.anomaly_score(only[:1]),
                                   self.model.anomaly_score(only)[:1])

    def test_availability_cannot_be_normal(self):
        x=self.val.iloc[:1].copy()
        x["cu_staleness"]=3
        d=self.model.predict_details(x)
        self.assertTrue(d["alarm"][0])
        self.assertNotEqual(d["prediction"][0],"normal")
        self.assertNotIn(d["prediction"][0],("attack","mixed"))

    def test_source_age_and_silence(self):
        cfg=SimulationConfig(seed=3,duration_hours=40*20/3600)
        faults=[FaultScenario(ExtraFault.COUNTER_SNAPSHOT_FAILURE,(2,),5,15,.9),
                FaultScenario(ExtraFault.SERVICE_OUTAGE,(2,),20,30,.9)]
        sim=RobustSimulator(cfg,[],[],faults,evidence=True)
        sim.run()
        rows=sim.to_dataframe().query("node_id == 2")
        self.assertTrue((rows.query("5 <= interval < 15").ev_window_age>=2).any())
        self.assertTrue((rows.query("20 <= interval < 30").ev_transit_sample.dropna()==0).all())
        self.assertTrue((rows.query("interval >= 30").ev_window_age.dropna()==0).all())

    def test_held_out_family_removed(self):
        df=generate_robust(8103,evidence=True,exclude_fault="routing_misconfig")
        self.assertNotIn("routing_misconfig",set(df.fault_type))


if __name__=="__main__":
    unittest.main()
