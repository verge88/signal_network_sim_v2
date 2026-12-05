import unittest
import numpy as np
import pandas as pd
from sip_fault_sim import generate_run, FaultAwareSimulator, FaultType, FaultScenario
from sip_sim_v4_claude import (SimulationConfig, AttackType, AttackScenario,
                               AttackerSophistication)
from sip_fault_detector import FaultAwareDetector, OBSERVATIONS, CLASSES


class FaultSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = generate_run(7001)
        cls.val = generate_run(7002)

    def test_labels_and_observations(self):
        df = self.train
        self.assertEqual(set(df.incident_class), set(CLASSES))
        self.assertEqual(set(df.fault_type) - {"none"}, {x.value for x in FaultType})
        self.assertEqual(set(df.attack_type) - {"none"},
                         {x.value for x in AttackType if x != AttackType.NONE})
        np.testing.assert_array_equal(df.is_anomaly, df.is_attack | df.is_fault)
        self.assertTrue((df.loc[df.incident_class == "fault", "is_compromised"] == 0).all())
        self.assertTrue(set(OBSERVATIONS).issubset(df.columns))
        self.assertTrue((df.loc[df.normal_event != "none", "incident_class"] == "normal").all())

    def test_compromise_recovery(self):
        cfg = SimulationConfig(seed=12, duration_hours=40 * 20 / 3600)
        a = AttackScenario(AttackType.PROXY_COMPROMISE, [2], 5, 15,
                           sophistication=AttackerSophistication.ADAPTIVE)
        f = FaultScenario(FaultType.ROUTING_MISCONFIG, (2,), 19, 25, .6)
        sim = FaultAwareSimulator(cfg, [a], [], [f])
        sim.run()
        rows = sim.to_dataframe().query("node_id == 2")
        self.assertTrue((rows.query("5 <= interval < 15").incident_class == "attack").all())
        self.assertTrue((rows.query("interval >= 15").is_compromised == 0).all())
        self.assertTrue((rows.query("19 <= interval < 25").incident_class == "fault").all())

    def test_link_restoration(self):
        cfg = SimulationConfig(seed=12, duration_hours=40 * 20 / 3600)
        f = FaultScenario(FaultType.LINK_DEGRADATION, (2,), 5, 15, .95)
        sim = FaultAwareSimulator(cfg, [], [], [f])
        sim.run()
        rows = sim.to_dataframe().query("node_id == 2")
        self.assertGreater(rows.query("5 <= interval < 15").cu_req_delay_ms.mean(),
                           rows.query("interval >= 15").cu_req_delay_ms.mean())
        self.assertTrue(all(x.maintenance_loss_mult == 1 and
                            x.maintenance_delay_mult == 1
                            for x in sim.topology.links.values()))

    def test_prediction_invariance(self):
        model = FaultAwareDetector().fit(self.train).calibrate(self.val)
        x = self.val.iloc[:30]
        only_obs = x.loc[:, list(OBSERVATIONS)]
        np.testing.assert_allclose(model.predict_proba(x),
                                   model.predict_proba(only_obs))
        np.testing.assert_allclose(model.predict_proba(only_obs.iloc[:1]),
                                   model.predict_proba(only_obs)[:1])
        corrupted = x.assign(incident_class="fault", is_anomaly=1,
                             attack_type="fake", fault_type="fake", run_id=-1)
        np.testing.assert_allclose(model.predict_proba(x),
                                   model.predict_proba(corrupted))
        self.assertGreaterEqual(model.threshold, 0)
        self.assertLessEqual(model.threshold, .95)


if __name__ == "__main__":
    unittest.main()
