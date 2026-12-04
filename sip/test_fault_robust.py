import unittest
import numpy as np
import pandas as pd
from sip_fault_robust import generate_robust, RobustSimulator, ExtraFault
from sip_fault_sim import FaultScenario
from sip_sim_v4_claude import SimulationConfig
from run_fault_robustness import incident_metrics


class RobustTests(unittest.TestCase):
    def test_unseen_families_and_two_zones(self):
        df = generate_robust(9901, "unseen")
        self.assertTrue({x.value for x in ExtraFault}.issubset(df.fault_type))
        self.assertEqual(df.zone_id.nunique(), 2)
        self.assertTrue((df.loc[df.fault_type.isin([x.value for x in ExtraFault]),
                                "incident_class"] == "fault").all())

    def test_service_outage_no_actual_traffic(self):
        cfg = SimulationConfig(seed=4, duration_hours=40 * 20 / 3600)
        sim = RobustSimulator(cfg, [], [], [FaultScenario(
            ExtraFault.SERVICE_OUTAGE, (2,), 5, 15, .9)])
        sim.run()
        node = sim.to_dataframe().query("node_id == 2")
        self.assertTrue((node.query("5 <= interval < 15").gt_total_messages == 0).all())
        active = node.query("5 <= interval < 15")
        self.assertTrue(active.cu_dcr_transit.isna().all())
        self.assertTrue(active.cu_ack_closure_mismatch.isna().all())
        self.assertTrue((node.query("interval >= 15").gt_total_messages > 0).all())

    def test_cu_failure_not_sip_outage(self):
        cfg = SimulationConfig(seed=4, duration_hours=40 * 20 / 3600)
        sim = RobustSimulator(cfg, [], [], [FaultScenario(
            ExtraFault.CU_ENDPOINT_FAILURE, (2,), 5, 15, 1.)])
        sim.run()
        node = sim.to_dataframe().query("node_id == 2")
        active = node.query("5 <= interval < 15")
        self.assertTrue((active.cu_delivered == 0).all())
        self.assertTrue(active.integrity_check.isna().all())
        self.assertTrue(active.cu_ack_closure_mismatch.isna().all())
        self.assertTrue(active.cu_dcr_transit.notna().any())
        self.assertTrue((active.gt_total_messages > 0).all())
        self.assertTrue((node.query("interval >= 15").cu_delivered == 1).any())

    def test_incident_delay_and_rejection(self):
        df = pd.DataFrame(dict(run_id=[1]*5, node_id=[2]*5, interval=range(5),
            incident_class=["normal", "fault", "fault", "normal", "attack"],
            attack_type=["none"]*4+["signaling_dos"],
            fault_type=["none", "link", "link", "none", "none"]))
        ev = incident_metrics(df, np.array(["normal","unknown","fault","normal","unknown"]))
        self.assertEqual(len(ev), 2)
        self.assertEqual(ev.iloc[0].delay_s, 20)
        self.assertFalse(ev.iloc[1].detected)
        self.assertTrue(pd.isna(ev.iloc[1].delay_s))


if __name__ == "__main__":
    unittest.main()
