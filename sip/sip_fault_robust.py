"""Second-stage robustness study, isolated from the initial experiment.

All faults are simulated aggregate perturbations, not packet captures.
"""
from dataclasses import dataclass
from enum import Enum
import numpy as np
from sip_fault_sim import (FaultAwareSimulator, FaultTrafficGenerator,
    FaultControlUnitEngine, FaultType, FaultScenario)
from sip_sim_v4_claude import (AttackType, AttackScenario, AttackerSophistication,
    NormalEventType, NormalScenario, SimulationConfig, NodeRole, NodeType,
    add_zone_deviation_features)


class ExtraFault(str, Enum):
    SERVICE_OUTAGE = "service_outage"
    CU_ENDPOINT_FAILURE = "cu_endpoint_failure"
    COUNTER_SNAPSHOT_FAILURE = "counter_snapshot_failure"


class RobustTraffic(FaultTrafficGenerator):
    def __init__(self, topology, config, active, offset):
        super().__init__(topology, config, active)
        self.offset = offset

    def time_of_day_factor(self, interval_idx):
        return super().time_of_day_factor(interval_idx + self.offset)

    def _target_sbc(self, node):
        # Independent transit measurements must refer to the assigned master.
        return node.master_id

    def generate_node_traffic(self, node, interval_idx, override_params=None):
        traffic = super().generate_node_traffic(node, interval_idx, override_params)
        fault = self.active.get(node.node_id)
        if fault and fault.fault_type == ExtraFault.SERVICE_OUTAGE:
            # No transaction activity at an unavailable process. The CU
            # process may still answer independently.
            for k in traffic:
                traffic[k] = 0.0
            traffic["dialog_completion_ratio"] = 1.0
        return traffic


class RobustCU(FaultControlUnitEngine):
    def __init__(self, topology, config, active):
        super().__init__(topology, config, active)
        self.endpoint_loss = 0.0
        self.snapshot_lag = 0
        self.snapshots = {}

    def _path_impairment(self, path):
        delay, loss = super()._path_impairment(path)
        # Model CU exchange endpoint failure, not SIP transport failure.
        return delay, 1 - (1 - loss) * (1 - self.endpoint_loss)

    def _honest_report(self, true):
        return super()._honest_report(true)

    def poll_slave(self, master_id, slave_id, true_traffic, node, interval_idx):
        fault = self.active.get(slave_id)
        history = self.snapshots.setdefault(slave_id, [])
        history.append(dict(true_traffic))
        if len(history) > 5:
            del history[:-5]
        snapshot_fault = fault and fault.fault_type == ExtraFault.COUNTER_SNAPSHOT_FAILURE
        # The local snapshot collector may read an older transaction window,
        # while independent master transit observations remain current.
        original = self._honest_report
        if snapshot_fault:
            lagged = history[0]
            self._honest_report = lambda _: original(lagged)
        try:
            if fault and fault.fault_type == ExtraFault.CU_ENDPOINT_FAILURE:
                self.endpoint_loss = fault.severity
            return super().poll_slave(master_id, slave_id, true_traffic,
                                      node, interval_idx)
        finally:
            self.endpoint_loss = 0.0
            if snapshot_fault:
                del self._honest_report


class RobustSimulator(FaultAwareSimulator):
    def __init__(self, config, attacks, events, faults, offset=0,
                 capacity_scale=1., assign_seed=None):
        super().__init__(config, attacks, events, faults)
        rng = np.random.default_rng(config.seed + 92000 if assign_seed is None else assign_seed)
        masters = list(config.master_node_ids)
        slaves = [n for n in self.topology.nodes.values() if n.role == NodeRole.SLAVE]
        rng.shuffle(slaves)
        for i, node in enumerate(slaves):
            candidates = [m for m in masters if self.topology.get_path(node.node_id, m)]
            if not candidates:
                raise ValueError("Slave has no path to a master")
            mid = masters[i % len(masters)]
            node.master_id = node.zone_id = mid if mid in candidates else candidates[0]
            node.base_rate *= float(rng.uniform(.75, 1.25))
        for link in self.topology.links.values():
            link.capacity_mbps *= capacity_scale * float(rng.uniform(.8, 1.2))
            link.base_loss_prob *= float(rng.uniform(.5, 5))
            link.propagation_delay_ms *= float(rng.uniform(.75, 1.5))
        self.traffic_gen = RobustTraffic(self.topology, config, self.active_faults, offset)
        self.cu_engine = RobustCU(self.topology, config, self.active_faults)


def generate_robust(seed, regime="development", intervals=520):
    """Known families plus held-out fault mechanisms, and benign stress.

    development: known fault families only, varied day-time and topology.
    transfer: same known families, changed load, link capacity, and topology.
    unseen: transfer plus fault families excluded from fit and calibration.
    """
    if regime not in ("development", "transfer", "unseen"):
        raise ValueError(regime)
    rng = np.random.default_rng(seed + 81000)
    shift = regime != "development"
    cfg = SimulationConfig(seed=seed, duration_hours=np.nextafter(intervals * 20 / 3600, np.inf),
                           n_proxy=4 if shift else 3,
                           n_registrar=3 if shift else 2,
                           n_ua_gw=5 if shift else 4,
                           ar_sigma=.28 if shift else .20)
    # Node IDs are derived from topology, not fixed to the baseline topology.
    from sip_sim_v4_claude import SIPNetworkTopology
    topo = SIPNetworkTopology(cfg)
    all_nodes = [n.node_id for n in topo.nodes.values() if n.role == NodeRole.SLAVE]
    registrars = [n.node_id for n in topo.nodes.values() if n.node_type == NodeType.REGISTRAR]
    proxies = [n.node_id for n in topo.nodes.values() if n.node_type == NodeType.PROXY]
    kinds = [("attack", k) for k in AttackType if k != AttackType.NONE]
    kinds += [("fault", k) for k in FaultType]
    if regime == "unseen":
        kinds += [("fault", k) for k in ExtraFault]
    kinds += [("mixed", k) for k in (FaultType.LINK_DEGRADATION,
              FaultType.AUTH_BACKEND, FaultType.ROUTING_MISCONFIG,
              FaultType.SERVICE_OVERLOAD)]
    kinds += [("normal", k) for k in NormalEventType if k != NormalEventType.NONE]
    rng.shuffle(kinds)
    slot = (intervals - 40) // len(kinds)
    if slot < 14:
        raise ValueError("Too few intervals for independent incident slots")
    attacks, events, faults = [], [], []
    for i, (category, kind) in enumerate(kinds):
        start = 20 + i * slot + int(rng.integers(0, 4))
        end = start + int(rng.integers(5, min(18, slot - 4)))
        pool = (registrars if kind in (AttackType.REGISTER_HIJACK,
                AttackType.REGISTER_BRUTEFORCE, FaultType.AUTH_BACKEND)
                else proxies if kind in (AttackType.PROXY_COMPROMISE,
                FaultType.ROUTING_MISCONFIG) else all_nodes)
        # Some incidents affect two related or unrelated nodes.
        n = min(len(pool), 2 if rng.random() < .35 else 1)
        nodes = [int(x) for x in rng.choice(pool, size=n, replace=False)]
        severity = float(rng.uniform(.08, .95))
        if category in ("fault", "mixed"):
            faults.append(FaultScenario(kind, tuple(nodes), start, end, severity))
        if category in ("attack", "mixed"):
            at = kind if category == "attack" else {
                FaultType.LINK_DEGRADATION: AttackType.SIGNALING_DOS,
                FaultType.AUTH_BACKEND: AttackType.REGISTER_BRUTEFORCE,
                FaultType.ROUTING_MISCONFIG: AttackType.PROXY_COMPROMISE,
                FaultType.SERVICE_OVERLOAD: AttackType.SPIT,
            }[kind]
            attacks.append(AttackScenario(at, nodes, start, end,
                intensity=float(rng.uniform(1, 10)),
                sophistication=list(AttackerSophistication)[int(rng.integers(3))],
                covert_redirect_fraction=float(rng.uniform(.04, .25))))
        if category == "normal":
            events.append(NormalScenario(kind, nodes, start, end,
                                         intensity=float(rng.uniform(1, 10))))
    offset = int(rng.integers(0, 4320))
    sim = RobustSimulator(cfg, attacks, events, faults, offset=offset,
                          capacity_scale=.22 if shift else .8)
    sim.run()
    df = add_zone_deviation_features(sim.to_dataframe())
    df["regime"] = regime
    return df
