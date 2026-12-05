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
            result = super().poll_slave(master_id, slave_id, true_traffic,
                                        node, interval_idx)
            # Master transit counters are independent of CU delivery. No
            # 200 OK observations means no denominator, NOT perfect closure.
            n200 = float(true_traffic.get("n_200_transit", 0))
            nack = float(true_traffic.get("n_ack_transit", 0))
            result["cu_dcr_transit"] = nack / n200 if n200 > 0 else np.nan
            fresh = bool(result["cu_delivered"])
            verified = fresh and bool(result["integrity_check"])
            if not fresh:
                result["integrity_check"] = np.nan
            if not verified or n200 <= 0:
                result["cu_txn_state_consistency_error"] = np.nan
                result["cu_ack_closure_mismatch"] = np.nan
            else:
                result["cu_ack_closure_mismatch"] = max(
                    0.0, result["reported_dialog_completion_ratio"] -
                    result["cu_dcr_transit"])
            return result
        finally:
            self.endpoint_loss = 0.0
            if snapshot_fault:
                del self._honest_report


class EvidenceCU(RobustCU):
    """Separate SBC-side sampling and CU-window provenance.

    A sampled message count is a noisy simulated physical observation, not
    the exact simulator count exported as a feature. Independent collection
    and known sampling probability are explicit assumptions of this model.
    Window provenance comes from a local collector outside the modeled SIP
    application; it is not evidence that malicious intent is absent.
    """
    SAMPLE_FRACTION = .20

    def __init__(self, topology, config, active):
        super().__init__(topology, config, active)
        self.sensor_rng = np.random.default_rng(config.seed + 64000)
        self.window_history = {}

    def poll_slave(self, master_id, slave_id, true_traffic, node, interval_idx):
        history = self.window_history.setdefault(slave_id, [])
        history.append(interval_idx)
        if len(history) > 5:
            del history[:-5]
        fault = self.active.get(slave_id)
        # Match the actual snapshot used by RobustCU. In the threat model
        # the separate collector is trusted, not the application report.
        snapshot_lag = bool(fault and fault.fault_type ==
                            ExtraFault.COUNTER_SNAPSHOT_FAILURE and
                            not node.is_compromised)
        source_window = history[0] if snapshot_lag else history[-1]
        result = super().poll_slave(master_id, slave_id, true_traffic,
                                    node, interval_idx)
        fresh = bool(result["cu_delivered"]) and bool(result["integrity_check"])
        path = self.topo.get_path(slave_id, master_id)
        survival = 1 - self.topo.path_loss(path)
        # Known sampling rate; path loss is applied to generation, never
        # supplied to inference as an oracle feature.
        total = max(0, int(true_traffic["total_messages"]))
        seen = int(self.sensor_rng.binomial(total,
                   np.clip(self.SAMPLE_FRACTION * survival, 0, 1)))
        sensor_ok = self.sensor_rng.random() >= .005
        result["ev_transit_sample"] = float(seen) if sensor_ok else np.nan
        result["ev_window_age"] = float(interval_idx - source_window) if fresh else np.nan
        result["ev_transit_estimate"] = (
            seen / self.SAMPLE_FRACTION if sensor_ok else np.nan)
        result["ev_sensor_available"] = int(sensor_ok)
        result["ev_volume_residual"] = (
            abs(result["reported_total_messages"] - seen / self.SAMPLE_FRACTION) /
            max(20., result["reported_total_messages"], seen / self.SAMPLE_FRACTION)
            if fresh and sensor_ok else np.nan)
        return result


class RobustSimulator(FaultAwareSimulator):
    def __init__(self, config, attacks, events, faults, offset=0,
                 capacity_scale=1., assign_seed=None, evidence=False):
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
        self.cu_engine = (EvidenceCU if evidence else RobustCU)(
            self.topology, config, self.active_faults)


    def _compute_temporal(self, node_id):
        result = super()._compute_temporal(node_id)
        history = self.node_temporal_history[node_id]
        if len(history) >= 5:
            # Missing reports and absent transaction denominators must not
            # count as successful integrity checks or zero mismatch.
            for src, dst, invert in (
                ("integrity_check", "integrity_fail_rate", True),
                ("cu_txn_state_consistency_error",
                 "mean_txn_state_consistency_error", False),
            ):
                values = np.asarray([h[src] for h in history], dtype=float)
                valid = values[np.isfinite(values)]
                mean = float(valid.mean()) if valid.size else np.nan
                result[dst] = 1 - mean if invert else mean
        return result


def generate_robust(seed, regime="development", intervals=520,
                    evidence=False, exclude_fault=None, mixed_pairs=None,
                    shift_override=None, capacity_override=None,
                    simulator_class=RobustSimulator, simulator_kwargs=None):
    """Known families plus held-out fault mechanisms, and benign stress.

    development: known fault families only, varied day-time and topology.
    transfer: same known families, changed load, link capacity, and topology.
    unseen: transfer plus fault families excluded from fit and calibration.
    """
    if regime not in ("development", "development_all", "transfer", "unseen"):
        raise ValueError(regime)
    rng = np.random.default_rng(seed + 81000)
    shift = (regime in ("transfer", "unseen") if shift_override is None
             else bool(shift_override))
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
    if regime in ("unseen", "development_all"):
        kinds += [("fault", k) for k in ExtraFault]
    if mixed_pairs is None:
        kinds += [("mixed", k) for k in (FaultType.LINK_DEGRADATION,
                  FaultType.AUTH_BACKEND, FaultType.ROUTING_MISCONFIG,
                  FaultType.SERVICE_OVERLOAD)]
    else:
        kinds += [("mixed_pair", pair) for pair in mixed_pairs]
    kinds += [("normal", k) for k in NormalEventType if k != NormalEventType.NONE]
    if exclude_fault is not None and regime in ("development", "development_all"):
        kinds = [(c, k) for c, k in kinds if not (
            c in ("fault", "mixed", "mixed_pair") and
            (k[1].value if c == "mixed_pair" else k.value) == exclude_fault)]
    rng.shuffle(kinds)
    slot = (intervals - 40) // len(kinds)
    if slot < 14:
        raise ValueError("Too few intervals for independent incident slots")
    attacks, events, faults = [], [], []
    for i, (category, kind) in enumerate(kinds):
        explicit_attack = None
        if category == "mixed_pair":
            explicit_attack, kind = kind
            category = "mixed"
        start = 20 + i * slot + int(rng.integers(0, 4))
        end = start + int(rng.integers(5, min(18, slot - 4)))
        pool = (registrars if kind in (AttackType.REGISTER_HIJACK,
                AttackType.REGISTER_BRUTEFORCE, FaultType.AUTH_BACKEND)
                else proxies if kind in (AttackType.PROXY_COMPROMISE,
                FaultType.ROUTING_MISCONFIG) else all_nodes)
        if explicit_attack in (AttackType.REGISTER_HIJACK, AttackType.REGISTER_BRUTEFORCE):
            pool = [n for n in pool if n in registrars]
        elif explicit_attack == AttackType.PROXY_COMPROMISE:
            pool = [n for n in pool if n in proxies]
        if not pool:
            raise ValueError("Incompatible attack and fault node roles")
        # Some incidents affect two related or unrelated nodes.
        n = min(len(pool), 2 if rng.random() < .35 else 1)
        nodes = [int(x) for x in rng.choice(pool, size=n, replace=False)]
        severity = float(rng.uniform(.08, .95))
        if category in ("fault", "mixed"):
            faults.append(FaultScenario(kind, tuple(nodes), start, end, severity))
        if category in ("attack", "mixed"):
            at = explicit_attack if explicit_attack is not None else kind if category == "attack" else {
                FaultType.LINK_DEGRADATION: AttackType.SIGNALING_DOS,
                FaultType.AUTH_BACKEND: AttackType.REGISTER_BRUTEFORCE,
                FaultType.ROUTING_MISCONFIG: AttackType.PROXY_COMPROMISE,
                FaultType.SERVICE_OVERLOAD: AttackType.SPIT,
            }[kind]
            # In the expanded benchmark, shift onset/recovery independently
            # while retaining at least one overlapping control interval.
            attack_start, attack_end = start, end
            if explicit_attack is not None:
                attack_start = start + int(rng.integers(-2, 3))
                attack_end = max(attack_start + 1, end + int(rng.integers(-2, 3)))
            attacks.append(AttackScenario(at, nodes, attack_start, attack_end,
                intensity=float(rng.uniform(1, 10)),
                sophistication=list(AttackerSophistication)[int(rng.integers(3))],
                covert_redirect_fraction=float(rng.uniform(.04, .25))))
        if category == "normal":
            events.append(NormalScenario(kind, nodes, start, end,
                                         intensity=float(rng.uniform(1, 10))))
    offset = int(rng.integers(0, 4320))
    sim = simulator_class(cfg, attacks, events, faults, offset=offset,
                          capacity_scale=(.22 if shift else .8) if capacity_override is None
                          else capacity_override, evidence=evidence, **(simulator_kwargs or {}))
    sim.run()
    df = add_zone_deviation_features(sim.to_dataframe())
    df["regime"] = regime
    return df
