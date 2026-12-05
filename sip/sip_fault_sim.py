"""Fault extension of the existing hierarchical SIP simulator (no live traffic).

The original attack-only experiment remains reproducible. Fault labels describe
injected causes at the targeted node, not every downstream symptom.
"""
from dataclasses import dataclass
from enum import Enum
import argparse
import numpy as np
import pandas as pd

from sip_sim_v4_claude import (
    AttackType, AttackScenario, AttackerSophistication, NormalEventType,
    NormalScenario, SimulationConfig, SIPSimulator, SIPTrafficGenerator,
    SIPControlUnitEngine, NodeRole, add_zone_deviation_features,
)


class FaultType(str, Enum):
    LINK_DEGRADATION = "link_degradation"
    SERVICE_OVERLOAD = "service_overload"
    AUTH_BACKEND = "auth_backend"
    SERVICE_RECOVERY = "service_recovery"
    ROUTING_MISCONFIG = "routing_misconfig"


@dataclass(frozen=True)
class FaultScenario:
    fault_type: FaultType
    target_nodes: tuple
    start_interval: int
    end_interval: int
    severity: float


class FaultTrafficGenerator(SIPTrafficGenerator):
    def __init__(self, topology, config, active):
        super().__init__(topology, config)
        self.active = active

    def generate_node_traffic(self, node, interval_idx, override_params=None):
        params = dict(override_params or {})
        fault = self.active.get(node.node_id)
        if fault is not None:
            s = fault.severity
            # Perturb the actual generator, before CU reporting. No label
            # or explicit fault indicator is passed to the detector.
            def blend(key, target, weight):
                base = dict(getattr(node, key))
                base.update(params.get(key, {}))
                for k, v in target.items():
                    base[k] = (1 - weight) * base.get(k, 0) + weight * v
                params[key] = base

            if fault.fault_type == FaultType.SERVICE_OVERLOAD:
                params["base_rate_mult"] = params.get("base_rate_mult", 1) * (1 + 3 * s)
                blend("resp_dist", {"resp_5xx": .45, "resp_2xx": .18}, s)
            elif fault.fault_type == FaultType.AUTH_BACKEND:
                # Legitimate retries and authentication service errors may
                # resemble abusive registration; no ground-truth shortcut.
                params["base_rate_mult"] = params.get("base_rate_mult", 1) * (1 + s)
                blend("method_dist", {"REGISTER": .65}, s)
                blend("resp_dist", {"resp_401_407": .55, "resp_5xx": .25,
                                     "resp_2xx": .12}, s)
            elif fault.fault_type == FaultType.SERVICE_RECOVERY:
                progress = (interval_idx - fault.start_interval) / max(
                    1, fault.end_interval - fault.start_interval - 1)
                params["base_rate_mult"] = params.get("base_rate_mult", 1) * (
                    1 - s * (1 - .8 * progress))
                blend("method_dist", {"REGISTER": .55, "OPTIONS": .2}, s)
                blend("resp_dist", {"resp_5xx": .45}, s * (1 - progress))
            elif fault.fault_type == FaultType.ROUTING_MISCONFIG:
                # Honest node with erroneous routing; can leave unclosed
                # dialogs just as malicious diversion can.
                params["covert_redirect"] = 1 - (
                    1 - params.get("covert_redirect", 0)) * (1 - .25 * s)
                params["forking_factor"] = params.get(
                    "forking_factor", node.forking_factor) * (1 + .6 * s)
                blend("resp_dist", {"resp_3xx": .28, "resp_5xx": .2}, s)
        return super().generate_node_traffic(node, interval_idx, params or None)


class FaultControlUnitEngine(SIPControlUnitEngine):
    def __init__(self, topology, config, active):
        super().__init__(topology, config)
        self.active = active

    def poll_slave(self, master_id, slave_id, true_traffic, node, interval_idx):
        previous = self.cu.processing_delay_ms
        fault = self.active.get(slave_id)
        try:
            if fault and fault.fault_type in (
                FaultType.SERVICE_OVERLOAD, FaultType.SERVICE_RECOVERY
            ):
                self.cu.processing_delay_ms = previous * (1 + 8 * fault.severity)
            return super().poll_slave(master_id, slave_id, true_traffic,
                                      node, interval_idx)
        finally:
            self.cu.processing_delay_ms = previous


class FaultAwareSimulator(SIPSimulator):
    def __init__(self, config, attacks, normal_events, faults=()):
        super().__init__(config, attacks, normal_events)
        self.faults = tuple(faults)
        self.active_faults = {}
        self.tick = -1
        self.traffic_gen = FaultTrafficGenerator(
            self.topology, config, self.active_faults)
        self.cu_engine = FaultControlUnitEngine(
            self.topology, config, self.active_faults)
        for f in self.faults:
            if not (0 < f.severity <= 1 and
                    0 <= f.start_interval < f.end_interval <= self.n_intervals):
                raise ValueError(f"Invalid fault: {f}")
            if not f.target_nodes or any(
                n not in self.topology.nodes or
                self.topology.nodes[n].role == NodeRole.MASTER
                for n in f.target_nodes
            ):
                raise ValueError(f"Fault requires known slave nodes: {f}")

    def _apply_maintenance(self, active_events):
        super()._apply_maintenance(active_events)
        self.tick += 1
        # The extension models compromise as a bounded incident, with
        # remediation at the scenario end. Keep the legacy simulator intact.
        compromised = {n for a in self.attacks
                       if a.attack_type == AttackType.PROXY_COMPROMISE
                       and a.start_interval <= self.tick < a.end_interval
                       for n in a.target_nodes}
        for n, node in self.topology.nodes.items():
            if node.is_compromised and n not in compromised:
                node.is_compromised = False
                node.compromised_since = None
                node.covert_redirect_fraction = 0.0
                self.cu_engine.honest_history[n].clear()
        self.active_faults.clear()
        for f in self.faults:
            if f.start_interval <= self.tick < f.end_interval:
                for n in f.target_nodes:
                    if n in self.active_faults:
                        raise ValueError("Overlapping faults on one node are unsupported")
                    self.active_faults[n] = f
        for (src, dst), link in self.topology.links.items():
            severity = max((self.active_faults[n].severity for n in (src, dst)
                            if n in self.active_faults and
                            self.active_faults[n].fault_type == FaultType.LINK_DEGRADATION),
                           default=0.0)
            if severity:
                # Existing link model consumes these multipliers for traffic
                # and the independent master/slave CU exchange.
                link.maintenance_loss_mult *= 1 + 350 * severity
                link.maintenance_delay_mult *= 1 + 12 * severity

    def _build_record(self, t, sid, node, master_id, true_traffic,
                      cu_result, attack_type, event_type):
        row = super()._build_record(t, sid, node, master_id, true_traffic,
                                    cu_result, attack_type, event_type)
        fault = self.active_faults.get(sid)
        attack = attack_type != AttackType.NONE or node.is_compromised
        row["fault_type"] = fault.fault_type.value if fault else "none"
        row["is_attack"] = int(attack)
        row["is_fault"] = int(fault is not None)
        row["is_anomaly"] = int(attack or fault is not None)
        row["incident_class"] = (
            "mixed" if attack and fault else "attack" if attack else
            "fault" if fault else "normal")
        row["run_id"] = self.config.seed
        return row


def generate_run(seed, intervals=300):
    """Independent run with all original attacks, five faults, and overlap.

    Scenario order, start, duration, intensity and affected nodes vary by
    seed. Within one run incidents use separated slots, except mixed ones.
    """
    if intervals < 260:
        raise ValueError("Need at least 260 intervals")
    rng = np.random.default_rng(seed + 50000)
    cfg = SimulationConfig(seed=seed, duration_hours=intervals * 20 / 3600,
                           interval_s=20)
    # Guard against float truncation in the legacy constructor.
    cfg.duration_hours = np.nextafter(cfg.duration_hours, np.inf)
    attacks, events, faults = [], [], []
    kinds = [("attack", x) for x in AttackType if x != AttackType.NONE]
    kinds += [("fault", x) for x in FaultType]
    kinds += [("mixed", FaultType.LINK_DEGRADATION),
              ("mixed", FaultType.AUTH_BACKEND)]
    kinds += [("normal", x) for x in NormalEventType if x != NormalEventType.NONE]
    rng.shuffle(kinds)
    slot = (intervals - 20) // len(kinds)
    for i, (category, kind) in enumerate(kinds):
        start = 10 + i * slot + int(rng.integers(0, 3))
        end = start + int(rng.integers(6, min(12, slot - 3) + 1))
        if category == "attack":
            pool = (list(range(5, 7)) if kind in
                    (AttackType.REGISTER_HIJACK, AttackType.REGISTER_BRUTEFORCE)
                    else list(range(2, 5)) if kind == AttackType.PROXY_COMPROMISE
                    else list(range(2, 13)))
        elif kind == FaultType.AUTH_BACKEND:
            pool = list(range(5, 7))
        elif kind == FaultType.ROUTING_MISCONFIG:
            pool = list(range(2, 5))
        else:
            pool = list(range(2, 13))
        node = int(rng.choice(pool))
        severity = float(rng.uniform(.25, .95))
        if category in ("attack", "mixed"):
            at = kind if category == "attack" else (
                AttackType.REGISTER_BRUTEFORCE if kind == FaultType.AUTH_BACKEND
                else AttackType.SIGNALING_DOS)
            attacks.append(AttackScenario(
                at, [node], start, end, intensity=float(rng.uniform(3, 9)),
                sophistication=list(AttackerSophistication)[int(rng.integers(3))],
                covert_redirect_fraction=float(rng.uniform(.08, .25))))
        if category in ("fault", "mixed"):
            faults.append(FaultScenario(kind, (node,), start, end, severity))
        if category == "normal":
            events.append(NormalScenario(kind, [node], start, end,
                                         intensity=float(rng.uniform(2, 8))))
    sim = FaultAwareSimulator(cfg, attacks, events, faults)
    sim.run()
    return add_zone_deviation_features(sim.to_dataframe())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="sip_fault_dataset.csv")
    args = parser.parse_args()
    generate_run(args.seed).to_csv(args.output, index=False)
