"""Disjoint mixed scenario pairs; all eight pure fault families retained."""
from sip_fault_sim import FaultType
from sip_fault_robust import ExtraFault,generate_robust
from sip_sim_v4_claude import AttackType as A

TRAIN_PAIRS=(
    (A.SIGNALING_DOS,FaultType.LINK_DEGRADATION),
    (A.SPIT,FaultType.SERVICE_OVERLOAD),
    (A.REGISTER_BRUTEFORCE,FaultType.AUTH_BACKEND),
    (A.PROXY_COMPROMISE,FaultType.ROUTING_MISCONFIG),
    (A.SPIT,FaultType.SERVICE_RECOVERY),
    (A.SIGNALING_DOS,ExtraFault.SERVICE_OUTAGE),
    (A.REGISTER_HIJACK,ExtraFault.CU_ENDPOINT_FAILURE),
    (A.SPIT,ExtraFault.COUNTER_SNAPSHOT_FAILURE),
)
TEST_PAIRS=(
    (A.REGISTER_HIJACK,FaultType.LINK_DEGRADATION),
    (A.SIGNALING_DOS,FaultType.SERVICE_OVERLOAD),
    (A.REGISTER_HIJACK,FaultType.AUTH_BACKEND),
    (A.SPIT,FaultType.ROUTING_MISCONFIG),
    (A.REGISTER_BRUTEFORCE,FaultType.SERVICE_RECOVERY),
    (A.SPIT,ExtraFault.SERVICE_OUTAGE),
    (A.PROXY_COMPROMISE,ExtraFault.CU_ENDPOINT_FAILURE),
    (A.REGISTER_BRUTEFORCE,ExtraFault.COUNTER_SNAPSHOT_FAILURE),
)
assert not set(TRAIN_PAIRS)&set(TEST_PAIRS)


def generate_pairs(seed,development=True,exclude=None):
    return generate_robust(seed,"development_all" if development else "unseen",
        intervals=760,evidence=True,exclude_fault=exclude,
        mixed_pairs=TRAIN_PAIRS if development else TEST_PAIRS)
