"""A three-way pair split, not merely a different random seed."""
from sip_fault_pairs import TRAIN_PAIRS, TEST_PAIRS
from sip_fault_sim import FaultType
from sip_fault_robust import ExtraFault,generate_robust
from sip_sim_v4_claude import AttackType as A

VALIDATION_PAIRS=(
    (A.SPIT,FaultType.LINK_DEGRADATION),
    (A.PROXY_COMPROMISE,FaultType.SERVICE_OVERLOAD),
    (A.SIGNALING_DOS,FaultType.AUTH_BACKEND),
    (A.SIGNALING_DOS,FaultType.ROUTING_MISCONFIG),
    (A.REGISTER_HIJACK,FaultType.SERVICE_RECOVERY),
    (A.REGISTER_BRUTEFORCE,ExtraFault.SERVICE_OUTAGE),
    (A.SPIT,ExtraFault.CU_ENDPOINT_FAILURE),
    (A.PROXY_COMPROMISE,ExtraFault.COUNTER_SNAPSHOT_FAILURE),
)
PAIR_SPLITS={"train":TRAIN_PAIRS,"validation":VALIDATION_PAIRS,"test":TEST_PAIRS}
assert len(set(sum(PAIR_SPLITS.values(),())))==24


def generate_split(seed,split,exclude=None):
    if split not in PAIR_SPLITS:
        raise ValueError(split)
    return generate_robust(seed,"unseen" if split=="test" else "development_all",
        intervals=760,evidence=True,exclude_fault=exclude,
        mixed_pairs=PAIR_SPLITS[split])
