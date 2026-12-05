"""Fresh runs with heterogeneous capacities in fit and calibration."""
from sip_fault_temporal_pairs import PAIR_SPLITS
from sip_fault_robust import generate_robust

# Fixed in advance, not chosen from test results. Validation deliberately
# includes the larger topology; transfer is not a completely novel topology.
CAPACITIES={"train":(.8,.45,.28,.65),"validation":(.25,.55,.18,.8),
            "test":(.16,.22,.35,.5,.75,.12)}


def generate_stable(seed,split,exclude=None):
    capacities=CAPACITIES[split]
    cap=capacities[seed%len(capacities)]
    shift=split=="test" or seed%2==0
    return generate_robust(seed,"unseen" if split=="test" else "development_all",
        intervals=760,evidence=True,exclude_fault=exclude,mixed_pairs=PAIR_SPLITS[split],
        shift_override=shift,capacity_override=cap)
