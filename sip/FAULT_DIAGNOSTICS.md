# SIP: attack and fault diagnosis (experimental)

The legacy attack-only scripts remain unchanged. The new simulator extends
the original topology, transaction generator, master/slave CU exchange and
zone features. These CUs are simulated reports, not a deployed cryptographic
attestation mechanism.

## Cause taxonomy

- normal: background and legitimate maintenance, rerouting and load changes.
- attack: all five original attack scenarios, with bounded compromise and
  explicit remediation at the end of the scenario.
- fault: degraded links, service overload, authentication backend trouble,
  service recovery (degraded service, not a hard outage), routing misconfiguration.
- mixed: simultaneous fault and attack on the same target.
- unknown: abstention by the classifier, not an injected class.

Faults alter link loss/delay, request/response distributions, traffic
generation, or CU processing delay before the original observation logic.
No fault labels enter the features. The simulator still uses aggregate
transaction/response models, not a packet-accurate SIP stack. In particular
the service faults model symptomatic aggregate distributions; they are not
validated implementations of backend or server failure dynamics.

## Detector

The supervised cause classifier HGB sees a strict observation whitelist.
The hybrid adds three one-class TICD components and a weighted aggregate.
TICD normalization and consensus scales are frozen on normal training
data; prediction is batch-invariant. Ground truth, IDs, internal loss
probability, and scenario metadata are excluded. Both HGB and TICD-HGB
use balanced training weights and a validation-only abstention threshold.
Confidence is a model score, not a calibrated probability of intent.

## Reproduce

From the sip directory:

    python -m unittest -v test_fault_aware
    python run_fault_experiment.py --out sip_fault_results

Dependencies: numpy, pandas, networkx, scikit-learn, joblib.
The workflow pins tested-intent dependency versions. Independent simulation
seeds define train (6 runs), validation (3), and test (4). Scenario order,
target, duration and severity are varied. Test data are not used in fitting
or threshold selection. Metrics include four-class macro F1 (forced and
with rejection), coverage per class, fault/attack confusion, false alarms,
anomaly AP and subtype recall. Rejected cases count as errors in reported F1.

## Limits

Only synthetic data and known scenario families are evaluated; different
seeds do not establish transfer to a different SIP implementation, topology,
or unseen cause. All runs use the same short simulated time-of-day regime.
Fault labels mark injected targets; downstream symptoms may be labeled normal.
CU freshness, independent transit counters and report integrity are useful
evidence but are not proof of malicious intent. A hard outage, DNS failure,
clock skew, and monitoring sensor failure require further modeling.
Before operational or dissertation claims, validate on independent SIP
traces/testbeds and quantify generalization to unknown fault families.
