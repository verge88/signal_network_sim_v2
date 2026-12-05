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

## Second-stage robustness experiment

The initial result (workflow run 47366601636) showed selective macro-F1
0.99495 for HGB and 0.99496 for TICD-HGB; both classified 172 of 179
fault rows correctly. No substantial hybrid advantage was established.

The separate robustness scripts retain this baseline unchanged. They
vary time of day, assignment of slave nodes to two actual master zones,
node counts, link capacity and noise. Transit observation follows the
assigned master. Incident duration, intensity, node multiplicity and
mixed combinations vary. Three additional mechanisms (service outage,
CU endpoint failure, stale counter snapshot) are held out entirely from
training and validation. These are aggregate abstractions; a service
outage here stops local transaction generation, not all network traffic,
and a CU failure is independent of the SIP application. The stale snapshot
is local telemetry lag, not a modeled clock synchronization protocol.

Run from sip: python -m unittest -v test_fault_robust; python run_fault_robustness.py
The experiment measures per-class row and incident recall, first correct
decision delay, rejection and misattribution of held-out faults. Incident
delay is conditional on successful detection; missed cases remain in
the incident recall denominator. This is a new synthetic benchmark, not
external validation. It does not model DNS or actual NTP/PTP failures.

Evidence validity correction: the robust CU engine now distinguishes missing
or unverified CU reports and empty transit denominators from observed zero
mismatch. I1/I2 become missing when unavailable, independent transit closure
remains observable when the CU endpoint fails, and temporal integrity means
exclude missing observations. The classifier's HGB features retain missing
values; the inherited TICD component uses its existing normal-reference
imputation/zero fallback, not proof of integrity.

## Open-set cascade (third stage)

The previous robustness experiment (47395222958) missed 116 of 167
observations of three held-out fault families as normal; 47 were rejected
and four misattributed to attacks. The cascade distinguishes an anomaly
alarm from causal attribution. It combines independent sampled transit
volume, collector window age and CU gaps, a normal-only Isolation Forest
with validation-only threshold, and the original TICD-HGB attribution.
Availability flags produce an alarm, not proof of a fault; an attack/mixed
diagnosis is rejected when local evidence is unavailable. The open-set
score never reads labels during inference. Unknown is not counted as an
exact fault diagnosis. New observation channels assume a trusted collector,
known sampling fraction and independent sensor failures; these are synthetic
assumptions, not implemented in a real SBC. Snapshot age is provenance from
the modeled collector, not an attacker-resistant clock protocol.

The new workflow uses fresh seeds 2101–2404, compares HGB/TICD-HGB and
ablates the new evidence, open-set detector and availability stage.
Binary alarm FPR includes open-set/availability alarms, even if attribution
is unknown. Attribution coverage and normal rejection are separately
reported. A threshold of two intervals for CU gaps and window age is a
design assumption; the open-set threshold is the normal validation 99.5th
percentile. The experiment does not yet match all models at equal coverage.
Optional --exclude-fault routing_misconfig removes that family and its mixed
scenarios from development generation, not merely from training rows.
Do not interpret the new test as an independent blind test of the fault
mechanisms that motivated the redesign: only the random seeds are fresh.

The runner also reports a secondary alarm operating point selected at a
1% normal-validation false-alarm budget for each method. Hard availability
alarms remain active; infeasible budgets are explicitly marked. Realized
test FPR can differ across methods under shift, so this is not equal test
FPR or equal attribution coverage. No test data set thresholds.

## Fourth-stage diagnosis and leave-one-family-out

Run 47400313239 demonstrated 171/181 alarms on previously held-out fault
windows versus 51/181 for TICD-HGB, but zero correct causal diagnoses.
The next version retains an independent alarm and adds operational
symptom codes: CU path unavailable while SIP transit remains observable,
SIP traffic silence, stale collector window, or evidence gap. These are
not proof of benign origin. Causal history uses the current and previous
two polls without crossing missing intervals or node/run boundaries.
The same new evidence is given to HGB and TICD-HGB, so the comparison
does not conflate algorithmic advantage with access to extra sensors.
The full known-family benchmark trains on all eight faults. Separate
leave-one-family-out folds remove each fault and its mixed scenarios
from training and validation generation and test it on fresh run seeds
3301–3304. They share the same test cohort; folds are not independent
replications. Thresholds are calibrated on validation only. The previous
benchmark is preserved. The availability threshold and trusted collector
assumption still require external validation. No real SIP trace is used.

## Fifth-stage multi-label diagnosis

Previous experiment 47402306060 completed all nine series. On the all-family
cohort the diagnostic cascade had 42.26% exact mixed recall and 98.20%
anomaly recall. The new implementation has independent supervised binary
heads for security and fault indicators, sharing the normal-only TICD
reference and the same observable features as the evidence HGB comparator.
Each head has positive, negative and unresolved states. A positive security
and positive fault decision can coexist even when CU availability is low.
No hard availability flag proves a fault or automatically vetoes a mixed
decision. The separate open-set alarm may prevent a normal diagnosis.
Validation chooses a 1% normal alarm budget and a fixed grid of head
thresholds/margins, preferring solutions with <=5% positive security head
rate on fault-only validation rows when feasible, then four-way macro-F1.
These are design targets, not guaranteed rates under shift. Operational
alarm FPR includes positive head decisions, so it may exceed the matched
alarm channel budget. Report both. The scores are not calibrated posterior
probabilities. The new tests use fresh seeds 4101–4304, an all-family series,
eight family-exclusion series, same-input baselines, and TICD/open/availability
ablations. Distinguish exact cause, partial head recognition, and alarm recall.
Mixed scenarios remain the previous limited four combinations; the study
does not establish generalization to arbitrary simultaneous failures and
attacks or real SIP implementations.

## Sixth-stage selective security attribution and novel mixed pairs

Run 47504257461 found 182/196 correctly classified mixed windows, but
100% false security positives on excluded service outage and 94.59% on
excluded authentication failure. The no-Isolation-Forest variant had
97.63% alarm recall at 0.968% normal alarm rate on the all-family cohort.
The new guard defaults to no Isolation Forest, learns positive-security
and competing fault-only nearest-neighbor support from incident training
windows, uses relative transaction and evidence features (no scenario IDs),
and calibrates the support contrast and distance cap on validation only.
It prefers <=5% worst-family false security positives and >=80% retention
of initially correct positive attack-head decisions when feasible. The
guard defers unsupported positive security decisions to unresolved; it
does not assert a benign cause, negate the security head, hide the alarm,
or change the fault head. Observed transit silence always defers a positive
security decision, including potentially real attacks during service outage.
This is conservative and may reduce mixed recall; a nearest-neighbor score
is not an independent security attestation. Scores can overlap for truly
indistinguishable attacks and faults. The new benchmark has eight training
and eight disjoint test mixed pairs, staggered onset/recovery, fresh seeds
5101–5304, eight excluded fault-family folds, same-observation baselines,
and guard/no-TICD/no-open comparisons. All pure families remain represented
except the excluded one. Full outage can mask injected attack activity;
the mixed label describes injected causes, not necessarily observable
evidence. The previous generator's defaults are unchanged. No real SIP
validation or statistical superiority claim is made.

## Seventh-stage temporal attribution and validation-pair separation

All nine guard experiments (47505694301) completed. The old guard reduced
known fault-only positive security decisions from 2.77% to 1.66%, but exact
mixed recall fell from 72.34% to 45.53% on unseen pairs. Excluded routing
misconfiguration still yielded 77.59% positive attack decisions.
The temporal stage uses current and trailing two polls, masks stale or
unverified transaction measurements, and keeps missing values and validity
counts. No future measurements enter inference features. The three pair
sets (8 each) are disjoint across fit, validation, and test. Validation
guard calibration separately constrains retention on attack-only and
mixed windows (80% target each) and worst fault-only family false security
(5% target); infeasibility is disclosed. A high attack score may bypass
the relative-distance criterion only within calibrated absolute positive
support; observed silence still forces deferral. No gate hides alarms
or asserts a negative attack decision. A separate temporal HGB comparator
gets the same additional features, and a temporal multilabel model
without the guard is retained. Eight new independent test run seeds,
6101–6308 split ranges, and per-run metrics support later paired analysis.
The family exclusion folds still share the test cohort. These features
do not establish intent, and indistinguishable causes remain unresolved
in principle. The earlier guard is preserved for comparison.

## Eighth-stage stable alarm budget and evidence-aware TICD

Run 47507593070 completed all nine experiments. Temporal Guarded reached
99.34% alarm recall, 1.83% normal FPR, 67.22% exact mixed recall and
1.20% fault-only positive security decisions. One run had 6.70% FPR.
The paired TICD Macro-F1 improvement was not significant on eight runs.
This iteration adds causal local residuals relative to the preceding
12 polls (minimum six valid, median/IQR with fixed floors) without any
test-label or future-window access. Local baselines may be contaminated
by persistent incidents; raw features remain in the model. The same
validity masks are supplied to TICD and no-TICD comparators. TICD
invariant weights are normalized over actually observed components;
missing components use a finite scaling placeholder plus explicit
validity indicators, not a normality assertion. Stale/unverified report
features are masked. The new separately trained anomaly HGB and hard
availability flags define the operational alarm; a positive cause head
cannot bypass it. Unalarmed positive cause decisions are deferred for
review, not made negative. The frozen alarm threshold is selected to
satisfy 1% normal FPR in every validation run when feasible. Hard-alert
floor infeasibility is reported. No guarantee under test shift.
Training and validation deliberately include multiple capacities and
both topologies; the test uses fresh seeds and disjoint mixed pairs,
not wholly unseen topology. 8 train, 6 validation, 12 test simulations
with fixed capacity schedules; eight family-exclusion folds. Compare
pooled vs worst-run threshold, local features, old invariant handling,
head-max vs independent binary detection, no guard and no TICD.
Keep previous implementations intact. The binary gate may reduce
cause recall, so report both alarm and diagnosis metrics and deferral.
No external SIP testbed evidence is available.

## Calibration defect correction

Run 47514933822 exposed a degenerate choice in the link-degradation
exclusion: threshold .95 plus margin .05 yielded no positive security
decisions and exact attack/mixed recall zero in both stable variants.
The shared calibration now excludes unreachable positive boundaries,
requires minimum validation exact recall .50 for every class and .70
for each positive head in the relevant pure and mixed subsets, and
checks the 5% fault-only positive security target jointly. The guard
additionally requires .80 retention separately in pure attacks and
mixed windows and a 5% worst-family false-security target. If jointly
infeasible, recall-feasible solutions take priority over the security
target (smallest violation); otherwise maximize minimum relative recall
and explicitly record infeasibility. No claim that these targets can
always be met. Stable calibrates its independent anomaly gate before
head and guard selection, using actual gated decisions in validation.
Zero positive denominators are reported as failed retention.
Unit tests cover conflict, separability, impossible scores, all-defer,
zero denominators and gate semantics. An explicit regression reproduces
the previous excluded-family train and validation seeds for both TICD
variants. The nine-series rerun uses the unchanged seeds/capacities;
it is a development regression, not an independent confirmatory test.
Past commits preserve the original results. No test labels used for
threshold selection.

## Joint diagnostic threshold and guard search

Regression run 47518512773 fixed the degenerate link-degradation exclusion
(Macro-F1 .4471 -> .8407; exact attack recall 0 -> 78.53%, mixed 0 ->
66.76%). However, the all-family exact attack recall fell to 68.37%.
JointStableDetector keeps the same learned scores, validity features,
and independent worst-run anomaly gate. It searches both head thresholds,
independent uncertainty margins and guard policies together on validation.
It evaluates final four-class confusion counts, with unresolved decisions
counted as misses, and keeps absolute class/head recall and conditional
guard retention constraints. Worst-family fault-only false security is
constrained after the guard (pooled when no guard), with explicit
infeasible fallback, not an assertion that all constraints are achieved.
No positive cause can bypass the alarm gate. The search uses cached
confusion-count matrices and deduplicated masks; the selected counts are
verified against actual inference. It is an exhaustive finite-grid
search, not global continuous optimization. The no-guard variant does
not enforce the silence veto and is a diagnostic ablation only.
New seeds 8101–8108, 8201–8206, 8301–8316, 16 test realizations, unchanged
pair separation and capacity schedules, eight family exclusion folds.
Compare joint and sequential calibration on identical features/scores,
TICD and no-TICD, no-local and head-max alarm ablations. The prior
implementations remain unchanged. No external SIP testbed confirmation.

## Independent simulated route-plane observations

Run 47524358598 confirmed joint calibration improvement (paired p=.00519),
but the excluded routing-misconfiguration fold had 62.42% positive
security decisions and only 9.06% correct fault attribution. The original
transaction generator represents malicious diversion and erroneous routing
via the same covert_redirect perturbation. A new optional route-plane
sidecar models approved next-hop distribution, installed configuration,
and actual forwarding distribution for proxies. Both accidental runtime
defects and malicious configuration changes are allowed; neither cause
has a unique signature. The master samples forwarding counts with
independent RNG and transport loss, and retrieves noisy config snapshots.
Missing/stale snapshots and insufficient observed INVITEs are explicitly
unavailable. The sidecar does not modify the original transaction counts
and cannot be interpreted as measured packet traces, true installed state,
or cryptographic attestation. Route evidence is unavailable on non-proxies.
Benign reroute changes the approved distribution. In the standard regime,
configuration-path frequencies are .8 for routing faults and .2 for
compromise; ambiguous stress equalizes them at .5 and increases dropout
and stale snapshots. This is a modeling assumption, not a measured
frequency. The same sidecar data are supplied to baseline and enhanced
models (the baseline ignores new columns). Compare flow only, flow+config,
TICD and no-TICD, guard support and no guard. Fresh seed ranges 9101–9316,
same split pairs and capacity schedules. All eight LOFO folds plus two
ambiguity stress series. Report routing-specific attribution and benign
reroute false alarms, not just aggregate metrics. No feature directly
contains scenario labels or the route mechanism flag. Config and actual
route effects can be observationally indistinguishable; a mismatch is
not proof of malicious intent. The legacy simulator's internal honest
zone median is used by the modeled attacker, not directly exported as
a new detector feature; the existing simulator remains a limitation.
No real SIP validation.
