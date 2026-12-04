# Diameter fault diagnosis v10 — selective cause refinement

V9 (47395597391) did not yield consistent overall gains from feeding
report-generation activity to all four specialists. This experiment
keeps the v8 global reserve detector as a frozen gate, with identical
v9 simulator, sensor mechanisms, and quality views. Three arms:
Reserve matched (retrained control on fresh worlds); Selective KIE
(conditional refiner without diagnostic activity features); Selective
generation (same refiner with 13 v9 diagnostic features). Both refiners
are HGB three-cause classifiers trained on identical augmented TRAIN
rows for pure compromise, pure cache stall and mixed involving either.
No truth-based filtering of candidates at inference. The two refiners
use identical training rows, labels, parameters, weights and quality
routing, differing only by diagnostic input columns. Selective KIE
also receives the traffic observation features, not just KIE; its
name denotes exclusion of generation activity features.

The base detector's four HGB scores, thresholds and decisions are
shared exactly. A candidate may refine only a base abnormal window
when the current diagnostic observation exists and its last-20-window
availability is at least 50%. The larger of compromise/cache head
scores must exceed a calibrated multiple of the larger other-attack/
other-fault score. Conditional refiner confidence and scope (uncertain
only, or all eligible abnormal decisions) calibrated on CAL only.
Confidence is a classifier score, not a causal posterior. Candidate
labels are attack, fault or mixed. No alarm creation or suppression.
No diagnostic observation => exact baseline decision, including for
Selective KIE, to isolate the contribution of the activity features
under a matched routing constraint. Total anomaly recall, raw FPR,
confirmation FPR and false notice starts must be identical across
arms in every paired test. FPR may exceed 1% in an unseen world;
the refiner neither fixes nor worsens that base property.

Policies chosen from a fixed grid including disabled fallback, with
worst then mean balanced recall of the three target groups, then
overall nonnormal macro-F1 as tie-breaker. Each CAL view must meet
direct cross-confusion <=5%; maximum pure-to-mixed error may increase
by at most 2 percentage points relative to base, nonnormal macro-F1
may decrease by at most 0.005. These are CAL constraints, not promises
on TEST. 0.35% CAL base normal FPR as v8/v9. Policy may remain disabled
if no eligible improvement. All settings frozen before TEST.
Ten independent repeats, 90 six-hour worlds, 540 model hours,
70 distinct seeds, 260 distinct scheduled episodes per condition.
Ten paired TEST views unchanged from v9; nine quality combinations
for augmented refiner TRAIN and CAL. No test selection. Report fraction
of all windows whose cause label was changed, per-subtype and episode
metrics, uncertainty, paired statistical comparison. Sensor remains
a synthetic noisy observation of report calculation events, not
attestation or proof of intent. No new attack mechanisms. Main branch
unchanged. No real deployment claims.
