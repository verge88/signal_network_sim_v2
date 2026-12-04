# Diameter — distinguishing technical faults and attacks

Pilot based on dissertation commit d89da6e7523feba75deaeac2250694d9bc94aee2,
which includes the corrected compromise lifecycle and recurrence method.
The historical branch and main remain unchanged. The new simulator
subclasses the existing simulator; it retains topology, CU polling,
traffic generator and the five existing symbolic attack families.
Calibration is recovered from ten-seed-calibration, run 45599697858.
No new exploitation mechanisms.

Four technical fault families: endpoint link degradation (loss/delay
multipliers), local CU processing slowdown, nonmalicious offered load
increase with processing delay, and a stuck report cache. The last can
resemble compromise-related report recurrence. The overload is an
abstract surrogate, not a detailed server queue. No new fault modes are
empirically calibrated; fault severity and duration are synthetic.
Planned maintenance, traffic spikes, rerouting and roaming surges remain
normal. Fault labels refer to targeted endpoints, not inferred downstream
effects. Both attack and fault labels can coexist. The simulator's exact
internal loss probabilities, one-way delays, processing times, ground
truth, identifiers, times and scenario labels are excluded from predictors.
The feature allowlist uses CU delivery, RTT, integrity result, staleness,
observed traffic, role, past-only history and zone deltas. Invalid or
undelivered reports are unavailable, not zero measurements. Historical
recurrence is computed only for delivered, integrity-valid reports.
No independent real cryptographic or OS integrity attestation is claimed.

Five independent repetitions, two 6h training worlds, one 6h CAL and
one 6h TEST each, distinct seeds, randomized diurnal phase, 120 model
hours. Each world contains ten pure attack, twelve pure fault and four
joint episodes (and eight benign disturbances). 130 held-out episodes
per model. Existing attack generator used with randomized duration,
intensity and role-appropriate targets; not the historical test schedule.
60-window warmup excluded. Models trained on full TRAIN rows with balanced
class weights. Comparison of matched HGB with/without recurrence and
a reimplemented binary RF + original recurrence branch (not identical
to the archived cascade). RF is trained on normal/pure attack windows
only. All anomaly thresholds calibrated at normal FPR <= 1% on CAL.
HGB four-class conditional attribution uses per-class confidence thresholds
selected on CAL to aim for at least 90% precision and 20 accepted examples.
Abnormal windows with insufficient cause confidence output uncertain.
This is selective classification, not a guaranteed posterior or guaranteed
precision on TEST. TEST generated after frozen policies. Mixed is its own
class. Identical TEST observations across models. Report window FPR,
detection, correct attribution, cross-confusion, uncertainty and episode
recall requiring three consecutive alarms; no runtime reliance on labels.
Five repeats are exploratory; not a claim of significant improvement or
proof of intentionality. Need external fault logs, unseen fault scenarios,
severity sensitivity and more independent replications before deployment.
