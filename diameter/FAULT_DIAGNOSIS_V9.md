# Diameter fault diagnosis v9 — generation activity evidence

V8 achieved the 1% FPR constraint across all seven TEST views for all ten
repeats, but compromise and cache fault attribution remained limited.
V9 retains the four HGB heads and global reserve calibration (0.35%
CAL normal FPR, 5% direct cross-errors). Adds a separately noisy
synthetic observation of actual invocations of the existing report
computation routine. Instrumentation wraps the computation; frozen
cache retrieval bypasses it. Some intermittent refreshes invoke it.
The masked computation path can also invoke it; an invocation does
not prove current inputs, correct content, integrity, or intent.
This is a coarse proxy for protected runtime instrumentation, not
a deployed attestation mechanism, and is specific to the modeled cache
mechanism. It does NOT read compromise flags, event labels, cache
membership or schedule. Independent RNG; standard miss/false-event
probabilities 5%/5%, weak 20%/18%; standard outage entry/recovery
0.02/0.65, weak 0.08/0.25 per window. Missing observation is NaN.
13 features: current availability, observed generation event, comparable
valid delivered KIE, absence of generation conditioned on comparable
KIE, and three trailing means (5/20/60 windows) for availability,
activity and conditional absence. No direct true generation flag in
features. Lost KIE is not treated as a failed computation.

Three arms: Reserve matched (v8 global, fresh TRAIN/CAL);
Generation evidence (same training rows + diagnostic features, normal
diagnostic sensor); Robust generation (Cartesian augmentation of traffic
standard/weak/off and diagnostic standard/weak/off, 9 paired views,
CAL on all views). Paired views do not increase independent sample size.
Same architecture and calibration constraints on applicable CAL views.
No test tuning. 10 repeats, 90 six-hour worlds, 540 model hours,
70 distinct seeds, 260 distinct scheduled episodes per condition.
Ten TEST views, original seven plus weak diagnostic with traffic blackout,
both sensors unavailable, and weak diagnostic during traffic transitions.
Weak diagnostic and blackout occur in robust TRAIN/CAL but transitions
and fast cache refresh are TEST-only. All views paired across same
test worlds; not 2600 independent episodes. Matched score comparisons
and exclusive episode metrics, bootstrap intervals and Wilcoxon/Holm
within each metric/condition. Test proves neither actual malicious
intent nor ability to distinguish arbitrary cache implementations.
Separate observation trust and instrumentation are assumptions;
no real resource or timing measurement. Main branch unchanged.
