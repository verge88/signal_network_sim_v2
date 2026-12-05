# Diameter V13 — expanded-domain and role-conditioned calibration

V11 had a single repeat exceeding the 1% test FPR requirement (maximum
4.5331%). This experiment isolates the anomaly gate: no temporal cause
refiner, no change to feature extraction or the four specialists.
Compare three matched arms: original Reserve matched gate (three
calibration worlds, three observation qualities); Expanded global
(five calibration worlds, five observation qualities); Expanded role
(same expanded calibration, role-specific conservative quantiles).
Training worlds and features are identical across arms; extra CAL
worlds and mid/transition quality are not used in training. Fast CU
refresh remains unseen in TRAIN and CAL. The global and role gates
cannot be lower than the original threshold; they only suppress alarms,
never relabel retained cases. Role threshold is the maximum of the
per-view empirical upper quantiles at 0.35% CAL FPR, floored by the
original gate. A role with fewer than 300 normal rows in any view, or
an unknown role, uses the expanded global threshold. Role is configured
node type, not scenario or event truth. No online fitting. Correlated
windows mean this is not a finite-sample statistical guarantee.

Fresh 90 distinct seeds across 110 six-hour worlds (660 hours), 7
paired test observation conditions, 260 distinct episodes per condition.
Diagnostic-only duplicate views omitted because this base cascade does
not consume generation diagnostics. Report per-run worst FPR, share of
runs meeting <=1% in every test condition, role-specific FPR, recall,
episode results, and paired comparisons. No test threshold selection.
Expanded calibration is more expensive; both expanded methods share
that cost. A lower FPR may reduce anomaly recall, so any improvement
must be judged jointly. This is not open-set or external testbed
validation. Main unchanged.
