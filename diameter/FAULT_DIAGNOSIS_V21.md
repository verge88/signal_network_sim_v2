# Diameter V21 — persistent and separately calibrated interface profiles

V20: all 20 jobs succeeded. Unknown interface outage detection was
0.035% for baseline, 0% for robust/profile arms; pure episode recall
0%. No extra profile alarms. Worst FPR 2.3053% baseline, 1.7721%
robust/profile. Possible saturation by low sample counts in weak tap
and one shared threshold is a hypothesis, not a proven explanation.
V21 records channel-specific score distributions and thresholds in
score_audit.csv (CAL and TEST; TEST audit never used for fitting).

Five matched arms on fresh seeds, unchanged V19 physical scenarios:
supervised, expanded global gate, confirmed gate (current alarm and
>=3 alarms in trailing five windows, reset at node/gap), separate
profiles, profile diagnosis. Causal 6/18/30 window pooled proportions,
support 4/12/20 windows, >=60 effective messages, 50 pseudo-counts
towards normal TRAIN role median. Current observation required. No
single-window maximum. CU and tap thresholds separately calibrated
using half of remaining normal CAL alert budget each, max over all
25 CAL views. Union stays within empirical 0.35% CAL budget;
robust/confirmed gate uses 0.15%. Confirmation can reduce recall.
New profile alarms uncertain. Strict fault label only for uncertain
with joint same-interface/window evidence and available low tap-only
attack score; constrain added false fault labels on CAL as in V20.
No direct overwrite of existing attack/mixed labels. Missing tap
does not count as evidence against attack. Diagnostic sensor not
used. No claim of independent statistical errors. All profile and
confirmation choices are experimental development assumptions.
 
20 jobs, 220 worlds, 1320 hours, 45 distinct seeds across paired
folds, seven views, five independent repeats per family. Preserve
LOFO exclusion before simulation and pure/active episode metrics.
Audit score availability, quantiles, maximum, threshold and fraction
exceeding threshold separately for normal, unknown pure and unknown
mixed observations. No post-test selection; no external validation.
Main unchanged.
