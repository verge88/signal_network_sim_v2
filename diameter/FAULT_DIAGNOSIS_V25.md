# Diameter V25 — persistent empirical-tail profiles and node robust calibration

V24 completed run 47528377568. Matched V22 vs accumulated V24:
unknown transport pure recall 71.38% vs 79.67%, cause 69.48%
vs 76.63%; interface outage 22.22% vs 22.47%, pure episode
recall 31.43% vs 29.52%. Split gate alone max FPR 0.4522%
(20/20 pass), accumulated diagnosis max FPR 1.6182% (16/20).
V25 retains split gate and full matched V24/V22 controls.

Fit sorted benign empirical reference distributions per configured
role and channel for V22 global and V23 local scores. TRAIN only,
at least 300 observations and 120 preceding normal windows,
standard/weak/off views. Conservative empirical tail rarity
-log10((number >= score + 1)/(N+1)); ties common, missing -1.
Profile score maximum of causal 5/10/20-window median rarity
(support 3/6/12, current valid required) and simultaneous
global/local rarity (minimum). Separate CU, tap and joint
channels; joint inputs inherited from prior score definitions,
not statistical independence. No anomaly labels or future at
inference; local history may contain faults. Unsupported roles
or missing reference produce no profile evidence.

Role thresholds calibrated on CAL only, incremental profile budget
0.15% allocated 40/20/40%; split gate 0.20%. Node robust thresholds
are max of role thresholds and worst supported normal-node
threshold across CAL views, incremental per-node budget 0.30%
(same allocations), minimum 300 normal windows. Node IDs used only
to group histories and CAL constraints, never learned predictor
or deployed node-specific parameter. This bound is CAL-only,
not guaranteed on unseen nodes. No direct replacement of existing
attack/mixed labels. Added fault label only for uncertain and
joint rarity plus low available tap attack score; incremental
CAL cause error bounds preserved. No forced attribution from
missing observations. Separate role-only and node-robust arms.

Seven arms, 20 jobs, 220 worlds, 1320 hours, fresh seeds (45 distinct
across folds), seven paired views, five independent repeats/family.
No changes to physical scenarios, LOFO exclusion, active/pure
episode measures or main. Parameters experimental; no real
testbed verification.
