# Diameter fault diagnosis v12 — episode-consistent temporal refinement

V11 run 47504708821 passed all checks. In fast CU conditions its temporal
arm improved window fault recall from 90.85% to 92.77%, mixed recall
from 93.00% to 95.72%, and cache-stall pure fault recall from 70.75% to
77.04%. However, conflicting episode rate increased from 2.31% to 3.46%;
exclusive correct episode recall fell from 97.31% to 96.15%. One of ten
repeats breached the 1% FPR limit in at least one test view. V12 isolates
the episode-consistency problem; its anomaly gate is unchanged and
therefore does not address the latter FPR limitation.

Three matched arms on 70 new distinct seeds: Reserve matched; V11
Temporal evidence (original policy); Episode-consistent temporal.
The latter requires a proposed cause to persist for 1, 2 or 3 consecutive
windows of the same node before replacing the current base label.
No future data, simulator episode ID or ground truth is available to
inference. History resets at normal windows, gaps and node boundaries.
Episode labels are used only for calibration and retrospective evaluation.

The fixed grid combines V11 horizons, votes and scopes with persistence.
Per CAL view: no reduction in exclusive correctly confirmed episodes,
no increase in contradictory confirmed episodes, direct cross-confusion
<=5%, pure-to-mixed error increase <=1 pp, nonnormal macro F1 loss <=.002.
Disabled fallback. Primary objective worst then mean balanced recall
over the six V11 groups, with episode and F1 tie-breakers. Constraints
are CAL-only, not guaranteed TEST. Compare window and episode metrics
on ten paired test views. Diagnostic sensor quality cannot change either
temporal arm; checked exactly. Same 90 worlds/540 hours and 260 episodes
per condition. No new fault or attack mechanisms. Known-family simulator
study, not independent testbed or open-set validation. Main unchanged.
