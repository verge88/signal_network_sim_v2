# Diameter fault diagnosis v3

v2 achieved 97.14% anomaly-window recall, 0.502% normal FPR, 0.8977
macro-F1, but pure compromise and cache fault cause attribution remained
66.68% and 55.14%, respectively (run 47365452470). This v3 pilot compares
three matched configurations on 5 independent repetitions.

- Dual diversity matched: v2 two-head classifier with same v3 TRAIN/CAL.
- Dual dynamics: adds 16 causal report-change features. Distances of
  log-transformed message counts, command-profile proportions and
  relative changes in three report statistics, each with current value,
  rolling mean and near-zero fraction at 10 and 30 intervals, plus
  contrast of profile and count stability.
- Subtype fusion: four HGB heads (compromise, other attack, cache fault,
  other fault) trained on the same features and rows. Combine each pair
  by maximum into attack and fault scores; use v2 selective decision and
  two-domain calibration. Mixed windows can be positive for both causes.

Invalid reports and long gaps are not treated as identical reports.
No labels, hidden state, direct impairment or internal processing times
are used as model inputs. The v2 calibration procedure is reused:
normal FPR <=0.8% and pure attack/fault cross-confusion <=5% in each
CAL domain, maximize worst then mean nonnormal macro F1. Constraints
are empirical, not TEST guarantees. Thresholds frozen before TEST.

Three TRAIN (two original cache, one intermittent), two CAL (one each),
two paired TEST (one each) six-hour realizations per repetition.
35 worlds, 30 distinct seeds, 210 simulated hours, 130 distinct test
episodes per condition. In intermittent cache mode, the existing
fault cache refreshes probabilistically at 0.12 per polling interval,
rather than being frozen throughout the episode. This is a new
synthetic technical fault variant, not empirical failure calibration.
The same seed and event schedule are retained for paired TEST;
random-number consumption can diverge, so individual traffic samples
need not be identical. TEST conditions are paired, not independent.
No new attack mechanism. Cache failure can obscure evidence of compromise;
in this model, a joint cache/compromise event need not reveal both
causes. No claim to infer intent without supporting independent evidence.
Results by pure subtype and cause, condition, paired differences,
worst condition per repetition, and joint FPR budget compliance.
Exploratory n=5. Main branch and previous dissertation results unchanged.
