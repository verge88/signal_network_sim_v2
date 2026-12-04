# Diameter fault diagnosis v8 — calibration reserve

V7 (47389807899) reduced mean FPR below 1% in all six test conditions
using multi-quality augmentation, but only 7/10 repetitions met the
1% limit simultaneously in every condition for either robust sensor or
quality fallback. V8 therefore compares conservative threshold policies,
without adding attack mechanisms or changing the feature space.

Four matched arms:
- Subtype matched: KIE-only control.
- Robust matched: v7 Robust sensor, identical training/CAL procedure on
  fresh worlds, not the archived fitted model.
- Reserve global: exact same robust model scores and cause thresholds;
  replace only the anomaly gate with the maximum of the existing gate
  and conservative empirical quantile across nine CAL views, target
  normal-window FPR <= 0.35%.
- Reserve role: same model scores and cause thresholds; compute separate
  empirical anomaly gates for each observable node type (MME, HSS etc)
  across CAL views, normal-window FPR <= 0.35% within each represented
  type and view. Never lower gates below Robust matched; default to
  global reserve for a previously unseen type. These are calibration
  constraints, not finite-sample confidence guarantees. Gate changes
  can only suppress abnormal decisions, not relabel their cause;
  sensitivity may decline. Type-specific gates may be unstable when
  normal-window counts are small. Report type-level FPR as well.

Three TRAIN, three CAL, three paired TEST six-hour worlds per repeat,
10 repeats: 90 worlds/540 hours, 70 distinct seeds, 260 distinct test
episodes per condition. Existing sensor streams at 20%, 10%, 5%, or
complete blackout. TRAIN/CAL use 20%, 5%, and blackout as in v7. Seven
TEST views, including a new held-out transition condition on the fast
cache-refresh world. Synthetic 80-window blocks cycle through
20%, 10%, 5%, and blackout. Raw counterfactual sensor streams are
spliced BEFORE causal feature extraction, independently of event
labels; no access to future data. This is a stress test of transitions,
not a detailed sensor recovery process. Intermediate 10% and transitions
are TEST only. No extra world or independent repetition is claimed
for the extra view. Sensor availability-qualified fraction inherited
from v7 is descriptive only; no routing in v8.

Compare paired quality and false alarms, worst-condition metrics,
budget compliance, strict exclusive episode recall and type FPR.
Paired bootstrap intervals and Wilcoxon/Holm within each metric and
condition; multiple conditions are dependent. No TEST selection.
Independent observation is still synthetic and assumed trusted; no
claims about deployment, intent, or calibrated real fault rates.
Main branch and historical results unchanged.
