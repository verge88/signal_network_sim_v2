# Diameter fault diagnosis v4

V3 (run 47366728276) found all 130 held-out episodes per condition, but
Subtype Fusion correctly attributed only 72.24% of mixed windows with
constant cache stalls (88.40% with intermittent stalls).

V4 evaluates three paired configurations:
- Subtype matched: v3 four HGB heads, re-trained and re-calibrated.
- Joint evidence: an additional binary head trained to identify jointly
  present attack and technical fault. Mixed decision requires support
  from both cause scores and the joint score. Conflicting evidence is
  uncertain. This changes both the score and decision policy.
- Temporal joint: the same heads and policy family, with causal moving
  averages over the current and four previous consecutive windows.
  History resets at missing intervals or node boundaries.

All configurations use identical v3 input features and TRAIN observations.
Two CAL worlds, maximum normal FPR 0.8% and pure attack/fault direct
cross-confusion at most 5% per domain. New policies additionally limit
false mixed attribution separately for pure attacks and faults to 10%
in each CAL domain. The objective remains worst then mean nonnormal
macro-F1. All thresholds fixed before TEST. Calibration constraints
are empirical, not TEST guarantees. Five independent repetitions, 3 TRAIN,
2 CAL, 3 paired TEST six-hour realizations per repetition, 40 worlds,
240 simulated hours, 30 distinct seeds. Test seed shared across three
conditions: constant cache, intermittent 0.12 refresh probability,
and held-out 0.35 refresh probability (never TRAIN or CAL).
The last condition is a synthetic sensitivity study, not a new
empirically calibrated fault mechanism. Identical event schedule
across paired conditions, but RNG trajectories can differ.
130 distinct episodes per condition. Report normal FPR before and after
three-window confirmation, false notice starts per monitored node-day
(normal at start), direct cross-errors, pure-to-mixed and mixed-to-pure
errors, uncertainty, subtype metrics and episode metrics. Confirmation
can persist after an episode; operational false-confirmation metrics
include this. No hidden labels or internal state in predictors; joint
labels are used only during supervised TRAIN and CAL. Five repetitions
remain exploratory. No claims of causal identification of malicious
intent or validation on operator fault logs. Main branch unchanged.
