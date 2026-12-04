# Diameter fault diagnosis v5 — balanced specialists

v4 showed that an extra joint classifier and uniform temporal averaging
did not improve the four-head control under the studied conditions.
This study retains the original simulator and v3 feature space, and
compares three matched arms: Subtype matched (v3 heads and v2 decision
policy, re-fitted), Separate thresholds (same exact scores, separate
mixed decision thresholds, constrained subtype-balanced calibration),
Balanced specialists (same policy family, new training weights).
The four specialist classifiers and hyperparameters are unchanged.
Training weights blend 50% original class-balanced row weighting
with 50% subtype-pair balanced weighting, equal mass per episode
within each nonnormal subtype pair; normal is half the negative
mass where both normal and nonnormal negatives exist. Metadata is
used for supervised targets and sample weights only, never features.

Calibration on three independent worlds uses normal FPR <=0.8% and
direct attack/fault cross-confusion <=5% in every domain. New policies
also constrain pure-to-mixed attribution <=10% separately for each
pure cause. The six thresholds are searched using a finite initial
grid and up to three coordinate passes, not guaranteed globally
optimal. Objective maximizes worst then mean across calibration
worlds of the mean recall of five groups: pure compromise, other
pure attack, pure cache stall, other pure fault and mixed; then
worst cause macro-F1 as tie-breaker. Missing support produces
uncertainty. The new policy changes both threshold parameterization
and calibration objective; their effects are not separately isolated.
Gate and thresholds are frozen before TEST; all bounds are empirical
CAL constraints, not guaranteed TEST bounds.

10 independent repetitions, 3 TRAIN, 3 CAL (2 constant, 1 intermittent),
3 paired TEST (constant, intermittent 0.12, held-out 0.35 refresh
probability). 90 six-hour worlds, 540 simulated hours, 70 distinct
seeds; 260 distinct test episodes per condition, not 780 independent
episodes. Same event schedules across paired TEST, RNG trajectories
can differ. No new attack mechanism or fault mechanism. Full matched
comparison, no selection on TEST. Additional exclusive episode
recall: correct three consecutive windows AND no contradictory
three-window confirmation during that episode. This retrospective
metric does not change online decision logic. Report conflicting
episode rate, cause-specific results, raw and confirmed normal FPR,
false notice starts, and paired bootstrap intervals and Wilcoxon
tests with Holm correction across the three contrasts separately
within each condition/metric (not across all endpoints). Bootstrap
intervals are unadjusted; n=10 remains modest. No real operator
fault logs, no proof of malicious intent. Main and previous runs
unchanged. CI jobs limited to 15 minutes each.
