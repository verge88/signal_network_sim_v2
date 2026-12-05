# Diameter V15: leave-one-fault-family-out

Four folds, each excludes an entire technical fault mechanism before
simulation in TRAIN and CAL (including its component of mixed events).
Retained attack schedules are identical. TEST includes all four fault
families, using matched schedules across folds and five independent
seeds. 20 jobs, 180 six-hour simulated worlds (1080 hours), 35 distinct
seeds across paired folds/conditions. 5 independent repeats per family,
not 20 independent repeats. Fast refresh is unseen in TRAIN/CAL.
Three arms: two supervised HGB attack/fault heads trained on known
families only; benign-only Isolation Forest; hybrid. Isolation Forest
fits medians and missingness indicators only from TRAIN normal windows;
novelty-only alarms are uncertain, not asserted to be faults. The hybrid
splits the 0.35% CAL FPR budget across supervised and novelty branches
(0.175% each, supervised threshold no lower than original). Scores and
thresholds fixed before TEST. Report unknown pure/mixed window and
episode detection, correct cause attribution, false attack attribution,
uncertainty, known recall, FPR, and per-seed worst conditions. Separate
family summaries; paired bootstrap intervals descriptive (n=5), no
claim of confirmatory significance. No real testbed validation and no
claim to identify a specific unseen mechanism. No new attack models.
V14 test expectation fixed: a high attack score at t=0 no longer
contributes at t=3 under a three-window horizon. Production code unchanged.
