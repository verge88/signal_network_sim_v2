# Diameter V17 — risk-constrained fault attribution

V16 completed successfully: across ten views, the held-out cache stall
pure-window detection rose from 73.58 to 75.83%, attack misattribution
fell from 65.08 to 36.84%, but only 3.56% of pure windows were correctly
labelled fault. The maximum test FPR was 0.6071%. V17 evaluates whether
stronger independent generation evidence permits more decisive cause
attribution rather than abstention, without treating it as proof.

Four matched arms on fresh seeds: V16's three arms plus constrained
attribution. Identical V16 detection decisions. Reuse its diagnostic
evidence and threshold; only convert a parent non-fault diagnosis into
a fault hypothesis when the original evidence-alert label was attack
or uncertain, and the score strictly exceeds a CAL-only branch threshold.
For each branch and every CAL view, the additional fault labels among
all pure attack windows and among all mixed windows are limited to
0.5% per truth class (1% combined incremental budget). Thresholds never
lower than the V16 evidence-cause threshold; ties conservative; a
threshold of 1 disables changes. Existing mixed labels are untouched.
No guarantees on TEST, and not a guarantee of absolute false attribution
below 1% (the budget is incremental over V16). Missing instrumentation
returns the supervised baseline. No change to binary FPR or recall.
All four fault-family exclusions remain disjoint from training and CAL;
same 20 jobs, 180 six-hour worlds, 35 distinct seeds, ten quality views.
Report paired improvements against matched V16, including cross errors
and episode correctness, not just fewer attack labels. n=5 per family,
descriptive bootstrap only. This is a targeted follow-up to cache-stall
failures, not a blind discovery or real testbed verification. Multiple
simultaneous fault mechanisms remain outside this experiment.
