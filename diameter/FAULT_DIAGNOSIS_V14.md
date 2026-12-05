# Diameter V14 — joint gate and temporal evidence

Development follow-up to completed V12 (47508220334) and V13
(47508622519, all 10 experiments succeeded; original aggregation failed
on a stale diagnostic column). V13 recovery uses the original archived
run outputs, not retraining. V12 episode constraints reduced the V11
conflict increase in fast observation but did not guarantee improvement
in every TEST condition. V13 role gating lowered maximum observed FPR
from 0.6319% to 0.3871% on its fresh seeds, with lower recall.

V14 runs five paired arms on 90 new distinct seeds (110 six-hour worlds):
original reserve; expanded global; expanded role; expanded global plus
V12 persistence; expanded role plus V12 persistence. Both temporal
policies are calibrated separately on the same 25 CAL views. The
calibration episode and pure-to-mixed constraints are V12's, with a
per-direction cross-confusion cap of max(5%, parent cross-confusion):
if the parent already breaches the target, the refiner may not worsen it.
Disabled policy remains a valid choice. CAL constraints are not TEST
guarantees. Each temporal arm preserves all parent alarm decisions.
The primary comparisons separate the contribution of the gate from the
temporal stage; no choosing a winner using TEST for deployment. Seven
paired test conditions, 260 distinct scheduled episodes per condition;
same simulator and feature extraction as V13; fast CU update unseen
during training/calibration. No additional generation sensor. No new
fault mechanisms, open-set or external testbed claims. Main unchanged.

V13 aggregation-only changes now trigger the archive recovery workflow;
model and test changes still trigger the full V13 experiment. Manual
dispatch remains available for full V13.
