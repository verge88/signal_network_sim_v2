# Финальный эксперимент Diameter — 3150 часов независимого TEST

Зафиксированный контроль Recal 0065: 95.75% fault recall, mean FPR
.3566%, max 1.0173% (349/350 views below 1%) on run 47551521998.
Keep both previously calibrated policies unchanged. New strict
policies Final 0045 (primary fixed before TEST) and Final 0055
(total CAL caps .45/.55%, baseline .20/.25%, ML .12/.15%).
Recalibrate on 30 fresh six-hour worlds, 150 paired sensor views.
Frozen model heads and unchanged simulator mechanisms. No use of
the earlier problematic TEST sample in fitting. Source archive hash
checked. Preserve prior 6 arms plus 2 strict arms.

175 test jobs, 35 replicates per scenario group, 3 distinct worlds
each: 525 independently seeded worlds, 3150 TEST hours and 180
CAL hours = 3330 hours excluding historical training. 1225 paired
test views, not 1225 independent worlds. Five scenario groups,
each contains four original and one of five added known families.
All nine included in original training. Fixed seed lists and
manifest checks; one model shared across tests. The primary is
predeclared, not selected on the final TEST results. Report all
operating points; strict max FPR <1%, mean fault >=90%, attack >=90%,
mixed >=80% are targets, not guaranteed.

Outputs: summary CSVs, complete raw metric/episode/confusion/role/
fault/attack CSVs, model and world manifests, paired stratified
cluster bootstrap 95% CIs (4000 draws), XLSX with 15 summary sheets and one definitions sheet,
per-family and condition statistics, exceedances and calibration
comparison. Confusion counts in standard view only to avoid counting
fast world five times. Episode correctness means three consecutive
correct cause labels, not necessarily exclusive; delay conditional
on detection. No exact subtype classifier claim.
Use existing diameter_generate_plots.py --fault-final-dir
with plot_diameter_print.py style and Out, 16 figures in PNG 600 dpi,
PDF and SVG; Russian captions. No fabricated ROC/PR or training
curves for frozen discrete decisions. All outputs archived by Actions.
No independent real stand or LOFO validation in this run.
Main and prior versions unchanged.
