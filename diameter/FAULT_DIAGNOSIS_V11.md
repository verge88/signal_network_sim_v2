# Diameter fault diagnosis v11 — causal temporal evidence
Development experiment following V10 (run 47398181344). V10's selective
generation refiner did not produce consistent overall gains. Baseline
worst-condition mixed recall averaged 78.24%, and pure cache-stall cause
recall under fast CU updates was 72.29%. V11 tests a temporal decision
stage without adding or removing anomaly alarms or changing the simulator.
 
Three arms on identical newly seeded worlds: Reserve matched (V10 base
cascade), Selective generation (V10 refiner fitted and calibrated anew),
and Temporal evidence (base cascade plus causal trailing evidence).
The latter uses the existing attack/fault head scores, not labels, future
windows, or simulator event metadata. A normal decision, a node boundary,
or an interval gap resets history. At most nine 15-second windows are used.
The policy can resolve uncertain cases or upgrade pure cases to mixed when
both heads have enough high-score evidence; it never directly swaps attack
and fault or downgrades a mixed decision. It does not need the additional
generation sensor. It still depends on the available base KIE/traffic
observations; it cannot recreate missing evidence.

CAL-only selection over fixed 3/5/9-window and 1/2/3-vote grid plus disabled
fallback. Per-view constraints: direct cause cross-confusion <=5%, max
pure-to-mixed error increase <=1 pp, nonnormal macro-F1 loss <=0.002.
Objective: worst then mean balanced recall over three causes and three
difficult groups (compromise, cache stall, relevant mixed), then overall
nonnormal F1. Constraints apply to CAL, not guaranteed TEST. V10 comparator
uses original selection criteria. All policies frozen before TEST.
70 new seeds, 90 six-hour worlds, 10 paired TEST quality views, 260 distinct
episodes per condition. No pooling paired views as independent samples.
The test logs report per-cause, subtype, episode and false-alarm metrics;
no claim of improvement unless measured. This is a known-family simulation
study, not open-set or external operational validation. Main unchanged.
