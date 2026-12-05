# Diameter V16 — independent generation evidence under leave-family-out

V15 showed that unseen pure cache stalls were detected in 52.48% of
windows, never correctly attributed as fault, and labelled attack in
37.67%; the IF hybrid reduced detection to 33.65%. V16 is a
development response to that observation, not a blind discovery of an
unknown mechanism. It reuses the noisy independent computation-event
sensor from V9; no new attack or fault mechanism. Same leave-family-out
simulation protocol as V15, on fresh seeds, all four exclusions.

A trailing absence-of-generation fraction is calculated for delivered,
integrity-valid reports paired with an available monitor observation,
using at least 8 pairs in 20 or 24 in 60 windows. Unavailable current
pair means no evidence. Lost reports or lost instrumentation do not
count as missing computation. The independent sensor is simulated
instrumentation of actual report calculation, not attestation or
proof of attack intent. Fixed windows/support chosen for this experiment.

Three matched arms: known-family supervised HGB; same frozen detector
with an extra evidence alert classified uncertain; evidence diagnosis
with same alarms as second arm but sufficiently strong evidence
resolves uncertain to fault hypothesis and downgrades attack to
uncertain, leaving fault/mixed unchanged. A pure attack can still
produce evidence; no claim that a missing computation proves cause.
The evidence alert threshold uses only the residual 0.35% CAL normal
FPR budget after the base alerts; strict exceedance with conservative
ties. Stronger cause threshold additionally limits evidence exceedance
to <=1% of pure attack CAL windows per view. No threshold selection
on held-out families. All policies frozen before TEST.
 
Four folds x five repeats, 180 six-hour simulated worlds, 1080 model
hours, 35 distinct seeds across paired folds; ten paired quality views
include weak/off diagnostics. Diagnostic outage must give exactly base
predictions. Report known/unknown detection, fault attribution,
incorrect attack attribution, episode detection, FPR, uncertainty.
Descriptive bootstrap, n=5 per family. No external testbed claim.
The method is conditional on availability of independent instrumentation.
Multiple simultaneous technical fault mechanisms remain a separate task.
