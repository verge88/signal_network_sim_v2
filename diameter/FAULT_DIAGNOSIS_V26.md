# Diameter V26 — structural selective interface attenuation

V25 completed run 47529623016. Matched V24 vs V25 unknown pure
interface outage recall 6.30% vs 3.42%, correct cause 6.08% vs
3.24%, worst FPR 4.7794% vs 4.0098%. Split gate alone worst FPR
0.2827%, all 20 repetitions <=1%. Node constraints did not change
the tail alert decisions on TEST. Retain the split gate, compare
matched V22 and V25, and change the feature rather than tune old cuts.

From benign TRAIN role prototypes, expand the ordinary composition
set by pairwise interpolations at .25/.5/.75. For each observable
composition x, compute distance to closest benign template.
For each candidate interface with template share >=.15, fit an
alternative with reduced share, preserving the relative shares
of remaining interfaces. Use observed share to fit the reduction,
never simulator fault strength. Require relative decline >=5%.
Score the positive improvement of Hellinger distance over benign
fit, weighted by sqrt(relative decline). Max over eligible
templates, interfaces and preexisting 6/18/30 causal spans.
Joint corroboration requires same candidate interface and span.
No new physical observables, labels, future, scenario metadata,
or hidden generator variables at inference. Missing observation
is unavailable. Nonselective aggregate load change alone cannot
create this composition signature. But legitimate traffic shifts
or other faults may mimic it; no unique cause identifiability.

This is a targeted mechanistic prior informed by previous failures,
not a blind unknown-mechanism experiment. Held-family data remain
excluded from TRAIN/CAL; no generated held-fault training examples.
Same physical V19 scenarios, six paired arms, 20 jobs, 220 worlds,
1320 hours, fresh seeds (45 distinct), 7 paired views, 5 repeats
per family. CAL-only role thresholds, split gate 0.20%, profile
0.15% allocated 35/15/50 to CU/tap/joint. Strict cause refinement
only for uncertain and joint support plus available low tap attack
score, same incremental CAL error limits. Does not prove no attack.
No changes to previous versions or main; no external stand.
