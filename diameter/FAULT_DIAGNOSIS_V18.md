# Diameter V18 — non-exclusive cause hypotheses

V17 increased correct pure held-out cache-stall window attribution
from 9.05% (matched V16) to 32.20%, but mixed-as-fault increased from
1.17% to 10.21% (max condition mean 20.75%). V18 explicitly separates
hard diagnoses from unresolved hypotheses; this is a targeted
development response, not blind discovery.

Five matched arms on fresh seeds, all four family exclusions: V17's
four arms plus Nonexclusive evidence. On windows where V17 adds a
fault-only label over V16, V18 instead retains a pending attack and
fault hypothesis with hard label uncertain. If a separate independent
traffic-only attack classifier also exceeds a frozen threshold, the
hard label becomes mixed. No V16 fault-only or existing mixed labels
are modified. Thus V18's hard fault-only decisions are exactly those
of V16 and the incremental mixed-as-fault error of V17 is structurally
removed, not promised below an absolute target. V18 does NOT inherit
V17's improvement in hard pure-fault attribution.

Tap-only HGB learns attack/mixed vs others on TRAIN with available tap,
using 14 explicit tap traffic features; no CU, residuals, generation
evidence or simulator labels at inference. Missing current tap gives
score -1, not evidence against attack. The CAL threshold is at least
0.8, raised to cap added hard mixed labels among each of normal, pure
attack and pure fault windows at 1% per calibration view. Strict >
with conservative ties. Thresholds never selected on TEST; test errors
can exceed CAL caps. Traffic and generation observations are distinct
sources but not assumed statistically independent. Evidence of absent
generation is not proof of cause or intent.

Hypothesis metrics distinguish confirmed labels and explicitly pending
hypotheses; ordinary uncertain has no positive cause assertion.
Report strict cause metrics without crediting pending labels as
correct; separately report fault hypothesis retention, both hypotheses
in unknown mixed, retained attack hypothesis, and erroneous attack
hypothesis in pure unknown fault, plus pending load. All hard alarm
decisions unchanged from V16. Complete diagnostic outage exactly
returns supervised baseline. 20 jobs, 180 six-hour worlds, 1080 model
hours, 35 distinct seeds across paired folds, ten test views; n=5 per
family, descriptive paired bootstrap. No multiple-fault or real
testbed verification. Main unchanged.
