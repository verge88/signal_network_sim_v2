# Diameter V23 — causal local interface contrast

V22 completed run 47524037698. Matched V21 vs V22: unknown pure
interface outage recall 1.56% vs 27.78%, correct cause 0% vs 20.17%,
pure episode detection 1.90% vs 36.19%, exclusive correct 0% vs
30.48%; worst FPR 0.4432% vs 0.4537%. All 20 runs <=1%.
V21 archived audit confirms fast standard CU mean q95 of unknown
pure score 0.3214 vs mean threshold 0.7075. V22 fast CU role-mean
q95 0.1392 vs 0.2128; nominal q95 0.2570. These are averages of
stratum quantiles, not pooled quantiles. The cause threshold audit
is unconditional; not a false-positive rate of the gated diagnosis.

V23 tests a complementary local temporal profile, unchanged V19
physical mechanisms and fresh seeds. Compare a 3/8/18-window
current pooled interface share and per-observed-window mean volume
with 90-window history ending 30 windows earlier. Require at least
40 valid reference observations, 200 effective messages, current
observation, 2/5/12 current supports and 60 effective messages.
Only reference share >=15%; score is minimum of relative share
decline and relative absolute rate decline, clipped [0,1]. Common
load reduction alone yields zero share decline. Joint score is
minimum of CU and tap on same interface and span. No future samples,
labels or episode metadata at inference. Reference can become
contaminated by long incidents or adjacent events; no claim that
history is guaranteed normal. No new attacks or injected observables.

Six matched arms: supervised, robust gate, full V22 refit, local
alert, combined alert, combined diagnosis. Local thresholds per role
and channel (CU .07%, tap .07%, joint .06% incremental normal CAL
budget); robust gate .15%. Combined uses V22 as parent with additional
margin threshold frozen on CAL residual 0.35% total budget; may
disable added alarms if budget exhausted. Added diagnoses only for
uncertain with jointly supported local decline and available low
tap attack score; incremental wrong pure-fault assignments
<=1% per attack/mixed class and <=.1% normal per CAL view.
Existing attack, mixed and fault labels unchanged. A low attack
score is not proof of no attack. Separate pure episode and active
window metrics. CAL bounds not TEST guarantees. Fixed parameters
are targeted development assumptions, not empirically validated.
20 jobs, 220 worlds, 1320 hours, 45 distinct seeds across paired
folds, seven test views; n=5 per held family. No external stand
validation. Main unchanged.
