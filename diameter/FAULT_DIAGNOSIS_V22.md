# Diameter V22 — multimodal benign composition profiles

V21 succeeded technically, worst FPR 0.4481% for profile diagnosis,
but pure held-out interface outage recall was 1.77% and cause recall
0.087%. Mandatory temporal confirmation reduced other recall.
V22 tests multiple benign composition modes because normal rerouting
in the simulator also changes interface shares. This is a plausible
mechanism for overlap, not a proven attribution of V21 failure.

Five paired arms: original supervised, robust gate, matched V21
(full policy including confirmation), multimode alert, multimode
diagnosis. V21 controls refitted on identical fresh TRAIN/CAL. New
arms use robust gate without mandatory confirmation. No changes to
the four physical mechanisms, episode scheduler, attack generator.
Normal TRAIN CU compositions only, with preceding 30 normal windows,
normalized by interface count sum, pooled causal 6/18/30 windows,
minimum support and 100 effective counts. Square-root transform;
eight MiniBatchKMeans prototypes per supported configured role.
No scenario metadata, no test adaptation, no hidden node identity.
Distance to nearest normalized prototype in Hellinger geometry.
Separate CU and tap scores; unsupported role or absent current
observation means no profile evidence. CAL thresholds per role and
channel cap additional normal alarms at 0.1% each; robust gate
0.15%, total <=0.35% per calibration view. Insufficient role
support disables that role profile. Same-interface composition
agreement represented by min of two nearest-mode distances within
same span (not proof of identical direction or independent errors).
Strict fault label only for uncertain alarms with both channels
and low available tap attack score; incremental cause error limits
as V21. No direct replacement of attack/mixed labels. CAL constraints
not TEST guarantees. Choice of eight prototypes and count support
experimental. Unknown family exclusion maintained before simulation.
 
20 jobs, 220 worlds, 1320 hours, 45 distinct seeds across paired
folds, seven views, five independent repeats/family. Preserve
active-window and pure-episode metrics, print role-stratified audit
summaries. No independent real stand verification. Main unchanged.

## Correction after first CI attempt

Run 47523585726 stopped before simulation: 91/92 unit tests passed.
The profile-alert helper now explicitly uses object dtype rather than
truncating `uncertain` in fixed-width NumPy string arrays. Added full
synthetic calibration-to-decision test with both profile channels,
normal controls, pure attack and mixed preservation. Simplified the
matched V21 calibration tuple interface. No scientific parameters or
simulated scenarios changed. Independent `audit_v21` job reads the
archived V21 score audit and prints score/threshold margins without
refitting on TEST. The restarted V22 experiment is still prospective.
