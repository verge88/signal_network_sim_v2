# Diameter V20 — benign interface share profile

V19 partial-interface-outage holdout: 0.63% pure window detection,
0% correct cause, 25.5% combined pure/mixed episode detection;
maximum FPR 2.6452%. The combined episode metric may credit
detection of the accompanying attack, hence V20 separates pure
episodes and active pure outage windows. Simulator unchanged from
V19, including constant/intermittent/fast outage and recovery cycles.

Four paired arms: matched supervised baseline using original CAL
domains; expanded global gate (five CAL worlds, 25 views, target
0.15% empirical normal FPR, never lower than base); profile alert
using residual budget up to 0.35%; profile diagnosis. Profile fits
normal TRAIN only, median interface shares per configured role,
fallback pooled median for unsupported roles. Causal current/3/12/30
window weighted share deficits on CU and tap observations, minimum
support and current availability, typical share >=15%. Scores are
not calibrated probabilities. Joint corroboration requires same
interface and window. No label, event metadata or future samples at
inference. No adaptive update from TEST. New profile alarms initially
uncertain. Strict fault label only for uncertain windows with joint
corroboration and low available tap-only attack score (<=0.35);
threshold calibrated to limit incremental false fault labels among
pure attacks and mixed events to 1% and among normals to 0.1% per
CAL view. Existing attack/mixed labels never overwritten. These
are empirical calibration restrictions, not TEST guarantees.
Fixed profile choices are development assumptions, not empirically
validated standards. Generation-audit branches not evaluated because
they were ineffectual in V19 and cache fault removed. V20 does not
use diagnostic sensor observations. Four folds x five repeats,
220 six-hour worlds, 1320 model hours, 45 distinct seeds across
paired folds/conditions; seven paired views (no duplicated
generation diagnostic conditions). Fresh seeds. All held mechanisms
excluded before TRAIN and CAL simulation. Report pure episode
detection, active-window and incident-window detection separately.
No real testbed verification. Main unchanged.
