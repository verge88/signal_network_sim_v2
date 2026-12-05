# Diameter V24 — split supervised gates and accumulated composition evidence

V23 completed run 47526558578. Matched V22 vs combined V23:
unknown interface outage detection 49.34% vs 50.43%, active-window
53.45% vs 55.13%, correct cause 31.24% vs 31.54%, pure episode
recall unchanged 63.81%, exclusive correct unchanged 47.62%.
Worst FPR 0.4859% vs 0.5238%, all 20 jobs <=1%.
Local contrast added little. Unknown transport detection dropped
from 90.51% supervised to 68.84% after conservative global gate.

V24 uses unchanged V19 physical worlds, fresh seeds, all four LOFO
folds and matched V22/V23 controls refit on the same TRAIN/CAL.
New split gate allocates 0.20% normal CAL FPR across attack and
fault heads with five candidate budget splits; common threshold
candidate included. Select only on CAL using worst then mean
anomaly recall over known attack/fault/mixed windows, then V2
cause quality (cross-confusion constraints). Conservative robust
fallback if no candidate eligible. Cause thresholds inherited
from matched baseline, no TEST optimization. Remaining 0.15%
CAL budget for role-specific profile alarms, allocated 30% CU,
20% tap, 50% joint. Accumulated profile uses maximum of existing
multiscale Hellinger distances and 5/15/30-window mean of short
composition distance, with supports 3/8/15 and current availability;
joint evidence uses minimum of channels on the same span before
integration. No future, no truth labels or hidden simulator data
at inference. Because mean is <= maximum over time, whether
integration actually improves evidence is an empirical question;
not a new physical measurement. Missing current channel supplies
no evidence. Unsupported roles disabled. Profile alert adds only
uncertain alarms; cause refinement only for uncertain and low
available tap attack score plus joint evidence, same empirical
CAL cause error bounds as prior versions. This does not prove
absence of an attack. Six arms, 20 jobs, 220 worlds, 1320 hours,
45 seeds across paired folds, seven test views; n=5 per family.
Separate active/pure episode metrics, channel audit and gate
thresholds. No external validation. Main unchanged.
