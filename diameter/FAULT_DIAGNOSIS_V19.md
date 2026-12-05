# Diameter V19 — partial Diameter interface service unavailability

At the user's request, replace report_cache_stall with
partial_interface_outage in the **new** primary four-family experiment.
V1–V18 source, results and workflows remain unchanged; V18 completed
run 47516528475 is a historical stress test and must not be omitted
when reporting the development history. No claim that V19 improves
over V18 merely because a difficult family was replaced.

New mechanism: local partial unavailability of a Diameter interface
service (aggregate simulation abstraction). Before synthetic traffic
generation, attenuate the dominant configured interface weight by
25–90% as a function of severity; scale the total offered/observed
synthetic message rate by the remaining total share, so other
interface expected rates remain unchanged. Preserve existing
scenario overrides and command composition. No extra link loss,
processing delay, stale cache or report suppression is injected by
this fault. It represents partial service loss in the counters,
not a transaction-level protocol or actual measured availability
model. No new attack mechanism. Constant outage in nominal mode,
12 of each 20 windows in intermittent mode, 3 of each 5 in fast mode.
These are simulator assumptions, not empirically fitted parameters.
The fast pattern is unseen in TRAIN/CAL. The scheduled incident
label includes temporary recovery windows; interpret window recall
accordingly. No cache mechanisms run in V19.

Four families: transport degradation, processing slowdown, service
overload, partial interface outage. Preserve episode allocator and
attack schedules, replace fault before simulator construction;
exclude each held family from TRAIN and CAL including the fault
component of mixed events, preserving the attack component.
Use the identical V18 five comparison arms, input schema and
calibration protocol, with fresh seeds. Generation evidence arms
are retained as controls, not assumed effective for new fault.
20 jobs, 180 six-hour worlds (1080 hours), 35 distinct seeds across
paired folds, ten test views; five independent repeats per family.
V19 evaluation uses the new fault list, never the removed cache class.
All comparisons within the new experiment are matched. Not external
testbed verification and not a claim of arbitrary unknown-fault
identification. Main unchanged.
