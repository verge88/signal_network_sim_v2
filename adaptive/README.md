# Adaptive service study, preregistered simulation protocol 2026-12-25

Offline study; run PYTHONPATH=. python adaptive/series.py PROFILE i for each
shard i in 0..3, then python adaptive/evaluate.py PROFILE. Use the versions
from the workflow. Builds on study_grid in this branch. Seed 63101-63132
(new, never used for tuning). No testing-driven threshold changes. Block is
one seed. Five arms: bare (no control), fixed (10 s, full switch), clock
(adaptive timing only), share (10 s, adaptive diversion), joint (both).
Random onset uniform 60-120s, 2 s deadline. Same eight static impaired cases
as study_grid; high offered rate with reserve reversing at t=130, both ways;
nominal both rates at high reserve. No change of already admitted requests.

A local queue monitor samples max residual FIFO workload (s) on original link
every 5s. Trigger a poll when elapsed time reaches 5s if >=200ms, 10s if
>=50ms, otherwise 30s. Actual intervals can also be 15/20/25. SS7: sum the
last two 5s bins in every arm; prior endpoint timeout threshold at one
endpoint. Switch only zone 0->1 to the alternate STP pair. IP: same delayed
or absent replies threshold as study_grid. Poll data only by t+2.
Alarm latches for the episode. Reassess allocation on each later poll.
Delayed telemetry (t-5) reports effective reserve after external use, no
knowledge of future service. Primary and alternate FIFO are separate. Estimate
offered demand from affected arrivals over last 10s and mean size in busier
direction (SS7 400/3 B, Diameter 500, SIP 1400, SBA 800). Route share =
min(1,0.8 * available budget / offered demand), rounded down in steps of
0.05. Ignore upward increments of 0.05 from a nonzero applied share. Act at
t+7 with persistent fractional accumulator. No separate cost of local sensors
or control plane telemetry. Counts of KIE bits cover all simulated polls,
including warmup through stop+3, and SS7 counts bit-hops. No restoration.
IP paths are reduced service models as documented in study_grid, not full stacks.

Primary endpoint: percentage completed within 2s among requests admitted or
rejected in impairment window. Compare joint-fixed and joint-bare by paired
mean and percentile bootstrap (5000, entire seed). Also report joint-share,
clock-fixed, share-fixed, joint-clock, nominal switch frequency, KIE volume.
Equal-weight static mean and worst static cell mean, dynamic cells separate.
No pooled inference across protocols, no multiplicity correction. Expect
failures when primary path is still congested after splitting or polling
is itself expensive. This simulation does not establish operator performance.
