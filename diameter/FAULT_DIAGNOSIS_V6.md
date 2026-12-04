# Diameter fault diagnosis v6 — independent sampled traffic evidence

v5 showed that four HGB specialists with the original v2 calibration
remain the best overall control; reweighting and separate thresholds
reduced joint attribution. v6 retains that exact four-head architecture,
training algorithm and calibration policy. The simulator is extended
with an independent synthetic sampled observation of per-node offered
traffic. It is an abstraction of a separate observation plane, NOT an
actual packet tap, attestation, authenticated measurement or proof of
malicious intent. The original model does not simulate individual
packets/directions or a physical mirror port; direction counts are
synthesized from the modeled inbound/outbound ratio. A real instrument
would require placement and validation against delivered packet traffic.

The sensor receives only five aggregate offered interface counts and
the modeled direction ratio, never scenario/attack/fault flags. It uses
separate per-node RNG streams, binomial sampling, uncertain per-node
gain, lognormal sampling variation and stochastic burst outages.
Standard rate 20%, weak rate 5%; gain log-SD 0.08/0.15; outage entry
probability 0.015/0.08 and recovery 0.60/0.25 per window. Estimates are
extrapolated using nominal sampling fraction; realized sampling rate
is not exposed to classifiers. Low sample counts yield missing direction
estimates. Sensor measurement is taken from generated offered counts
before report masking, not a direct ground-truth feature at inference.
Sensor integrity and independence from the compromised application are
assumptions of this synthetic experiment. The simulator and CU traffic
are unmodified by sensing; no real cost or timing measurement is claimed.

Three matched configurations:
- Subtype matched: v3/v5 control, original features only.
- Independent traffic: plus 15 sampled-traffic and past-only features.
- Traffic + consistency: plus 22 discrepancies and trailing absolute
  discrepancy statistics between sampled traffic and fresh valid KIE.
  Invalid or unavailable current pairs have missing residuals; history
  uses past comparable samples within the window, never stale reports.
All arms train on identical rows, calibrate independently with the same
v2 decision policy and CAL criteria (normal FPR <=0.8%, direct pure
attack/fault cross-confusion <=5% in each domain). No CAL constraint
on pure-to-mixed attribution for any arm; measured separately. No
hidden labels in features, no actual sampling-rate or gain as features.

10 independent repeats, 3 TRAIN, 3 CAL, 3 paired TEST six-hour worlds
each. Fresh seeds, 90 worlds/540 hours, 70 distinct seeds. Standard sensor
on all TRAIN/CAL. TEST constant, intermittent 0.12, previously unseen
0.35 refresh; the last is additionally evaluated with weak sensor
instead of standard on the exact same base observations, without
re-simulation, re-training or recalibration. Thus 4 test conditions but
only 3 generated test worlds per repetition, not 4 independent samples.
260 distinct scheduled episodes per condition, paired across conditions.
Explicit bit-identical baseline predictions between fast and fast_weak.
Compare per-window and exclusive episode metrics, false notice starts,
paired bootstrap and Wilcoxon/Holm (within each metric/condition).
No TEST selection. Sensor availability and mean sampled messages
reported. No new attacks or production-network operations. Main and
historical runs unchanged. Real validation would require independent
trusted measurement, realistic transport and overhead accounting.
