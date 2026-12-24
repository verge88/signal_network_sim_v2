# Paired service-continuity experiment, protocol frozen before evaluation

Offline simulation only. Run from repository root with Python 3.11 and numpy 2.3.5.
For each profile P, run PYTHONPATH=. python study_grid/series.py P i for i=0..3, then python study_grid/evaluate.py P.
Each i is a disjoint shard. CSV output in out/. No test-based retuning.

Independent seed blocks 62401–62412 CAL, 62413–62440 TEST. Full cross of
two rates, two reserve capacities, H=60/120 s, h=10/20/30 s and m=1/2.
No polling, polling only and one change for new requests. Common exogenous
requests within pairs; internal events need not use the same random draws.
One jittered arrival per spacing, onset uniform in [60,120), 2 s deadline,
2 s decision delay, 5 s actuation. The controller never receives onset, label
or scenario duration. Keep misses, premature switches and negative gains.
Nominal runs matched by rate, H=120, high reserve. No return switch.
For each policy screen on CAL: max nominal probability of a switch before
observation end <=10%, worst probability of no valid switch within 45 s
<=20%, and peak monitored average load <=10% under nominal capacities.
These are experimental budgets, not standards. Maximize worst mean Q
across the eight cells. If none pass, explicitly label unconstrained best.
Freeze before TEST. Report paired percentile bootstrap by seed, 5000 resamples.
Estimate g by ratio of mean switch gain to mean fraction remaining for each
rate and reserve at H120/h10/m1 on CAL. Test gain prediction g*f on held-out
seeds using measured time, including separate assessment on the other cells.
Fit no parameters to test. Record pre-switch spillover, early events, missed
responses and negative effects. Accuracy conditional on observed response time
is not a forecast of the detector. No claim of an operator deployment.

Reduced IP service study, **not** a replay of the original window detectors.
Uses bytes per message from local SimulationConfig and ControlUnitConfig for
Diameter/SIP. SBA uses SbaConfig lam_base/et_mean/max_concurrent_streams,
native Http2Connection admission and UDM service mapping, assumed 800 B leg.
SBA requires pandas 2.3.3. Control sizes and pair counts from thesis Table 2.10.
Two directional FIFO servers per path. 30/40 requests per second, rate reference
R=40 times mean forward bits per procedure. Healthy effective capacity 2R,
impaired 0.65R, alternate 0.50R/1.25R per direction. These are service budgets,
not physical line rates. Capacity sampled at enqueue. Reject if work would take
>1.5 s incl. waiting. Propagation 2 ms, independent uniform message sizes
75-125% of mean. Diameter: request/answer. SIP: INVITE, 2xx, ACK, no redirects.
SBA: service request/response. Correct peer and semantic success assumed
on completion. No application retries, corruption or active threats. Service
time exponential 20 ms (SBA 50 ms). Control requests spaced by 2 ms, reply
after 2 ms. If at least half the pairs fail to return by 350 ms from cycle start,
mark window; decide at +2s. Not a classifier. Route all new requests after m
consecutive marks and 5s reconfiguration. KIE continues on original route.
Peak share here uses admitted control bits per direction / nominal capacity
over the interval [0,stop+3]. Same random external trace, sizes and delays.
