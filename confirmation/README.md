# Independent confirmation after the exploratory adaptive/ experiment

Use the adaptive/README.md design except:
* python commands use confirmation/ instead of adaptive/
* fresh seeds 63201-63232. Arms bare/fixed/share/joint as before, dual in place
of clock. No further tuning. Validate paired dual-fixed, dual-share, dual-joint
under the same new flows. Dynamic change occurs at uniform 25-75% through
the impairment instead of a fixed wall clock. Recreate with Python
random.Random(seed+17665).uniform(.25,.75) times H after onset.
* Dual uses identical pre-alarm timing and sharing as joint. After latch,
the five-second poll requires an alternate-queue delay >=0.20 s; otherwise
poll if elapsed >=10s and primary delay >=0.05s, or if elapsed >=30s.
Both sensors are local workload readings assumed available (their telemetry
overhead is not simulated). No information on fault onset or future capacity.
Same prior 5s budget reading, no implicit update in the absence of a poll.
* Primary confirmatory summary: equal-weight mean over eight static scenarios.
Also report worst case of these means, both dynamic cases and two nominal cases.
