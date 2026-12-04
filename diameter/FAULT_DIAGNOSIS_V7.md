# Diameter fault diagnosis v7 — quality robust sensing and fallback

v6 (run 47388240715) improved nominal macro-F1 from 0.8953 to 0.9667
with sampled traffic and KIE consistency. But the weak sensor raised
mean FPR from 0.624% to 3.550% in the fast-refresh test; neither sensor
arm met the 1% budget across all conditions in any repetition.

v7 retains the four HGB heads, v6 features and v2 decision family.
Four arms, same base observations: Subtype matched (KIE only);
Standard sensor (v6 full sensor features, train/CAL standard only);
Robust sensor (train with three sensor views: standard 20%, weak 5%,
full blackout; CAL across all three views); Quality fallback (same
robust heads plus KIE-only heads, select enhanced scores only when
current independent observation is available and at least 50% of
the trailing 20 windows are available). This fixed routing rule does
not know the simulated condition or true sampling rate. Missing
observations are not replaced with truth. The same routed scores
are calibrated across all quality views, so during blackout the
fallback scores equal the KIE-only control exactly, but the decision
thresholds need not equal the control thresholds. No online retraining.

Paired training views are augmentation, not independent samples.
All arms use same 3 TRAIN worlds; 3 CAL worlds, 3 paired TEST worlds
per repetition, 10 repeats, 90 six-hour worlds, 540 simulated hours,
70 distinct seeds. Six TEST views: constant and intermittent cache
with standard observation, fast refresh (0.35) with 20%, 5%, 10% or
blackout. Intermediate 10% (same noisy outage process as weak) and
fast cache condition never TRAIN/CAL; weak and blackout used during
training. Identical event schedule across TEST cache modes and exact
same base observations across four fast views. Sensor modes are not
features. All arms use same calibration target 0.8% normal FPR and
5% direct cross-errors, per applicable CAL view. Robust training
and multi-domain calibration change together, so their individual
effects are not isolated. Routed vs robust isolates the routing
plus its recalibration. Report all test budget compliance, subtype,
episode, uncertainty and false notice metrics, availability and
routing fraction, paired bootstrap and Wilcoxon/Holm (four contrasts
within each metric/condition). No test selection. Complete blackout
must never route to the enhanced model. The offered-traffic tap is
synthetic, its integrity and isolation assumed, not validated on a
physical network. No new attack mechanisms. Main branch unchanged.
