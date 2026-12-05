# Robust FPR calibration

Latest refinement run 47546642302 balanced fault classification
97.6205%, mean FPR 1.1799%; previous high recall 94.6601% and
0.6967%. Source heads frozen from archived model with checksum.
Recalibrate on 15 fresh worlds, all five sensor views (75 paired
views); target total normal FPR caps .6%, .8%, .9% independently in
every CAL view. Allocate residual budget after baseline alarms,
choose collapse/persistent collapse and allocation on CAL only.
Preserve existing baseline decisions and balanced mixed gate; if
baseline alone exceeds cap, record infeasibility and add no normal
alarms in that calibration view. No TEST-based calibration.
45 new six-hour TEST worlds, 15 jobs, 105 paired views. Eight arms
(five original and three robust). Evaluate mean and maximum FPR,
number of views/jobs >=1%, per-family window and episode recall,
joint target average fault recall >=90% and max FPR <1%.
All nine families seen in source training; this is not LOFO.
No new physical mechanisms, no model refit. CAL bounds not
guarantees on TEST. Main unchanged. Prior artifacts preserved.
