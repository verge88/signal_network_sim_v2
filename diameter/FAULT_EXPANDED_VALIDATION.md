# Expanded baseline and FPR calibration

Prior run 47548197165: Robust 008 fault recall 94.231%, mean FPR
0.3368%, max 1.2319%; 104/105 views <1%. The sole failing job
already had baseline FPR 1.1327%. No tuning on that test sample.

Freeze all heads from archived robust model and verify checksums.
Reconstruct V26 split and structural decisions, assert equivalence
to original chain on one fresh CAL view and first standard TEST view
per job. Raise split thresholds separately on fresh CAL, choose
budget allocation .25/.50/.75. Structural profile retains inherited
role thresholds plus nonnegative common margin; compare current
margin and causal current-plus-3-of-last-5 confirmation. No future
or labels at inference; reset at node/gap. Recalibrate additional
fault/collapse head gates on residual per-view total budget. Mixed
threshold unchanged. Two total CAL caps .65/.85%, baseline .25/.35%,
split .15/.20%. Selection CAL only, priority to attack recall >=90%,
then weighted CAL recall, then additional head CAL objective from
previous version. Original policies retained for paired comparison.

30 fresh CAL worlds (150 views), 150 fresh TEST worlds (350 views,
50 jobs, 10 repetitions per scenario group), 1080 model hours
including calibration, six methods. All nine known families remain
represented; five groups each combine original four and one new
family. No claim of LOFO or real stand validation. New test seeds
separate from earlier experiments. Report FPR contributions,
maximum, exceedance counts, mean and minimum recall, per-family
window/episode metrics and stratified cluster bootstrap 95%
percentile intervals of mean recall/FPR (not maximum or future
risk guarantee). Paired views not independent. Target average fault
recall >=90%, max FPR strictly <1%. Main untouched. No dissertation
text edits. No changes to simulator scenario mechanisms.
