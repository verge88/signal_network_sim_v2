# Diameter fault diagnosis v2

The v1 pilot (run 47363693078) attained mean anomaly-window recall 90.67%,
but only 51.77% correct fault attribution, 57.17% attack attribution and
51.84% mixed attribution. Cache stall and compromise were particularly
difficult; 32.39% of abnormal windows were uncertain.

New paired pilot uses the exact v1 simulator/scenarios and frozen
empirical traffic calibration. 5 repetitions, 2 TRAIN + 2 CAL + 1 TEST
six-hour worlds each, 25 distinct seeds (97101–97505), 150 simulated hours,
130 TEST episodes per model. The same training and test rows are used
across arms. No test threshold tuning. The prior v1 is re-fitted on new
TRAIN and first CAL world; it is not the archived model. HGB robust CAL
uses identical multiclass probabilities with two CAL domains, budget
0.8% FPR in every domain and at most 5% cross-confusion (pure attack
classified as fault or vice versa). Dual heads KIE trains two binary
HGB classifiers (attack present and fault present, mixed positive for
both). Dual heads diversity additionally uses 24 causal statistics of
fresh valid report fingerprints (joint S6a/Gx profile and full observable
report, windows 10/30/60, diversity, concentration, repeated fingerprint,
consecutive run fraction). Missing or invalid observations are not
counted as repeats; gaps reset history. No labels or internal fault
flags are used as model inputs. The gate uses max of the two scores.
Strong evidence of both => mixed; one high and the other low => single
cause; otherwise uncertain. Two-domain CAL maximizes worst then average
macro-F1 over the three nonnormal causes within cross-confusion bounds.
These are empirical calibration constraints, not guarantees on TEST.
The scores are not calibrated causal probabilities. There is no
requirement that the two scores sum to one. Previous pure cause and
mixed labels retained; pure per-fault/per-attack results are reported
separately. V1 and robust CAL use different policies by design; compare
dual heads with/without diversity under the same policy family to assess
new feature contribution. Fingerprint repetition can distinguish the
specific frozen-cache surrogate, not all real reporting failures or
malicious actions. Fault model remains synthetic. No external
validation, no claim of identifying intent. Exploratory n=5.
Each job <=15 minutes, three figures PNG/SVG/PDF, Excel and CSV.
