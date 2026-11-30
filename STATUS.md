# Phase 2 outcome

Random forest and histogram gradient boosting both beat the compact MC-NGODE revision on pooled illicit average precision in every matched seed. Mean AP across the full test period was 0.7747 for forest, 0.7690 for boosting, 0.6478 for MC-NGODE and 0.2190 for logistic regression. MC-NGODE's seed standard deviation was 0.0234. The logistic and boosting configurations returned identical scores across seed settings to the precision of the reported AP.

At the step 43 boundary, MC-NGODE fell from 0.7719 to 0.0346 mean AP. Boosting achieved 0.0340 in the later period. The small late-window difference provides insufficient evidence for a stability advantage. Boosting also had the lowest pooled Brier score. The paired non-wrapping snapshot bootstrap placed the entire interval for MC-NGODE minus forest below zero. Its interval was approximately −0.1305 to −0.0697 for the difference in mean snapshot AP.

The experiment ran on verified Elliptic CSVs, with five neural checkpoints, five seeded runs per comparator, full prediction exports, validation selection records, budget bounds, calibration bins and censored detection records. The real-data gradient and excitation perturbation tests passed. The trained checkpoint passed HTTP parity on a fixed 100-transaction induced graph from the fitting period with absolute tolerance 0.00001.

The original workspace scripts were unavailable in this checkout. The comparators were reconstructed with scikit-learn. The neural experiment uses lagged network activity, a compact deterministic solver and an arrival-volume excitation kernel. The results do not measure the value of historical geopolitical data. Elapsed time to an external label or investigation is unobserved. Steps 35 to 49 were inspected in earlier project development. Phase 3 has not begun.

See results/phase2/summary.csv, per_step.csv, budget_summary.csv, reliability.csv, paired_pooled_ap.csv and paired_snapshot_ap.csv for the underlying comparisons.

## Phase 3 outcome

The matched tuning search widened the frozen-model gap. Mean pooled illicit AP was 0.6119 for MC-NGODE, 0.7760 for forest and 0.7649 for boosting. The corresponding mean snapshot APs were 0.4135, 0.5163 and 0.5212. Neural components helped relative to specific ablations, but shuffled graph and matched hybrid controls do not establish a gain from genuine topology. The strongest late-period improvement came from recent-window boosting under timely hypothetical feedback. See PHASE3_SUMMARY.md for estimates and intervals. Raw scores and paired comparisons are under results/phase3.
