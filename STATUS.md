# Phase 2 outcome

Random forest and histogram gradient boosting both beat the compact MC-NGODE revision on pooled illicit average precision in every matched seed. Mean AP across the full test period was 0.7747 for forest, 0.7690 for boosting, 0.6478 for MC-NGODE and 0.2190 for logistic regression. MC-NGODE's seed standard deviation was 0.0234. The logistic and boosting configurations returned identical scores across seed settings to the precision of the reported AP.

At the step 43 boundary, MC-NGODE fell from 0.7719 to 0.0346 mean AP. Boosting achieved 0.0340 in the later period. The small late-window difference provides insufficient evidence for a stability advantage. Boosting also had the lowest pooled Brier score. The paired non-wrapping snapshot bootstrap placed the entire interval for MC-NGODE minus forest below zero. Its interval was approximately −0.1305 to −0.0697 for the difference in mean snapshot AP.

The experiment ran on verified Elliptic CSVs, with five neural checkpoints, five seeded runs per comparator, full prediction exports, validation selection records, budget bounds, calibration bins and censored detection records. The real-data gradient and excitation perturbation tests passed. The trained checkpoint passed HTTP parity on a fixed 100-transaction induced graph from the fitting period with absolute tolerance 0.00001.

The original workspace scripts were unavailable in this checkout. The comparators were reconstructed with scikit-learn. The neural experiment uses lagged network activity, a compact deterministic solver and an arrival-volume excitation kernel. The results do not measure the value of historical geopolitical data. Elapsed time to an external label or investigation is unobserved. Steps 35 to 49 were inspected in earlier project development. Phase 3 has not begun.

See results/phase2/summary.csv, per_step.csv, budget_summary.csv, reliability.csv, paired_pooled_ap.csv and paired_snapshot_ap.csv for the underlying comparisons.

## Phase 3 outcome

The matched tuning search widened the frozen-model gap. Mean pooled illicit AP was 0.6119 for MC-NGODE, 0.7760 for forest and 0.7649 for boosting. The corresponding mean snapshot APs were 0.4135, 0.5163 and 0.5212. Neural components helped relative to specific ablations, but shuffled graph and matched hybrid controls do not establish a gain from genuine topology. The strongest late-period improvement came from recent-window boosting under timely hypothetical feedback. See PHASE3_SUMMARY.md for estimates and intervals. Raw scores and paired comparisons are under results/phase3.

## Phase 4 claim map

With the prespecified eight-snapshot window and one-step delay, boosting reached 0.5272 late pooled AP versus 0.0405 frozen. The paired gain interval was 0.1139 to 0.5939. At eight steps the recent and frozen APs were 0.1189 and 0.0330. The decline across intermediate delays was nonmonotonic. This result describes labels arriving on the replay schedule.

* **Evaluation protocol.** The Protocol and models section explains how checkpoint reuse, temporal overlap and label-dependent sampling leak information. Table 1 and Figure 1 use the corrected split. Full snapshot scoring still assumes that the batch has closed.
* **Frozen models.** Table 1 gives the matched-tuning ranking for both pooled AP and equal-weight snapshot AP. Both tree families outperform MC-NGODE on both measures over the full test period. Table 1 and Figure 1 also include the five-seed EvolveGCN-H and ROLAND-GRU runs. Every transaction ID appears in a single snapshot, so the ROLAND comparison cannot test memory for returning nodes. Figure 1 gives the step-specific counts and AP. The late-period results are much weaker.
* **Topology and neural components.** Table 2 reports paired controls. The apparent equality between the forest degree-shuffle point estimate and its lower bound came from rounding to three decimals. The audit script repeats and reranks whole snapshots with scikit-learn to check the paired estimate and both quantiles. Table 2 now gives five decimals. The neural degree shuffle improves AP. Genuine upstream forest features have a small advantage over their degree shuffle but add little over local attributes. The score hybrid gives no clear improvement relative to its row-matched forest. Excitation has a negative pooled contrast. The lagged activity comparison is a small within-model effect.
* **Feedback delay.** The Feedback timing and retraining section, Table 3 and Figure 2 show the late-period grid and its paired frozen comparator. Every fit records the earliest and latest training step. The Calendar tests cover every requested cell. The withheld-outcomes test checks both tree families and MC-NGODE on a real snapshot.
* **Review workload.** Figure 3 describes calibration among known outcomes. Table 4 and Figure 4 compare the prespecified eight-snapshot boosting policy with its matched frozen model at each review budget. The bounds span the possible outcomes of unknown reviewed transactions. Table 4 labels the retrospective best window separately.
* **Scope across datasets.** The card-fraud paragraph in Limitations summarizes the ULB replay. The full estimates remain in results/phase4/external. Updating reduced pooled AP and increased mean hourly AP for both delays. This is a test on another payment system, with one deterministic boosting configuration. The study has one Bitcoin dataset.

### Ranked reviewer objections

1. The Elliptic test period was inspected during earlier model development. Its results cannot give an independent estimate of performance for the retrospectively winning policy. The preselected boosting policy offers a less selective comparison but still uses the same period.
2. Label arrival times and the selection process for investigation are unobserved. A fixed delay releases all eventually known labels on the same schedule regardless of the model's review queue. Recovery in that replay does not establish operational recall.
3. The late period is short and has very few observed illicit transactions in some steps. Fixed-seed, pointwise block intervals omit model selection uncertainty and give unequal inclusion probabilities to boundary snapshots.
4. Generalization to another Bitcoin regime remains open. The short card release changes the target, unit of time, population and feature representation. The secondary comparison disagrees across the two AP estimands.
5. Graph controls address the tested architectures and features. The neural learner is compact, the macro input measures network activity, and anonymized features restrict interpretation. Genuine links could still help another model or another task.
6. The replay uses fixed configurations and delay-matched training cutoffs. It compares operating policies at the close of a batch. Differences across delays include changes in the initial eligible training sample.
