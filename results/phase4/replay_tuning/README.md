# Matched configuration search for the retraining comparison

The fixed-configuration uniform-delay sweep had one boosting configuration and one neural configuration, with no validation search. This sensitivity analysis gives each family two configurations per seed and delay. Boosting uses the existing 31-leaf and 15-leaf choices. MC-NGODE uses widths 16 and 32, with five training epochs per fit and the original replay loss. The first candidate wins exact ties. Each family gets equal numbers of validation comparisons, while computational costs differ.

For each validation snapshot from 30 to 34, each candidate trains afresh on the eight most recently released snapshots. At validation step v with delay d, this gives steps v-d-7 through v-d. Each candidate scores every transaction at v. Pooled AP on known outcomes across all five validation steps selects the configuration. The neural validation scaler uses the common eligible prefix through step 22. The deployment scaler uses the fixed-replay prefix through step 27. Neither scaler uses labels.

The final validation outcome is available at step 34+d. We only apply the selected configuration after that release, and score the common late period, steps 43 to 49. The chosen configuration is shared by both the recent fit and its frozen-history comparator. The frozen fit uses only labels through step 35-d, preserving the original experiment's training history. The recent learner uses the most recently released eight snapshots at each score. The frozen-history comparator is deployable after selection; this experiment makes no predictions for dates before selection completes.

The saved selection and validation-prediction files cover all candidates, seeds and reported delays. The report command recomputes validation AP, verifies the selected candidate and fit cutoffs, and checks test identities and outcomes against the existing verified reference. Paired pointwise intervals use the same nonwrapping, within-regime snapshot draws as the original uniform-delay replay. Each draw reranks known outcomes for each seed, and the analysis averages paired differences over fitted seeds. The intervals condition on those seeds and configurations.

```sh
python phase4_replay_tuning.py boosting
python phase4_replay_tuning.py neural
python phase4_replay_tuning.py report
```
