# Rebuilding the paper

Run from the repository root with Python 3.11, the versions in requirements-phase2.txt and matplotlib 3.11.2. The tracked prediction files are sufficient for rebuilding the Elliptic policy tables and paper.

```sh
python phase4_stats.py
python phase4_replay_tuning.py report
python phase4_epoch_search.py report
python paper/weber_reference.py
python phase4_control_intervals.py
python paper/build.py
tectonic paper/main.tex
```

To refit Elliptic, set ELLIPTIC_ZIP to the original Kaggle Elliptic archive. Run the calendar tests and replay each learner. The replay checks its output against the transactions in the release and writes a digest for each prediction file.

```sh
python -m unittest test_phase4_availability
for family in forest boosting neural
do
    python phase4_sweep.py --family "$family"
done
```

For the secondary comparison, set ULB_ZIP to the creditcardfraud archive from the ULB Machine Learning Group and run `python phase4_external.py`. The script checks the CSV digest before fitting. Scores use elapsed hours from the first recorded transaction. Each hour becomes eligible at the close of the scoring hour after the specified delay. The data omit actual label arrival times. [ULB release](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The manuscript generator reads frozen comparisons from results/phase3/tables, fitted scores from results/phase2 and results/phase3, and replay outputs from results/phase4. Summary intervals use paired contiguous blocks sampled separately within each regime. Per-step results flag scarce positives. Queue bounds describe unresolved outcomes. They have a different interpretation from bootstrap intervals.
