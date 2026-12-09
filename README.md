# Illicit transaction detection on Elliptic under temporal shift

This study compares transaction features, graph models and retraining with delayed labels. Read the [paper](paper/main.pdf), [reproduce its tables and figures](paper/README.md), or inspect the [results and limitations](STATUS.md).

The repository includes the experiment code, original benchmark scripts, per-transaction predictions, and fitted artifacts used by the service. The training instructions below cover the Phase 2 model.

## Phase 2 experiment

Use Python 3.11. Obtain the Elliptic dataset ZIP from ellipticco on Kaggle. The loader checks the SHA-256 digest of each uncompressed CSV before reading it. Run from the repository root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-phase2.txt
export ELLIPTIC_ZIP=/path/to/elliptic-data-set.zip
python -m unittest audit.probe_gradients
OMP_NUM_THREADS=2 python train_phase2.py
python summarize_phase2.py
MCNGODE_RESULTS=results/phase2 python -m unittest audit.probe_gradients
```

The notebook calls the same two experiment entry points. Each seed writes raw scores and ground truth for every transaction in steps 35 to 49, including unknowns. A repeat training run overwrites the result set. To regenerate tables only, run the summarizer. Use the seed 42 checkpoint with service:app under an ASGI server.

## Protocol

Fit on steps 1 to 29, select on 30 to 34, evaluate on 35 to 49. Every model sees the same labeled rows for the node objective and the same 93 local features. Unknown nodes remain in full directed graphs and in review queues. Scalers use only fitting snapshots. The tree and linear comparators select one of two fixed configurations by pooled validation AP. The neural model selects its epoch by the same metric, with a ten epoch cap and patience of three. The selection file uses a one-based epoch for the neural model and a zero-based index into the candidate list for each baseline. Logistic regression is deterministic under the selected solver. Its five runs are reproducibility repeats. The project previously inspected this historical test period.

## Architecture and serving inputs

This compact revision uses graph attention, an explicitly differentiated RK4 trajectory, attention over solver states, and a BiLSTM auxiliary head. The auxiliary target is a contemporaneous known-label prevalence proxy. Snapshot-level context consists of the previous snapshot's log node count, log edge count, fraction with zero indegree and fraction with indegree at least two. Log counts use log1p. The first snapshot uses zeros. This operationalizes macro conditioning as lagged network activity. Historical GDELT alignment is unavailable. The excitation term is a learned exponential kernel over the last four observed arrival volumes, oldest first, each divided by 10,000. This is a Hawkes-style covariate. There is no point-process likelihood or identified causal effect. The probe tests numerical influence and gradient flow. A causal attribution or performance gain from an individual module requires an ablation.

POST a snapshot to /score with raw f1 through f93 in release order, directed edges as source and destination row indices, previous_snapshot_summary and previous_volumes as defined above. For parity, use identical graph boundaries. The service loads the checkpoint and both training transforms. The Phase 2 service replaces the archived demo scoring path. The archive's simulator, drift and explanation endpoints have not been migrated.

## Reading the evaluation

Use a fixed score cutoff of 0.5. AP and ROC-AUC use known labels. ECE uses ten equal-width probability bins. Seed standard deviations are sample standard deviations. The review queue takes the ceiling of the budget times the entire snapshot population, breaking ties by transaction ID. Precision bounds assign unknown reviewed cases to the licit or illicit class. Known-label recall divides confirmed hits by all known positives. Known-only precision excludes unresolved reviews.

Each illicit transaction appears at one observed snapshot. Detection at that snapshot has observed delay zero. A missed transaction is right-censored at its last observation and excluded from the conditional delay mean. These data cannot identify time from criminal activity onset or time to investigator confirmation. The split around the shutdown includes step 43 in the later period. Paired pooled AP differences use matching seeds. The percentile bootstrap estimates differences in mean per-snapshot AP conditional on the fitted seeds, using contiguous blocks of three sampled separately within each period. Blocks never wrap or cross step 43. The interval and pooled AP table have different estimands.
