# MC-NGODE reproducibility audit

**Decision:** reserve the notebook results for development. The current evaluation cannot establish performance on unseen time periods or the benefit of historical macro conditioning.

## Scope and references

Reviewed the supplied fincascade_v9.ipynb and the Python modules, simulator, dashboard, requirements and README in mcngode_api_v3.zip. Notebook citations use zero-based cell numbers and one-based source lines within the cell. API references are relative to the archive root. No notebook performance number is presented here as an independently reproduced result. The earlier benchmark workspace was absent at its previous path. Findings about those scripts below use the source visible earlier in this chat and cannot certify an updated checkout.

## Findings in order of impact

1. **Critical. Model selection uses the evaluation subjects.** Snapshots are ordered by step. The first 39 of 49 train the main model. Steps 40 to 49 select the checkpoint by validation ROC-AUC and patience, and exactly the same graphs produce the test table and five-seed summaries. Steps 35 to 39 therefore enter training despite belonging to the standard Elliptic test period. Node classification uses a fixed probability threshold near one half. The cascade sensitivity plot sweeps the *target definition* across all snapshots, including evaluation labels. The code demonstrates inspection of those labels, but cannot establish the history of every hyperparameter choice. See cells 10:16, 11:28, 17:1, 17:203 and 25:15. The original protocol trains through step 34 and tests through step 49. [Weber et al., experimental setup](https://arxiv.org/pdf/1908.02591)

2. **Critical. Labels determine the evaluation graph.** The builder keeps illicit transactions and samples remaining nodes from a mixed licit and unknown pool. The resulting graph, neighbor messages, graph mean, class prevalence and alert workload all depend on illicit labels that would be unavailable at scoring time. Unknown labels are masked from main classification metrics and remain eligible for message passing. Edges require both endpoints in the current snapshot. That check covers explicit edges only. The released neighborhood attributes may include downstream activity whose availability at transaction time is undocumented. Both node and macro scalers fit across the full period. See cell 5:12 through 5:69 and cell 10, evaluate.

3. **Critical. The macro experiment lacks historical alignment.** A recent GDELT window supplies summary values reused across anonymized steps. Noise and predefined shocks generate the temporal pattern. Missing values become zero and an alternate path fabricates the entire series. The macro attention receives one vector per snapshot, making its attention over the sequence dimension trivial. The deterministic model passes its encoded gate and graph mean as mutable attributes to the derivative function. Its adjoint parameter list includes only the derivative network. Forward sensitivity and learning the macro encoder are separate questions. See cells 4:55, 5:30, 6:50 and 8:38.

4. **High. Several named tasks have different semantics in code.** The trained model allocates Hawkes but never invokes it in forward. Its excitation and decay are plain Python values. RK4 evolves an autonomous vector field on a fixed internal interval per graph. The time argument is unused by the derivative. Temporal attention and the BiLSTM operate across solver states within that snapshot. The cascade head learns whether the contemporaneous illicit fraction among sampled known labels exceeds a threshold. TTD stores the snapshot itself in each transaction key and subtracts that same snapshot on detection. Every detected delay is zero by construction. A missed case has no observed delay. The calibration cell pools training and validation predictions. The stochastic solver has a separate demonstration. The main experiment trains the deterministic model. See cells 6:16, 6:99, 7:10, 8:38, 9:30, 13, 26:11 and 27:32.

5. **High. Baselines and ablations cannot support component rankings.** EvolveGCN detaches evolved weights before graph convolution. Both EvolveGCN and ROLAND clamp unknown training labels to the licit class before loss calculation. ROLAND falls back to local row numbers for persistent state because the graph builder drops transaction IDs. It therefore transfers state between different transactions, with illicit rows explicitly ordered first in sampled graphs. Full and ablated networks use different training schedules and checkpoint rules. Removing the ODE also removes temporal attention and changes the gate. Ablations return node-level trajectories where the full model regularizes a graph mean. The MLP and GCN return singleton trajectories, so the mean of successive differences is over an empty tensor. The five-seed summary measures variability on the reused validation subjects. See cells 5:52, 9:26, 17:110, 22:66, 22:91, 23:100, 25:10 and 28:111.

6. **High. Training and serving implement different scoring functions.** The following differences affect loading, feature meaning or scores.

   * Notebook training uses the 165 numeric attributes following ID and step. The API expects 166, accepts variable length, and pads or truncates. Its request schema supplies no versioned attribute mapping. The notebook live adapter constructs heuristic features with zeros in later dimensions. The simulator also generates stand-in attributes. See cells 3:74, 5:21 and 35, app/schemas.py:22 and app/engine.py:36.
   * The API fits a new scaler on incoming vectors after an initial unscaled period. It takes the macro vector as supplied, defaulting to zeros. The notebook fits separate node and macro scalers offline. Its export saves weights and configuration without those transforms. The batch API creates reverse edges. The notebook retains directed edges. Streaming adds a sliding window and expiring edges. See cells 5:21, 5:60 and 12, app/engine.py:179 and app/engine.py:307.
   * The API model declares learned Hawkes projection and excitation parameters absent from the notebook state dictionary. Its direct forward computes a preliminary classifier score, applies history and clamps a combined gate. It disables gradients and uses ordinary RK4 integration. Its default missing-label path contributes zero historical ratios. The notebook uses the macro gate alone and adjoint RK4. Strict loading and input-width checks preclude direct checkpoint reuse. The archive's weights directory contains only a README. The engine permits randomly initialized demo scoring. See cell 8:38, app/model.py:122 and app/engine.py:105.
   * The normal engine scoring path bypasses the API model's direct Hawkes forward, blends cached and fresh hidden states and calls the adjoint solver with a macro-only gate. Even a cold call blends encoded and graph-updated representations. Scores can depend on preceding requests. The service uses separate suspicious and illicit cutoffs. Direct explainer calls and the engine therefore need separate parity checks. The model's no-grad decorator also conflicts with input-gradient explanations. See app/model.py:207, app/engine.py:49 and app/engine.py:255, and app/explainer.py inside the archive.
   * The ONNX notebook wrapper manually unrolls RK4. Export messages alone cannot establish numeric parity, quantization loss, or service latency. The stochastic variant is separate from the training checkpoint and the service selects deterministic mode. See cells 13 to 15 and app/engine.py:133.

7. **High. Data provenance can silently change.** Missing CSV paths trigger synthetic Elliptic generation. The notebook lacks the requested real-data identity gate. Its API can also run in demo mode. Provenance should be checked before interpreting saved output. See cell 3:55 through 3:85. The benchmark scripts previously inspected used chronological folds and raw prediction files, but research.py used circular resampling across the regime boundary, repeated_benchmark.py used three seeds, and the labeled-only research queue differs from review_policy.py's whole-population queue. Their tables cannot be merged with the notebook's sampled validation results.

## Evidence boundaries

This is a Phase 1 audit. Model retraining, checkpoint selection, changes to sampling and a new performance table belong after review. The final period has already been inspected. Neither a later code fix nor a different seed can restore its status as a never-inspected test set.

## Executed checks

I downloaded the real Elliptic archive from the dataset author on Kaggle. I checked every feature row for 167 columns, found 203,769 unique transaction IDs, verified agreement between feature and label IDs, and counted 4,545 illicit, 42,019 licit and 157,205 unknown labels. All 234,355 explicit edges joined nodes in the same snapshot.

I ran the notebook's model class definitions on real transaction features and directed edges from the first snapshot. This CPU diagnostic uses fresh weights, a constant macro input and a node classification loss. It tests wiring only. GAT, ODE drift and temporal attention received nonzero parameter gradients. The macro encoder received none. Changing Hawkes excitation left node logits identical. Changing the integration grid or forcing uniform temporal attention changed the logits. The cascade head received no gradient from the node loss, as expected for a separate output head. Its own auxiliary loss is present in training.

To replay with Python 3.11 and torch, torch-geometric and torchdiffeq installed, supply the original notebook and the real Kaggle archive:

```sh
python audit/probe_gradients.py /path/to/fincascade_v9.ipynb /path/to/elliptic-data-set.zip
```

The probe does not execute download, installation, reporting or live-feed cells. A trained-score parity check remains blocked by the missing checkpoint and incompatible model definitions. A current full-tree review of the separate benchmark scripts requires the missing checkout.

## Phase 2 disposition

These statuses refer to the new Phase 2 entry points. The attached v9 notebook is historical.

1. **Fixed.** Training ends at step 29, validation ends at 34, and all model and epoch choices use validation AP. The held-out predictions were generated after each checkpoint was selected. Earlier development exposure to the final period remains a limitation.
2. **Fixed.** Every graph includes the entire snapshot with directed edges. Features exclude the published neighborhood aggregates. Both scalers fit exclusively on fitting steps.
3. **Removed** the historical geopolitical interpretation. **Fixed** macro gradient flow with explicit autograd through RK4. The context is now a lagged summary of the observed transaction network. A predictive benefit specific to this component remains untested.
4. **Fixed** the excitation path, calibration population and censoring. **Removed** stochastic and early warning claims. The auxiliary cascade target remains a contemporaneous prevalence proxy. The revised audit probe exercises the shared model using real transaction features.
5. **Removed** the flawed EvolveGCN and ROLAND comparisons. Upstream defects include detached evolved weights, treating unknowns as licit, and transferring recurrent state by row position. Phase 2 makes no claim based on the earlier ablations.
6. **Fixed** offline and HTTP parity for the new directed snapshot endpoint and seed 42 checkpoint. **Not fixed** for the archived live simulator, drift, explanation and ONNX paths. Those paths are outside this run.
7. **Fixed.** Missing or unexpected input fails before fitting. The Phase 2 loader requires the real archive, verifies three file digests and checks dataset dimensions and labels. There is no synthetic branch.

## Phase 3 review

**Fixed.** The supplied benchmark sources are archived in original/. Width selection now has the same configuration count as each tree baseline. The five matched seeds, disjoint fitting and validation windows, real-data hashes and full snapshot evaluation are retained. The final window was already inspected during development.

**Verified.** All 175 new raw score files have the same transaction IDs, steps and labels as the verified test population. Every recorded adaptive training cutoff precedes the prediction step. Evaluation groups ties for pooled AP and checks it against scikit-learn. Each named contrast has paired seed differences and separate nonwrapping snapshot-block intervals for pooled and equal-weight snapshot AP. Steps with fewer than 20 illicit cases are flagged as a descriptive caution.

**Still limited.** Feedback latency is assumed. The adaptive neural family uses the earlier width with matched frozen controls. Only the scalar-score hybrid uses a temporally out-of-fold training stack and the shared validation block. The embedding run uses a distinct head-training window. The causal module, topology and generalization claims remain limited by one previously inspected dataset, sparse labels and exploratory comparisons.
