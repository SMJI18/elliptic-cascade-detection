"""Check boundary weighting and rebuild Table 2 intervals from frozen predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from phase3_stats import DIRECTORIES, SEEDS, paired_draws, sources
from phase4_stats import weighted_ap

ROOT = Path(__file__).resolve().parent
THREE = ROOT / "results/phase3/tables"
OUT = ROOT / "results/phase4/control_intervals"
FOREST = ("forest_true", "forest_shuffle_snapshot_degree")
CONTRASTS = [
    ("full", "neural_no_graph"), ("full", "neural_shuffle_snapshot_degree"),
    ("forest_true", "forest"), FOREST, ("hybrid_score", "hybrid_score_local_control"),
    ("full", "no_attention"), ("stochastic", "euler"), ("full", "no_hawkes"),
    ("full", "no_macro"),
]


def partition_draws(regimes, block, count, seed):
    """Each draw samples all partition blocks with replacement, including both partial ends."""
    rng = np.random.default_rng(seed)
    weights = []
    for first, last in regimes:
        size = last - first + 1
        result = np.zeros((count, size), dtype=int)
        for i in range(count):
            offset = rng.integers(block)
            groups = (np.arange(size) + offset) // block
            n = groups[-1] + 1
            frequency = np.bincount(rng.integers(n, size=n), minlength=n)
            result[i] = frequency[groups]
        weights.append(result)
    return np.hstack(weights)


def expected_old(regimes, block):
    """Exact expected counts under uniform full-block starts and terminal truncation."""
    weights = []
    for first, last in regimes:
        size = last - first + 1
        expected = np.zeros(size)
        for pos in range(0, size, block):
            length = min(block, size-pos)
            for start in range(size-block+1):
                expected[start:start+length] += 1 / (size-block+1)
        weights.extend(expected)
    return np.array(weights)


def summarize():
    protocol = json.loads((THREE / "bootstrap.json").read_text())
    regimes = protocol["regimes"]
    count, block, seed = (protocol[k] for k in ("draws", "block_length", "random_seed"))
    old = paired_draws(count, block, seed)
    expected = expected_old(regimes, block)
    balanced = partition_draws(regimes, block, count, seed)
    one = np.ones(len(expected))
    jackknife = one - np.eye(len(one))
    models = {m for pair in CONTRASTS for m in pair}
    paths = sources(DIRECTORIES, models)
    aps, daily = {}, {}
    reference = None
    for (model, fit_seed), path in paths.items():
        data = pd.read_csv(path, converters={"score": float}).query("label >= 0").sort_values("txId")
        ids = data[["txId", "step", "label"]].reset_index(drop=True)
        if reference is None:
            reference = ids
        pd.testing.assert_frame_equal(reference, ids)
        step = data.step.to_numpy() - regimes[0][0]
        y, score = data.label.to_numpy(), data.score.to_numpy()
        # Keep the old draws, their expectation, and individual deletions only for the audit pair.
        w = np.vstack([one, balanced])
        if model in FOREST:
            w = np.vstack([w, old, expected, jackknife])
        aps[model, fit_seed] = weighted_ap(y, score, step, w)
        # Independent AP check on the observed population and one resampled population.
        for i in (0, 1):
            np.testing.assert_allclose(aps[model, fit_seed][i],
                average_precision_score(y, score, sample_weight=w[i, step]), atol=1e-12, rtol=0)
        daily[model, fit_seed] = np.array([average_precision_score(y[step==t], score[step==t])
                                           for t in range(len(one))])

    results = []
    for left, right in CONTRASTS:
        def pooled(model):
            return np.mean([aps[model, fit_seed][:1+count] for fit_seed in SEEDS], axis=0)
        delta = pooled(left) - pooled(right)
        step_delta = np.mean([daily[left, s] - daily[right, s] for s in SEEDS], axis=0)
        snap = balanced @ step_delta / balanced.sum(axis=1)
        lo, hi = np.quantile(delta[1:], [.025, .975])
        ls, hs = np.quantile(snap, [.025, .975])
        results.append(dict(left=left, right=right, period="all", delta_pooled_ap=delta[0],
                            pooled_lower=lo, pooled_upper=hi, delta_snapshot_ap=step_delta.mean(),
                            snapshot_lower=ls, snapshot_upper=hs))
    saved = pd.read_csv(THREE / "paired_intervals.csv")
    original = saved.query("left == @FOREST[0] and right == @FOREST[1] and period=='all'").iloc[0]
    a, b = FOREST
    diff = np.mean([aps[a, s] - aps[b, s] for s in SEEDS], axis=0)
    old_draws = diff[1+count:1+2*count]
    balanced_draws = diff[1:1+count]
    old_bounds = np.quantile(old_draws, [.025, .975])
    np.testing.assert_allclose(old_bounds, [original.pooled_lower, original.pooled_upper],
                               atol=1e-12, rtol=0)
    audit = dict(observed=diff[0], legacy_lower=old_bounds[0], legacy_upper=old_bounds[1],
                 legacy_mean=old_draws.mean(), legacy_percentile=(old_draws <= diff[0]).mean(),
                 at_expected_legacy_counts=diff[1+2*count], partition_mean=balanced_draws.mean(),
                 partition_lower=np.quantile(balanced_draws,.025), partition_upper=np.quantile(balanced_draws,.975),
                 partition_percentile=(balanced_draws <= diff[0]).mean())
    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(results).to_csv(OUT/"paired_intervals.csv", index=False)
    pd.DataFrame([audit]).to_csv(OUT/"forest_diagnosis.csv", index=False)
    pd.DataFrame(dict(step=np.arange(regimes[0][0],regimes[-1][-1]+1), legacy_expected=expected,
                      partition_expected=one, delta_without_step=diff[-len(one):])).to_csv(
                          OUT/"forest_step_influence.csv", index=False)
    evidence = pd.read_csv(OUT/"forest_diagnosis.csv").iloc[0]
    paragraph = (
        r"Table~\ref{tab:controls} uses a paired block bootstrap within each regime. "
        "We randomly offset a partition of contiguous snapshots and retain the short blocks "
        "at its ends. We draw as many blocks with replacement as the partition contains. "
        "Every snapshot then has expected count one, although draw lengths vary. "
        "The earlier sampler drew overlapping blocks and truncated its last block. "
        "It favored interior snapshots. Applying those expected counts to the same predictions "
        f"raised the forest degree-shuffle difference from {evidence.observed:.5f} to "
        f"{evidence.at_expected_legacy_counts:.5f} AP, close to the earlier bootstrap mean of "
        f"{evidence.legacy_mean:.5f}. This weighting explains most of the shift. "
        "Pooled AP also changes when a draw changes the mix of transactions.\n")
    (ROOT/"paper/interval.tex").write_text(paragraph)
    print(audit)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        summarize()
