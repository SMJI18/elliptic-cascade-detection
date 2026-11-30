"""Matched forest controls for upstream features on the 35–49 Elliptic window."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from research import feature_sets, summarize

SEEDS = (11, 23, 42, 71, 101)


def shuffled_context(local, graph, steps, seed, preserve_degree):
    """Permute entire context vectors among all nodes, including unlabeled nodes."""
    rng = np.random.default_rng(seed)
    donor = np.arange(len(graph))
    group_keys = [steps, graph[:, local.shape[1]]] if preserve_degree else [steps]
    groups = pd.Series(donor).groupby(group_keys, sort=True)
    for indices in groups.indices.values():
        donor[indices] = rng.permutation(indices)
    if not np.array_equal(steps[donor], steps):
        raise ValueError("Cross-snapshot permutation")
    if preserve_degree and not np.array_equal(graph[donor, local.shape[1]], graph[:, local.shape[1]]):
        raise ValueError("Degree-stratum mismatch")
    return donor


def verify_controls(output):
    """Recompute saved metrics and quantify variation across three-snapshot blocks."""
    scored = pd.read_csv(output / "scores.csv.gz")
    metrics = pd.read_csv(output / "metrics.csv")
    if scored.txId.duplicated().any() or scored.step.min() != 35 or scored.step.max() != 49:
        raise ValueError("Unexpected final-window predictions")
    for row in metrics.itertuples():
        checked = summarize(scored.illicit, scored[f"{row.arm}_{row.seed}"])
        np.testing.assert_allclose([row.ap, row.auc, row.brier],
                                   [checked["ap"], checked["auc"], checked["brier"]])
    arms = list(metrics.arm.unique())
    if len(metrics) != len(arms) * len(SEEDS):
        raise ValueError("Incomplete forest comparison")
    ensemble = {arm: scored[[f"{arm}_{s}" for s in SEEDS]].mean(axis=1).to_numpy()
                for arm in arms}
    per_snapshot = []
    for time, group in scored.groupby("step"):
        for arm, score in ensemble.items():
            per_snapshot.append(dict(step=time, arm=arm, **summarize(
                group.illicit, score[group.index])))
    pd.DataFrame(per_snapshot).to_csv(output / "per_snapshot.csv", index=False)
    times = np.sort(scored.step.unique())
    blocks = [np.flatnonzero(scored.step.to_numpy() == t) for t in times]
    rng = np.random.default_rng(445)
    contrasts = [arm for arm in arms if arm != "two_hop"]
    draws = {arm: [] for arm in contrasts}
    y = scored.illicit.to_numpy()
    for _ in range(1000):
        starts = rng.integers(len(times), size=5)
        positions = (starts[:, None] + np.arange(3)) % len(times)
        sample = np.concatenate([blocks[j] for j in positions.ravel()])
        ap = {arm: average_precision_score(y[sample], score[sample])
              for arm, score in ensemble.items()}
        for arm in contrasts:
            draws[arm].append(ap["two_hop"] - ap[arm])
    pivot = metrics.pivot(index="seed", columns="arm", values="ap")
    summary = []
    for arm in contrasts:
        differences = pivot["two_hop"] - pivot[arm]
        low, high = np.quantile(draws[arm], [0.025, 0.975])
        summary.append(dict(comparator=arm, paired_mean_ap_delta=differences.mean(),
                            paired_sd_ap_delta=differences.std(),
                            seeds_positive=int((differences > 0).sum()),
                            ensemble_ap_delta=average_precision_score(y, ensemble["two_hop"])
                            - average_precision_score(y, ensemble[arm]),
                            ensemble_block_ci_low=low, ensemble_block_ci_high=high))
    pd.DataFrame(summary).to_csv(output / "contrasts.csv", index=False)


def run():
    output = Path("results/controls")
    output.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_csv("data/elliptic_txs_features.csv", header=None,
                        usecols=range(95)).set_index(0)
    steps = nodes.pop(1).to_numpy()
    labels = pd.read_csv("data/elliptic_txs_classes.csv", dtype={"class": str})
    labels = labels.set_index("txId")["class"].reindex(nodes.index)
    known = labels.isin(["1", "2"]).to_numpy()
    train = steps[known] <= 34
    y = labels[known].eq("1").to_numpy()
    scored = pd.DataFrame({"txId": nodes.index[known][~train], "step": steps[known][~train],
                           "illicit": y[~train]})
    edges = pd.read_csv("data/elliptic_txs_edgelist.csv").drop_duplicates()
    for name, graph in feature_sets(nodes, edges, steps):
        if name == "two_hop":
            break
    local = nodes.to_numpy(dtype="float32")
    metrics = []
    for seed in SEEDS:
        for arm in ("local", "two_hop", "shuffle_snapshot", "shuffle_snapshot_degree"):
            donor = None
            if arm.startswith("shuffle"):
                donor = shuffled_context(local, graph, steps, seed + 1000,
                                         arm == "shuffle_snapshot_degree")
                x = np.column_stack((local[known], graph[donor[known], local.shape[1]:]))
            elif arm == "two_hop":
                x = graph[known]
            else:
                x = local[known]
            model = RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                           random_state=seed, n_jobs=4)
            model.fit(x[train], y[train])
            score = model.predict_proba(x[~train])[:, 1]
            scored[f"{arm}_{seed}"] = score
            metrics.append(dict(arm=arm, seed=seed, permutation_seed=seed+1000 if donor is not None else None,
                                donor_changed_fraction=(donor != np.arange(len(steps))).mean()
                                if donor is not None else None, **summarize(y[~train], score)))
            print(seed, arm, metrics[-1]["ap"], flush=True)
    scored.to_csv(output / "scores.csv.gz", index=False)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    run()
    verify_controls(Path("results/controls"))
