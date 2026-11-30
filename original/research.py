"""Compare transaction-only and directed upstream models on future Elliptic snapshots."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss


def feature_sets(local, edges, step):
    ids = local.index
    src = ids.get_indexer(edges.txId1)
    dst = ids.get_indexer(edges.txId2)
    if min(src.min(), dst.min()) < 0:
        raise ValueError("Edge endpoint missing from features")
    keep = step[src] <= step[dst]
    graph = csr_matrix((np.ones(keep.sum(), dtype="float32"), (dst[keep], src[keep])),
                       shape=(len(ids), len(ids)))
    degree = np.asarray(graph.sum(axis=1)).ravel()
    weights = graph.multiply((1 / np.maximum(1, degree))[:, None]).tocsr()
    x = local.to_numpy(dtype="float32")
    parents = weights @ x
    spread = np.sqrt(np.maximum(0, weights @ (x * x) - parents * parents))
    yield "local", x
    yield "parents", np.column_stack((x, degree, parents, spread))
    yield "two_hop", np.column_stack((x, degree, parents, spread, weights @ parents,
                                      weights @ degree))


def summarize(y, score):
    return dict(ap=average_precision_score(y, score), auc=roc_auc_score(y, score),
                brier=brier_score_loss(y, score), prevalence=y.mean(), count=len(y))


def write_snapshot_metrics(scores, output):
    rows = []
    for (model, step), group in scores.groupby(["model", "step"]):
        ranked = group.sort_values(["score", "txId"], ascending=[False, True])
        reviewed = ranked.head(int(np.ceil(len(group) * 0.01)))
        positives = int(group.illicit.sum())
        rows.append(dict(model=model, step=step, labeled=len(group), illicit=positives,
                         reviewed=len(reviewed), hits=int(reviewed.illicit.sum()),
                         precision_at_one_percent=reviewed.illicit.mean(),
                         recall_at_one_percent=reviewed.illicit.sum() / positives
                         if positives else np.nan))
    pd.DataFrame(rows).to_csv(output / "snapshot_review_budget.csv", index=False)


def run():
    data = Path("data")
    output = Path("results/research")
    output.mkdir(exist_ok=True, parents=True)
    features = pd.read_csv(data / "elliptic_txs_features.csv", header=None,
                           usecols=range(95)).set_index(0)
    step = features.pop(1).to_numpy()
    labels = pd.read_csv(data / "elliptic_txs_classes.csv", dtype={"class": str})
    label = labels.set_index("txId")["class"].reindex(features.index)
    known = label.isin(["1", "2"]).to_numpy()
    y = label.eq("1").to_numpy()
    edges = pd.read_csv(data / "elliptic_txs_edgelist.csv").drop_duplicates()
    summaries, predictions = [], []
    for name, x in feature_sets(features, edges, step):
        for cutoff, end in [(19, 26), (26, 34), (34, 49)]:
            train = known & (step <= cutoff)
            test = known & (step > cutoff) & (step <= end)
            model = RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                           random_state=42, n_jobs=4)
            model.fit(x[train], y[train])
            score = model.predict_proba(x[test])[:, 1]
            summaries.append(dict(model=name, train_end=cutoff, test_end=end,
                                  **summarize(y[test], score)))
            predictions.append(pd.DataFrame(dict(txId=features.index[test], step=step[test],
                                                 illicit=y[test], model=name, score=score,
                                                 train_end=cutoff)))
    report = pd.DataFrame(summaries)
    report.to_csv(output / "metrics.csv", index=False)
    scores = pd.concat(predictions)
    scores.to_csv(output / "predictions.csv.gz", index=False)
    write_snapshot_metrics(scores, output)
    final = scores[scores.train_end == 34].pivot(index=["step", "txId", "illicit"],
                                                columns="model", values="score")
    steps = final.index.get_level_values("step").to_numpy()
    truth = final.index.get_level_values("illicit").to_numpy()
    # Resample the same contiguous three-snapshot blocks for both models.
    rng = np.random.default_rng(42)
    times = np.unique(steps)
    pairs = []
    for _ in range(500):
        starts = rng.integers(len(times), size=5)
        sampled = times[(starts[:, None] + np.arange(3)) % len(times)].ravel()
        idx = np.concatenate([np.flatnonzero(steps == t) for t in sampled])
        pairs.append(average_precision_score(truth[idx], final.two_hop.to_numpy()[idx])
                     - average_precision_score(truth[idx], final.local.to_numpy()[idx]))
    interval = np.quantile(pairs, [0.025, 0.975])
    pd.Series(interval, index=["lower", "upper"], name="paired_AP_difference").to_csv(
        output / "two_hop_minus_local_interval.csv")
    print(report.to_string(index=False), flush=True)
    print("Paired three-step block bootstrap interval:", interval)


if __name__ == "__main__":
    run()
