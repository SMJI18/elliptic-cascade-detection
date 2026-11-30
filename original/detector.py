"""Chronological evaluation of transaction and upstream-neighbor features."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


def evaluate_detector(edges, nodes):
    # Elliptic's first 93 local attributes exclude the time-step column.
    frame = nodes.set_index("txId")
    local = frame[[f"f{i}" for i in range(93)]]
    links = edges.drop_duplicates()
    upstream = links.join(local.iloc[:, :8], on="txId1")
    upstream = upstream[upstream.txId1.map(frame.time_step) <= upstream.txId2.map(frame.time_step)]
    parents = upstream.groupby("txId2")
    features = local.join(parents[local.columns[:8].tolist()].mean(), rsuffix="_parent")
    features["parent_count"] = np.log1p(parents.size().reindex(frame.index, fill_value=0))
    known = frame["class"].isin(["1", "2"])
    train = known & (frame.time_step <= 34)
    test = known & (frame.time_step > 34)
    center = features.loc[train].mean()
    scale = features.loc[train].std().replace(0, 1)
    values = ((features - center) / scale).fillna(0).clip(-10, 10)
    x = np.ascontiguousarray(values.loc[train])
    y = (frame.loc[train, "class"] == "1").to_numpy(dtype=float)

    def objective(params):
        weights = params[:-1]
        logits = x @ weights + params[-1]
        residual = expit(logits) - y
        loss = np.mean(np.logaddexp(0, logits) - y * logits)
        gradient = x.T @ residual / len(y) + 0.001 * weights
        return loss + 0.0005 * (weights @ weights), np.r_[gradient, residual.mean()]

    fit = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": 500})
    if not fit.success:
        raise RuntimeError(fit.message)
    predictions = frame.loc[test, ["time_step", "class"]].copy()
    predictions["score"] = expit(values.loc[test].to_numpy() @ fit.x[:-1] + fit.x[-1])
    predictions.to_csv("results/held_out_scores.csv")
    positive = predictions["class"].eq("1")
    ranks = predictions.score.rank()
    n = int(positive.sum())
    auc = (ranks[positive].sum() - n * (n + 1) / 2) / (n * (len(positive) - n))
    groups = positive.groupby(predictions.score).agg(["sum", "size"]).sort_index(ascending=False)
    precision = groups["sum"].cumsum() / groups["size"].cumsum()
    ap = (precision * groups["sum"]).sum() / n
    report = (f"Training steps 1-34: {len(y)} labeled transactions\n"
              f"Test steps 35-49: {len(positive)} labeled transactions, {n} illicit\n"
              f"ROC-AUC: {auc:.4f}\nAverage precision: {ap:.4f}\n"
              f"Baseline prevalence: {positive.mean():.4f}\n")
    Path("results/detector_metrics.txt").write_text(report)
    print(report)
