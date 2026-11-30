"""Seed-matched nonlinear classifiers on expanding temporal Elliptic training windows."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_curve
from threadpoolctl import threadpool_limits

from research import summarize

SEEDS = (7, 42, 2026)
WINDOWS = ((19, 26), (26, 34), (34, 49))


def estimators(seed):
    yield "forest", RandomForestClassifier(
        n_estimators=150, min_samples_leaf=2, random_state=seed, n_jobs=2
    )
    yield "boosting", HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=20,
        l2_regularization=1, max_features=0.8, early_stopping=False, random_state=seed
    )


def write_regime_metrics(scores, output):
    # Weber et al. identify step 43 as the dark-market shutdown. Treat it as transition.
    final = scores[scores.train_end.eq(34)]
    rows = []
    for period, start, end in (("pre_shutdown", 35, 42), ("transition", 43, 43),
                               ("post_shutdown", 44, 49)):
        group = final.loc[final.step.between(start, end)]
        for feature_set in ("local", "published_all"):
            for algorithm in ("forest", "boosting"):
                for seed in SEEDS:
                    score = group[f"{feature_set}_{algorithm}_{seed}"]
                    rows.append(dict(period=period, start=start, end=end,
                                     feature_set=feature_set, algorithm=algorithm, seed=seed,
                                     illicit=int(group.illicit.sum()), **summarize(group.illicit, score)))
    pd.DataFrame(rows).to_csv(output / "regime_metrics.csv", index=False)


def write_threshold_transfer(scores, output):
    """Freeze a threshold from 27–34 before scoring with the refitted model on 35–49."""
    development = scores[scores.train_end.eq(26)]
    final = scores[scores.train_end.eq(34)]
    rows = []
    for column in scores.columns.difference(["step", "illicit", "train_end"]):
        precision, recall, thresholds = precision_recall_curve(development.illicit, development[column])
        totals = precision[:-1] + recall[:-1]
        f1 = np.divide(2 * precision[:-1] * recall[:-1], totals,
                       out=np.zeros_like(totals), where=totals > 0)
        # If several thresholds tie, prefer the one with fewer reviews.
        best = np.flatnonzero(f1 == f1.max())[-1]
        threshold = thresholds[best]
        tn, fp, fn, tp = confusion_matrix(final.illicit, final[column] >= threshold,
                                           labels=[False, True]).ravel()
        rows.append(dict(model=column, threshold=threshold, development_f1=f1[best],
                         final_f1=2 * tp / (2 * tp + fp + fn), tp=tp, fp=fp, tn=tn, fn=fn))
    pd.DataFrame(rows).to_csv(output / "threshold_transfer.csv", index=False)


def run():
    data = Path("data")
    output = Path("results/repeated")
    output.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(data / "elliptic_txs_features.csv", header=None).set_index(0)
    labels = pd.read_csv(data / "elliptic_txs_classes.csv", dtype={"class": str})
    labels = labels.set_index("txId")["class"]
    if not features.index.is_unique or not labels.index.is_unique:
        raise ValueError("Transaction IDs must be unique")
    if not features.index.difference(labels.index).empty or not labels.index.difference(features.index).empty:
        raise ValueError("Feature and label tables must cover the same transaction IDs")
    known = features.loc[labels.reindex(features.index).isin(["1", "2"])].copy()
    steps = known.pop(1)
    y = labels.loc[known.index].eq("1")
    metrics = []
    predictions = []
    for cutoff, end in WINDOWS:
        train = steps <= cutoff
        test = (steps > cutoff) & (steps <= end)
        frame = pd.DataFrame({"step": steps[test], "illicit": y[test], "train_end": cutoff})
        for feature_set, width in (("local", 93), ("published_all", 165)):
            x = known.iloc[:, :width].to_numpy(dtype=np.float32)
            for seed in SEEDS:
                for algorithm, model in estimators(seed):
                    model.fit(x[train], y[train])
                    score = model.predict_proba(x[test])[:, 1]
                    frame[f"{feature_set}_{algorithm}_{seed}"] = score
                    metrics.append(dict(feature_set=feature_set, algorithm=algorithm, seed=seed,
                                        train_end=cutoff, test_end=end, **summarize(y[test], score)))
        print(f"Completed {cutoff + 1}-{end}", flush=True)
        predictions.append(frame)
    scores = pd.concat(predictions)
    if scores.index.has_duplicates or scores.isna().any().any():
        raise ValueError("Incomplete or overlapping predictions")
    scores.to_csv(output / "predictions.csv.gz", index_label="txId")
    write_regime_metrics(scores, output)
    write_threshold_transfer(scores, output)
    report = pd.DataFrame(metrics)
    report.to_csv(output / "metrics.csv", index=False)
    summary = report.groupby(["train_end", "feature_set", "algorithm"])[["ap", "auc", "brier"]].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(output / "seed_summary.csv")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
