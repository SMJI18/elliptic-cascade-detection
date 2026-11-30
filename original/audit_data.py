"""Audit the Elliptic CSVs and reproduce previously reported metrics from predictions."""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import json

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "audit"
WINDOWS = {19: 26, 26: 34, 34: 49}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_index(frame, key):
    indexed = frame.set_index(key)
    require(indexed.index.is_unique, f"Duplicate index in {key}")
    return indexed


def audit_dataset():
    paths = sorted(DATA.glob("elliptic_txs_*.csv"))
    hashes = {}
    for path in paths:
        with path.open("rb") as stream:
            hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    frame = pd.read_csv(DATA / "elliptic_txs_features.csv", header=None)
    require(frame.shape == (203769, 167), "Unexpected feature file dimensions")
    require(np.isfinite(frame.to_numpy()).all(), "Missing or infinite feature")
    frame = unique_index(frame, 0)
    labels = pd.read_csv(DATA / "elliptic_txs_classes.csv", dtype={"class": str})
    labels = unique_index(labels, "txId")["class"]
    require(set(frame.index) == set(labels.index), "Feature and label IDs differ")
    labels = labels.reindex(frame.index)
    counts = labels.value_counts().to_dict()
    require(counts == {"unknown": 157205, "2": 42019, "1": 4545}, "Unexpected label distribution")
    steps = frame[1]
    require(set(steps) == set(range(1, 50)), "Missing or unexpected snapshot")
    links = pd.read_csv(DATA / "elliptic_txs_edgelist.csv")
    require(list(links) == ["txId1", "txId2"], "Unexpected edge columns")
    require(links.isin(frame.index).all().all(), "Orphan edge endpoint")
    src_step = steps.reindex(links.txId1).to_numpy()
    dst_step = steps.reindex(links.txId2).to_numpy()
    graph = nx.from_pandas_edgelist(links, "txId1", "txId2", create_using=nx.DiGraph)
    local_hash = pd.util.hash_pandas_object(frame.loc[:, 2:94], index=False)
    folds = []
    for start, end in WINDOWS.items():
        train = (steps <= start) & labels.ne("unknown")
        test = steps.between(start + 1, end) & labels.ne("unknown")
        folds.append({"train_end": start, "test_end": end, "train_labels": int(train.sum()),
                      "test_labels": int(test.sum()), "test_illicit": int((test & labels.eq("1")).sum()),
                      "test_local_feature_hash_seen_in_train": int(local_hash[test].isin(local_hash[train]).sum())})
    audit = {"dataset_sha256": hashes, "transactions": len(frame), "class_counts": counts,
             "edge_rows": len(links), "duplicate_edges": int(links.duplicated().sum()),
             "self_loops": int(nx.number_of_selfloops(graph)), "acyclic": nx.is_directed_acyclic_graph(graph),
             "cross_snapshot_edges": int((src_step != dst_step).sum()), "splits": folds,
             "source": "https://arxiv.org/pdf/1908.02591",
             "schema": "ID, time step, 93 other local attributes, 72 released neighborhood aggregates"}
    return steps, labels, audit


def metrics(y, score):
    require(score.between(0, 1).all(), "Probability outside [0, 1] or missing")
    return {"ap": average_precision_score(y, score), "auc": roc_auc_score(y, score),
            "brier": brier_score_loss(y, score), "prevalence": y.mean(), "count": len(y)}


def audit_predictions(steps, labels):
    saved = unique_index(pd.read_csv(RESULTS / "research/metrics.csv"), ["model", "train_end"])
    # Round-trip mode preserves floating point ties and their deterministic ordering.
    predictions = pd.read_csv(RESULTS / "research/predictions.csv.gz", converters={"score": float})
    models = {"local", "parents", "two_hop"}
    expected_groups = {(m, end) for m in models for end in WINDOWS}
    observed = predictions.groupby(["model", "train_end"])
    require(set(observed.groups) == set(saved.index) == expected_groups, "Incomplete fold/model coverage")
    verified = []
    for (name, cutoff), group in observed:
        end = WINDOWS[cutoff]
        expected = steps.index[steps.between(cutoff + 1, end) & labels.ne("unknown")]
        group = unique_index(group, "txId")
        require(set(group.index) == set(expected), "Prediction/test ID mismatch")
        require(np.array_equal(group.step, steps.loc[group.index]), "Wrong prediction timestamp")
        y = labels.loc[group.index].eq("1")
        require(np.array_equal(group.illicit, y), "Wrong prediction label")
        actual = metrics(y, group.score)
        row = saved.loc[(name, cutoff)]
        require(row.test_end == end, "Saved fold endpoint mismatch")
        for key, value in actual.items():
            require(abs(row[key] - value) < 1e-10, f"Saved {key} mismatch: {name}, {cutoff}")
        verified.append({"model": name, "train_end": int(cutoff), **actual})
    logistic = unique_index(pd.read_csv(RESULTS / "held_out_scores.csv", converters={"score": float},
                                        dtype={"class": str}), "txId")
    expected = steps.index[(steps > 34) & labels.ne("unknown")]
    require(set(logistic.index) == set(expected), "Logistic test ID mismatch")
    require(np.array_equal(logistic.time_step, steps.loc[logistic.index]), "Wrong logistic timestamp")
    require(np.array_equal(logistic["class"], labels.loc[logistic.index]), "Wrong logistic label")
    actual = metrics(labels.loc[logistic.index].eq("1"), logistic.score)
    report = (RESULTS / "detector_metrics.txt").read_text()
    require(f"ROC-AUC: {actual['auc']:.4f}" in report and
            f"Average precision: {actual['ap']:.4f}" in report, "Logistic metric mismatch")
    verified.append({"model": "logistic", "train_end": 34, **actual})
    return pd.DataFrame(verified)


def replay_benchmark():
    with tempfile.TemporaryDirectory(prefix="elliptic-audit-") as tmp:
        work = Path(tmp)
        (work / "data").symlink_to(DATA, target_is_directory=True)
        subprocess.run([sys.executable, str(ROOT / "research.py")], cwd=work, check=True,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        replayed = work / "results/research"
        evidence = {}
        for name in ("predictions.csv.gz", "metrics.csv", "snapshot_review_budget.csv",
                     "two_hop_minus_local_interval.csv"):
            original = pd.read_csv(RESULTS / "research" / name)
            replay = pd.read_csv(replayed / name)
            pd.testing.assert_frame_equal(original, replay, check_exact=False, atol=1e-12, rtol=0)
            evidence[name] = len(replay)
        return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="retrain the original nine forests in isolation")
    args = parser.parse_args()
    steps, labels, audit = audit_dataset()
    verified = audit_predictions(steps, labels)
    if args.refit:
        audit["refit_rows_matched_to_1e-12"] = replay_benchmark()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / "integrity.json").write_text(json.dumps(audit, indent=2) + "\n")
    verified.to_csv(OUTPUT / "verified_metrics.csv", index=False)
    print(json.dumps(audit, indent=2))
    print(verified.to_string(index=False))
