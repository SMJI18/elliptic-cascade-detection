"""Validation-selected, seed-matched tests of the information in directed neighborhoods."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from protocol import SEEDS, load

# Keep the recovered controls' donor selection and upstream feature definitions.
sys.path.append(str(Path(__file__).resolve().parent / "original"))
from graph_controls import shuffled_context
from research import feature_sets
from repeated_benchmark import estimators

OUT = Path("results/phase3/controls")
MODES = ("shuffle_snapshot", "shuffle_snapshot_degree")


def donors(graphs, seed, mode):
    steps = np.concatenate([np.full(len(g["ids"]), t) for t, g in enumerate(graphs)])
    degrees = np.concatenate([np.bincount(g["edge"][1], minlength=len(g["ids"])) for g in graphs])
    # shuffled_context reads the indegree in the first context column.
    mapping = shuffled_context(np.empty((len(steps), 0)), degrees[:, None], steps,
                               seed + 1000, mode == "shuffle_snapshot_degree")
    offsets = np.r_[0, np.cumsum([len(g["ids"]) for g in graphs])]
    return [mapping[a:b] - a for a, b in zip(offsets[:-1], offsets[1:])]


def rewire(graphs, mappings):
    """Move incoming edge lists to recipients. Self-features stay at their original nodes."""
    revised = []
    for g, donor in zip(graphs, mappings, strict=True):
        recipient = np.argsort(donor)
        if not np.array_equal(donor[recipient], np.arange(len(donor))):
            raise ValueError("Context donors must form a within-snapshot permutation")
        edge = g["edge"].clone()
        edge[1] = torch.from_numpy(recipient[edge[1].numpy()])
        revised.append({**g, "edge": edge})
    return revised


def forest_features(graphs):
    arrays = []
    for g in graphs:
        local = pd.DataFrame(g["raw"], index=g["ids"])
        edges = pd.DataFrame(g["ids"][g["edge"].numpy()].T, columns=["txId1", "txId2"])
        for name, features in feature_sets(local, edges.drop_duplicates(), np.ones(len(local))):
            if name == "two_hop":
                arrays.append(features)
                break
    return arrays


def fit_forest(arrays, graphs, mapping, seed):
    x = [np.column_stack((a[:, :93], a[d, 93:])) for a, d in zip(arrays, mapping, strict=True)]
    train_y = np.concatenate([g["y"].numpy() for g in graphs[:29]])
    val_y = np.concatenate([g["y"].numpy() for g in graphs[29:34]])
    train_x, val_x = np.concatenate(x[:29])[train_y >= 0], np.concatenate(x[29:34])[val_y >= 0]
    best_ap = -1
    trials = []
    baseline = dict(estimators(seed))["forest"]
    for leaf in (baseline.min_samples_leaf, 1):
        model = clone(baseline).set_params(min_samples_leaf=leaf)
        model.fit(train_x, train_y[train_y >= 0])
        ap = average_precision_score(val_y[val_y >= 0], model.predict_proba(val_x)[:, 1])
        trials.append(dict(parameter="min_samples_leaf", value=leaf, validation_ap=ap))
        if ap > best_ap:
            best_ap, best, choice = ap, model, leaf
    return [best.predict_proba(a)[:, 1] for a in x[34:]], choice, best_ap, trials


def fit_neural(graphs, seed, variant):
    from phase3_neural import fit, predict

    best_ap = -1
    trials = []
    for width in (16, 32):
        model, epoch, ap = fit(graphs, seed, width, variant=variant)
        trials.append(dict(parameter="width", value=width, epoch=epoch, validation_ap=ap))
        if ap > best_ap:
            best_ap, best, choice = ap, model, width
    return predict(best, graphs, range(34, 49)), choice, best_ap, trials


def write_predictions(graphs, scores, name, seed):
    frames = [pd.DataFrame(dict(step=t, txId=g["ids"], label=g["y"].numpy(), score=p))
              for t, (g, p) in enumerate(zip(graphs[34:], scores, strict=True), 35)]
    data = pd.concat(frames, ignore_index=True)
    if data.txId.duplicated().any() or not data.score.between(0, 1).all():
        raise ValueError("Invalid final predictions")
    path = OUT / f"{name}_{seed}.csv.gz"
    tmp = path.with_suffix(".partial.gz")
    data.to_csv(tmp, index=False)
    tmp.replace(path)


def run(family):
    torch.set_num_threads(1)
    graphs, _ = load()
    arrays = forest_features(graphs) if family == "forest" else None
    modes = ("true", *MODES) if family == "forest" else ("no_graph", *MODES)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for seed in SEEDS:
        for mode in modes:
            name = f"{family}_{mode}"
            mapping = ([np.arange(len(g["ids"])) for g in graphs] if mode in ("true", "no_graph")
                       else donors(graphs, seed, mode))
            if family == "forest":
                scores, choice, ap, trials = fit_forest(arrays, graphs, mapping, seed)
            else:
                inputs = graphs if mode == "no_graph" else rewire(graphs, mapping)
                variant = "no_graph" if mode == "no_graph" else "full"
                scores, choice, ap, trials = fit_neural(inputs, seed, variant)
            write_predictions(graphs, scores, name, seed)
            rows.extend(dict(model=name, seed=seed, selected=t["value"] == choice, **t) for t in trials)
            pd.DataFrame(rows).to_csv(OUT / f"selection_{family}.csv", index=False)
            print(name, seed, choice, ap, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("forest", "neural"))
    run(parser.parse_args().family)
