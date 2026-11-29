"""Verified Elliptic input and chronological snapshot construction."""
import hashlib
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

DIGESTS = {
    "classes": "93e2e7b2405c735ba752bf6ba06b947561deddd1f5a8fc91e46f6a4c0e439493",
    "edgelist": "a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e",
    "features": "fd7f83573443c9e302e371d3f110e3b6224160f5d1ed8a287757936127800ff0",
}
SEEDS = [7, 13, 21, 42, 99]


def load():
    path = Path(os.environ.get("ELLIPTIC_ZIP", "elliptic-data-set.zip"))
    frames = {}
    with zipfile.ZipFile(path) as archive:
        for group, digest in DIGESTS.items():
            member = next(k for k in archive.namelist() if k.endswith(f"elliptic_txs_{group}.csv"))
            raw = archive.read(member)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Unrecognized real dataset file: {member}")
            frames[group] = pd.read_csv(io.BytesIO(raw), header=None if group == "features" else 0)
    frame = frames["features"].set_index(0)
    classes = frames["classes"].set_index("txId")["class"].loc[frame.index]
    if frame.shape != (203769, 166) or classes.value_counts().to_dict() != {
        "unknown": 157205, "2": 42019, "1": 4545
    }:
        raise ValueError("Invalid Elliptic dimensions or class counts")
    steps = frame.pop(1).to_numpy()
    # Only local attributes. The published aggregates may include future neighbors.
    raw = frame.iloc[:, :93].to_numpy(dtype=np.float32)
    scaler = StandardScaler().fit(raw[steps <= 29])
    np_stats = dict(mean=scaler.mean_.astype("float32"), scale=scaler.scale_.astype("float32"))
    edges = frames["edgelist"]
    src, dst = [frame.index.get_indexer(edges[col]) for col in ("txId1", "txId2")]
    if np.any(steps[src] != steps[dst]):
        raise ValueError("Unexpected cross-snapshot edge")
    graphs = []
    previous = np.zeros(4, dtype="float32")
    summaries = []
    for t in range(1, 50):
        rows = np.flatnonzero(steps == t)
        mask = steps[src] == t
        edge = np.searchsorted(rows, np.stack((src[mask], dst[mask])))
        indegree = np.bincount(edge[1], minlength=len(rows))
        summaries.append(previous)
        previous = np.array([np.log1p(len(rows)), np.log1p(edge.shape[1]),
                             np.mean(indegree == 0), np.mean(indegree >= 2)], dtype="float32")
        graphs.append(dict(ids=frame.index.values[rows], raw=raw[rows],
                           x=torch.from_numpy((raw[rows]-np_stats["mean"])/np_stats["scale"]),
                           edge=torch.from_numpy(edge), y=torch.tensor(
                               classes.iloc[rows].map({"unknown": -1,"1": 1,"2": 0}).values)))
    macro = np.asarray(summaries)
    norm = StandardScaler().fit(macro[:29])
    np_stats.update(macro_mean=norm.mean_.astype("float32"), macro_scale=norm.scale_.astype("float32"))
    for graph, ctx in zip(graphs, macro):
        graph["context"] = ctx
        graph["macro"] = torch.from_numpy((ctx-np_stats["macro_mean"])/np_stats["macro_scale"])
    return graphs, np_stats
