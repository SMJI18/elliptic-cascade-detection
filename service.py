"""Score one complete snapshot with the exact training schema."""
from functools import lru_cache
from pathlib import Path
import os
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from model import MCNGODE

app = FastAPI()


class Snapshot(BaseModel):
    # Rows are local attributes f1 to f93. Edges are directed row index pairs.
    features: list[list[float]]
    edges: list[tuple[int,int]]
    previous_snapshot_summary: list[float]
    previous_volumes: list[float]


@lru_cache
def artifacts():
    directory = Path(os.environ.get("MCNGODE_RESULTS", "results/phase2"))
    net = MCNGODE()
    net.load_state_dict(torch.load(directory/"model_42.pt",weights_only=True))
    return net.eval(), dict(np.load(directory/"scaler.npz"))


@app.post("/score")
def score(batch: Snapshot):
    net, stats = artifacts()
    x = np.asarray(batch.features,dtype="float32")
    ctx = np.asarray(batch.previous_snapshot_summary,dtype="float32")
    history = torch.tensor(batch.previous_volumes,dtype=torch.float32)
    edges = torch.tensor(batch.edges,dtype=torch.long).reshape(-1,2).T.contiguous()
    if (x.ndim != 2 or x.shape[1] != 93 or not len(x) or ctx.shape != (4,)
        or not np.isfinite(x).all() or not np.isfinite(ctx).all()
        or len(history)>4 or not torch.isfinite(history).all() or (history<0).any()
        or (edges.numel() and (edges.min()<0 or edges.max()>=len(x)))):
        raise HTTPException(422,"Invalid snapshot schema or edge endpoint")
    with torch.no_grad():
        logits,_ = net(torch.from_numpy((x-stats["mean"])/stats["scale"]), edges,
                       torch.from_numpy((ctx-stats["macro_mean"])/stats["macro_scale"]),history)
    return {"scores":logits.sigmoid().tolist()}
