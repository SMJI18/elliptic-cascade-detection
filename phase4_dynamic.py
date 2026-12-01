"""Frozen node classifiers with the authors' EvolveGCN-H and ROLAND-GRU updates."""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from phase3_neural import save_scores
from protocol import SEEDS, load


OUT = Path("results/phase4/dynamic")
HISTORY = 3


class MatrixGate(nn.Module):
    def __init__(self, rows, cols):
        super().__init__()
        self.input = nn.Parameter(torch.empty(rows, rows))
        self.hidden = nn.Parameter(torch.empty(rows, rows))
        self.bias = nn.Parameter(torch.zeros(rows, cols))
        for weight in (self.input, self.hidden):
            nn.init.uniform_(weight, -rows**-.5, rows**-.5)

    def forward(self, summary, previous):
        return self.input @ summary + self.hidden @ previous + self.bias


class EvolvingLayer(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.initial = nn.Parameter(torch.empty(inputs, width))
        self.scorer = nn.Parameter(torch.empty(inputs))
        nn.init.uniform_(self.initial, -width**-.5, width**-.5)
        nn.init.uniform_(self.scorer, -inputs**-.5, inputs**-.5)
        self.update = MatrixGate(inputs, width)
        self.reset = MatrixGate(inputs, width)
        self.candidate = MatrixGate(inputs, width)

    def forward(self, features, adjacency, previous):
        scores = features @ (self.scorer / self.scorer.norm())
        indices = scores.topk(self.initial.shape[1]).indices
        summary = (features[indices] * scores[indices].tanh()[:, None]).T
        z = self.update(summary, previous).sigmoid()
        r = self.reset(summary, previous).sigmoid()
        weight = (1-z)*previous + z*self.candidate(summary, r*previous).tanh()
        return F.relu(adjacency @ (features @ weight)), weight


class EvolveGCN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList([EvolvingLayer(93, width), EvolvingLayer(width, width)])
        self.head = nn.Linear(width, 1)

    def forward(self, sequence):
        weights = [layer.initial for layer in self.layers]
        for graph in sequence:
            h = graph["x"]
            for i, layer in enumerate(self.layers):
                h, weights[i] = layer(h, graph["adj"], weights[i])
        return self.head(h).flatten()


def retrieve_state(ids, previous, template):
    """Gather the last state for each transaction ID, or zeros for a new ID."""
    state = template.new_zeros(template.shape)
    unmatched = np.ones(len(ids), dtype=bool)
    for old_ids, old_h in reversed(previous):
        current = np.flatnonzero(unmatched)
        matched = old_ids.get_indexer(ids[current])
        present = matched >= 0
        state[current[present]] = old_h[matched[present]]
        unmatched[current[present]] = False
    return state


class RolandLayer(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.conv = nn.Linear(inputs, width, bias=False)
        self.bias = nn.Parameter(torch.zeros(width))
        self.z = nn.Linear(2*width, width)
        self.r = nn.Linear(2*width, width)
        self.candidate = nn.Linear(2*width, width)

    def forward(self, h, graph, history):
        x = F.relu(graph["adj"] @ self.conv(h) + self.bias)
        old = retrieve_state(graph["id_index"], history, x)
        pair = torch.cat([x, old], dim=1)
        z, r = self.z(pair).sigmoid(), self.r(pair).sigmoid()
        new = self.candidate(torch.cat([x, r*old], dim=1)).tanh()
        return z*old + (1-z)*new


class Roland(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList([RolandLayer(93, width), RolandLayer(width, width)])
        self.head = nn.Linear(width, 1)

    def forward(self, sequence):
        histories = [[] for _ in self.layers]
        for graph in sequence:
            h = graph["x"]
            for i, layer in enumerate(self.layers):
                h = layer(h, graph, histories[i])
                histories[i].append((graph["id_index"], h))
        return self.head(h).flatten()


def prepare(graphs):
    for graph in graphs:
        n = len(graph["ids"])
        edge, weights = gcn_norm(graph["edge"], num_nodes=n, dtype=graph["x"].dtype)
        graph["adj"] = torch.sparse_coo_tensor(edge.flip(0), weights, (n,n)).coalesce().to_sparse_csr()
        graph["id_index"] = pd.Index(graph["ids"])
    return graphs


def score(model, graphs, i):
    return model(graphs[max(0, i-HISTORY+1):i+1])


@torch.no_grad()
def predict(model, graphs, indices):
    model.eval()
    return [score(model, graphs, i).sigmoid().numpy() for i in indices]


def fit(family, width, seed, graphs):
    torch.manual_seed(seed)
    model = {"evolvegcn":EvolveGCN, "roland":Roland}[family](width)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    best, chosen = -1, 0
    labels = np.concatenate([g["y"] for g in graphs[29:34]])
    for epoch in range(1,11):
        model.train()
        for i, graph in enumerate(graphs[:29]):
            logits = score(model, graphs, i)
            known = graph["y"] >= 0
            loss = F.binary_cross_entropy_with_logits(logits[known], graph["y"][known].float())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        scores = np.concatenate(predict(model, graphs, range(29,34)))
        ap = average_precision_score(labels[labels>=0], scores[labels>=0])
        if ap > best:
            best, chosen, state = ap, epoch, copy.deepcopy(model.state_dict())
        elif epoch-chosen >= 3:
            break
    model.load_state_dict(state)
    return best, chosen, model


def experiment(family, graphs):
    selection=[]
    for seed in SEEDS:
        candidates=[]
        for width in (16,32):
            ap, epoch, model = fit(family,width,seed,graphs)
            candidates.append((ap, model))
            selection.append(dict(seed=seed,width=width,epoch=epoch,validation_ap=ap))
        model = max(candidates,key=lambda x:x[0])[1]
        save_scores(OUT, family, seed, graphs, predict(model, graphs, range(34,49)))
        print(family, seed, flush=True)
    pd.DataFrame(selection).to_csv(OUT/f"selection_{family}.csv",index=False)


def report():
    per_step, metrics = [], []
    for family in ("evolvegcn","roland"):
        for seed in SEEDS:
            rows = pd.read_csv(OUT/f"{family}_{seed}.csv.gz")
            known=rows[rows.label>=0]
            daily = known.groupby("step")[["score","label"]].apply(
                lambda g: average_precision_score(g.label,g.score) if g.label.any() else np.nan)
            per_step.extend(dict(model=family,seed=seed,step=t,ap=a) for t,a in daily.items())
            for name,start,end in (("all",35,49),("35_42",35,42),("43_49",43,49)):
                g=known[known.step.between(start,end)]
                metrics.append(dict(model=family,seed=seed,period=name,
                                    ap=average_precision_score(g.label,g.score),
                                    snapshot_ap=daily.loc[start:end].mean(),
                                    brier=brier_score_loss(g.label,g.score)))
    pd.DataFrame(metrics).to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame(per_step).to_csv(OUT/"per_step.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["evolvegcn","roland","report"])
    action=parser.parse_args().action
    if action=="report":
        report()
    else:
        torch.set_num_threads(1)
        OUT.mkdir(exist_ok=True,parents=True)
        experiment(action,prepare(load()[0]))
