"""Check dynamic-model learning curves and refit on Weber's full training period."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_recall_fscore_support
from torch import nn
from torch.nn import functional as F

from phase3_adapt import prefix_scaled
from phase3_neural import save_scores
from phase4_dynamic import EvolveGCN, Roland, prepare, predict, score
from protocol import SEEDS, load

OUT = Path("results/phase4/weber")
DYNAMIC = OUT.parent / "dynamic"


def learner(family, width, seed):
    torch.manual_seed(seed)
    model = {"evolvegcn": EvolveGCN, "roland": Roland}[family](width)
    return model, torch.optim.AdamW(model.parameters(), lr=.003)


def train_epoch(model, opt, graphs, end):
    model.train()
    losses = []
    for i, g in enumerate(graphs[:end]):
        labels = g["y"]
        known = labels >= 0
        loss = F.binary_cross_entropy_with_logits(score(model, graphs, i)[known], labels[known].float())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        losses.append(float(loss.detach()))
    return np.mean(losses)


def run(family, diagnostic=False):
    graphs = prepare(load()[0])
    refit = prefix_scaled(graphs, 34)
    table = pd.read_csv(DYNAMIC / f"selection_{family}.csv")
    choices = table.loc[table.groupby("seed").validation_ap.idxmax()].set_index("seed")
    y = np.concatenate([g["y"].numpy() for g in graphs[29:34]])
    curves, summary = [], []
    for seed in SEEDS:
        width = int(choices.loc[seed, "width"])
        model, opt = learner(family, width, seed)
        best = -1
        for epoch in range(1, (100 if diagnostic else 30) + 1):
            loss = train_epoch(model, opt, graphs, 29)
            p = np.concatenate(predict(model, graphs, range(29, 34)))
            ap = average_precision_score(y[y >= 0], p[y >= 0])
            curves.append(dict(seed=seed, model=family, epoch=epoch, width=width,
                               mean_snapshot_train_bce=loss, validation_ap=ap))
            if ap > best:
                best, chosen = ap, epoch
                prec, rec, cuts = precision_recall_curve(y[y >= 0], p[y >= 0])
                f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-15)
                threshold = cuts[f1.argmax()]
            if diagnostic and epoch >= 30 and epoch - chosen >= 12:
                break
        if diagnostic:
            pd.DataFrame(curves).to_csv(OUT/f"extended_{family}.csv", index=False)
            continue
        model, opt = learner(family, width, seed)
        for _ in range(chosen):
            train_epoch(model, opt, refit, 34)
        predictions = predict(model, refit, range(34, 49))
        save_scores(OUT, family, seed, refit, predictions)
        test_y = np.concatenate([g["y"].numpy() for g in refit[34:]])
        scores = np.concatenate(predictions)[test_y >= 0]
        test_y = test_y[test_y >= 0]
        ap = average_precision_score(test_y, scores)
        for name, cut in [("half", .5), ("validation_f1", threshold)]:
            precision, recall, f1, _ = precision_recall_fscore_support(
                test_y, scores >= cut, average="binary", zero_division=0)
            summary.append(dict(model=family, seed=seed, width=width, epochs=chosen,
                                validation_ap=best, rule=name, threshold=cut, ap=ap,
                                precision=precision, recall=recall, f1=f1))
        pd.DataFrame(curves).to_csv(OUT/f"curves_{family}.csv", index=False)
        pd.DataFrame(summary).to_csv(OUT/f"metrics_{family}.csv", index=False)
        print(family, seed, chosen, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=["roland", "evolvegcn"])
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    run(args.family, args.diagnostic)
