"""Extend both dynamic classifiers' validation searches, then score each test split."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_recall_curve

from phase3_adapt import prefix_scaled
from phase3_neural import save_scores
from phase4_dynamic import prepare, predict
from phase4_weber import learner, train_epoch
from protocol import SEEDS, load


OUT = Path("results/phase4/epoch_search")
WIDTHS = (16, 32)
INITIAL_LIMIT = 100
EXTENSION = 25
POST_PEAK = 12


def select_checkpoint(family, seed, width, graphs):
    model, optimizer = learner(family, width, seed)
    labels = np.concatenate([graph["y"].numpy() for graph in graphs[29:34]])
    known = labels >= 0
    best = -1
    trace = []
    horizon = INITIAL_LIMIT
    while len(trace) < horizon:
        epoch = len(trace) + 1
        loss = train_epoch(model, optimizer, graphs, 29)
        scores = np.concatenate(predict(model, graphs, range(29, 34)))[known]
        ap = average_precision_score(labels[known], scores)
        trace.append(dict(epoch=epoch, train_loss=loss, validation_ap=ap, width=width))
        if ap > best:
            best = ap
            chosen = epoch
            state = copy.deepcopy(model.state_dict())
            precision, recall, thresholds = precision_recall_curve(labels[known], scores)
            denom = np.maximum(precision[:-1] + recall[:-1], 1e-15)
            cut = thresholds[np.argmax(2 * precision[:-1] * recall[:-1] / denom)]
        if epoch == horizon and epoch - chosen < POST_PEAK:
            horizon += EXTENSION
    model.load_state_dict(state)
    return dict(width=width, epoch=chosen, validation_ap=best,
                threshold=cut, last_epoch=horizon), model, trace


def run(family, seeds):
    graphs = prepare(load()[0])
    weber = prefix_scaled(graphs, 34)
    OUT.mkdir(exist_ok=True, parents=True)
    for seed in seeds:
        candidates, traces = [], []
        for width in WIDTHS:
            fit, model, trace = select_checkpoint(family, seed, width, graphs)
            candidates.append((fit, model))
            traces.extend(trace)
            print(family, seed, width, fit, flush=True)
        fit, selected_model = max(candidates, key=lambda item: item[0]["validation_ap"])
        refit, optimizer = learner(family, fit["width"], seed)
        for _ in range(fit["epoch"]):
            train_epoch(refit, optimizer, weber, 34)
        for split, data, net in [("main", graphs, selected_model), ("weber", weber, refit)]:
            save_scores(OUT, f"{family}_{split}", seed, data, predict(net, data, range(34,49)))
        prefix = f"{family}_{seed}"
        pd.DataFrame(traces).to_csv(OUT/f"trace_{prefix}.csv", index=False)
        pd.DataFrame([configuration for configuration, _ in candidates]).to_csv(
            OUT/f"selection_{prefix}.csv", index=False)


def report():
    records = []
    reference = pd.read_csv("results/phase2/forest_7.csv.gz").sort_values("txId")
    identity = ["step","txId","label"]
    for family in ("evolvegcn", "roland"):
        for seed in SEEDS:
            selection = pd.read_csv(OUT/f"selection_{family}_{seed}.csv")
            trace = pd.read_csv(OUT/f"trace_{family}_{seed}.csv")
            assert set(selection.width) == set(WIDTHS)
            for config in selection.itertuples():
                curve = trace[trace.width == config.width]
                best = curve.loc[curve.validation_ap.idxmax()]
                assert best.epoch == config.epoch and best.validation_ap == config.validation_ap
                assert config.last_epoch == curve.epoch.max()
                assert 1 < config.epoch <= config.last_epoch - POST_PEAK
            fit = selection.loc[selection.validation_ap.idxmax()]
            for split in ("main", "weber"):
                rows = pd.read_csv(OUT/f"{family}_{split}_{seed}.csv.gz").sort_values("txId")
                pd.testing.assert_frame_equal(rows[identity].reset_index(drop=True),
                                              reference[identity].reset_index(drop=True))
                for period, start, stop in (("all",35,49),("late",43,49)):
                    known = rows[rows.step.between(start,stop) & (rows.label >= 0)]
                    daily = [average_precision_score(g.label,g.score) for _,g in known.groupby("step")
                             if g.label.any()]
                    records.append(dict(family=family, seed=seed, split=split, period=period,
                                        width=int(fit.width), epoch=int(fit.epoch), last_epoch=int(fit.last_epoch),
                                        validation_ap=fit.validation_ap, threshold=fit.threshold,
                                        ap=average_precision_score(known.label,known.score),
                                        snapshot_ap=np.mean(daily), brier=brier_score_loss(known.label,known.score),
                                        f1=f1_score(known.label,known.score>=fit.threshold)))
    pd.DataFrame(records).to_csv(OUT/"metrics.csv",index=False)
    (OUT/"protocol.json").write_text(json.dumps(dict(initial_limit=INITIAL_LIMIT,
        extension=EXTENSION, post_peak=POST_PEAK, widths=WIDTHS,seeds=SEEDS,
        main_train=[1,29], validation=[30,34], weber_refit=[1,34], test=[35,49]),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["evolvegcn","roland","report"])
    parser.add_argument("seeds", type=int, nargs="*", choices=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "report":
        report()
    else:
        if set(args.seeds) - set(SEEDS):
            parser.error("Use the protocol seed list.")
        run(args.action, args.seeds or SEEDS)
