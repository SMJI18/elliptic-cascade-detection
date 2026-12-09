"""Tune both replay learners on delayed validation outcomes, then score the late period."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from model import MCNGODE
from phase3_adapt import prefix_scaled, rows, update
from phase3_baselines import candidates
from phase3_stats import paired_draws
from phase4_stats import bands, weighted_ap
from protocol import SEEDS, load
from train_phase2 import net_scores

OUT = Path("results/phase4/replay_tuning")
DELAYS = (1, 4, 8)
WIDTHS = (16, 32)
VALIDATION = range(30, 35)
LATE = range(43, 50)
WINDOW = 8


def score(graphs, family, seed, config, start, end, targets, delay):
    assert all(end <= t - delay for t in targets)
    if family == "neural":
        torch.manual_seed(seed)
        learner = MCNGODE(width=WIDTHS[config])
        optimizer = torch.optim.AdamW(learner.parameters(), lr=.003)
        update(learner, optimizer, graphs, start, end, 5)
        scores = net_scores(learner, graphs, [t-1 for t in targets])
    else:
        x, y = rows(graphs, start, end)
        learner = candidates(seed)["boosting"][config].fit(x, y)
        scores = [learner.predict_proba(graphs[t-1]["raw"])[:, 1] for t in targets]
    batches = []
    for t, probabilities in zip(targets, scores, strict=True):
        g = graphs[t-1]
        batch = pd.DataFrame(dict(step=t, txId=g["ids"], label=g["y"].numpy(), score=probabilities,
                                  train_start=start, train_end=end, config=config))
        assert batch.txId.is_unique and batch.score.between(0, 1).all()
        batches.append(batch)
    return pd.concat(batches, ignore_index=True)


def prescore_window(graphs, family, seed, config, delay, targets):
    return pd.concat([score(graphs, family, seed, config, t-delay-WINDOW+1,
                            t-delay, [t], delay) for t in targets], ignore_index=True)


def run(family):
    graphs, _ = load()
    # Validation and deployment each fit transforms to a common eligible feature prefix.
    validation = prefix_scaled(graphs, min(VALIDATION)-max(DELAYS)) if family=="neural" else graphs
    deployment = prefix_scaled(graphs, 35-max(DELAYS)) if family=="neural" else graphs
    for seed in SEEDS:
        selected = []
        for delay in DELAYS:
            scores = []
            for config in range(2):
                pred = prescore_window(validation, family, seed, config, delay, VALIDATION)
                pred.to_csv(OUT/f"validation_{family}_{seed}_{delay}_{config}.csv.gz", index=False)
                known = pred.query("label >= 0")
                scores.append(average_precision_score(known.label, known.score))
            winner = int(np.argmax(scores))
            # We report only the common late period. At each score both validation selection
            # and label-dependent parameter fitting must already have been possible.
            assert max(VALIDATION) + delay <= min(LATE)
            for config, ap in enumerate(scores):
                selected.append(dict(family=family, seed=seed, delay=delay, config=config,
                                     validation_ap=ap, selected=config==winner,
                                     eligible_from=max(VALIDATION)+delay))
            frozen = score(deployment, family, seed, winner, 1, 35-delay, LATE, delay)
            recent = prescore_window(deployment, family, seed, winner, delay, LATE)
            for name, predictions in [("frozen", frozen), ("recent_8", recent)]:
                predictions.to_csv(OUT/f"{family}_{name}_{seed}_{delay}.csv.gz", index=False)
        pd.DataFrame(selected).to_csv(OUT/f"selection_{family}_{seed}.csv", index=False)
        print(family, seed, flush=True)


def report():
    reference = pd.read_csv("results/phase2/forest_7.csv.gz", usecols=["step","txId","label"])
    reference = reference.query("step >= 43").sort_values("txId").reset_index(drop=True)
    weights = np.vstack([np.ones(len(LATE)), paired_draws(2000, 3, 42)[:,8:]])
    seed_results, summary = [], []
    for family in ["boosting", "neural"]:
        choices = pd.concat([pd.read_csv(OUT/f"selection_{family}_{s}.csv") for s in SEEDS])
        for delay in DELAYS:
            paired = {}
            for memory in ("frozen","recent_8"):
                matrices = []
                for seed in SEEDS:
                    subset = choices.query("delay==@delay and seed==@seed")
                    assert len(subset)==2 and subset.selected.sum()==1
                    val_aps = []
                    for config in (0,1):
                        val = pd.read_csv(OUT/f"validation_{family}_{seed}_{delay}_{config}.csv.gz")
                        assert set(val.step)==set(VALIDATION) and val.train_end.eq(val.step-delay).all()
                        assert val.train_start.eq(val.train_end-WINDOW+1).all() and val.txId.is_unique
                        known = val.query("label>=0")
                        val_aps.append(average_precision_score(known.label,known.score))
                    np.testing.assert_allclose(val_aps,subset.sort_values("config").validation_ap,atol=1e-12)
                    winner = int(subset.query("selected").config.item())
                    assert winner==np.argmax(val_aps)
                    frame = pd.read_csv(OUT/f"{family}_{memory}_{seed}_{delay}.csv.gz",
                                        converters={"score":float}).sort_values("txId").reset_index(drop=True)
                    pd.testing.assert_frame_equal(frame[reference.columns], reference)
                    assert frame.score.between(0,1).all() and frame.config.eq(winner).all()
                    assert (frame.step>=subset.eligible_from.max()).all()
                    if memory=="frozen":
                        assert frame.train_start.eq(1).all() and frame.train_end.eq(35-delay).all()
                    else:
                        assert frame.train_end.eq(frame.step-delay).all() and frame.train_start.eq(frame.train_end-7).all()
                    known = frame.query("label>=0")
                    ap = weighted_ap(known.label.to_numpy(), known.score.to_numpy(),
                                     known.step.to_numpy()-min(LATE), weights)
                    by_step = [average_precision_score(g.label,g.score) for _,g in known.groupby("step")]
                    snapshot = (weights @ by_step) / weights.sum(axis=1)
                    np.testing.assert_allclose(ap[0],average_precision_score(known.label,known.score),atol=1e-12)
                    matrices.append(np.stack([ap,snapshot]))
                    seed_results.append(dict(family=family,memory=memory,delay=delay,seed=seed,
                                             pooled_ap=ap[0],mean_snapshot_ap=snapshot[0]))
                paired[memory] = np.stack(matrices)
            for memory, matrices in paired.items():
                diff = matrices-paired["frozen"]
                summary.append(dict(family=family,memory=memory,delay=delay,period="43_49",
                                    **bands(matrices.mean(axis=0),""),
                                    **bands(diff.mean(axis=0),"delta_vs_frozen_")))
    pd.DataFrame(seed_results).to_csv(OUT/"metrics_by_seed.csv",index=False)
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["neural","boosting","report"])
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        report() if args.action=="report" else run(args.action)
