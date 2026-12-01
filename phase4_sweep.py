"""Replay frozen, expanding and sliding-window supervision under strictly delayed labels."""
import argparse
import json
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from phase3_adapt import neural, prefix_scaled, rows, update
from phase3_baselines import candidates
from protocol import SEEDS, load
from train_phase2 import net_scores

DELAYS = (1, 2, 3, 4, 6, 8)
WINDOWS = (4, 8, 12)
STEPS = range(35, 50)
NEURAL_EPOCHS = 5
OUT = Path("results/phase4/predictions")


def calendar(delays=DELAYS, windows=WINDOWS):
    plan = defaultdict(list)
    for delay in delays:
        first = STEPS.start - delay
        for step in STEPS:
            available = step - delay
            plan[(1, first)].append(("frozen", delay, step))
            plan[(1, available)].append(("expanding", delay, step))
            for window in windows:
                start = max(1, available - window + 1)
                plan[(start, available)].append((f"recent_{window}", delay, step))
    return plan


def test_availability():
    plan = calendar()
    coverage = set()
    for (start, end), jobs in plan.items():
        for memory, delay, step in jobs:
            assert 1 <= start <= end <= step - delay < step
            if memory == "frozen":
                assert start == 1 and end == 35 - delay
            elif memory.startswith("recent_"):
                assert end - start + 1 == int(memory.split("_")[1])
                assert end == step - delay
            else:
                assert start == 1 and end == step - delay
            key = (memory, delay, step)
            assert key not in coverage
            coverage.add(key)
    assert len(coverage) == (2 + len(WINDOWS)) * len(DELAYS) * len(STEPS)


def run_family(graphs, plan, family, seed):
    buffers = defaultdict(list)
    for (start, end), jobs in sorted(plan.items()):
        target_steps = sorted({t for _, _, t in jobs})
        if family == "neural":
            model, opt = neural(seed)
            update(model, opt, graphs, start, end, NEURAL_EPOCHS)
            prediction = dict(zip(target_steps, net_scores(model, graphs, [t-1 for t in target_steps])))
        else:
            x, y = rows(graphs, start, end)
            if np.unique(y).size == 1:
                prediction = {t: np.full(len(graphs[t-1]["ids"]), float(y[0])) for t in target_steps}
            else:
                model = candidates(seed)[family][0]
                model.fit(x, y)
                prediction = {t: model.predict_proba(graphs[t-1]["raw"])[:, 1] for t in target_steps}
        for memory, delay, step in jobs:
            graph = graphs[step-1]
            buffers[(memory, delay)].append(pd.DataFrame({
                "step": step, "txId": graph["ids"], "label": graph["y"].numpy(),
                "score": prediction[step], "train_start": start, "train_end": end}))
    expected = sum(len(g["ids"]) for g in graphs[34:])
    for (memory, delay), chunks in buffers.items():
        data = pd.concat(chunks, ignore_index=True).sort_values(["step", "txId"])
        if (len(data) != expected or not data.txId.is_unique or
                not data.score.between(0, 1).all() or not (data.train_end <= data.step - delay).all()):
            raise RuntimeError("Replay coverage or availability check failed")
        path = OUT / f"{family}_{memory}_delay_{delay}_{seed}.csv.gz"
        temporary = path.with_suffix(".tmp")
        data.to_csv(temporary, index=False, compression={"method": "gzip", "compresslevel": 3, "mtime": 0})
        temporary.replace(path)
    print(f"Finished {family} seed {seed}", flush=True)


def save_manifest():
    manifest = dict(
        steps=list(STEPS), seeds=SEEDS, delays=list(DELAYS), windows=list(WINDOWS),
        families=["forest", "boosting", "neural"],
        policies=["expanding", "frozen"] + [f"recent_{w}" for w in WINDOWS],
        schema=["step", "txId", "label", "score", "train_start", "train_end"],
        label_encoding={"unknown": -1, "licit": 0, "illicit": 1},
        tree_source="Unmodified original/repeated_benchmark.py fixed defaults.",
        neural_training="Fresh width-16 MCNGODE, AdamW learning rate 0.003, chronological "
                        "graph minibatches, Phase 2 auxiliary loss and clipped gradients.",
        neural_epochs=NEURAL_EPOCHS, neural_scaler_fit_steps=[1, STEPS.start - max(DELAYS)],
        tuning="Fixed candidate zero for both tree families and five neural epochs for every "
               "seed and delay. No validation labels are used to select configurations.",
        availability="A prediction at t may use labels through t-delay. Frozen ends at "
                     "35-delay, expanding starts at 1, rolling windows include the last N "
                     "released snapshots. Inputs and scores are available at snapshot close.",
        scope="Score all transactions; fit and evaluate supervision on known labels.",
        training_fits_per_family_seed=len(calendar()),
        expected_score_files=3 * len(SEEDS) * (len(WINDOWS) + 2) * len(DELAYS))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def verify_family(graphs, family, seed):
    """Check the serialized predictions against raw snapshot identities and the policy calendar."""
    expected = pd.concat([
        pd.DataFrame(dict(step=t, txId=graphs[t-1]["ids"], label=graphs[t-1]["y"].numpy()))
        for t in STEPS
    ], ignore_index=True).sort_values(["step", "txId"]).reset_index(drop=True)
    records = []
    schedule = {job: span for span, jobs in calendar().items() for job in jobs}
    for delay in DELAYS:
        initial = None
        for memory in ["frozen", "expanding"] + [f"recent_{width}" for width in WINDOWS]:
            path = OUT / f"{family}_{memory}_delay_{delay}_{seed}.csv.gz"
            data = pd.read_csv(path).sort_values(["step", "txId"]).reset_index(drop=True)
            if not data[["step", "txId", "label"]].equals(expected):
                raise ValueError(f"Unexpected transactions or labels in {path}")
            for step, group in data.groupby("step"):
                span = schedule[memory, delay, step]
                if not group.train_start.eq(span[0]).all() or not group.train_end.eq(span[1]).all():
                    raise ValueError(f"Incorrect fit span for step {step} in {path}")
            if not data.score.between(0, 1).all():
                raise ValueError(f"Invalid probability in {path}")
            if memory == "frozen":
                initial = data.loc[data.step == STEPS.start, "score"].to_numpy()
            elif memory == "expanding":
                same = data.loc[data.step == STEPS.start, "score"].to_numpy()
                if not np.array_equal(initial, same):
                    raise ValueError(f"Frozen and expanding initial scores differ for {path}")
            records.append(dict(file=path.name, rows=len(data),
                                known=int(data.label.ge(0).sum()),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    pd.DataFrame(records).to_csv(OUT / f"verified_{family}_{seed}.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["forest", "boosting", "neural"], required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    test_availability()
    graphs, _ = load()
    if args.family == "neural":
        graphs = prefix_scaled(graphs, STEPS.start - max(DELAYS))
    OUT.mkdir(parents=True, exist_ok=True)
    save_manifest()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for seed in args.seeds:
            if not args.verify_only:
                run_family(graphs, calendar(), args.family, seed)
            verify_family(graphs, args.family, seed)


if __name__ == "__main__":
    main()
