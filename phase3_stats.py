"""Compare prespecified hypotheses using paired snapshot and pooled average precision."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent
PHASE3 = ROOT / "results/phase3"
DIRECTORIES = [ROOT / "results/phase2", *(PHASE3 / sub for sub in ("neural", "baselines", "adapt", "controls"))]
SEEDS = (7, 13, 21, 42, 99)
PERIODS = {"all": (35, 49), "35_42": (35, 42), "43_49": (43, 49)}
MIN_POSITIVES = 20


def paired_draws(draw_count, block, seed):
    """Sample only contiguous blocks fully contained in their regime."""
    rng = np.random.default_rng(seed)
    weights = np.zeros((draw_count, 15), dtype=np.int16)
    for offset, size in ((0, 8), (8, 7)):
        if not 1 <= block <= size:
            raise ValueError("Block length must fit both regimes")
        starts = rng.integers(0, size - block + 1, (draw_count, (size + block - 1) // block))
        indices = (starts[:, :, None] + np.arange(block)).reshape(draw_count, -1)[:, :size]
        np.add.at(weights, (np.arange(draw_count)[:, None], indices + offset), 1)
    return weights


def weighted_pooled_ap(labels, scores, step_index, weights):
    """Exact weighted AP, grouping score ties after a single ranking per seed and model."""
    order = np.argsort(-scores, kind="stable")
    sorted_score = scores[order]
    starts = np.r_[0, 1 + np.flatnonzero(sorted_score[1:] != sorted_score[:-1])]
    groups = len(starts)
    if not groups:
        raise ValueError("Empty ranking")
    unit_weights, inverse = np.unique(weights, axis=0, return_inverse=True)
    aps = np.empty(len(unit_weights))
    positive = labels[order]
    step_index = step_index[order]
    for offset in range(0, len(unit_weights), 24):
        weight = unit_weights[offset:offset + 24, step_index].astype(np.float64)
        total = np.add.reduceat(weight, starts, axis=1)
        hits = np.add.reduceat(weight * positive, starts, axis=1)
        tp = hits.cumsum(axis=1)
        seen = total.cumsum(axis=1)
        precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
        ap = np.divide((precision * hits).sum(axis=1), tp[:, -1],
                       out=np.full(len(weight), np.nan), where=tp[:, -1] > 0)
        aps[offset:offset + len(weight)] = ap
    return aps[inverse]


def calculate_metrics(label, score):
    positives = int(label.sum())
    predicted = score >= 0.5
    true_pos = int(label[predicted].sum())
    n = len(label)
    return dict(labeled=n, positives=positives, negatives=n-positives,
                prevalence=positives/n, low_positive_count=positives < MIN_POSITIVES,
                ap=average_precision_score(label, score) if positives else np.nan,
                auc=roc_auc_score(label, score) if 0 < positives < n else np.nan,
                brier=brier_score_loss(label, score),
                flagged=int(predicted.sum()), true_positive=true_pos,
                precision_at_half=true_pos/predicted.sum() if predicted.any() else np.nan,
                recall_at_half=true_pos/positives if positives else np.nan)


def compute(frame, weights):
    known = frame.loc[frame.label.ne(-1)]
    label = known.label.to_numpy()
    score = known.score.to_numpy()
    step = known.step.to_numpy()
    per_step = []
    for t in range(35, 50):
        mask = step == t
        if not mask.any():
            raise ValueError(f"No observed labels at step {t}")
        per_step.append(dict(step=t, population=int(frame.step.eq(t).sum()),
                             **calculate_metrics(label[mask], score[mask])))
    period_rows, draws = {}, {}
    daily_ap = np.array([row["ap"] for row in per_step])
    for period, (start, end) in PERIODS.items():
        mask = (step >= start) & (step <= end)
        subweights = weights[:, start-35:end-34]
        metric = calculate_metrics(label[mask], score[mask])
        pooled = weighted_pooled_ap(label[mask], score[mask], step[mask]-start,
                                    np.vstack([np.ones(end-start+1, dtype=np.int16), subweights]))
        if not np.isclose(pooled[0], metric["ap"], equal_nan=True, atol=1e-12):
            raise ValueError("Tie-aware AP failed independent scikit-learn check")
        daily = daily_ap[start-35:end-34]
        defined = np.isfinite(daily)
        denominator = subweights[:, defined].sum(axis=1)
        macro_draws = np.divide(subweights[:, defined] @ daily[defined], denominator,
                                out=np.full(len(weights), np.nan), where=denominator > 0)
        period_rows[period] = dict(snapshot_ap=np.nanmean(daily), defined_snapshot_count=int(defined.sum()),
                                   min_snapshot_positives=min(row["positives"] for row in per_step
                                                              if start <= row["step"] <= end),
                                   **metric)
        draws[period] = np.column_stack([pooled[1:], macro_draws])
    return per_step, period_rows, draws


def sources(directories, names):
    mapping = {}
    for directory in directories:
        for path in sorted(directory.glob("*_*.csv.gz")):
            name, suffix = path.name.removesuffix(".csv.gz").rsplit("_", 1)
            if directory.name == "phase2":
                name = "phase2_" + name
            if name not in names or not suffix.isdigit():
                continue
            key = name, int(suffix)
            if key in mapping:
                raise ValueError(f"Ambiguous prediction file for {key}")
            mapping[key] = path
    missing = [(name, seed) for name in names for seed in SEEDS if (name, seed) not in mapping]
    if missing:
        raise FileNotFoundError(f"Missing prediction files: {missing}")
    return mapping


def run(contrasts, directories, output, draw_count=2000, block=3, rng_seed=42):
    names = sorted({name for pair in contrasts for name in pair})
    if any(len(pair) != 2 or pair[0] == pair[1] for pair in contrasts):
        raise ValueError("Pass each contrast as distinct model_a:model_b")
    if len(set(contrasts)) != len(contrasts) or draw_count < 2:
        raise ValueError("Contrasts must be unique and at least two bootstrap draws are required")
    files = sources(directories, names)
    weights = paired_draws(draw_count, block, rng_seed)
    inputs, metrics, daily, reference = [], {}, [], None
    samples = {}
    cache = {}
    for name in names:
        for seed in SEEDS:
            path = files[name, seed]
            frame = pd.read_csv(path, usecols=["txId", "step", "label", "score"],
                                converters={"score": float}).sort_values("txId").reset_index(drop=True)
            identity = frame[["txId", "step", "label"]]
            if reference is None:
                reference = identity.copy()
            pd.testing.assert_frame_equal(identity, reference)
            if (frame.txId.duplicated().any() or set(frame.step) != set(range(35, 50))
                    or not frame.label.isin([-1, 0, 1]).all() or not frame.score.between(0, 1).all()):
                raise ValueError(f"Invalid IDs, labels, steps or scores: {path}")
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            inputs.append(dict(model=name, seed=seed, file=str(path.relative_to(ROOT)) if
                               path.is_relative_to(ROOT) else str(path), sha256=digest))
            score_hash = hashlib.sha256(frame.score.to_numpy().tobytes()).digest()
            if score_hash not in cache:
                cache[score_hash] = compute(frame, weights)
            rows, by_period, estimates = cache[score_hash]
            daily.extend(dict(model=name, seed=seed, **row) for row in rows)
            for period in PERIODS:
                metrics[name, seed, period] = by_period[period]
                samples[name, seed, period] = estimates[period]
    paired, interval = [], []
    for left, right in contrasts:
        for period in PERIODS:
            differences = []
            for seed in SEEDS:
                a, b = metrics[left, seed, period], metrics[right, seed, period]
                differences.append([a["ap"]-b["ap"], a["snapshot_ap"]-b["snapshot_ap"]])
                paired.append(dict(left=left, right=right, period=period, seed=seed,
                                   left_pooled_ap=a["ap"], right_pooled_ap=b["ap"],
                                   delta_pooled_ap=differences[-1][0],
                                   left_snapshot_ap=a["snapshot_ap"], right_snapshot_ap=b["snapshot_ap"],
                                   delta_snapshot_ap=differences[-1][1]))
            draws = np.mean([samples[left, seed, period] - samples[right, seed, period]
                             for seed in SEEDS], axis=0)
            lo, hi = np.nanquantile(draws, [.025, .975], axis=0)
            obs = np.mean(differences, axis=0)
            interval.append(dict(left=left, right=right, period=period,
                                 paired_seeds=len(SEEDS), **{k: a[k] for k in
                                 ("labeled", "positives", "prevalence", "min_snapshot_positives")},
                                 low_count_step=a["min_snapshot_positives"] < MIN_POSITIVES,
                                 delta_pooled_ap=obs[0], pooled_lower=lo[0], pooled_upper=hi[0],
                                 delta_snapshot_ap=obs[1], snapshot_lower=lo[1], snapshot_upper=hi[1],
                                 effective_pooled_draws=int(np.isfinite(draws[:, 0]).sum()),
                                 effective_snapshot_draws=int(np.isfinite(draws[:, 1]).sum())))
    output.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(daily).to_csv(output / "per_step.csv", index=False)
    pd.DataFrame([dict(model=m, seed=s, period=p, **v) for (m,s,p),v in metrics.items()]).to_csv(
        output / "model_metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(output / "paired_seeds.csv", index=False)
    pd.DataFrame(interval).to_csv(output / "paired_intervals.csv", index=False)
    pd.DataFrame(inputs).to_csv(output / "input_manifest.csv", index=False)
    (output / "bootstrap.json").write_text(json.dumps(dict(
        draws=draw_count, block_length=block, random_seed=rng_seed, seeds=SEEDS,
        regimes=[[35,42],[43,49]], low_count_definition=f"fewer than {MIN_POSITIVES} illicit labels in a snapshot",
        estimand="Mean paired model difference over five fixed fitting seeds; snapshot AP equally weights steps with positives; pooled AP reranks all observed labels.",
        interval="Pointwise paired 95% percentile intervals over nonwrapping overlapping snapshot blocks sampled within each regime. Truncate final block to regime length. Model fitting and seed variability excluded.",
        multiplicity="Exploratory individual contrasts; no familywise adjustment."), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append")
    parser.add_argument("--output", type=Path, default=PHASE3 / "tables")
    parser.add_argument("--contrast", required=True, action="append", help="left:right; repeat for each research hypothesis")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--block", type=int, default=3)
    parser.add_argument("--rng-seed", type=int, default=42)
    args = parser.parse_args()
    run([tuple(c.split(":")) for c in args.contrast], args.input or DIRECTORIES, args.output,
        args.draws, args.block, args.rng_seed)
