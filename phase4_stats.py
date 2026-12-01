"""Rebuild Phase 4 policy comparisons from all-transaction prediction exports."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from phase3_stats import PERIODS, ROOT, SEEDS, paired_draws

BUDGETS = (.005, .01, .02, .05)
KEY = ["family", "memory", "delay"]
IDENTITY = ["step", "txId", "label"]
REFERENCE = ROOT / "results/phase2/forest_7.csv.gz"
PHASE = ROOT / "results/phase4"
FILE = re.compile(r"(forest|boosting|neural)_(recent_\d+|expanding|frozen)_delay_(\d+)_(\d+)\.csv\.gz")


def weighted_ap(y, score, step, weights):
    """Compute exact tied-score AP for every bootstrap row using only positive score thresholds."""
    order = np.argsort(-score, kind="stable")
    sorted_score = score[order]
    group_starts = np.r_[0, np.flatnonzero(np.diff(sorted_score)) + 1]
    group = np.empty(len(y), dtype=int)
    group[order] = np.repeat(np.arange(len(group_starts)), np.diff(np.r_[group_starts, len(y)]))
    flat = group * weights.shape[1] + step
    shape = (len(group_starts), weights.shape[1])
    count = np.bincount(flat, minlength=np.prod(shape)).reshape(shape)
    positive = np.bincount(flat[y == 1], minlength=np.prod(shape)).reshape(shape)
    thresholds = positive.any(axis=1)
    # Each row in a count matrix is a score tie, each column its snapshot.
    true_pos = positive.cumsum(axis=0)[thresholds].astype(float)
    total = count.cumsum(axis=0)[thresholds].astype(float)
    hits = positive[thresholds].astype(float)
    draws, inverse = np.unique(weights, axis=0, return_inverse=True)
    aps = np.empty(len(draws))
    if not thresholds.any():
        return np.full(len(weights), np.nan)
    for start in range(0, len(draws), 128):
        batch = draws[start:start+128].astype(float)
        seen = batch @ total.T
        tp = batch @ true_pos.T
        precision = np.divide(tp, seen, where=seen > 0, out=np.zeros_like(tp))
        denominator = tp[:, -1]
        aps[start:start + len(batch)] = np.divide(
            (precision * (batch @ hits.T)).sum(axis=1), denominator,
            where=denominator > 0, out=np.full(len(batch), np.nan))
    return aps[inverse]


def evaluate(frame, weights):
    step_rows, queue_rows = [], []
    for t, group in frame.groupby("step"):
        known = group[group.label >= 0]
        positives = int(known.label.sum())
        ap = average_precision_score(known.label, known.score) if positives else np.nan
        step_rows.append(dict(step=t, population=len(group), labeled=len(known),
                              unknown=len(group)-len(known), positives=positives,
                              prevalence=positives/len(known), scarce=positives < 10, ap=ap))
        queue = group.sort_values(["score", "txId"], ascending=[False, True])
        for budget in BUDGETS:
            selected = queue.head(int(np.ceil(budget * len(group))))
            counts = selected.label.value_counts()
            queue_rows.append(dict(step=t, budget=budget, selected=len(selected),
                                   hits=int(counts.get(1, 0)), licit=int(counts.get(0, 0)),
                                   unknown=int(counts.get(-1, 0)), positives=positives,
                                   population=len(group)))
    snapshot = pd.DataFrame(step_rows).set_index("step")
    estimates = {}
    for period, (start, end) in PERIODS.items():
        known = frame[frame.step.between(start, end) & frame.label.ge(0)]
        local_weights = np.vstack([np.ones(end-start+1, dtype=np.int16), weights[:,start-35:end-34]])
        pooled = weighted_ap(known.label.to_numpy(), known.score.to_numpy(),
                             known.step.to_numpy()-start, local_weights)
        ap = average_precision_score(known.label, known.score)
        np.testing.assert_allclose(pooled[0], ap, atol=1e-12, rtol=0)
        per_step = snapshot.loc[start:end, "ap"].to_numpy()
        defined = np.isfinite(per_step)
        denominator = local_weights[:, defined].sum(axis=1)
        macro = np.divide(local_weights[:, defined] @ per_step[defined], denominator,
                          where=denominator > 0, out=np.full(len(denominator), np.nan))
        estimates[period] = np.stack([pooled, macro])
    return step_rows, queue_rows, estimates


def bounds(frame):
    frame = frame.copy()
    frame["precision_lower"] = frame.hits / frame.selected
    frame["precision_upper"] = (frame.hits + frame.unknown) / frame.selected
    frame["precision_known"] = frame.hits / (frame.selected - frame.unknown).replace(0, np.nan)
    frame["recall_known"] = frame.hits / frame.positives.replace(0, np.nan)
    return frame


def queue_gain(chosen, frozen, step, label, tx_id):
    """Bound the change in true reviews by cancelling transactions in both queues."""
    rows = []
    for start, end in PERIODS.values():
        scoped = (step >= start) & (step <= end)
        for budget in BUDGETS:
            hits_delta = only_chosen_unknown = only_frozen_unknown = selected = common = 0
            for t in np.unique(step[scoped]):
                rows_t = np.flatnonzero(step == t)
                k = int(np.ceil(budget * len(rows_t)))
                q_a = rows_t[np.lexsort((tx_id[rows_t], -chosen[rows_t]))[:k]]
                q_b = rows_t[np.lexsort((tx_id[rows_t], -frozen[rows_t]))[:k]]
                a = label[np.setdiff1d(q_a, q_b, assume_unique=True)]
                b = label[np.setdiff1d(q_b, q_a, assume_unique=True)]
                hits_delta += int((a == 1).sum()) - int((b == 1).sum())
                only_chosen_unknown += int((a == -1).sum())
                only_frozen_unknown += int((b == -1).sum())
                selected += k
                common += k - len(a)
            rows.append(dict(start=start, end=end, budget=budget, selected=selected, overlap=common,
                             known_hits_delta=hits_delta, unique_chosen_unknown=only_chosen_unknown,
                             unique_frozen_unknown=only_frozen_unknown,
                             precision_gain_lower=(hits_delta-only_frozen_unknown)/selected,
                             precision_gain_upper=(hits_delta+only_chosen_unknown)/selected))
    return rows


def bands(matrix, prefix):
    fields = {}
    for metric, data in zip(("pooled_ap", "mean_snapshot_ap"), matrix):
        name = f"{prefix}{metric}"
        lo, hi = np.nanquantile(data[1:], [.025, .975])
        fields.update({name: data[0], name+"_lower": lo, name+"_upper": hi,
                       name+"_valid_draws": np.isfinite(data[1:]).sum()})
    return fields


def index_predictions(directory):
    files = {}
    for path in sorted(directory.glob("*.csv.gz")):
        match = FILE.fullmatch(path.name)
        if match:
            family, memory, delay, seed = match.groups()
            files[(family, memory, int(delay), int(seed))] = path
    if not files:
        raise ValueError(f"No Phase 4 predictions under {directory}")
    return files


def run(directory, output, draws=2000, block=3, rng_seed=42, expected_keys=None):
    manifest = json.loads((directory/"manifest.json").read_text())
    if set(manifest["seeds"]) != set(SEEDS):
        raise ValueError("Seed set differs from the experiment specification")
    if expected_keys is None:
        expected_keys = [(family, memory, delay) for family in manifest["families"]
                         for memory in manifest["policies"] for delay in manifest["delays"]]
    files = index_predictions(directory)
    policies = sorted({key[:3] for key in files})
    if set(expected_keys) != set(policies):
        raise ValueError(f"Grid mismatch. Missing {set(expected_keys)-set(policies)}, extra {set(policies)-set(expected_keys)}")
    for family, memory, delay in policies:
        for seed in SEEDS:
            for typ in (memory, "frozen"):
                if (family, typ, delay, seed) not in files:
                    raise ValueError(f"Incomplete pairing for {(family, typ, delay, seed)}")
    reference = pd.read_csv(REFERENCE, usecols=IDENTITY).sort_values("txId").reset_index(drop=True)
    weights = paired_draws(draws, block, rng_seed)
    curves, daily, queues, inputs, absolute = {}, [], [], [], []
    cache = {}
    for (family, memory, delay, seed), path in files.items():
        if seed not in SEEDS:
            raise ValueError(f"Unexpected seed {seed}")
        meta = dict(family=family, memory=memory, delay=delay, seed=seed)
        frame = pd.read_csv(path, converters={"score": float}).sort_values("txId").reset_index(drop=True)
        pd.testing.assert_frame_equal(frame[IDENTITY], reference[IDENTITY], check_dtype=False)
        if not frame.score.between(0,1).all():
            raise ValueError(f"Invalid probability in {path}")
        end = 35-delay if memory == "frozen" else frame.step-delay
        start = end-int(memory.split("_")[1])+1 if memory.startswith("recent_") else 1
        if not frame.train_end.eq(end).all() or not frame.train_start.eq(start).all():
            raise ValueError(f"Training interval violates feedback policy in {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        inputs.append(dict(**meta, filename=path.name, sha256=digest))
        score_hash = hashlib.sha256(frame.score.to_numpy().tobytes()).digest()
        if score_hash not in cache:
            cache[score_hash] = evaluate(frame, weights)
        by_step, budget, estimates = cache[score_hash]
        daily.extend(dict(**meta, **row) for row in by_step)
        queues.extend(dict(**meta, **row) for row in budget)
        for period, matrix in estimates.items():
            curves[(family, memory, delay, seed, period)] = matrix
            absolute.append(dict(**meta, period=period,
                                 pooled_ap=matrix[0,0], mean_snapshot_ap=matrix[1,0]))
    paired, summaries = [], []
    for family, memory, delay in policies:
        for period in PERIODS:
            matrices = [curves[family, memory, delay, seed, period] for seed in SEEDS]
            diffs = [m - curves[family, "frozen", delay, seed, period] for seed,m in zip(SEEDS, matrices)]
            meta = dict(family=family, memory=memory, delay=delay, period=period)
            for seed, diff in zip(SEEDS, diffs):
                paired.append(dict(**meta, seed=seed, delta_pooled_ap=diff[0,0],
                                   delta_mean_snapshot_ap=diff[1,0]))
            summaries.append(dict(**meta, seeds=len(SEEDS), **bands(np.mean(matrices,axis=0), ""),
                                  **bands(np.mean(diffs,axis=0), "delta_vs_frozen_")))
    summary = pd.DataFrame(summaries)
    all_queues = pd.DataFrame(queues)
    picks = summary.query("period == '43_49' and memory != 'frozen'").sort_values(
        ["pooled_ap","memory"], ascending=[False,True])
    picks = picks.groupby(["family","delay"], as_index=False).head(1).loc[:,KEY].copy()
    picks["selection"] = "retrospective_late_pooled_ap"
    primary = dict(family="boosting", memory="recent_8", delay=1)
    if tuple(primary[k] for k in KEY) in policies:
        picks = pd.concat([picks, pd.DataFrame([{**primary, "selection":"phase3_prespecified"}])],
                          ignore_index=True)
    comparisons = []
    for row in picks.to_dict("records"):
        selector = (all_queues.family == row["family"]) & (all_queues.delay == row["delay"])
        chosen = all_queues[selector & all_queues.memory.isin([row["memory"],"frozen"])]
        for period, (start,end) in PERIODS.items():
            counts = ["selected","hits","licit","unknown","positives","population"]
            totals = chosen[chosen.step.between(start,end)].groupby(KEY+["seed","budget"])[counts].sum()
            stats = bounds(totals.reset_index())
            stats["period"] = period
            stats["selection"] = row["selection"]
            stats["selected_memory"] = row["memory"]
            comparisons.append(stats)
    gains = []
    for family, memory, delay in picks[KEY].drop_duplicates().itertuples(index=False, name=None):
        for seed in SEEDS:
            def read_scores(memory_name):
                path = files[family, memory_name, delay, seed]
                rows = pd.read_csv(path, usecols=["txId", "score"], converters={"score": float})
                return rows.sort_values("txId").score.to_numpy()
            changes = queue_gain(read_scores(memory), read_scores("frozen"), reference.step.to_numpy(),
                                 reference.label.to_numpy(), reference.txId.to_numpy())
            gains.extend(dict(family=family, memory=memory, delay=delay, seed=seed, **g) for g in changes)
    output.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(gains).to_csv(output/"paired_budget_gains.csv", index=False)
    summary.to_csv(output/"summary.csv", index=False)
    pd.DataFrame(daily).to_csv(output/"per_step.csv", index=False)
    pd.DataFrame(absolute).to_csv(output/"absolute_by_seed.csv", index=False)
    pd.DataFrame(paired).to_csv(output/"paired_by_seed.csv", index=False)
    bounds(all_queues).to_csv(output/"budget_by_step.csv.gz", index=False)
    picks.to_csv(output/"budget_selections.csv", index=False)
    if comparisons:
        comparisons = pd.concat(comparisons, ignore_index=True)
        comparisons.to_csv(output/"budget_by_seed.csv", index=False)
        grouping = ["selection","selected_memory",*KEY,"period","budget"]
        comparisons.groupby(grouping)[["population","selected","hits","licit","unknown","positives",
            "precision_lower","precision_upper","precision_known","recall_known"]].mean().to_csv(output/"budget_summary.csv")
    pd.DataFrame(inputs).to_csv(output/"prediction_manifest.csv", index=False)
    (output/"protocol.json").write_text(json.dumps(dict(
        draws=draws, block_length=block, bootstrap_seed=rng_seed, seeds=SEEDS,
        scarce="fewer than 10 observed illicit labels in a snapshot",
        interval="95% pointwise percentile; shared nonwrapping blocks inside steps 35-42 and 43-49; paired observations and fixed fit seeds. Endpoint inclusion probabilities differ under nonwrapping blocks. Intervals are exploratory and unadjusted for multiple comparisons.",
        reference="Frozen within the same learner family, feedback delay and seed.",
        estimands="Pooled AP ranks known labels across time, whereas mean snapshot AP equally weights steps that have positives. Intervals condition on the fitted seeds; replicates with no positives yield undefined AP.",
        queues="Rank every transaction within each step by descending score, breaking ties by ascending txId; take ceil(budget times population). Lower and upper precision bounds treat all unknown reviews as licit and illicit, respectively.",
        picks="Highest late-window mean pooled AP per family and delay among adaptive policies; descriptive only. The separate primary comparison is recent-8 boosting with one-step delay.",
    ), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PHASE/"predictions")
    parser.add_argument("--output", type=Path, default=PHASE/"tables")
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.input, args.output, args.draws)
