"""Delayed-feedback replay based on original/feedback_delay.py and the verified Phase 2 graph loader."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from model import MCNGODE, history_for
from protocol import SEEDS, load
from train_phase2 import net_scores

OUT = Path("results/phase3/adapt")


def targets(cutoff, memory):
    """Label availability is hypothetical. At deployment labels through step 34 are available."""
    policies = {}
    if memory == "expanding" and cutoff == 34:
        policies["frozen"] = list(range(35, 50))
    for delay in (1, 4):
        times = [time for time in range(35, 50) if max(34, time - delay) == cutoff]
        if times:
            policies[f"{memory}_delay_{delay}"] = times
    return policies


def rows(graphs, start, end):
    group = graphs[start - 1:end]
    x = np.concatenate([g["raw"] for g in group])
    y = np.concatenate([g["y"].numpy() for g in group])
    return x[y >= 0], y[y >= 0]


def collect(graphs, buffers, policies, probabilities, cutoff):
    for policy, times in policies.items():
        for step in times:
            if cutoff >= step:
                raise ValueError("Label cutoff reaches prediction step")
            g = graphs[step - 1]
            buffers.setdefault(policy, []).append(pd.DataFrame({
                "step": step, "txId": g["ids"], "label": g["y"].numpy(),
                "score": probabilities[step], "train_end": cutoff,
            }))


def save(buffers, name, seed, graphs):
    for policy, batches in buffers.items():
        scores = pd.concat(batches, ignore_index=True).sort_values(["step", "txId"])
        if len(scores) != sum(len(g["ids"]) for g in graphs[34:]) or scores.txId.duplicated().any():
            raise ValueError("Incomplete prediction coverage")
        if not np.isfinite(scores.score).all() or not scores.score.between(0, 1).all():
            raise ValueError("Invalid score")
        path = OUT / f"{name}_{policy}_{seed}.csv.gz"
        temp = path.with_suffix(".tmp")
        scores.to_csv(temp, index=False, compression="gzip")
        os.replace(temp, path)


def neural(seed):
    torch.manual_seed(seed)
    model = MCNGODE()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    return model, opt


def update(model, opt, graphs, start, end, epochs):
    model.train()
    for _ in range(epochs):
        for i in range(start - 1, end):
            g = graphs[i]
            logits, cascade = model(g["x"], g["edge"], g["macro"], history_for(graphs, i))
            mask = g["y"] >= 0
            y = g["y"][mask].float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], y)
            proxy = (y.mean() > 0.35).float()
            loss += 0.1 * torch.nn.functional.binary_cross_entropy_with_logits(cascade, proxy)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
    model.eval()


def run_neural(graphs, seed):
    choices = pd.read_csv("results/phase2/selection.csv")
    epochs = int(choices.loc[(choices.model == "mcngode") & (choices.seed == seed), "choice"].item())
    # Expanding history uses a matched frozen base, then one incremental pass over each new step.
    expanding, optimizer = neural(seed)
    update(expanding, optimizer, graphs, 1, 34, epochs)
    buffers = {}
    for cutoff in range(34, 49):
        if cutoff > 34:
            update(expanding, optimizer, graphs, cutoff, cutoff, 1)
        for memory in ("expanding", "recent_8"):
            policies = targets(cutoff, memory)
            if memory == "recent_8":
                model, opt = neural(seed)
                update(model, opt, graphs, cutoff - 7, cutoff, epochs)
            else:
                model = expanding
            times = sorted(set().union(*policies.values()))
            p = net_scores(model, graphs, [t - 1 for t in times])
            collect(graphs, buffers, policies, dict(zip(times, p)), cutoff)
    save(buffers, "neural", seed, graphs)


def run_hybrid(graphs, seed):
    # Fixed epoch budget avoids exposing the encoder to labels from the stacking period.
    model, opt = neural(seed)
    update(model, opt, graphs, 1, 29, 5)
    embeddings = []
    def capture(module, inputs):
        embeddings.append(inputs[0].detach().numpy().copy())
    handle = model.classifier.register_forward_pre_hook(capture)
    try:
        net_scores(model, graphs, range(29, 49))
    finally:
        handle.remove()
    variants = {"embedding": [np.column_stack((g["x"].numpy(), h))
                              for g, h in zip(graphs[29:], embeddings)],
                "local_control": [g["x"].numpy() for g in graphs[29:]]}
    labels = np.concatenate([g["y"] for g in graphs[29:34]])
    for memory, x in variants.items():
        # Same fixed hyperparameters, seed and training rows across the pair.
        forest = RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                        random_state=seed, n_jobs=2)
        mask = labels >= 0
        forest.fit(np.concatenate(x[:5])[mask], labels[mask])
        times = list(range(35, 50))
        p = {t: forest.predict_proba(x[t - 30])[:, 1] for t in times}
        buffers = {}
        collect(graphs, buffers, {memory: times}, p, 34)
        save(buffers, "hybrid", seed, graphs)


def prefix_scaled(graphs, cutoff):
    # Every neural prefix has its own feature and context statistics.
    local = StandardScaler().fit(np.concatenate([g["raw"] for g in graphs[:cutoff]]))
    context = StandardScaler().fit(np.stack([g["context"] for g in graphs[:cutoff]]))
    return [dict(g, x=torch.from_numpy(local.transform(g["raw"]).astype("float32")),
                 macro=torch.from_numpy(context.transform(g["context"][None]).ravel().astype("float32")))
            for g in graphs]


def run_stack(graphs, seed):
    from phase3_baselines import candidates
    by_step = {}
    for cutoff, last in ((9, 19), (19, 29), (29, 49)):
        scaled = prefix_scaled(graphs, cutoff)
        net, opt = neural(seed)
        update(net, opt, scaled, 1, cutoff, 5)
        p = net_scores(net, scaled, range(cutoff, last))
        by_step.update(zip(range(cutoff + 1, last + 1), p))
    selections = []
    for feature_type in ("score", "score_local_control"):
        def matrix(t):
            x = graphs[t - 1]["raw"]
            return np.column_stack((x, by_step[t])) if feature_type == "score" else x
        def slice_rows(start, end):
            x = np.concatenate([matrix(t) for t in range(start, end + 1)])
            y = np.concatenate([g["y"] for g in graphs[start - 1:end]])
            return x[y >= 0], y[y >= 0]
        x, y = slice_rows(10, 29)
        v, l = slice_rows(30, 34)
        alternatives = candidates(seed)["forest"]
        validation = [average_precision_score(l, rf.fit(x, y).predict_proba(v)[:, 1])
                      for rf in alternatives]
        best = int(np.argmax(validation))
        selections.append(dict(model=feature_type, seed=seed, choice=best, validation_ap=validation[best]))
        rf = alternatives[best]
        times = list(range(35, 50))
        buffers = {}
        p = {t: rf.predict_proba(matrix(t))[:, 1] for t in times}
        collect(graphs, buffers, {feature_type: times}, p, 29)
        save(buffers, "hybrid", seed, graphs)
    pd.DataFrame(selections).to_csv(OUT / f"hybrid_selection_{seed}.csv", index=False)


def run_trees(graphs, seed):
    from phase3_baselines import candidates
    x, y = rows(graphs, 1, 29)
    v, l = rows(graphs, 30, 34)
    selected = {}
    selection = []
    for name, alternatives in candidates(seed).items():
        if name not in ("forest", "boosting"):
            continue
        validation = [average_precision_score(l, model.fit(x, y).predict_proba(v)[:, 1])
                      for model in alternatives]
        choice = int(np.argmax(validation))
        selected[name] = alternatives[choice]
        selection.append((name, seed, choice, validation[choice]))
    if set(selected) != {"forest", "boosting"}:
        raise ValueError("Missing original tree candidates")
    pd.DataFrame(selection, columns=["model", "seed", "choice", "validation_ap"]).to_csv(
        OUT / f"tree_selection_{seed}.csv", index=False)
    for name, model in selected.items():
        buffers = {}
        for cutoff in range(34, 49):
            for memory in ("expanding", "recent_8"):
                start = 1 if memory == "expanding" else cutoff - 7
                x, y = rows(graphs, start, cutoff)
                model.fit(x, y)
                policies = targets(cutoff, memory)
                times = sorted(set().union(*policies.values()))
                p = {t: model.predict_proba(graphs[t - 1]["raw"])[:, 1] for t in times}
                collect(graphs, buffers, policies, p, cutoff)
        save(buffers, name, seed, graphs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["neural", "trees", "hybrid", "stack"], required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    graphs, _ = load()
    with threadpool_limits(1):
        for seed in SEEDS:
            {"neural": run_neural, "hybrid": run_hybrid, "trees": run_trees, "stack": run_stack}[args.family](graphs, seed)
            print("Completed", args.family, seed, flush=True)
