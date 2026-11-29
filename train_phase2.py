"""Select checkpoints on validation and export the locked final-window predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

from model import MCNGODE, history_for
from protocol import load, SEEDS

OUT = Path("results/phase2")


def record(graphs, probabilities, name, seed):
    pieces = [pd.DataFrame(dict(step=t, txId=g["ids"], label=g["y"].numpy(), score=p))
              for t, (g,p) in enumerate(zip(graphs[34:], probabilities), 35)]
    pd.concat(pieces).to_csv(OUT / f"{name}_{seed}.csv.gz", index=False)


def net_scores(model, graphs, indices):
    with torch.no_grad():
        return [model(graphs[i]["x"], graphs[i]["edge"], graphs[i]["macro"],
                      history_for(graphs, i))[0].sigmoid().numpy() for i in indices]


def train(graphs, seed):
    torch.manual_seed(seed)
    model = MCNGODE()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    path = OUT / f"model_{seed}.pt"
    labels = np.concatenate([g["y"] for g in graphs[29:34]])
    best = -1
    for epoch in range(10):
        model.train()
        for i,g in enumerate(graphs[:29]):
            logits, cascade = model(g["x"], g["edge"], g["macro"], history_for(graphs,i))
            y = g["y"][g["y"] >= 0].float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[g["y"] >= 0], y)
            proxy = (y.mean() > 0.35).float()
            loss += 0.1 * torch.nn.functional.binary_cross_entropy_with_logits(cascade, proxy)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        model.eval()
        p = np.concatenate(net_scores(model, graphs, range(29,34)))
        ap = average_precision_score(labels[labels >= 0], p[labels >= 0])
        if ap > best:
            best, selected = ap, epoch
            torch.save(model.state_dict(), path)
        elif epoch-selected >= 3:
            break
    model.load_state_dict(torch.load(path, weights_only=True))
    record(graphs, net_scores(model, graphs, range(34,49)), "mcngode", seed)
    return selected + 1, best


def run():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    graphs, stats = load()
    np.savez(OUT / "scaler.npz", **stats)
    x,y = [np.concatenate([g[k] for g in graphs[:29]]) for k in ("x","y")]
    v,l = [np.concatenate([g[k] for g in graphs[29:34]]) for k in ("x","y")]
    selections = []
    for seed in SEEDS:
        epoch, ap = train(graphs,seed)
        selections.append(("mcngode",seed,epoch,ap))
        for name, candidates in [
            ("forest", [RandomForestClassifier(n_estimators=100,min_samples_leaf=k,random_state=seed,n_jobs=2) for k in (1,3)]),
            ("boosting", [HistGradientBoostingClassifier(max_iter=120,max_depth=k,learning_rate=0.08,early_stopping=False,random_state=seed) for k in (3,6)]),
            ("logistic", [LogisticRegression(C=c,random_state=seed,max_iter=1000) for c in (0.1,1)])]:
            for estimator in candidates:
                estimator.fit(x[y>=0], y[y>=0])
            aps = [average_precision_score(l[l>=0],e.predict_proba(v[l>=0])[:,1]) for e in candidates]
            chosen = int(np.argmax(aps))
            selections.append((name,seed,chosen,aps[chosen]))
            record(graphs, [candidates[chosen].predict_proba(g["x"])[:,1] for g in graphs[34:]],name,seed)
        print("Completed seed",seed,flush=True)
    pd.DataFrame(selections,columns=["model","seed","choice","validation_ap"]).to_csv(OUT/"selection.csv",index=False)


if __name__ == "__main__":
    run()
