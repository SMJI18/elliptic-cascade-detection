"""Evaluate fixed review budgets over every transaction arriving in a snapshot."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def summarize_queue(queue, known_illicit, budget):
    illicit = queue.label.eq("1").sum()
    licit = queue.label.eq("2").sum()
    unknown = queue.label.eq("unknown").sum()
    assert illicit + licit + unknown == len(queue)
    return dict(budget=budget, selected=len(queue), illicit=illicit, licit=licit,
                unknown=unknown, known_illicit_total=known_illicit,
                precision_lower=illicit / len(queue),
                precision_upper=(illicit + unknown) / len(queue))


def run():
    output = Path("results/review_policy")
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv("data/elliptic_txs_features.csv", header=None,
                        usecols=range(95)).set_index(0)
    step = frame.pop(1)
    classes = pd.read_csv("data/elliptic_txs_classes.csv", dtype={"class": str})
    labels = classes.set_index("txId")["class"].loc[frame.index]
    known = labels.isin(["1", "2"])
    train = (step <= 34) & known
    test = step > 34
    model = RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                   random_state=42, n_jobs=2)
    model.fit(frame.loc[train], labels.loc[train].eq("1"))
    ranked = pd.DataFrame(dict(txId=frame.index[test], step=step[test].values,
                               label=labels[test].values,
                               score=model.predict_proba(frame.loc[test])[:, 1]))
    ranked = ranked.sort_values(["step", "score", "txId"], ascending=[True, False, True])
    rows = []
    for t, group in ranked.groupby("step"):
        for budget in [0.005, 0.01, 0.02, 0.05]:
            queue = group.head(int(np.ceil(budget * len(group))))
            rows.append(dict(step=t, population=len(group),
                             **summarize_queue(queue, group.label.eq("1").sum(), budget)))
    ranked.to_csv(output / "ranked_transactions.csv.gz", index=False)
    report = pd.DataFrame(rows)
    report.to_csv(output / "by_snapshot.csv", index=False)
    totals = report.groupby("budget")[["population", "selected", "illicit", "licit",
                                        "unknown", "known_illicit_total"]].sum()
    totals["precision_lower"] = totals.illicit / totals.selected
    totals["precision_upper"] = (totals.illicit + totals.unknown) / totals.selected
    totals["known_illicit_recall"] = totals.illicit / totals.known_illicit_total
    totals.to_csv(output / "summary.csv")
    print(totals.to_string())


if __name__ == "__main__":
    run()
