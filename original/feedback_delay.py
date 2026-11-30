"""Replay a local random forest under explicit hypothetical label-availability delays."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from research import summarize


def run():
    output = Path("results/feedback")
    output.mkdir(exist_ok=True, parents=True)
    features = pd.read_csv("data/elliptic_txs_features.csv", header=None,
                           usecols=range(95)).set_index(0)
    step = features.pop(1)
    labels = pd.read_csv("data/elliptic_txs_classes.csv", dtype={"class": str})
    label = labels.set_index("txId")["class"].loc[features.index]
    known = label.isin(["1", "2"])
    blocks = []
    # Historical labels through 34 are available at deployment for every scenario.
    for cutoff in range(34, 49):
        train = known & (step <= cutoff)
        for memory in ["expanding", "recent_8"]:
            fit_rows = train if memory == "expanding" else train & (step > cutoff - 8)
            model = RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                           random_state=42, n_jobs=2)
            model.fit(features.loc[fit_rows], label.loc[fit_rows].eq("1"))
            for delay in ([None, 1, 4] if memory == "expanding" else [1, 4]):
                times = [t for t in range(35, 50)
                         if (34 if delay is None else max(34, t - delay)) == cutoff]
                if not times:
                    continue
                test = known & step.isin(times)
                assert cutoff < step[test].min()
                blocks.append(pd.DataFrame(dict(txId=features.index[test], step=step[test].values,
                                                illicit=label[test].eq("1").values,
                                                score=model.predict_proba(features.loc[test])[:, 1],
                                                policy="frozen" if delay is None else f"{memory}_delay_{delay}",
                                                train_end=cutoff)))
    scores = pd.concat(blocks, ignore_index=True)
    scores.to_csv(output / "scores.csv.gz", index=False)
    rows = []
    for policy, group in scores.groupby("policy"):
        for start, end in [(35, 42), (43, 49), (35, 49)]:
            subset = group[group.step.between(start, end)]
            rows.append(dict(policy=policy, start=start, end=end,
                             **summarize(subset.illicit, subset.score)))
    report = pd.DataFrame(rows)
    report.to_csv(output / "metrics.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    run()
