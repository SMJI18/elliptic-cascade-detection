"""Check the forest contrast by explicitly repeating snapshots and reranking with sklearn."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1] / "results/phase3"
LEFT = "forest_true"
RIGHT = "forest_shuffle_snapshot_degree"


def main():
    protocol = json.loads((ROOT / "tables/bootstrap.json").read_text())
    rng = np.random.default_rng(protocol["random_seed"])
    size = protocol["block_length"]
    draws = []
    for first, last in protocol["regimes"]:
        steps = last - first + 1
        starts = rng.integers(first, last - size + 2,
                              (protocol["draws"], int(np.ceil(steps / size))))
        blocks = (starts[:, :, None] + np.arange(size)).reshape(len(starts), -1)
        draws.append(blocks[:, :steps])
    resampled_steps = np.concatenate(draws, axis=1)
    seed_differences = []
    for seed in protocol["seeds"]:
        def read(model):
            data = pd.read_csv(ROOT / f"controls/{model}_{seed}.csv.gz", converters={"score": float})
            return data.query("label >= 0").set_index(["step", "txId", "label"]).sort_index()
        left, right = read(LEFT), read(RIGHT)
        pd.testing.assert_index_equal(left.index, right.index)
        labels = left.index.get_level_values("label").to_numpy()
        steps = left.index.get_level_values("step").to_numpy()
        index = {t: np.flatnonzero(steps == t) for t in np.unique(steps)}
        a, b = left.score.to_numpy(), right.score.to_numpy()
        def difference(rows):
            return average_precision_score(labels[rows], a[rows]) - average_precision_score(labels[rows], b[rows])
        deltas = [difference(np.arange(len(steps)))]
        for draw in resampled_steps:
            deltas.append(difference(np.concatenate([index[t] for t in draw])))
        seed_differences.append(deltas)
    means = np.mean(seed_differences, axis=0)
    checked = np.r_[means[0], np.quantile(means[1:], [.025, .975])]
    saved = pd.read_csv(ROOT / "tables/paired_intervals.csv")
    row = saved.query("left == @LEFT and right == @RIGHT and period == 'all'").iloc[0]
    np.testing.assert_allclose(checked, row[["delta_pooled_ap","pooled_lower","pooled_upper"]].to_numpy(float),
                               rtol=0, atol=1e-12)
    print("Observed, lower, upper", checked)


if __name__ == "__main__":
    main()
