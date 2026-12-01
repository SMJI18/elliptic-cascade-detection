"""Reliability curves and exact bin support for the frozen classifiers."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_calibration(results, names, colors):
    protocol = json.loads((results / "phase3/tables/bootstrap.json").read_text())
    first, last = protocol["regimes"][0][0], protocol["regimes"][-1][-1]
    late = protocol["regimes"][-1][0]
    periods = [("Pooled", first, last), ("Late", late, last)]
    sources = {
        "full": ("phase3/neural", "full"),
        "phase2_logistic": ("phase2", "logistic"),
        "forest": ("phase3/baselines", "forest"),
        "boosting": ("phase3/baselines", "boosting"),
        "evolvegcn": ("phase4/dynamic", "evolvegcn"),
        "roland": ("phase4/dynamic", "roland"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
    fig.subplots_adjust(bottom=.34, left=.09, right=.98, top=.90, wspace=.13)
    rows = []
    for (model, title), color, marker in zip(names.items(), colors, ["o", "s", "^", "D", "v", "x"], strict=True):
        directory, prefix = sources[model]
        scores = pd.concat([
            pd.read_csv(results / directory / f"{prefix}_{seed}.csv.gz",
                        usecols=["txId", "step", "label", "score"])
            for seed in protocol["seeds"]
        ], ignore_index=True)
        known = scores[scores.label >= 0].copy()
        known["bin"] = np.minimum((10 * known.score).astype(int), 9)
        for ax, (period, start, stop) in zip(axes, periods):
            sample = known[known.step.between(start, stop)]
            bins = sample.groupby("bin").agg(
                predictions=("score", "size"), transactions=("txId", "nunique"),
                positive_predictions=("label", "sum"), mean_score=("score", "mean"),
                illicit_fraction=("label", "mean"),
            ).reindex(range(10))
            for field in ("predictions", "transactions", "positive_predictions"):
                bins[field] = bins[field].fillna(0).astype(int)
            assert bins.predictions.sum() == len(sample)
            rows.append(bins.assign(model=model, period=period, start=start, stop=stop,
                                    bin_lower=bins.index / 10, bin_upper=(bins.index + 1) / 10).reset_index())
            ax.plot(bins.mean_score, bins.illicit_fraction, marker=marker, ms=3, lw=1.2,
                    color=color, label=title)

    for ax, (period, start, stop) in zip(axes, periods):
        ax.plot([0, 1], [0, 1], ":", lw=1, color=".35", zorder=0)
        ax.set(title=f"{period} (steps {start} to {stop})", xlabel="Mean predicted probability",
               xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    axes[0].set_ylabel("Observed illicit fraction")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False)
    pd.concat(rows, ignore_index=True).to_csv(results / "phase4/tables/calibration_bins.csv", index=False)
    return fig
