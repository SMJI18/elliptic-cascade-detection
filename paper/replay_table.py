"""Render the fixed and validation-selected policy comparisons on the same late snapshots."""
import pandas as pd


def render_feedback(fixed_late, results, table):
    tuned = pd.read_csv(results / "replay_tuning/summary.csv")
    rows = []
    for label, family, data in [("Forest (fixed)", "forest", fixed_late),
                                ("Boosting (fixed)", "boosting", fixed_late),
                                ("Boosting (tuned)", "boosting", tuned),
                                ("MC-NGODE (tuned)", "neural", tuned)]:
        for delay in (1, 4, 8):
            per_delay = data[(data.family == family) & (data.delay == delay)].set_index("memory")
            frozen, recent = per_delay.loc["frozen"], per_delay.loc["recent_8"]
            rows.append([label, delay, f"{frozen.pooled_ap:.3f}", f"{recent.pooled_ap:.3f}",
                         f"[{recent.delta_vs_frozen_pooled_ap_lower:+.3f}, {recent.delta_vs_frozen_pooled_ap_upper:+.3f}]",
                         f"{recent.mean_snapshot_ap:.3f}"])
    table("feedback", "Uniform-delay replay in the late period. Recent fits use eight released snapshots. "
          "Fixed rows use a single configuration. Tuned rows compare two configurations per learner, "
          "seed and delay on the validation block. Intervals describe paired changes in pooled AP.",
          ["Learner", "Delay", "Frozen AP", "Recent AP", "Gain interval", "Recent snapshot AP"], rows)
