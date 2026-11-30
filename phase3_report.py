"""Rebuild the paired comparisons and whole-population review tables."""
from phase3_stats import run, DIRECTORIES, PHASE3
from phase3_review import run as review

contrasts = [("full", comparator) for comparator in (
    "phase2_mcngode","phase2_forest","phase2_boosting","phase2_logistic","forest","boosting",
    "no_macro","no_hawkes","recurrent","no_attention","stochastic","euler","shuffled_macro",
    "neural_shuffle_snapshot","neural_shuffle_snapshot_degree","neural_no_graph")]
contrasts += [("stochastic","euler"),("shuffled_macro","no_macro")]
contrasts += [("forest_true", comparator) for comparator in (
    "forest","forest_shuffle_snapshot","forest_shuffle_snapshot_degree")]
for family in ("forest","boosting","neural"):
    for delay in (1,4):
        for memory in ("recent_8","expanding"):
            contrasts.append((f"{family}_{memory}_delay_{delay}",f"{family}_frozen"))
        contrasts.append((f"{family}_recent_8_delay_{delay}",f"{family}_expanding_delay_{delay}"))
    for memory in ("recent_8","expanding"):
        contrasts.append((f"{family}_{memory}_delay_1",f"{family}_{memory}_delay_4"))
contrasts += [("hybrid_score","hybrid_score_local_control"),("hybrid_score","forest"),
              ("hybrid_embedding","hybrid_local_control")]

if __name__ == "__main__":
    run(contrasts,DIRECTORIES,PHASE3/"tables")
    review()
    import pandas as pd
    daily = pd.read_csv(PHASE3/"tables/per_step.csv")
    counts = daily.groupby("step")[["population","labeled","positives","prevalence"]].first()
    scores = daily.groupby(["step","model"]).ap.mean().unstack()
    counts.join(scores).to_csv(PHASE3/"tables/per_step_mean_ap.csv")
