"""Use the original whole-population queue and unresolved-label bounds."""
from pathlib import Path
import numpy as np
import pandas as pd

from original.review_policy import summarize_queue
from protocol import SEEDS


def run():
    root = Path("results/phase3")
    rows = []
    for family, model in (("neural","full"),("baselines","forest"),("baselines","boosting")):
        for seed in SEEDS:
            frame = pd.read_csv(root/family/f"{model}_{seed}.csv.gz")
            frame["label"] = frame.label.map({1:"1",0:"2",-1:"unknown"})
            for step, group in frame.groupby("step"):
                ranked=group.sort_values(["score","txId"],ascending=[False,True])
                for budget in (0.005,0.01,0.02,0.05):
                    reviewed=ranked.head(int(np.ceil(budget*len(group))))
                    rows.append(dict(model=model,seed=seed,step=step,
                                     **summarize_queue(reviewed,group.label.eq("1").sum(),budget)))
    directory=root/"tables"
    directory.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(directory/"review_budgets.csv",index=False)


if __name__=="__main__":
    run()
