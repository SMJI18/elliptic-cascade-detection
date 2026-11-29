"""Rebuild Phase 2 evaluation from full-population predictions."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_fscore_support,
                             brier_score_loss)
from protocol import SEEDS

OUT = Path("results/phase2")
MODELS = ("mcngode","forest","boosting","logistic")


def summarize(frame):
    known = frame[frame.label >= 0]
    y, p = known.label, known.score
    predicted = p >= 0.5
    precision, recall, f1, _ = precision_recall_fscore_support(y,predicted,average="binary",zero_division=0)
    bins = np.minimum((p*10).astype(int),9)
    gaps = (p-y).groupby(bins).sum().abs().sum()/len(p)
    detected = int((predicted & (y==1)).sum())
    return dict(ap=average_precision_score(y,p),auc=roc_auc_score(y,p),precision=precision,
                recall=recall,f1=f1,brier=brier_score_loss(y,p),ece=gaps,
                detection_rate=recall,detected=detected,censored=int(y.sum())-detected,
                observed_delay_steps=0 if detected else np.nan)


def run():
    metrics, queues, daily, reliability, followup = [], [], [], [], []
    reference=None
    for model,seed in itertools.product(MODELS,SEEDS):
        frame=pd.read_csv(OUT/f"{model}_{seed}.csv.gz").sort_values("txId")
        identity=frame[["step","txId","label"]].reset_index(drop=True)
        if reference is None:
            reference=identity
        pd.testing.assert_frame_equal(identity,reference)
        assert frame.txId.is_unique and set(frame.step)==set(range(35,50))
        assert frame.score.between(0,1).all()
        illicit = frame.loc[frame.label.eq(1), ["txId","step","score"]].copy()
        illicit["event_observed"] = illicit.score.ge(0.5)
        illicit["followup_steps"] = 0
        illicit["detection_delay_steps"] = np.where(illicit.event_observed, 0, np.nan)
        followup.append(illicit.assign(model=model, seed=seed))
        known = frame.loc[frame.label >= 0].copy()
        known["bin"] = np.minimum((known.score*10).astype(int), 9)
        curve = known.groupby("bin").agg(count=("label","size"), mean_probability=("score","mean"),
                                         observed_fraction=("label","mean")).reset_index()
        reliability.append(curve.assign(model=model, seed=seed))
        for period, mask in [("all",frame.step>=35),("35_42",frame.step<43),("43_49",frame.step>=43)]:
            metrics.append(dict(model=model,seed=seed,period=period,**summarize(frame[mask])))
        for t,g in frame.groupby("step"):
            daily.append(dict(model=model,seed=seed,step=t,**summarize(g)))
            ranked=g.sort_values(["score","txId"],ascending=[False,True])
            for budget in (0.005,0.01,0.02,0.05):
                queue=ranked.head(int(np.ceil(len(g)*budget)))
                queues.append(dict(model=model,seed=seed,step=t,budget=budget,selected=len(queue),
                                   hits=(queue.label==1).sum(),unknown=(queue.label==-1).sum(),
                                   positives=(g.label==1).sum()))
    pd.concat(reliability).to_csv(OUT/"reliability.csv", index=False)
    pd.concat(followup).to_csv(OUT/"illicit_followup.csv.gz", index=False)
    metrics=pd.DataFrame(metrics)
    metrics.to_csv(OUT/"metrics.csv",index=False)
    metrics.groupby(["model","period"]).agg({k:["mean","std"] for k in metrics.columns[3:]}).to_csv(OUT/"summary.csv")
    daily=pd.DataFrame(daily)
    daily.to_csv(OUT/"per_step.csv",index=False)
    budgets=pd.DataFrame(queues)
    for groups,name in [(["model","seed","step","budget"],"budget_by_step"),(["model","seed","budget"],"budgets")]:
        b=budgets.groupby(groups)[["selected","hits","unknown","positives"]].sum()
        b["precision_lower"]=b.hits/b.selected
        b["precision_upper"]=(b.hits+b.unknown)/b.selected
        b["precision_known"]=b.hits/(b.selected-b.unknown).replace(0,np.nan)
        b["recall_known"]=b.hits/b.positives
        b.to_csv(OUT/f"{name}.csv")
    b.groupby(["model","budget"])[["precision_lower","precision_upper","precision_known","recall_known"]].agg(["mean","std"]).to_csv(OUT/"budget_summary.csv")
    paired=metrics.pivot(index=["seed","period"],columns="model",values="ap")
    paired.rsub(paired.mcngode,axis=0).drop(columns="mcngode").to_csv(OUT/"paired_pooled_ap.csv")
    # Inference target is equal-weight snapshot AP averaged over the matched seeds.
    ap=daily.groupby(["step","model"]).ap.mean().unstack()
    delta=ap.drop(columns="mcngode").rsub(ap.mcngode,axis=0)
    rng=np.random.default_rng(42)
    draws=[]
    for _ in range(2000):
        steps=[]
        for start,length in [(35,8),(43,7)]:
            starts=rng.integers(start,start+length-2,size=(length+2)//3)
            steps.extend((starts[:,None]+np.arange(3)).ravel()[:length])
        draws.append(delta.loc[steps].mean())
    ci=pd.DataFrame(draws).quantile([0.025,0.975]).T
    ci["mean_delta"]=delta.mean()
    ci.to_csv(OUT/"paired_snapshot_ap.csv")


if __name__=="__main__":
    run()
