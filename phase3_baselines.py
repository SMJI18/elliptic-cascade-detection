"""Validation adapter for the supplied benchmark estimator definitions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parent/"original"))
from repeated_benchmark import estimators
from protocol import load, SEEDS
from phase3_neural import save_scores


def candidates(seed):
    options={}
    for name,est in estimators(seed):
        alternative={"min_samples_leaf":1} if name=="forest" else {"max_leaf_nodes":15}
        options[name]=[est,clone(est).set_params(**alternative)]
    return options


def run():
    directory=Path("results/phase3/baselines")
    directory.mkdir(parents=True,exist_ok=True)
    graphs,_=load()
    def known(snapshots):
        x,y=[np.concatenate([g[k] for g in snapshots]) for k in ("raw","y")]
        return x[y>=0],y[y>=0]
    x,y=known(graphs[:29])
    v,l=known(graphs[29:34])
    rows=[]
    for seed in SEEDS:
        for name,options in candidates(seed).items():
            aps=[]
            for idx,est in enumerate(options):
                est.fit(x,y)
                ap=average_precision_score(l,est.predict_proba(v)[:,1])
                aps.append(ap)
                rows.append(dict(model=name,seed=seed,index=idx,validation_ap=ap))
            winner=options[int(np.argmax(aps))]
            save_scores(directory,name,seed,graphs,[winner.predict_proba(g["raw"])[:,1] for g in graphs[34:]])
    pd.DataFrame(rows).to_csv(directory/"selection.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
