"""Exploratory temporal replay on the separate ULB card transaction release."""
import hashlib
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits


def run():
    with zipfile.ZipFile(os.environ["ULB_ZIP"]) as z:
        data = z.read("creditcard.csv")
    digest = hashlib.sha256(data).hexdigest()
    if digest != "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89":
        raise ValueError("Unrecognized ULB card CSV")
    df = pd.read_csv(io.BytesIO(data))
    hours = df.Time.to_numpy().astype(int) // 3600
    labels = df.Class.to_numpy()
    x = df.drop(columns=["Class", "Time"]).to_numpy(dtype=np.float32)
    directory = Path("results/phase4/external")
    directory.mkdir(exist_ok=True, parents=True)
    metrics, predictions = [], []
    for delay in (1,4):
        for policy in ("frozen","recent_8"):
            for hour in range(24, hours.max()+1):
                end = (24 if policy=="frozen" else hour) - delay
                start = 0 if policy=="frozen" else end-7
                train = (hours >= start) & (hours <= end)
                test = hours == hour
                assert hours[train].max() <= hour-delay
                if policy != "frozen" or hour == 24:
                    clf=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=31,
                            early_stopping=False,random_state=42)
                    clf.fit(x[train],labels[train])
                scores = clf.predict_proba(x[test])[:,1]
                predictions.append(pd.DataFrame(dict(row=np.flatnonzero(test),hour=hour,
                        label=labels[test],score=scores,policy=policy,delay=delay,train_end=end)))
    records = pd.concat(predictions,ignore_index=True)
    for (delay,policy),g in records.groupby(["delay","policy"]):
        daily = [average_precision_score(k.label,k.score) for _,k in g.groupby("hour") if k.label.any()]
        metrics.append(dict(delay=delay,policy=policy,ap=average_precision_score(g.label,g.score),
                        mean_hour_ap=np.mean(daily),defined_hours=len(daily),rows=len(g),positives=g.label.sum()))
    records.to_csv(directory/"predictions.csv.gz", index=False)
    result = pd.DataFrame(metrics)
    result.to_csv(directory/"metrics.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
