"""Post hoc check of EvolveGCN's local feature skip on the Weber split."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from phase4_dynamic import EvolveGCN, prepare, predict
from phase4_weber import OUT, train_epoch
from phase3_adapt import prefix_scaled
from phase3_neural import save_scores
from protocol import load


class LocalSkip(EvolveGCN):
    def __init__(self, width):
        super().__init__(width)
        self.head = nn.Identity()
        self.readout = nn.Linear(93 + width, 1)

    def forward(self, sequence):
        nodes = sequence[-1]["x"]
        embeddings = super().forward(sequence).reshape(len(nodes), -1)
        return self.readout(torch.cat([nodes, embeddings], dim=1)).flatten()


def run():
    graphs=prepare(prefix_scaled(load()[0], 34))
    rows=pd.read_csv(OUT/"metrics_evolvegcn.csv").query("rule=='half'")
    for fit in rows.itertuples():
        torch.manual_seed(fit.seed)
        model=LocalSkip(fit.width)
        opt=torch.optim.AdamW(model.parameters(), lr=.003)
        for _ in range(fit.epochs):
            train_epoch(model, opt, graphs, 34)
        scores=predict(model, graphs, range(34,49))
        save_scores(OUT, "evolvegcn_skip", fit.seed, graphs, scores)
    scores=[]
    for fit in rows.itertuples():
        df=pd.read_csv(OUT/f"evolvegcn_skip_{fit.seed}.csv.gz").query("label>=0")
        scores.append(dict(seed=fit.seed, width=fit.width, epochs=fit.epochs,
                           ap=average_precision_score(df.label,df.score), matched_ap=fit.ap))
    pd.DataFrame(scores).to_csv(OUT/"skip.csv", index=False)


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
