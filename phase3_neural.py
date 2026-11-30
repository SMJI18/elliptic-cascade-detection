"""Matched validation search and component experiments."""
import copy
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from protocol import load, SEEDS
from model import MCNGODE, history_for


@torch.no_grad()
def predict(model,graphs,indices):
    result=[]
    for i in indices:
        g=graphs[i]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1000+i)
            paths=8 if model.variant=="stochastic" else 1
            scores=[model(g["x"],g["edge"],g["macro"],history_for(graphs,i))[0].sigmoid()
                    for _ in range(paths)]
        result.append(torch.stack(scores).mean(0).numpy())
    return result


def fit(graphs,seed,width,variant="full"):
    torch.manual_seed(seed)
    model=MCNGODE(width,variant)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.003)
    labels=np.concatenate([g["y"] for g in graphs[29:34]])
    best=-1
    for epoch in range(1,11):
        model.train()
        for i,g in enumerate(graphs[:29]):
            scores,cascade=model(g["x"],g["edge"],g["macro"],history_for(graphs,i))
            known=g["y"]>=0
            y=g["y"][known].float()
            loss=torch.nn.functional.binary_cross_entropy_with_logits(scores[known],y)
            loss+=0.1*torch.nn.functional.binary_cross_entropy_with_logits(cascade,(y.mean()>0.35).float())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            optimizer.step()
        model.eval()
        p=np.concatenate(predict(model,graphs,range(29,34)))
        ap=average_precision_score(labels[labels>=0],p[labels>=0])
        if ap>best:
            best,chosen,state=ap,epoch,copy.deepcopy(model.state_dict())
        elif epoch-chosen>=3:
            break
    model.load_state_dict(state)
    return model,chosen,best


def save_scores(directory,name,seed,graphs,scores):
    frames=[pd.DataFrame(dict(step=i,txId=g["ids"],label=g["y"].numpy(),score=p))
            for i,(g,p) in enumerate(zip(graphs[34:],scores),35)]
    pd.concat(frames).to_csv(directory/f"{name}_{seed}.csv.gz",index=False)


def run(variants):
    torch.set_num_threads(1)
    graphs,_=load()
    directory=Path("results/phase3/neural")
    directory.mkdir(parents=True,exist_ok=True)
    for variant in variants:
        rows=[]
        for seed in SEEDS:
            inputs=graphs
            if variant=="shuffled_macro":
                rng=np.random.default_rng(seed)
                # Shuffle training covariates, draw evaluation placebo covariates from training only.
                donors=np.r_[rng.permutation(29),rng.choice(29,20,replace=True)]
                inputs=[dict(g,macro=graphs[j]["macro"]) for g,j in zip(graphs,donors)]
            candidates=[]
            for width in (16,32):
                net,epoch,ap=fit(inputs,seed,width,variant)
                rows.append(dict(seed=seed,width=width,epoch=epoch,validation_ap=ap))
                candidates.append((ap,net))
            net=max(candidates,key=lambda item:item[0])[1]
            save_scores(directory,variant,seed,inputs,predict(net,inputs,range(34,49)))
            print(variant,seed,flush=True)
        pd.DataFrame(rows).to_csv(directory/f"selection_{variant}.csv",index=False)


if __name__=="__main__":
    run(sys.argv[1:] or ["full","no_macro","no_hawkes","recurrent","stochastic","euler","no_attention","shuffled_macro"])
