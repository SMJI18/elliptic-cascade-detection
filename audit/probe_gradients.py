import ast, csv, io, json, zipfile, sys
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv
from torchdiffeq import odeint_adjoint
torch.manual_seed(42)
torch.set_num_threads(1)
with zipfile.ZipFile(sys.argv[2]) as z:
    def stream(name):
        return z.open(next(k for k in z.namelist() if k.endswith('/'+name) or k==name))
    labs=dict(list(csv.reader(io.TextIOWrapper(stream('elliptic_txs_classes.csv'))))[1:])
    assert Counter(labs.values())=={'1':4545,'2':42019,'unknown':157205}
    rows={}; count=0
    for line in stream('elliptic_txs_features.csv'):
        assert line.count(b',')==166
        count+=1
        tid,step,rest=line.split(b',',2)
        if step==b'1' and len(rows)<500:rows[tid.decode()]=list(map(float,rest.split(b',')))
    assert count==203769
    ids={k:i for i,k in enumerate(rows)}
    edges=[(ids[a],ids[b]) for a,b in csv.reader(io.TextIOWrapper(stream('elliptic_txs_edgelist.csv'))) if a in ids and b in ids]
x=torch.tensor(list(rows.values()));ei=torch.tensor(edges).T.contiguous()
cells=json.load(open(sys.argv[1]))['cells']
for i in (6,7,8):
    tree=ast.parse(''.join(cells[i]['source']))
    for node in tree.body:
        if isinstance(node,ast.ClassDef):exec(compile(ast.Module(body=[node],type_ignores=[]),'notebook','exec'))
model=MC_NGODE(165,6).eval()
mac=torch.ones(6)
out=model(x,ei,mac)[0]
mask=torch.tensor([labs[k]!='unknown' for k in rows])
y=torch.tensor([int(labs[k]=='1') for k in rows])
F.cross_entropy(out[mask],y[mask]).backward()
for name in ('macro_encoder','gnn','ode_func','temporal_attn','hawkes','cascade_detector'):
    print(name, any(p.grad is not None and p.grad.abs().max()>0 for p in getattr(model,name).parameters()))
def diff():return float((model(x,ei,mac)[0]-out).detach().abs().max())
model.hawkes.alpha+=1
print('Hawkes perturbation',diff())
model.ode_steps=3
print('integration grid perturbation',diff())
model.ode_steps=5
with torch.no_grad():model.temporal_attn.score_proj.weight.zero_()
print('uniform attention perturbation',diff())
