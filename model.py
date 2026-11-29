"""Compact MC-NGODE with differentiable RK4 and lagged excitation."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv


class Hawkes(nn.Module):
    def __init__(self):
        super().__init__()
        self.excitation = nn.Parameter(torch.tensor(0.0))
        self.decay = nn.Parameter(torch.tensor(0.0))

    def forward(self, history):
        lag = torch.arange(1, 1 + history.numel(), device=history.device)
        return F.softplus(self.excitation) * (history.flip(0) *
                torch.exp(-F.softplus(self.decay) * lag)).sum()


class MCNGODE(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.encoder = nn.Linear(93, width)
        self.gat = GATConv(width, width // 2, heads=2)
        self.norm = nn.LayerNorm(width)
        self.macro_encoder = nn.Sequential(nn.Linear(4, width), nn.Tanh())
        self.hawkes = Hawkes()
        self.drift = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh())
        self.attention = nn.Linear(width, 1)
        self.classifier = nn.Linear(width, 1)
        self.bilstm = nn.LSTM(width, width // 2, bidirectional=True)
        self.cascade = nn.Linear(width, 1)

    def forward(self, x, edge, macro, history):
        h = F.elu(self.encoder(x))
        h = self.norm(h + self.gat(h, edge))
        context = h.mean(0).expand_as(h)
        gate = (1 + self.macro_encoder(macro)) * (1 + self.hawkes(history))

        def derivative(state):
            return gate * self.drift(torch.cat((state, context), dim=1))

        states = [h]
        for _ in range(2):
            k1 = derivative(h)
            k2 = derivative(h + 0.25 * k1)
            k3 = derivative(h + 0.25 * k2)
            k4 = derivative(h + 0.5 * k3)
            h = h + (k1 + 2*k2 + 2*k3 + k4) / 12
            states.append(h)
        trajectory = torch.stack(states)
        weights = self.attention(trajectory).softmax(dim=0)
        logits = self.classifier((weights * trajectory).sum(0)).flatten()
        pooled, _ = self.bilstm(trajectory.mean(1))
        return logits, self.cascade(pooled[-1]).squeeze()


def history_for(graphs, index):
    # Lagged observed transaction volume in units of ten thousand arrivals.
    return torch.tensor([len(g["ids"]) / 10000 for g in graphs[max(0, index-4):index]])
