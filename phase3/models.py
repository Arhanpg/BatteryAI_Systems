from __future__ import annotations

import torch
from torch import nn
from torch.autograd import Function


class _Reverse(Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.weight * grad, None


def reverse(x, weight):
    return _Reverse.apply(x, weight)


class CurveCycleEncoder(nn.Module):
    """Encodes the Phase 1 128-point voltage trace for one charge/discharge cycle."""
    def __init__(self, dim=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, dim), nn.GELU(),
        )

    def forward(self, curves):
        batch, steps, points = curves.shape
        return self.network(curves.reshape(batch * steps, 1, points)).reshape(batch, steps, -1)


class CrossDomainRNN(nn.Module):
    """CPLSTM/CPGRU ablation with heteroscedastic SOH and normalized-RUL heads."""
    def __init__(self, n_features, recurrent="lstm", hidden=128, curve_dim=64, dropout=.20, domains=3):
        super().__init__()
        if recurrent not in {"lstm", "gru"}:
            raise ValueError("recurrent must be lstm or gru")
        self.recurrent_name = recurrent
        self.curve = CurveCycleEncoder(curve_dim)
        rnn = nn.LSTM if recurrent == "lstm" else nn.GRU
        self.temporal = rnn(n_features + curve_dim, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        # mean, log variance. SOH mean is explicitly constrained to Phase 1's label range.
        self.soh_head = nn.Linear(hidden, 2)
        # RUL is represented as standardized log1p(cycles), so mean may be signed.
        self.rul_head = nn.Linear(hidden, 2)
        self.domain_head = nn.Sequential(nn.Linear(hidden, 96), nn.GELU(), nn.Dropout(dropout), nn.Linear(96, domains))

    def encode(self, features, curves):
        z = torch.cat((features, self.curve(curves)), dim=-1)
        return self.dropout(self.temporal(z)[0][:, -1])

    def forward(self, features, curves, reversal_weight=0.0):
        h = self.encode(features, curves)
        soh_raw = self.soh_head(h)
        soh = torch.cat((1.30 * torch.sigmoid(soh_raw[:, :1]), soh_raw[:, 1:]), dim=1)
        return soh, self.rul_head(h), self.domain_head(reverse(h, reversal_weight))
