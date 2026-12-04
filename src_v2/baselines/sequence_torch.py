"""PyTorch Tabular GRU, TCN & EC-SSM Neural Residual Baselines (Group 6 & Ablation A7).

Strictly causal & vectorized batched training:
- Current diagnostic anchor y_k NEVER enters input features at step k (only strictly past anchors in Regime B).
- Training loss is computed ONLY on true diagnostic anchors (never offline interpolation pseudo-labels!).
"""
from __future__ import annotations

from typing import Sequence
import numpy as np
import torch
import torch.nn as nn

from ..models.ec_ssm import CellOnlinePrediction
from ..models.intermittent_anchor_em import CellEventSequence


def _encode_sequence_tensors(
    seq: CellEventSequence,
    allow_diagnostic_updates: bool,
    q_prior: float,
    extra_base_pred: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = len(seq.observations)
    x = np.zeros((n, 13 if extra_base_pred is not None else 12), dtype=np.float32)
    y = np.zeros(n, dtype=np.float32)
    m = np.zeros(n, dtype=np.float32)

    cum_ah = 0.0
    cum_rest = 0.0
    last_q = float(q_prior)
    ah_since = 0.0
    seen_anchor = 0.0

    for k, (tr, o) in enumerate(zip(seq.transitions, seq.observations)):
        d_ah = max(float(tr.delta_ah), 0.0) if k > 0 else 0.0
        d_rest = max(float(tr.delta_rest_hr), 0.0) if k > 0 else 0.0
        cum_ah += d_ah
        cum_rest += d_rest
        ah_since += d_ah

        code = int(o.event_code)
        is_op = 1.0 if code in (2, 3, 4) else 0.0
        y_op = float(o.y_obs) if (is_op and np.isfinite(o.y_obs)) else 0.0

        row = [
            float(cum_ah / 200.0),
            float(d_ah / 2.0),
            float(np.sqrt(max(cum_rest, 0.0)) / 10.0),
            float(o.c_norm),
            float(o.dv_norm),
            float(o.dv_obs),
            y_op,
            float(code == 1),
            float(code == 2),
            float(code == 3 or code == 4),
            float(last_q - q_prior) if allow_diagnostic_updates else 0.0,
            float(ah_since / 50.0) if allow_diagnostic_updates else float(seen_anchor),
        ]
        if extra_base_pred is not None:
            row.append(float(extra_base_pred[k] - q_prior))
        x[k] = np.asarray(row, dtype=np.float32)

        if code in (0, 1) and np.isfinite(o.y_obs):
            y[k] = float(o.y_obs)
            m[k] = 1.0
            if allow_diagnostic_updates:
                last_q = float(o.y_obs)
                ah_since = 0.0
                seen_anchor = 1.0

    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


def _pad_batch(encoded: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b = len(encoded)
    t_max = max(x.shape[0] for x, _, _ in encoded)
    d = encoded[0][0].shape[1]
    X = torch.zeros((b, t_max, d), dtype=torch.float32, device=device)
    Y = torch.zeros((b, t_max), dtype=torch.float32, device=device)
    M = torch.zeros((b, t_max), dtype=torch.bool, device=device)
    for i, (x, y, m) in enumerate(encoded):
        t = x.shape[0]
        X[i, :t] = x
        Y[i, :t] = y
        M[i, :t] = m > 0.5
    return X, Y, M


class _GRUNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 24) -> None:
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.gru(x)
        out = self.head(h)
        return out[..., 0], out[..., 1]


class _CausalTCNNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 24) -> None:
        super().__init__()
        self.proj = nn.Conv1d(in_dim, hidden, kernel_size=1)
        self.pad1 = nn.ConstantPad1d((2, 0), 0.0)
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3)
        self.pad2 = nn.ConstantPad1d((4, 0), 0.0)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, dilation=2)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.relu(self.proj(x.transpose(1, 2)))
        z = torch.relu(self.conv1(self.pad1(z)))
        z = torch.relu(self.conv2(self.pad2(z)))
        out = self.head(z.transpose(1, 2))
        return out[..., 0], out[..., 1]


class _BaseTorchSeqEstimator:
    name: str = "torch_seq"
    arch: str = "gru"

    def __init__(
        self,
        hidden: int = 24,
        epochs: int = 45,
        lr: float = 4e-3,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.device = device
        self.q_prior_: float = 2.0
        self.net_: nn.Module | None = None

    def fit(
        self,
        train_sequences: Sequence[CellEventSequence],
        allow_diagnostic_updates: bool = True,
        base_preds: Sequence[np.ndarray] | None = None,
    ) -> _BaseTorchSeqEstimator:
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if not train_sequences:
            return self
        self.q_prior_ = float(np.mean([s.q_init_prior for s in train_sequences]))

        encoded = [
            _encode_sequence_tensors(
                s,
                allow_diagnostic_updates=allow_diagnostic_updates,
                q_prior=self.q_prior_,
                extra_base_pred=(base_preds[i] if base_preds is not None else None),
            )
            for i, s in enumerate(train_sequences)
        ]
        X_pad, Y_pad, M_pad = _pad_batch(encoded, self.device)
        if not bool(M_pad.any()):
            return self

        in_dim = X_pad.shape[2]
        self.net_ = _CausalTCNNet(in_dim, self.hidden) if self.arch == "tcn" else _GRUNet(in_dim, self.hidden)
        self.net_.to(self.device)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=1e-3)

        self.net_.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            dq, log_s = self.net_(X_pad)
            pred_q = self.q_prior_ + dq
            sig = torch.exp(torch.clamp(log_s, -6.0, 0.5))
            err = Y_pad[M_pad] - pred_q[M_pad]
            nll = 0.5 * (2.0 * torch.log(sig[M_pad]) + (err / sig[M_pad]) ** 2)
            loss = nll.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 2.0)
            opt.step()
        return self

    def predict_causal(
        self,
        seq: CellEventSequence,
        allow_diagnostic_updates: bool = True,
        extra_base_pred: np.ndarray | None = None,
    ) -> CellOnlinePrediction:
        n = len(seq.observations)
        if self.net_ is None:
            qh = np.full(n, self.q_prior_, dtype=float)
            sd = np.full(n, 0.05, dtype=float)
        else:
            x, _, _ = _encode_sequence_tensors(seq, allow_diagnostic_updates, self.q_prior_, extra_base_pred=extra_base_pred)
            self.net_.eval()
            with torch.no_grad():
                dq, log_s = self.net_(x.unsqueeze(0).to(self.device))
                qh = (self.q_prior_ + dq.squeeze(0).cpu().numpy()).astype(float)
                sd = np.exp(np.clip(log_s.squeeze(0).cpu().numpy(), -6.0, 0.5)).astype(float)
        return CellOnlinePrediction(
            physical_cell_id=seq.physical_cell_id,
            q_hat_ah=qh,
            q_hat_std_ah=sd,
            p_filter_var=sd ** 2,
            epistemic_var=np.zeros(n, dtype=float),
            r_hat=np.zeros(n, dtype=float),
            eta_hat=np.zeros(n, dtype=float),
            log_lik=np.zeros(n, dtype=float),
        )


class TabularGRUBaseline(_BaseTorchSeqEstimator):
    name = "tabular_gru"
    arch = "gru"


class TabularTCNBaseline(_BaseTorchSeqEstimator):
    name = "tabular_tcn"
    arch = "tcn"


class ECSSMNeuralResidual:
    """Ablation A7: Bounded compact GRU residual learned strictly over causal EC-SSM predictions."""

    name = "ec_ssm_neural_residual"

    def __init__(self, hidden: int = 16, epochs: int = 40, max_delta: float = 0.12, seed: int = 42) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.max_delta = max_delta
        self.seed = seed
        self.gru_: _GRUNet | None = None
        self.q_prior_: float = 2.0

    def fit(
        self,
        train_sequences: Sequence[CellEventSequence],
        base_preds: Sequence[CellOnlinePrediction],
        allow_diagnostic_updates: bool = True,
    ) -> ECSSMNeuralResidual:
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        if not train_sequences:
            return self
        self.q_prior_ = float(np.mean([s.q_init_prior for s in train_sequences]))
        encoded = [
            _encode_sequence_tensors(
                s,
                allow_diagnostic_updates=allow_diagnostic_updates,
                q_prior=self.q_prior_,
                extra_base_pred=bp.q_hat_ah,
            )
            for s, bp in zip(train_sequences, base_preds)
        ]
        X_pad, Y_pad, M_pad = _pad_batch(encoded, "cpu")
        if not bool(M_pad.any()):
            return self
        base_pad = torch.zeros_like(Y_pad)
        for i, bp in enumerate(base_preds):
            base_pad[i, : len(bp.q_hat_ah)] = torch.from_numpy(bp.q_hat_ah.astype(np.float32))

        self.gru_ = _GRUNet(X_pad.shape[2], self.hidden)
        opt = torch.optim.AdamW(self.gru_.parameters(), lr=2e-3, weight_decay=5e-3)
        self.gru_.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            dq_raw, _ = self.gru_(X_pad)
            pred_q = base_pad + self.max_delta * torch.tanh(dq_raw)
            loss = torch.mean((Y_pad[M_pad] - pred_q[M_pad]) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.gru_.parameters(), 1.0)
            opt.step()
        return self

    def predict_causal(
        self,
        seq: CellEventSequence,
        base_pred: CellOnlinePrediction,
        allow_diagnostic_updates: bool = True,
    ) -> CellOnlinePrediction:
        if self.gru_ is None:
            return base_pred
        x, _, _ = _encode_sequence_tensors(seq, allow_diagnostic_updates, self.q_prior_, extra_base_pred=base_pred.q_hat_ah)
        self.gru_.eval()
        with torch.no_grad():
            dq_raw, _ = self.gru_(x.unsqueeze(0))
            dq = (self.max_delta * torch.tanh(dq_raw.squeeze(0))).cpu().numpy().astype(float)
        return CellOnlinePrediction(
            physical_cell_id=base_pred.physical_cell_id,
            q_hat_ah=base_pred.q_hat_ah + dq,
            q_hat_std_ah=base_pred.q_hat_std_ah,
            p_filter_var=base_pred.p_filter_var,
            epistemic_var=base_pred.epistemic_var,
            r_hat=base_pred.r_hat,
            eta_hat=base_pred.eta_hat,
            log_lik=base_pred.log_lik,
        )
