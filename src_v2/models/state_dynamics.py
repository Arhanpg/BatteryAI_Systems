"""Event-conditioned 3-state latent battery health dynamics (Convention A & Convention B).

State x_k = [q_k, r_k, eta_k]^T:
- Convention B (default, covariance-consistent):
    q_k   = irreversible baseline reference capacity (Ah)
    r_k   = unconstrained fade-rate latent state (softplus(r_k) > 0 is fade per Ah)
    eta_k = reversible rest/relaxation capacity offset (Ah)
    y_diag0 = q_k + eta_k + noise  => H_0 = [1, 0, 1], diagonal PSD W_k.
- Convention A (report literal form, exact noise pushforward G W G^T):
    q_k = total deliverable capacity, q_k += (eta_k - eta_{k-1}) + w_q
    y_diag0 = q_k + noise => H_0 = [1, 0, 0], with coupled G_k W_base G_k^T covariance.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def softplus(z: float | np.ndarray) -> float | np.ndarray:
    """Numerically stable softplus log(1 + exp(z))."""
    arr = np.asarray(z, dtype=float)
    out = np.where(arr > 25.0, arr, np.log1p(np.exp(np.clip(arr, -40.0, 25.0))))
    return float(out) if np.ndim(z) == 0 else out


def sigmoid(z: float | np.ndarray) -> float | np.ndarray:
    """Numerically stable derivative of softplus."""
    arr = np.asarray(z, dtype=float)
    out = np.where(
        arr >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(arr, 0.0, 40.0))),
        np.exp(np.clip(arr, -40.0, 0.0)) / (1.0 + np.exp(np.clip(arr, -40.0, 0.0))),
    )
    return float(out) if np.ndim(z) == 0 else out


@dataclass(frozen=True)
class DynamicsParams:
    """Compact physical transition hyperparameters."""

    convention: str = "B"  # "B" (q_base + eta) or "A" (q_total with Delta eta)
    r0_prior: float = -7.8  # population log-fade initial prior learned from training cells (softplus(-7.8) ~= 4.1e-4 Ah/Ah)
    include_eta: bool = True
    include_calendar_sqrt_tau: bool = False
    lambda_cal: float = 0.0002
    beta_r_c2: float = 0.0
    beta_r_temp: float = 0.0
    ell_rec_ah: float = 2.5
    tau_rec_hr: float = 4.0
    alpha_rec: float = 0.012
    sigma_q: float = 0.0020
    sigma_cal: float = 0.0003
    sigma_r: float = 0.0002
    sigma_eta: float = 0.0035
    min_jitter: float = 1e-10


@dataclass(frozen=True)
class EventTransitionInput:
    """Elapsed increments and causal stress covariates from event k-1 to k."""

    delta_ah: float = 0.0
    delta_rest_hr: float = 0.0
    sqrt_tau_prev_hr: float = 0.0
    sqrt_tau_curr_hr: float = 0.0
    c_rate_sq: float = 1.0
    temp_dev_c: float = 0.0


def propagate_state_and_jacobian(
    x_prev: np.ndarray,
    u: EventTransitionInput,
    params: DynamicsParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate x_{k|k-1} = f(x_{k-1}, u_k), analytic Jacobian F_k, and SPD W_k."""
    x_prev = np.asarray(x_prev, dtype=float).reshape(3)
    q_prev, r_prev, eta_prev = float(x_prev[0]), float(x_prev[1]), float(x_prev[2])

    d_ah = max(float(u.delta_ah), 0.0)
    d_rest = max(float(u.delta_rest_hr), 0.0)

    sp_r = float(softplus(r_prev))
    sig_r = float(sigmoid(r_prev))

    # Time-partition-invariant calendar term: Delta(sqrt(tau)) = sqrt(tau_k) - sqrt(tau_{k-1})
    cal_loss = 0.0
    if params.include_calendar_sqrt_tau:
        d_sqrt_tau = max(float(u.sqrt_tau_curr_hr) - float(u.sqrt_tau_prev_hr), 0.0)
        cal_loss = params.lambda_cal * d_sqrt_tau

    # Irreversible baseline decrement
    irrev_loss = sp_r * d_ah + cal_loss
    r_next = r_prev + (params.beta_r_c2 * u.c_rate_sq + params.beta_r_temp * u.temp_dev_c) * d_ah

    if params.include_eta:
        decay = float(np.exp(-d_ah / max(params.ell_rec_ah, 1e-4)))
        rest_gain = float(1.0 - np.exp(-d_rest / max(params.tau_rec_hr, 1e-4)))
        eta_next = decay * eta_prev + params.alpha_rec * rest_gain
    else:
        decay = 0.0
        eta_next = 0.0

    # Base independent innovations covariance W_base
    var_q = (params.sigma_q ** 2) * d_ah + (params.sigma_cal ** 2) * d_rest + params.min_jitter
    var_r = (params.sigma_r ** 2) * d_ah + params.min_jitter
    if params.include_eta:
        # Innovation scales naturally with relaxation evolution + throughput (0 at pure zero-step except jitter)
        eta_scale = (1.0 - decay ** 2) + (1.0 - float(np.exp(-2.0 * d_rest / max(params.tau_rec_hr, 1e-4))))
        var_eta = (params.sigma_eta ** 2) * 0.5 * max(eta_scale, 1e-4) + params.min_jitter
    else:
        var_eta = params.min_jitter

    W_base = np.diag([var_q, var_r, var_eta])

    F = np.eye(3, dtype=float)
    F[0, 1] = -sig_r * d_ah

    if params.convention.upper() == "A":
        # Convention A: q denotes total capacity (q_{k-1} - irrev + eta_k - eta_{k-1})
        q_next = q_prev - irrev_loss + (eta_next - eta_prev)
        if params.include_eta:
            F[0, 2] = decay - 1.0
            F[2, 2] = decay
        else:
            F[2, 2] = 0.0
        # Exact pushforward covariance: w_eta contributes directly to both q_next and eta_next
        G = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        W = G @ W_base @ G.T
    else:
        # Convention B (default): q denotes irreversible baseline capacity; eta is additive in obs
        q_next = q_prev - irrev_loss
        if params.include_eta:
            F[2, 2] = decay
        else:
            F[2, 2] = 0.0
        W = W_base

    W = 0.5 * (W + W.T)
    x_next = np.array([max(q_next, 0.05), r_next, eta_next], dtype=float)
    return x_next, F, W
