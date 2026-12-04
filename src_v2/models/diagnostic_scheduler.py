"""Scalar Riccati Contraction Bound & Causal 3-State BMS Diagnostic Check-Up Scheduler."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class ScalarRiccatiReport:
    """Verified local scalar linear-Gaussian Riccati bound properties."""

    w_process: float
    i_op_fisher: float
    p0: float
    p_inf: float
    trajectory: np.ndarray
    m_star_hitting: int | None
    delta_risk: float
    z_alpha: float


def scalar_riccati_stationary_variance(w: float, i_op: float) -> float:
    """Rationalized stationary Riccati fixed point p_inf for p_{m} = (p_{m-1}+w)/(1+I_op(p_{m-1}+w)).

    Uses p_inf = 2*w / (sqrt(w^2 + 4*w/I_op) + w) to prevent subtractive cancellation when I_op is large.
    Returns np.inf when i_op <= 0 and w > 0.
    """
    if w <= 0.0:
        return 0.0
    if i_op <= 0.0:
        return float("inf")
    denom = float(np.sqrt(w * w + 4.0 * w / i_op) + w)
    return float((2.0 * w / i_op) / denom)


def scalar_riccati_sequence(
    p0: float,
    w: float,
    i_op: float,
    n_steps: int,
    z_alpha: float = 1.96,
    delta_risk: float = 0.03,
) -> ScalarRiccatiReport:
    """Compute local scalar Riccati variance trajectory and exact first-passage index m*."""
    traj = np.empty(n_steps + 1, dtype=float)
    traj[0] = max(float(p0), 0.0)
    m_star: int | None = None
    for m in range(1, n_steps + 1):
        prior = traj[m - 1] + max(float(w), 0.0)
        traj[m] = prior / (1.0 + max(float(i_op), 0.0) * prior)
        if m_star is None and z_alpha * np.sqrt(traj[m]) > delta_risk:
            m_star = m

    p_inf = scalar_riccati_stationary_variance(w, i_op)
    return ScalarRiccatiReport(
        w_process=float(w),
        i_op_fisher=float(i_op),
        p0=float(p0),
        p_inf=p_inf,
        trajectory=traj,
        m_star_hitting=m_star,
        delta_risk=float(delta_risk),
        z_alpha=float(z_alpha),
    )


def simulate_trigger_policy_on_sigma(
    sigma_series: Sequence[float],
    true_error_series: Sequence[float],
    delta_risk: float,
    z_alpha: float = 1.96,
    cooldown_events: int = 2,
    max_spacing_events: int | None = 100,
) -> dict[str, float]:
    """Evaluate a causal scheduling rule z * sigma_k > delta_risk on a single cell trace.

    Note: assumes when a diagnostic test is triggered at k, uncertainty resets at k+1.
    Here `sigma_series` is either precomputed or simulated via resettable scalar proxy for Pareto scans.
    """
    sig = np.asarray(sigma_series, dtype=float)
    err = np.asarray(true_error_series, dtype=float)
    triggers = 0
    last_trig = -10_000
    above_risk_count = 0
    for k in range(len(sig)):
        since = k - last_trig
        fire = False
        if since >= cooldown_events and np.isfinite(sig[k]):
            if z_alpha * sig[k] > delta_risk:
                fire = True
            elif max_spacing_events is not None and since >= max_spacing_events:
                fire = True
        if fire:
            triggers += 1
            last_trig = k
        if np.isfinite(err[k]) and abs(err[k]) > delta_risk:
            above_risk_count += 1
    return {
        "n_triggers": float(triggers),
        "n_events": float(len(sig)),
        "p95_abs_err": float(np.nanpercentile(np.abs(err), 95)) if np.any(np.isfinite(err)) else np.nan,
        "max_abs_err": float(np.nanmax(np.abs(err))) if np.any(np.isfinite(err)) else np.nan,
        "above_risk_fraction": float(above_risk_count / max(len(err), 1)),
    }
