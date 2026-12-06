"""Eq 1 operational exposure index D_{i,t} and preregistered fade-residual ablation test."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon

from .cohort_adapter import CellTrajectory


@dataclass(frozen=True)
class ExposureParams:
    """Parameters for Eq 1: D_{i,t} = sum(alpha * dAh/Q0 + beta * exp(kappa*(T-25)) * dt_day + gamma * DoD)."""

    alpha_ah: float = 1.0
    beta_cal: float = 0.0
    gamma_dod: float = 0.0
    kappa_temp: float = 0.04


def compute_exposure_increments(traj: CellTrajectory, params: ExposureParams) -> np.ndarray:
    """Compute non-negative per-step exposure increments dD_{i,t} for t=0..T-1."""
    dt_day = np.maximum(traj.delta_t_hr, 0.0) / 24.0
    phi_t = np.exp(np.clip(params.kappa_temp * (traj.temp_c - 25.0), -2.5, 2.5))
    dD = (
        params.alpha_ah * np.maximum(traj.delta_ah_norm, 0.0)
        + params.beta_cal * phi_t * dt_day
        + params.gamma_dod * np.maximum(traj.dod_step, 0.0)
    )
    dD[0] = 0.0
    return np.maximum(dD, 0.0)


def fit_exposure_params(
    train_trajs: Sequence[CellTrajectory],
    baseline_time_ah_only: bool = False,
) -> ExposureParams:
    """Fit Eq 1 non-negative stress weights on training cells only by regressing fade (1 - h_true)."""
    if not train_trajs:
        return ExposureParams()

    # Pre-extract arrays per cell for fast optimization
    blocks = []
    for tr in train_trajs:
        fade = 1.0 - tr.h_true
        blocks.append(
            (
                np.maximum(tr.delta_ah_norm, 0.0),
                np.maximum(tr.delta_t_hr, 0.0) / 24.0,
                tr.temp_c - 25.0,
                np.maximum(tr.dod_step, 0.0),
                fade,
            )
        )

    def _loss(theta: np.ndarray) -> float:
        alpha = float(np.exp(theta[0]))
        beta = float(np.exp(theta[1]))
        gamma = 0.0 if baseline_time_ah_only else float(np.exp(theta[2]))
        kappa = 0.0 if baseline_time_ah_only else float(np.clip(theta[3], -0.02, 0.12))
        sq_errs = []
        for d_ah, d_day, dT, dod, fade in blocks:
            phi = 1.0 if baseline_time_ah_only else np.exp(np.clip(kappa * dT, -2.5, 2.5))
            dD = alpha * d_ah + beta * phi * d_day + gamma * dod
            dD[0] = 0.0
            D = np.cumsum(dD)
            # Closed-form optimal scale slope inside training loss (marginalize cell rate slope bias)
            # Use global 1-to-1 scale normalized to D
            sq_errs.append(float(np.mean((fade - D) ** 2)))
        reg = 1e-4 * float(np.sum(theta ** 2))
        return float(np.mean(sq_errs) + reg)

    x0 = np.array([-7.5, -9.0, -7.5, 0.03], dtype=float)
    bounds = [(-15.0, -1.0), (-15.0, -1.0), (-15.0, -1.0), (0.0, 0.10)]
    res = minimize(_loss, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80})
    p = res.x
    return ExposureParams(
        alpha_ah=float(np.exp(p[0])),
        beta_cal=float(np.exp(p[1])),
        gamma_dod=0.0 if baseline_time_ah_only else float(np.exp(p[2])),
        kappa_temp=0.0 if baseline_time_ah_only else float(np.clip(p[3], -0.02, 0.12)),
    )


def evaluate_exposure_ablation_cv(
    trajs: Sequence[CellTrajectory],
    n_splits: int = 5,
    seed: int = 42,
) -> dict:
    """Preregistered Stage 1 test: does full Eq 1 D_{i,t} reduce future fade error vs Time+Ah alone?"""
    n = len(trajs)
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, min(n_splits, max(n, 1)))

    mae_full_cells = []
    mae_base_cells = []
    fitted_params = []

    for f_idx in folds:
        test_set = set(int(i) for i in f_idx)
        train_sub = [trajs[i] for i in range(n) if i not in test_set]
        test_sub = [trajs[i] for i in range(n) if i in test_set]
        if not train_sub or not test_sub:
            continue
        p_full = fit_exposure_params(train_sub, baseline_time_ah_only=False)
        p_base = fit_exposure_params(train_sub, baseline_time_ah_only=True)
        fitted_params.append(p_full)

        for tr in test_sub:
            D_full = np.cumsum(compute_exposure_increments(tr, p_full))
            D_base = np.cumsum(compute_exposure_increments(tr, p_base))
            fade = 1.0 - tr.h_true
            if len(fade) > 2:
                mae_full_cells.append(float(np.mean(np.abs(fade[1:] - D_full[1:]))))
                mae_base_cells.append(float(np.mean(np.abs(fade[1:] - D_base[1:]))))

    arr_full = np.asarray(mae_full_cells, dtype=float)
    arr_base = np.asarray(mae_base_cells, dtype=float)
    diff = arr_full - arr_base  # < 0 means full Eq 1 beats time+Ah
    try:
        _, p_val = wilcoxon(arr_full, arr_base, zero_method="zsplit")
    except Exception:
        p_val = 1.0

    last_p = fitted_params[-1] if fitted_params else ExposureParams()
    return {
        "n_cells": int(len(arr_full)),
        "mae_eq1_full": float(np.mean(arr_full)) if len(arr_full) else float("nan"),
        "mae_time_ah_only": float(np.mean(arr_base)) if len(arr_base) else float("nan"),
        "mean_diff_full_minus_base": float(np.mean(diff)) if len(diff) else float("nan"),
        "win_rate_eq1": float(np.mean(diff < 0.0)) if len(diff) else float("nan"),
        "wilcoxon_p": float(p_val),
        "sample_alpha_ah": last_p.alpha_ah,
        "sample_beta_cal": last_p.beta_cal,
        "sample_gamma_dod": last_p.gamma_dod,
        "sample_kappa_temp": last_p.kappa_temp,
    }
