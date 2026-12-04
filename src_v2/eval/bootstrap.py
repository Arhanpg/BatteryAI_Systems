"""Whole-cell non-parametric bootstrap confidence intervals (10,000 resamples by default)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def whole_cell_bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
    strata: np.ndarray | None = None,
) -> dict[str, float]:
    """Bootstrap mean and median CIs at the PHYSICAL CELL level (preserving within-cell correlation)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"n": 0.0, "mean": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "median": np.nan}

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=float)
    if strata is not None and len(strata) == len(values):
        s_arr = np.asarray(strata)[np.isfinite(values)]
        unique_s = np.unique(s_arr)
        idx_groups = [np.where(s_arr == u)[0] for u in unique_s]
        for b in range(n_resamples):
            picked = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in idx_groups])
            boot_means[b] = float(np.mean(arr[picked]))
    else:
        idx = rng.integers(0, n, size=(n_resamples, n))
        boot_means = np.mean(arr[idx], axis=1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "n": float(n),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "ci_lo": lo,
        "ci_hi": hi,
    }


def paired_difference_bootstrap(
    loss_model_a: np.ndarray,
    loss_model_b: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Bootstrap CI for paired cell loss difference diff = A - B (negative means A beats B)."""
    diff = np.asarray(loss_model_a, dtype=float) - np.asarray(loss_model_b, dtype=float)
    return whole_cell_bootstrap_ci(diff, n_resamples=n_resamples, seed=seed, alpha=alpha)
