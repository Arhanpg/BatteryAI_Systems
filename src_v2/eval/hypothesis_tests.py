"""Confirmatory paired non-parametric hypothesis tests & Holm-Bonferroni correction."""
from __future__ import annotations

import itertools
import numpy as np
from scipy.stats import wilcoxon


def exact_sign_flip_p_value(diffs: np.ndarray, max_exact_n: int = 18, n_mc: int = 50_000, seed: int = 42) -> float:
    """Two-sided paired sign-flip permutation p-value across N held-out cells."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(float(np.mean(d)))
    if n <= max_exact_n:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=float)
        stats = np.abs(signs @ d) / float(n)
        return float(np.mean(stats >= obs - 1e-15))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
    stats = np.abs(signs @ d) / float(n)
    return float((np.sum(stats >= obs - 1e-15) + 1.0) / (n_mc + 1.0))


def paired_cell_test(loss_candidate: np.ndarray, loss_baseline: np.ndarray, seed: int = 42) -> dict[str, float]:
    """Run paired Wilcoxon + sign-flip test on per-cell held-out loss vectors (diff = cand - base)."""
    a = np.asarray(loss_candidate, dtype=float)
    b = np.asarray(loss_baseline, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    n = len(diff)
    if n < 2:
        return {"n_cells": float(n), "mean_diff": float(np.mean(diff)) if n else np.nan, "p_wilcoxon": np.nan, "p_sign_flip": np.nan}

    if np.allclose(diff, 0.0):
        p_wil = 1.0
    else:
        try:
            _, p_wil = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        except Exception:
            p_wil = 1.0

    p_sf = exact_sign_flip_p_value(diff, seed=seed)
    win_rate = float(np.mean(diff < 0.0))
    return {
        "n_cells": float(n),
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "win_rate": win_rate,
        "p_wilcoxon": float(p_wil),
        "p_sign_flip": float(p_sf),
    }


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: (1.0 if not np.isfinite(x[1]) else x[1]))
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if not np.isfinite(p):
            val = float("nan")
        else:
            val = min(1.0, (m - rank) * float(p))
            val = max(running_max, val)
            running_max = val
        adj[orig_idx] = val
    return adj
