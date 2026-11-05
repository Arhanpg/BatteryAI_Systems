"""Cell-level statistical summaries used by all paper tables."""
from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) == 0:
        return {"count": 0, "mae": None, "rmse": None, "r2": None}
    ss = float(np.sum((y - y.mean()) ** 2))
    return {
        "count": int(len(y)),
        "mae": float(np.mean(np.abs(y - p))),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "r2": float(1.0 - np.sum((y - p) ** 2) / ss) if ss > 0 else None,
    }


def cell_bootstrap(frame: pd.DataFrame, actual: str, prediction: str,
                   cell: str = "cell_id", repeats: int = 1000, seed: int = 42):
    """Non-parametric bootstrap that resamples battery cells, never rows.

    Resampling rows would overstate certainty because cycles from one cell are
    correlated.  The returned 2.5/97.5 percentiles are empirical 95% CIs.
    """
    data = frame[[cell, actual, prediction]].dropna()
    groups = [g for _, g in data.groupby(cell, sort=False)]
    if len(groups) < 2:
        raise ValueError("Cell bootstrap requires at least two independent cells")
    rng = np.random.default_rng(seed)
    values = {"mae": [], "rmse": [], "r2": []}
    for _ in range(repeats):
        sample = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))], ignore_index=True)
        m = regression_metrics(sample[actual], sample[prediction])
        for name in values:
            if m[name] is not None:
                values[name].append(m[name])
    point = regression_metrics(data[actual], data[prediction])
    return {
        **point,
        "independent_cells": int(len(groups)),
        "bootstrap_repeats": int(repeats),
        "ci_95": {name: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] for name, v in values.items()},
    }


def auroc(labels, scores):
    """Tie-aware AUROC with no optional scikit-learn dependency."""
    labels, scores = np.asarray(labels, bool), np.asarray(scores, float)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if not positives or not negatives:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))
