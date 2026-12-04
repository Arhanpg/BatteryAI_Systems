"""Point, Probabilistic, Uncertainty Calibration & Censoring-Safe Metrics."""
from __future__ import annotations

from typing import Iterable
import numpy as np
import pandas as pd
from scipy.stats import norm


def gaussian_nll(y_true: np.ndarray, y_hat: np.ndarray, std: np.ndarray) -> np.ndarray:
    s = np.maximum(std, 1e-6)
    z = (y_true - y_hat) / s
    return 0.5 * (np.log(2.0 * np.pi * (s ** 2)) + z ** 2)


def gaussian_crps(y_true: np.ndarray, y_hat: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Exact closed-form Continuous Ranked Probability Score for Gaussian predictive N(mu, sigma^2)."""
    s = np.maximum(std, 1e-6)
    z = (y_true - y_hat) / s
    return s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def interval_score_95(y_true: np.ndarray, y_hat: np.ndarray, std: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Proper scoring rule for central (1 - alpha) interval [l, u]."""
    z = float(norm.ppf(1.0 - alpha / 2.0))
    lo = y_hat - z * std
    hi = y_hat + z * std
    width = hi - lo
    miss_lo = (2.0 / alpha) * np.maximum(lo - y_true, 0.0)
    miss_hi = (2.0 / alpha) * np.maximum(y_true - hi, 0.0)
    return width + miss_lo + miss_hi


def pit_uniform_ece(pit_vals: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error between empirical PIT histogram and Uniform(0,1)."""
    if len(pit_vals) == 0:
        return float("nan")
    counts, _ = np.histogram(np.clip(pit_vals, 0.0, 1.0), bins=np.linspace(0.0, 1.0, n_bins + 1))
    probs = counts / float(len(pit_vals))
    target = 1.0 / float(n_bins)
    return float(np.mean(np.abs(probs - target)))


def summarize_diagnostic_predictions(
    pred_df: pd.DataFrame,
    diag_codes: tuple[int, ...] = (0, 1),
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate predictions strictly at held-out verified diagnostic anchors (predicted_before_anchor=True).

    Returns:
        summary_dict: cell-equal-weighted & pooled metrics
        per_cell_df: per-cell error/NLL/CRPS table for bootstrap and exact paired hypothesis tests
    """
    sub = pred_df[
        pred_df["event_code"].isin(diag_codes)
        & pred_df["q_true_ah"].notna()
        & pred_df["q_hat_ah"].notna()
    ].copy()
    if sub.empty:
        return {"n_cells": 0.0, "n_anchors": 0.0}, pd.DataFrame()

    y = sub["q_true_ah"].to_numpy(dtype=float)
    yh = sub["q_hat_ah"].to_numpy(dtype=float)
    sd = np.maximum(sub["q_hat_std_ah"].to_numpy(dtype=float), 1e-6)
    err = yh - y
    abs_err = np.abs(err)

    sub["err_ah"] = err
    sub["abs_err_ah"] = abs_err
    sub["sq_err_ah2"] = err ** 2
    sub["nll"] = gaussian_nll(y, yh, sd)
    sub["crps_ah"] = gaussian_crps(y, yh, sd)
    sub["pit"] = norm.cdf((y - yh) / sd)
    sub["cov95"] = (abs_err <= 1.959963984540054 * sd).astype(float)
    sub["width95_ah"] = 2.0 * 1.959963984540054 * sd
    sub["is95"] = interval_score_95(y, yh, sd)

    if "q_ref0_ah" in sub.columns and sub["q_ref0_ah"].notna().any():
        q0 = np.maximum(sub["q_ref0_ah"].to_numpy(dtype=float), 0.1)
        sub["abs_soh_err_pct"] = 100.0 * abs_err / q0
    else:
        sub["abs_soh_err_pct"] = np.nan

    per_cell = (
        sub.groupby("physical_cell_id", as_index=False)
        .agg(
            n_anchors=("abs_err_ah", "size"),
            source_batch=("source_batch", "first"),
            mae_ah=("abs_err_ah", "mean"),
            rmse_ah=("sq_err_ah2", lambda s: float(np.sqrt(np.mean(s)))),
            bias_ah=("err_ah", "mean"),
            max_abs_err_ah=("abs_err_ah", "max"),
            soh_mae_pct=("abs_soh_err_pct", "mean"),
            nll=("nll", "mean"),
            crps_ah=("crps_ah", "mean"),
            cov95=("cov95", "mean"),
            width95_ah=("width95_ah", "mean"),
            is95=("is95", "mean"),
        )
        .sort_values("physical_cell_id")
        .reset_index(drop=True)
    )

    summary = {
        "n_cells": float(len(per_cell)),
        "n_anchors": float(len(sub)),
        "cell_mean_mae_ah": float(per_cell["mae_ah"].mean()),
        "cell_median_mae_ah": float(per_cell["mae_ah"].median()),
        "cell_mean_rmse_ah": float(per_cell["rmse_ah"].mean()),
        "cell_mean_bias_ah": float(per_cell["bias_ah"].mean()),
        "cell_mean_soh_mae_pct": float(per_cell["soh_mae_pct"].mean()) if per_cell["soh_mae_pct"].notna().any() else np.nan,
        "cell_mean_nll": float(per_cell["nll"].mean()),
        "cell_mean_crps_ah": float(per_cell["crps_ah"].mean()),
        "pooled_mae_ah": float(np.mean(abs_err)),
        "pooled_rmse_ah": float(np.sqrt(np.mean(err ** 2))),
        "pooled_cov95": float(sub["cov95"].mean()),
        "pooled_width95_ah": float(sub["width95_ah"].mean()),
        "pooled_is95": float(sub["is95"].mean()),
        "pit_ece": pit_uniform_ece(sub["pit"].to_numpy(dtype=float)),
    }
    return summary, per_cell
