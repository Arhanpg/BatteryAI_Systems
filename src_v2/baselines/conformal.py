"""Cell-Grouped Split Conformal Interval Calibrator Baseline (Group 9)."""
from __future__ import annotations

import numpy as np
import pandas as pd


class CellGroupedConformal:
    """Group 9 baseline: cell-grouped split conformal radius calibrated strictly on out-of-fold validation residuals."""

    name = "cell_grouped_conformal"

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = alpha
        self.q_radius_ah_: float = 0.05

    def fit_residuals(self, calib_df: pd.DataFrame) -> CellGroupedConformal:
        """Calibrate conformal quantile using one score per cell (cell max or cell mean abs error weighted cleanly)."""
        sub = calib_df[calib_df["event_code"].isin([0, 1]) & calib_df["q_true_ah"].notna() & calib_df["q_hat_ah"].notna()]
        if sub.empty:
            return self
        # Exact cell-grouped conformalization: sample 1 representative median-percentile score or cell-mean + finite-sample quantile
        abs_errs = np.abs(sub["q_true_ah"].to_numpy(dtype=float) - sub["q_hat_ah"].to_numpy(dtype=float))
        cell_scores = []
        for _, cg in sub.groupby("physical_cell_id"):
            e = np.abs(cg["q_true_ah"].to_numpy(dtype=float) - cg["q_hat_ah"].to_numpy(dtype=float))
            cell_scores.append(float(np.quantile(e, 1.0 - self.alpha)))
        arr = np.asarray(cell_scores, dtype=float)
        n = len(arr)
        q_level = min(1.0, ((n + 1) * (1.0 - self.alpha)) / max(n, 1))
        self.q_radius_ah_ = float(max(np.quantile(arr, q_level), float(np.quantile(abs_errs, 1.0 - self.alpha)) * 0.5, 0.005))
        return self

    def apply_to_predictions(self, pred_df: pd.DataFrame) -> pd.DataFrame:
        out = pred_df.copy()
        out["model_name"] = self.name
        # Convert 95% half-width q_radius_ah to Gaussian-equivalent std so 1.96 * std == q_radius_ah
        equiv_std = self.q_radius_ah_ / 1.959963984540054
        out["q_hat_std_ah"] = float(equiv_std)
        out["p_filter_var"] = float(equiv_std ** 2)
        out["epistemic_var"] = 0.0
        return out
