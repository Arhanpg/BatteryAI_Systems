"""Causal Tabular, Age-Only, Local-Ref & Exploratory Leakage-Comparator Baselines (Groups 3, 4, 5)."""
from __future__ import annotations

from typing import Sequence
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..ingest.feature_admissibility import CAUSAL_OPERATIONAL_FEATURES
from ..models.ec_ssm import CellOnlinePrediction


def _prepare_causal_tabular_matrix(
    df: pd.DataFrame,
    feature_mode: str = "lagged",
    allow_diagnostic_updates: bool = True,
    q0_prior: float = 2.0,
    rate_offset_b1: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal tabular feature rows BEFORE diagnostic anchors are added to history."""
    df_sorted = df.sort_values(["physical_cell_id", "event_seq_index"]).reset_index(drop=True)
    n = len(df_sorted)
    q_last = np.full(n, q0_prior, dtype=float)
    ah_since = np.zeros(n, dtype=float)
    has_seen = np.zeros(n, dtype=float)
    lag1_qp = np.zeros(n, dtype=float)
    lag1_dv = np.zeros(n, dtype=float)

    for cid, grp in df_sorted.groupby("physical_cell_id", sort=False):
        idxs = grp.index.to_numpy()
        cur_q = q0_prior
        seen = 0.0
        cur_ah_since = 0.0
        prev_qp = 0.0
        prev_dv = 0.5
        for pos in idxs:
            row = df_sorted.iloc[pos]
            d_ah = float(row.get("delta_ah_dis_ah", 0.0) or 0.0)
            cur_ah_since += d_ah
            q_last[pos] = cur_q
            ah_since[pos] = cur_ah_since
            has_seen[pos] = seen
            lag1_qp[pos] = prev_qp
            lag1_dv[pos] = prev_dv

            code = int(row["event_code"])
            if allow_diagnostic_updates and bool(row.get("anchor_update_enabled", code in (0, 1))) and code in (0, 1):
                yq = row.get("q_integrated_dis_ah", np.nan)
                if pd.notna(yq):
                    c_r = float(row.get("discharge_c_rate", 1.0) or 1.0)
                    cur_q = float(yq) if code == 0 else float(yq - rate_offset_b1 * (c_r - 1.0))
                    seen = 1.0
                    cur_ah_since = 0.0
            prev_qp = float(row.get("op_q_partial_ah", prev_qp) or prev_qp)
            prev_dv = float(row.get("op_dv_total_v", prev_dv) or prev_dv)

    cum_ah = pd.to_numeric(df_sorted["cum_ah_dis_ah"], errors="coerce").fillna(0.0).to_numpy()
    cum_hr = pd.to_numeric(df_sorted.get("cum_elapsed_hr", 0.0), errors="coerce").fillna(0.0).to_numpy()
    cum_rest = pd.to_numeric(df_sorted.get("cum_rest_hr", 0.0), errors="coerce").fillna(0.0).to_numpy()
    c_rate = pd.to_numeric(df_sorted.get("discharge_c_rate", 1.0), errors="coerce").fillna(1.0).to_numpy()

    if feature_mode == "age_only":
        base_cols = [cum_ah, cum_hr, cum_rest]
        if allow_diagnostic_updates:
            base_cols.extend([q_last, ah_since, has_seen])
        X = np.column_stack(base_cols)
    else:
        op_mat = df_sorted[list(CAUSAL_OPERATIONAL_FEATURES)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        # Strict causality rule: NEVER reveal ANY segment feature measured during held-out diagnostic test k itself!
        # On diagnostic rows (e in {0,1}), replace all current-row op_* measurements with causal lag-1 operational row.
        is_diag = df_sorted["event_code"].isin([0, 1]).to_numpy()
        op_mat_safe = op_mat.copy()
        for cid, grp in df_sorted.groupby("physical_cell_id", sort=False):
            idxs = grp.index.to_numpy()
            last_op_row = np.full(op_mat.shape[1], np.nan, dtype=float)
            for pos in idxs:
                if is_diag[pos]:
                    op_mat_safe[pos] = last_op_row
                else:
                    last_op_row = op_mat[pos]
        # Exclude current diagnostic event's discharge C-rate/duration proxy; use lag1 operational info + cum history
        extra = [cum_ah, cum_hr, cum_rest, lag1_qp, lag1_dv]
        if allow_diagnostic_updates or feature_mode == "local_ref":
            extra.extend([q_last, ah_since, has_seen])
        X = np.column_stack([op_mat_safe, *extra])

    y = pd.to_numeric(df_sorted.get("q_true_ah", np.nan), errors="coerce").to_numpy(dtype=float)
    return X, y


class _BaseTabularEstimator:
    name: str = "base_tabular"
    feature_mode: str = "lagged"

    def __init__(self, allow_diagnostic_updates: bool = True, seed: int = 42) -> None:
        self.allow_diagnostic_updates = allow_diagnostic_updates
        self.seed = seed
        self.q0_prior_: float = 2.0
        self.rate_offset_b1_: float = 0.0
        self.residual_std_: float = 0.03
        self.model = None

    def _fit_priors(self, train_df: pd.DataFrame) -> None:
        diag0 = train_df[(train_df["event_code"] == 0) & train_df["q_true_ah"].notna()]
        if not diag0.empty:
            firsts = diag0.sort_values("event_seq_index").groupby("physical_cell_id").first()["q_true_ah"]
            self.q0_prior_ = float(firsts.mean())
        # Fit additive C-rate bridge ONLY from training cells having both e=0 and e=1
        dc_list, res_list = [], []
        for _, cg in train_df[train_df["event_code"].isin([0, 1]) & train_df["q_true_ah"].notna()].groupby("physical_cell_id"):
            c0 = cg[cg["event_code"] == 0]
            c1 = cg[cg["event_code"] == 1]
            if not c0.empty and not c1.empty:
                mean_q0 = float(c0["q_integrated_dis_ah"].mean())
                for _, r1 in c1.iterrows():
                    dc = float(r1.get("discharge_c_rate", 1.0) - 1.0)
                    if abs(dc) > 1e-4:
                        dc_list.append(dc)
                        res_list.append(float(r1["q_integrated_dis_ah"] - mean_q0))
        if len(dc_list) >= 3 and np.mean(np.square(dc_list)) > 1e-4:
            self.rate_offset_b1_ = float(np.dot(dc_list, res_list) / (np.dot(dc_list, dc_list) + 1e-2))

    def fit(self, train_df: pd.DataFrame) -> _BaseTabularEstimator:
        self._fit_priors(train_df)
        X, y = _prepare_causal_tabular_matrix(
            train_df,
            feature_mode=self.feature_mode,
            allow_diagnostic_updates=self.allow_diagnostic_updates,
            q0_prior=self.q0_prior_,
            rate_offset_b1=self.rate_offset_b1_,
        )
        mask = np.isfinite(y)
        self.model.fit(X[mask], y[mask])
        preds = self.model.predict(X[mask])
        self.residual_std_ = float(max(np.std(y[mask] - preds), 0.01))
        return self

    def predict_df(self, test_df: pd.DataFrame) -> dict[str, CellOnlinePrediction]:
        df_s = test_df.sort_values(["physical_cell_id", "event_seq_index"]).reset_index(drop=True)
        X, _ = _prepare_causal_tabular_matrix(
            df_s,
            feature_mode=self.feature_mode,
            allow_diagnostic_updates=self.allow_diagnostic_updates,
            q0_prior=self.q0_prior_,
            rate_offset_b1=self.rate_offset_b1_,
        )
        yhat = self.model.predict(X)
        out: dict[str, CellOnlinePrediction] = {}
        for cid, grp in df_s.groupby("physical_cell_id", sort=False):
            idx = grp.index.to_numpy()
            qh = np.asarray(yhat[idx], dtype=float)
            sd = np.full(len(idx), self.residual_std_, dtype=float)
            out[str(cid)] = CellOnlinePrediction(
                physical_cell_id=str(cid),
                q_hat_ah=qh,
                q_hat_std_ah=sd,
                p_filter_var=sd ** 2,
                epistemic_var=np.zeros(len(idx), dtype=float),
                r_hat=np.zeros(len(idx), dtype=float),
                eta_hat=np.zeros(len(idx), dtype=float),
                log_lik=np.zeros(len(idx), dtype=float),
            )
        return out


class AgeThroughputLinearBaseline(_BaseTabularEstimator):
    """Group 3 hard gate: purely cumulative Ah & elapsed-time Ridge regression."""

    name = "age_throughput_linear"
    feature_mode = "age_only"

    def __init__(self, allow_diagnostic_updates: bool = True, alpha: float = 10.0) -> None:
        super().__init__(allow_diagnostic_updates=allow_diagnostic_updates)
        self.model = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("reg", Ridge(alpha=alpha)),
            ]
        )


class LaggedTabularBaseline(_BaseTabularEstimator):
    """Group 4: Causal lagged tabular Ridge or HistGradientBoosting."""

    feature_mode = "lagged"

    def __init__(self, backend: str = "ridge", allow_diagnostic_updates: bool = True, seed: int = 42) -> None:
        super().__init__(allow_diagnostic_updates=allow_diagnostic_updates, seed=seed)
        self.backend = backend
        self.name = f"lagged_tabular_{backend}"
        if backend == "hgb":
            self.model = HistGradientBoostingRegressor(max_depth=4, max_iter=150, learning_rate=0.06, random_state=seed)
        else:
            self.model = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=25.0)),
                ]
            )


class LocalReferenceRFBaseline(_BaseTabularEstimator):
    """Group 5: Local-reference Random Forest baseline."""

    name = "local_ref_rf"
    feature_mode = "local_ref"

    def __init__(self, allow_diagnostic_updates: bool = True, seed: int = 42) -> None:
        super().__init__(allow_diagnostic_updates=allow_diagnostic_updates, seed=seed)
        self.model = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("rf", RandomForestRegressor(n_estimators=100, max_depth=8, min_samples_leaf=3, random_state=seed, n_jobs=1)),
            ]
        )


class OfflineInterpLeakageComparator(LaggedTabularBaseline):
    """Exploratory leakage-demo baseline trained on offline piecewise-interpolated pseudo-labels.

    WARNING: Strictly tagged EXPLORATORY_LEAKAGE_DEMO; demonstrates v1 non-causal trap and NEVER used as causal evidence.
    """

    name = "offline_interp_comparator"
    is_exploratory_leakage_demo = True

    def fit(self, train_df: pd.DataFrame) -> OfflineInterpLeakageComparator:
        self._fit_priors(train_df)
        df_s = train_df.sort_values(["physical_cell_id", "event_seq_index"]).copy()
        # Deliberately non-causal offline linear interpolation across ALL events (modeling v1 defect!)
        df_s["q_interp_noncausal"] = df_s.groupby("physical_cell_id")["q_true_ah"].transform(
            lambda s: s.interpolate(method="linear", limit_direction="both")
        )
        X, _ = _prepare_causal_tabular_matrix(
            df_s,
            feature_mode="lagged",
            allow_diagnostic_updates=self.allow_diagnostic_updates,
            q0_prior=self.q0_prior_,
        )
        y_imp = df_s["q_interp_noncausal"].to_numpy(dtype=float)
        mask = np.isfinite(y_imp)
        self.model.fit(X[mask], y_imp[mask])
        preds = self.model.predict(X[mask])
        self.residual_std_ = float(max(np.std(y_imp[mask] - preds), 0.01))
        return self
