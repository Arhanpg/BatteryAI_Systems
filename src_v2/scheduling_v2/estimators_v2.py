"""Gate 1 & Gate 2 Fixed Causal Estimators: zero future-horizon leak, OOF cell conformal, & heteroscedastic quick likelihood."""
from __future__ import annotations

from dataclasses import dataclass
from math import erf, sqrt
from typing import Any, Sequence
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .manifest_and_data import CausalCellTrajectoryV2


def norm_cdf_scalar(z: float) -> float:
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


@dataclass
class CausalExposureParamsV2:
    alpha_ah: float = 0.01
    beta_cal: float = 0.001
    gamma_dod: float = 0.0
    kappa_temp: float = 0.03


def compute_causal_exposure_v2(traj: CausalCellTrajectoryV2, p: CausalExposureParamsV2) -> np.ndarray:
    """Strictly causal step exposure increments dD_{i,t} (never touches future trajectory values)."""
    dt_day = np.maximum(traj.delta_t_hr, 0.0) / 24.0
    phi_t = np.exp(np.clip(p.kappa_temp * (traj.temp_c - 25.0), -2.5, 2.5))
    dD = p.alpha_ah * np.maximum(traj.delta_ah_norm, 0.0) + p.beta_cal * phi_t * dt_day + p.gamma_dod * np.maximum(traj.dod_step, 0.0)
    dD[0] = 0.0
    return np.maximum(dD, 0.0)


def fit_causal_exposure_v2(train_trajs: Sequence[CausalCellTrajectoryV2]) -> CausalExposureParamsV2:
    """Fast closed-form bounded ridge fit of non-negative exposure weights on training cells only."""
    rows_x, rows_y = [], []
    for tr in train_trajs:
        dt_day = np.cumsum(np.maximum(tr.delta_t_hr, 0.0) / 24.0)
        d_ah = np.cumsum(np.maximum(tr.delta_ah_norm, 0.0))
        d_dod = np.cumsum(np.maximum(tr.dod_step, 0.0))
        d_t = np.cumsum(np.exp(np.clip(0.03 * (tr.temp_c - 25.0), -2.0, 2.0)) * (np.maximum(tr.delta_t_hr, 0.0) / 24.0))
        fade = np.maximum(1.0 - tr.h_true, 0.0)
        rows_x.append(np.column_stack([d_ah, d_t, d_dod]))
        rows_y.append(fade)
    X = np.vstack(rows_x)
    y = np.concatenate(rows_y)
    # Non-negative ridge solution projected & floor-bounded
    sol = np.linalg.solve(X.T @ X + 1.0 * np.eye(3), X.T @ y)
    w = np.maximum(sol, [1e-5, 1e-5, 0.0])
    return CausalExposureParamsV2(alpha_ah=float(w[0]), beta_cal=float(w[1]), gamma_dod=float(w[2]), kappa_temp=0.03)


class HeteroscedasticQuickModelV2:
    """Gate 2 Observation Model: z_t^(a) = g_a(f_t, D_t, elapsed_t, T_t) + eps_t(x_t).

    Strictly causal: NEVER uses max(elapsed_days) or any future horizon statistics.
    Predicts BOTH mean SOH proxy AND heteroscedastic observation std sigma_quick(x_t).
    """

    def __init__(self, alpha_mean: float = 5.0, alpha_var: float = 15.0) -> None:
        self.alpha_mean = alpha_mean
        self.alpha_var = alpha_var
        self.scaler = StandardScaler()
        self.mean_reg = Ridge(alpha=alpha_mean)
        self.var_reg = Ridge(alpha=alpha_var)
        self.base_sigma_: float = 0.025
        self.missing_ir_penalty_: float = 0.015
        self.ir_avail_col_idx_: int | None = None
        self.oof_metrics_: dict[str, float] = {}

    @staticmethod
    def _causal_row(traj: CausalCellTrajectoryV2, t: int, d_cum_t: float) -> np.ndarray:
        qf = traj.quick_features[t]
        return np.concatenate(
            [
                qf,
                [
                    d_cum_t,
                    float(np.log1p(max(traj.elapsed_days[t], 0.0))),
                    float(traj.temp_c[t]),
                    float(traj.cum_ah_norm[t]),
                ],
            ]
        )

    def _build_matrix(self, traj: CausalCellTrajectoryV2, d_cum: np.ndarray) -> np.ndarray:
        log_day = np.log1p(np.maximum(traj.elapsed_days, 0.0))
        return np.column_stack([traj.quick_features, d_cum, log_day, traj.temp_c, traj.cum_ah_norm])

    def fit(self, train_trajs: Sequence[CausalCellTrajectoryV2], exp_params: CausalExposureParamsV2) -> HeteroscedasticQuickModelV2:
        if not train_trajs or not train_trajs[0].has_quick_test:
            self.base_sigma_ = 0.08
            self.oof_metrics_ = {"enabled": 0.0, "oof_rmse": float("nan"), "oof_bias": float("nan")}
            return self

        if "ir_available" in train_trajs[0].quick_feature_names:
            self.ir_avail_col_idx_ = train_trajs[0].quick_feature_names.index("ir_available")

        X_l, y_l, cid_l = [], [], []
        for idx, tr in enumerate(train_trajs):
            D = np.cumsum(compute_causal_exposure_v2(tr, exp_params))
            X_l.append(self._build_matrix(tr, D))
            y_l.append(tr.h_true)
            cid_l.append(np.full(len(tr.h_true), idx))
        X = np.vstack(X_l)
        y = np.concatenate(y_l)
        cids = np.concatenate(cid_l)

        oof_pred = np.full_like(y, np.nan)
        uniq = np.unique(cids)
        n_folds = min(5, len(uniq))
        if n_folds >= 2:
            for f in np.array_split(uniq, n_folds):
                va = np.isin(cids, f)
                tr_m = ~va
                sc = StandardScaler().fit(X[tr_m])
                md = Ridge(alpha=self.alpha_mean).fit(sc.transform(X[tr_m]), y[tr_m])
                oof_pred[va] = np.clip(md.predict(sc.transform(X[va])), 0.25, 1.06)
        else:
            oof_pred[:] = np.median(y)

        valid = np.isfinite(oof_pred)
        res = y[valid] - oof_pred[valid]
        self.base_sigma_ = float(np.clip(np.std(res, ddof=1) if len(res) > 2 else 0.025, 0.008, 0.09))
        log_sq = np.log(np.clip(res ** 2, 1e-6, 0.05))

        X_sc = self.scaler.fit_transform(X)
        self.mean_reg.fit(X_sc, y)
        self.var_reg.fit(X_sc[valid], log_sq)

        # Cache pure NumPy linear weights for ultra-fast causal scalar evaluation (exact floating parity)
        inv_scale = 1.0 / np.where(self.scaler.scale_ == 0.0, 1.0, self.scaler.scale_)
        self._sc_mean = np.asarray(self.scaler.mean_, dtype=float)
        self._sc_inv = np.asarray(inv_scale, dtype=float)
        self._mw = np.asarray(self.mean_reg.coef_, dtype=float)
        self._mb = float(self.mean_reg.intercept_)
        self._vw = np.asarray(self.var_reg.coef_, dtype=float)
        self._vb = float(self.var_reg.intercept_)

        pred_sig = np.sqrt(np.exp(np.clip(self.var_reg.predict(X_sc[valid]), np.log(0.008 ** 2), np.log(0.10 ** 2))))
        corr_het = float(np.corrcoef(np.abs(res), pred_sig)[0, 1]) if np.std(pred_sig) > 1e-6 else 0.0
        self.oof_metrics_ = {
            "enabled": 1.0,
            "oof_rmse": float(np.sqrt(np.mean(res ** 2))),
            "oof_bias": float(np.mean(res)),
            "base_sigma": self.base_sigma_,
            "heteroscedastic_corr": corr_het if np.isfinite(corr_het) else 0.0,
        }
        return self

    def predict_quick_params(self, traj: CausalCellTrajectoryV2, t: int, d_cum_t: float) -> tuple[float, float]:
        """Causal mean & state-dependent quick-test noise std at step t."""
        if not traj.has_quick_test:
            return float("nan"), 0.12
        x_row = self._causal_row(traj, t, d_cum_t)
        x_sc = (x_row - self._sc_mean) * self._sc_inv
        z = float(np.clip(float(x_sc @ self._mw) + self._mb, 0.25, 1.06))
        log_v = float(x_sc @ self._vw) + self._vb
        sig = float(np.clip(np.sqrt(np.exp(log_v)), 0.008, 0.10))
        if self.ir_avail_col_idx_ is not None and float(traj.quick_features[t, self.ir_avail_col_idx_]) < 0.5:
            sig = float(min(np.sqrt(sig ** 2 + self.missing_ir_penalty_ ** 2), 0.12))
        return z, sig


@dataclass
class KneeHazardPrior:
    """Empirical causal knee/acceleration hazard learned from training-fold trajectories.

    Models section-9 conditional drop across unmonitored gap dD:
      h_{t+k} - h_t = -r * dD_k - kappa_knee(h_t) * dD_k + noise(h_t, dD_k)
    where kappa_knee grows smoothly as health enters the knee region (h_t <= 0.92).
    """

    normal_drift_per_d: float = 0.05
    knee_accel_per_d: float = 0.08
    knee_h_threshold: float = 0.90
    sigma_normal_per_sqrt_d: float = 0.015
    sigma_knee_per_sqrt_d: float = 0.045
    median_step_d: float = 0.05

    @classmethod
    def fit(cls, train_trajs: Sequence[CausalCellTrajectoryV2], exp_params: CausalExposureParamsV2) -> KneeHazardPrior:
        d_steps = []
        rate_norm, rate_knee = [], []
        res_norm, res_knee = [], []
        for tr in train_trajs:
            D = np.cumsum(compute_causal_exposure_v2(tr, exp_params))
            dD = np.maximum(np.diff(D), 1e-4)
            d_steps.extend(dD.tolist())
            # Also examine multi-step gaps (1, 2, 4 steps ahead) for true long-gap hazard calibration
            for lag in (1, 2, 4):
                if len(tr.h_true) <= lag:
                    continue
                for i in range(len(tr.h_true) - lag):
                    gap_d = max(float(D[i + lag] - D[i]), 1e-4)
                    drop = max(float(tr.h_true[i] - tr.h_true[i + lag]), 0.0)
                    r_loc = drop / gap_d
                    if tr.h_true[i] > 0.90:
                        rate_norm.append(r_loc)
                        res_norm.append(drop / np.sqrt(gap_d))
                    else:
                        rate_knee.append(r_loc)
                        res_knee.append(drop / np.sqrt(gap_d))

        norm_r = float(np.clip(np.median(rate_norm) if rate_norm else 0.04, 0.005, 5.0))
        knee_r = float(np.clip(np.quantile(rate_knee, 0.70) if rate_knee else max(1.8 * norm_r, 0.08), norm_r, 8.0))
        accel = max(knee_r - norm_r, 0.25 * norm_r)
        sig_n = float(np.clip(np.quantile(res_norm, 0.75) if res_norm else 0.02, 0.008, 0.5))
        sig_k = float(np.clip(np.quantile(res_knee, 0.85) if res_knee else max(2.0 * sig_n, 0.04), sig_n, 0.8))
        med_d = float(np.clip(np.median(d_steps) if d_steps else 0.05, 1e-4, 2.0))
        return cls(
            normal_drift_per_d=norm_r,
            knee_accel_per_d=accel,
            knee_h_threshold=0.90,
            sigma_normal_per_sqrt_d=sig_n,
            sigma_knee_per_sqrt_d=sig_k,
            median_step_d=med_d,
        )

    def multi_step_crossing_prob(
        self,
        mu: float,
        sigma: float,
        current_rate_abs: float,
        future_d_steps: np.ndarray,
        h_crit: float,
    ) -> float:
        """Compute rho_t(H) = max_{k=1..H} P(h_{t+k} <= h_crit | F_t) including knee hazard."""
        if len(future_d_steps) == 0:
            return norm_cdf_scalar((h_crit - mu) / max(sigma, 1e-5))
        max_p = norm_cdf_scalar((h_crit - mu) / max(sigma, 1e-5))
        cum_d = 0.0
        for d_k in future_d_steps:
            cum_d += max(float(d_k), 1e-4)
            # Soft knee gate: turns on smoothly as mu enters <= 0.92
            knee_w = float(np.clip((self.knee_h_threshold + 0.03 - mu) / 0.08, 0.10, 1.0))
            eff_rate = max(abs(current_rate_abs), self.normal_drift_per_d) + knee_w * self.knee_accel_per_d
            mu_k = mu - eff_rate * cum_d
            sig_rate = self.sigma_normal_per_sqrt_d + knee_w * (self.sigma_knee_per_sqrt_d - self.sigma_normal_per_sqrt_d)
            sig_k = float(np.sqrt(max(sigma ** 2 + (sig_rate ** 2) * cum_d, 1e-7)))
            p_k = norm_cdf_scalar((h_crit - mu_k) / sig_k)
            if p_k > max_p:
                max_p = p_k
        return float(max_p)


@dataclass
class CausalBeliefV2:
    h_hat: float
    sigma: float
    lower_95: float
    upper_95: float
    local_fade_rate_abs: float


class BaseEstimatorV2:
    name: str = "base"

    def __init__(self, h_crit: float = 0.80, seed: int = 42) -> None:
        self.h_crit = float(h_crit)
        self.seed = int(seed)
        self.exp_params = CausalExposureParamsV2()
        self.quick_model = HeteroscedasticQuickModelV2()
        self.knee_prior = KneeHazardPrior()
        self.conformal_n_cal_cells_: int = 0
        self.small_cohort_warning_: bool = False

    def fit(self, train_trajs: Sequence[CausalCellTrajectoryV2]) -> BaseEstimatorV2:
        raise NotImplementedError

    def init_state(self, traj: CausalCellTrajectoryV2) -> dict[str, Any]:
        raise NotImplementedError

    def predict_before_action(self, state: dict[str, Any], traj: CausalCellTrajectoryV2, t: int) -> CausalBeliefV2:
        raise NotImplementedError

    def observe_diagnostic(self, state: dict[str, Any], traj: CausalCellTrajectoryV2, t: int, action: str) -> None:
        raise NotImplementedError


class _FastTree:
    __slots__ = ("f", "t", "l", "r", "v")

    def __init__(self, tr: Any) -> None:
        self.f = tr.feature.tolist()
        self.t = tr.threshold.tolist()
        self.l = tr.children_left.tolist()
        self.r = tr.children_right.tolist()
        self.v = tr.value[:, 0, 0].tolist()


class _FastGBDT:
    """Zero-overhead exact scalar evaluator for fitted sklearn GradientBoostingRegressor."""

    def __init__(self, model: GradientBoostingRegressor) -> None:
        self.base = float(model.init_.constant_[0, 0])
        self.lr = float(model.learning_rate)
        self.trees = [_FastTree(e.tree_) for e in model.estimators_[:, 0]]

    def predict_scalar(self, x_list: list[float]) -> float:
        s = self.base
        lr = self.lr
        for tr in self.trees:
            nid = 0
            f, t, l, r = tr.f, tr.t, tr.l, tr.r
            while l[nid] != -1:
                nid = l[nid] if x_list[f[nid]] <= t[nid] else r[nid]
            s += lr * tr.v[nid]
        return s


# ---------------------------------------------------------------------------
# 1. Fixed GBDT with Proper Cell-Grouped Out-Of-Fold Conformal Calibration
# ---------------------------------------------------------------------------
class OOFConformalGBDTEstimatorV2(BaseEstimatorV2):
    name = "gbdt_oof_conformal"

    def __init__(self, h_crit: float = 0.80, seed: int = 42) -> None:
        super().__init__(h_crit=h_crit, seed=seed)
        self.m_med: GradientBoostingRegressor | None = None
        self.m_lo: GradientBoostingRegressor | None = None
        self.m_hi: GradientBoostingRegressor | None = None
        self._fast_med: _FastGBDT | None = None
        self._fast_lo: _FastGBDT | None = None
        self._fast_hi: _FastGBDT | None = None
        self.oof_conformal_q_mult_: float = 1.0
        self.min_sigma_: float = 0.008
        self.prior_slope_: float = 0.04

    @staticmethod
    def _feat_row(d_now: float, ah_now: float, days_now: float, temp_now: float, d_since: float, h_anc: float, sig_anc: float, slope_anc: float) -> list[float]:
        return [d_now, ah_now, days_now, temp_now, d_since, h_anc, sig_anc, slope_anc, d_since * slope_anc]

    def _build_xy(self, trajs: Sequence[CausalCellTrajectoryV2]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_l, y_l, c_l = [], [], []
        for idx, tr in enumerate(trajs):
            D = np.cumsum(compute_causal_exposure_v2(tr, self.exp_params))
            for stride in (1, 3, 6):
                h_anc, d_anc, sig_anc, slope = float(tr.h_true[0]), float(D[0]), float(tr.rpt_repeat_sd_rel), 0.0
                for t in range(1, len(tr.h_true)):
                    X_l.append(self._feat_row(D[t], tr.cum_ah_norm[t], tr.elapsed_days[t], tr.temp_c[t], D[t] - d_anc, h_anc, sig_anc, slope))
                    y_l.append(float(tr.h_true[t]))
                    c_l.append(idx)
                    if t % stride == 0:
                        dt_d = max(float(D[t] - d_anc), 1e-4)
                        slope = float(np.clip((tr.h_true[t] - h_anc) / dt_d, -8.0, 0.5))
                        h_anc, d_anc, sig_anc = float(tr.h_true[t]), float(D[t]), float(tr.rpt_repeat_sd_rel)
        return np.asarray(X_l, dtype=float), np.asarray(y_l, dtype=float), np.asarray(c_l, dtype=int)

    def fit(self, train_trajs: Sequence[CausalCellTrajectoryV2]) -> OOFConformalGBDTEstimatorV2:
        self.exp_params = fit_causal_exposure_v2(train_trajs)
        self.quick_model.fit(train_trajs, self.exp_params)
        self.knee_prior = KneeHazardPrior.fit(train_trajs, self.exp_params)
        self.prior_slope_ = self.knee_prior.normal_drift_per_d

        n = len(train_trajs)
        self.conformal_n_cal_cells_ = n
        self.small_cohort_warning_ = n < 15

        rng = np.random.default_rng(self.seed)
        X, y, cids = self._build_xy(train_trajs)

        # Bug 4.2 FIXED: true cell-grouped OOF conformal across ALL training cells (NEVER 1 cell!)
        n_folds = min(3, n) if n >= 2 else 1
        cell_scores: list[float] = []
        abs_errs_all: list[float] = []
        if n_folds >= 2:
            perm_cells = rng.permutation(n)
            for fold_cells in np.array_split(perm_cells, n_folds):
                va_m = np.isin(cids, fold_cells)
                tr_m = ~va_m
                X_tr_f, y_tr_f = X[tr_m], y[tr_m]
                if len(X_tr_f) > 2000:
                    sub = rng.choice(len(X_tr_f), size=2000, replace=False)
                    X_tr_f, y_tr_f = X_tr_f[sub], y_tr_f[sub]
                m_m = GradientBoostingRegressor(n_estimators=45, max_depth=4, learning_rate=0.08, random_state=self.seed).fit(X_tr_f, y_tr_f)
                m_l = GradientBoostingRegressor(loss="quantile", alpha=0.025, n_estimators=45, max_depth=4, learning_rate=0.08, random_state=self.seed).fit(X_tr_f, y_tr_f)
                m_h = GradientBoostingRegressor(loss="quantile", alpha=0.975, n_estimators=45, max_depth=4, learning_rate=0.08, random_state=self.seed).fit(X_tr_f, y_tr_f)

                p_m = m_m.predict(X[va_m])
                p_l = m_l.predict(X[va_m])
                p_h = m_h.predict(X[va_m])
                half_w = np.maximum((p_h - p_l) / 2.0, 0.008)
                norm_s = np.abs(y[va_m] - p_m) / half_w
                # Compute cell-level 95th percentile nonconformity score per independent calibration cell!
                for c_id in fold_cells:
                    cm = cids[va_m] == c_id
                    if np.any(cm):
                        cell_scores.append(float(np.quantile(norm_s[cm], 0.90)))
                        abs_errs_all.extend(np.abs(y[va_m][cm] - p_m[cm]).tolist())

        if cell_scores:
            m_cells = len(cell_scores)
            q_lev = min(0.95 * (1.0 + 1.0 / m_cells), 0.995)
            self.oof_conformal_q_mult_ = float(np.clip(np.quantile(cell_scores, q_lev), 0.85, 3.0))
            self.min_sigma_ = float(np.clip(np.std(abs_errs_all) if abs_errs_all else 0.01, 0.006, 0.06))
        else:
            self.oof_conformal_q_mult_ = 1.25
            self.min_sigma_ = 0.015

        X_fin, y_fin = X, y
        if len(X_fin) > 2500:
            sub = rng.choice(len(X_fin), size=2500, replace=False)
            X_fin, y_fin = X_fin[sub], y_fin[sub]
        self.m_med = GradientBoostingRegressor(n_estimators=55, max_depth=4, learning_rate=0.08, random_state=self.seed).fit(X_fin, y_fin)
        self.m_lo = GradientBoostingRegressor(loss="quantile", alpha=0.025, n_estimators=55, max_depth=4, learning_rate=0.08, random_state=self.seed).fit(X_fin, y_fin)
        self.m_hi = GradientBoostingRegressor(loss="quantile", alpha=0.975, n_estimators=55, max_depth=4, learning_rate=0.08, random_state=self.seed).fit(X_fin, y_fin)
        self._fast_med = _FastGBDT(self.m_med)
        self._fast_lo = _FastGBDT(self.m_lo)
        self._fast_hi = _FastGBDT(self.m_hi)
        return self

    def init_state(self, traj: CausalCellTrajectoryV2) -> dict[str, Any]:
        D = np.cumsum(compute_causal_exposure_v2(traj, self.exp_params))
        return {
            "D": D,
            "h_anc": float(traj.h_true[0]),
            "d_anc": float(D[0]),
            "sig_anc": float(traj.rpt_repeat_sd_rel),
            "slope": -self.prior_slope_,
            "last_pred": CausalBeliefV2(float(traj.h_true[0]), 0.01, 0.98, 1.02, self.prior_slope_),
        }

    def predict_before_action(self, state: dict[str, Any], traj: CausalCellTrajectoryV2, t: int) -> CausalBeliefV2:
        D = state["D"]
        if t == 0:
            s0 = float(traj.rpt_repeat_sd_rel)
            h0 = float(traj.h_true[0])
            pred = CausalBeliefV2(h0, s0, h0 - 1.96 * s0, h0 + 1.96 * s0, self.prior_slope_)
            state["last_pred"] = pred
            return pred

        x_list = self._feat_row(
            D[t], traj.cum_ah_norm[t], traj.elapsed_days[t], traj.temp_c[t],
            D[t] - state["d_anc"], state["h_anc"], state["sig_anc"], state["slope"],
        )
        assert self._fast_med is not None and self._fast_lo is not None and self._fast_hi is not None
        mu = float(np.clip(self._fast_med.predict_scalar(x_list), 0.20, 1.06))
        half_w = max(float(self._fast_hi.predict_scalar(x_list) - self._fast_lo.predict_scalar(x_list)) / 2.0, self.min_sigma_) * self.oof_conformal_q_mult_
        sig = float(np.clip(np.sqrt((state["sig_anc"] ** 2) + (half_w / 1.96) ** 2 + self.min_sigma_ ** 2), 0.005, 0.22))
        pred = CausalBeliefV2(mu, sig, mu - 1.96 * sig, mu + 1.96 * sig, abs(state["slope"]))
        state["last_pred"] = pred
        return pred

    def observe_diagnostic(self, state: dict[str, Any], traj: CausalCellTrajectoryV2, t: int, action: str) -> None:
        D = state["D"]
        if action == "full_rpt":
            z, sig = float(traj.h_true[t]), float(traj.rpt_repeat_sd_rel)
        elif action == "quick_test":
            z, sig = self.quick_model.predict_quick_params(traj, t, float(D[t]))
        else:
            return
        dt_d = max(float(D[t] - state["d_anc"]), 1e-4)
        new_slope = float(np.clip((z - state["h_anc"]) / dt_d, -8.0, 0.5))
        if action == "full_rpt":
            state["h_anc"], state["d_anc"], state["sig_anc"] = z, float(D[t]), sig
            state["slope"] = 0.7 * new_slope + 0.3 * state["slope"]
        else:
            p0 = state["last_pred"]
            v_p, v_q = max(p0.sigma ** 2, 1e-6), max(sig ** 2, 1e-6)
            w = v_p / (v_p + v_q)
            state["h_anc"] = float(p0.h_hat + w * (z - p0.h_hat))
            state["d_anc"] = float(D[t])
            state["sig_anc"] = float(np.sqrt(v_p * (1.0 - w)))
            state["slope"] = float(0.4 * new_slope + 0.6 * state["slope"])


# ---------------------------------------------------------------------------
# 2. Matern 3/2 GPR V2 (Causal Exposure)
# ---------------------------------------------------------------------------
class MaternGPRV2(BaseEstimatorV2):
    name = "matern_gpr"

    def __init__(self, h_crit: float = 0.80, seed: int = 42) -> None:
        super().__init__(h_crit=h_crit, seed=seed)
        self.mean_slope_ = -0.05
        self.mean_sqrt_ = 0.0
        self.length_scale_ = 0.3
        self.signal_std_ = 0.06
        self.noise_floor_ = 0.01

    def _prior_mean(self, d: float) -> float:
        return float(1.0 + self.mean_slope_ * d + self.mean_sqrt_ * np.sqrt(max(d, 0.0)))

    def _k(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        dist = np.abs(a[:, None] - b[None, :]) / max(self.length_scale_, 1e-3)
        s3 = np.sqrt(3.0) * dist
        return (self.signal_std_ ** 2) * (1.0 + s3) * np.exp(-s3)

    def fit(self, train_trajs: Sequence[CausalCellTrajectoryV2]) -> MaternGPRV2:
        self.exp_params = fit_causal_exposure_v2(train_trajs)
        self.quick_model.fit(train_trajs, self.exp_params)
        self.knee_prior = KneeHazardPrior.fit(train_trajs, self.exp_params)
        self.conformal_n_cal_cells_ = len(train_trajs)
        self.small_cohort_warning_ = len(train_trajs) < 15

        d_l, f_l = [], []
        for tr in train_trajs:
            d_l.append(np.cumsum(compute_causal_exposure_v2(tr, self.exp_params)))
            f_l.append(tr.h_true - 1.0)
        Dv, Fv = np.concatenate(d_l), np.concatenate(f_l)
        Phi = np.column_stack([Dv, np.sqrt(np.maximum(Dv, 0.0))])
        sol = np.linalg.solve(Phi.T @ Phi + 1e-2 * np.eye(2), Phi.T @ Fv)
        self.mean_slope_ = float(np.clip(sol[0], -5.0, -0.01))
        self.mean_sqrt_ = float(np.clip(sol[1], -0.5, 0.2))
        res = Fv - Phi @ np.array([self.mean_slope_, self.mean_sqrt_])
        sub = np.linspace(0, len(Dv) - 1, min(len(Dv), 250), dtype=int)
        ker = ConstantKernel(0.003, (1e-8, 1.0)) * Matern(0.3, (1e-4, 20.0), nu=1.5) + WhiteKernel(0.0005, (1e-8, 0.2))
        gp = GaussianProcessRegressor(kernel=ker, random_state=self.seed, normalize_y=False).fit(Dv[sub, None], res[sub])
        kf = gp.kernel_
        self.signal_std_ = float(np.clip(np.sqrt(kf.k1.k1.constant_value), 0.015, 0.25))
        self.length_scale_ = float(np.clip(kf.k1.k2.length_scale, 0.01, 10.0))
        self.noise_floor_ = float(np.clip(np.sqrt(kf.k2.noise_level), 0.004, 0.06))
        return self

    def init_state(self, traj: CausalCellTrajectoryV2) -> dict[str, Any]:
        D = np.cumsum(compute_causal_exposure_v2(traj, self.exp_params))
        return {
            "D": D,
            "obs_d": [float(D[0])],
            "obs_y": [float(traj.h_true[0] - self._prior_mean(float(D[0])))],
            "obs_v": [float(max(traj.rpt_repeat_sd_rel, 1e-3) ** 2)],
        }

    def predict_before_action(self, state: dict[str, Any], traj: CausalCellTrajectoryV2, t: int) -> CausalBeliefV2:
        d_now = float(state["D"][t])
        m_now = self._prior_mean(d_now)
        od = np.asarray(state["obs_d"][-30:], dtype=float)
        oy = np.asarray(state["obs_y"][-30:], dtype=float)
        ov = np.asarray(state["obs_v"][-30:], dtype=float)
        K = self._k(od, od) + np.diag(ov + 1e-7)
        ks = self._k(od, np.array([d_now]))[:, 0]
        mu = float(np.clip(m_now + float(ks @ np.linalg.solve(K, oy)), 0.20, 1.06))
        pvar = max((self.signal_std_ ** 2) - float(ks @ np.linalg.solve(K, ks)), 1e-7) + (self.noise_floor_ ** 2) * 0.25
        sig = float(np.clip(np.sqrt(pvar), 0.004, 0.22))
        return CausalBeliefV2(mu, sig, mu - 1.96 * sig, mu + 1.96 * sig, abs(self.mean_slope_))

    def observe_diagnostic(self, state: dict[str, Any], traj: CausalCellTrajectoryV2, t: int, action: str) -> None:
        d_now = float(state["D"][t])
        if action == "full_rpt":
            z, v = float(traj.h_true[t]), float(max(traj.rpt_repeat_sd_rel, 1e-3) ** 2)
        elif action == "quick_test":
            z, sg = self.quick_model.predict_quick_params(traj, t, d_now)
            v = float(sg ** 2)
        else:
            return
        state["obs_d"].append(d_now)
        state["obs_y"].append(z - self._prior_mean(d_now))
        state["obs_v"].append(v)


# ---------------------------------------------------------------------------
# 3. Linear Kalman Drift V2
# ---------------------------------------------------------------------------
class LinearKalmanDriftV2(BaseEstimatorV2):
    name = "kalman_drift"

    def __init__(self, h_crit: float = 0.80, seed: int = 42) -> None:
        super().__init__(h_crit=h_crit, seed=seed)
        self.r0_mean_ = -0.05
        self.r0_std_ = 0.15
        self.q_h_ = 0.015
        self.q_r_ = 0.20

    def fit(self, train_trajs: Sequence[CausalCellTrajectoryV2]) -> LinearKalmanDriftV2:
        self.exp_params = fit_causal_exposure_v2(train_trajs)
        self.quick_model.fit(train_trajs, self.exp_params)
        self.knee_prior = KneeHazardPrior.fit(train_trajs, self.exp_params)
        self.conformal_n_cal_cells_ = len(train_trajs)
        self.small_cohort_warning_ = len(train_trajs) < 15

        slopes, res = [], []
        for tr in train_trajs:
            D = np.cumsum(compute_causal_exposure_v2(tr, self.exp_params))
            span = max(float(D[-1] - D[0]), 1e-4)
            sl = (tr.h_true[-1] - tr.h_true[0]) / span
            slopes.append(sl)
            res.extend(np.abs(np.diff(tr.h_true) - sl * np.diff(D)) / np.sqrt(np.maximum(np.diff(D), 1e-4)))
        self.r0_mean_ = float(np.clip(np.median(slopes), -6.0, -0.01))
        self.r0_std_ = float(np.clip(np.std(slopes) + 0.05, 0.05, 2.0))
        self.q_h_ = float(np.clip(np.sqrt(np.mean(np.square(res))) if res else 0.02, 0.010, 0.20))
        self.q_r_ = float(np.clip(max(0.75 * self.r0_std_, 0.10), 0.10, 1.5))
        return self

    def init_state(self, traj: CausalCellTrajectoryV2) -> dict[str, Any]:
        D = np.cumsum(compute_causal_exposure_v2(traj, self.exp_params))
        return {
            "D": D,
            "x": np.array([float(traj.h_true[0]), self.r0_mean_], dtype=float),
            "P": np.diag([max(traj.rpt_repeat_sd_rel, 1e-3) ** 2, self.r0_std_ ** 2]),
            "last_t": 0,
        }

    def predict_before_action(self, state: dict[str, Any], traj: CausalCellTrajectoryV2, t: int) -> CausalBeliefV2:
        D = state["D"]
        x, P = state["x"].copy(), state["P"].copy()
        if t > state["last_t"]:
            dD = max(float(D[t] - D[state["last_t"]]), 1e-5)
            F = np.array([[1.0, dD], [0.0, 1.0]], dtype=float)
            Q = np.diag([max((self.q_h_ ** 2) * dD, 1e-7), max((self.q_r_ ** 2) * dD, 1e-7)])
            x = F @ x
            P = F @ P @ F.T + Q
            state["x"], state["P"], state["last_t"] = x, P, t
        mu = float(np.clip(x[0], 0.20, 1.06))
        sig = float(np.clip(np.sqrt(max(P[0, 0], 1e-7)), 0.004, 0.25))
        return CausalBeliefV2(mu, sig, mu - 1.96 * sig, mu + 1.96 * sig, abs(float(x[1])))

    def observe_diagnostic(self, state: dict[str, Any], traj: CausalCellTrajectoryV2, t: int, action: str) -> None:
        if action == "full_rpt":
            z, R = float(traj.h_true[t]), float(max(traj.rpt_repeat_sd_rel, 1e-3) ** 2)
        elif action == "quick_test":
            z, sg = self.quick_model.predict_quick_params(traj, t, float(state["D"][t]))
            R = float(sg ** 2)
        else:
            return
        H = np.array([[1.0, 0.0]], dtype=float)
        P, x = state["P"], state["x"]
        S = float((H @ P @ H.T)[0, 0] + R)
        K = (P @ H.T)[:, 0] / max(S, 1e-9)
        state["x"] = x + K * (z - float(x[0]))
        KH = np.outer(K, H[0])
        state["P"] = (np.eye(2) - KH) @ P @ (np.eye(2) - KH).T + R * np.outer(K, K)


# ---------------------------------------------------------------------------
# 4. Corrected EC-SSM Knee-Aware 3-State EKF V2
# ---------------------------------------------------------------------------
class CorrectedECSSMV2(BaseEstimatorV2):
    """Causal 3-state physical EKF [h_eff, z_rate, eta_rec]^T with Huber gating & knee propagation."""

    name = "ec_ssm"

    def __init__(self, h_crit: float = 0.80, seed: int = 42, huber_k: float = 3.0) -> None:
        super().__init__(h_crit=h_crit, seed=seed)
        self.huber_k = huber_k
        self.z_r0_ = -1.5
        self.r0_std_ = 0.40
        self.sig_h_ = 0.012
        self.sig_zr_ = 0.20
        self.sig_eta_ = 0.008
        self.rho_eta_ = 0.70

    def fit(self, train_trajs: Sequence[CausalCellTrajectoryV2]) -> CorrectedECSSMV2:
        self.exp_params = fit_causal_exposure_v2(train_trajs)
        self.quick_model.fit(train_trajs, self.exp_params)
        self.knee_prior = KneeHazardPrior.fit(train_trajs, self.exp_params)
        self.conformal_n_cal_cells_ = len(train_trajs)
        self.small_cohort_warning_ = len(train_trajs) < 15

        rates, resids = [], []
        for tr in train_trajs:
            D = np.cumsum(compute_causal_exposure_v2(tr, self.exp_params))
            span = max(float(D[-1] - D[0]), 1e-4)
            slope = float(np.clip((tr.h_true[0] - tr.h_true[-1]) / span, 0.01, 6.0))
            rates.append(slope)
            dh = np.diff(tr.h_true)
            dd = np.maximum(np.diff(D), 1e-4)
            resids.extend(np.abs(dh + slope * dd) / np.sqrt(dd))
        med_r = float(np.median(rates))
        self.z_r0_ = float(np.log(np.expm1(max(med_r, 0.01))))
        self.r0_std_ = float(np.clip(np.std(np.log(np.expm1(np.clip(rates, 0.01, 6.0)))) + 0.15, 0.15, 1.2))
        self.sig_h_ = float(np.clip(np.quantile(resids, 0.60) if resids else 0.015, 0.006, 0.12))
        self.sig_eta_ = float(np.clip(0.55 * self.sig_h_, 0.003, 0.05))
        self.sig_zr_ = float(np.clip(0.35 * self.r0_std_, 0.08, 0.6))
        return self

    def init_state(self, traj: CausalCellTrajectoryV2) -> dict[str, Any]:
        D = np.cumsum(compute_causal_exposure_v2(traj, self.exp_params))
        return {
            "D": D,
            "x": np.array([float(traj.h_true[0]), self.z_r0_, 0.0], dtype=float),
            "P": np.diag([max(traj.rpt_repeat_sd_rel, 1e-3) ** 2, self.r0_std_ ** 2, self.sig_eta_ ** 2 + 1e-5]),
            "last_t": 0,
        }

    def predict_before_action(self, state: dict[str, Any], traj: CausalCellTrajectoryV2, t: int) -> CausalBeliefV2:
        D = state["D"]
        x, P = state["x"].copy(), state["P"].copy()
        if t > state["last_t"]:
            dD = max(float(D[t] - D[state["last_t"]]), 1e-5)
            z_cl = float(np.clip(x[1], -8.0, 4.0))
            rate = float(np.log1p(np.exp(z_cl)))
            d_r_dz = float(1.0 / (1.0 + np.exp(-z_cl)))
            decay = float(np.exp(-dD / max(0.05, 0.15))) * self.rho_eta_
            x = np.array([x[0] - rate * dD, x[1], decay * x[2]], dtype=float)
            F = np.array([[1.0, -d_r_dz * dD, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, decay]], dtype=float)
            Q = np.diag([max((self.sig_h_ ** 2) * dD, 1e-7), max((self.sig_zr_ ** 2) * dD, 1e-7), max((self.sig_eta_ ** 2) * (1.0 - decay ** 2), 1e-7)])
            P = F @ P @ F.T + Q
            state["x"], state["P"], state["last_t"] = x, P, t

        hv = np.array([1.0, 0.0, 1.0], dtype=float)
        mu = float(np.clip(hv @ x, 0.20, 1.06))
        sig = float(np.clip(np.sqrt(max(hv @ P @ hv, 1e-7)), 0.004, 0.25))
        rate_abs = float(np.log1p(np.exp(float(np.clip(x[1], -8.0, 4.0)))))
        return CausalBeliefV2(mu, sig, mu - 1.96 * sig, mu + 1.96 * sig, rate_abs)

    def observe_diagnostic(self, state: dict[str, Any], traj: CausalCellTrajectoryV2, t: int, action: str) -> None:
        if action == "full_rpt":
            z, R_base = float(traj.h_true[t]), float(max(traj.rpt_repeat_sd_rel, 1e-3) ** 2)
        elif action == "quick_test":
            z, sg = self.quick_model.predict_quick_params(traj, t, float(state["D"][t]))
            R_base = float(sg ** 2)
        else:
            return
        H = np.array([[1.0, 0.0, 1.0]], dtype=float)
        P, x = state["P"], state["x"]
        innov = z - float((H @ x)[0])
        S_nom = float((H @ P @ H.T)[0, 0] + R_base)
        mah = abs(innov) / np.sqrt(max(S_nom, 1e-9))
        R_eff = R_base * (1.0 if mah <= self.huber_k else (mah / self.huber_k) ** 2)
        S = float((H @ P @ H.T)[0, 0] + R_eff)
        K = (P @ H.T)[:, 0] / max(S, 1e-9)
        state["x"] = x + K * innov
        KH = np.outer(K, H[0])
        state["P"] = (np.eye(3) - KH) @ P @ (np.eye(3) - KH).T + R_eff * np.outer(K, K)


def build_estimators_v2(h_crit: float = 0.80, seed: int = 42) -> dict[str, BaseEstimatorV2]:
    return {
        "gbdt_oof_conformal": OOFConformalGBDTEstimatorV2(h_crit=h_crit, seed=seed),
        "matern_gpr": MaternGPRV2(h_crit=h_crit, seed=seed),
        "kalman_drift": LinearKalmanDriftV2(h_crit=h_crit, seed=seed),
        "ec_ssm": CorrectedECSSMV2(h_crit=h_crit, seed=seed),
    }
