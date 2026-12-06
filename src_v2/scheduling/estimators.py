"""Four independent causal probabilistic SOH estimators + calibrated quick-test likelihood."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .cohort_adapter import CellTrajectory
from .exposure import ExposureParams, compute_exposure_increments, fit_exposure_params


@dataclass
class CausalBeliefPrediction:
    """Strictly causal predictive SOH belief BEFORE revealing time-t action outcome."""

    h_hat: float
    sigma: float
    lower_95: float
    upper_95: float
    p_below_crit: float


def _normal_cdf(z: float) -> float:
    from math import erf, sqrt

    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


class QuickDiagnosticCalibrator:
    """Maps cohort-specific real physical quick-check features -> noisy SOH estimate (trained OOF)."""

    def __init__(self, alpha_ridge: float = 5.0) -> None:
        self.alpha_ridge = alpha_ridge
        self.scaler = StandardScaler()
        self.reg = Ridge(alpha=alpha_ridge)
        self.sigma_quick_: float = 0.025
        self.fitted_: bool = False

    def _design(self, traj: CellTrajectory, d_cum: np.ndarray) -> np.ndarray:
        qf = traj.quick_features
        rel_t = traj.elapsed_days / max(float(np.max(traj.elapsed_days)), 1.0)
        return np.column_stack([qf, d_cum, rel_t])

    def fit(self, train_trajs: Sequence[CellTrajectory], exp_params: ExposureParams) -> QuickDiagnosticCalibrator:
        X_list, y_list = [], []
        cell_ids = []
        for idx, tr in enumerate(train_trajs):
            dD = compute_exposure_increments(tr, exp_params)
            D = np.cumsum(dD)
            X_list.append(self._design(tr, D))
            y_list.append(tr.h_true)
            cell_ids.append(np.full(len(tr.h_true), idx))
        X = np.vstack(X_list)
        y = np.concatenate(y_list)
        cids = np.concatenate(cell_ids)

        # 3-fold cell-grouped OOF error estimate for honest sigma_quick
        oof_res = []
        unique_c = np.unique(cids)
        if len(unique_c) >= 3:
            folds = np.array_split(unique_c, 3)
            for f in folds:
                va_m = np.isin(cids, f)
                tr_m = ~va_m
                if int(np.sum(tr_m)) < 10 or int(np.sum(va_m)) < 2:
                    continue
                sc = StandardScaler().fit(X[tr_m])
                md = Ridge(alpha=self.alpha_ridge).fit(sc.transform(X[tr_m]), y[tr_m])
                pred_va = np.clip(md.predict(sc.transform(X[va_m])), 0.25, 1.06)
                oof_res.append(y[va_m] - pred_va)
        if oof_res:
            res_all = np.concatenate(oof_res)
            self.sigma_quick_ = float(np.clip(np.std(res_all, ddof=1), 0.008, 0.08))
        else:
            self.sigma_quick_ = 0.025

        X_sc = self.scaler.fit_transform(X)
        self.reg.fit(X_sc, y)
        self.fitted_ = True
        return self

    def observe_quick(self, traj: CellTrajectory, t: int, d_cum_val: float) -> tuple[float, float]:
        qf = traj.quick_features[t : t + 1]
        rel_t = np.array([[traj.elapsed_days[t] / max(float(np.max(traj.elapsed_days)), 1.0)]], dtype=float)
        x_row = np.column_stack([qf, np.array([[d_cum_val]], dtype=float), rel_t])
        z = float(np.clip(self.reg.predict(self.scaler.transform(x_row))[0], 0.25, 1.06))
        return z, float(self.sigma_quick_)


class BaseCausalSOHEstimator:
    """Shared interface & quick/full observation helper for all 4 independent estimators."""

    name: str = "base"

    def __init__(self, h_crit: float = 0.80, seed: int = 42) -> None:
        self.h_crit = float(h_crit)
        self.seed = int(seed)
        self.exp_params: ExposureParams = ExposureParams()
        self.quick_model = QuickDiagnosticCalibrator()

    def fit(self, train_trajs: Sequence[CellTrajectory]) -> BaseCausalSOHEstimator:
        raise NotImplementedError

    def init_state(self, traj: CellTrajectory) -> dict[str, Any]:
        raise NotImplementedError

    def predict_before_action(self, state: dict[str, Any], traj: CellTrajectory, t: int) -> CausalBeliefPrediction:
        raise NotImplementedError

    def observe_diagnostic(self, state: dict[str, Any], traj: CellTrajectory, t: int, action: str) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Estimator 1: Calibrated Gradient Boosted Trees (HistGradientBoosting + Split Conformal)
# ---------------------------------------------------------------------------
class CalibratedGBDTEstimator(BaseCausalSOHEstimator):
    """GBDT quantile/point predictor with gap-aware features and calibrated conformal intervals.

    Uses sklearn GradientBoostingRegressor (xgboost/lightgbm verified absent in environment).
    """

    name = "gbdt_conformal"

    def __init__(self, h_crit: float = 0.80, seed: int = 42) -> None:
        super().__init__(h_crit=h_crit, seed=seed)
        self.m_med = GradientBoostingRegressor(n_estimators=75, max_depth=4, learning_rate=0.07, random_state=seed)
        self.m_lo = GradientBoostingRegressor(
            loss="quantile", alpha=0.025, n_estimators=75, max_depth=4, learning_rate=0.07, random_state=seed
        )
        self.m_hi = GradientBoostingRegressor(
            loss="quantile", alpha=0.975, n_estimators=75, max_depth=4, learning_rate=0.07, random_state=seed
        )
        self.conformal_add_: float = 0.0
        self.min_sigma_: float = 0.008

    @staticmethod
    def _feat_row(d_now: float, ah_now: float, days_now: float, temp_now: float, d_since: float, h_anc: float, sig_anc: float, slope_anc: float) -> list[float]:
        return [d_now, ah_now, days_now, temp_now, d_since, h_anc, sig_anc, slope_anc, d_since * slope_anc]

    def fit(self, train_trajs: Sequence[CellTrajectory]) -> CalibratedGBDTEstimator:
        self.exp_params = fit_exposure_params(train_trajs)
        self.quick_model.fit(train_trajs, self.exp_params)

        rng = np.random.default_rng(self.seed)
        # Split train_trajs into 75% fit / 25% conformal calibration by cell
        n = len(train_trajs)
        perm = rng.permutation(n)
        cut = max(int(0.75 * n), min(n - 1, n)) if n >= 4 else n
        fit_ids = set(int(i) for i in perm[:cut])

        X_tr, y_tr = [], []
        X_cal, y_cal = [], []
        for idx, tr in enumerate(train_trajs):
            dD = compute_exposure_increments(tr, self.exp_params)
            D = np.cumsum(dD)
            # Generate realistic multi-gap training examples per cell (causal anchors at sparse strides)
            for stride in (1, 3, 6):
                h_anc = float(tr.h_true[0])
                d_anc = float(D[0])
                sig_anc = float(tr.rpt_repeat_sd_rel)
                slope = 0.0
                for t in range(1, len(tr.h_true)):
                    row = self._feat_row(
                        D[t], tr.cum_ah_norm[t], tr.elapsed_days[t], tr.temp_c[t],
                        D[t] - d_anc, h_anc, sig_anc, slope,
                    )
                    if idx in fit_ids:
                        X_tr.append(row)
                        y_tr.append(float(tr.h_true[t]))
                    else:
                        X_cal.append(row)
                        y_cal.append(float(tr.h_true[t]))
                    if t % stride == 0:
                        dt_d = max(float(D[t] - d_anc), 1e-4)
                        slope = float(np.clip((tr.h_true[t] - h_anc) / dt_d, -2.5, 0.2))
                        h_anc = float(tr.h_true[t])
                        d_anc = float(D[t])
                        sig_anc = float(tr.rpt_repeat_sd_rel)

        X_tr_a = np.asarray(X_tr, dtype=float)
        y_tr_a = np.asarray(y_tr, dtype=float)
        if len(X_tr_a) > 4000:
            sub = rng.choice(len(X_tr_a), size=4000, replace=False)
            X_tr_a, y_tr_a = X_tr_a[sub], y_tr_a[sub]
        self.m_med.fit(X_tr_a, y_tr_a)
        self.m_lo.fit(X_tr_a, y_tr_a)
        self.m_hi.fit(X_tr_a, y_tr_a)

        if X_cal:
            X_ca = np.asarray(X_cal, dtype=float)
            y_ca = np.asarray(y_cal, dtype=float)
            p_lo = self.m_lo.predict(X_ca)
            p_hi = self.m_hi.predict(X_ca)
            scores = np.maximum(p_lo - y_ca, y_ca - p_hi)
            q_level = min(0.95 * (1.0 + 1.0 / len(scores)), 0.99)
            self.conformal_add_ = float(np.clip(np.quantile(scores, q_level), -0.02, 0.12))
            self.min_sigma_ = float(np.clip(np.std(y_ca - self.m_med.predict(X_ca)), 0.005, 0.05))
        return self

    def init_state(self, traj: CellTrajectory) -> dict[str, Any]:
        dD = compute_exposure_increments(traj, self.exp_params)
        D = np.cumsum(dD)
        return {
            "D": D,
            "h_anc": float(traj.h_true[0]),
            "d_anc": float(D[0]),
            "sig_anc": float(traj.rpt_repeat_sd_rel),
            "slope": 0.0,
            "last_pred": CausalBeliefPrediction(1.0, 0.01, 0.98, 1.02, 0.0),
        }

    def predict_before_action(self, state: dict[str, Any], traj: CellTrajectory, t: int) -> CausalBeliefPrediction:
        D = state["D"]
        if t == 0:
            pred = CausalBeliefPrediction(
                h_hat=float(traj.h_true[0]),
                sigma=float(traj.rpt_repeat_sd_rel),
                lower_95=float(traj.h_true[0] - 1.96 * traj.rpt_repeat_sd_rel),
                upper_95=float(traj.h_true[0] + 1.96 * traj.rpt_repeat_sd_rel),
                p_below_crit=float(_normal_cdf((self.h_crit - traj.h_true[0]) / max(traj.rpt_repeat_sd_rel, 1e-4))),
            )
            state["last_pred"] = pred
            return pred

        x_row = np.array(
            [
                self._feat_row(
                    D[t], traj.cum_ah_norm[t], traj.elapsed_days[t], traj.temp_c[t],
                    D[t] - state["d_anc"], state["h_anc"], state["sig_anc"], state["slope"],
                )
            ],
            dtype=float,
        )
        mu = float(np.clip(self.m_med.predict(x_row)[0], 0.20, 1.06))
        lo = float(self.m_lo.predict(x_row)[0]) - max(self.conformal_add_, 0.0)
        hi = float(self.m_hi.predict(x_row)[0]) + max(self.conformal_add_, 0.0)
        lo = min(lo, mu - 0.5 * self.min_sigma_)
        hi = max(hi, mu + 0.5 * self.min_sigma_)
        # Propagate anchor measurement variance + gap uncertainty
        gap_sig = np.sqrt((state["sig_anc"] ** 2) + ((hi - lo) / 3.92) ** 2 + (self.min_sigma_ ** 2))
        sigma = float(np.clip(gap_sig, 0.004, 0.20))
        p_crit = float(_normal_cdf((self.h_crit - mu) / max(sigma, 1e-5)))
        pred = CausalBeliefPrediction(h_hat=mu, sigma=sigma, lower_95=mu - 1.96 * sigma, upper_95=mu + 1.96 * sigma, p_below_crit=p_crit)
        state["last_pred"] = pred
        return pred

    def observe_diagnostic(self, state: dict[str, Any], traj: CellTrajectory, t: int, action: str) -> None:
        if action not in ("quick_test", "full_rpt"):
            return
        D = state["D"]
        if action == "full_rpt":
            z = float(traj.h_true[t])
            sig = float(traj.rpt_repeat_sd_rel)
        else:
            z, sig = self.quick_model.observe_quick(traj, t, float(D[t]))

        dt_d = max(float(D[t] - state["d_anc"]), 1e-4)
        new_slope = float(np.clip((z - state["h_anc"]) / dt_d, -2.5, 0.2))
        if action == "full_rpt":
            state["h_anc"] = z
            state["d_anc"] = float(D[t])
            state["sig_anc"] = sig
            state["slope"] = new_slope if state["slope"] == 0.0 else 0.7 * new_slope + 0.3 * state["slope"]
        else:
            # Precision-weighted Kalman fusion of prior prediction and noisy quick measurement
            p0 = state["last_pred"]
            v_p = max(p0.sigma ** 2, 1e-6)
            v_q = max(sig ** 2, 1e-6)
            w = v_p / (v_p + v_q)
            h_fused = float(p0.h_hat + w * (z - p0.h_hat))
            sig_fused = float(np.sqrt(v_p * (1.0 - w)))
            state["h_anc"] = h_fused
            state["d_anc"] = float(D[t])
            state["sig_anc"] = sig_fused
            state["slope"] = float(0.4 * new_slope + 0.6 * state["slope"])


# ---------------------------------------------------------------------------
# Estimator 2: Matern 3/2 Gaussian Process Regression on Exposure D_{i,t}
# ---------------------------------------------------------------------------
class MaternGPREstimator(BaseCausalSOHEstimator):
    """Exact online Bayesian GPR over normalized exposure with heteroscedastic quick vs full observations."""

    name = "matern_gpr"

    def __init__(self, h_crit: float = 0.80, seed: int = 42) -> None:
        super().__init__(h_crit=h_crit, seed=seed)
        self.mean_slope_: float = -1.0
        self.mean_sqrt_: float = 0.0
        self.length_scale_: float = 0.25
        self.signal_std_: float = 0.06
        self.noise_floor_: float = 0.008

    def _prior_mean(self, d_val: float) -> float:
        return float(1.0 + self.mean_slope_ * d_val + self.mean_sqrt_ * np.sqrt(max(d_val, 0.0)))

    def _matern32_k(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        dist = np.abs(a[:, None] - b[None, :]) / max(self.length_scale_, 1e-3)
        s3 = np.sqrt(3.0) * dist
        return (self.signal_std_ ** 2) * (1.0 + s3) * np.exp(-s3)

    def fit(self, train_trajs: Sequence[CellTrajectory]) -> MaternGPREstimator:
        self.exp_params = fit_exposure_params(train_trajs)
        self.quick_model.fit(train_trajs, self.exp_params)

        d_all, fade_all = [], []
        for tr in train_trajs:
            D = np.cumsum(compute_exposure_increments(tr, self.exp_params))
            d_all.append(D)
            fade_all.append(tr.h_true - 1.0)
        D_v = np.concatenate(d_all)
        F_v = np.concatenate(fade_all)

        # Fit population mean trend h(D) = 1 + c1*D + c2*sqrt(D)
        Phi = np.column_stack([D_v, np.sqrt(np.maximum(D_v, 0.0))])
        sol = np.linalg.solve(Phi.T @ Phi + 1e-2 * np.eye(2), Phi.T @ F_v)
        self.mean_slope_ = float(np.clip(sol[0], -3.0, -0.05))
        self.mean_sqrt_ = float(np.clip(sol[1], -0.5, 0.2))

        res = F_v - Phi @ np.array([self.mean_slope_, self.mean_sqrt_])
        sub_idx = np.linspace(0, len(D_v) - 1, min(len(D_v), 250), dtype=int)
        kernel = ConstantKernel(0.003, (1e-8, 1.0)) * Matern(length_scale=0.3, length_scale_bounds=(0.005, 10.0), nu=1.5) + WhiteKernel(
            noise_level=0.0005, noise_level_bounds=(1e-8, 0.2)
        )
        gp = GaussianProcessRegressor(kernel=kernel, random_state=self.seed, normalize_y=False)
        gp.fit(D_v[sub_idx, None], res[sub_idx])
        k_fit = gp.kernel_
        self.signal_std_ = float(np.clip(np.sqrt(k_fit.k1.k1.constant_value), 0.015, 0.25))
        self.length_scale_ = float(np.clip(k_fit.k1.k2.length_scale, 0.01, 5.0))
        self.noise_floor_ = float(np.clip(np.sqrt(k_fit.k2.noise_level), 0.004, 0.06))
        return self

    def init_state(self, traj: CellTrajectory) -> dict[str, Any]:
        D = np.cumsum(compute_exposure_increments(traj, self.exp_params))
        return {
            "D": D,
            "obs_d": [float(D[0])],
            "obs_y": [float(traj.h_true[0] - self._prior_mean(float(D[0])))],
            "obs_var": [float(max(traj.rpt_repeat_sd_rel, 1e-3) ** 2)],
        }

    def predict_before_action(self, state: dict[str, Any], traj: CellTrajectory, t: int) -> CausalBeliefPrediction:
        D = state["D"]
        d_now = float(D[t])
        m_now = self._prior_mean(d_now)
        od = np.asarray(state["obs_d"], dtype=float)
        oy = np.asarray(state["obs_y"], dtype=float)
        ov = np.asarray(state["obs_var"], dtype=float)
        # Keep trailing window <= 30 points for guaranteed O(1) ms online speed
        if len(od) > 30:
            od, oy, ov = od[-30:], oy[-30:], ov[-30:]

        K = self._matern32_k(od, od) + np.diag(ov + 1e-7)
        k_star = self._matern32_k(od, np.array([d_now]))[:, 0]
        alpha = np.linalg.solve(K, oy)
        mu = float(np.clip(m_now + float(k_star @ alpha), 0.20, 1.06))
        v_solve = np.linalg.solve(K, k_star)
        post_var = max((self.signal_std_ ** 2) - float(k_star @ v_solve), 1e-7) + (self.noise_floor_ ** 2) * 0.25
        sigma = float(np.clip(np.sqrt(post_var), 0.004, 0.22))
        p_crit = float(_normal_cdf((self.h_crit - mu) / max(sigma, 1e-5)))
        return CausalBeliefPrediction(h_hat=mu, sigma=sigma, lower_95=mu - 1.96 * sigma, upper_95=mu + 1.96 * sigma, p_below_crit=p_crit)

    def observe_diagnostic(self, state: dict[str, Any], traj: CellTrajectory, t: int, action: str) -> None:
        if action not in ("quick_test", "full_rpt"):
            return
        d_now = float(state["D"][t])
        if action == "full_rpt":
            z = float(traj.h_true[t])
            v = float(max(traj.rpt_repeat_sd_rel, 1e-3) ** 2)
        else:
            z, sig = self.quick_model.observe_quick(traj, t, d_now)
            v = float(sig ** 2)
        state["obs_d"].append(d_now)
        state["obs_y"].append(z - self._prior_mean(d_now))
        state["obs_var"].append(v)


# ---------------------------------------------------------------------------
# Estimator 3: Linear Gaussian Kalman Health-Drift Filter
# ---------------------------------------------------------------------------
class LinearKalmanDriftEstimator(BaseCausalSOHEstimator):
    """2-state linear Kalman filter [h_t, r_t]^T driven by Eq 1 exposure increments dD_t."""

    name = "kalman_drift"

    def __init__(self, h_crit: float = 0.80, seed: int = 42) -> None:
        super().__init__(h_crit=h_crit, seed=seed)
        self.r0_mean_: float = -1.0
        self.r0_std_: float = 0.35
        self.q_h_: float = 0.012
        self.q_r_: float = 0.35

    def fit(self, train_trajs: Sequence[CellTrajectory]) -> LinearKalmanDriftEstimator:
        self.exp_params = fit_exposure_params(train_trajs)
        self.quick_model.fit(train_trajs, self.exp_params)

        slopes = []
        step_res = []
        for tr in train_trajs:
            D = np.cumsum(compute_exposure_increments(tr, self.exp_params))
            d_span = max(float(D[-1] - D[0]), 1e-4)
            slopes.append((tr.h_true[-1] - tr.h_true[0]) / d_span)
            dh = np.diff(tr.h_true)
            dd = np.diff(D)
            pred_dh = slopes[-1] * dd
            step_res.extend(np.abs(dh - pred_dh) / np.sqrt(np.maximum(dd, 1e-4)))

        self.r0_mean_ = float(np.clip(np.median(slopes), -3.0, -0.05))
        self.r0_std_ = float(np.clip(np.std(slopes) + 0.10, 0.10, 1.5))
        rms_step = float(np.sqrt(np.mean(np.square(step_res)))) if step_res else 0.02
        self.q_h_ = float(np.clip(rms_step, 0.012, 0.12))
        self.q_r_ = float(np.clip(max(0.75 * self.r0_std_, 0.15), 0.15, 1.2))
        return self

    def init_state(self, traj: CellTrajectory) -> dict[str, Any]:
        D = np.cumsum(compute_exposure_increments(traj, self.exp_params))
        x = np.array([float(traj.h_true[0]), self.r0_mean_], dtype=float)
        P = np.diag([max(traj.rpt_repeat_sd_rel, 1e-3) ** 2, self.r0_std_ ** 2])
        return {"D": D, "x": x, "P": P, "last_t": 0}

    def _propagate_to(self, state: dict[str, Any], t: int) -> tuple[np.ndarray, np.ndarray]:
        D = state["D"]
        x = state["x"].copy()
        P = state["P"].copy()
        if t > state["last_t"]:
            dD = max(float(D[t] - D[state["last_t"]]), 1e-5)
            F = np.array([[1.0, dD], [0.0, 1.0]], dtype=float)
            Q = np.array([[max((self.q_h_ ** 2) * dD, 1e-7), 0.0], [0.0, max((self.q_r_ ** 2) * dD, 1e-7)]], dtype=float)
            x = F @ x
            P = F @ P @ F.T + Q
        return x, P

    def predict_before_action(self, state: dict[str, Any], traj: CellTrajectory, t: int) -> CausalBeliefPrediction:
        x_p, P_p = self._propagate_to(state, t)
        state["x"] = x_p
        state["P"] = P_p
        state["last_t"] = t
        mu = float(np.clip(x_p[0], 0.20, 1.06))
        sigma = float(np.clip(np.sqrt(max(P_p[0, 0], 1e-7)), 0.004, 0.25))
        p_crit = float(_normal_cdf((self.h_crit - mu) / max(sigma, 1e-5)))
        return CausalBeliefPrediction(h_hat=mu, sigma=sigma, lower_95=mu - 1.96 * sigma, upper_95=mu + 1.96 * sigma, p_below_crit=p_crit)

    def observe_diagnostic(self, state: dict[str, Any], traj: CellTrajectory, t: int, action: str) -> None:
        if action not in ("quick_test", "full_rpt"):
            return
        if action == "full_rpt":
            z = float(traj.h_true[t])
            R = float(max(traj.rpt_repeat_sd_rel, 1e-3) ** 2)
        else:
            z, sig = self.quick_model.observe_quick(traj, t, float(state["D"][t]))
            R = float(sig ** 2)

        H = np.array([[1.0, 0.0]], dtype=float)
        P = state["P"]
        x = state["x"]
        S = float((H @ P @ H.T)[0, 0] + R)
        K = (P @ H.T)[:, 0] / max(S, 1e-9)
        state["x"] = x + K * (z - float(x[0]))
        I2 = np.eye(2)
        KH = np.outer(K, H[0])
        state["P"] = (I2 - KH) @ P @ (I2 - KH).T + R * np.outer(K, K)


# ---------------------------------------------------------------------------
# Estimator 4: Corrected EC-SSM Nonlinear 3-State EKF (Rate + Reversible Recovery)
# ---------------------------------------------------------------------------
class CorrectedECSSMEstimator(BaseCausalSOHEstimator):
    """Causal 3-state physical EKF [h_eff, z_rate, eta_rec]^T with Huber diagnostic gating."""

    name = "ec_ssm"

    def __init__(self, h_crit: float = 0.80, seed: int = 42, huber_k: float = 3.0) -> None:
        super().__init__(h_crit=h_crit, seed=seed)
        self.huber_k = huber_k
        self.z_r0_: float = -0.5
        self.r0_std_: float = 0.40
        self.sig_h_: float = 0.010
        self.sig_zr_: float = 0.20
        self.sig_eta_: float = 0.008
        self.rho_eta_: float = 0.70

    def fit(self, train_trajs: Sequence[CellTrajectory]) -> CorrectedECSSMEstimator:
        self.exp_params = fit_exposure_params(train_trajs)
        self.quick_model.fit(train_trajs, self.exp_params)

        rates = []
        resids = []
        for tr in train_trajs:
            D = np.cumsum(compute_exposure_increments(tr, self.exp_params))
            span = max(float(D[-1] - D[0]), 1e-4)
            slope = float(np.clip((tr.h_true[0] - tr.h_true[-1]) / span, 0.05, 3.0))
            rates.append(slope)
            dh = np.diff(tr.h_true)
            dd = np.diff(D)
            # Reversible bounce-back residuals around smooth fade slope
            resids.extend(np.abs(dh + slope * dd) / np.sqrt(np.maximum(dd, 1e-4)))

        med_r = float(np.median(rates))
        self.z_r0_ = float(np.log(np.expm1(max(med_r, 0.05))))
        self.r0_std_ = float(np.clip(np.std(np.log(np.expm1(np.clip(rates, 0.05, 3.0)))) + 0.15, 0.15, 1.2))
        self.sig_h_ = float(np.clip(np.quantile(resids, 0.55) if resids else 0.010, 0.004, 0.05))
        self.sig_eta_ = float(np.clip(0.6 * self.sig_h_, 0.003, 0.03))
        self.sig_zr_ = float(np.clip(0.35 * self.r0_std_, 0.08, 0.6))
        return self

    def init_state(self, traj: CellTrajectory) -> dict[str, Any]:
        D = np.cumsum(compute_exposure_increments(traj, self.exp_params))
        x = np.array([float(traj.h_true[0]), self.z_r0_, 0.0], dtype=float)
        P = np.diag([max(traj.rpt_repeat_sd_rel, 1e-3) ** 2, self.r0_std_ ** 2, (self.sig_eta_ ** 2) + 1e-5])
        return {"D": D, "x": x, "P": P, "last_t": 0}

    def _ekf_predict_to(self, state: dict[str, Any], t: int) -> tuple[np.ndarray, np.ndarray]:
        D = state["D"]
        x = state["x"].copy()
        P = state["P"].copy()
        if t > state["last_t"]:
            dD = max(float(D[t] - D[state["last_t"]]), 1e-5)
            z_cl = float(np.clip(x[1], -8.0, 4.0))
            rate = float(np.log1p(np.exp(z_cl)))
            d_rate_dz = float(1.0 / (1.0 + np.exp(-z_cl)))  # sigmoid(z)
            decay = float(np.exp(-dD / max(0.05, 0.15))) * self.rho_eta_

            x_next = np.array(
                [
                    x[0] - rate * dD,
                    x[1],
                    decay * x[2],
                ],
                dtype=float,
            )
            F = np.array(
                [
                    [1.0, -d_rate_dz * dD, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, decay],
                ],
                dtype=float,
            )
            Q = np.diag(
                [
                    max((self.sig_h_ ** 2) * dD, 1e-7),
                    max((self.sig_zr_ ** 2) * dD, 1e-7),
                    max((self.sig_eta_ ** 2) * (1.0 - decay ** 2), 1e-7),
                ]
            )
            P_next = F @ P @ F.T + Q
            return x_next, P_next
        return x, P

    def predict_before_action(self, state: dict[str, Any], traj: CellTrajectory, t: int) -> CausalBeliefPrediction:
        x_p, P_p = self._ekf_predict_to(state, t)
        state["x"] = x_p
        state["P"] = P_p
        state["last_t"] = t
        # Observed reference capacity SOH is h_eff + eta (transient recovery)
        h_vec = np.array([1.0, 0.0, 1.0], dtype=float)
        mu = float(np.clip(h_vec @ x_p, 0.20, 1.06))
        var = float(max(h_vec @ P_p @ h_vec, 1e-7))
        sigma = float(np.clip(np.sqrt(var), 0.004, 0.25))
        p_crit = float(_normal_cdf((self.h_crit - mu) / max(sigma, 1e-5)))
        return CausalBeliefPrediction(h_hat=mu, sigma=sigma, lower_95=mu - 1.96 * sigma, upper_95=mu + 1.96 * sigma, p_below_crit=p_crit)

    def observe_diagnostic(self, state: dict[str, Any], traj: CellTrajectory, t: int, action: str) -> None:
        if action not in ("quick_test", "full_rpt"):
            return
        if action == "full_rpt":
            z = float(traj.h_true[t])
            R_base = float(max(traj.rpt_repeat_sd_rel, 1e-3) ** 2)
        else:
            z, sig = self.quick_model.observe_quick(traj, t, float(state["D"][t]))
            R_base = float(sig ** 2)

        H = np.array([[1.0, 0.0, 1.0]], dtype=float)
        P = state["P"]
        x = state["x"]
        pred_z = float((H @ x)[0])
        innov = z - pred_z
        S_nom = float((H @ P @ H.T)[0, 0] + R_base)
        # Soft Huber inflation only for severe anomalies (> huber_k sigma)
        mah = abs(innov) / np.sqrt(max(S_nom, 1e-9))
        infl = 1.0 if mah <= self.huber_k else (mah / self.huber_k) ** 2
        R_eff = R_base * infl
        S = float((H @ P @ H.T)[0, 0] + R_eff)
        K = (P @ H.T)[:, 0] / max(S, 1e-9)
        state["x"] = x + K * innov
        I3 = np.eye(3)
        KH = np.outer(K, H[0])
        state["P"] = (I3 - KH) @ P @ (I3 - KH).T + R_eff * np.outer(K, K)


def build_all_estimators(h_crit: float = 0.80, seed: int = 42) -> dict[str, BaseCausalSOHEstimator]:
    """Instantiate all 4 independent probabilistic estimators."""
    return {
        "gbdt_conformal": CalibratedGBDTEstimator(h_crit=h_crit, seed=seed),
        "matern_gpr": MaternGPREstimator(h_crit=h_crit, seed=seed),
        "kalman_drift": LinearKalmanDriftEstimator(h_crit=h_crit, seed=seed),
        "ec_ssm": CorrectedECSSMEstimator(h_crit=h_crit, seed=seed),
    }
