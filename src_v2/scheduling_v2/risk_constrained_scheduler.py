"""Section 9 + Gates 3-5: Multi-Step Knee-Aware Risk-Constrained Sequential Scheduler & Fair Baselines."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .estimators_v2 import BaseEstimatorV2, CausalBeliefV2, norm_cdf_scalar
from .manifest_and_data import CausalCellTrajectoryV2
from ..scheduling.dr_vio import (
    _STD_NORM_W,
    _STD_NORM_Z,
    DiagnosticCostConfig,
    bayes_decision_risk,
    expected_posterior_risk,
)


@dataclass(frozen=True)
class SequentialRiskConfig:
    """Preregistered multi-step knee-aware risk-constrained configuration."""

    h_crit: float = 0.80
    c_fs: float = 12.0
    c_fa: float = 2.0
    c_full_rpt: float = 0.35
    c_quick_test: float = 0.08
    dur_full_hr: float = 3.5
    dur_quick_hr: float = 0.25
    horizon_H: int = 3
    gamma_disc: float = 0.90
    risk_epsilon: float = 0.04         # Pre-specified H-step crossing probability limit rho_t(H) <= epsilon
    max_blind_steps_base: float = 8.0  # Health-scaled blind exposure guard (prevents multi-year JU325 blind gaps)
    alpha_target: float = 0.05
    aci_step_gamma: float = 0.08
    p_audit_quota: float = 0.05
    queue_shadow_lambda: float = 0.12


@dataclass
class DebiasedACIState:
    """Gate 4 selection-bias-aware Adaptive Conformal Inference state with IPW residual logging."""

    scale_s: float = 1.0
    alpha_target: float = 0.05
    gamma: float = 0.08
    min_scale: float = 0.60
    max_scale: float = 3.00
    ipw_cov_num: float = 0.0
    ipw_cov_den: float = 0.0

    def update(self, y_true: float, mu_pred: float, sigma_raw: float, propensity: float = 1.0, weight_ipw: bool = True) -> float:
        sig = max(float(sigma_raw), 1e-4)
        covered = abs(float(y_true) - float(mu_pred)) <= 1.96 * self.scale_s * sig
        err = 0.0 if covered else 1.0
        w = float(np.clip(1.0 / max(propensity, 0.02), 1.0, 10.0)) if weight_ipw else 1.0
        self.ipw_cov_num += w * (1.0 if covered else 0.0)
        self.ipw_cov_den += w
        # Effective normalized step bounds instability from high inverse-propensity audit draws
        step_w = min(w, 3.0)
        self.scale_s = float(np.clip(self.scale_s * np.exp(self.gamma * step_w * (err - self.alpha_target)), self.min_scale, self.max_scale))
        return self.scale_s

    @property
    def debiased_coverage(self) -> float:
        return float(self.ipw_cov_num / self.ipw_cov_den) if self.ipw_cov_den > 0 else float("nan")


def _expected_h_step_post_crossing_risk(
    mu: float,
    sigma: float,
    sigma_obs: float,
    rate_abs: float,
    future_d: np.ndarray,
    est: BaseEstimatorV2,
    h_crit: float,
) -> float:
    """Vectorized preposterior E_z[rho_t(H) | a, z] using 21-pt Gauss-Hermite quadrature."""
    from scipy.special import erf

    s2 = max(sigma ** 2, 1e-10)
    r2 = max(sigma_obs ** 2, 1e-10)
    w = s2 / (s2 + r2)
    post_sd = float(np.sqrt(max((1.0 - w) * s2, 1e-10)))
    shift_sd = float(np.sqrt(max(w * s2, 0.0)))
    mu_p = mu + shift_sd * _STD_NORM_Z  # shape (21,)

    cum_d = np.cumsum(np.maximum(future_d, 1e-4))  # shape (H,)
    kp = est.knee_prior
    knee_w = np.clip((kp.knee_h_threshold + 0.03 - mu_p) / 0.08, 0.10, 1.0)  # (21,)
    eff_rate = max(abs(rate_abs), kp.normal_drift_per_d) + knee_w * kp.knee_accel_per_d  # (21,)
    sig_rate = kp.sigma_normal_per_sqrt_d + knee_w * (kp.sigma_knee_per_sqrt_d - kp.sigma_normal_per_sqrt_d)  # (21,)

    # Broadcast over (21, H) + step 0
    mu_mat = mu_p[:, None] - eff_rate[:, None] * cum_d[None, :]
    sig_mat = np.sqrt(np.maximum((post_sd ** 2) + (sig_rate[:, None] ** 2) * cum_d[None, :], 1e-7))
    p_steps = 0.5 * (1.0 + erf((h_crit - mu_mat) / (np.sqrt(2.0) * sig_mat)))
    p_zero = 0.5 * (1.0 + erf((h_crit - mu_p) / (np.sqrt(2.0) * post_sd)))
    max_p = np.maximum(p_zero, np.max(p_steps, axis=1))
    return float(np.sum(_STD_NORM_W * max_p))


def _select_mkr_rcs_action(
    pred: CausalBeliefV2,
    sigma_eff: float,
    sigma_quick: float,
    sigma_full: float,
    future_d_causal: np.ndarray,
    steps_since_full: int,
    cum_risk_excess: float,
    est: BaseEstimatorV2,
    has_quick: bool,
    cfg: SequentialRiskConfig,
    queue_load: float = 0.0,
    include_queue_cost: bool = False,
) -> tuple[str, float, float]:
    """Core Section 9 constrained sequential diagnostic selector.

    Returns (selected_action, rho_defer, eff_epsilon).
    """
    # Tighter risk threshold when cumulative excess risk > 0 (enforces cumulative trajectory budget)
    budget_mult = float(np.clip(1.0 - 0.5 * cum_risk_excess, 0.35, 1.15))
    eps_eff = cfg.risk_epsilon * budget_mult

    # 1. Compute multi-step H-horizon failure probability rho_t(H) under defer vs quick vs full
    rho_defer = est.knee_prior.multi_step_crossing_prob(pred.h_hat, sigma_eff, pred.local_fade_rate_abs, future_d_causal, cfg.h_crit)
    rho_full = _expected_h_step_post_crossing_risk(pred.h_hat, sigma_eff, sigma_full, pred.local_fade_rate_abs, future_d_causal, est, cfg.h_crit)
    rho_quick = (
        _expected_h_step_post_crossing_risk(pred.h_hat, sigma_eff, sigma_quick, pred.local_fade_rate_abs, future_d_causal, est, cfg.h_crit)
        if has_quick
        else 1.0
    )

    # 2. Health-conditioned maximum blind-step guard (prevents multi-year JU325 gaps near knees)
    health_margin = float(np.clip((pred.h_hat - cfg.h_crit) / 0.14, 0.25, 1.75))
    max_blind = cfg.max_blind_steps_base * health_margin
    defer_feasible = (rho_defer <= eps_eff) and (steps_since_full < max_blind)

    # 3. Compute H-step expected Bayes risk + test cost + queue shadow price for each action
    cum_d = np.cumsum(future_d_causal)
    r_defer = 0.0
    r_quick_tot = 0.0
    r_full_tot = 0.0
    for k, d_k in enumerate(cum_d):
        disc = cfg.gamma_disc ** k
        sig_k = float(np.sqrt(sigma_eff ** 2 + (est.knee_prior.sigma_normal_per_sqrt_d ** 2) * d_k))
        mu_k = pred.h_hat - max(pred.local_fade_rate_abs, est.knee_prior.normal_drift_per_d) * d_k
        r_defer += disc * bayes_decision_risk(mu_k, sig_k, cfg.h_crit, cfg.c_fs, cfg.c_fa)
        r_full_tot += disc * expected_posterior_risk(mu_k, sig_k, sigma_full, cfg.h_crit, cfg.c_fs, cfg.c_fa)
        if has_quick:
            r_quick_tot += disc * expected_posterior_risk(mu_k, sig_k, sigma_quick, cfg.h_crit, cfg.c_fs, cfg.c_fa)

    q_pen_full = cfg.queue_shadow_lambda * queue_load if include_queue_cost else 0.0
    q_pen_quick = cfg.queue_shadow_lambda * queue_load * (cfg.dur_quick_hr / max(cfg.dur_full_hr, 0.1)) if include_queue_cost else 0.0

    j_defer = r_defer
    j_full = r_full_tot + cfg.c_full_rpt + q_pen_full
    j_quick = (r_quick_tot + cfg.c_quick_test + q_pen_quick) if has_quick else 1e9

    if defer_feasible:
        cands = {"defer": j_defer, "full_rpt": j_full}
        if has_quick:
            cands["quick_test"] = j_quick
        best = min(cands.items(), key=lambda kv: kv[1])[0]
        return best, rho_defer, eps_eff

    # Defer violated risk constraint or blind guard! Choose cheapest feasible mitigation
    if has_quick and (rho_quick <= eps_eff * 1.10) and (pred.h_hat > cfg.h_crit + 0.025):
        # Quick diagnostic check resolves uncertainty cheaply when battery isn't trivially failing
        return "quick_test", rho_defer, eps_eff
    return "full_rpt", rho_defer, eps_eff


@dataclass
class FairBaselineParams:
    """Parameters across all 7 fair baseline families & Pareto sweeps."""

    fixed_step_period: int = 5
    fixed_ah_period: float = 20.0
    delta_q_threshold: float = 0.03        # Wikner & Lesser capacity-change trigger
    sigma_threshold: float = 0.022
    optimised_risk_threshold: float = 0.25
    random_full_prob: float = 0.15
    random_quick_prob: float = 0.0
    use_aci: bool = True
    use_audit_quota: bool = True
    use_ipw_aci: bool = True


@dataclass
class ReplayOutcomeV2:
    physical_cell_id: str
    cohort: str
    estimator: str
    policy: str
    epsilon_or_param: float
    n_opportunities: int
    n_full_rpt: int
    n_quick_test: int
    n_defer: int
    full_rpt_rate: float
    quick_test_rate: float
    mean_step_test_cost: float
    mean_step_decision_loss: float
    mean_step_combined_cost: float
    false_safe_rate: float
    false_alarm_rate: float
    bay_hours_per_cell: float
    mae_soh: float
    cov95_calibrated: float
    ipw_debiased_cov95: float
    n_audit_draws: int


def replay_cell_v2(
    traj: CausalCellTrajectoryV2,
    est: BaseEstimatorV2,
    policy: str,
    cfg: SequentialRiskConfig,
    bpar: FairBaselineParams,
    param_tag: float = 0.0,
    seed: int = 42,
    include_queue_cost: bool = False,
) -> ReplayOutcomeV2:
    """Strictly causal v2 replay enforcing zero future-horizon leaks, fair actions, & IPW audits."""
    rng = np.random.default_rng(seed + (abs(hash(traj.physical_cell_id)) % 100000))
    st = est.init_state(traj)
    aci = DebiasedACIState(alpha_target=cfg.alpha_target, gamma=cfg.aci_step_gamma)

    T = len(traj.h_true)
    D = st["D"]
    n_full, n_quick, n_defer, n_audit = 0, 0, 0, 0
    tot_test_cost, tot_dec_loss, bay_hours = 0.0, 0.0, 0.0
    false_safe, false_alarm = 0, 0
    abs_errs, cov_hits = [], []

    last_full_t = 0
    last_full_ah = float(traj.cum_ah_norm[0])
    last_full_h = float(traj.h_true[0])
    recent_d_steps: list[float] = []
    cum_risk_excess = 0.0

    for t in range(T):
        pred = est.predict_before_action(st, traj, t)
        if policy in ("mkr_rcs", "mkr_rcs_queue") and bpar.use_aci:
            sig_eff = pred.sigma * aci.scale_s
        else:
            sig_eff = pred.sigma

        if t >= 1:
            recent_d_steps.append(max(float(D[t] - D[t - 1]), 1e-4))
            abs_errs.append(abs(float(traj.h_true[t]) - pred.h_hat))
            cov_hits.append(1.0 if abs(float(traj.h_true[t]) - pred.h_hat) <= 1.96 * sig_eff else 0.0)

        # Strictly causal recent exposure step size for H-step horizon projection
        mean_recent_d = float(np.mean(recent_d_steps[-3:])) if recent_d_steps else est.knee_prior.median_step_d
        need_quick_sig = traj.has_quick_test and policy in ("mkr_rcs", "mkr_rcs_queue", "myopic_1step_voi")
        if need_quick_sig:
            _, sig_q_obs = est.quick_model.predict_quick_params(traj, t, float(D[t]))
        else:
            sig_q_obs = 0.12
        sig_f_obs = float(traj.rpt_repeat_sd_rel)

        # Independent audit draw BEFORE deterministic decision (records exact propensity)
        u_audit = rng.random()
        audit_fired = False
        propensity = 1.0

        if t == 0:
            action = "full_rpt"
        else:
            if policy == "fixed_time":
                action = "full_rpt" if (t - last_full_t) >= bpar.fixed_step_period else "defer"
            elif policy == "fixed_ah_throughput":
                action = "full_rpt" if (traj.cum_ah_norm[t] - last_full_ah) >= bpar.fixed_ah_period else "defer"
            elif policy == "capacity_change_trigger":
                # Loss-increment trigger since last verified RPT (Wikner & Lesser style)
                action = "full_rpt" if (last_full_h - pred.h_hat) >= bpar.delta_q_threshold else "defer"
            elif policy == "uncertainty_threshold":
                action = "full_rpt" if sig_eff >= bpar.sigma_threshold else "defer"
            elif policy == "optimised_maintenance":
                rk = bayes_decision_risk(pred.h_hat, sig_eff, cfg.h_crit, cfg.c_fs, cfg.c_fa)
                action = "full_rpt" if rk >= bpar.optimised_risk_threshold else "defer"
            elif policy == "myopic_1step_voi":
                dc = DiagnosticCostConfig(h_crit=cfg.h_crit, c_fs=cfg.c_fs, c_fa=cfg.c_fa, c_full_rpt=cfg.c_full_rpt, c_quick_test=cfg.c_quick_test)
                from ..scheduling.dr_vio import compute_action_voi

                vo = compute_action_voi(pred.h_hat, sig_eff, sig_q_obs, sig_f_obs, dc)
                cands = {"defer": vo["voi_defer"], "full_rpt": vo["voi_full"]}
                if traj.has_quick_test:
                    cands["quick_test"] = vo["voi_quick"]
                action = max(cands.items(), key=lambda kv: kv[1])[0]
            elif policy == "random_matched_budget":
                r = rng.random()
                if r < bpar.random_full_prob:
                    action = "full_rpt"
                elif traj.has_quick_test and r < (bpar.random_full_prob + bpar.random_quick_prob):
                    action = "quick_test"
                else:
                    action = "defer"
            elif policy in ("mkr_rcs", "mkr_rcs_queue"):
                q_load = 0.45 + 0.45 * np.sin(0.9 * t + (abs(hash(traj.physical_cell_id)) % 7)) if include_queue_cost else 0.0
                det_act, rho_def, eps_eff = _select_mkr_rcs_action(
                    pred=pred,
                    sigma_eff=sig_eff,
                    sigma_quick=sig_q_obs,
                    sigma_full=sig_f_obs,
                    future_d_causal=np.full(cfg.horizon_H, mean_recent_d, dtype=float),
                    steps_since_full=(t - last_full_t),
                    cum_risk_excess=cum_risk_excess,
                    est=est,
                    has_quick=traj.has_quick_test,
                    cfg=cfg,
                    queue_load=q_load,
                    include_queue_cost=include_queue_cost,
                )
                if bpar.use_audit_quota and det_act != "full_rpt" and u_audit < cfg.p_audit_quota:
                    action = "full_rpt"
                    audit_fired = True
                    propensity = cfg.p_audit_quota
                else:
                    action = det_act
                    propensity = 1.0 if det_act == "full_rpt" else 1.0

                # Track realized vs allowed trajectory risk budget
                if action == "defer":
                    cum_risk_excess = max(cum_risk_excess + (rho_def - cfg.risk_epsilon), -0.5 * cfg.risk_epsilon)
                else:
                    cum_risk_excess = max(cum_risk_excess - 0.5 * cfg.risk_epsilon, -0.5 * cfg.risk_epsilon)
            else:
                raise ValueError(f"Unknown policy: {policy}")

        # Execute diagnostic observation strictly AFTER action selection
        if action in ("quick_test", "full_rpt"):
            est.observe_diagnostic(st, traj, t, action)
            post_pred = est.predict_before_action(st, traj, t)
            post_sig = post_pred.sigma * (aci.scale_s if (policy in ("mkr_rcs", "mkr_rcs_queue") and bpar.use_aci) else 1.0)
        else:
            post_pred, post_sig = pred, sig_eff

        if t >= 1:
            if action == "full_rpt":
                n_full += 1
                tot_test_cost += cfg.c_full_rpt
                bay_hours += cfg.dur_full_hr
                last_full_t = t
                last_full_ah = float(traj.cum_ah_norm[t])
                last_full_h = float(traj.h_true[t])
                if audit_fired:
                    n_audit += 1
                if policy in ("mkr_rcs", "mkr_rcs_queue") and bpar.use_aci:
                    aci.update(float(traj.h_true[t]), pred.h_hat, pred.sigma, propensity=propensity, weight_ipw=bpar.use_ipw_aci)
            elif action == "quick_test":
                n_quick += 1
                tot_test_cost += cfg.c_quick_test
                bay_hours += cfg.dur_quick_hr
            else:
                n_defer += 1

            # Decision loss against ground truth h_true[t]
            p_fail = norm_cdf_scalar((cfg.h_crit - post_pred.h_hat) / max(post_sig, 1e-5))
            d_field = 1 if (action == "full_rpt" and traj.h_true[t] <= cfg.h_crit) else (1 if cfg.c_fs * p_fail >= cfg.c_fa * (1.0 - p_fail) else 0)
            is_fail = float(traj.h_true[t]) <= cfg.h_crit
            if is_fail and d_field == 0:
                false_safe += 1
                tot_dec_loss += cfg.c_fs
            elif (not is_fail) and d_field == 1:
                false_alarm += 1
                tot_dec_loss += cfg.c_fa

    n_op = max(T - 1, 1)
    return ReplayOutcomeV2(
        physical_cell_id=traj.physical_cell_id,
        cohort=traj.cohort,
        estimator=est.name,
        policy=policy,
        epsilon_or_param=float(param_tag),
        n_opportunities=n_op,
        n_full_rpt=n_full,
        n_quick_test=n_quick,
        n_defer=n_defer,
        full_rpt_rate=float(n_full / n_op),
        quick_test_rate=float(n_quick / n_op),
        mean_step_test_cost=float(tot_test_cost / n_op),
        mean_step_decision_loss=float(tot_dec_loss / n_op),
        mean_step_combined_cost=float((tot_test_cost + tot_dec_loss) / n_op),
        false_safe_rate=float(false_safe / n_op),
        false_alarm_rate=float(false_alarm / n_op),
        bay_hours_per_cell=float(bay_hours),
        mae_soh=float(np.mean(abs_errs)) if abs_errs else 0.0,
        cov95_calibrated=float(np.mean(cov_hits)) if cov_hits else 1.0,
        ipw_debiased_cov95=aci.debiased_coverage if aci.ipw_cov_den > 0 else float(np.mean(cov_hits) if cov_hits else 1.0),
        n_audit_draws=n_audit,
    )
