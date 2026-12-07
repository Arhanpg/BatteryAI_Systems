"""Gate A + Gate C: Joint Path-Crossing Primal-Dual Risk-Constrained Sequential Scheduler & Fair Baselines."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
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


def stable_cell_seed(base_seed: int, cell_id: str) -> int:
    """Audit 4E: Process-independent cryptographic seed derivation (never uses PYTHONHASHSEED)."""
    digest = hashlib.sha256(f"{int(base_seed)}:{cell_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


@dataclass(frozen=True)
class SequentialRiskConfig:
    """Physically scaled, knee-aware chance/primal-dual sequential diagnostic configuration."""

    h_crit: float = 0.80
    c_fs: float = 12.0
    c_fa: float = 2.0
    c_full_rpt: float = 0.35
    c_quick_test: float = 0.08
    c_res_check: float = 0.03
    dur_full_hr: float = 3.5
    dur_quick_hr: float = 0.25
    dur_res_hr: float = 0.05
    horizon_H: int = 3
    gamma_disc: float = 0.90
    risk_epsilon: float = 0.04             # Target trajectory false-safe / crossing risk budget
    knee_model: str = "bayesian_changepoint"  # constant_rate | piecewise_rate | bayesian_changepoint | hidden_state | scenario_mc | dro_moment
    blind_margin_frac: float = 0.45        # Safe physical exposure fraction of remaining SOH margin (h_hat - h_crit) / r_knee
    max_blind_days: float = 365.0          # Physical calendar ceiling (days) before requiring checkup
    max_blind_exposure: float = 0.08       # Physical fade-exposure ceiling (D units ~0.08 SOH-equiv)
    max_blind_steps_base: float = 9999.0   # Legacy field retained for ablation compatibility (disabled when physical guard active)
    use_physical_blind_guard: bool = True
    use_cvar_penalty: bool = True
    cvar_weight: float = 4.0
    lambda_risk_init: float = 12.0         # Initial primal-dual risk multiplier (matches c_fs scale)
    lambda_lr: float = 30.0                # Robbins-Monro dual update step size
    lambda_max: float = 48.0
    alpha_target: float = 0.05
    aci_step_gamma: float = 0.08
    p_audit_quota: float = 0.05
    queue_shadow_lambda: float = 0.12
    allow_res_check: bool = False          # Enable 4th diagnostic action (JU325 Res_SS)


@dataclass
class DebiasedACIState:
    """Gate 4 selection-bias-aware Adaptive Conformal Inference state with IPW residual logging."""

    scale_s: float = 1.0
    alpha_target: float = 0.05
    gamma: float = 0.08
    min_scale: float = 0.65
    max_scale: float = 2.50
    ipw_cov_num: float = 0.0
    ipw_cov_den: float = 0.0

    def update(self, y_true: float, mu_pred: float, sigma_raw: float, propensity: float = 1.0, weight_ipw: bool = True) -> float:
        sig = max(float(sigma_raw), 1e-4)
        covered = abs(float(y_true) - float(mu_pred)) <= 1.96 * self.scale_s * sig
        err = 0.0 if covered else 1.0
        w = float(np.clip(1.0 / max(propensity, 0.02), 1.0, 10.0)) if weight_ipw else 1.0
        self.ipw_cov_num += w * (1.0 if covered else 0.0)
        self.ipw_cov_den += w
        step_w = min(w, 3.0)
        self.scale_s = float(np.clip(self.scale_s * np.exp(self.gamma * step_w * (err - self.alpha_target)), self.min_scale, self.max_scale))
        return self.scale_s

    @property
    def debiased_coverage(self) -> float:
        return float(self.ipw_cov_num / self.ipw_cov_den) if self.ipw_cov_den > 0 else float("nan")


# 9-point Gauss-Hermite quadrature nodes/weights for fast preposterior joint-risk integration
_GH9_X, _GH9_W = np.polynomial.hermite.hermgauss(9)
_GH9_Z = np.sqrt(2.0) * _GH9_X
_GH9_W = _GH9_W / np.sqrt(np.pi)


def _expected_h_step_post_crossing_risk(
    mu: float,
    sigma: float,
    sigma_obs: float,
    rate_abs: float,
    future_d: np.ndarray,
    est: BaseEstimatorV2,
    h_crit: float,
    knee_model: str = "bayesian_changepoint",
    rate_std: float = 0.05,
    cp_prob: float = 0.25,
) -> tuple[float, float]:
    """Vectorized preposterior E_z[rho_joint(H) | a, z] and E_z[CVaR_shortfall | a, z]."""
    s2 = max(sigma ** 2, 1e-10)
    r2 = max(sigma_obs ** 2, 1e-10)
    w = s2 / (s2 + r2)
    post_sd = float(np.sqrt(max((1.0 - w) * s2, 1e-10)))
    shift_sd = float(np.sqrt(max(w * s2, 0.0)))
    mu_p = mu + shift_sd * _GH9_Z

    rhos, cvars = est.knee_prior.joint_path_crossing_risk_batch(
        mu_vec=mu_p,
        sigma=post_sd,
        current_rate_abs=rate_abs,
        future_d_steps=future_d,
        h_crit=h_crit,
        knee_model=knee_model,
        rate_std=rate_std,
        cp_prob=cp_prob,
        n_qmc=64,
    )
    return float(np.sum(_GH9_W * rhos)), float(np.sum(_GH9_W * cvars))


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
    exposure_since_anchor: float = 0.0,
    days_since_anchor: float = 0.0,
    sigma_res: float = 0.12,
    has_res_check: bool = False,
    lambda_dual: float | None = None,
) -> tuple[str, float, float]:
    """Gate A Primal-Dual Joint-Path-Risk Sequential Diagnostic Selector.

    Key mathematical corrections over v1 MK-RCS:
      1. Separates already-retired batteries (d_prior == 1): never forces full RPTs on dead cells unless 1-step VOI > 0.
      2. Uses correlated joint path-crossing probability rho_joint(H) & CVaR shortfall (not marginal max).
      3. Compares actions via Primal-Dual Lagrangian objective J_lambda(a) = cost(a) + risk(a) + lambda * rho_joint(H|a),
         preventing RPT saturation when rho_full ~ rho_defer (no reducible epistemic risk).
      4. Enforces physically scaled blind exposure/calendar guard (exposure_since_anchor, days_since_anchor),
         selecting the cheapest test capable of restoring safety rather than unconditionally firing full_rpt.
    """
    kp = est.knee_prior
    eps_eff = float(np.clip(cfg.risk_epsilon * np.clip(1.0 - 0.5 * cum_risk_excess, 0.40, 1.20), 0.002, 0.25))
    lam = float(lambda_dual) if lambda_dual is not None else float(cfg.lambda_risk_init)

    # 1. Immediate pre-action Bayes decision check
    p_fail_now = norm_cdf_scalar((cfg.h_crit - pred.h_hat) / max(sigma_eff, 1e-5))
    r_now = bayes_decision_risk(pred.h_hat, sigma_eff, cfg.h_crit, cfg.c_fs, cfg.c_fa)
    already_retired = (cfg.c_fs * p_fail_now) >= (cfg.c_fa * (1.0 - p_fail_now))

    # Build available action costs & observation sigmas
    q_pen_full = cfg.queue_shadow_lambda * queue_load if include_queue_cost else 0.0
    q_pen_quick = cfg.queue_shadow_lambda * queue_load * (cfg.dur_quick_hr / max(cfg.dur_full_hr, 0.1)) if include_queue_cost else 0.0
    q_pen_res = cfg.queue_shadow_lambda * queue_load * (cfg.dur_res_hr / max(cfg.dur_full_hr, 0.1)) if include_queue_cost else 0.0

    # If controller ALREADY retires battery now (d_prior = 1), multi-step in-field crossing is moot;
    # test ONLY if 1-step Value of Information against false-alarm retirement justifies test cost!
    if already_retired:
        r_post_full = expected_posterior_risk(pred.h_hat, sigma_eff, sigma_full, cfg.h_crit, cfg.c_fs, cfg.c_fa)
        best_act = "defer"
        best_voi = 0.0
        voi_f = (r_now - r_post_full) - (cfg.c_full_rpt + q_pen_full)
        if voi_f > best_voi:
            best_voi, best_act = voi_f, "full_rpt"
        if has_quick:
            r_post_q = expected_posterior_risk(pred.h_hat, sigma_eff, sigma_quick, cfg.h_crit, cfg.c_fs, cfg.c_fa)
            voi_q = (r_now - r_post_q) - (cfg.c_quick_test + q_pen_quick)
            if voi_q > best_voi:
                best_voi, best_act = voi_q, "quick_test"
        return best_act, float(p_fail_now), eps_eff

    # 2. Battery is currently in-field (d_prior = 0): evaluate joint path-crossing & CVaR across physical horizon
    # Use 1-interval immediate exposure risk + H-step joint path-crossing risk
    rho_defer, cvar_defer, _ = kp.joint_path_crossing_risk(
        mu=pred.h_hat,
        sigma=sigma_eff,
        current_rate_abs=pred.local_fade_rate_abs,
        future_d_steps=future_d_causal,
        h_crit=cfg.h_crit,
        knee_model=cfg.knee_model,
        rate_std=pred.rate_std,
        cp_prob=pred.cp_prob,
        n_qmc=128,
    )
    rho_full, cvar_full = _expected_h_step_post_crossing_risk(
        pred.h_hat, sigma_eff, sigma_full, pred.local_fade_rate_abs, future_d_causal, est, cfg.h_crit,
        knee_model=cfg.knee_model, rate_std=pred.rate_std, cp_prob=pred.cp_prob,
    )

    # One-step Bayes decision loss across the NEXT unmonitored physical interval d_1
    d1 = float(future_d_causal[0]) if len(future_d_causal) else kp.median_step_d
    sig_next = float(np.sqrt(sigma_eff ** 2 + (kp.sigma_normal_per_sqrt_d ** 2) * d1))
    mu_next = pred.h_hat - max(pred.local_fade_rate_abs, kp.normal_drift_per_d) * d1
    r_step_defer = 0.5 * r_now + 0.5 * bayes_decision_risk(mu_next, sig_next, cfg.h_crit, cfg.c_fs, cfg.c_fa)
    r_step_full = 0.5 * expected_posterior_risk(pred.h_hat, sigma_eff, sigma_full, cfg.h_crit, cfg.c_fs, cfg.c_fa) + 0.5 * expected_posterior_risk(mu_next, sig_next, sigma_full, cfg.h_crit, cfg.c_fs, cfg.c_fa)

    cvar_w = cfg.cvar_weight if cfg.use_cvar_penalty else 0.0
    j_cands: dict[str, float] = {
        "defer": r_step_defer + lam * rho_defer + cvar_w * cvar_defer,
        "full_rpt": r_step_full + cfg.c_full_rpt + q_pen_full + lam * rho_full + cvar_w * cvar_full,
    }
    post_rhos: dict[str, float] = {"defer": rho_defer, "full_rpt": rho_full}

    if has_quick:
        rho_quick, cvar_quick = _expected_h_step_post_crossing_risk(
            pred.h_hat, sigma_eff, sigma_quick, pred.local_fade_rate_abs, future_d_causal, est, cfg.h_crit,
            knee_model=cfg.knee_model, rate_std=pred.rate_std, cp_prob=pred.cp_prob,
        )
        r_step_quick = 0.5 * expected_posterior_risk(pred.h_hat, sigma_eff, sigma_quick, cfg.h_crit, cfg.c_fs, cfg.c_fa) + 0.5 * expected_posterior_risk(mu_next, sig_next, sigma_quick, cfg.h_crit, cfg.c_fs, cfg.c_fa)
        j_cands["quick_test"] = r_step_quick + cfg.c_quick_test + q_pen_quick + lam * rho_quick + cvar_w * cvar_quick
        post_rhos["quick_test"] = rho_quick

    if cfg.allow_res_check and has_res_check:
        rho_res, cvar_res = _expected_h_step_post_crossing_risk(
            pred.h_hat, sigma_eff, sigma_res, pred.local_fade_rate_abs, future_d_causal, est, cfg.h_crit,
            knee_model=cfg.knee_model, rate_std=pred.rate_std, cp_prob=pred.cp_prob,
        )
        r_step_res = 0.5 * expected_posterior_risk(pred.h_hat, sigma_eff, sigma_res, cfg.h_crit, cfg.c_fs, cfg.c_fa) + 0.5 * expected_posterior_risk(mu_next, sig_next, sigma_res, cfg.h_crit, cfg.c_fs, cfg.c_fa)
        j_cands["res_check"] = r_step_res + cfg.c_res_check + q_pen_res + lam * rho_res + cvar_w * cvar_res
        post_rhos["res_check"] = rho_res

    # 3. Physically scaled blind exposure guard in SOH-fade-equivalent units (Audit 4B)
    blind_violated = False
    if cfg.use_physical_blind_guard:
        margin = max(pred.h_hat - cfg.h_crit, 0.015)
        r_upper = max(
            pred.local_fade_rate_abs + 1.645 * pred.rate_std,
            kp.normal_drift_per_d + 0.5 * kp.knee_accel_per_d,
            1e-5,
        )
        fade_since_anchor = exposure_since_anchor * r_upper
        # Safe fade limit: fraction of remaining SOH margin, capped at max_blind_exposure
        safe_fade_limit = max(
            min(cfg.blind_margin_frac * margin, cfg.max_blind_exposure),
            1.5 * kp.median_step_d * kp.normal_drift_per_d,
        )
        margin_ratio = float(np.clip(margin / 0.15, 0.25, 1.5))
        if fade_since_anchor >= safe_fade_limit or days_since_anchor >= cfg.max_blind_days * margin_ratio:
            blind_violated = True
    elif steps_since_full >= cfg.max_blind_steps_base * float(np.clip((pred.h_hat - cfg.h_crit) / 0.14, 0.25, 1.75)):
        blind_violated = True

    # 4. Reducible risk check: disallow defer only when a test meaningfully resolves epistemic uncertainty
    best_test_act = min((k for k in j_cands if k != "defer"), key=lambda k: j_cands[k])
    reducible_risk = max(rho_defer - post_rhos[best_test_act], 0.0)
    hard_risk_trigger = (rho_defer > eps_eff) and (reducible_risk >= max(0.20 * eps_eff, 0.010))

    if not blind_violated and not hard_risk_trigger:
        best = min(j_cands.items(), key=lambda kv: kv[1])[0]
        return best, float(rho_defer), eps_eff

    # Risk or physical blind guard triggered: choose cheapest feasible mitigation!
    if has_quick and (post_rhos["quick_test"] <= max(eps_eff * 1.25, rho_full + 0.015)) and (pred.h_hat > cfg.h_crit + 0.02):
        if cfg.allow_res_check and has_res_check and sigma_res <= 0.06 and j_cands.get("res_check", 1e9) < j_cands["quick_test"] and post_rhos.get("res_check", 1.0) <= eps_eff * 1.15:
            return "res_check", float(rho_defer), eps_eff
        return "quick_test", float(rho_defer), eps_eff
    if cfg.allow_res_check and has_res_check and sigma_res <= 0.06 and (post_rhos.get("res_check", 1.0) <= eps_eff * 1.15) and (pred.h_hat > cfg.h_crit + 0.03):
        return "res_check", float(rho_defer), eps_eff
    if not blind_violated and (rho_defer - rho_full) < 0.01:
        best = min(j_cands.items(), key=lambda kv: kv[1])[0]
        return best, float(rho_defer), eps_eff
    return "full_rpt", float(rho_defer), eps_eff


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
    n_res_check: int
    n_defer: int
    full_rpt_rate: float
    quick_test_rate: float
    res_check_rate: float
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
    """Strictly causal v2 replay enforcing zero future-horizon leaks, physical availability, & SHA-256 seeds."""
    cell_seed = stable_cell_seed(seed, traj.physical_cell_id)
    rng = np.random.default_rng(cell_seed)
    phase_offset = cell_seed % 7

    st = est.init_state(traj)
    aci = DebiasedACIState(alpha_target=cfg.alpha_target, gamma=cfg.aci_step_gamma)

    T = len(traj.h_true)
    D = st["D"]
    n_full, n_quick, n_res, n_defer, n_audit = 0, 0, 0, 0, 0
    tot_test_cost, tot_dec_loss, bay_hours = 0.0, 0.0, 0.0
    false_safe, false_alarm = 0, 0
    abs_errs, cov_hits = [], []

    last_full_t = 0
    last_full_ah = float(traj.cum_ah_norm[0])
    last_full_h = float(traj.h_true[0])
    d_anchor_exp = float(D[0])
    day_anchor = float(traj.elapsed_days[0])
    recent_d_steps: list[float] = []
    cum_risk_excess = 0.0
    lambda_dual = float(cfg.lambda_risk_init)

    q_avail_arr = traj.quick_available_mask if traj.quick_available_mask is not None else np.full(T, traj.has_quick_test, dtype=bool)
    has_res_capability = bool(est.res_only_model.enabled and ("quick_delta_res_rel" in traj.quick_feature_names))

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

        mean_recent_d = float(np.mean(recent_d_steps[-3:])) if recent_d_steps else est.knee_prior.median_step_d
        can_quick = bool(traj.has_quick_test and q_avail_arr[t])
        need_quick_sig = can_quick and policy in ("mkr_rcs", "mkr_rcs_queue", "myopic_1step_voi")
        if need_quick_sig:
            _, sig_q_obs = est.quick_model.predict_quick_params(traj, t, float(D[t]))
        else:
            sig_q_obs = 0.12
        can_res = bool(cfg.allow_res_check and has_res_capability and can_quick)
        sig_r_obs = est.res_only_model.predict_res_params(traj, t, float(D[t]))[1] if can_res else 0.14
        sig_f_obs = float(traj.rpt_repeat_sd_rel)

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
                if can_quick:
                    cands["quick_test"] = vo["voi_quick"]
                action = max(cands.items(), key=lambda kv: kv[1])[0]
            elif policy == "random_matched_budget":
                r = rng.random()
                if r < bpar.random_full_prob:
                    action = "full_rpt"
                elif can_quick and r < (bpar.random_full_prob + bpar.random_quick_prob):
                    action = "quick_test"
                else:
                    action = "defer"
            elif policy in ("mkr_rcs", "mkr_rcs_queue"):
                q_load = 0.45 + 0.45 * np.sin(0.9 * t + phase_offset) if include_queue_cost else 0.0
                det_act, rho_def, eps_eff = _select_mkr_rcs_action(
                    pred=pred,
                    sigma_eff=sig_eff,
                    sigma_quick=sig_q_obs,
                    sigma_full=sig_f_obs,
                    future_d_causal=np.full(cfg.horizon_H, mean_recent_d, dtype=float),
                    steps_since_full=(t - last_full_t),
                    cum_risk_excess=cum_risk_excess,
                    est=est,
                    has_quick=can_quick,
                    cfg=cfg,
                    queue_load=q_load,
                    include_queue_cost=include_queue_cost,
                    exposure_since_anchor=max(float(D[t]) - d_anchor_exp, 0.0),
                    days_since_anchor=max(float(traj.elapsed_days[t]) - day_anchor, 0.0),
                    sigma_res=sig_r_obs,
                    has_res_check=can_res,
                    lambda_dual=lambda_dual,
                )
                if bpar.use_audit_quota and det_act != "full_rpt" and u_audit < cfg.p_audit_quota:
                    action = "full_rpt"
                    audit_fired = True
                    propensity = cfg.p_audit_quota
                else:
                    action = det_act
                    propensity = 1.0

                if action == "defer":
                    cum_risk_excess = max(cum_risk_excess + (rho_def - cfg.risk_epsilon), -0.5 * cfg.risk_epsilon)
                else:
                    cum_risk_excess = max(cum_risk_excess - 0.5 * cfg.risk_epsilon, -0.5 * cfg.risk_epsilon)
            else:
                raise ValueError(f"Unknown policy: {policy}")

        # Execute diagnostic observation strictly AFTER action selection
        if action in ("res_check", "quick_test", "full_rpt"):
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
                d_anchor_exp = float(D[t])
                day_anchor = float(traj.elapsed_days[t])
                if audit_fired:
                    n_audit += 1
                if policy in ("mkr_rcs", "mkr_rcs_queue") and bpar.use_aci:
                    aci.update(float(traj.h_true[t]), pred.h_hat, pred.sigma, propensity=propensity, weight_ipw=bpar.use_ipw_aci)
            elif action == "quick_test":
                n_quick += 1
                tot_test_cost += cfg.c_quick_test
                bay_hours += cfg.dur_quick_hr
                # Partial Bayesian reset of unmonitored physical exposure proportional to Kalman precision gain
                w_q = (sig_eff ** 2) / max(sig_eff ** 2 + sig_q_obs ** 2, 1e-8)
                d_anchor_exp = d_anchor_exp + w_q * max(float(D[t]) - d_anchor_exp, 0.0)
                day_anchor = day_anchor + w_q * max(float(traj.elapsed_days[t]) - day_anchor, 0.0)
            elif action == "res_check":
                n_res += 1
                tot_test_cost += cfg.c_res_check
                bay_hours += cfg.dur_res_hr
                w_r = (sig_eff ** 2) / max(sig_eff ** 2 + sig_r_obs ** 2, 1e-8)
                d_anchor_exp = d_anchor_exp + w_r * max(float(D[t]) - d_anchor_exp, 0.0)
                day_anchor = day_anchor + w_r * max(float(traj.elapsed_days[t]) - day_anchor, 0.0)
            else:
                n_defer += 1

            p_fail = norm_cdf_scalar((cfg.h_crit - post_pred.h_hat) / max(post_sig, 1e-5))
            d_field = 1 if (action == "full_rpt" and traj.h_true[t] <= cfg.h_crit) else (1 if cfg.c_fs * p_fail >= cfg.c_fa * (1.0 - p_fail) else 0)
            is_fail = float(traj.h_true[t]) <= cfg.h_crit
            if is_fail and d_field == 0:
                false_safe += 1
                tot_dec_loss += cfg.c_fs
            elif (not is_fail) and d_field == 1:
                false_alarm += 1
                tot_dec_loss += cfg.c_fa

            # Primal-dual risk multiplier update (strictly causal)
            if policy in ("mkr_rcs", "mkr_rcs_queue"):
                if action == "full_rpt":
                    w_ipw = float(np.clip(1.0 / max(propensity, 0.05), 1.0, 5.0))
                    fs_signal = w_ipw * (1.0 if (is_fail and d_field == 0) else 0.0)
                else:
                    fs_signal = p_fail if d_field == 0 else 0.0
                lambda_dual = float(np.clip(lambda_dual + cfg.lambda_lr * (fs_signal - cfg.risk_epsilon), 0.5, cfg.lambda_max))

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
        n_res_check=n_res,
        n_defer=n_defer,
        full_rpt_rate=float(n_full / n_op),
        quick_test_rate=float(n_quick / n_op),
        res_check_rate=float(n_res / n_op),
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
