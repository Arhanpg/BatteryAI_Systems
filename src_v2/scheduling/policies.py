"""All 8 diagnostic scheduling policies & paired replay evaluator for Candidate A2."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .cohort_adapter import CellTrajectory
from .dr_vio import (
    AdaptiveConformalState,
    DiagnosticCostConfig,
    bayes_decision_risk,
    compute_action_voi,
)
from .estimators import BaseCausalSOHEstimator, CausalBeliefPrediction


ALL_EIGHT_POLICIES = (
    "fixed_time",
    "fixed_ah_throughput",
    "uncertainty_threshold",
    "random_matched_budget",
    "optimised_maintenance",
    "myopic_expected_voi",
    "risk_budgeted_dr_vio",
    "queue_aware_dr_vio",
)


@dataclass
class PolicyParams:
    """Calibrated baseline thresholds & DR-VIO policy knobs."""

    fixed_time_days: float = 45.0
    fixed_ah_norm: float = 30.0
    sigma_threshold: float = 0.024
    random_full_prob: float = 0.25
    optimised_risk_threshold: float = 0.25
    use_aci: bool = True
    use_audit_quota: bool = True
    use_queue_cost: bool = False
    allow_quick_test: bool = True
    forced_blind_steps_for_stale: int = 999999


@dataclass
class CellReplayResult:
    """Independent physical cell-level replay metrics under one policy + estimator."""

    physical_cell_id: str
    cohort: str
    policy: str
    estimator: str
    n_opportunities: int
    n_full_rpt: int
    n_quick_test: int
    n_defer: int
    full_rpt_rate: float
    quick_test_rate: float
    total_test_cost: float
    total_decision_loss: float      # realized Bayes misclassification loss L(d*, h_true)
    total_combined_cost: float      # test cost + realized misclassification loss per trajectory
    mean_step_combined_cost: float
    false_safe_events: int
    false_alarm_events: int
    correct_eol_events: int
    mae_soh: float
    cov95_calibrated: float
    n_audit_triggered: int
    bay_hours_used: float


def calibrate_policy_thresholds_on_train(
    train_trajs: Sequence[CellTrajectory],
    est: BaseCausalSOHEstimator,
    target_full_rate: float = 0.25,
) -> PolicyParams:
    """Calibrate fixed-interval & baseline thresholds using ONLY training fold trajectories."""
    all_sigmas = []
    all_risks = []
    spans_days = []
    spans_ah = []
    spans_days = [max(float(tr.elapsed_days[-1] - tr.elapsed_days[0]), 1.0) for tr in train_trajs]
    spans_ah = [max(float(tr.cum_ah_norm[-1]), 1.0) for tr in train_trajs]
    sample_trajs = train_trajs[:25]
    for tr in sample_trajs:
        st = est.init_state(tr)
        for t in range(len(tr.h_true)):
            p = est.predict_before_action(st, tr, t)
            if t >= 1:
                all_sigmas.append(p.sigma)
                all_risks.append(bayes_decision_risk(p.h_hat, p.sigma, est.h_crit, 12.0, 2.0))
            if t % 4 == 0:
                est.observe_diagnostic(st, tr, t, "full_rpt")

    med_T = float(np.median([len(tr.h_true) for tr in train_trajs])) if train_trajs else 15.0
    n_target = max(target_full_rate * med_T, 1.0)
    fixed_days = max(float(np.median(spans_days)) / n_target, 0.5)
    fixed_ah = max(float(np.median(spans_ah)) / n_target, 1.0)
    sig_thr = float(np.quantile(all_sigmas, max(1.0 - target_full_rate, 0.10))) if all_sigmas else 0.025
    risk_thr = float(np.quantile(all_risks, max(1.0 - target_full_rate, 0.10))) if all_risks else 0.25
    return PolicyParams(
        fixed_time_days=fixed_days,
        fixed_ah_norm=fixed_ah,
        sigma_threshold=sig_thr,
        random_full_prob=target_full_rate,
        optimised_risk_threshold=risk_thr,
    )


def _optimal_field_decision(pred: CausalBeliefPrediction, sigma_eff: float, cfg: DiagnosticCostConfig) -> int:
    """Bayes decision rule after current step action outcome: 1 = flag/retire, 0 = keep in field."""
    # P(h <= h_crit) using updated prediction or current belief
    from .dr_vio import norm_cdf

    p_fail = float(norm_cdf((cfg.h_crit - pred.h_hat) / max(sigma_eff, 1e-5)))
    # Expected loss of keep (d=0): c_fs * p_fail; Expected loss of retire (d=1): c_fa * (1 - p_fail)
    return 1 if (cfg.c_fs * p_fail) >= (cfg.c_fa * (1.0 - p_fail)) else 0


def replay_cell_policy(
    traj: CellTrajectory,
    est: BaseCausalSOHEstimator,
    policy_name: str,
    params: PolicyParams,
    cfg: DiagnosticCostConfig,
    seed: int = 42,
    bay_load_series: np.ndarray | None = None,
) -> CellReplayResult:
    """Strictly causal step-by-step replay of one cell under a chosen scheduling policy."""
    rng = np.random.default_rng(seed + (abs(hash(traj.physical_cell_id)) % 100000))
    st = est.init_state(traj)
    aci = AdaptiveConformalState(alpha_target=cfg.alpha_target, gamma=cfg.aci_step_gamma)

    T = len(traj.h_true)
    last_full_day = float(traj.elapsed_days[0])
    last_full_ah = float(traj.cum_ah_norm[0])
    sigma_quick_obs = float(est.quick_model.sigma_quick_)
    sigma_full_obs = float(traj.rpt_repeat_sd_rel)

    n_full = 0
    n_quick = 0
    n_defer = 0
    n_audit = 0
    total_test_cost = 0.0
    total_dec_loss = 0.0
    bay_hours = 0.0
    false_safe = 0
    false_alarm = 0
    correct_eol = 0
    abs_errs = []
    cov_hits = []

    for t in range(T):
        # 1. Causal belief BEFORE observing t diagnostic
        pred = est.predict_before_action(st, traj, t)
        if policy_name in ("risk_budgeted_dr_vio", "queue_aware_dr_vio") and params.use_aci:
            sig_eff = pred.sigma * aci.scale_s
        else:
            sig_eff = pred.sigma

        abs_errs.append(abs(float(traj.h_true[t]) - pred.h_hat))
        cov_hits.append(1.0 if abs(float(traj.h_true[t]) - pred.h_hat) <= 1.96 * sig_eff else 0.0)

        q_load = float(bay_load_series[t]) if bay_load_series is not None else 0.0
        if policy_name == "queue_aware_dr_vio" and bay_load_series is None:
            # Realistic synthetic depot congestion surge wave (e.g. evening peak swap bay queue [0, 1])
            q_load = float(0.45 + 0.45 * np.sin(0.9 * t + (abs(hash(traj.physical_cell_id)) % 7)))

        # 2. Policy selection at t = 0: initial formation check is treated as observed baseline; score decisions on t >= 1
        audit_fired = False
        if t == 0:
            action = "full_rpt"
        else:
            if policy_name == "fixed_time":
                action = "full_rpt" if (traj.elapsed_days[t] - last_full_day) >= params.fixed_time_days else "defer"
            elif policy_name == "fixed_ah_throughput":
                action = "full_rpt" if (traj.cum_ah_norm[t] - last_full_ah) >= params.fixed_ah_norm else "defer"
            elif policy_name == "uncertainty_threshold":
                action = "full_rpt" if sig_eff >= params.sigma_threshold else "defer"
            elif policy_name == "random_matched_budget":
                action = "full_rpt" if rng.random() < params.random_full_prob else "defer"
            elif policy_name == "optimised_maintenance":
                r_curr = bayes_decision_risk(pred.h_hat, sig_eff, cfg.h_crit, cfg.c_fs, cfg.c_fa)
                action = "full_rpt" if r_curr >= params.optimised_risk_threshold else "defer"
            elif policy_name in ("myopic_expected_voi", "risk_budgeted_dr_vio", "queue_aware_dr_vio"):
                include_q = (policy_name == "queue_aware_dr_vio") or params.use_queue_cost
                vo = compute_action_voi(
                    mu=pred.h_hat,
                    sigma_eff=sig_eff,
                    sigma_quick_obs=sigma_quick_obs,
                    sigma_full_obs=sigma_full_obs,
                    cfg=cfg,
                    queue_load=q_load,
                    include_queue_cost=include_q,
                )
                candidates = {"defer": vo["voi_defer"], "full_rpt": vo["voi_full"]}
                if params.allow_quick_test:
                    candidates["quick_test"] = vo["voi_quick"]
                action = max(candidates.items(), key=lambda kv: kv[1])[0]
                if policy_name in ("risk_budgeted_dr_vio", "queue_aware_dr_vio") and params.use_audit_quota and action == "defer":
                    if rng.random() < cfg.p_audit_quota:
                        action = "full_rpt"
                        audit_fired = True
            else:
                raise ValueError(f"Unknown policy: {policy_name}")

        # 3. Execute selected action strictly AFTER decision (t == 0 is initial baseline, excluded from decision counts)
        if action in ("quick_test", "full_rpt"):
            est.observe_diagnostic(st, traj, t, action)

        # Evaluate post-action field decision belief at step t
        if action in ("quick_test", "full_rpt"):
            post_pred = est.predict_before_action(st, traj, t)
            post_sig = post_pred.sigma * (aci.scale_s if (policy_name in ("risk_budgeted_dr_vio", "queue_aware_dr_vio") and params.use_aci) else 1.0)
        else:
            post_pred, post_sig = pred, sig_eff

        if t >= 1:
            if action == "full_rpt":
                n_full += 1
                total_test_cost += cfg.c_full_rpt
                bay_hours += cfg.dur_full_hr
                last_full_day = float(traj.elapsed_days[t])
                last_full_ah = float(traj.cum_ah_norm[t])
                if audit_fired:
                    n_audit += 1
                if policy_name in ("risk_budgeted_dr_vio", "queue_aware_dr_vio") and params.use_aci:
                    aci.update(float(traj.h_true[t]), pred.h_hat, pred.sigma)
            elif action == "quick_test":
                n_quick += 1
                total_test_cost += cfg.c_quick_test
                bay_hours += cfg.dur_quick_hr
            else:
                n_defer += 1

            # Realized field decision loss at step t against true state
            d_field = 1 if action == "full_rpt" and traj.h_true[t] <= cfg.h_crit else _optimal_field_decision(post_pred, post_sig, cfg)
            is_fail = float(traj.h_true[t]) <= cfg.h_crit
            if is_fail and d_field == 0:
                false_safe += 1
                total_dec_loss += cfg.c_fs
            elif (not is_fail) and d_field == 1:
                false_alarm += 1
                total_dec_loss += cfg.c_fa
            elif is_fail and d_field == 1:
                correct_eol += 1

    n_op = max(T - 1, 1)
    comb = total_test_cost + total_dec_loss
    return CellReplayResult(
        physical_cell_id=traj.physical_cell_id,
        cohort=traj.cohort,
        policy=policy_name,
        estimator=est.name,
        n_opportunities=n_op,
        n_full_rpt=n_full,
        n_quick_test=n_quick,
        n_defer=n_defer,
        full_rpt_rate=float(n_full / n_op),
        quick_test_rate=float(n_quick / n_op),
        total_test_cost=float(total_test_cost),
        total_decision_loss=float(total_dec_loss),
        total_combined_cost=float(comb),
        mean_step_combined_cost=float(comb / n_op),
        false_safe_events=false_safe,
        false_alarm_events=false_alarm,
        correct_eol_events=correct_eol,
        mae_soh=float(np.mean(abs_errs[1:])) if len(abs_errs) > 1 else 0.0,
        cov95_calibrated=float(np.mean(cov_hits[1:])) if len(cov_hits) > 1 else 1.0,
        n_audit_triggered=n_audit,
        bay_hours_used=float(bay_hours),
    )
