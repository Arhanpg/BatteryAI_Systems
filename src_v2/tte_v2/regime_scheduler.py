"""Stage 1: Regime-Aware Modality-Gated Diagnostic Scheduler (MK-RCS v2) & Inner-Val Policy Gate.

Strictly zero dataset-name rules and zero outer-test leakage:
All regime thresholds, channel-reliability statistics, OOD temperature/exposure supports,
and passive-vs-active fallback rules are derived exclusively from causal prefix signals
and inner cell-disjoint training/validation folds.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..scheduling.dr_vio import DiagnosticCostConfig, bayes_decision_risk, compute_action_voi
from ..scheduling_v2.estimators_v2 import BaseEstimatorV2, compute_causal_exposure_v2, norm_cdf_scalar
from ..scheduling_v2.ju325_corrective_and_gate_d import _calibrate_baselines_local
from ..scheduling_v2.manifest_and_data import CausalCellTrajectoryV2
from ..scheduling_v2.risk_constrained_scheduler import (
    DebiasedACIState,
    FairBaselineParams,
    SequentialRiskConfig,
    _select_mkr_rcs_action,
    stable_cell_seed,
)
from ..tte_experiments.common_eval import (
    _draw_train_calibrated_random_action,
    eval_policy_on_cell,
    prepare_inner_val_split,
)


@dataclass(frozen=True)
class RegimeGateConfig:
    """Fold-local learned & ablation-controllable configuration for MK-RCS v2."""

    # Interpretable thresholds calibrated inside outer training / inner validation
    quick_oof_rmse_max: float = 0.065        # Channel reliability upper cutoff
    quick_gain_min: float = 0.20             # Minimum Kalman precision gain sigma_eff^2/(sigma_eff^2+sigma_q^2)
    innov_reject_z: float = 2.6              # Standardized innovation cutoff for rejecting unreliable updates
    ood_temp_z_max: float = 2.5              # Standardized temperature OOD distance from training clusters
    ood_dd_ratio_max: float = 4.5            # Exposure jump ratio relative to training 95th percentile
    dense_passive_step_d_max: float = 0.045  # Step exposure density below which passive telemetry is dense
    adapt_guard_mult: float = 1.0            # Inner-selected adaptive blind-margin scaling factor
    passive_fallback_policy: str = "myopic_1step_voi"  # Inner-validated policy when passive-only & dense
    unreliable_quick_fallback: str = "uncertainty_threshold"  # Inner-validated fallback when quick proxy unreliable
    ood_fallback_policy: str = "fixed_time"  # Conservative fallback on extreme OOD temperature support
    val_selected_static_policy: str = "mkr_rcs"  # Pure inner-val static baseline comparator

    # Training distribution descriptors (frozen per outer fold, zero test access)
    train_quick_oof_rmse: float = 0.05
    train_temp_centers: tuple[float, ...] = (25.0,)
    train_temp_scale: float = 5.0
    train_dd_p50: float = 0.02
    train_dd_p95: float = 0.12
    train_sigma_q_med: float = 0.04
    train_sigma_eff_med: float = 0.02

    # Ablation switches (Experiment 2: A-H)
    disable_modality_gate: bool = False
    disable_reliability_gate: bool = False
    disable_innovation_gate: bool = False
    disable_passive_fallback: bool = False
    disable_adaptive_blind_guard: bool = False
    force_horizon_one: bool = False
    disable_adaptive_selector: bool = False


def compute_online_regime_features(
    traj: CausalCellTrajectoryV2,
    t: int,
    D: np.ndarray,
    sig_eff: float,
    sig_q_obs: float,
    can_quick: bool,
    can_res: bool,
    steps_since_full: int,
    steps_since_any: int,
    days_since_full: float,
    mean_recent_d: float,
    cell_innov_ewma: float,
    cell_quick_compromised: bool,
    cp_prob: float,
    gate_cfg: RegimeGateConfig,
) -> dict[str, Any]:
    """Compute strictly causal online modality, reliability, innovation, and OOD diagnostics at epoch t."""
    ir_fresh = True
    if "ir_available" in traj.quick_feature_names:
        ir_idx = traj.quick_feature_names.index("ir_available")
        ir_fresh = bool(float(traj.quick_features[t, ir_idx]) >= 0.5)

    gain_quick = (sig_eff ** 2) / max(sig_eff ** 2 + sig_q_obs ** 2, 1e-10) if can_quick else 0.0

    # 1D multi-modal temperature OOD score against training cluster centers (zero dataset names!)
    t_now = float(traj.temp_c[t])
    if gate_cfg.train_temp_centers:
        t_dist = min(abs(t_now - c) for c in gate_cfg.train_temp_centers)
    else:
        t_dist = 0.0
    temp_ood_z = float(t_dist / max(gate_cfg.train_temp_scale, 1.5))

    dd_now = float(D[t] - D[t - 1]) if t >= 1 else 0.0
    dd_ood_ratio = float(dd_now / max(gate_cfg.train_dd_p95, 1e-4))
    ood_score = float(max(temp_ood_z, 0.5 * dd_ood_ratio))

    is_passive_only = (not can_quick) and (not can_res)
    is_dense_passive = is_passive_only and (mean_recent_d <= gate_cfg.dense_passive_step_d_max)
    quick_reliable_channel = (
        can_quick
        and ir_fresh
        and (gate_cfg.train_quick_oof_rmse <= gate_cfg.quick_oof_rmse_max)
        and (gain_quick >= gate_cfg.quick_gain_min)
        and (not cell_quick_compromised)
        and (cell_innov_ewma <= gate_cfg.innov_reject_z)
    )

    return {
        "can_quick": bool(can_quick),
        "can_res": bool(can_res),
        "ir_fresh": bool(ir_fresh),
        "steps_since_full": int(steps_since_full),
        "steps_since_any": int(steps_since_any),
        "days_since_full": float(days_since_full),
        "mean_recent_d": float(mean_recent_d),
        "gain_quick": float(gain_quick),
        "train_quick_oof_rmse": float(gate_cfg.train_quick_oof_rmse),
        "temp_ood_z": float(temp_ood_z),
        "dd_ood_ratio": float(dd_ood_ratio),
        "ood_score": float(ood_score),
        "cell_innov_ewma": float(cell_innov_ewma),
        "cell_quick_compromised": bool(cell_quick_compromised),
        "cp_prob": float(cp_prob),
        "is_passive_only": bool(is_passive_only),
        "is_dense_passive": bool(is_dense_passive),
        "quick_reliable": bool(quick_reliable_channel),
    }


def _select_static_policy_on_inner(
    inner_val: list[CausalCellTrajectoryV2],
    inner_est: BaseEstimatorV2,
    inner_bp: FairBaselineParams,
    inner_cfg: SequentialRiskConfig,
    rand_probs: dict[str, float],
    primary_fs_budget: float = 0.015,
    seed: int = 42,
) -> tuple[str, dict[str, tuple[float, float]]]:
    """Choose best single static policy purely on inner validation trajectories."""
    candidates = (
        "fixed_time",
        "uncertainty_threshold",
        "myopic_1step_voi",
        "random_train_calibrated",
        "mkr_rcs",
    )
    scores: dict[str, tuple[float, float]] = {}
    ranked = []
    for p in candidates:
        res = [
            eval_policy_on_cell(
                tr,
                inner_est,
                p,
                inner_cfg,
                inner_bp,
                seed=seed,
                random_probs=rand_probs if p == "random_train_calibrated" else None,
            )
            for tr in inner_val
        ]
        dc = float(np.mean([r["decision_cost"] for r in res]))
        fs = float(np.mean([r["false_safe_rate"] for r in res]))
        scores[p] = (dc, fs)
        # Prefer safety-compliant policies (fs <= budget), then lower cost
        ranked.append((0 if fs <= primary_fs_budget else 1, fs if fs > primary_fs_budget else 0.0, dc, p))
    ranked.sort(key=lambda x: (x[0], x[1], x[2]))
    return str(ranked[0][3]), scores


def fit_regime_gate_params(
    train_trajs: list[CausalCellTrajectoryV2],
    outer_est: BaseEstimatorV2,
    estimator_name: str,
    outer_sel_cfg: SequentialRiskConfig,
    outer_bp: FairBaselineParams,
    outer_rand_probs: dict[str, float],
    primary_fs_budget: float = 0.015,
    seed: int = 42,
    precomputed_inner: tuple[BaseEstimatorV2, FairBaselineParams, list[CausalCellTrajectoryV2]] | None = None,
) -> RegimeGateConfig:
    """Fit interpretable v2 regime-gate parameters & val_selected_static strictly on inner validation data."""
    # Extract outer-training distribution support statistics (ZERO test cells touched)
    # Use actual populated 1C temperature bins (NEVER interpolate quantiles across empty gaps!)
    temps = np.concatenate([tr.temp_c for tr in train_trajs])
    bin_vals, bin_counts = np.unique(np.round(temps, 0), return_counts=True)
    # Keep bins with at least 0.5% of samples (or all bins if tiny)
    min_cnt = max(int(0.005 * len(temps)), 1)
    pop_bins = bin_vals[bin_counts >= min_cnt]
    if len(pop_bins) == 0:
        pop_bins = bin_vals
    temp_centers = tuple(float(v) for v in pop_bins)
    dists = np.min(np.abs(temps[:, None] - np.asarray(temp_centers)[None, :]), axis=1)
    intra_scale = float(np.clip(np.std(dists) + 1.5, 1.5, 5.0))

    d_steps_all = []
    for tr in train_trajs:
        d_tr = np.cumsum(compute_causal_exposure_v2(tr, outer_est.exp_params))
        if len(d_tr) >= 2:
            d_steps_all.append(np.diff(d_tr))
    dd_flat = np.concatenate(d_steps_all) if d_steps_all else np.array([0.02], dtype=float)
    dd_p50 = float(np.median(dd_flat))
    dd_p95 = float(np.quantile(dd_flat, 0.95))
    quick_oof_rmse = float(outer_est.quick_model.oof_metrics_.get("oof_rmse", 0.08))

    ctx = precomputed_inner if precomputed_inner is not None else prepare_inner_val_split(train_trajs, estimator_name, outer_sel_cfg.h_crit, seed=seed)
    if ctx is None:
        return RegimeGateConfig(
            train_quick_oof_rmse=quick_oof_rmse,
            train_temp_centers=temp_centers,
            train_temp_scale=intra_scale,
            train_dd_p50=dd_p50,
            train_dd_p95=dd_p95,
            passive_fallback_policy="myopic_1step_voi",
            unreliable_quick_fallback="uncertainty_threshold",
            val_selected_static_policy="mkr_rcs",
        )

    inner_est, inner_bp, inner_val = ctx
    # Choose static baseline cleanly on inner_val
    best_static, static_scores = _select_static_policy_on_inner(
        inner_val=inner_val,
        inner_est=inner_est,
        inner_bp=inner_bp,
        inner_cfg=outer_sel_cfg,
        rand_probs=outer_rand_probs,
        primary_fs_budget=primary_fs_budget,
        seed=seed + 23,
    )

    # Evaluate compact branch-relevant interpretable candidate configurations strictly on inner_val
    inner_has_quick = any(tr.has_quick_test for tr in train_trajs)
    inner_has_res = bool(inner_est.res_only_model.enabled)
    passive_cands = ("myopic_1step_voi", "uncertainty_threshold", "mkr_rcs")
    best_score = (9, 9.0, 1e9)
    chosen_gate: RegimeGateConfig | None = None

    inner_quick_rmse = float(inner_est.quick_model.oof_metrics_.get("oof_rmse", quick_oof_rmse))
    base_template = RegimeGateConfig(
        quick_oof_rmse_max=0.065,
        quick_gain_min=0.45,
        innov_reject_z=2.4,
        ood_temp_z_max=2.5,
        ood_dd_ratio_max=max(4.5, dd_p95 / max(dd_p50, 1e-4)),
        dense_passive_step_d_max=max(0.045, 1.5 * dd_p50),
        adapt_guard_mult=1.0,
        passive_fallback_policy="myopic_1step_voi",
        unreliable_quick_fallback="uncertainty_threshold",
        ood_fallback_policy="fixed_time",
        val_selected_static_policy=best_static,
        train_quick_oof_rmse=inner_quick_rmse,
        train_temp_centers=temp_centers,
        train_temp_scale=intra_scale,
        train_dd_p50=dd_p50,
        train_dd_p95=dd_p95,
    )

    if not inner_has_quick:
        # Pure passive cohorts: tune passive fallback + conservative blind guard multiplier
        # On tiny validation splits (<6 cells), avoid noisy guard relaxation and prefer safe identity mult=1.0
        guard_opts = (0.95, 1.0, 1.15) if len(inner_val) >= 6 else (1.0,)
        cand_list = [
            replace(base_template, passive_fallback_policy=p_fb, adapt_guard_mult=float(g_mult))
            for p_fb in passive_cands
            for g_mult in guard_opts
        ]
    elif inner_has_res:
        # Full 4-action cohorts (res_check + quick_test): preserve v1 identity candidate (innov_reject_z=99.0, adapt_guard_mult=1.0)
        cand_list = [
            replace(
                base_template,
                innov_reject_z=float(iz),
                adapt_guard_mult=float(g_mult),
                unreliable_quick_fallback="mkr_rcs_no_quick",
            )
            for iz in (3.0, 99.0)
            for g_mult in (0.95, 1.0, 1.10)
        ]
    else:
        # Quick-only cohorts: tune channel gain cutoff, RMSE cutoff, and unreliable fallback
        cand_list = [
            replace(
                base_template,
                unreliable_quick_fallback=u_fb,
                quick_gain_min=float(g_min),
                quick_oof_rmse_max=float(q_cut),
                innov_reject_z=2.4,
                adapt_guard_mult=1.0,
            )
            for u_fb in ("uncertainty_threshold", "myopic_1step_voi", "mkr_rcs_no_quick")
            for g_min in (0.25, 0.60, 0.90)
            for q_cut in (0.045, 0.085)
        ]

    for cand in cand_list:
        res = [
            eval_regime_v2_on_cell(
                tr,
                inner_est,
                outer_sel_cfg,
                inner_bp,
                cand,
                seed=seed + 31,
            )
            for tr in inner_val
        ]
        dc = float(np.mean([r["decision_cost"] for r in res]))
        fs = float(np.mean([r["false_safe_rate"] for r in res]))
        # Tiny tie-break preference for preserving conservative unit guard (1.0) & non-aggressive rejection
        reg_pen = 0.0005 * abs(cand.adapt_guard_mult - 1.0)
        key = (0 if fs <= primary_fs_budget else 1, fs if fs > primary_fs_budget else 0.0, dc + reg_pen)
        if key < best_score:
            best_score = key
            chosen_gate = cand

    assert chosen_gate is not None
    # Re-bind outer-training distribution descriptors onto chosen gate structure before returning
    return replace(
        chosen_gate,
        val_selected_static_policy=best_static,
        train_quick_oof_rmse=quick_oof_rmse,
        train_temp_centers=temp_centers,
        train_temp_scale=intra_scale,
        train_dd_p50=dd_p50,
        train_dd_p95=dd_p95,
    )


def eval_regime_v2_on_cell(
    traj: CausalCellTrajectoryV2,
    est: BaseEstimatorV2,
    cfg: SequentialRiskConfig,
    bpar: FairBaselineParams,
    gate_cfg: RegimeGateConfig,
    seed: int = 42,
    ablation_block_action: str | None = None,
    dropout_prob: float = 0.0,
    contiguous_dropout_len: int = 0,
    delay_steps: int = 0,
    noise_mult: float = 1.0,
    quick_avail_frac: float = 1.0,
    disable_res_flag: bool = False,
    return_step_trace: bool = False,
) -> dict[str, Any]:
    """Execute Regime-Aware Modality-Gated Scheduler (MK-RCS v2) or robustness-perturbed replay on one cell."""
    if gate_cfg.disable_adaptive_selector:
        # Ablation H: always revert to MK-RCS v1
        out = eval_policy_on_cell(
            traj,
            est,
            "mkr_rcs",
            cfg,
            bpar,
            seed=seed,
            ablation_block_action=ablation_block_action,
            return_step_trace=return_step_trace,
        )
        out["policy"] = "mkr_rcs_v2_ablation_H"
        return out

    eff_cfg = replace(cfg, horizon_H=1) if gate_cfg.force_horizon_one else cfg
    if not gate_cfg.disable_adaptive_blind_guard:
        eff_cfg = replace(eff_cfg, blind_margin_frac=float(np.clip(cfg.blind_margin_frac * gate_cfg.adapt_guard_mult, 0.25, 0.70)))

    cell_seed = stable_cell_seed(seed, traj.physical_cell_id)
    rng = np.random.default_rng(cell_seed)
    deg_rng = np.random.default_rng(stable_cell_seed(seed + 777, traj.physical_cell_id))

    st = est.init_state(traj)
    aci = DebiasedACIState(alpha_target=eff_cfg.alpha_target, gamma=eff_cfg.aci_step_gamma)

    T = len(traj.h_true)
    D = st["D"]
    n_full = n_quick = n_res = n_defer = n_audit = 0
    n_innov_rejected = n_ood_fallback = n_passive_fallback = n_unrel_fallback = 0
    tot_test_cost = tot_dec_loss = bay_hours = 0.0
    false_safe = false_alarm = 0

    y_trues, errs, widths = [], [], []
    cov90_hits, cov95_hits = [], []
    trace_rows: list[dict[str, Any]] = []

    last_full_t = 0
    last_any_diag_t = 0
    d_anchor_exp = float(D[0])
    day_anchor = float(traj.elapsed_days[0])
    recent_d_steps: list[float] = []
    cum_risk_excess = 0.0
    lambda_dual = float(eff_cfg.lambda_risk_init)
    cell_innov_ewma = 0.0
    cell_quick_compromised = False

    base_q_mask = traj.quick_available_mask if traj.quick_available_mask is not None else np.full(T, traj.has_quick_test, dtype=bool)
    has_res_capability = bool(est.res_only_model.enabled and ("quick_delta_res_rel" in traj.quick_feature_names))

    # Deterministic measurement degradation masks (Experiment 3.2)
    telem_present = np.ones(T, dtype=bool)
    if dropout_prob > 0.0 and T > 2:
        telem_present[1:] = deg_rng.random(T - 1) >= float(dropout_prob)
    if contiguous_dropout_len > 0 and T > contiguous_dropout_len + 2:
        start_drop = int(deg_rng.integers(1, max(2, T - contiguous_dropout_len)))
        telem_present[start_drop : min(T, start_drop + contiguous_dropout_len)] = False

    quick_sub_mask = base_q_mask.copy()
    if quick_avail_frac < 1.0 and T > 1:
        keep = deg_rng.random(T) < float(quick_avail_frac)
        quick_sub_mask = quick_sub_mask & keep

    # Build delay buffer: delayed observation view shifts non-reference features by delay_steps
    delayed_traj = traj
    if delay_steps > 0 or noise_mult != 1.0:
        qf_mod = traj.quick_features.copy()
        if delay_steps > 0 and qf_mod.size > 0:
            shifted = np.vstack([np.repeat(qf_mod[:1], min(delay_steps, T), axis=0), qf_mod[: max(T - delay_steps, 0)]])[:T]
            qf_mod = shifted
        if noise_mult != 1.0 and qf_mod.size > 0:
            # Perturb continuous feature columns (skip binary availability indicators)
            for c_idx, cname in enumerate(traj.quick_feature_names):
                if "avail" not in cname and "fresh" not in cname:
                    col_sd = max(float(np.std(qf_mod[:, c_idx])), 1e-4)
                    qf_mod[:, c_idx] += deg_rng.normal(0.0, col_sd * 0.25 * (noise_mult - 1.0), size=T)
        delayed_traj = replace(
            traj,
            quick_features=qf_mod,
            rpt_repeat_sd_rel=float(traj.rpt_repeat_sd_rel * max(noise_mult, 1.0)),
        )

    for t in range(T):
        pred = est.predict_before_action(st, delayed_traj, t)
        sig_eff = pred.sigma * aci.scale_s if bpar.use_aci else pred.sigma

        if t >= 1:
            recent_d_steps.append(max(float(D[t] - D[t - 1]), 1e-4))
            y_t = float(traj.h_true[t])
            err = pred.h_hat - y_t
            y_trues.append(y_t)
            errs.append(err)
            cov90_hits.append(1.0 if abs(err) <= 1.6448536269514722 * sig_eff else 0.0)
            cov95_hits.append(1.0 if abs(err) <= 1.959963984540054 * sig_eff else 0.0)
            widths.append(2.0 * 1.959963984540054 * sig_eff)

        mean_recent_d = float(np.mean(recent_d_steps[-3:])) if recent_d_steps else est.knee_prior.median_step_d
        can_quick = bool(
            delayed_traj.has_quick_test
            and quick_sub_mask[t]
            and telem_present[t]
            and (ablation_block_action != "quick_test")
        )
        can_res = bool(
            eff_cfg.allow_res_check
            and has_res_capability
            and quick_sub_mask[t]
            and telem_present[t]
            and (not disable_res_flag)
            and (ablation_block_action != "res_check")
        )
        if can_quick:
            z_q_cand, sig_q_obs = est.quick_model.predict_quick_params(delayed_traj, t, float(D[t]))
            sig_q_obs = float(min(sig_q_obs * max(noise_mult, 1.0), 0.25))
        else:
            z_q_cand, sig_q_obs = float("nan"), 0.12
        sig_r_obs = float(min(est.res_only_model.predict_res_params(delayed_traj, t, float(D[t]))[1] * max(noise_mult, 1.0), 0.25)) if can_res else 0.14
        sig_f_obs = float(delayed_traj.rpt_repeat_sd_rel)

        rfeat = compute_online_regime_features(
            traj=delayed_traj,
            t=t,
            D=D,
            sig_eff=sig_eff,
            sig_q_obs=sig_q_obs,
            can_quick=can_quick,
            can_res=can_res,
            steps_since_full=(t - last_full_t),
            steps_since_any=(t - last_any_diag_t),
            days_since_full=max(float(traj.elapsed_days[t]) - day_anchor, 0.0),
            mean_recent_d=mean_recent_d,
            cell_innov_ewma=cell_innov_ewma,
            cell_quick_compromised=cell_quick_compromised,
            cp_prob=pred.cp_prob,
            gate_cfg=gate_cfg,
        )

        # Evaluate standardized quick innovation if candidate quick diagnostic is eligible
        quick_z_innov = (
            abs(float(z_q_cand) - pred.h_hat) / max(float(np.sqrt(sig_eff ** 2 + sig_q_obs ** 2)), 1e-4)
            if (can_quick and np.isfinite(z_q_cand))
            else 0.0
        )

        u_audit = rng.random()
        audit_fired = False
        propensity = 1.0
        active_regime = "mkr_rcs_v2"
        rho_def = 0.0

        if t == 0:
            action = "full_rpt"
        else:
            # Hierarchical Interpretable Policy Gate (zero dataset names, controllable per ablation B-G)
            use_ood = (not gate_cfg.disable_modality_gate) and (rfeat["ood_score"] > gate_cfg.ood_temp_z_max)
            use_unrel_quick = (
                (not gate_cfg.disable_reliability_gate)
                and (not gate_cfg.disable_modality_gate)
                and can_quick
                and (not can_res)
                and (
                    (not rfeat["quick_reliable"])
                    or ((not gate_cfg.disable_innovation_gate) and quick_z_innov > gate_cfg.innov_reject_z)
                )
            )
            use_passive_fb = (
                (not gate_cfg.disable_passive_fallback)
                and (not gate_cfg.disable_modality_gate)
                and rfeat["is_dense_passive"]
                and gate_cfg.passive_fallback_policy != "mkr_rcs"
            )

            # Telemetry dropout safety guard: if passive telemetry dropped out consecutively near boundary, fall back safely
            dropout_caution = (not telem_present[t]) and ((t - last_full_t) >= max(bpar.fixed_step_period, 3))

            if dropout_caution:
                active_regime = "dropout_safety_fallback"
                det_act = "full_rpt" if sig_eff >= 0.75 * bpar.sigma_threshold else "defer"
            elif use_ood:
                active_regime = "ood_conservative_fallback"
                n_ood_fallback += 1
                if gate_cfg.ood_fallback_policy == "fixed_time":
                    det_act = "full_rpt" if (t - last_full_t) >= bpar.fixed_step_period else "defer"
                else:
                    det_act = "full_rpt" if sig_eff >= 0.85 * bpar.sigma_threshold else "defer"
            elif use_unrel_quick:
                active_regime = "unreliable_quick_fallback"
                n_unrel_fallback += 1
                if gate_cfg.unreliable_quick_fallback == "uncertainty_threshold":
                    det_act = "full_rpt" if sig_eff >= bpar.sigma_threshold else "defer"
                elif gate_cfg.unreliable_quick_fallback == "myopic_1step_voi":
                    dc = DiagnosticCostConfig(eff_cfg.h_crit, eff_cfg.c_fs, eff_cfg.c_fa, eff_cfg.c_full_rpt, eff_cfg.c_quick_test)
                    vo = compute_action_voi(pred.h_hat, sig_eff, sig_q_obs, sig_f_obs, dc)
                    det_act = "full_rpt" if vo["voi_full"] > vo["voi_defer"] else "defer"
                else:
                    det_act, rho_def, _ = _select_mkr_rcs_action(
                        pred=pred,
                        sigma_eff=sig_eff,
                        sigma_quick=sig_q_obs,
                        sigma_full=sig_f_obs,
                        future_d_causal=np.full(eff_cfg.horizon_H, mean_recent_d, dtype=float),
                        steps_since_full=(t - last_full_t),
                        cum_risk_excess=cum_risk_excess,
                        est=est,
                        has_quick=False,
                        cfg=eff_cfg,
                        exposure_since_anchor=max(float(D[t]) - d_anchor_exp, 0.0),
                        days_since_anchor=max(float(traj.elapsed_days[t]) - day_anchor, 0.0),
                        sigma_res=sig_r_obs,
                        has_res_check=can_res,
                        lambda_dual=lambda_dual,
                    )
            elif use_passive_fb:
                active_regime = f"passive_{gate_cfg.passive_fallback_policy}"
                n_passive_fallback += 1
                if gate_cfg.passive_fallback_policy == "myopic_1step_voi":
                    dc = DiagnosticCostConfig(eff_cfg.h_crit, eff_cfg.c_fs, eff_cfg.c_fa, eff_cfg.c_full_rpt, eff_cfg.c_quick_test)
                    vo = compute_action_voi(pred.h_hat, sig_eff, sig_q_obs, sig_f_obs, dc)
                    det_act = "full_rpt" if vo["voi_full"] > vo["voi_defer"] else "defer"
                else:
                    det_act = "full_rpt" if sig_eff >= bpar.sigma_threshold else "defer"
            else:
                active_regime = "mkr_rcs_multi_step"
                det_act, rho_def, _ = _select_mkr_rcs_action(
                    pred=pred,
                    sigma_eff=sig_eff,
                    sigma_quick=sig_q_obs,
                    sigma_full=sig_f_obs,
                    future_d_causal=np.full(eff_cfg.horizon_H, mean_recent_d, dtype=float),
                    steps_since_full=(t - last_full_t),
                    cum_risk_excess=cum_risk_excess,
                    est=est,
                    has_quick=(can_quick and (not use_unrel_quick)),
                    cfg=eff_cfg,
                    exposure_since_anchor=max(float(D[t]) - d_anchor_exp, 0.0),
                    days_since_anchor=max(float(traj.elapsed_days[t]) - day_anchor, 0.0),
                    sigma_res=sig_r_obs,
                    has_res_check=can_res,
                    lambda_dual=lambda_dual,
                )

            if bpar.use_audit_quota and det_act != "full_rpt" and u_audit < eff_cfg.p_audit_quota:
                action = "full_rpt"
                audit_fired = True
                propensity = eff_cfg.p_audit_quota
            else:
                action = det_act
                propensity = 1.0

            if action == "defer":
                cum_risk_excess = max(cum_risk_excess + (rho_def - eff_cfg.risk_epsilon), -0.5 * eff_cfg.risk_epsilon)
            else:
                cum_risk_excess = max(cum_risk_excess - 0.5 * eff_cfg.risk_epsilon, -0.5 * eff_cfg.risk_epsilon)

        # Signed innovation-based rejection/downweighting for quick_test & res_check before updating belief:
        # Never discard genuine rapid capacity drops on direct resistance/capacity multi-action channels (signed_z < 0);
        # reject optimistic spikes (signed_z > z_crit) or bilateral outliers on noisy quick-only proxy channels.
        innov_rejected_step = False
        if action in ("quick_test", "res_check"):
            z_obs_step = z_q_cand if action == "quick_test" else est.res_only_model.predict_res_params(delayed_traj, t, float(D[t]))[0]
            sig_obs_step = sig_q_obs if action == "quick_test" else sig_r_obs
            denom_step = max(float(np.sqrt(sig_eff ** 2 + sig_obs_step ** 2)), 1e-4)
            signed_z_step = (float(z_obs_step) - pred.h_hat) / denom_step
            z_std_step = abs(signed_z_step)
            # Only track anomaly EWMA for optimistic deviations when multi-action res_check is present
            ewma_inc = max(signed_z_step, 0.0) if can_res else z_std_step
            cell_innov_ewma = 0.5 * cell_innov_ewma + 0.5 * ewma_inc
            outlier_bad = (signed_z_step > gate_cfg.innov_reject_z) if can_res else (z_std_step > gate_cfg.innov_reject_z)
            if (not gate_cfg.disable_innovation_gate) and outlier_bad:
                innov_rejected_step = True
                n_innov_rejected += 1
                cell_quick_compromised = True

        if action == "full_rpt" or (action in ("quick_test", "res_check") and not innov_rejected_step):
            est.observe_diagnostic(st, delayed_traj, t, action)
            post_pred = est.predict_before_action(st, delayed_traj, t)
            post_sig = post_pred.sigma * (aci.scale_s if bpar.use_aci else 1.0)
        else:
            post_pred, post_sig = pred, sig_eff

        if t >= 1:
            if action == "full_rpt":
                n_full += 1
                tot_test_cost += eff_cfg.c_full_rpt
                bay_hours += eff_cfg.dur_full_hr
                last_full_t = t
                last_any_diag_t = t
                d_anchor_exp = float(D[t])
                day_anchor = float(traj.elapsed_days[t])
                cell_quick_compromised = False
                cell_innov_ewma *= 0.5
                if audit_fired:
                    n_audit += 1
                if bpar.use_aci:
                    aci.update(float(traj.h_true[t]), pred.h_hat, pred.sigma, propensity=propensity, weight_ipw=bpar.use_ipw_aci)
            elif action == "quick_test":
                n_quick += 1
                tot_test_cost += eff_cfg.c_quick_test
                bay_hours += eff_cfg.dur_quick_hr
                last_any_diag_t = t
                if not innov_rejected_step:
                    w_q = (sig_eff ** 2) / max(sig_eff ** 2 + sig_q_obs ** 2, 1e-8)
                    d_anchor_exp = d_anchor_exp + w_q * max(float(D[t]) - d_anchor_exp, 0.0)
                    day_anchor = day_anchor + w_q * max(float(traj.elapsed_days[t]) - day_anchor, 0.0)
            elif action == "res_check":
                n_res += 1
                tot_test_cost += eff_cfg.c_res_check
                bay_hours += eff_cfg.dur_res_hr
                last_any_diag_t = t
                if not innov_rejected_step:
                    w_r = (sig_eff ** 2) / max(sig_eff ** 2 + sig_r_obs ** 2, 1e-8)
                    d_anchor_exp = d_anchor_exp + w_r * max(float(D[t]) - d_anchor_exp, 0.0)
                    day_anchor = day_anchor + w_r * max(float(traj.elapsed_days[t]) - day_anchor, 0.0)
            else:
                n_defer += 1

            p_fail = norm_cdf_scalar((eff_cfg.h_crit - post_pred.h_hat) / max(post_sig, 1e-5))
            d_field = 1 if (action == "full_rpt" and traj.h_true[t] <= eff_cfg.h_crit) else (1 if eff_cfg.c_fs * p_fail >= eff_cfg.c_fa * (1.0 - p_fail) else 0)
            is_fail = float(traj.h_true[t]) <= eff_cfg.h_crit
            if is_fail and d_field == 0:
                false_safe += 1
                tot_dec_loss += eff_cfg.c_fs
            elif (not is_fail) and d_field == 1:
                false_alarm += 1
                tot_dec_loss += eff_cfg.c_fa

            if action == "full_rpt":
                w_ipw = float(np.clip(1.0 / max(propensity, 0.05), 1.0, 5.0))
                fs_signal = w_ipw * (1.0 if (is_fail and d_field == 0) else 0.0)
            else:
                fs_signal = p_fail if d_field == 0 else 0.0
            lambda_dual = float(np.clip(lambda_dual + eff_cfg.lambda_lr * (fs_signal - eff_cfg.risk_epsilon), 0.5, eff_cfg.lambda_max))

            if return_step_trace:
                trace_rows.append(
                    {
                        "t": int(t),
                        "action": action,
                        "regime": active_regime,
                        "can_quick": can_quick,
                        "can_res": can_res,
                        "ood_score": float(rfeat["ood_score"]),
                        "quick_z_innov": float(quick_z_innov),
                        "innov_rejected": bool(innov_rejected_step),
                        "h_true": float(traj.h_true[t]),
                        "h_hat": float(post_pred.h_hat),
                        "sigma_eff": float(post_sig),
                    }
                )

    n_op = max(T - 1, 1)
    yt = np.asarray(y_trues, dtype=float)
    er = np.asarray(errs, dtype=float)
    return {
        "cohort": traj.cohort,
        "cell_id": traj.physical_cell_id,
        "estimator": est.name,
        "policy": "mkr_rcs_v2",
        "n_opportunities": int(n_op),
        "false_safe": int(false_safe),
        "false_alarm": int(false_alarm),
        "full_rpt_count": int(n_full),
        "quick_test_count": int(n_quick),
        "res_check_count": int(n_res),
        "defer_count": int(n_defer),
        "n_audit_draws": int(n_audit),
        "n_innov_rejected": int(n_innov_rejected),
        "n_ood_fallback": int(n_ood_fallback),
        "n_passive_fallback": int(n_passive_fallback),
        "n_unrel_fallback": int(n_unrel_fallback),
        "false_safe_rate": float(false_safe / n_op),
        "false_alarm_rate": float(false_alarm / n_op),
        "full_rpt_rate": float(n_full / n_op),
        "quick_test_rate": float(n_quick / n_op),
        "res_check_rate": float(n_res / n_op),
        "diagnostic_effort_hours": float(bay_hours),
        "mean_step_test_cost": float(tot_test_cost / n_op),
        "mean_step_decision_loss": float(tot_dec_loss / n_op),
        "decision_cost": float((tot_test_cost + tot_dec_loss) / n_op),
        "soh_mae": float(np.mean(np.abs(er))) if len(er) else 0.0,
        "soh_rmse": float(np.sqrt(np.mean(er ** 2))) if len(er) else 0.0,
        "soh_bias": float(np.mean(er)) if len(er) else 0.0,
        "coverage_90": float(np.mean(cov90_hits)) if cov90_hits else 1.0,
        "coverage_95": float(np.mean(cov95_hits)) if cov95_hits else 1.0,
        "mean_interval_width": float(np.mean(widths)) if widths else 0.0,
        "ipw_debiased_cov95": float(aci.debiased_coverage if aci.ipw_cov_den > 0 else (np.mean(cov95_hits) if cov95_hits else 1.0)),
        "step_trace": trace_rows if return_step_trace else None,
    }
