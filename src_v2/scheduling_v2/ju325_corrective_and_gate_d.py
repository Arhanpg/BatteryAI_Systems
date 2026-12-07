"""Section 7 JU325 Corrective Sweep, Gate C Nested Selection, and Gate D Generalization & Sensitivity Analysis."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .estimators_v2 import BaseEstimatorV2, build_estimators_v2
from .manifest_and_data import (
    CausalCellTrajectoryV2,
    build_xjtu_calce_trajectories_for_split,
)
from .risk_constrained_scheduler import (
    FairBaselineParams,
    SequentialRiskConfig,
    replay_cell_v2,
    stable_cell_seed,
)
from ..scheduling.dr_vio import bayes_decision_risk


def _calibrate_baselines_local(
    train_trajs: list[CausalCellTrajectoryV2],
    est: BaseEstimatorV2,
    h_crit: float,
    target_full_rate: float = 0.16,
) -> FairBaselineParams:
    sigs, risks = [], []
    steps_per_cell, ah_per_cell = [], []
    for tr in train_trajs[:25]:
        steps_per_cell.append(max(len(tr.h_true) - 1, 1))
        ah_per_cell.append(max(float(tr.cum_ah_norm[-1]), 1.0))
        st = est.init_state(tr)
        for t in range(len(tr.h_true)):
            p = est.predict_before_action(st, tr, t)
            if t >= 1:
                sigs.append(p.sigma)
                risks.append(bayes_decision_risk(p.h_hat, p.sigma, h_crit, 12.0, 2.0))
            if t % 5 == 0:
                est.observe_diagnostic(st, tr, t, "full_rpt")
    med_t = float(np.median(steps_per_cell)) if steps_per_cell else 20.0
    fixed_step = max(int(round(1.0 / max(target_full_rate, 0.05))), 2)
    fixed_ah = max(float(np.median(ah_per_cell)) / max(target_full_rate * med_t, 1.0), 1.0)
    sig_thr = float(np.quantile(sigs, max(1.0 - target_full_rate, 0.10))) if sigs else 0.022
    risk_thr = float(np.quantile(risks, max(1.0 - target_full_rate, 0.10))) if risks else 0.25
    return FairBaselineParams(
        fixed_step_period=fixed_step,
        fixed_ah_period=fixed_ah,
        delta_q_threshold=0.03,
        sigma_threshold=sig_thr,
        optimised_risk_threshold=risk_thr,
        random_full_prob=target_full_rate,
        random_quick_prob=0.0,
    )


def select_nested_config(
    train_trajs: list[CausalCellTrajectoryV2],
    estimator_name: str,
    h_crit: float,
    allow_res_check: bool,
    primary_fs_budget: float = 0.015,
    seed: int = 42,
) -> tuple[SequentialRiskConfig, dict]:
    """Gate C cell-disjoint nested CV selector for (horizon_H, risk_epsilon) using training cells only."""
    default_cfg = SequentialRiskConfig(
        h_crit=h_crit,
        horizon_H=3,
        risk_epsilon=0.02,
        allow_res_check=allow_res_check,
    )
    if len(train_trajs) < 12:
        return default_cfg, {"selected_H": 3, "selected_eps": 0.02, "inner_val_cost": np.nan, "inner_val_fs": np.nan}

    rng = np.random.default_rng(seed + 101)
    perm = rng.permutation(len(train_trajs))
    n_tr = max(int(0.72 * len(train_trajs)), 6)
    inner_tr = [train_trajs[int(i)] for i in perm[:n_tr]]
    inner_val = [train_trajs[int(i)] for i in perm[n_tr:]][:18]
    if not inner_val:
        return default_cfg, {"selected_H": 3, "selected_eps": 0.02, "inner_val_cost": np.nan, "inner_val_fs": np.nan}

    inner_est = build_estimators_v2(h_crit=h_crit, seed=seed + 7)[estimator_name].fit(inner_tr)
    inner_bp = _calibrate_baselines_local(inner_tr, inner_est, h_crit, target_full_rate=0.16)

    candidates = [
        (2, 0.01),
        (2, 0.02),
        (3, 0.01),
        (3, 0.02),
        (3, 0.04),
        (6, 0.02),
    ]
    evals = []
    for h_cand, eps_cand in candidates:
        cfg_c = SequentialRiskConfig(
            h_crit=h_crit,
            horizon_H=h_cand,
            risk_epsilon=eps_cand,
            allow_res_check=allow_res_check,
        )
        res_c = [replay_cell_v2(tr, inner_est, "mkr_rcs", cfg_c, inner_bp, param_tag=eps_cand, seed=seed + 13) for tr in inner_val]
        cost_c = float(np.mean([r.mean_step_combined_cost for r in res_c]))
        fs_c = float(np.mean([r.false_safe_rate for r in res_c]))
        feasible = fs_c <= primary_fs_budget
        evals.append((feasible, fs_c, cost_c, h_cand, eps_cand))

    feasible_evals = [e for e in evals if e[0]]
    if feasible_evals:
        # Lowest combined cost among feasible inner candidates; tiebreak lower FS
        _, best_fs, best_cost, best_h, best_eps = min(feasible_evals, key=lambda x: (x[2], x[1]))
    else:
        _, best_fs, best_cost, best_h, best_eps = min(evals, key=lambda x: (x[1], x[2]))

    sel_cfg = SequentialRiskConfig(
        h_crit=h_crit,
        horizon_H=int(best_h),
        risk_epsilon=float(best_eps),
        allow_res_check=allow_res_check,
    )
    meta = {
        "selected_H": int(best_h),
        "selected_eps": float(best_eps),
        "inner_val_cost": float(best_cost),
        "inner_val_fs": float(best_fs),
    }
    return sel_cfg, meta


def _summarize_outcomes(
    axis: str,
    label: str,
    estimator: str,
    policy: str,
    outcomes: list,
    extra: dict | None = None,
) -> dict:
    row = {
        "axis": axis,
        "variant": label,
        "estimator": estimator,
        "policy": policy,
        "n_cells": int(len(outcomes)),
        "full_rpt_rate": float(np.mean([r.full_rpt_rate for r in outcomes])),
        "quick_test_rate": float(np.mean([r.quick_test_rate for r in outcomes])),
        "res_check_rate": float(np.mean([r.res_check_rate for r in outcomes])),
        "mean_step_test_cost": float(np.mean([r.mean_step_test_cost for r in outcomes])),
        "mean_step_decision_loss": float(np.mean([r.mean_step_decision_loss for r in outcomes])),
        "mean_step_combined_cost": float(np.mean([r.mean_step_combined_cost for r in outcomes])),
        "false_safe_rate": float(np.mean([r.false_safe_rate for r in outcomes])),
        "false_alarm_rate": float(np.mean([r.false_alarm_rate for r in outcomes])),
        "mae_soh": float(np.mean([r.mae_soh for r in outcomes])),
        "bay_hours_per_cell": float(np.mean([r.bay_hours_per_cell for r in outcomes])),
    }
    if extra:
        row.update(extra)
    return row


def _perturb_trajectory(
    tr: CausalCellTrajectoryV2,
    noise_mult: float = 1.0,
    mask_quick_prob: float = 0.0,
    ah_bias: float = 0.0,
    temp_offset_c: float = 0.0,
    calendar_only: bool = False,
    seed: int = 42,
) -> CausalCellTrajectoryV2:
    rng = np.random.default_rng(stable_cell_seed(seed, tr.physical_cell_id))
    q_feats = tr.quick_features.copy()
    if noise_mult > 1.0 and q_feats.shape[1] > 0:
        # Perturb first two continuous diagnostic signals proportionally to baseline jitter
        col_std = np.maximum(np.std(q_feats, axis=0), 1e-3)
        extra_sd = np.sqrt(max(noise_mult ** 2 - 1.0, 0.0)) * 0.05 * col_std
        q_feats = q_feats + rng.normal(0.0, extra_sd, size=q_feats.shape)

    q_mask = tr.quick_available_mask.copy() if tr.quick_available_mask is not None else np.full(len(tr.h_true), tr.has_quick_test, dtype=bool)
    if mask_quick_prob > 0.0:
        drop = rng.random(len(q_mask)) < mask_quick_prob
        q_mask = q_mask & (~drop)

    delta_ah = tr.delta_ah_norm * (1.0 + ah_bias)
    if calendar_only:
        delta_ah = np.zeros_like(delta_ah)
    cum_ah = np.cumsum(delta_ah)

    return replace(
        tr,
        delta_ah_norm=delta_ah,
        cum_ah_norm=cum_ah,
        temp_c=tr.temp_c + float(temp_offset_c),
        quick_features=q_feats,
        rpt_repeat_sd_rel=float(tr.rpt_repeat_sd_rel * noise_mult),
        quick_available_mask=q_mask,
        has_quick_test=bool(tr.has_quick_test and mask_quick_prob < 1.0 and np.any(q_mask)),
    )


def run_ju325_corrective_sweep(
    ju325_trajs: list[CausalCellTrajectoryV2],
    out_csv: Path,
    seed: int = 42,
) -> pd.DataFrame:
    """Section 7 JU325 systematic corrective ablation across horizon, epsilon, blind guard, 6 knee models, 4 estimators, 4 actions, & noise."""
    t0 = time.perf_counter()
    h_crit = 0.80
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ju325_trajs))
    folds = []
    for fid, f_idx in enumerate(np.array_split(perm, 5)):
        te_set = set(int(i) for i in f_idx)
        folds.append((fid, [ju325_trajs[i] for i in range(len(ju325_trajs)) if i not in te_set], [ju325_trajs[i] for i in range(len(ju325_trajs)) if i in te_set]))

    # Fit estimators once per fold so all axes share identical fold splits
    fold_fits = []
    for fid, tr_sub, te_sub in folds:
        ests = build_estimators_v2(h_crit=h_crit, seed=seed + fid)
        for est in ests.values():
            est.fit(tr_sub)
        bps = {ename: _calibrate_baselines_local(tr_sub, est, h_crit, target_full_rate=0.16) for ename, est in ests.items()}
        fold_fits.append((fid, tr_sub, te_sub, ests, bps))

    rows: list[dict] = []

    # 1. Horizon x Risk Threshold sweep (ec_ssm, 5-fold all 180 held-out cells)
    for H in (1, 2, 3, 6, 12):
        for eps in (0.005, 0.01, 0.02, 0.04, 0.08):
            outs = []
            for fid, _, te_sub, ests, bps in fold_fits:
                cfg = SequentialRiskConfig(h_crit=h_crit, horizon_H=H, risk_epsilon=eps, allow_res_check=True)
                outs.extend(replay_cell_v2(tr, ests["ec_ssm"], "mkr_rcs", cfg, bps["ec_ssm"], param_tag=eps, seed=seed + fid) for tr in te_sub)
            rows.append(_summarize_outcomes("horizon_x_epsilon", f"H={H}_eps={eps:.3f}", "ec_ssm", "mkr_rcs", outs, {"horizon_H": H, "risk_epsilon": eps}))

    # 2. Blind Interval Mode: Physical vs Step-8 vs Unbounded (ec_ssm, 5-fold)
    for b_label, use_phys, max_steps in [
        ("physical_fade_guard", True, 9999.0),
        ("legacy_step_8_guard", False, 8.0),
        ("no_blind_guard", False, 9999.0),
    ]:
        outs = []
        for fid, _, te_sub, ests, bps in fold_fits:
            cfg = SequentialRiskConfig(
                h_crit=h_crit,
                horizon_H=3,
                risk_epsilon=0.02,
                use_physical_blind_guard=use_phys,
                max_blind_steps_base=max_steps,
                allow_res_check=True,
            )
            outs.extend(replay_cell_v2(tr, ests["ec_ssm"], "mkr_rcs", cfg, bps["ec_ssm"], seed=seed + fid) for tr in te_sub)
        rows.append(_summarize_outcomes("blind_guard_mode", b_label, "ec_ssm", "mkr_rcs", outs))

    # 3. All 6 Knee Hazard Models (ec_ssm & kalman_drift, 5-fold)
    for km in ("constant_rate", "piecewise_rate", "bayesian_changepoint", "hidden_state", "scenario_mc", "dro_moment"):
        for ename in ("ec_ssm", "kalman_drift"):
            outs = []
            for fid, _, te_sub, ests, bps in fold_fits:
                cfg = SequentialRiskConfig(h_crit=h_crit, horizon_H=3, risk_epsilon=0.02, knee_model=km, allow_res_check=True)
                outs.extend(replay_cell_v2(tr, ests[ename], "mkr_rcs", cfg, bps[ename], seed=seed + fid) for tr in te_sub)
            rows.append(_summarize_outcomes("knee_model_6way", km, ename, "mkr_rcs", outs, {"knee_model": km}))

    # 4. 4 Estimators x Action-Space (4-action vs 3-action) + Comparators (5-fold)
    for ename in ("ec_ssm", "gbdt_oof_conformal", "matern_gpr", "kalman_drift"):
        for act_label, allow_res in [("4action_with_res_check", True), ("3action_no_res_check", False)]:
            outs = []
            for fid, _, te_sub, ests, bps in fold_fits:
                cfg = SequentialRiskConfig(h_crit=h_crit, horizon_H=3, risk_epsilon=0.02, allow_res_check=allow_res)
                outs.extend(replay_cell_v2(tr, ests[ename], "mkr_rcs", cfg, bps[ename], seed=seed + fid) for tr in te_sub)
            rows.append(_summarize_outcomes("estimator_x_actions", act_label, ename, "mkr_rcs", outs))

        for comp_pol in ("fixed_time", "uncertainty_threshold", "fixed_ah_throughput", "myopic_1step_voi"):
            outs = []
            for fid, _, te_sub, ests, bps in fold_fits:
                cfg = SequentialRiskConfig(h_crit=h_crit)
                outs.extend(replay_cell_v2(tr, ests[ename], comp_pol, cfg, bps[ename], seed=seed + fid) for tr in te_sub)
            rows.append(_summarize_outcomes("estimator_comparators", comp_pol, ename, comp_pol, outs))

    # 5. Measurement Noise Perturbations (1x, 2x, 5x repeatability + quick jitter, folds 0-1)
    for nmult in (1.0, 2.0, 5.0):
        for pol, cfg in [
            ("mkr_rcs", SequentialRiskConfig(h_crit=h_crit, horizon_H=3, risk_epsilon=0.02, allow_res_check=True)),
            ("uncertainty_threshold", SequentialRiskConfig(h_crit=h_crit)),
            ("fixed_time", SequentialRiskConfig(h_crit=h_crit)),
        ]:
            outs = []
            for fid, _, te_sub, ests, bps in fold_fits[:2]:
                te_p = [_perturb_trajectory(tr, noise_mult=nmult, seed=seed + fid) for tr in te_sub]
                outs.extend(replay_cell_v2(tr, ests["ec_ssm"], pol, cfg, bps["ec_ssm"], seed=seed + fid) for tr in te_p)
            rows.append(_summarize_outcomes("noise_perturbation", f"noise_{nmult:.0f}x", "ec_ssm", pol, outs, {"noise_mult": nmult}))

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[Section 7 JU325 Corrective Sweep] Saved {len(df)} rows to {out_csv.name} in {time.perf_counter() - t0:.1f}s", flush=True)
    return df


def run_gate_d_generalization_and_sensitivities(
    cohorts: dict[str, dict],
    m_dir: Path,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gate D: Leave-one-group-out within cohorts, cross-cohort transfer, separated 0.80 vs 0.85, and sensitivity matrix."""
    t0 = time.perf_counter()
    gen_rows: list[dict] = []

    def _eval_split(split_type: str, cohort_label: str, holdout_group: str, tr_sub: list, te_sub: list, h_crit: float, allow_res: bool = False):
        if len(tr_sub) < 3 or not te_sub:
            return
        est = build_estimators_v2(h_crit=h_crit, seed=seed)["ec_ssm"].fit(tr_sub)
        bp = _calibrate_baselines_local(tr_sub, est, h_crit, target_full_rate=0.16)
        cfg = SequentialRiskConfig(h_crit=h_crit, horizon_H=3, risk_epsilon=0.02, allow_res_check=allow_res)
        for pol in ("mkr_rcs", "fixed_time", "uncertainty_threshold"):
            outs = [replay_cell_v2(tr, est, pol, cfg, bp, seed=seed) for tr in te_sub]
            gen_rows.append(
                {
                    "split_type": split_type,
                    "cohort": cohort_label,
                    "holdout_group": holdout_group,
                    "h_crit": h_crit,
                    "estimator": "ec_ssm",
                    "policy": pol,
                    "n_train_cells": len(tr_sub),
                    "n_test_cells": len(te_sub),
                    "full_rpt_rate": float(np.mean([r.full_rpt_rate for r in outs])),
                    "quick_test_rate": float(np.mean([r.quick_test_rate for r in outs])),
                    "mean_step_combined_cost": float(np.mean([r.mean_step_combined_cost for r in outs])),
                    "false_safe_rate": float(np.mean([r.false_safe_rate for r in outs])),
                    "mae_soh": float(np.mean([r.mae_soh for r in outs])),
                }
            )

    # 1. Within-cohort Leave-One-Protocol / Tier / Temp / Batch-Out
    for cname, split_type, allow_res in [
        ("JU325_JOULE_RPT", "leave_one_capacity_tier_out", True),
        ("MIT_CHARGE_QUICK", "leave_one_batch_out", False),
        ("NASA_PCOE", "leave_one_temp_out", False),
    ]:
        info = cohorts[cname]
        trajs = info["trajs"]
        h_crit = float(info["h_crit"])
        for grp in sorted(set(tr.protocol for tr in trajs)):
            tr_sub = [tr for tr in trajs if tr.protocol != grp]
            te_sub = [tr for tr in trajs if tr.protocol == grp]
            _eval_split(split_type, cname, grp, tr_sub, te_sub, h_crit, allow_res=allow_res)

    for cname, src, split_type in [("XJTU_NCM", "XJTU", "leave_one_protocol_out"), ("CALCE_LCO", "CALCE", "leave_one_subcohort_out")]:
        info = cohorts[cname]
        h_crit = float(info["h_crit"])
        raw = info["raw"]
        all_trajs = build_xjtu_calce_trajectories_for_split(raw, src, train_cell_ids=None)
        for grp in sorted(set(tr.protocol for tr in all_trajs)):
            tr_ids = {tr.physical_cell_id for tr in all_trajs if tr.protocol != grp}
            te_ids = {tr.physical_cell_id for tr in all_trajs if tr.protocol == grp}
            if len(tr_ids) < 3 or not te_ids:
                continue
            fold_trajs = build_xjtu_calce_trajectories_for_split(raw, src, train_cell_ids=tr_ids)
            _eval_split(
                split_type,
                cname,
                grp,
                [tr for tr in fold_trajs if tr.physical_cell_id in tr_ids],
                [tr for tr in fold_trajs if tr.physical_cell_id in te_ids],
                h_crit,
                allow_res=False,
            )

    # 2. Cross-cohort physical transfer (no pooling: train on passive/source cohort, test zero-shot on target cohort with has_quick=False)
    mit_trajs = cohorts["MIT_CHARGE_QUICK"]["trajs"]
    xjtu_trajs = build_xjtu_calce_trajectories_for_split(cohorts["XJTU_NCM"]["raw"], "XJTU", train_cell_ids=None)
    calce_trajs = build_xjtu_calce_trajectories_for_split(cohorts["CALCE_LCO"]["raw"], "CALCE", train_cell_ids=None)
    mit_passive = [replace(tr, has_quick_test=False, quick_available_mask=np.zeros(len(tr.h_true), dtype=bool)) for tr in mit_trajs]

    _eval_split("cross_cohort_transfer", "MIT_TO_XJTU", "XJTU_h0.85", mit_passive, xjtu_trajs, 0.85)
    _eval_split("cross_cohort_transfer", "XJTU_TO_MIT", "MIT_h0.80", xjtu_trajs, mit_passive, 0.80)
    _eval_split("cross_cohort_transfer", "CALCE_TO_XJTU", "XJTU_h0.85", calce_trajs, xjtu_trajs, 0.85)
    _eval_split("cross_cohort_transfer", "MIT_TO_CALCE", "CALCE_h0.80", mit_passive, calce_trajs, 0.80)

    gen_df = pd.DataFrame(gen_rows)
    gen_df.to_csv(m_dir / "confirmatory_gate_d_generalization.csv", index=False)

    # 3. Separated Thresholds (0.80 vs 0.85) & Sensitivity Matrix
    sens_rows: list[dict] = []
    for cname, trajs_all, base_h, allow_res in [
        ("JU325_JOULE_RPT", cohorts["JU325_JOULE_RPT"]["trajs"], 0.80, True),
        ("MIT_CHARGE_QUICK", cohorts["MIT_CHARGE_QUICK"]["trajs"], 0.80, False),
        ("XJTU_NCM", xjtu_trajs, 0.85, False),
    ]:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(trajs_all))
        n_te = min(40, max(len(trajs_all) // 3, 6))
        tr_sub = [trajs_all[int(i)] for i in perm[n_te:]]
        te_sub = [trajs_all[int(i)] for i in perm[:n_te]]

        def _run_sens(axis: str, setting: str, tr_list: list, te_list: list, h_use: float, km: str = "bayesian_changepoint", cal_only: bool = False):
            est_s = build_estimators_v2(h_crit=h_use, seed=seed)["ec_ssm"].fit(tr_list)
            bp_s = _calibrate_baselines_local(tr_list, est_s, h_use, target_full_rate=0.16)
            cfg_s = SequentialRiskConfig(h_crit=h_use, horizon_H=3, risk_epsilon=0.02, knee_model=km, allow_res_check=allow_res)
            for pol in ("mkr_rcs", "fixed_time", "uncertainty_threshold"):
                outs = [replay_cell_v2(tr, est_s, pol, cfg_s, bp_s, seed=seed) for tr in te_list]
                sens_rows.append(
                    {
                        "cohort": cname,
                        "sensitivity_axis": axis,
                        "setting": setting,
                        "h_crit": h_use,
                        "policy": pol,
                        "n_cells": len(te_list),
                        "full_rpt_rate": float(np.mean([r.full_rpt_rate for r in outs])),
                        "quick_test_rate": float(np.mean([r.quick_test_rate for r in outs])),
                        "mean_step_combined_cost": float(np.mean([r.mean_step_combined_cost for r in outs])),
                        "false_safe_rate": float(np.mean([r.false_safe_rate for r in outs])),
                    }
                )

        # Separated 0.80 vs 0.85 threshold reporting
        for h_val in (0.80, 0.85):
            n_reaching = sum(int(np.any(tr.h_true <= h_val)) for tr in te_sub)
            _run_sens("threshold_separation", f"h_crit={h_val:.2f}_cells_reaching={n_reaching}", tr_sub, te_sub, h_val)

        # Missing quick observations (50%, 100% mask on quick-capable cohorts)
        if any(tr.has_quick_test for tr in te_sub):
            for mp in (0.5, 1.0):
                te_m = [_perturb_trajectory(tr, mask_quick_prob=mp, seed=seed) for tr in te_sub]
                _run_sens("missing_quick_obs", f"mask_{int(mp*100)}pct", tr_sub, te_m, base_h)

        # RPT error 3x & Ah/temp sensor bias (+10% Ah, +5C)
        te_err = [_perturb_trajectory(tr, noise_mult=3.0, seed=seed) for tr in te_sub]
        _run_sens("rpt_noise", "rpt_sd_3x", tr_sub, te_err, base_h)
        te_bias = [_perturb_trajectory(tr, ah_bias=0.10, temp_offset_c=5.0, seed=seed) for tr in te_sub]
        _run_sens("sensor_bias", "ah_+10pct_temp_+5C", tr_sub, te_bias, base_h)

        # Calendar-only vs throughput+calendar exposure
        tr_cal = [_perturb_trajectory(tr, calendar_only=True, seed=seed) for tr in tr_sub]
        te_cal = [_perturb_trajectory(tr, calendar_only=True, seed=seed) for tr in te_sub]
        _run_sens("exposure_basis", "calendar_only_no_ah", tr_cal, te_cal, base_h)

        # Early-knee vs late-knee cohort slices (fast fading vs slow fading cells)
        eol_idx = [int(np.argmax(tr.h_true <= base_h)) if np.any(tr.h_true <= base_h) else len(tr.h_true) for tr in te_sub]
        med_eol = float(np.median(eol_idx))
        early_te = [tr for tr, e in zip(te_sub, eol_idx) if e <= med_eol]
        late_te = [tr for tr, e in zip(te_sub, eol_idx) if e > med_eol]
        if early_te and late_te:
            _run_sens("knee_timing_slice", "early_knee_fast_fade", tr_sub, early_te, base_h)
            _run_sens("knee_timing_slice", "late_knee_slow_fade", tr_sub, late_te, base_h)

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(m_dir / "confirmatory_gate_d_sensitivities.csv", index=False)
    print(f"[Gate D] Saved {len(gen_df)} generalization rows & {len(sens_df)} sensitivity rows in {time.perf_counter() - t0:.1f}s", flush=True)
    return gen_df, sens_df


def plot_ju325_and_gate_d_figure(ju_df: pd.DataFrame, gen_df: pd.DataFrame, out_png: Path) -> None:
    """Create Fig 4 summarizing Section 7 JU325 corrective sweep & Gate D generalization."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=240)

    # Panel A: Horizon x Epsilon heatmap/curves on JU325 (ec_ssm)
    ax = axes[0, 0]
    h_sub = ju_df[ju_df["axis"] == "horizon_x_epsilon"]
    for eps, g in h_sub.groupby("risk_epsilon"):
        g = g.sort_values("horizon_H")
        ax.plot(g["horizon_H"], g["mean_step_combined_cost"], "o-", label=f"eps={eps:.3f}")
    ax.set_xlabel("Prediction Horizon H (epochs)")
    ax.set_ylabel("Mean Step Combined Cost")
    ax.set_title("JU325 Corrective Sweep: Horizon H vs Risk Budget (ec_ssm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel B: 6 Knee Models + Blind Guard Comparison on JU325
    ax = axes[0, 1]
    km_sub = ju_df[(ju_df["axis"] == "knee_model_6way") & (ju_df["estimator"] == "ec_ssm")].sort_values("mean_step_combined_cost")
    ax.barh(km_sub["variant"], km_sub["mean_step_combined_cost"], color="#2b6cb0")
    ax.set_xlabel("Mean Step Combined Cost")
    ax.set_title("JU325: Six Knee Hazard Models (ec_ssm)")
    ax.grid(axis="x", alpha=0.3)

    # Panel C: 4 Estimators x 4-action vs 3-action vs Fixed Time & Uncertainty
    ax = axes[1, 0]
    est_sub = ju_df[ju_df["axis"].isin(["estimator_x_actions", "estimator_comparators"])]
    piv = est_sub.pivot_table(index="estimator", columns="variant", values="mean_step_combined_cost")
    keep_cols = [c for c in ("4action_with_res_check", "3action_no_res_check", "uncertainty_threshold", "fixed_time") if c in piv.columns]
    piv[keep_cols].plot(kind="bar", ax=ax, width=0.8)
    ax.set_ylabel("Mean Step Combined Cost")
    ax.set_title("JU325: 4 Estimators & 4-Action (Res_SS + RPT_HighC + Full RPT)")
    ax.tick_params(axis="x", rotation=15, labelsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7)

    # Panel D: Gate D Leave-One-Group-Out & Cross-Cohort Cost Comparison
    ax = axes[1, 1]
    g_agg = gen_df.groupby(["cohort", "policy"], as_index=False)["mean_step_combined_cost"].mean()
    gpiv = g_agg.pivot(index="cohort", columns="policy", values="mean_step_combined_cost")
    gcols = [c for c in ("mkr_rcs", "fixed_time", "uncertainty_threshold") if c in gpiv.columns]
    gpiv[gcols].plot(kind="bar", ax=ax, width=0.78)
    ax.set_ylabel("Mean Step Combined Cost")
    ax.set_title("Gate D: Out-of-Protocol / Tier / Temp & Cross-Cohort Transfer")
    ax.tick_params(axis="x", rotation=22, labelsize=7.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)
