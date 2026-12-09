"""Shared leak-free evaluation, estimator-prediction, random-calibration, and cell-bootstrap primitives for TTE Phases 2-6."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

from ..scheduling.dr_vio import DiagnosticCostConfig, bayes_decision_risk, compute_action_voi
from ..scheduling_v2.estimators_v2 import BaseEstimatorV2, build_estimators_v2, norm_cdf_scalar
from ..scheduling_v2.ju325_corrective_and_gate_d import _calibrate_baselines_local
from ..scheduling_v2.manifest_and_data import (
    CausalCellTrajectoryV2,
    build_xjtu_calce_trajectories_for_split,
    load_ju325_honest,
    load_mit_charge_quick,
    load_nasa_clean,
    load_raw_xjtu_or_calce_base_df,
)
from ..scheduling_v2.risk_constrained_scheduler import (
    DebiasedACIState,
    FairBaselineParams,
    SequentialRiskConfig,
    _select_mkr_rcs_action,
    stable_cell_seed,
)

PRIMARY_ESTIMATORS: tuple[str, ...] = ("ec_ssm", "kalman_drift", "gbdt_oof_conformal", "matern_gpr")
PRIMARY_POLICIES: tuple[str, ...] = (
    "fixed_time",
    "uncertainty_threshold",
    "myopic_1step_voi",
    "random_train_calibrated",
    "mkr_rcs",
)


def load_tte_config(project_root: Path) -> tuple[dict[str, Any], str]:
    cfg_path = project_root / "configs_v2" / "tte_experiments" / "TTE_EXPERIMENT_CONFIG.json"
    raw = cfg_path.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def load_unpooled_cohorts(data_dir: Path) -> dict[str, dict[str, Any]]:
    """Load the five unpooled battery cohorts with distinct 0.80 vs 0.85 thresholds."""
    return {
        "JU325_JOULE_RPT": {"h_crit": 0.80, "allow_res": True, "trajs": load_ju325_honest(data_dir), "raw": None},
        "MIT_CHARGE_QUICK": {"h_crit": 0.80, "allow_res": False, "trajs": load_mit_charge_quick(data_dir), "raw": None},
        "NASA_PCOE": {"h_crit": 0.80, "allow_res": False, "trajs": load_nasa_clean(data_dir), "raw": None},
        "XJTU_NCM": {"h_crit": 0.85, "allow_res": False, "trajs": None, "raw": load_raw_xjtu_or_calce_base_df("XJTU", data_dir)},
        "CALCE_LCO": {"h_crit": 0.80, "allow_res": False, "trajs": None, "trajs_src": "CALCE", "raw": load_raw_xjtu_or_calce_base_df("CALCE", data_dir)},
    }


def iter_cell_disjoint_folds(cname: str, info: dict[str, Any], n_splits: int = 5, seed: int = 42):
    """Yield (fold_id, train_trajs, test_trajs) strictly disjoint on physical_cell_id with fold-local XJTU rate bridge."""
    rng = np.random.default_rng(seed)
    if info["trajs"] is not None:
        trajs = info["trajs"]
        perm = rng.permutation(len(trajs))
        for fid, f_idx in enumerate(np.array_split(perm, min(n_splits, len(trajs)))):
            te_set = {int(i) for i in f_idx}
            yield fid, [trajs[i] for i in range(len(trajs)) if i not in te_set], [trajs[i] for i in range(len(trajs)) if i in te_set]
    else:
        src = "XJTU" if cname == "XJTU_NCM" else "CALCE"
        all_trajs = build_xjtu_calce_trajectories_for_split(info["raw"], src, train_cell_ids=None)
        cids = [tr.physical_cell_id for tr in all_trajs]
        perm = rng.permutation(len(cids))
        for fid, f_idx in enumerate(np.array_split(perm, min(n_splits, len(cids)))):
            te_ids = {cids[int(i)] for i in f_idx}
            tr_ids = set(cids) - te_ids
            fold_trajs = build_xjtu_calce_trajectories_for_split(info["raw"], src, train_cell_ids=tr_ids)
            yield fid, [tr for tr in fold_trajs if tr.physical_cell_id in tr_ids], [tr for tr in fold_trajs if tr.physical_cell_id in te_ids]


def prepare_inner_val_split(
    train_trajs: list[CausalCellTrajectoryV2],
    estimator_name: str,
    h_crit: float,
    seed: int = 42,
) -> tuple[BaseEstimatorV2, FairBaselineParams, list[CausalCellTrajectoryV2]] | None:
    """Split train_trajs cleanly into inner train/val once per fold-estimator and fit inner estimator."""
    if len(train_trajs) < 6:
        return None
    rng = np.random.default_rng(seed + 101)
    perm = rng.permutation(len(train_trajs))
    n_tr = max(int(round(0.72 * len(train_trajs))), min(6, len(train_trajs) - 2))
    n_tr = min(n_tr, len(train_trajs) - 2)
    inner_tr = [train_trajs[int(i)] for i in perm[:n_tr]]
    inner_val = [train_trajs[int(i)] for i in perm[n_tr:]][:18]
    inner_est = build_estimators_v2(h_crit=h_crit, seed=seed + 7)[estimator_name].fit(inner_tr)
    inner_bp = _calibrate_baselines_local(inner_tr, inner_est, h_crit, target_full_rate=0.16)
    return inner_est, inner_bp, inner_val


def select_nested_config_for_costs(
    train_trajs: list[CausalCellTrajectoryV2],
    estimator_name: str,
    base_cfg: SequentialRiskConfig,
    primary_fs_budget: float = 0.015,
    seed: int = 42,
    candidates: tuple[tuple[int, float], ...] = ((2, 0.01), (2, 0.02), (3, 0.01), (3, 0.02), (3, 0.04), (6, 0.02)),
    precomputed_inner: tuple[BaseEstimatorV2, FairBaselineParams, list[CausalCellTrajectoryV2]] | None = None,
) -> tuple[SequentialRiskConfig, dict[str, Any]]:
    """Cell-disjoint inner training/validation selector for (horizon_H, risk_epsilon) under any cost scenario."""
    default_cfg = replace(base_cfg, horizon_H=3, risk_epsilon=0.02)
    ctx = precomputed_inner if precomputed_inner is not None else prepare_inner_val_split(train_trajs, estimator_name, base_cfg.h_crit, seed=seed)
    if ctx is None:
        return default_cfg, {"selected_H": 3, "selected_eps": 0.02, "inner_val_cost": np.nan, "inner_val_fs": np.nan}

    inner_est, inner_bp, inner_val = ctx

    evals = []
    for h_cand, eps_cand in candidates:
        cfg_c = replace(base_cfg, horizon_H=int(h_cand), risk_epsilon=float(eps_cand))
        res_c = [eval_policy_on_cell(tr, inner_est, "mkr_rcs", cfg_c, inner_bp, seed=seed + 13) for tr in inner_val]
        cost_c = float(np.mean([r["decision_cost"] for r in res_c]))
        fs_c = float(np.mean([r["false_safe_rate"] for r in res_c]))
        evals.append((0 if fs_c <= primary_fs_budget else 1, fs_c if fs_c > primary_fs_budget else 0.0, cost_c, int(h_cand), float(eps_cand), fs_c))

    evals.sort(key=lambda t: (t[0], t[1], t[2]))
    best = evals[0]
    chosen_cfg = replace(base_cfg, horizon_H=best[3], risk_epsilon=best[4])
    return chosen_cfg, {
        "selected_H": best[3],
        "selected_eps": best[4],
        "inner_val_cost": best[2],
        "inner_val_fs": best[5],
    }


def calibrate_random_action_probs_train_only(
    train_trajs: list[CausalCellTrajectoryV2],
    estimator_name: str,
    selected_cfg: SequentialRiskConfig,
    seed: int = 42,
    precomputed_inner: tuple[BaseEstimatorV2, FairBaselineParams, list[CausalCellTrajectoryV2]] | None = None,
) -> dict[str, float]:
    """Compute eligible-stratum action probabilities strictly from inner training/validation cells (ZERO test access)."""
    ctx = precomputed_inner if precomputed_inner is not None else prepare_inner_val_split(train_trajs, estimator_name, selected_cfg.h_crit, seed=seed)
    if ctx is None:
        inner_tr = train_trajs[: max(len(train_trajs) // 2, 1)]
        inner_val = train_trajs[len(inner_tr) :] or inner_tr
        inner_est = build_estimators_v2(h_crit=selected_cfg.h_crit, seed=seed + 17)[estimator_name].fit(inner_tr)
        inner_bp = _calibrate_baselines_local(inner_tr, inner_est, selected_cfg.h_crit, target_full_rate=0.16)
    else:
        inner_est, inner_bp, inner_val = ctx

    # Tally inner-validation action selections stratified by exact step eligibility (res+quick, quick-only, passive-only)
    counts = {
        "res_quick": {"n": 0, "full_rpt": 0, "quick_test": 0, "res_check": 0, "defer": 0},
        "quick_only": {"n": 0, "full_rpt": 0, "quick_test": 0, "res_check": 0, "defer": 0},
        "passive_only": {"n": 0, "full_rpt": 0, "quick_test": 0, "res_check": 0, "defer": 0},
    }
    for tr in inner_val:
        res = eval_policy_on_cell(
            tr,
            inner_est,
            "mkr_rcs",
            selected_cfg,
            inner_bp,
            seed=seed + 19,
            return_step_trace=True,
        )
        for step in res["step_trace"]:
            if step["can_res"] and step["can_quick"]:
                skey = "res_quick"
            elif step["can_quick"]:
                skey = "quick_only"
            else:
                skey = "passive_only"
            counts[skey]["n"] += 1
            counts[skey][step["action"]] += 1

    # Fallback-safe proportions summing cleanly <= 1.0 in each eligibility stratum
    all_n = sum(v["n"] for v in counts.values())
    global_full = sum(v["full_rpt"] for v in counts.values()) / max(all_n, 1)

    probs: dict[str, float] = {
        "inner_val_cells": float(len(inner_val)),
        "inner_val_decisions": float(all_n),
        "global_full_prob": float(global_full),
        "global_quick_prob": float(sum(v["quick_test"] for v in counts.values()) / max(all_n, 1)),
        "global_res_prob": float(sum(v["res_check"] for v in counts.values()) / max(all_n, 1)),
    }
    for skey, d in counts.items():
        denom = d["n"]
        if denom > 0:
            probs[f"{skey}_p_full"] = float(d["full_rpt"] / denom)
            probs[f"{skey}_p_quick"] = float(d["quick_test"] / denom) if skey != "passive_only" else 0.0
            probs[f"{skey}_p_res"] = float(d["res_check"] / denom) if skey == "res_quick" else 0.0
        else:
            probs[f"{skey}_p_full"] = float(global_full)
            probs[f"{skey}_p_quick"] = 0.0
            probs[f"{skey}_p_res"] = 0.0
    return probs


def _draw_train_calibrated_random_action(
    u: float,
    can_quick: bool,
    can_res: bool,
    probs: dict[str, float],
) -> str:
    if can_res and can_quick:
        skey = "res_quick"
    elif can_quick:
        skey = "quick_only"
    else:
        skey = "passive_only"

    pf = probs[f"{skey}_p_full"]
    pq = probs[f"{skey}_p_quick"] if can_quick else 0.0
    pr = probs[f"{skey}_p_res"] if (can_res and can_quick) else 0.0
    if u < pf:
        return "full_rpt"
    if can_quick and u < pf + pq:
        return "quick_test"
    if can_res and can_quick and u < pf + pq + pr:
        return "res_check"
    return "defer"


def evaluate_passive_estimator_on_cell(
    traj: CausalCellTrajectoryV2,
    est: BaseEstimatorV2,
    h_crit: float,
    horizon_H: int = 3,
    knee_model: str = "bayesian_changepoint",
) -> dict[str, Any]:
    """Evaluate pure passive-monitoring (t=0 anchor only, defer afterwards) estimator point & risk metrics."""
    st = est.init_state(traj)
    D = st["D"]
    T = len(traj.h_true)
    est.observe_diagnostic(st, traj, 0, "full_rpt")

    errs, y_trues, y_preds, sigs = [], [], [], []
    cov90, cov95, widths = [], [], []
    recent_d: list[float] = []
    brier_pairs: list[tuple[float, float]] = []
    step_risks: list[dict[str, float]] = []

    for t in range(1, T):
        pred = est.predict_before_action(st, traj, t)
        y_t = float(traj.h_true[t])
        sig = max(float(pred.sigma), 1e-4)
        err = pred.h_hat - y_t
        y_trues.append(y_t)
        y_preds.append(pred.h_hat)
        errs.append(err)
        sigs.append(sig)
        cov90.append(1.0 if abs(err) <= 1.6448536269514722 * sig else 0.0)
        cov95.append(1.0 if abs(err) <= 1.959963984540054 * sig else 0.0)
        widths.append(2.0 * 1.959963984540054 * sig)

        recent_d.append(max(float(D[t] - D[t - 1]), 1e-4))
        mean_d = float(np.mean(recent_d[-3:]))
        if t + 1 < T:
            fut_d = np.full(horizon_H, mean_d, dtype=float)
            rho_arr, _ = est.knee_prior.joint_path_crossing_risk_batch(
                mu_vec=np.array([pred.h_hat], dtype=float),
                sigma=sig,
                current_rate_abs=pred.local_fade_rate_abs,
                future_d_steps=fut_d,
                h_crit=h_crit,
                knee_model=knee_model,
                rate_std=pred.rate_std,
                cp_prob=pred.cp_prob,
                n_qmc=64,
            )
            rho_pred = float(np.clip(rho_arr[0], 0.0, 1.0))
            end_idx = min(T, t + 1 + horizon_H)
            y_cross = 1.0 if float(np.min(traj.h_true[t + 1 : end_idx])) <= h_crit else 0.0
            brier_pairs.append((rho_pred, y_cross))
            step_risks.append({"rho_pred": rho_pred, "y_cross": y_cross, "h_true": y_t, "h_hat": pred.h_hat, "sigma": sig})

    yt = np.asarray(y_trues, dtype=float)
    yp = np.asarray(y_preds, dtype=float)
    e = np.asarray(errs, dtype=float)
    ss_res = float(np.sum(e ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2)) if len(yt) > 1 else 0.0
    r2_cell = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-10 else float("nan")
    brier = float(np.mean([(p - y) ** 2 for p, y in brier_pairs])) if brier_pairs else float("nan")
    return {
        "cohort": traj.cohort,
        "cell_id": traj.physical_cell_id,
        "estimator": est.name,
        "n_eval_steps": int(len(yt)),
        "soh_mae": float(np.mean(np.abs(e))) if len(e) else 0.0,
        "soh_rmse": float(np.sqrt(np.mean(e ** 2))) if len(e) else 0.0,
        "soh_bias": float(np.mean(e)) if len(e) else 0.0,
        "r2_cell": r2_cell,
        "ss_res": ss_res,
        "y_sum": float(np.sum(yt)),
        "y_sq_sum": float(np.sum(yt ** 2)),
        "coverage_90": float(np.mean(cov90)) if cov90 else 1.0,
        "coverage_95": float(np.mean(cov95)) if cov95 else 1.0,
        "mean_interval_width": float(np.mean(widths)) if widths else 0.0,
        "brier_risk_H3": brier,
        "step_risks": step_risks,
    }


def eval_policy_on_cell(
    traj: CausalCellTrajectoryV2,
    est: BaseEstimatorV2,
    policy: str,
    cfg: SequentialRiskConfig,
    bpar: FairBaselineParams,
    seed: int = 42,
    random_probs: dict[str, float] | None = None,
    cal_sigma_mult: float = 1.0,
    ablation_no_joint_path: bool = False,
    ablation_fixed_lambda: bool = False,
    ablation_one_step_horizon: bool = False,
    ablation_block_action: str | None = None,
    return_step_trace: bool = False,
) -> dict[str, Any]:
    """Unified causal step replay for Phases 2-4 with exact parity to replay_cell_v2 plus full metrics."""
    eff_cfg = cfg
    if ablation_one_step_horizon and cfg.horizon_H != 1:
        eff_cfg = replace(eff_cfg, horizon_H=1)

    cell_seed = stable_cell_seed(seed, traj.physical_cell_id)
    rng = np.random.default_rng(cell_seed)
    st = est.init_state(traj)
    aci = DebiasedACIState(alpha_target=eff_cfg.alpha_target, gamma=eff_cfg.aci_step_gamma)

    T = len(traj.h_true)
    D = st["D"]
    n_full = n_quick = n_res = n_defer = n_audit = 0
    tot_test_cost = tot_dec_loss = bay_hours = 0.0
    false_safe = false_alarm = 0

    y_trues, errs, widths = [], [], []
    cov90_hits, cov95_hits = [], []
    trace_rows: list[dict[str, Any]] = []

    last_full_t = 0
    last_full_ah = float(traj.cum_ah_norm[0])
    last_full_h = float(traj.h_true[0])
    d_anchor_exp = float(D[0])
    day_anchor = float(traj.elapsed_days[0])
    recent_d_steps: list[float] = []
    cum_risk_excess = 0.0
    lambda_dual = float(eff_cfg.lambda_risk_init)

    q_avail_arr = traj.quick_available_mask if traj.quick_available_mask is not None else np.full(T, traj.has_quick_test, dtype=bool)
    has_res_capability = bool(est.res_only_model.enabled and ("quick_delta_res_rel" in traj.quick_feature_names))

    for t in range(T):
        pred = est.predict_before_action(st, traj, t)
        base_sig = pred.sigma * float(cal_sigma_mult)
        if policy in ("mkr_rcs", "mkr_rcs_queue") and bpar.use_aci:
            sig_eff = base_sig * aci.scale_s
        else:
            sig_eff = base_sig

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
        can_quick = bool(traj.has_quick_test and q_avail_arr[t] and ablation_block_action != "quick_test")
        need_quick_sig = can_quick and policy in ("mkr_rcs", "mkr_rcs_queue", "myopic_1step_voi")
        if need_quick_sig:
            _, sig_q_obs = est.quick_model.predict_quick_params(traj, t, float(D[t]))
        else:
            sig_q_obs = 0.12
        can_res = bool(eff_cfg.allow_res_check and has_res_capability and can_quick and ablation_block_action != "res_check")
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
                rk = bayes_decision_risk(pred.h_hat, sig_eff, eff_cfg.h_crit, eff_cfg.c_fs, eff_cfg.c_fa)
                action = "full_rpt" if rk >= bpar.optimised_risk_threshold else "defer"
            elif policy == "myopic_1step_voi":
                dc = DiagnosticCostConfig(
                    h_crit=eff_cfg.h_crit,
                    c_fs=eff_cfg.c_fs,
                    c_fa=eff_cfg.c_fa,
                    c_full_rpt=eff_cfg.c_full_rpt,
                    c_quick_test=eff_cfg.c_quick_test,
                )
                vo = compute_action_voi(pred.h_hat, sig_eff, sig_q_obs, sig_f_obs, dc)
                cands = {"defer": vo["voi_defer"], "full_rpt": vo["voi_full"]}
                if can_quick:
                    cands["quick_test"] = vo["voi_quick"]
                action = max(cands.items(), key=lambda kv: kv[1])[0]
            elif policy == "random_train_calibrated":
                if random_probs is None:
                    raise ValueError("random_train_calibrated requires inner-fold calibrated probabilities")
                r = rng.random()
                action = _draw_train_calibrated_random_action(r, can_quick=can_quick, can_res=can_res, probs=random_probs)
            elif policy == "random_matched_budget":
                r = rng.random()
                if r < bpar.random_full_prob:
                    action = "full_rpt"
                elif can_quick and r < (bpar.random_full_prob + bpar.random_quick_prob):
                    action = "quick_test"
                else:
                    action = "defer"
            elif policy in ("mkr_rcs", "mkr_rcs_queue"):
                fut_arr = (
                    np.zeros(eff_cfg.horizon_H, dtype=float)
                    if ablation_no_joint_path
                    else np.full(eff_cfg.horizon_H, mean_recent_d, dtype=float)
                )
                lam_arg = float(eff_cfg.lambda_risk_init) if ablation_fixed_lambda else lambda_dual
                det_act, rho_def, _ = _select_mkr_rcs_action(
                    pred=pred,
                    sigma_eff=sig_eff,
                    sigma_quick=sig_q_obs,
                    sigma_full=sig_f_obs,
                    future_d_causal=fut_arr,
                    steps_since_full=(t - last_full_t),
                    cum_risk_excess=cum_risk_excess,
                    est=est,
                    has_quick=can_quick,
                    cfg=eff_cfg,
                    queue_load=0.0,
                    include_queue_cost=False,
                    exposure_since_anchor=max(float(D[t]) - d_anchor_exp, 0.0),
                    days_since_anchor=max(float(traj.elapsed_days[t]) - day_anchor, 0.0),
                    sigma_res=sig_r_obs,
                    has_res_check=can_res,
                    lambda_dual=lam_arg,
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
            else:
                raise ValueError(f"Unknown policy: {policy}")

        if action in ("res_check", "quick_test", "full_rpt"):
            est.observe_diagnostic(st, traj, t, action)
            post_pred = est.predict_before_action(st, traj, t)
            post_sig = post_pred.sigma * float(cal_sigma_mult) * (aci.scale_s if (policy in ("mkr_rcs", "mkr_rcs_queue") and bpar.use_aci) else 1.0)
        else:
            post_pred, post_sig = pred, sig_eff

        if t >= 1:
            if action == "full_rpt":
                n_full += 1
                tot_test_cost += eff_cfg.c_full_rpt
                bay_hours += eff_cfg.dur_full_hr
                last_full_t = t
                last_full_ah = float(traj.cum_ah_norm[t])
                last_full_h = float(traj.h_true[t])
                d_anchor_exp = float(D[t])
                day_anchor = float(traj.elapsed_days[t])
                if audit_fired:
                    n_audit += 1
                if policy in ("mkr_rcs", "mkr_rcs_queue") and bpar.use_aci:
                    aci.update(float(traj.h_true[t]), pred.h_hat, pred.sigma * float(cal_sigma_mult), propensity=propensity, weight_ipw=bpar.use_ipw_aci)
            elif action == "quick_test":
                n_quick += 1
                tot_test_cost += eff_cfg.c_quick_test
                bay_hours += eff_cfg.dur_quick_hr
                w_q = (sig_eff ** 2) / max(sig_eff ** 2 + sig_q_obs ** 2, 1e-8)
                d_anchor_exp = d_anchor_exp + w_q * max(float(D[t]) - d_anchor_exp, 0.0)
                day_anchor = day_anchor + w_q * max(float(traj.elapsed_days[t]) - day_anchor, 0.0)
            elif action == "res_check":
                n_res += 1
                tot_test_cost += eff_cfg.c_res_check
                bay_hours += eff_cfg.dur_res_hr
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

            if policy in ("mkr_rcs", "mkr_rcs_queue") and not ablation_fixed_lambda:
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
                        "elapsed_days": float(traj.elapsed_days[t]),
                        "h_true": float(traj.h_true[t]),
                        "h_hat": float(pred.h_hat),
                        "sigma": float(sig_eff),
                        "action": action,
                        "can_quick": can_quick,
                        "can_res": can_res,
                        "is_fail": bool(is_fail),
                        "d_field": int(d_field),
                    }
                )

    n_op = max(T - 1, 1)
    yt_arr = np.asarray(y_trues, dtype=float)
    err_arr = np.asarray(errs, dtype=float)
    ss_res = float(np.sum(err_arr ** 2))
    ss_tot = float(np.sum((yt_arr - np.mean(yt_arr)) ** 2)) if len(yt_arr) > 1 else 0.0
    r2_soh = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-10 else float("nan")

    out: dict[str, Any] = {
        "cohort": traj.cohort,
        "cell_id": traj.physical_cell_id,
        "estimator": est.name,
        "policy": policy,
        "n_opportunities": n_op,
        "soh_mae": float(np.mean(np.abs(err_arr))) if len(err_arr) else 0.0,
        "soh_rmse": float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) else 0.0,
        "soh_bias": float(np.mean(err_arr)) if len(err_arr) else 0.0,
        "r2_soh": r2_soh,
        "false_safe": int(false_safe),
        "false_alarm": int(false_alarm),
        "false_safe_rate": float(false_safe / n_op),
        "false_alarm_rate": float(false_alarm / n_op),
        "full_rpt_count": int(n_full),
        "quick_test_count": int(n_quick),
        "res_check_count": int(n_res),
        "defer_count": int(n_defer),
        "full_rpt_rate": float(n_full / n_op),
        "quick_test_rate": float(n_quick / n_op),
        "res_check_rate": float(n_res / n_op),
        "defer_rate": float(n_defer / n_op),
        "diagnostic_effort_hours": float(bay_hours),
        "mean_step_test_cost": float(tot_test_cost / n_op),
        "mean_step_decision_loss": float(tot_dec_loss / n_op),
        "decision_cost": float((tot_test_cost + tot_dec_loss) / n_op),
        "coverage_90": float(np.mean(cov90_hits)) if cov90_hits else 1.0,
        "coverage_95": float(np.mean(cov95_hits)) if cov95_hits else 1.0,
        "mean_interval_width": float(np.mean(widths)) if widths else 0.0,
        "ipw_debiased_cov95": aci.debiased_coverage if aci.ipw_cov_den > 0 else (float(np.mean(cov95_hits)) if cov95_hits else 1.0),
        "n_audit_draws": int(n_audit),
    }
    if return_step_trace:
        out["step_trace"] = trace_rows
    return out


def bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 3000, seed: int = 42) -> tuple[float, float, float]:
    """Paired cell-level bootstrap mean and 95% confidence interval."""
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = np.mean(arr[idx], axis=1)
    return float(np.mean(arr)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def holm_bonferroni(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    if m == 0:
        return []
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(float(p_vals[idx]) * (m - rank), 1.0)
        prev = max(prev, val)
        adj[idx] = prev
    return adj.tolist()


def safe_paired_wilcoxon(diff: np.ndarray) -> float:
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) < 3:
        return 1.0
    try:
        return float(wilcoxon(nz).pvalue)
    except Exception:
        return 1.0
