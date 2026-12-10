"""Phase 4: Uncertainty Calibration, Train-Only Recalibration, MIT/XJTU Dissections, Ablations A-G, & Cell Trajectories."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import os
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression

from ..scheduling_v2.estimators_v2 import build_estimators_v2
from ..scheduling_v2.ju325_corrective_and_gate_d import _calibrate_baselines_local
from ..scheduling_v2.risk_constrained_scheduler import FairBaselineParams, SequentialRiskConfig
from .common_eval import (
    PRIMARY_ESTIMATORS,
    bootstrap_mean_ci,
    eval_policy_on_cell,
    evaluate_passive_estimator_on_cell,
    iter_cell_disjoint_folds,
    load_tte_config,
    load_unpooled_cohorts,
    prepare_inner_val_split,
    safe_paired_wilcoxon,
    select_nested_config_for_costs,
)


def compute_ece_and_brier(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> tuple[float, float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE), Brier score, and reliability bin table."""
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    y = np.asarray(y_true, dtype=float)
    mask = np.isfinite(p) & np.isfinite(y)
    p, y = p[mask], y[mask]
    if len(p) == 0:
        return float("nan"), float("nan"), []
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_b = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(np.sum(in_b))
        if cnt > 0:
            mp = float(np.mean(p[in_b]))
            my = float(np.mean(y[in_b]))
            ece += (cnt / len(p)) * abs(mp - my)
            bins.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": cnt, "pred_mean": mp, "obs_freq": my})
    return float(ece), brier, bins


def fit_train_only_calibrators(inner_val: list, inner_est, h_crit: float) -> tuple[float, LogisticRegression | None]:
    """Fit conformal 95% residual sigma multiplier and Platt risk calibrator exclusively on inner validation cells."""
    ratios, raw_rhos, y_cross = [], [], []
    for tr in inner_val:
        pm = evaluate_passive_estimator_on_cell(tr, inner_est, h_crit=h_crit, horizon_H=3)
        for sr in pm["step_risks"]:
            ratios.append(abs(sr["h_true"] - sr["h_hat"]) / max(sr["sigma"], 1e-4))
            raw_rhos.append(sr["rho_pred"])
            y_cross.append(sr["y_cross"])

    if len(ratios) >= 15:
        q95_ratio = float(np.quantile(ratios, 0.95))
        s_cal = float(np.clip(q95_ratio / 1.959963984540054, 0.55, 2.50))
    else:
        s_cal = 1.0

    platt = None
    yc_arr = np.asarray(y_cross, dtype=int)
    if len(yc_arr) >= 20 and len(np.unique(yc_arr)) == 2:
        x_log = logit(np.clip(np.asarray(raw_rhos, dtype=float), 1e-4, 1.0 - 1e-4))[:, None]
        platt = LogisticRegression(C=1.0, max_iter=500).fit(x_log, yc_arr)
    return s_cal, platt


def _phase4_fold_worker(args: tuple[str, int, str]) -> dict[str, Any]:
    """Run Steps 4.1 (Calibration), 4.2/4.3 (MIT/XJTU per-cell traces), & 4.4 (Ablations A-G) on one (cohort, fold)."""
    cname, fid, root_str = args
    root = Path(root_str)
    cfg_json, cfg_hash = load_tte_config(root)
    costs = cfg_json["configured_cost_assumptions_normalized"]
    seed_base = int(cfg_json["seed_base"])

    cohorts = load_unpooled_cohorts(root / "data_v2")
    info = cohorts[cname]
    h_crit = float(info["h_crit"])
    allow_res = bool(info["allow_res"])

    tr_sub, te_sub = None, None
    for k_fid, tr_f, te_f in iter_cell_disjoint_folds(cname, info, n_splits=int(cfg_json["n_outer_folds"]), seed=seed_base):
        if k_fid == fid:
            tr_sub, te_sub = tr_f, te_f
            break
    if not tr_sub or not te_sub:
        return {"unc": [], "risk_pts": [], "cal_sched": [], "mit_det": [], "xjtu_det": [], "abl": []}

    unc_rows, risk_pts, cal_sched_rows, mit_rows, xjtu_rows, abl_rows = [], [], [], [], [], []
    base_cfg = SequentialRiskConfig(
        h_crit=h_crit,
        c_fs=float(costs["c_fs_reference"]),
        c_fa=float(costs["c_fa"]),
        c_full_rpt=float(costs["c_full_rpt"]),
        c_quick_test=float(costs["c_quick_test"]),
        c_res_check=float(costs["c_res_check"]),
        dur_full_hr=float(costs["dur_full_hr"]),
        dur_quick_hr=float(costs["dur_quick_hr"]),
        dur_res_hr=float(costs["dur_res_hr"]),
        allow_res_check=allow_res,
    )

    ests = build_estimators_v2(h_crit=h_crit, seed=seed_base + fid)
    for ename in PRIMARY_ESTIMATORS:
        est = ests[ename].fit(tr_sub)
        inner_ctx = prepare_inner_val_split(tr_sub, ename, h_crit=h_crit, seed=seed_base + fid)
        if inner_ctx is not None:
            inner_est, _, inner_val = inner_ctx
            s_cal, platt = fit_train_only_calibrators(inner_val, inner_est, h_crit)
        else:
            s_cal, platt = 1.0, None

        # Step 4.1: Test passive predictions uncalibrated vs train-calibrated
        abs_errs_all, sig_raw_all, c90_raw, c95_raw, w95_raw = [], [], [], [], []
        c90_cal, c95_cal, w95_cal = [], [], []
        for tr in te_sub:
            pm = evaluate_passive_estimator_on_cell(tr, est, h_crit=h_crit, horizon_H=3)
            for sr in pm["step_risks"]:
                err_abs = abs(sr["h_true"] - sr["h_hat"])
                sig = sr["sigma"]
                abs_errs_all.append(err_abs)
                sig_raw_all.append(sig)
                c90_raw.append(1.0 if err_abs <= 1.6448536 * sig else 0.0)
                c95_raw.append(1.0 if err_abs <= 1.9599640 * sig else 0.0)
                w95_raw.append(2.0 * 1.9599640 * sig)
                sig_c = sig * s_cal
                c90_cal.append(1.0 if err_abs <= 1.6448536 * sig_c else 0.0)
                c95_cal.append(1.0 if err_abs <= 1.9599640 * sig_c else 0.0)
                w95_cal.append(2.0 * 1.9599640 * sig_c)

                p_raw = float(sr["rho_pred"])
                if platt is not None:
                    p_cal = float(platt.predict_proba(np.array([[logit(np.clip(p_raw, 1e-4, 1.0 - 1e-4))]]))[0, 1])
                else:
                    p_cal = p_raw
                risk_pts.append(
                    {
                        "cohort": cname,
                        "fold": int(fid),
                        "estimator": ename,
                        "h_true": sr["h_true"],
                        "h_hat": sr["h_hat"],
                        "abs_err": err_abs,
                        "sigma_raw": sig,
                        "sigma_cal": sig_c,
                        "rho_raw": p_raw,
                        "rho_cal": p_cal,
                        "y_cross": sr["y_cross"],
                    }
                )

        corr_val = float(pearsonr(sig_raw_all, abs_errs_all)[0]) if len(sig_raw_all) > 5 and np.std(sig_raw_all) > 1e-9 else float("nan")
        unc_rows.append(
            {
                "cohort": cname,
                "fold": int(fid),
                "estimator": ename,
                "s_cal_multiplier": s_cal,
                "n_eval_steps": len(abs_errs_all),
                "err_sigma_pearson_r": corr_val,
                "cov90_raw": float(np.mean(c90_raw)) if c90_raw else np.nan,
                "cov95_raw": float(np.mean(c95_raw)) if c95_raw else np.nan,
                "width95_raw": float(np.mean(w95_raw)) if w95_raw else np.nan,
                "cov90_train_cal": float(np.mean(c90_cal)) if c90_cal else np.nan,
                "cov95_train_cal": float(np.mean(c95_cal)) if c95_cal else np.nan,
                "width95_train_cal": float(np.mean(w95_cal)) if w95_cal else np.nan,
            }
        )

        # Scheduling calibration test for ec_ssm & gbdt_oof_conformal
        base_p = _calibrate_baselines_local(tr_sub, est, h_crit, target_full_rate=0.16)
        sel_cfg, _ = select_nested_config_for_costs(tr_sub, ename, base_cfg=base_cfg, primary_fs_budget=0.015, seed=seed_base + fid, precomputed_inner=inner_ctx)

        if ename in ("ec_ssm", "gbdt_oof_conformal"):
            for pol in ("mkr_rcs", "uncertainty_threshold"):
                for cal_flag, sm in [("uncalibrated", 1.0), ("train_calibrated", s_cal)]:
                    for tr in te_sub:
                        r = eval_policy_on_cell(tr, est, pol, sel_cfg, base_p, seed=seed_base + fid, cal_sigma_mult=sm)
                        cal_sched_rows.append({**r, "fold": int(fid), "cal_mode": cal_flag, "s_cal": s_cal})

        # Step 4.2 MIT Failure Dissection (split early vs late life & batch)
        if cname == "MIT_CHARGE_QUICK" and ename in ("ec_ssm", "kalman_drift"):
            for pol in ("uncertainty_threshold", "myopic_1step_voi", "mkr_rcs"):
                for tr in te_sub:
                    r = eval_policy_on_cell(tr, est, pol, sel_cfg, base_p, seed=seed_base + fid, return_step_trace=True)
                    steps = r["step_trace"]
                    n_s = len(steps)
                    mid = n_s // 2
                    for half_name, sl in [("early_half", steps[:mid]), ("late_half", steps[mid:])]:
                        if not sl:
                            continue
                        n_h = len(sl)
                        fs_h = sum(1 for s in sl if s["is_fail"] and s["d_field"] == 0)
                        fa_h = sum(1 for s in sl if (not s["is_fail"]) and s["d_field"] == 1)
                        fr_h = sum(1 for s in sl if s["action"] == "full_rpt")
                        qk_h = sum(1 for s in sl if s["action"] == "quick_test")
                        mit_rows.append(
                            {
                                "fold": int(fid),
                                "cell_id": tr.physical_cell_id,
                                "batch": tr.protocol,
                                "ever_eol80": bool(np.any(tr.h_true <= 0.80)),
                                "estimator": ename,
                                "policy": pol,
                                "life_stage": half_name,
                                "n_steps": n_h,
                                "fs_rate": fs_h / n_h,
                                "fa_rate": fa_h / n_h,
                                "full_rpt_rate": fr_h / n_h,
                                "quick_test_rate": qk_h / n_h,
                                "test_cost": (0.35 * fr_h + 0.08 * qk_h) / n_h,
                                "fs_loss": (12.0 * fs_h) / n_h,
                                "fa_loss": (2.0 * fa_h) / n_h,
                                "combined_cost": (0.35 * fr_h + 0.08 * qk_h + 12.0 * fs_h + 2.0 * fa_h) / n_h,
                                "sigma_mean": float(np.mean([s["sigma"] for s in sl])),
                            }
                        )

        # Step 4.3 XJTU Failure Dissection (batch breakdown for ec_ssm)
        if cname == "XJTU_NCM" and ename == "ec_ssm":
            for pol in ("myopic_1step_voi", "mkr_rcs", "fixed_time"):
                for tr in te_sub:
                    r = eval_policy_on_cell(tr, est, pol, sel_cfg, base_p, seed=seed_base + fid)
                    xjtu_rows.append(
                        {
                            "fold": int(fid),
                            "cell_id": tr.physical_cell_id,
                            "batch": tr.protocol,
                            "ever_eol85": bool(np.any(tr.h_true <= 0.85)),
                            "policy": pol,
                            "decision_cost": r["decision_cost"],
                            "test_cost": r["mean_step_test_cost"],
                            "dec_loss": r["mean_step_decision_loss"],
                            "false_safe_rate": r["false_safe_rate"],
                            "false_alarm_rate": r["false_alarm_rate"],
                            "full_rpt_rate": r["full_rpt_rate"],
                            "diagnostic_effort_hours": r["diagnostic_effort_hours"],
                        }
                    )

        # Step 4.4 Systematic Ablations A-G under ec_ssm on JU325, MIT, XJTU, NASA
        if ename == "ec_ssm" and cname in ("JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "XJTU_NCM", "NASA_PCOE"):
            ablation_specs: list[tuple[str, dict[str, Any]]] = [
                ("0_Full_MKR_RCS", {}),
                ("A_No_Joint_Path_Risk", {"ablation_no_joint_path": True}),
                ("B_No_CVaR_Shortfall", {"cfg_override": {"use_cvar_penalty": False}}),
                ("C_Fixed_Lambda", {"ablation_fixed_lambda": True}),
                ("D_No_Physical_Blind_Guard", {"cfg_override": {"use_physical_blind_guard": False}}),
                ("E_Horizon_H1_Myopic", {"ablation_one_step_horizon": True}),
                ("G_No_ACI_Calibration", {"bp_override": {"use_aci": False}}),
                ("G2_Train_Calibrated_Sigma", {"cal_sigma_mult": s_cal}),
            ]
            if cname in ("JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "NASA_PCOE"):
                ablation_specs.append(("F1_Remove_Quick_Test", {"ablation_block_action": "quick_test"}))
            if cname == "JU325_JOULE_RPT":
                ablation_specs.append(("F2_Remove_Res_Check", {"ablation_block_action": "res_check"}))

            for abl_name, kw in ablation_specs:
                cfg_a = replace(sel_cfg, **kw.get("cfg_override", {}))
                bp_a = replace(base_p, **kw.get("bp_override", {}))
                for tr in te_sub:
                    r = eval_policy_on_cell(
                        tr,
                        est,
                        "mkr_rcs",
                        cfg_a,
                        bp_a,
                        seed=seed_base + fid,
                        cal_sigma_mult=float(kw.get("cal_sigma_mult", 1.0)),
                        ablation_no_joint_path=bool(kw.get("ablation_no_joint_path", False)),
                        ablation_fixed_lambda=bool(kw.get("ablation_fixed_lambda", False)),
                        ablation_one_step_horizon=bool(kw.get("ablation_one_step_horizon", False)),
                        ablation_block_action=kw.get("ablation_block_action"),
                    )
                    abl_rows.append({**r, "fold": int(fid), "ablation": abl_name, "config_hash": cfg_hash})

    print(f"  [Phase 4 Worker Done] {cname} fold={fid}", flush=True)
    return {"unc": unc_rows, "risk_pts": risk_pts, "cal_sched": cal_sched_rows, "mit_det": mit_rows, "xjtu_det": xjtu_rows, "abl": abl_rows}


def _plot_calibration_diagnostics(risk_df: pd.DataFrame, out_png: Path) -> None:
    cohorts = ["JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "NASA_PCOE", "XJTU_NCM", "CALCE_LCO"]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=220)

    # Panel A (0,0): Reliability curve for ec_ssm across cohorts (raw vs train-calibrated)
    ax0 = axes[0, 0]
    ax0.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect calibration")
    for cname in cohorts:
        sub = risk_df[(risk_df["cohort"] == cname) & (risk_df["estimator"] == "ec_ssm")]
        _, _, bins_raw = compute_ece_and_brier(sub["rho_raw"].to_numpy(), sub["y_cross"].to_numpy(), n_bins=8)
        if bins_raw:
            ax0.plot([b["pred_mean"] for b in bins_raw], [b["obs_freq"] for b in bins_raw], marker="o", linewidth=1.4, label=f"{cname.split('_')[0]} raw")
    ax0.set_title("Threshold-Crossing Risk Reliability (EC-SSM Raw)", fontsize=10, fontweight="bold")
    ax0.set_xlabel("Predicted P(cross <= h_crit in H=3)")
    ax0.set_ylabel("Empirical Crossing Frequency")
    ax0.legend(fontsize=7.5, frameon=False)
    ax0.grid(alpha=0.25)

    # Panel B (0,1): Raw vs Train-Calibrated Reliability on JU325 & MIT (all 4 estimators)
    ax1 = axes[0, 1]
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.0)
    for cname, ls in [("JU325_JOULE_RPT", "-"), ("MIT_CHARGE_QUICK", ":")]:
        sub = risk_df[(risk_df["cohort"] == cname) & (risk_df["estimator"] == "ec_ssm")]
        _, _, bins_cal = compute_ece_and_brier(sub["rho_cal"].to_numpy(), sub["y_cross"].to_numpy(), n_bins=8)
        if bins_cal:
            ax1.plot([b["pred_mean"] for b in bins_cal], [b["obs_freq"] for b in bins_cal], marker="s", linestyle=ls, label=f"{cname.split('_')[0]} Platt-cal")
    ax1.set_title("Train-Only Platt Calibrated Reliability (EC-SSM)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Calibrated Predicted Risk")
    ax1.set_ylabel("Empirical Crossing Frequency")
    ax1.legend(fontsize=8, frameon=False)
    ax1.grid(alpha=0.25)

    # Panel C (0,2): |err| vs predicted sigma on JU325 (4 estimators)
    ax2 = axes[0, 2]
    for ename in PRIMARY_ESTIMATORS:
        sub = risk_df[(risk_df["cohort"] == "JU325_JOULE_RPT") & (risk_df["estimator"] == ename)].iloc[::8]
        ax2.scatter(sub["sigma_raw"], sub["abs_err"], alpha=0.25, s=10, label=ename)
    xs = np.linspace(0, 0.35, 50)
    ax2.plot(xs, 1.96 * xs, "k--", linewidth=1.0, label="1.96 sigma (95% bound)")
    ax2.set_title("JU325: |Error| vs Predicted Sigma", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Predicted Uncertainty sigma")
    ax2.set_ylabel("Absolute SOH Error")
    ax2.set_xlim(0, 0.38)
    ax2.set_ylim(0, 0.55)
    ax2.legend(fontsize=7.5, frameon=False)
    ax2.grid(alpha=0.25)

    # Panels D-F (1,0..2): Pred vs True SOH parity plots on JU325, MIT, NASA (EC-SSM vs GBDT)
    for ax, cname in zip([axes[1, 0], axes[1, 1], axes[1, 2]], ["JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "NASA_PCOE"]):
        for ename, col in [("ec_ssm", "#1f77b4"), ("gbdt_oof_conformal", "#2ca02c")]:
            sub = risk_df[(risk_df["cohort"] == cname) & (risk_df["estimator"] == ename)].iloc[::5]
            ax.scatter(sub["h_true"], sub["h_hat"], s=8, alpha=0.28, c=col, label=ename)
        ax.plot([0.3, 1.1], [0.3, 1.1], "k--", linewidth=1.0)
        ax.set_title(f"{cname.split('_')[0]}: Predicted vs Measured SOH", fontsize=10, fontweight="bold")
        ax.set_xlabel("Measured SOH")
        ax.set_ylabel("Passive Predicted SOH")
        ax.set_xlim(0.45, 1.08)
        ax.set_ylim(0.45, 1.08)
        ax.legend(fontsize=7.5, frameon=False)
        ax.grid(alpha=0.25)

    fig.suptitle("Phase 4 Uncertainty & Risk Calibration Diagnostics (Outer Test Folds, Open-Loop Passive)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def _plot_ablation_chart(abl_ci_df: pd.DataFrame, out_png: Path) -> None:
    cohorts = ["JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "XJTU_NCM", "NASA_PCOE"]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), dpi=220)
    for ax, cname in zip(axes.ravel(), cohorts):
        sub = abl_ci_df[(abl_ci_df["cohort"] == cname) & (abl_ci_df["ablation"] != "0_Full_MKR_RCS")].copy()
        y = np.arange(len(sub))
        est = sub["delta_cost_mean"].to_numpy()
        lo = est - sub["delta_cost_ci95_lo"].to_numpy()
        hi = sub["delta_cost_ci95_hi"].to_numpy() - est
        cols = ["#d62728" if v > 0 else "#2ca02c" for v in est]
        ax.barh(y, est, xerr=[np.maximum(lo, 0), np.maximum(hi, 0)], color=cols, alpha=0.85, capsize=3)
        ax.axvline(0.0, color="black", linewidth=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["ablation"], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("ΔCost = Ablated − Full MK-RCS (+ means Full MK-RCS helps)")
        ax.set_title(f"{cname} (EC-SSM)", fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Phase 4 Component Ablations (95% Cell Bootstrap CIs; Red = Component Essential, Green = Simplification Helps)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def _plot_representative_trajectories(root: Path, out_png: Path) -> dict[str, str]:
    """Select deterministic representative trajectories by training-rule exposure/EOL (never test-cherry-picked)."""
    cfg_json, _ = load_tte_config(root)
    costs = cfg_json["configured_cost_assumptions_normalized"]
    cohorts = load_unpooled_cohorts(root / "data_v2")

    selected_info: dict[str, str] = {}
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.5), dpi=220)

    # Case 1: JU325 success case (fold 0 median-interval EOL-crossing test cell)
    ju_info = cohorts["JU325_JOULE_RPT"]
    _, tr_ju, te_ju = next(iter_cell_disjoint_folds("JU325_JOULE_RPT", ju_info, 5, 42))
    est_ju = build_estimators_v2(0.80, 42)["ec_ssm"].fit(tr_ju)
    bp_ju = _calibrate_baselines_local(tr_ju, est_ju, 0.80, 0.16)
    cfg_ju = SequentialRiskConfig(h_crit=0.80, horizon_H=3, risk_epsilon=0.02, allow_res_check=True)
    # Deterministic training-rule selection: median length among test cells that cross 0.80
    ju_eol = sorted([c for c in te_ju if np.any(c.h_true <= 0.80)], key=lambda x: x.elapsed_days[-1])
    cell_ju = ju_eol[len(ju_eol) // 2]
    selected_info["ju325_success_cell"] = cell_ju.physical_cell_id

    # Case 2: MIT 2018-02-20 failure / simpler-UNC-wins case (first EOL cell in 2018-02-20 across folds or fold 0)
    mit_info = cohorts["MIT_CHARGE_QUICK"]
    _, tr_mit, te_mit = next(iter_cell_disjoint_folds("MIT_CHARGE_QUICK", mit_info, 5, 42))
    est_mit = build_estimators_v2(0.80, 42)["ec_ssm"].fit(tr_mit)
    bp_mit = _calibrate_baselines_local(tr_mit, est_mit, 0.80, 0.16)
    cfg_mit = SequentialRiskConfig(h_crit=0.80, horizon_H=3, risk_epsilon=0.02, allow_res_check=False)
    mit_cands = [c for c in te_mit if "2018-02-20" in c.protocol and np.any(c.h_true <= 0.80)] or [c for c in te_mit if np.any(c.h_true <= 0.80)]
    cell_mit = sorted(mit_cands, key=lambda x: x.physical_cell_id)[0]
    selected_info["mit_comparison_cell"] = f"{cell_mit.physical_cell_id} ({cell_mit.protocol})"

    cases = [
        (axes[0, 0], axes[1, 0], cell_ju, est_ju, bp_ju, cfg_ju, "uncertainty_threshold", f"JU325 Success Case: {cell_ju.physical_cell_id} (h_crit=0.80)"),
        (axes[0, 1], axes[1, 1], cell_mit, est_mit, bp_mit, cfg_mit, "uncertainty_threshold", f"MIT Stress Batch Case: {cell_mit.physical_cell_id} (h_crit=0.80)"),
    ]
    act_markers = {"full_rpt": ("*", "#d62728", 110, "Full RPT"), "quick_test": ("^", "#2ca02c", 60, "Quick Test"), "res_check": ("d", "#ff7f0e", 45, "Res Check")}

    for ax_top, ax_bot, traj, est, bp, cfg, comp_pol, title in cases:
        res_mkr = eval_policy_on_cell(traj, est, "mkr_rcs", cfg, bp, seed=42, return_step_trace=True)
        res_cmp = eval_policy_on_cell(traj, est, comp_pol, cfg, bp, seed=42, return_step_trace=True)
        tr_m = res_mkr["step_trace"]
        days = np.array([s["elapsed_days"] for s in tr_m])
        ht = np.array([s["h_true"] for s in tr_m])
        hh = np.array([s["h_hat"] for s in tr_m])
        sg = np.array([s["sigma"] for s in tr_m])

        ax_top.plot(days, ht, "k-", linewidth=1.8, label="True SOH")
        ax_top.plot(days, hh, color="#1f77b4", linewidth=1.4, label="EC-SSM h_hat (MK-RCS)")
        ax_top.fill_between(days, hh - 1.96 * sg, hh + 1.96 * sg, color="#1f77b4", alpha=0.18, label="95% CI")
        ax_top.axhline(cfg.h_crit, color="#d62728", linestyle="--", linewidth=1.0, label="h_crit=0.80")
        for act_k, (mk, col, sz, lbl) in act_markers.items():
            idx = [i for i, s in enumerate(tr_m) if s["action"] == act_k]
            if idx:
                ax_top.scatter(days[idx], ht[idx], marker=mk, c=col, s=sz, zorder=5, label=lbl)
        ax_top.set_title(
            f"{title}\nMK-RCS Cost={res_mkr['decision_cost']:.3f} (FS={res_mkr['false_safe']}, {res_mkr['diagnostic_effort_hours']:.1f}h) vs UNC Cost={res_cmp['decision_cost']:.3f} (FS={res_cmp['false_safe']}, {res_cmp['diagnostic_effort_hours']:.1f}h)",
            fontsize=9.2,
            fontweight="bold",
        )
        ax_top.set_ylabel("SOH")
        ax_top.legend(fontsize=7.2, frameon=False, ncol=2)
        ax_top.grid(alpha=0.25)

        # Bottom panel: Uncertainty & action timeline comparison
        tr_c = res_cmp["step_trace"]
        ax_bot.plot(days, sg, color="#1f77b4", linewidth=1.4, label="MK-RCS sigma_eff")
        ax_bot.plot(days, [s["sigma"] for s in tr_c], color="#ff7f0e", linestyle="--", linewidth=1.3, label="UNC sigma")
        ax_bot.axhline(bp.sigma_threshold, color="#ff7f0e", linestyle=":", linewidth=1.0, label=f"UNC thr={bp.sigma_threshold:.3f}")
        ax_bot.set_xlabel("Elapsed Days")
        ax_bot.set_ylabel("Predicted Uncertainty (sigma)")
        ax_bot.legend(fontsize=7.5, frameon=False)
        ax_bot.grid(alpha=0.25)

    fig.suptitle("Phase 4 Representative Cell-Level Trajectories & Action Timelines", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return selected_info


def run_phase4_calibration_and_ablations(project_root: Path, max_workers: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_json, _ = load_tte_config(project_root)
    n_boot = int(cfg_json["n_bootstrap_resamples"])
    seed_base = int(cfg_json["seed_base"])
    out_dir = project_root / "outputs_v2" / "tte_experiments" / "phase_4_calibration_ablations"
    out_dir.mkdir(parents=True, exist_ok=True)

    cohorts_order = ["JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "NASA_PCOE", "XJTU_NCM", "CALCE_LCO"]
    n_folds = int(cfg_json["n_outer_folds"])
    tasks = [(cname, fid, str(project_root)) for cname in cohorts_order for fid in range(n_folds)]
    workers = max_workers or min(8, os.cpu_count() or 4)
    print(f"[Phase 4] Launching {len(tasks)} workers across max_workers={workers}...", flush=True)

    unc_all, risk_pts_all, cal_sched_all, mit_all, xjtu_all, abl_all = [], [], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in [f.result() for f in as_completed([ex.submit(_phase4_fold_worker, t) for t in tasks])]:
            unc_all.extend(res["unc"])
            risk_pts_all.extend(res["risk_pts"])
            cal_sched_all.extend(res["cal_sched"])
            mit_all.extend(res["mit_det"])
            xjtu_all.extend(res["xjtu_det"])
            abl_all.extend(res["abl"])

    df_unc = pd.DataFrame(unc_all)
    df_risk_pts = pd.DataFrame(risk_pts_all)
    df_cal_sched = pd.DataFrame(cal_sched_all)
    df_mit = pd.DataFrame(mit_all)
    df_xjtu = pd.DataFrame(xjtu_all)
    df_abl = pd.DataFrame(abl_all)

    # Summarize Step 4.1 Uncertainty & Risk Calibration
    unc_sum = df_unc.groupby(["cohort", "estimator"], as_index=False)[
        ["s_cal_multiplier", "err_sigma_pearson_r", "cov90_raw", "cov95_raw", "width95_raw", "cov90_train_cal", "cov95_train_cal", "width95_train_cal"]
    ].mean()
    unc_sum.to_csv(out_dir / "UNCERTAINTY_CALIBRATION_RESULTS.csv", index=False, lineterminator="\n")

    risk_sum_rows = []
    for (cname, ename), g in df_risk_pts.groupby(["cohort", "estimator"], sort=False):
        ece_raw, brier_raw, _ = compute_ece_and_brier(g["rho_raw"].to_numpy(), g["y_cross"].to_numpy())
        ece_cal, brier_cal, _ = compute_ece_and_brier(g["rho_cal"].to_numpy(), g["y_cross"].to_numpy())
        risk_sum_rows.append(
            {
                "cohort": cname,
                "estimator": ename,
                "n_risk_eval_steps": int(len(g)),
                "observed_crossing_rate": float(g["y_cross"].mean()),
                "mean_pred_rho_raw": float(g["rho_raw"].mean()),
                "mean_pred_rho_cal": float(g["rho_cal"].mean()),
                "brier_raw": brier_raw,
                "brier_train_cal": brier_cal,
                "ece_raw": ece_raw,
                "ece_train_cal": ece_cal,
            }
        )
    pd.DataFrame(risk_sum_rows).to_csv(out_dir / "RISK_CALIBRATION_RESULTS.csv", index=False, lineterminator="\n")

    cal_sched_sum = df_cal_sched.groupby(["cohort", "estimator", "policy", "cal_mode"], as_index=False)[
        ["decision_cost", "false_safe_rate", "false_alarm_rate", "full_rpt_rate", "diagnostic_effort_hours", "coverage_95", "s_cal"]
    ].mean()
    cal_sched_sum.to_csv(out_dir / "CALIBRATION_SCHEDULING_IMPACT.csv", index=False, lineterminator="\n")

    # Save MIT & XJTU dissections
    mit_stage_sum = df_mit.groupby(["batch", "ever_eol80", "estimator", "policy", "life_stage"], as_index=False)[
        ["combined_cost", "test_cost", "fs_loss", "fa_loss", "fs_rate", "fa_rate", "full_rpt_rate", "quick_test_rate", "sigma_mean", "n_steps"]
    ].mean()
    mit_stage_sum.to_csv(out_dir / "MIT_DISSECTION_RESULTS.csv", index=False, lineterminator="\n")

    xjtu_sum = df_xjtu.groupby(["batch", "policy"], as_index=False)[
        ["decision_cost", "test_cost", "dec_loss", "false_safe_rate", "false_alarm_rate", "full_rpt_rate", "diagnostic_effort_hours"]
    ].mean()
    xjtu_sum.to_csv(out_dir / "XJTU_DISSECTION_RESULTS.csv", index=False, lineterminator="\n")

    # Step 4.4 Ablations + Paired Cell Bootstrap Confidence Intervals vs 0_Full_MKR_RCS
    df_abl.to_csv(out_dir / "ALGORITHM_ABLATION_CELL_LEVEL.csv", index=False, lineterminator="\n")
    abl_sum_rows, abl_ci_rows = [], []
    for (cname, ab), g in df_abl.groupby(["cohort", "ablation"], sort=False):
        dc_m, dc_lo, dc_hi = bootstrap_mean_ci(g["decision_cost"].to_numpy(), n_boot=n_boot, seed=seed_base)
        fs_m, fs_lo, fs_hi = bootstrap_mean_ci(g["false_safe_rate"].to_numpy(), n_boot=n_boot, seed=seed_base + 1)
        eh_m, eh_lo, eh_hi = bootstrap_mean_ci(g["diagnostic_effort_hours"].to_numpy(), n_boot=n_boot, seed=seed_base + 2)
        abl_sum_rows.append(
            {
                "cohort": cname,
                "ablation": ab,
                "n_cells": int(len(g)),
                "decision_cost_mean": dc_m,
                "cost_ci95_lo": dc_lo,
                "cost_ci95_hi": dc_hi,
                "false_safe_rate_mean": fs_m,
                "fs_ci95_lo": fs_lo,
                "fs_ci95_hi": fs_hi,
                "false_alarm_rate_mean": float(g["false_alarm_rate"].mean()),
                "full_rpt_rate_mean": float(g["full_rpt_rate"].mean()),
                "quick_test_rate_mean": float(g["quick_test_rate"].mean()),
                "res_check_rate_mean": float(g["res_check_rate"].mean()),
                "diagnostic_effort_hours_mean": eh_m,
                "hours_ci95_lo": eh_lo,
                "hours_ci95_hi": eh_hi,
            }
        )

    for cname, gc in df_abl.groupby("cohort", sort=False):
        base_df = gc[gc["ablation"] == "0_Full_MKR_RCS"].set_index("cell_id")
        for ab, ga in gc.groupby("ablation", sort=False):
            ga_idx = ga.set_index("cell_id")
            common = sorted(set(base_df.index) & set(ga_idx.index))
            d_cost = ga_idx.loc[common, "decision_cost"].to_numpy() - base_df.loc[common, "decision_cost"].to_numpy()
            d_fs = ga_idx.loc[common, "false_safe_rate"].to_numpy() - base_df.loc[common, "false_safe_rate"].to_numpy()
            d_eh = ga_idx.loc[common, "diagnostic_effort_hours"].to_numpy() - base_df.loc[common, "diagnostic_effort_hours"].to_numpy()
            cm, clo, chi = bootstrap_mean_ci(d_cost, n_boot=n_boot, seed=seed_base + 3)
            fm, flo, fhi = bootstrap_mean_ci(d_fs, n_boot=n_boot, seed=seed_base + 4)
            em, elo, ehi = bootstrap_mean_ci(d_eh, n_boot=n_boot, seed=seed_base + 5)
            abl_ci_rows.append(
                {
                    "cohort": cname,
                    "ablation": ab,
                    "n_paired_cells": len(common),
                    "delta_cost_mean": cm,
                    "delta_cost_ci95_lo": clo,
                    "delta_cost_ci95_hi": chi,
                    "delta_fs_mean": fm,
                    "delta_fs_ci95_lo": flo,
                    "delta_fs_ci95_hi": fhi,
                    "delta_hours_mean": em,
                    "delta_hours_ci95_lo": elo,
                    "delta_hours_ci95_hi": ehi,
                    "wilcoxon_p_raw": safe_paired_wilcoxon(d_cost),
                }
            )

    pd.DataFrame(abl_sum_rows).to_csv(out_dir / "ALGORITHM_ABLATION_RESULTS.csv", index=False, lineterminator="\n")
    df_abl_ci = pd.DataFrame(abl_ci_rows)
    df_abl_ci.to_csv(out_dir / "ABLATION_CONFIDENCE_INTERVALS.csv", index=False, lineterminator="\n")

    # Plots
    _plot_calibration_diagnostics(df_risk_pts, out_dir / "CALIBRATION_DIAGNOSTIC_PLOTS.png")
    _plot_ablation_chart(df_abl_ci, out_dir / "PHASE_4_ABLATIONS.png")
    traj_sel = _plot_representative_trajectories(project_root, out_dir / "CELL_TRAJECTORY_CASE_STUDIES.png")

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_seconds": round(elapsed, 2),
        "risk_eval_points": int(len(df_risk_pts)),
        "ablation_rows": int(len(df_abl)),
        "trajectory_cases": traj_sel,
        "out_dir": str(out_dir),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="TTE Phase 4 Calibration, Failure Analysis, & Ablations")
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args()
    res = run_phase4_calibration_and_ablations(args.project_root.resolve(), max_workers=args.workers)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
