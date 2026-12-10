"""Phase 3: Cost Sensitivity (c_FS & Diagnostic Multipliers), 2D Heatmaps, & True Non-Dominated Pareto Frontiers."""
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

from ..scheduling_v2.estimators_v2 import build_estimators_v2
from ..scheduling_v2.ju325_corrective_and_gate_d import _calibrate_baselines_local
from ..scheduling_v2.risk_constrained_scheduler import FairBaselineParams, SequentialRiskConfig
from .common_eval import (
    PRIMARY_ESTIMATORS,
    bootstrap_mean_ci,
    eval_policy_on_cell,
    iter_cell_disjoint_folds,
    load_tte_config,
    load_unpooled_cohorts,
    prepare_inner_val_split,
    select_nested_config_for_costs,
)

# Predeclared Phase 3 scenario grid (c_fs, m_test, quick_mult, label)
COST_SCENARIOS: tuple[tuple[float, float, float, str], ...] = (
    # Step 3.1 + Step 3.4 grid (4, 8, 12, 20, 30 at m_test=1.0; plus corners of 3x3 grid)
    (4.0, 0.5, 1.0, "cfs4_m0p5"),
    (4.0, 1.0, 1.0, "cfs4_m1p0"),
    (4.0, 2.0, 1.0, "cfs4_m2p0"),
    (8.0, 1.0, 1.0, "cfs8_m1p0"),
    (12.0, 0.5, 1.0, "cfs12_m0p5"),
    (12.0, 1.0, 1.0, "cfs12_m1p0_ref"),
    (12.0, 2.0, 1.0, "cfs12_m2p0"),
    (20.0, 1.0, 1.0, "cfs20_m1p0"),
    (30.0, 0.5, 1.0, "cfs30_m0p5"),
    (30.0, 1.0, 1.0, "cfs30_m1p0"),
    (30.0, 2.0, 1.0, "cfs30_m2p0"),
    # Step 3.2 Experiment B: full-vs-quick relative price shift at c_fs=12.0, c_full=0.35
    (12.0, 1.0, 0.25, "cfs12_quick_cheap_0p25x"),
    (12.0, 1.0, 2.50, "cfs12_quick_exp_2p50x"),
)

# Extra Pareto operating curve configurations beyond (H, eps) nested-tuned points
PARETO_FIXED_PERIODS: tuple[int, ...] = (2, 3, 5, 8, 12)
PARETO_UNC_QUANTILES: tuple[float, ...] = (0.50, 0.70, 0.84, 0.92)
PARETO_MKR_EPSILONS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.04, 0.08)


def compute_pareto_nondominated(effort: np.ndarray, fs_rate: np.ndarray, tol: float = 1e-12) -> list[bool]:
    """Return True for every point NOT strictly dominated in (effort, false_safe_rate) minimization."""
    n = len(effort)
    flags = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (effort[j] <= effort[i] + tol and fs_rate[j] <= fs_rate[i] + tol) and (
                effort[j] < effort[i] - tol or fs_rate[j] < fs_rate[i] - tol
            ):
                flags[i] = False
                break
    return flags


def _calibrate_unc_quantiles_train_only(
    train_trajs: list,
    est,
    quantiles: tuple[float, ...],
) -> dict[float, float]:
    """Train-only quantile thresholds for uncertainty_threshold Pareto sweep."""
    sigs = []
    for tr in train_trajs[:25]:
        st = est.init_state(tr)
        for t in range(len(tr.h_true)):
            p = est.predict_before_action(st, tr, t)
            if t >= 1:
                sigs.append(p.sigma)
            if t % 5 == 0:
                est.observe_diagnostic(st, tr, t, "full_rpt")
    if not sigs:
        return {q: 0.022 for q in quantiles}
    return {q: float(np.quantile(sigs, q)) for q in quantiles}


def _evaluate_fold_worker(args: tuple[str, int, str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute all Phase 3 cost sensitivity & Pareto sweeps for one (cohort, fold) fitting estimators once."""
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
        return [], []

    sens_cell_rows: list[dict[str, Any]] = []
    pareto_cell_rows: list[dict[str, Any]] = []

    ests = build_estimators_v2(h_crit=h_crit, seed=seed_base + fid)
    for ename in PRIMARY_ESTIMATORS:
        est = ests[ename].fit(tr_sub)
        inner_ctx = prepare_inner_val_split(tr_sub, ename, h_crit=h_crit, seed=seed_base + fid)
        base_p = _calibrate_baselines_local(tr_sub, est, h_crit, target_full_rate=0.16)
        unc_q_thrs = _calibrate_unc_quantiles_train_only(tr_sub, est, PARETO_UNC_QUANTILES)

        # 1. Cost Sensitivity Grid (13 scenarios; skip quick-ratio shifts on passive cohorts without quick tests)
        for c_fs, m_test, q_mult, scen_id in COST_SCENARIOS:
            if q_mult != 1.0 and cname in ("XJTU_NCM", "CALCE_LCO"):
                continue
            c_full = float(costs["c_full_rpt"]) * m_test
            c_quick = float(costs["c_quick_test"]) * m_test * q_mult
            c_res = float(costs["c_res_check"]) * m_test * q_mult
            base_cfg = SequentialRiskConfig(
                h_crit=h_crit,
                c_fs=float(c_fs),
                c_fa=float(costs["c_fa"]),
                c_full_rpt=c_full,
                c_quick_test=c_quick,
                c_res_check=c_res,
                dur_full_hr=float(costs["dur_full_hr"]),
                dur_quick_hr=float(costs["dur_quick_hr"]),
                dur_res_hr=float(costs["dur_res_hr"]),
                lambda_risk_init=float(c_fs),
                lambda_max=max(48.0, 4.0 * float(c_fs)),
                allow_res_check=allow_res,
            )
            sel_cfg, nest_meta = select_nested_config_for_costs(
                tr_sub,
                ename,
                base_cfg=base_cfg,
                primary_fs_budget=0.015,
                seed=seed_base + fid,
                precomputed_inner=inner_ctx,
            )
            for pname in ("fixed_time", "uncertainty_threshold", "myopic_1step_voi", "mkr_rcs"):
                for tr in te_sub:
                    res = eval_policy_on_cell(tr, est, policy=pname, cfg=sel_cfg, bpar=base_p, seed=seed_base + fid)
                    sens_cell_rows.append(
                        {
                            **res,
                            "fold": int(fid),
                            "scenario_id": scen_id,
                            "c_fs": float(c_fs),
                            "m_test": float(m_test),
                            "quick_mult": float(q_mult),
                            "c_full_rpt": c_full,
                            "c_quick_test": c_quick,
                            "c_res_check": c_res,
                            "selected_H": int(sel_cfg.horizon_H),
                            "selected_eps": float(sel_cfg.risk_epsilon),
                            "config_hash": cfg_hash,
                        }
                    )

        # 2. Extra Pareto Operating Points at Reference Costs (c_fs=12.0, m_test=1.0)
        ref_cfg = SequentialRiskConfig(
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
        # 2a. Fixed-time sweep across periods
        if ename == "ec_ssm":
            # Evaluate fixed_time under ec_ssm AND representative uncertainty sweep across all estimators
            pass
        for per in PARETO_FIXED_PERIODS:
            bp_per = replace(base_p, fixed_step_period=per)
            for tr in te_sub:
                res = eval_policy_on_cell(tr, est, "fixed_time", ref_cfg, bp_per, seed=seed_base + fid)
                pareto_cell_rows.append({**res, "fold": int(fid), "config_label": f"fixed_T={per}", "op_param": float(per)})

        for q_val, thr_sig in unc_q_thrs.items():
            bp_q = replace(base_p, sigma_threshold=thr_sig)
            for tr in te_sub:
                res = eval_policy_on_cell(tr, est, "uncertainty_threshold", ref_cfg, bp_q, seed=seed_base + fid)
                pareto_cell_rows.append({**res, "fold": int(fid), "config_label": f"unc_q={q_val:.2f}", "op_param": float(q_val)})

        for eps_val in PARETO_MKR_EPSILONS:
            cfg_e = replace(ref_cfg, horizon_H=3, risk_epsilon=float(eps_val))
            for tr in te_sub:
                res = eval_policy_on_cell(tr, est, "mkr_rcs", cfg_e, base_p, seed=seed_base + fid)
                pareto_cell_rows.append({**res, "fold": int(fid), "config_label": f"mkr_eps={eps_val:.3f}", "op_param": float(eps_val)})

    print(f"  [Phase 3 Worker Done] {cname} fold={fid}", flush=True)
    return sens_cell_rows, pareto_cell_rows


def _plot_pareto_frontiers(pareto_df: pd.DataFrame, out_png: Path) -> None:
    cohorts = ["JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "NASA_PCOE", "XJTU_NCM", "CALCE_LCO"]
    titles = {
        "JU325_JOULE_RPT": "JU325 (h_crit=0.80, N=180)",
        "MIT_CHARGE_QUICK": "MIT (h_crit=0.80, N=141)",
        "NASA_PCOE": "NASA (h_crit=0.80, N=23)",
        "XJTU_NCM": "XJTU (h_crit=0.85, N=55)",
        "CALCE_LCO": "CALCE (h_crit=0.80, N=18)",
    }
    colors = {"fixed_time": "#4e79a7", "uncertainty_threshold": "#f28e2b", "myopic_1step_voi": "#59a14f", "mkr_rcs": "#e15759"}
    markers = {"fixed_time": "s", "uncertainty_threshold": "^", "myopic_1step_voi": "D", "mkr_rcs": "o"}

    # Plot representative best-performing / primary estimators cleanly (all cohort operating points, highlighting non-dominated frontier)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=220)
    panel_axes = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]

    for ax, cname in zip(panel_axes, cohorts):
        sub = pareto_df[(pareto_df["cohort"] == cname) & (pareto_df["estimator"].isin(["ec_ssm", "kalman_drift"]))]
        for pol in ("fixed_time", "uncertainty_threshold", "myopic_1step_voi", "mkr_rcs"):
            sp = sub[sub["policy"] == pol]
            if len(sp) == 0:
                continue
            ax.scatter(
                sp["diagnostic_effort_hours_mean"],
                sp["false_safe_rate_mean"] * 100.0,
                c=colors[pol],
                marker=markers[pol],
                s=42 if pol != "mkr_rcs" else 56,
                alpha=0.82,
                edgecolors="white" if pol != "mkr_rcs" else "black",
                linewidths=0.6,
                label=pol,
            )
        # Connect cohort-level global non-dominated frontier across EC-SSM & Kalman-Drift
        front = sub[sub["is_cohort_global_pareto"]].sort_values("diagnostic_effort_hours_mean")
        if len(front) >= 2:
            ax.plot(
                front["diagnostic_effort_hours_mean"],
                front["false_safe_rate_mean"] * 100.0,
                linestyle="-",
                color="#111111",
                linewidth=1.7,
                label="Non-dominated frontier",
            )
        ax.axhline(1.0, color="#d62728", linestyle="--", linewidth=1.1, label="1% primary FS target" if cname == "JU325_JOULE_RPT" else None)
        ax.axhline(2.0, color="#ff7f0e", linestyle=":", linewidth=1.1, label="2% secondary FS target" if cname == "JU325_JOULE_RPT" else None)
        ax.set_title(titles[cname], fontsize=10, fontweight="bold")
        ax.set_xlabel("Diagnostic Effort (Bay Hours / Cell)")
        ax.set_ylabel("False-Safe Rate (%)")
        ax.set_ylim(bottom=-0.15)
        ax.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].axis("off")
    axes[1, 2].legend(handles, labels, loc="center", fontsize=9.5, frameon=True, title="Policy & Frontier Legend")
    fig.suptitle("Phase 3 Effort-vs-Risk Pareto Frontiers by Cohort (EC-SSM & Kalman-Drift Operating Points)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def _plot_cost_heatmaps(grid_df: pd.DataFrame, out_png: Path) -> None:
    cohorts = ["JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "NASA_PCOE", "XJTU_NCM", "CALCE_LCO"]
    short_c = {"JU325_JOULE_RPT": "JU325 (0.80)", "MIT_CHARGE_QUICK": "MIT (0.80)", "NASA_PCOE": "NASA (0.80)", "XJTU_NCM": "XJTU (0.85)", "CALCE_LCO": "CALCE (0.80)"}
    cfs_vals = [4.0, 12.0, 30.0]
    m_vals = [0.5, 1.0, 2.0]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.8), dpi=220)
    panel_axes = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]

    # Plot Delta Cost = Cost(MK-RCS) - Cost(Best Simpler Comparator among fixed/UNC/VOI) under ec_ssm
    for ax, cname in zip(panel_axes, cohorts):
        sub = grid_df[(grid_df["cohort"] == cname) & (grid_df["estimator"] == "ec_ssm")]
        mat = np.full((3, 3), np.nan)
        ann = [["" for _ in range(3)] for _ in range(3)]
        for i, cfs in enumerate(cfs_vals):
            for j, mt in enumerate(m_vals):
                sc = sub[(sub["c_fs"] == cfs) & (sub["m_test"] == mt)]
                mkr = sc[sc["policy"] == "mkr_rcs"]
                simp = sc[sc["policy"].isin(["fixed_time", "uncertainty_threshold", "myopic_1step_voi"])]
                if len(mkr) and len(simp):
                    mc = float(mkr["decision_cost_mean"].iloc[0])
                    mfs = float(mkr["false_safe_rate_mean"].iloc[0]) * 100.0
                    best_idx = simp["decision_cost_mean"].idxmin()
                    scost = float(simp.loc[best_idx, "decision_cost_mean"])
                    spol = {"fixed_time": "Fix", "uncertainty_threshold": "UNC", "myopic_1step_voi": "VOI"}[simp.loc[best_idx, "policy"]]
                    delta = mc - scost
                    mat[i, j] = delta
                    ann[i][j] = f"{delta:+.3f}\n({mc:.3f}|{mfs:.1f}%)\nvs {spol}"
        vmax = max(abs(np.nanmin(mat)), abs(np.nanmax(mat)), 0.05)
        im = ax.imshow(mat, cmap="RdYlGn_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"m={m:.1f}" for m in m_vals], fontsize=8.5)
        ax.set_yticks(range(3))
        ax.set_yticklabels([f"c_FS={int(c)}" for c in cfs_vals], fontsize=8.5)
        ax.set_title(short_c[cname], fontsize=10, fontweight="bold")
        for i in range(3):
            for j in range(3):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=7.0, color="black")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="ΔCost (MK-RCS − Best Simpler)")

    axes[1, 2].axis("off")
    axes[1, 2].text(
        0.5,
        0.5,
        "Cell Format:\nΔCost = MK-RCS − Best Simpler\n(MK-RCS Cost | FS%)\nvs Best Simpler Policy\n\nGreen (< 0): MK-RCS wins\nRed (> 0): Simpler baseline wins\n[Estimator: EC-SSM]\n[Dimensionless scenario assumptions]",
        ha="center",
        va="center",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    fig.suptitle("Phase 3 Two-Dimensional Cost Sensitivity Heatmaps (c_FS x Test Multiplier, Train-Only Retuned)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def run_phase3_cost_and_pareto(project_root: Path, max_workers: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_json, cfg_hash = load_tte_config(project_root)
    n_boot = int(cfg_json["n_bootstrap_resamples"])
    seed_base = int(cfg_json["seed_base"])
    out_dir = project_root / "outputs_v2" / "tte_experiments" / "phase_3_pareto_cost"
    out_dir.mkdir(parents=True, exist_ok=True)

    cohorts_order = ["JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "NASA_PCOE", "XJTU_NCM", "CALCE_LCO"]
    n_folds = int(cfg_json["n_outer_folds"])
    tasks = [(cname, fid, str(project_root)) for cname in cohorts_order for fid in range(n_folds)]
    workers = max_workers or min(8, os.cpu_count() or 4)
    print(f"[Phase 3] Launching {len(tasks)} (cohort, fold) workers across max_workers={workers}...", flush=True)

    all_sens_cells: list[dict[str, Any]] = []
    all_pareto_cells: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_evaluate_fold_worker, t) for t in tasks]
        for fut in as_completed(futs):
            sc, pc = fut.result()
            all_sens_cells.extend(sc)
            all_pareto_cells.extend(pc)

    df_sens_cells = pd.DataFrame(all_sens_cells)
    df_pareto_cells = pd.DataFrame(all_pareto_cells)

    # Summarize all cost scenarios with 3000 cell bootstraps
    sens_sum_rows = []
    group_cols = ["scenario_id", "c_fs", "m_test", "quick_mult", "c_full_rpt", "c_quick_test", "c_res_check", "cohort", "estimator", "policy"]
    for keys, g in df_sens_cells.groupby(group_cols, sort=False):
        sid, cfs, mt, qm, cf, cq, cr, cname, ename, pname = keys
        dc_m, dc_lo, dc_hi = bootstrap_mean_ci(g["decision_cost"].to_numpy(), n_boot=n_boot, seed=seed_base)
        fs_m, fs_lo, fs_hi = bootstrap_mean_ci(g["false_safe_rate"].to_numpy(), n_boot=n_boot, seed=seed_base + 1)
        eh_m, eh_lo, eh_hi = bootstrap_mean_ci(g["diagnostic_effort_hours"].to_numpy(), n_boot=n_boot, seed=seed_base + 2)
        sens_sum_rows.append(
            {
                "scenario_id": sid,
                "c_fs": cfs,
                "m_test": mt,
                "quick_mult": qm,
                "c_full_rpt": cf,
                "c_quick_test": cq,
                "c_res_check": cr,
                "cohort": cname,
                "estimator": ename,
                "policy": pname,
                "n_cells": int(len(g)),
                "decision_cost_mean": dc_m,
                "decision_cost_ci95_lo": dc_lo,
                "decision_cost_ci95_hi": dc_hi,
                "false_safe_rate_mean": fs_m,
                "false_safe_rate_ci95_lo": fs_lo,
                "false_safe_rate_ci95_hi": fs_hi,
                "false_alarm_rate_mean": float(g["false_alarm_rate"].mean()),
                "full_rpt_rate_mean": float(g["full_rpt_rate"].mean()),
                "quick_test_rate_mean": float(g["quick_test_rate"].mean()),
                "res_check_rate_mean": float(g["res_check_rate"].mean()),
                "diagnostic_effort_hours_mean": eh_m,
                "effort_hours_ci95_lo": eh_lo,
                "effort_hours_ci95_hi": eh_hi,
                "meets_target_1pct": bool(fs_m <= 0.01),
                "meets_target_2pct": bool(fs_m <= 0.02),
                "config_hash": cfg_hash,
            }
        )
    df_sens_sum = pd.DataFrame(sens_sum_rows)
    df_sens_sum.to_csv(out_dir / "COST_SENSITIVITY_RESULTS.csv", index=False, lineterminator="\n")

    # Step 3.1 slice: False-Safe Penalty Sweep (m_test=1.0, quick_mult=1.0)
    df_fs_sweep = df_sens_sum[(df_sens_sum["m_test"] == 1.0) & (df_sens_sum["quick_mult"] == 1.0)].copy()
    df_fs_sweep.to_csv(out_dir / "FALSE_SAFE_PENALTY_SWEEP.csv", index=False, lineterminator="\n")

    # Step 3.2 slice: Diagnostic Cost Sweeps (c_fs=12.0)
    df_diag_sweep = df_sens_sum[df_sens_sum["c_fs"] == 12.0].copy()
    df_diag_sweep["sweep_type"] = np.where(df_diag_sweep["quick_mult"] == 1.0, "uniform_multiplier", "full_vs_quick_ratio")
    df_diag_sweep.to_csv(out_dir / "DIAGNOSTIC_COST_SWEEP.csv", index=False, lineterminator="\n")

    # Step 3.3 Pareto Frontiers (combining c_fs sweep VOI/MKR points + explicit period/quantile/epsilon curves)
    extra_pareto = []
    # Include VOI and nested MK-RCS from c_fs sweep (m_test=1.0, q_mult=1.0)
    for _, row in df_fs_sweep[df_fs_sweep["policy"].isin(["myopic_1step_voi", "mkr_rcs"])].iterrows():
        extra_pareto.append(
            {
                "cohort": row["cohort"],
                "estimator": row["estimator"],
                "policy": row["policy"],
                "config_label": f"nested_cfs={int(row['c_fs'])}",
                "op_param": float(row["c_fs"]),
                "n_cells": int(row["n_cells"]),
                "diagnostic_effort_hours_mean": float(row["diagnostic_effort_hours_mean"]),
                "effort_hours_ci95_lo": float(row["effort_hours_ci95_lo"]),
                "effort_hours_ci95_hi": float(row["effort_hours_ci95_hi"]),
                "false_safe_rate_mean": float(row["false_safe_rate_mean"]),
                "false_safe_rate_ci95_lo": float(row["false_safe_rate_ci95_lo"]),
                "false_safe_rate_ci95_hi": float(row["false_safe_rate_ci95_hi"]),
                "decision_cost_ref_mean": float(row["decision_cost_mean"]),
                "full_rpt_rate_mean": float(row["full_rpt_rate_mean"]),
                "quick_test_rate_mean": float(row["quick_test_rate_mean"]),
                "res_check_rate_mean": float(row["res_check_rate_mean"]),
            }
        )
    for (cname, ename, pname, clab, op_p), g in df_pareto_cells.groupby(["cohort", "estimator", "policy", "config_label", "op_param"], sort=False):
        eh_m, eh_lo, eh_hi = bootstrap_mean_ci(g["diagnostic_effort_hours"].to_numpy(), n_boot=n_boot, seed=seed_base)
        fs_m, fs_lo, fs_hi = bootstrap_mean_ci(g["false_safe_rate"].to_numpy(), n_boot=n_boot, seed=seed_base + 1)
        extra_pareto.append(
            {
                "cohort": cname,
                "estimator": ename,
                "policy": pname,
                "config_label": clab,
                "op_param": float(op_p),
                "n_cells": int(len(g)),
                "diagnostic_effort_hours_mean": eh_m,
                "effort_hours_ci95_lo": eh_lo,
                "effort_hours_ci95_hi": eh_hi,
                "false_safe_rate_mean": fs_m,
                "false_safe_rate_ci95_lo": fs_lo,
                "false_safe_rate_ci95_hi": fs_hi,
                "decision_cost_ref_mean": float(g["decision_cost"].mean()),
                "full_rpt_rate_mean": float(g["full_rpt_rate"].mean()),
                "quick_test_rate_mean": float(g["quick_test_rate"].mean()),
                "res_check_rate_mean": float(g["res_check_rate"].mean()),
            }
        )

    df_pareto = pd.DataFrame(extra_pareto)
    df_pareto["meets_target_1pct"] = df_pareto["false_safe_rate_mean"] <= 0.01
    df_pareto["meets_target_2pct"] = df_pareto["false_safe_rate_mean"] <= 0.02
    df_pareto["is_est_pareto_non_dominated"] = False
    df_pareto["is_cohort_global_pareto"] = False

    for (_, _), idx in df_pareto.groupby(["cohort", "estimator"]).groups.items():
        sub = df_pareto.loc[idx]
        flags = compute_pareto_nondominated(sub["diagnostic_effort_hours_mean"].to_numpy(), sub["false_safe_rate_mean"].to_numpy())
        df_pareto.loc[idx, "is_est_pareto_non_dominated"] = flags

    for _, idx in df_pareto.groupby("cohort").groups.items():
        sub = df_pareto.loc[idx]
        # Global cohort frontier among well-behaved primary estimators EC-SSM & Kalman-Drift for clean visual comparison + all estimators
        sub_ek = sub[sub["estimator"].isin(["ec_ssm", "kalman_drift"])]
        if len(sub_ek):
            flags_ek = compute_pareto_nondominated(sub_ek["diagnostic_effort_hours_mean"].to_numpy(), sub_ek["false_safe_rate_mean"].to_numpy())
            df_pareto.loc[sub_ek.index, "is_cohort_global_pareto"] = flags_ek

    df_pareto.to_csv(out_dir / "PARETO_FRONTIER_RESULTS.csv", index=False, lineterminator="\n")

    # Render plots
    _plot_pareto_frontiers(df_pareto, out_dir / "PARETO_FRONTIERS_BY_COHORT.png")
    grid_2d = df_sens_sum[(df_sens_sum["c_fs"].isin([4.0, 12.0, 30.0])) & (df_sens_sum["quick_mult"] == 1.0)]
    _plot_cost_heatmaps(grid_2d, out_dir / "COST_SENSITIVITY_HEATMAPS.png")

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_seconds": round(elapsed, 2),
        "cost_sensitivity_rows": int(len(df_sens_sum)),
        "fs_sweep_rows": int(len(df_fs_sweep)),
        "diag_sweep_rows": int(len(df_diag_sweep)),
        "pareto_rows": int(len(df_pareto)),
        "out_dir": str(out_dir),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="TTE Phase 3 Cost Sensitivity & Pareto Frontiers")
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args()
    res = run_phase3_cost_and_pareto(args.project_root.resolve(), max_workers=args.workers)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
