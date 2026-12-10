"""Stage 2: Full 4-Estimator x 7-Policy x 5-Cohort Evaluation (including val_selected_static & mkr_rcs_v2)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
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
from ..scheduling_v2.risk_constrained_scheduler import SequentialRiskConfig
from ..tte_experiments.common_eval import (
    PRIMARY_ESTIMATORS,
    PRIMARY_POLICIES,
    bootstrap_mean_ci,
    calibrate_random_action_probs_train_only,
    eval_policy_on_cell,
    holm_bonferroni,
    iter_cell_disjoint_folds,
    load_tte_config,
    load_unpooled_cohorts,
    prepare_inner_val_split,
    safe_paired_wilcoxon,
    select_nested_config_for_costs,
)
from .regime_scheduler import RegimeGateConfig, eval_regime_v2_on_cell, fit_regime_gate_params


V2_POLICIES: tuple[str, ...] = (
    *PRIMARY_POLICIES,
    "val_selected_static",
    "mkr_rcs_v2",
)


def _pareto_mask(points_x: np.ndarray, points_y: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated points minimizing (x=effort, y=false_safe)."""
    n = len(points_x)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (points_x[j] <= points_x[i] and points_y[j] <= points_y[i]) and (
                points_x[j] < points_x[i] or points_y[j] < points_y[i]
            ):
                keep[i] = False
                break
    return keep


def _worker_cohort_fold(task: dict[str, Any]) -> dict[str, Any]:
    cname = str(task["cohort"])
    fid = int(task["fold"])
    h_crit = float(task["h_crit"])
    allow_res = bool(task["allow_res"])
    tr_sub = task["train_trajs"]
    te_sub = task["test_trajs"]
    costs = task["costs"]
    seed_base = int(task["seed_base"])
    cfg_hash = str(task["cfg_hash"])
    rand_seeds = list(task["rand_seeds"])

    ests = build_estimators_v2(h_crit=h_crit, seed=seed_base + fid)
    cell_rows: list[dict[str, Any]] = []
    nest_rows: list[dict[str, Any]] = []
    gate_payload: list[dict[str, Any]] = []

    for ename in PRIMARY_ESTIMATORS:
        est = ests[ename]
        est.fit(tr_sub)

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
        inner_ctx = prepare_inner_val_split(tr_sub, ename, h_crit, seed=seed_base + fid)
        sel_cfg, nest_meta = select_nested_config_for_costs(
            tr_sub,
            ename,
            base_cfg=base_cfg,
            primary_fs_budget=0.015,
            seed=seed_base + fid,
            precomputed_inner=inner_ctx,
        )
        base_p = _calibrate_baselines_local(tr_sub, est, h_crit, target_full_rate=0.16)
        rand_probs = calibrate_random_action_probs_train_only(
            tr_sub,
            ename,
            selected_cfg=sel_cfg,
            seed=seed_base + fid,
            precomputed_inner=inner_ctx,
        )
        gate_cfg = fit_regime_gate_params(
            train_trajs=tr_sub,
            outer_est=est,
            estimator_name=ename,
            outer_sel_cfg=sel_cfg,
            outer_bp=base_p,
            outer_rand_probs=rand_probs,
            primary_fs_budget=0.015,
            seed=seed_base + fid,
            precomputed_inner=inner_ctx,
        )

        nest_rows.append(
            {
                "cohort": cname,
                "fold": fid,
                "estimator": ename,
                "selected_H": int(sel_cfg.horizon_H),
                "selected_eps": float(sel_cfg.risk_epsilon),
                "val_selected_static": gate_cfg.val_selected_static_policy,
                "passive_fallback": gate_cfg.passive_fallback_policy,
                "unreliable_quick_fallback": gate_cfg.unreliable_quick_fallback,
                "ood_fallback": gate_cfg.ood_fallback_policy,
                "quick_gain_min": float(gate_cfg.quick_gain_min),
                "quick_oof_rmse_max": float(gate_cfg.quick_oof_rmse_max),
                "adapt_guard_mult": float(gate_cfg.adapt_guard_mult),
                "train_quick_oof_rmse": float(gate_cfg.train_quick_oof_rmse),
                "train_dd_p50": float(gate_cfg.train_dd_p50),
                "train_dd_p95": float(gate_cfg.train_dd_p95),
            }
        )
        gate_payload.append(
            {
                "cohort": cname,
                "fold": fid,
                "estimator": ename,
                "sel_cfg": asdict(sel_cfg),
                "gate_cfg": asdict(gate_cfg),
            }
        )

        # Evaluate deterministic primary policies (1..5 + val_selected_static + mkr_rcs_v2)
        det_policies = ("fixed_time", "uncertainty_threshold", "myopic_1step_voi", "mkr_rcs")
        static_choice = gate_cfg.val_selected_static_policy

        for tr in te_sub:
            cached_by_pol: dict[str, dict[str, Any]] = {}
            for pname in det_policies:
                out = eval_policy_on_cell(
                    tr,
                    est,
                    pname,
                    sel_cfg,
                    base_p,
                    seed=seed_base + fid,
                )
                row = {
                    **out,
                    "fold": int(fid),
                    "selected_H": int(sel_cfg.horizon_H),
                    "selected_eps": float(sel_cfg.risk_epsilon),
                    "val_static_choice": static_choice,
                    "n_innov_rejected": 0,
                    "n_ood_fallback": 0,
                    "n_passive_fallback": 0,
                    "n_unrel_fallback": 0,
                    "random_seed": int(seed_base + fid),
                    "config_hash": cfg_hash,
                }
                cell_rows.append(row)
                cached_by_pol[pname] = row

            # 30-seed train-calibrated random comparator
            seed_outcomes = []
            for rseed in rand_seeds:
                out_r = eval_policy_on_cell(
                    tr,
                    est,
                    "random_train_calibrated",
                    sel_cfg,
                    base_p,
                    seed=rseed + fid * 100,
                    random_probs=rand_probs,
                )
                seed_outcomes.append(out_r)
            avg_r = dict(seed_outcomes[0])
            for fc in (
                "false_safe_rate",
                "false_alarm_rate",
                "full_rpt_rate",
                "quick_test_rate",
                "res_check_rate",
                "diagnostic_effort_hours",
                "soh_mae",
                "soh_rmse",
                "soh_bias",
                "mean_step_test_cost",
                "mean_step_decision_loss",
                "decision_cost",
                "coverage_90",
                "coverage_95",
                "mean_interval_width",
                "ipw_debiased_cov95",
            ):
                avg_r[fc] = float(np.nanmean([x[fc] for x in seed_outcomes]))
            for cc in ("false_safe", "false_alarm", "full_rpt_count", "quick_test_count", "res_check_count", "defer_count"):
                avg_r[cc] = int(round(float(np.mean([x[cc] for x in seed_outcomes]))))
            row_rand = {
                **avg_r,
                "fold": int(fid),
                "selected_H": int(sel_cfg.horizon_H),
                "selected_eps": float(sel_cfg.risk_epsilon),
                "val_static_choice": static_choice,
                "n_innov_rejected": 0,
                "n_ood_fallback": 0,
                "n_passive_fallback": 0,
                "n_unrel_fallback": 0,
                "random_seed": -1,
                "config_hash": cfg_hash,
            }
            cell_rows.append(row_rand)
            cached_by_pol["random_train_calibrated"] = row_rand

            # Policy #6: val_selected_static (copies exact test outcome of the inner-val chosen static policy)
            st_row = dict(cached_by_pol[static_choice])
            st_row["policy"] = "val_selected_static"
            cell_rows.append(st_row)

            # Policy #7: mkr_rcs_v2 (Regime-Aware Modality-Gated Scheduler)
            out_v2 = eval_regime_v2_on_cell(
                tr,
                est,
                sel_cfg,
                base_p,
                gate_cfg,
                seed=seed_base + fid,
            )
            out_v2.pop("step_trace", None)
            cell_rows.append(
                {
                    **out_v2,
                    "fold": int(fid),
                    "selected_H": int(sel_cfg.horizon_H),
                    "selected_eps": float(sel_cfg.risk_epsilon),
                    "val_static_choice": static_choice,
                    "random_seed": int(seed_base + fid),
                    "config_hash": cfg_hash,
                }
            )

    return {"cell_rows": cell_rows, "nest_rows": nest_rows, "gate_payload": gate_payload}


def _plot_stage2_v2_comparison(
    pol_sum: pd.DataFrame,
    stats_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    out_png: Path,
) -> None:
    cohorts = ["JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "NASA_PCOE", "XJTU_NCM", "CALCE_LCO"]
    short_c = {
        "JU325_JOULE_RPT": "JU325 (0.80)",
        "MIT_CHARGE_QUICK": "MIT (0.80)",
        "NASA_PCOE": "NASA (0.80)",
        "XJTU_NCM": "XJTU (0.85)",
        "CALCE_LCO": "CALCE (0.80)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=220)

    # Panel A: EC-SSM Cost comparison: Fixed-T vs UNC vs VOI vs Val-Static vs MK-RCS v1 vs MK-RCS v2
    ax0 = axes[0, 0]
    sub_ec = pol_sum[pol_sum["estimator"] == "ec_ssm"]
    show_p = ["fixed_time", "uncertainty_threshold", "myopic_1step_voi", "val_selected_static", "mkr_rcs", "mkr_rcs_v2"]
    labels = ["Fixed-T", "Unc-Thr", "1-Step VOI", "Val-Static", "MK-RCS v1", "MK-RCS v2"]
    x = np.arange(len(cohorts))
    w = 0.13
    for i, (p, lb) in enumerate(zip(show_p, labels)):
        s = sub_ec[sub_ec["policy"] == p].set_index("cohort")
        vals = [float(s.loc[c, "decision_cost_mean"]) for c in cohorts]
        ax0.bar(x + (i - 2.5) * w, vals, width=w, label=lb)
    ax0.set_xticks(x)
    ax0.set_xticklabels([short_c[c] for c in cohorts], fontsize=8.5)
    ax0.set_ylabel("Mean Decision Cost (Normalized)")
    ax0.set_title("A. EC-SSM Cost Across 5 Cohorts (v1 vs Val-Static vs MK-RCS v2)", fontsize=10, fontweight="bold")
    ax0.legend(fontsize=7.5, ncol=3, frameon=False)
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Paired difference (v2 - v1) and (v2 - val_static) across all 20 cohort-estimators (EC-SSM & Kalman highlighted)
    ax1 = axes[0, 1]
    s_v1 = stats_df[(stats_df["comparator"] == "mkr_rcs") & (stats_df["estimator"].isin(["ec_ssm", "kalman_drift"]))]
    s_vs = stats_df[(stats_df["comparator"] == "val_selected_static") & (stats_df["estimator"].isin(["ec_ssm", "kalman_drift"]))]
    y_pos = np.arange(len(s_v1))
    ylabels = [f"{short_c[r.cohort].split(' ')[0]} | {r.estimator.split('_')[0]}" for r in s_v1.itertuples()]
    ax1.axvline(0.0, color="black", lw=1.0, ls="--")
    ax1.errorbar(
        s_v1["delta_cost_v2_minus_comp"],
        y_pos - 0.15,
        xerr=[s_v1["delta_cost_v2_minus_comp"] - s_v1["delta_cost_ci95_lo"], s_v1["delta_cost_ci95_hi"] - s_v1["delta_cost_v2_minus_comp"]],
        fmt="o",
        color="#1f77b4",
        label="v2 - v1",
        capsize=3,
    )
    ax1.errorbar(
        s_vs["delta_cost_v2_minus_comp"],
        y_pos + 0.15,
        xerr=[s_vs["delta_cost_v2_minus_comp"] - s_vs["delta_cost_ci95_lo"], s_vs["delta_cost_ci95_hi"] - s_vs["delta_cost_v2_minus_comp"]],
        fmt="s",
        color="#d62728",
        label="v2 - Val-Static",
        capsize=3,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ylabels, fontsize=8)
    ax1.set_xlabel("Paired Cost Difference (Negative Favours MK-RCS v2)")
    ax1.set_title("B. Cell-Paired Cost Deltas (95% Bootstrap CIs)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8, frameon=False)
    ax1.grid(axis="x", alpha=0.25)

    # Panel C: Effort vs False-Safe Pareto frontier on JU325 & MIT (v1 vs v2 vs comparators)
    ax2 = axes[1, 0]
    for cname, mk, col in [("JU325_JOULE_RPT", "o", "#1b9e77"), ("MIT_CHARGE_QUICK", "^", "#d95f02")]:
        sub_p = pareto_df[(pareto_df["cohort"] == cname) & (pareto_df["is_pareto_efficient"])]
        sub_p = sub_p.sort_values("diagnostic_effort_hours_mean")
        ax2.plot(sub_p["diagnostic_effort_hours_mean"], sub_p["false_safe_rate_mean"] * 100.0, "-", marker=mk, color=col, label=f"{short_c[cname]} Frontier")
        v2_pt = pol_sum[(pol_sum["cohort"] == cname) & (pol_sum["estimator"] == "ec_ssm") & (pol_sum["policy"] == "mkr_rcs_v2")]
        v1_pt = pol_sum[(pol_sum["cohort"] == cname) & (pol_sum["estimator"] == "ec_ssm") & (pol_sum["policy"] == "mkr_rcs")]
        ax2.scatter(v2_pt["diagnostic_effort_hours_mean"], v2_pt["false_safe_rate_mean"] * 100.0, s=90, marker="*", color=col, edgecolor="black", zorder=5)
        ax2.scatter(v1_pt["diagnostic_effort_hours_mean"], v1_pt["false_safe_rate_mean"] * 100.0, s=55, marker="x", color="black", zorder=5)
    ax2.axhline(1.0, color="gray", ls="--", lw=0.9, label="1.0% Target")
    ax2.axhline(1.5, color="red", ls=":", lw=0.9, label="1.5% Design Limit")
    ax2.set_xlabel("Diagnostic Effort (Nominal Hours / Cell)")
    ax2.set_ylabel("False-Safe Rate (%)")
    ax2.set_title("C. Effort vs False-Safe Frontiers (JU325 & MIT; Stars=v2, X=v1)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.5, frameon=False)
    ax2.grid(alpha=0.25)

    # Panel D: Effort vs False-Safe Pareto frontier on NASA & XJTU (separate thresholds noted)
    ax3 = axes[1, 1]
    for cname, mk, col in [("NASA_PCOE", "s", "#7570b3"), ("XJTU_NCM", "D", "#e7298a")]:
        sub_p = pareto_df[(pareto_df["cohort"] == cname) & (pareto_df["is_pareto_efficient"])]
        sub_p = sub_p.sort_values("diagnostic_effort_hours_mean")
        ax3.plot(sub_p["diagnostic_effort_hours_mean"], sub_p["false_safe_rate_mean"] * 100.0, "-", marker=mk, color=col, label=f"{short_c[cname]} Frontier")
        v2_pt = pol_sum[(pol_sum["cohort"] == cname) & (pol_sum["estimator"] == "ec_ssm") & (pol_sum["policy"] == "mkr_rcs_v2")]
        v1_pt = pol_sum[(pol_sum["cohort"] == cname) & (pol_sum["estimator"] == "ec_ssm") & (pol_sum["policy"] == "mkr_rcs")]
        ax3.scatter(v2_pt["diagnostic_effort_hours_mean"], v2_pt["false_safe_rate_mean"] * 100.0, s=90, marker="*", color=col, edgecolor="black", zorder=5)
        ax3.scatter(v1_pt["diagnostic_effort_hours_mean"], v1_pt["false_safe_rate_mean"] * 100.0, s=55, marker="x", color="black", zorder=5)
    ax3.axhline(1.0, color="gray", ls="--", lw=0.9, label="1.0% Target")
    ax3.set_xlabel("Diagnostic Effort (Nominal Hours / Cell)")
    ax3.set_ylabel("False-Safe Rate (%)")
    ax3.set_title("D. Effort vs False-Safe Frontiers (NASA & XJTU; Stars=v2, X=v1)", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=7.5, frameon=False)
    ax3.grid(alpha=0.25)

    fig.suptitle("Stage 2 Complete 4-Estimator x 7-Policy Confirmatory Comparison (Unpooled Cohorts)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def run_stage2_matrix(project_root: Path, workers: int = 8) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_json, cfg_hash = load_tte_config(project_root)
    out_dir = project_root / "outputs_v2" / "tte_experiments_v2" / "stage_2_matrix"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_boot = int(cfg_json["n_bootstrap_resamples"])
    seed_base = int(cfg_json["seed_base"])
    n_rand_seeds = int(cfg_json["n_random_seeds_phase2"])
    rand_seeds = [1001 + i for i in range(n_rand_seeds)]
    costs = cfg_json["configured_cost_assumptions_normalized"]
    cohorts = load_unpooled_cohorts(project_root / "data_v2")

    tasks: list[dict[str, Any]] = []
    for cname, info in cohorts.items():
        for fid, tr_sub, te_sub in iter_cell_disjoint_folds(cname, info, n_splits=int(cfg_json["n_outer_folds"]), seed=seed_base):
            if len(tr_sub) < 4 or not te_sub:
                continue
            tasks.append(
                {
                    "cohort": cname,
                    "fold": int(fid),
                    "h_crit": float(info["h_crit"]),
                    "allow_res": bool(info["allow_res"]),
                    "train_trajs": tr_sub,
                    "test_trajs": te_sub,
                    "costs": costs,
                    "seed_base": seed_base,
                    "cfg_hash": cfg_hash,
                    "rand_seeds": rand_seeds,
                }
            )

    print(f"[Stage 2] Launching {len(tasks)} (cohort, fold) workers with max_workers={workers}", flush=True)
    cell_rows: list[dict[str, Any]] = []
    nest_rows: list[dict[str, Any]] = []
    gate_payload: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker_cohort_fold, tk) for tk in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            cell_rows.extend(res["cell_rows"])
            nest_rows.extend(res["nest_rows"])
            gate_payload.extend(res["gate_payload"])

    df_cells = pd.DataFrame(cell_rows)
    df_cells.to_csv(out_dir / "FULL_V2_4_ESTIMATOR_7_POLICY_RESULTS.csv", index=False, lineterminator="\n")
    df_nest = pd.DataFrame(nest_rows).sort_values(["cohort", "estimator", "fold"])
    df_nest.to_csv(out_dir / "NESTED_GATE_SELECTIONS_V2.csv", index=False, lineterminator="\n")
    (out_dir / "frozen_gates_v2.json").write_text(json.dumps(gate_payload, indent=2) + "\n", encoding="utf-8")

    # Verify parity of the 5 preserved v1 policies against preserved v1 CSV
    v1_path = project_root / "outputs_v2" / "tte_experiments" / "phase_2_estimator_policy" / "FULL_4_ESTIMATOR_5_POLICY_RESULTS.csv"
    max_v1_parity_diff = float("nan")
    if v1_path.exists():
        df_v1 = pd.read_csv(v1_path)
        sub_v2_v1 = df_cells[df_cells["policy"].isin(PRIMARY_POLICIES)].set_index(["cohort", "estimator", "policy", "cell_id"])
        sub_v1 = df_v1.set_index(["cohort", "estimator", "policy", "cell_id"])
        common = sub_v1.index.intersection(sub_v2_v1.index)
        max_v1_parity_diff = float(np.max(np.abs(sub_v2_v1.loc[common, "decision_cost"] - sub_v1.loc[common, "decision_cost"])))

    # Aggregate 4 x 7 x 5 summary (3000 cell bootstraps)
    pol_sum_rows = []
    for (cname, ename, pname), g in df_cells.groupby(["cohort", "estimator", "policy"], sort=False):
        dc_m, dc_lo, dc_hi = bootstrap_mean_ci(g["decision_cost"].to_numpy(), n_boot=n_boot, seed=seed_base)
        fs_m, fs_lo, fs_hi = bootstrap_mean_ci(g["false_safe_rate"].to_numpy(), n_boot=n_boot, seed=seed_base)
        fa_m, _, _ = bootstrap_mean_ci(g["false_alarm_rate"].to_numpy(), n_boot=n_boot, seed=seed_base)
        eh_m, eh_lo, eh_hi = bootstrap_mean_ci(g["diagnostic_effort_hours"].to_numpy(), n_boot=n_boot, seed=seed_base)
        pol_sum_rows.append(
            {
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
                "false_alarm_rate_mean": fa_m,
                "full_rpt_rate_mean": float(g["full_rpt_rate"].mean()),
                "quick_test_rate_mean": float(g["quick_test_rate"].mean()),
                "res_check_rate_mean": float(g["res_check_rate"].mean()),
                "diagnostic_effort_hours_mean": eh_m,
                "effort_hours_ci95_lo": eh_lo,
                "effort_hours_ci95_hi": eh_hi,
                "soh_mae_in_loop": float(g["soh_mae"].mean()),
                "coverage_95_in_loop": float(g["coverage_95"].mean()),
                "n_innov_rejected_sum": int(g["n_innov_rejected"].sum()),
                "n_ood_fallback_sum": int(g["n_ood_fallback"].sum()),
                "n_passive_fallback_sum": int(g["n_passive_fallback"].sum()),
                "n_unrel_fallback_sum": int(g["n_unrel_fallback"].sum()),
            }
        )
    df_sum = pd.DataFrame(pol_sum_rows).sort_values(["cohort", "estimator", "policy"])
    df_sum.to_csv(out_dir / "ESTIMATOR_POLICY_V2_SUMMARY.csv", index=False, lineterminator="\n")

    # Paired Statistical Tests: mkr_rcs_v2 vs all 6 comparators (with Holm-Bonferroni)
    comparators = (
        "fixed_time",
        "uncertainty_threshold",
        "myopic_1step_voi",
        "random_train_calibrated",
        "mkr_rcs",
        "val_selected_static",
    )
    stat_rows = []
    for (cname, ename), grp in df_cells.groupby(["cohort", "estimator"], sort=False):
        v2_c = grp[grp["policy"] == "mkr_rcs_v2"].set_index("cell_id")
        fam_raw_p: list[float] = []
        fam_rows: list[dict[str, Any]] = []
        for comp in comparators:
            co_c = grp[grp["policy"] == comp].set_index("cell_id")
            common = v2_c.index.intersection(co_c.index)
            dc_diff = v2_c.loc[common, "decision_cost"].to_numpy() - co_c.loc[common, "decision_cost"].to_numpy()
            fs_diff = v2_c.loc[common, "false_safe_rate"].to_numpy() - co_c.loc[common, "false_safe_rate"].to_numpy()
            eh_diff = v2_c.loc[common, "diagnostic_effort_hours"].to_numpy() - co_c.loc[common, "diagnostic_effort_hours"].to_numpy()
            dc_m, dc_lo, dc_hi = bootstrap_mean_ci(dc_diff, n_boot=n_boot, seed=seed_base)
            fs_m, fs_lo, fs_hi = bootstrap_mean_ci(fs_diff, n_boot=n_boot, seed=seed_base)
            eh_m, eh_lo, eh_hi = bootstrap_mean_ci(eh_diff, n_boot=n_boot, seed=seed_base)
            p_raw = safe_paired_wilcoxon(dc_diff)
            fam_raw_p.append(p_raw)
            fam_rows.append(
                {
                    "cohort": cname,
                    "estimator": ename,
                    "comparator": comp,
                    "n_paired_cells": int(len(common)),
                    "delta_cost_v2_minus_comp": dc_m,
                    "delta_cost_ci95_lo": dc_lo,
                    "delta_cost_ci95_hi": dc_hi,
                    "delta_fs_rate": fs_m,
                    "delta_fs_ci95_lo": fs_lo,
                    "delta_fs_ci95_hi": fs_hi,
                    "delta_effort_hours": eh_m,
                    "delta_effort_ci95_lo": eh_lo,
                    "delta_effort_ci95_hi": eh_hi,
                    "wilcoxon_p_raw": p_raw,
                }
            )
        p_adj = holm_bonferroni(fam_raw_p)
        for r, ph in zip(fam_rows, p_adj):
            r["wilcoxon_p_holm"] = ph
            r["significant_holm_0p05"] = bool(np.isfinite(ph) and ph < 0.05)
            stat_rows.append(r)

    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(out_dir / "PAIRED_STATISTICAL_TESTS_V2.csv", index=False, lineterminator="\n")

    # Cohort-wise effort-risk Pareto frontiers across all 28 (estimator x policy) candidates
    pareto_parts = []
    for cname, g in df_sum.groupby("cohort", sort=False):
        gc = g.copy()
        pm = _pareto_mask(gc["diagnostic_effort_hours_mean"].to_numpy(), gc["false_safe_rate_mean"].to_numpy())
        gc["is_pareto_efficient"] = pm
        gc["meets_fs_1p0pct"] = gc["false_safe_rate_mean"] <= 0.01
        gc["meets_fs_1p5pct"] = gc["false_safe_rate_mean"] <= 0.015
        pareto_parts.append(gc)
    df_pareto = pd.concat(pareto_parts, ignore_index=True)
    df_pareto.to_csv(out_dir / "PARETO_FRONTIER_V2_BY_COHORT.csv", index=False, lineterminator="\n")

    _plot_stage2_v2_comparison(df_sum, df_stats, df_pareto, out_dir / "STAGE_2_V2_MATRIX_AND_PARETO.png")

    elapsed = time.perf_counter() - t0
    meta = {
        "elapsed_seconds": float(elapsed),
        "n_cell_policy_rows": int(len(df_cells)),
        "expected_rows_417x4x7": 417 * 4 * 7,
        "v1_preserved_policy_max_cost_diff": max_v1_parity_diff,
        "n_summary_rows": int(len(df_sum)),
        "n_paired_stat_rows": int(len(df_stats)),
        "v2_beats_v1_count_out_of_20": int(((df_stats["comparator"] == "mkr_rcs") & (df_stats["delta_cost_v2_minus_comp"] < 0)).sum()),
        "v2_sig_beats_v1_out_of_20": int(((df_stats["comparator"] == "mkr_rcs") & (df_stats["delta_cost_v2_minus_comp"] < 0) & df_stats["significant_holm_0p05"]).sum()),
        "v2_beats_val_static_out_of_20": int(((df_stats["comparator"] == "val_selected_static") & (df_stats["delta_cost_v2_minus_comp"] < 0)).sum()),
        "v2_sig_beats_val_static_out_of_20": int(((df_stats["comparator"] == "val_selected_static") & (df_stats["delta_cost_v2_minus_comp"] < 0) & df_stats["significant_holm_0p05"]).sum()),
        "v2_sig_worse_than_val_static_out_of_20": int(((df_stats["comparator"] == "val_selected_static") & (df_stats["delta_cost_v2_minus_comp"] > 0) & df_stats["significant_holm_0p05"]).sum()),
    }
    (out_dir / "stage2_summary_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2: 4-Estimator x 7-Policy x 5-Cohort MK-RCS v2 Matrix")
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    run_stage2_matrix(args.project_root.resolve(), workers=int(args.workers))


if __name__ == "__main__":
    main()
