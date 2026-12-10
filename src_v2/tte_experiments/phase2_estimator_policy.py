"""Phase 2: Complete 4-Estimator x 5-Policy x 5-Cohort Matrix with Leak-Free Train-Only Random Calibration & Cell Bootstrap Tests."""
from __future__ import annotations

import argparse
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
from .common_eval import (
    PRIMARY_ESTIMATORS,
    PRIMARY_POLICIES,
    bootstrap_mean_ci,
    calibrate_random_action_probs_train_only,
    eval_policy_on_cell,
    evaluate_passive_estimator_on_cell,
    holm_bonferroni,
    iter_cell_disjoint_folds,
    load_tte_config,
    load_unpooled_cohorts,
    safe_paired_wilcoxon,
    select_nested_config_for_costs,
)


def _plot_phase2_matrix(
    est_sum: pd.DataFrame,
    pol_sum: pd.DataFrame,
    out_png: Path,
) -> None:
    cohorts = ["JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "NASA_PCOE", "XJTU_NCM", "CALCE_LCO"]
    short_c = {"JU325_JOULE_RPT": "JU325\n(0.80)", "MIT_CHARGE_QUICK": "MIT\n(0.80)", "NASA_PCOE": "NASA\n(0.80)", "XJTU_NCM": "XJTU\n(0.85)", "CALCE_LCO": "CALCE\n(0.80)"}
    short_e = {"ec_ssm": "EC-SSM", "kalman_drift": "Kalman", "gbdt_oof_conformal": "GBDT", "matern_gpr": "GPR"}
    short_p = {
        "fixed_time": "Fixed-T",
        "uncertainty_threshold": "Unc-Thr",
        "myopic_1step_voi": "1-Step VOI",
        "random_train_calibrated": "Rand-Tr",
        "mkr_rcs": "MK-RCS",
    }

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=220)
    # Panel A (top-left): Estimator MAE & Brier summary
    ax0 = axes[0, 0]
    x = np.arange(len(cohorts))
    w = 0.19
    for idx, ename in enumerate(PRIMARY_ESTIMATORS):
        sub = est_sum[est_sum["estimator"] == ename].set_index("cohort")
        vals = [float(sub.loc[c, "soh_mae_mean"]) if c in sub.index else np.nan for c in cohorts]
        ax0.bar(x + (idx - 1.5) * w, vals, width=w, label=short_e[ename])
    ax0.set_xticks(x)
    ax0.set_xticklabels([short_c[c] for c in cohorts], fontsize=8)
    ax0.set_ylabel("Passive SOH MAE")
    ax0.set_title("Passive Estimator SOH MAE by Cohort", fontsize=10, fontweight="bold")
    ax0.legend(fontsize=7.5, frameon=False, ncol=2)
    ax0.grid(axis="y", alpha=0.25)

    # Panels B-F: 4x5 normalized decision cost heatmaps per cohort
    panel_axes = [axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]]
    for ax, cname in zip(panel_axes, cohorts):
        sub = pol_sum[pol_sum["cohort"] == cname]
        mat = np.full((len(PRIMARY_ESTIMATORS), len(PRIMARY_POLICIES)), np.nan)
        fs_mat = np.full_like(mat, np.nan)
        for i, ename in enumerate(PRIMARY_ESTIMATORS):
            for j, pname in enumerate(PRIMARY_POLICIES):
                row = sub[(sub["estimator"] == ename) & (sub["policy"] == pname)]
                if len(row):
                    mat[i, j] = float(row["decision_cost_mean"].iloc[0])
                    fs_mat[i, j] = float(row["false_safe_rate_mean"].iloc[0]) * 100.0
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu_r")
        ax.set_xticks(np.arange(len(PRIMARY_POLICIES)))
        ax.set_xticklabels([short_p[p] for p in PRIMARY_POLICIES], rotation=22, ha="right", fontsize=8)
        ax.set_yticks(np.arange(len(PRIMARY_ESTIMATORS)))
        ax.set_yticklabels([short_e[e] for e in PRIMARY_ESTIMATORS], fontsize=8)
        ax.set_title(f"{short_c[cname].replace(chr(10), ' ')} — Cost (FS%)", fontsize=10, fontweight="bold")
        for i in range(len(PRIMARY_ESTIMATORS)):
            for j in range(len(PRIMARY_POLICIES)):
                if np.isfinite(mat[i, j]):
                    norm_v = (mat[i, j] - np.nanmin(mat)) / max(np.nanmax(mat) - np.nanmin(mat), 1e-6)
                    txt_col = "white" if norm_v < 0.45 else "black"
                    ax.text(j, i, f"{mat[i, j]:.3f}\n({fs_mat[i, j]:.1f}%)", ha="center", va="center", fontsize=7.2, color=txt_col)
        fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)

    fig.suptitle("Phase 2 Complete 4-Estimator x 5-Policy Matrix (Train-Calibrated Random, Zero Test Leakage)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def run_phase2_matrix(project_root: Path) -> dict[str, Any]:
    t_start = time.perf_counter()
    cfg_json, cfg_hash = load_tte_config(project_root)
    data_dir = project_root / "data_v2"
    out_dir = project_root / "outputs_v2" / "tte_experiments" / "phase_2_estimator_policy"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_boot = int(cfg_json["n_bootstrap_resamples"])
    n_rand_seeds = int(cfg_json["n_random_seeds_phase2"])
    seed_base = int(cfg_json["seed_base"])
    rand_seeds = [1001 + i for i in range(n_rand_seeds)]
    costs = cfg_json["configured_cost_assumptions_normalized"]

    cohorts = load_unpooled_cohorts(data_dir)
    cell_policy_rows: list[dict[str, Any]] = []
    passive_rows: list[dict[str, Any]] = []
    random_audit_records: list[dict[str, Any]] = []
    random_per_seed_rows: list[dict[str, Any]] = []
    nested_records: list[dict[str, Any]] = []

    for cname, info in cohorts.items():
        h_crit = float(info["h_crit"])
        allow_res = bool(info["allow_res"])
        print(f"[Phase 2] Running cohort {cname} (h_crit={h_crit}, allow_res={allow_res})", flush=True)

        for fid, tr_sub, te_sub in iter_cell_disjoint_folds(cname, info, n_splits=int(cfg_json["n_outer_folds"]), seed=seed_base):
            if len(tr_sub) < 4 or not te_sub:
                continue
            ests = build_estimators_v2(h_crit=h_crit, seed=seed_base + fid)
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

                # 1. Inner train-only selection of MK-RCS (horizon_H, risk_epsilon)
                sel_cfg, nest_meta = select_nested_config_for_costs(
                    tr_sub,
                    ename,
                    base_cfg=base_cfg,
                    primary_fs_budget=0.015,
                    seed=seed_base + fid,
                )
                nested_records.append({"cohort": cname, "fold": fid, "estimator": ename, **nest_meta})

                # 2. Inner train-only calibration of comparator thresholds AND random action probabilities
                base_p = _calibrate_baselines_local(tr_sub, est, h_crit, target_full_rate=0.16)
                rand_probs = calibrate_random_action_probs_train_only(
                    tr_sub,
                    ename,
                    selected_cfg=sel_cfg,
                    seed=seed_base + fid,
                )
                random_audit_records.append(
                    {
                        "cohort": cname,
                        "fold": fid,
                        "estimator": ename,
                        "source_of_probs": "INNER_VALIDATION_FOLD_ONLY_ZERO_TEST_ACCESS",
                        **rand_probs,
                    }
                )

                # 3. Passive open-loop estimator accuracy & calibration metrics on outer test cells
                for tr in te_sub:
                    pm = evaluate_passive_estimator_on_cell(tr, est, h_crit=h_crit, horizon_H=3)
                    pm.pop("step_risks", None)
                    pm["fold"] = int(fid)
                    pm["config_hash"] = cfg_hash
                    passive_rows.append(pm)

                # 4. Evaluate 4 deterministic policies on untouched outer test cells
                for pname in ("fixed_time", "uncertainty_threshold", "myopic_1step_voi", "mkr_rcs"):
                    for tr in te_sub:
                        res = eval_policy_on_cell(
                            tr,
                            est,
                            policy=pname,
                            cfg=sel_cfg,
                            bpar=base_p,
                            seed=seed_base + fid,
                        )
                        cell_policy_rows.append(
                            {
                                **res,
                                "fold": int(fid),
                                "selected_H": int(sel_cfg.horizon_H),
                                "selected_eps": float(sel_cfg.risk_epsilon),
                                "action_selection_estimator_independent": bool(pname == "fixed_time"),
                                "random_seed": int(seed_base + fid),
                                "config_hash": cfg_hash,
                            }
                        )

                # 5. Evaluate leak-free random_train_calibrated across 30 seeds on outer test cells
                for tr in te_sub:
                    seed_outcomes = []
                    for r_seed in rand_seeds:
                        out_s = eval_policy_on_cell(
                            tr,
                            est,
                            policy="random_train_calibrated",
                            cfg=sel_cfg,
                            bpar=base_p,
                            seed=r_seed + fid * 100,
                            random_probs=rand_probs,
                        )
                        seed_outcomes.append(out_s)
                        random_per_seed_rows.append(
                            {
                                "cohort": cname,
                                "fold": int(fid),
                                "cell_id": tr.physical_cell_id,
                                "estimator": ename,
                                "random_seed": int(r_seed + fid * 100),
                                "decision_cost": out_s["decision_cost"],
                                "false_safe_rate": out_s["false_safe_rate"],
                                "false_alarm_rate": out_s["false_alarm_rate"],
                                "full_rpt_rate": out_s["full_rpt_rate"],
                                "quick_test_rate": out_s["quick_test_rate"],
                                "res_check_rate": out_s["res_check_rate"],
                                "diagnostic_effort_hours": out_s["diagnostic_effort_hours"],
                            }
                        )
                    # Aggregate cell average across 30 independent seeds for main matrix
                    avg_row = dict(seed_outcomes[0])
                    for float_col in (
                        "soh_mae",
                        "soh_rmse",
                        "soh_bias",
                        "r2_soh",
                        "false_safe_rate",
                        "false_alarm_rate",
                        "full_rpt_rate",
                        "quick_test_rate",
                        "res_check_rate",
                        "defer_rate",
                        "diagnostic_effort_hours",
                        "mean_step_test_cost",
                        "mean_step_decision_loss",
                        "decision_cost",
                        "coverage_90",
                        "coverage_95",
                        "mean_interval_width",
                        "ipw_debiased_cov95",
                    ):
                        avg_row[float_col] = float(np.nanmean([x[float_col] for x in seed_outcomes]))
                    for count_col in ("false_safe", "false_alarm", "full_rpt_count", "quick_test_count", "res_check_count", "defer_count"):
                        avg_row[count_col] = int(round(float(np.mean([x[count_col] for x in seed_outcomes]))))
                    cell_policy_rows.append(
                        {
                            **avg_row,
                            "fold": int(fid),
                            "selected_H": int(sel_cfg.horizon_H),
                            "selected_eps": float(sel_cfg.risk_epsilon),
                            "action_selection_estimator_independent": False,
                            "random_seed": -1,  # 30-seed cell average (see RANDOM_TRAIN_CALIBRATED_PER_SEED.csv)
                            "config_hash": cfg_hash,
                        }
                    )

    df_cells = pd.DataFrame(cell_policy_rows)
    df_passive = pd.DataFrame(passive_rows)
    df_rand_seeds = pd.DataFrame(random_per_seed_rows)

    df_cells.to_csv(out_dir / "FULL_4_ESTIMATOR_5_POLICY_RESULTS.csv", index=False, lineterminator="\n")
    df_passive.to_csv(out_dir / "ESTIMATOR_PREDICTION_METRICS.csv", index=False, lineterminator="\n")
    df_rand_seeds.to_csv(out_dir / "RANDOM_TRAIN_CALIBRATED_PER_SEED.csv", index=False, lineterminator="\n")
    (out_dir / "RANDOM_TRAIN_CALIBRATED_PROBS.json").write_text(json.dumps(random_audit_records, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(nested_records).to_csv(out_dir / "NESTED_SELECTION_SUMMARY.csv", index=False, lineterminator="\n")

    # Aggregated Estimator Prediction Summary (3000 cell bootstraps)
    est_sum_rows = []
    for (cname, ename), g in df_passive.groupby(["cohort", "estimator"], sort=False):
        mae_m, mae_lo, mae_hi = bootstrap_mean_ci(g["soh_mae"].to_numpy(), n_boot=n_boot, seed=seed_base)
        rmse_m, _, _ = bootstrap_mean_ci(g["soh_rmse"].to_numpy(), n_boot=n_boot, seed=seed_base)
        bias_m, _, _ = bootstrap_mean_ci(g["soh_bias"].to_numpy(), n_boot=n_boot, seed=seed_base)
        c90_m, _, _ = bootstrap_mean_ci(g["coverage_90"].to_numpy(), n_boot=n_boot, seed=seed_base)
        c95_m, c95_lo, c95_hi = bootstrap_mean_ci(g["coverage_95"].to_numpy(), n_boot=n_boot, seed=seed_base)
        w95_m, _, _ = bootstrap_mean_ci(g["mean_interval_width"].to_numpy(), n_boot=n_boot, seed=seed_base)
        brier_m, _, _ = bootstrap_mean_ci(g["brier_risk_H3"].to_numpy(), n_boot=n_boot, seed=seed_base)
        # Fold-pooled R2 across cells & steps
        n_tot = int(g["n_eval_steps"].sum())
        ss_res_tot = float(g["ss_res"].sum())
        y_sum_tot = float(g["y_sum"].sum())
        y_sq_tot = float(g["y_sq_sum"].sum())
        ss_tot_pool = max(y_sq_tot - (y_sum_tot ** 2) / max(n_tot, 1), 1e-12)
        est_sum_rows.append(
            {
                "cohort": cname,
                "estimator": ename,
                "n_cells": int(len(g)),
                "soh_mae_mean": mae_m,
                "soh_mae_ci95_lo": mae_lo,
                "soh_mae_ci95_hi": mae_hi,
                "soh_rmse_mean": rmse_m,
                "soh_bias_mean": bias_m,
                "r2_pooled": float(1.0 - ss_res_tot / ss_tot_pool),
                "r2_cell_median": float(g["r2_cell"].median()),
                "coverage_90_mean": c90_m,
                "coverage_95_mean": c95_m,
                "coverage_95_ci95_lo": c95_lo,
                "coverage_95_ci95_hi": c95_hi,
                "mean_width_95": w95_m,
                "brier_risk_H3_mean": brier_m,
            }
        )
    df_est_sum = pd.DataFrame(est_sum_rows)
    df_est_sum.to_csv(out_dir / "ESTIMATOR_PREDICTION_SUMMARY.csv", index=False, lineterminator="\n")

    # Aggregated Policy Matrix Summary (3000 cell bootstraps)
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
                "action_selection_estimator_independent": bool(pname == "fixed_time"),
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
                "ipw_cov95_mean": float(g["ipw_debiased_cov95"].mean()),
            }
        )
    df_pol_sum = pd.DataFrame(pol_sum_rows)
    df_pol_sum.to_csv(out_dir / "ESTIMATOR_POLICY_COMPARISON_SUMMARY.csv", index=False, lineterminator="\n")

    # Paired cell-level Wilcoxon + 3000 bootstrap CIs + Holm-Bonferroni per (cohort, estimator) family
    stat_rows = []
    for (cname, ename), g in df_cells.groupby(["cohort", "estimator"], sort=False):
        mkr = g[g["policy"] == "mkr_rcs"].set_index("cell_id")
        fam_rows = []
        p_raw_list = []
        for comp in ("fixed_time", "uncertainty_threshold", "myopic_1step_voi", "random_train_calibrated"):
            cmp_df = g[g["policy"] == comp].set_index("cell_id")
            common = sorted(set(mkr.index) & set(cmp_df.index))
            d_cost = mkr.loc[common, "decision_cost"].to_numpy() - cmp_df.loc[common, "decision_cost"].to_numpy()
            d_fs = mkr.loc[common, "false_safe_rate"].to_numpy() - cmp_df.loc[common, "false_safe_rate"].to_numpy()
            d_eff = mkr.loc[common, "diagnostic_effort_hours"].to_numpy() - cmp_df.loc[common, "diagnostic_effort_hours"].to_numpy()
            cm, clo, chi = bootstrap_mean_ci(d_cost, n_boot=n_boot, seed=seed_base + 7)
            fm, flo, fhi = bootstrap_mean_ci(d_fs, n_boot=n_boot, seed=seed_base + 8)
            em, elo, ehi = bootstrap_mean_ci(d_eff, n_boot=n_boot, seed=seed_base + 9)
            p_raw = safe_paired_wilcoxon(d_cost)
            p_raw_list.append(p_raw)
            fam_rows.append(
                {
                    "cohort": cname,
                    "estimator": ename,
                    "comparator": comp,
                    "n_paired_cells": len(common),
                    "delta_cost_mkr_minus_comp": cm,
                    "delta_cost_ci95_lo": clo,
                    "delta_cost_ci95_hi": chi,
                    "delta_fs_rate": fm,
                    "delta_fs_ci95_lo": flo,
                    "delta_fs_ci95_hi": fhi,
                    "delta_effort_hours": em,
                    "delta_effort_ci95_lo": elo,
                    "delta_effort_ci95_hi": ehi,
                    "wilcoxon_p_raw": p_raw,
                }
            )
        p_holm = holm_bonferroni(p_raw_list)
        for r, ph in zip(fam_rows, p_holm):
            r["wilcoxon_p_holm"] = float(ph)
            r["significant_holm_0p05"] = bool(ph < 0.05)
            stat_rows.append(r)

    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(out_dir / "PAIRED_STATISTICAL_TESTS.csv", index=False, lineterminator="\n")

    # Compare against prior leaky confirmatory random baseline where present
    prior_path = project_root / "outputs_v2" / "a2_confirmatory_metrics" / "confirmatory_stage2_per_cell.csv"
    if prior_path.exists():
        prior = pd.read_csv(prior_path)
        cost_col = "mean_step_combined_cost" if "mean_step_combined_cost" in prior.columns else "decision_cost"
        p2 = (
            prior[prior["policy"] == "random_matched_budget"]
            .groupby(["cohort", "estimator"], as_index=False)[[cost_col, "false_safe_rate", "full_rpt_rate", "quick_test_rate", "bay_hours_per_cell"]]
            .mean()
            .rename(
                columns={
                    cost_col: "prior_leaky_cost",
                    "false_safe_rate": "prior_leaky_fs",
                    "full_rpt_rate": "prior_leaky_full_rate",
                    "quick_test_rate": "prior_leaky_quick_rate",
                    "bay_hours_per_cell": "prior_leaky_hours",
                }
            )
        )
        new_rand = df_pol_sum[df_pol_sum["policy"] == "random_train_calibrated"][
            ["cohort", "estimator", "decision_cost_mean", "false_safe_rate_mean", "full_rpt_rate_mean", "quick_test_rate_mean", "res_check_rate_mean", "diagnostic_effort_hours_mean"]
        ]
        cmp_rand = pd.merge(new_rand, p2, on=["cohort", "estimator"], how="left")
        cmp_rand.to_csv(out_dir / "RANDOM_BASELINE_COMPARISON_VS_PRIOR_LEAKY.csv", index=False, lineterminator="\n")

    _plot_phase2_matrix(df_est_sum, df_pol_sum, out_dir / "PHASE_2_ESTIMATOR_AND_POLICY_MATRIX.png")

    elapsed = time.perf_counter() - t_start
    return {
        "elapsed_seconds": round(elapsed, 2),
        "matrix_rows": int(len(df_cells)),
        "passive_rows": int(len(df_passive)),
        "random_seed_rows": int(len(df_rand_seeds)),
        "stat_rows": int(len(df_stats)),
        "out_dir": str(out_dir),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="TTE Phase 2 Complete 4x5x5 Matrix Runner")
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = p.parse_args()
    res = run_phase2_matrix(args.project_root.resolve())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
