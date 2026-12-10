"""Phase 6: Within-Cohort Stress Splits, Unpooled Cross-Cohort Transfer, SIL Runtime/Memory Benchmarks & Statistical Consolidation."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..scheduling_v2.estimators_v2 import build_estimators_v2
from ..scheduling_v2.ju325_corrective_and_gate_d import _calibrate_baselines_local
from ..scheduling_v2.manifest_and_data import build_xjtu_calce_trajectories_for_split
from ..scheduling_v2.risk_constrained_scheduler import SequentialRiskConfig
from ..scheduling_v2.sil_controller_v2 import run_sil_benchmark_v2
from .common_eval import (
    PRIMARY_ESTIMATORS,
    bootstrap_mean_ci,
    calibrate_random_action_probs_train_only,
    eval_policy_on_cell,
    load_tte_config,
    load_unpooled_cohorts,
    prepare_inner_val_split,
    select_nested_config_for_costs,
)


def _eval_stress_split(
    split_type: str,
    cohort_label: str,
    holdout_group: str,
    tr_sub: list,
    te_sub: list,
    h_crit: float,
    allow_res: bool,
    costs: dict[str, Any],
    seed_base: int,
    n_boot: int,
    estimators: tuple[str, ...] = ("ec_ssm", "kalman_drift"),
) -> list[dict[str, Any]]:
    if len(tr_sub) < 3 or not te_sub:
        return []
    rows: list[dict[str, Any]] = []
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
    for ename in estimators:
        est = build_estimators_v2(h_crit=h_crit, seed=seed_base)[ename].fit(tr_sub)
        inner_ctx = prepare_inner_val_split(tr_sub, ename, h_crit=h_crit, seed=seed_base)
        sel_cfg, _ = select_nested_config_for_costs(tr_sub, ename, base_cfg, primary_fs_budget=0.015, seed=seed_base, precomputed_inner=inner_ctx)
        bp = _calibrate_baselines_local(tr_sub, est, h_crit, target_full_rate=0.16)
        rand_probs = calibrate_random_action_probs_train_only(tr_sub, ename, sel_cfg, seed=seed_base, precomputed_inner=inner_ctx)

        for pname in ("fixed_time", "uncertainty_threshold", "myopic_1step_voi", "mkr_rcs"):
            res = [eval_policy_on_cell(tr, est, pname, sel_cfg, bp, seed=seed_base) for tr in te_sub]
            cm, clo, chi = bootstrap_mean_ci(np.array([r["decision_cost"] for r in res]), n_boot=n_boot, seed=seed_base)
            fm, flo, fhi = bootstrap_mean_ci(np.array([r["false_safe_rate"] for r in res]), n_boot=n_boot, seed=seed_base + 1)
            rows.append(
                {
                    "split_type": split_type,
                    "cohort": cohort_label,
                    "holdout_group": holdout_group,
                    "h_crit": float(h_crit),
                    "estimator": ename,
                    "policy": pname,
                    "n_train_cells": len(tr_sub),
                    "n_test_cells": len(te_sub),
                    "decision_cost_mean": cm,
                    "cost_ci95_lo": clo,
                    "cost_ci95_hi": chi,
                    "false_safe_rate_mean": fm,
                    "fs_ci95_lo": flo,
                    "fs_ci95_hi": fhi,
                    "false_alarm_rate_mean": float(np.mean([r["false_alarm_rate"] for r in res])),
                    "full_rpt_rate_mean": float(np.mean([r["full_rpt_rate"] for r in res])),
                    "quick_test_rate_mean": float(np.mean([r["quick_test_rate"] for r in res])),
                    "diagnostic_effort_hours_mean": float(np.mean([r["diagnostic_effort_hours"] for r in res])),
                    "soh_mae_in_loop": float(np.mean([r["soh_mae"] for r in res])),
                }
            )
        # Train-calibrated random (15 seeds per test cell for split stress check)
        rand_cells = []
        for tr in te_sub:
            rs = [eval_policy_on_cell(tr, est, "random_train_calibrated", sel_cfg, bp, seed=1001 + i, random_probs=rand_probs) for i in range(15)]
            rand_cells.append(
                {
                    "decision_cost": float(np.mean([x["decision_cost"] for x in rs])),
                    "false_safe_rate": float(np.mean([x["false_safe_rate"] for x in rs])),
                    "false_alarm_rate": float(np.mean([x["false_alarm_rate"] for x in rs])),
                    "full_rpt_rate": float(np.mean([x["full_rpt_rate"] for x in rs])),
                    "quick_test_rate": float(np.mean([x["quick_test_rate"] for x in rs])),
                    "diagnostic_effort_hours": float(np.mean([x["diagnostic_effort_hours"] for x in rs])),
                    "soh_mae": float(np.mean([x["soh_mae"] for x in rs])),
                }
            )
        cm, clo, chi = bootstrap_mean_ci(np.array([r["decision_cost"] for r in rand_cells]), n_boot=n_boot, seed=seed_base)
        fm, flo, fhi = bootstrap_mean_ci(np.array([r["false_safe_rate"] for r in rand_cells]), n_boot=n_boot, seed=seed_base + 1)
        rows.append(
            {
                "split_type": split_type,
                "cohort": cohort_label,
                "holdout_group": holdout_group,
                "h_crit": float(h_crit),
                "estimator": ename,
                "policy": "random_train_calibrated",
                "n_train_cells": len(tr_sub),
                "n_test_cells": len(te_sub),
                "decision_cost_mean": cm,
                "cost_ci95_lo": clo,
                "cost_ci95_hi": chi,
                "false_safe_rate_mean": fm,
                "fs_ci95_lo": flo,
                "fs_ci95_hi": fhi,
                "false_alarm_rate_mean": float(np.mean([r["false_alarm_rate"] for r in rand_cells])),
                "full_rpt_rate_mean": float(np.mean([r["full_rpt_rate"] for r in rand_cells])),
                "quick_test_rate_mean": float(np.mean([r["quick_test_rate"] for r in rand_cells])),
                "diagnostic_effort_hours_mean": float(np.mean([r["diagnostic_effort_hours"] for r in rand_cells])),
                "soh_mae_in_loop": float(np.mean([r["soh_mae"] for r in rand_cells])),
            }
        )
    return rows


def run_computational_sil_benchmark(cohorts: dict[str, Any], out_dir: Path, seed_base: int = 42) -> pd.DataFrame:
    """Measure CPU streaming SIL controller timing (mean/P95/P99/max ms), memory overhead, & safety interlock across 4 estimators."""
    mit_trajs = cohorts["MIT_CHARGE_QUICK"]["trajs"]
    tr_sil = mit_trajs[:45]
    te_sil = mit_trajs[45:85]
    ests = build_estimators_v2(h_crit=0.80, seed=seed_base)
    rows = []
    for ename in PRIMARY_ESTIMATORS:
        t_fit0 = time.perf_counter()
        tracemalloc.start()
        est = ests[ename].fit(tr_sil)
        fit_cur, fit_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        fit_sec = time.perf_counter() - t_fit0

        tracemalloc.start()
        res = run_sil_benchmark_v2(est, te_sil, out_dir / f"sil_trace_{ename}.json")
        _, stream_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append(
            {
                "benchmark_scope": "HOST_CPU_SOFTWARE_IN_THE_LOOP_NOT_EMBEDDED_MCU",
                "estimator": ename,
                "fit_time_s": round(fit_sec, 4),
                "fit_peak_mem_kib": round(fit_peak / 1024.0, 2),
                "stream_peak_mem_kib": round(stream_peak / 1024.0, 2),
                "n_packets_timed": int(res["n_packets_timed"]),
                "n_missing_ir_packets": int(res["n_missing_ir_packets"]),
                "mean_latency_ms": float(res["mean_latency_ms"]),
                "p95_latency_ms": float(res["p95_latency_ms"]),
                "p99_latency_ms": float(res["p99_latency_ms"]),
                "max_latency_ms": float(res["max_latency_ms"]),
                "passes_5ms_p99_budget": bool(res["passes_5ms_budget"]),
                "safety_interlock_verified": bool(res["safety_interlock_verified"]),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "COMPUTATIONAL_BENCHMARK_RESULTS.csv", index=False, lineterminator="\n")
    return df


def _plot_phase6_generalization(gen_df: pd.DataFrame, xfer_df: pd.DataFrame, sil_df: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=220)

    # Panel A: Named Regime Holdouts (MIT 2018-02-20, NASA amb_24C, XJTU Batch-1/5, CALCE CS2/CX2) under EC-SSM
    ax0 = axes[0]
    key_cases = [
        ("MIT_CHARGE_QUICK", "2018-02-20_batchdata_updated_struct_errorcorrect", "MIT\n2018-02-20"),
        ("NASA_PCOE", "amb_24C", "NASA\n24°C"),
        ("XJTU_NCM", "Batch-1", "XJTU\nBatch-1"),
        ("XJTU_NCM", "Batch-5", "XJTU\nBatch-5"),
        ("JU325_JOULE_RPT", "tier_3p2Ah", "JU325\n3.2Ah"),
    ]
    sub_e = gen_df[gen_df["estimator"] == "ec_ssm"]
    x = np.arange(len(key_cases))
    w = 0.25
    for idx, (pol, lbl, col) in enumerate([("fixed_time", "Fixed-T", "#4e79a7"), ("uncertainty_threshold", "UNC", "#f28e2b"), ("mkr_rcs", "MK-RCS", "#e15759")]):
        vals = []
        for c, hg, _ in key_cases:
            r = sub_e[(sub_e["cohort"] == c) & (sub_e["holdout_group"] == hg) & (sub_e["policy"] == pol)]
            vals.append(float(r["decision_cost_mean"].iloc[0]) if len(r) else np.nan)
        ax0.bar(x + (idx - 1) * w, vals, width=w, color=col, label=lbl)
    ax0.set_xticks(x)
    ax0.set_xticklabels([k[2] for k in key_cases], fontsize=8)
    ax0.set_ylabel("Holdout Decision Cost (EC-SSM)")
    ax0.set_title("Within-Cohort Regime Stress Tests", fontsize=10, fontweight="bold")
    ax0.legend(fontsize=8, frameon=False)
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: Zero-Shot Unpooled Cross-Cohort Transfer (EC-SSM)
    ax1 = axes[1]
    sub_x = xfer_df[xfer_df["estimator"] == "ec_ssm"]
    dirs = ["MIT_TO_XJTU", "XJTU_TO_MIT", "CALCE_TO_XJTU", "MIT_TO_CALCE"]
    xd = np.arange(len(dirs))
    for idx, (pol, lbl, col) in enumerate([("fixed_time", "Fixed-T", "#4e79a7"), ("uncertainty_threshold", "UNC", "#f28e2b"), ("mkr_rcs", "MK-RCS", "#e15759")]):
        vals = []
        for d in dirs:
            r = sub_x[(sub_x["cohort"] == d) & (sub_x["policy"] == pol)]
            vals.append(float(r["decision_cost_mean"].iloc[0]) if len(r) else np.nan)
        ax1.bar(xd + (idx - 1) * w, vals, width=w, color=col, label=lbl)
    ax1.set_xticks(xd)
    ax1.set_xticklabels(["MIT->XJTU\n(0.85)", "XJTU->MIT\n(0.80)", "CALCE->XJTU\n(0.85)", "MIT->CALCE\n(0.80)"], fontsize=7.5)
    ax1.set_ylabel("Zero-Shot Decision Cost")
    ax1.set_title("Unpooled Cross-Cohort Zero-Shot Transfer", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8, frameon=False)
    ax1.grid(axis="y", alpha=0.25)

    # Panel C: SIL Latency Across 4 Estimators (Mean & P99)
    ax2 = axes[2]
    xe = np.arange(len(sil_df))
    ax2.bar(xe - 0.16, sil_df["mean_latency_ms"], width=0.32, color="#4e79a7", label="Mean Latency (ms)")
    ax2.bar(xe + 0.16, sil_df["p99_latency_ms"], width=0.32, color="#e15759", label="P99 Latency (ms)")
    ax2.axhline(5.0, color="black", linestyle="--", linewidth=1.0, label="5.0 ms host SIL target")
    ax2.set_xticks(xe)
    ax2.set_xticklabels(sil_df["estimator"], rotation=16, ha="right", fontsize=8)
    ax2.set_ylabel("Packet Latency (ms, CPU Host)")
    ax2.set_title("SIL Controller Packet Latency (CPU Host)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.5, frameon=False)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 6 Generalization Stress Tests, Cross-Cohort Transfer & Host SIL Benchmarks", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def run_phase6_generalization(project_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_json, _ = load_tte_config(project_root)
    costs = cfg_json["configured_cost_assumptions_normalized"]
    n_boot = int(cfg_json["n_bootstrap_resamples"])
    seed_base = int(cfg_json["seed_base"])
    out_dir = project_root / "outputs_v2" / "tte_experiments" / "phase_6_generalization"
    out_dir.mkdir(parents=True, exist_ok=True)

    cohorts = load_unpooled_cohorts(project_root / "data_v2")
    gen_rows: list[dict[str, Any]] = []

    print("[Phase 6] Running Step 6.1 Within-Cohort Stress Splits...", flush=True)
    for cname, stype, allow_r in [
        ("JU325_JOULE_RPT", "leave_one_capacity_tier_out", True),
        ("MIT_CHARGE_QUICK", "leave_one_batch_out", False),
        ("NASA_PCOE", "leave_one_temp_out", False),
    ]:
        info = cohorts[cname]
        trajs = info["trajs"]
        h_crit = float(info["h_crit"])
        for grp in sorted({tr.protocol for tr in trajs}):
            tr_sub = [tr for tr in trajs if tr.protocol != grp]
            te_sub = [tr for tr in trajs if tr.protocol == grp]
            gen_rows.extend(_eval_stress_split(stype, cname, grp, tr_sub, te_sub, h_crit, allow_r, costs, seed_base, n_boot))

    for cname, src, stype in [("XJTU_NCM", "XJTU", "leave_one_protocol_out"), ("CALCE_LCO", "CALCE", "leave_one_subcohort_out")]:
        info = cohorts[cname]
        h_crit = float(info["h_crit"])
        raw = info["raw"]
        all_trajs = build_xjtu_calce_trajectories_for_split(raw, src, train_cell_ids=None)
        for grp in sorted({tr.protocol for tr in all_trajs}):
            tr_ids = {tr.physical_cell_id for tr in all_trajs if tr.protocol != grp}
            te_ids = {tr.physical_cell_id for tr in all_trajs if tr.protocol == grp}
            if len(tr_ids) < 3 or not te_ids:
                continue
            fold_trajs = build_xjtu_calce_trajectories_for_split(raw, src, train_cell_ids=tr_ids)
            gen_rows.extend(
                _eval_stress_split(
                    stype,
                    cname,
                    grp,
                    [tr for tr in fold_trajs if tr.physical_cell_id in tr_ids],
                    [tr for tr in fold_trajs if tr.physical_cell_id in te_ids],
                    h_crit,
                    False,
                    costs,
                    seed_base,
                    n_boot,
                )
            )

    df_gen = pd.DataFrame(gen_rows)
    df_gen.to_csv(out_dir / "GENERALIZATION_RESULTS.csv", index=False, lineterminator="\n")

    print("[Phase 6] Running Step 6.2 Unpooled Cross-Cohort Zero-Shot Transfer...", flush=True)
    mit_trajs = cohorts["MIT_CHARGE_QUICK"]["trajs"]
    xjtu_trajs = build_xjtu_calce_trajectories_for_split(cohorts["XJTU_NCM"]["raw"], "XJTU", train_cell_ids=None)
    calce_trajs = build_xjtu_calce_trajectories_for_split(cohorts["CALCE_LCO"]["raw"], "CALCE", train_cell_ids=None)
    mit_passive = [replace(tr, has_quick_test=False, quick_available_mask=np.zeros(len(tr.h_true), dtype=bool)) for tr in mit_trajs]

    xfer_rows: list[dict[str, Any]] = []
    for label, h_use, tr_s, te_s, hg in [
        ("MIT_TO_XJTU", 0.85, mit_passive, xjtu_trajs, "XJTU_h0.85"),
        ("XJTU_TO_MIT", 0.80, xjtu_trajs, mit_passive, "MIT_h0.80"),
        ("CALCE_TO_XJTU", 0.85, calce_trajs, xjtu_trajs, "XJTU_h0.85"),
        ("MIT_TO_CALCE", 0.80, mit_passive, calce_trajs, "CALCE_h0.80"),
    ]:
        xfer_rows.extend(_eval_stress_split("cross_cohort_zero_shot", label, hg, tr_s, te_s, h_use, False, costs, seed_base, n_boot))
    df_xfer = pd.DataFrame(xfer_rows)
    df_xfer.to_csv(out_dir / "CROSS_COHORT_TRANSFER_RESULTS.csv", index=False, lineterminator="\n")

    print("[Phase 6] Running Step 6.3 Host CPU SIL Benchmarks...", flush=True)
    df_sil = run_computational_sil_benchmark(cohorts, out_dir, seed_base=seed_base)

    _plot_phase6_generalization(df_gen, df_xfer, df_sil, out_dir / "PHASE_6_GENERALIZATION_AND_SIL.png")
    elapsed = time.perf_counter() - t0
    return {
        "elapsed_seconds": round(elapsed, 2),
        "generalization_rows": int(len(df_gen)),
        "transfer_rows": int(len(df_xfer)),
        "sil_rows": int(len(df_sil)),
        "out_dir": str(out_dir),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="TTE Phase 6 Generalization & Computational Benchmark Runner")
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = p.parse_args()
    res = run_phase6_generalization(args.project_root.resolve())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
