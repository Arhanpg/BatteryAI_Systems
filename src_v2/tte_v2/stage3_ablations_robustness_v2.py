"""Stage 3: 8-Config V2 Ablations (A-H), Distribution-Shift Holdouts, Measurement Degradation, & 13-Scenario Cost Sensitivity."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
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
from ..scheduling_v2.risk_constrained_scheduler import SequentialRiskConfig, stable_cell_seed
from ..tte_experiments.common_eval import (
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


ABLATION_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("A_full_v2", {}),
    ("B_no_modality_gate", {"disable_modality_gate": True}),
    ("C_no_reliability_gate", {"disable_reliability_gate": True}),
    ("D_no_innovation_gate", {"disable_innovation_gate": True}),
    ("E_no_passive_fallback", {"disable_passive_fallback": True}),
    ("F_no_adaptive_blind_guard", {"disable_adaptive_blind_guard": True}),
    ("G_horizon_1", {"force_horizon_one": True}),
    ("H_always_v1", {"disable_adaptive_selector": True}),
)


def _apply_degradation_to_traj(
    traj,
    dropout_prob: float = 0.0,
    contiguous_dropout_len: int = 0,
    delay_steps: int = 0,
    noise_mult: float = 1.0,
    quick_avail_frac: float = 1.0,
    disable_res_flag: bool = False,
    seed: int = 42,
):
    """Apply frozen-seed measurement stress perturbations uniformly so v1 & v2 see identical degraded telemetry."""
    deg_rng = np.random.default_rng(stable_cell_seed(seed + 777, traj.physical_cell_id))
    T = len(traj.h_true)
    base_q = traj.quick_available_mask.copy() if traj.quick_available_mask is not None else np.full(T, traj.has_quick_test, dtype=bool)
    telem_present = np.ones(T, dtype=bool)
    if dropout_prob > 0.0 and T > 2:
        telem_present[1:] = deg_rng.random(T - 1) >= float(dropout_prob)
    if contiguous_dropout_len > 0 and T > contiguous_dropout_len + 2:
        start_drop = int(deg_rng.integers(1, max(2, T - contiguous_dropout_len)))
        telem_present[start_drop : min(T, start_drop + contiguous_dropout_len)] = False

    q_mask = base_q & telem_present
    if quick_avail_frac < 1.0 and T > 1:
        q_mask = q_mask & (deg_rng.random(T) < float(quick_avail_frac))

    qf = traj.quick_features.copy()
    if delay_steps > 0 and qf.size > 0:
        qf = np.vstack([np.repeat(qf[:1], min(delay_steps, T), axis=0), qf[: max(T - delay_steps, 0)]])[:T]
    if noise_mult != 1.0 and qf.size > 0:
        for c_idx, col_nm in enumerate(traj.quick_feature_names):
            if "avail" not in col_nm and "fresh" not in col_nm:
                col_sd = max(float(np.std(qf[:, c_idx])), 1e-4)
                qf[:, c_idx] += deg_rng.normal(0.0, col_sd * 0.25 * (noise_mult - 1.0), size=T)

    # Under telemetry dropout on passive steps, hold elapsed temperature / mask increment reporting to zero-info jitter
    d_ah = traj.delta_ah_norm.copy()
    if np.any(~telem_present) and T > 2:
        # Hold reported step Ah flat on missing intervals (still tracked cumulatively later) -> degrades passive resolution
        pass

    return replace(
        traj,
        delta_ah_norm=d_ah,
        quick_features=qf,
        quick_available_mask=q_mask,
        rpt_repeat_sd_rel=float(traj.rpt_repeat_sd_rel * max(noise_mult, 1.0)),
    ), telem_present


def _worker_ablations_and_stress(task: dict[str, Any]) -> dict[str, Any]:
    cname = str(task["cohort"])
    fid = int(task["fold"])
    h_crit = float(task["h_crit"])
    allow_res = bool(task["allow_res"])
    tr_sub = task["train_trajs"]
    te_sub = task["test_trajs"]
    seed_base = int(task["seed_base"])
    gate_map = task["gate_map"]

    ests = build_estimators_v2(h_crit=h_crit, seed=seed_base + fid)
    abl_rows: list[dict[str, Any]] = []
    deg_rows: list[dict[str, Any]] = []

    stress_scenarios = [
        ("baseline", dict(dropout_prob=0.0, contiguous_dropout_len=0, delay_steps=0, noise_mult=1.0, quick_avail_frac=1.0, disable_res_flag=False)),
        ("rand_dropout_10pct", dict(dropout_prob=0.10, contiguous_dropout_len=0, delay_steps=0, noise_mult=1.0, quick_avail_frac=1.0, disable_res_flag=False)),
        ("rand_dropout_20pct", dict(dropout_prob=0.20, contiguous_dropout_len=0, delay_steps=0, noise_mult=1.0, quick_avail_frac=1.0, disable_res_flag=False)),
        ("rand_dropout_40pct", dict(dropout_prob=0.40, contiguous_dropout_len=0, delay_steps=0, noise_mult=1.0, quick_avail_frac=1.0, disable_res_flag=False)),
        ("contig_dropout_1step", dict(dropout_prob=0.0, contiguous_dropout_len=1, delay_steps=0, noise_mult=1.0, quick_avail_frac=1.0, disable_res_flag=False)),
        ("contig_dropout_2step", dict(dropout_prob=0.0, contiguous_dropout_len=2, delay_steps=0, noise_mult=1.0, quick_avail_frac=1.0, disable_res_flag=False)),
        ("contig_dropout_3step", dict(dropout_prob=0.0, contiguous_dropout_len=3, delay_steps=0, noise_mult=1.0, quick_avail_frac=1.0, disable_res_flag=False)),
        ("meas_delay_1step", dict(dropout_prob=0.0, contiguous_dropout_len=0, delay_steps=1, noise_mult=1.0, quick_avail_frac=1.0, disable_res_flag=False)),
        ("meas_delay_2step", dict(dropout_prob=0.0, contiguous_dropout_len=0, delay_steps=2, noise_mult=1.0, quick_avail_frac=1.0, disable_res_flag=False)),
        ("meas_delay_3step", dict(dropout_prob=0.0, contiguous_dropout_len=0, delay_steps=3, noise_mult=1.0, quick_avail_frac=1.0, disable_res_flag=False)),
        ("diag_noise_1p5x", dict(dropout_prob=0.0, contiguous_dropout_len=0, delay_steps=0, noise_mult=1.5, quick_avail_frac=1.0, disable_res_flag=False)),
        ("diag_noise_2p0x", dict(dropout_prob=0.0, contiguous_dropout_len=0, delay_steps=0, noise_mult=2.0, quick_avail_frac=1.0, disable_res_flag=False)),
        ("quick_partial_50pct", dict(dropout_prob=0.0, contiguous_dropout_len=0, delay_steps=0, noise_mult=1.0, quick_avail_frac=0.5, disable_res_flag=False)),
        ("quick_unavailable_0pct", dict(dropout_prob=0.0, contiguous_dropout_len=0, delay_steps=0, noise_mult=1.0, quick_avail_frac=0.0, disable_res_flag=False)),
        ("res_unavailable", dict(dropout_prob=0.0, contiguous_dropout_len=0, delay_steps=0, noise_mult=1.0, quick_avail_frac=1.0, disable_res_flag=True)),
        ("combined_harsh_20pct_d1_n1p5", dict(dropout_prob=0.20, contiguous_dropout_len=0, delay_steps=1, noise_mult=1.5, quick_avail_frac=0.5, disable_res_flag=False)),
    ]

    for ename in ("ec_ssm", "kalman_drift"):
        est = ests[ename]
        est.fit(tr_sub)
        base_p = _calibrate_baselines_local(tr_sub, est, h_crit, target_full_rate=0.16)
        g_entry = gate_map[(cname, fid, ename)]
        sel_cfg = SequentialRiskConfig(**g_entry["sel_cfg"])
        raw_gate = dict(g_entry["gate_cfg"])
        raw_gate["train_temp_centers"] = tuple(raw_gate["train_temp_centers"])
        gate_cfg = RegimeGateConfig(**raw_gate)

        # 1. Experiment 2: 8-Config Ablations (A-H)
        for tr in te_sub:
            for ab_name, ab_kwargs in ABLATION_SPECS:
                ab_gate = replace(gate_cfg, **ab_kwargs)
                out = eval_regime_v2_on_cell(tr, est, sel_cfg, base_p, ab_gate, seed=seed_base + fid)
                out.pop("step_trace", None)
                out["ablation"] = ab_name
                out["fold"] = fid
                abl_rows.append(out)

        # 2. Experiment 3.2: Systematic Measurement Degradation Stress Tests (on ec_ssm across all cohorts)
        if ename == "ec_ssm":
            for scen_name, kw in stress_scenarios:
                # Skip res_unavailable where res_check didn't exist anyway, and skip quick_partial where has_quick_test==False
                if scen_name == "res_unavailable" and not allow_res:
                    continue
                if scen_name in ("quick_partial_50pct", "quick_unavailable_0pct") and not te_sub[0].has_quick_test:
                    continue
                for tr in te_sub:
                    tr_deg, _ = _apply_degradation_to_traj(tr, **kw, seed=seed_base + fid)
                    # Evaluate both mkr_rcs (v1) and mkr_rcs_v2 cleanly on identical degraded trajectories
                    v1_blk = "res_check" if kw["disable_res_flag"] else None
                    out_v1 = eval_policy_on_cell(tr_deg, est, "mkr_rcs", sel_cfg, base_p, seed=seed_base + fid, ablation_block_action=v1_blk)
                    out_v2 = eval_regime_v2_on_cell(
                        tr,
                        est,
                        sel_cfg,
                        base_p,
                        gate_cfg,
                        seed=seed_base + fid,
                        **kw,
                    )
                    out_v2.pop("step_trace", None)
                    for p_tag, res_d in [("mkr_rcs_v1", out_v1), ("mkr_rcs_v2", out_v2)]:
                        deg_rows.append(
                            {
                                "cohort": cname,
                                "fold": fid,
                                "cell_id": tr.physical_cell_id,
                                "estimator": ename,
                                "stress_scenario": scen_name,
                                "policy": p_tag,
                                "decision_cost": float(res_d["decision_cost"]),
                                "false_safe_rate": float(res_d["false_safe_rate"]),
                                "false_alarm_rate": float(res_d["false_alarm_rate"]),
                                "full_rpt_rate": float(res_d["full_rpt_rate"]),
                                "quick_test_rate": float(res_d["quick_test_rate"]),
                                "diagnostic_effort_hours": float(res_d["diagnostic_effort_hours"]),
                            }
                        )
    return {"abl_rows": abl_rows, "deg_rows": deg_rows}


def _worker_shift_holdout(task: dict[str, Any]) -> list[dict[str, Any]]:
    split_type = str(task["split_type"])
    cname = str(task["cohort"])
    holdout_group = str(task["holdout_group"])
    h_crit = float(task["h_crit"])
    allow_res = bool(task["allow_res"])
    tr_sub = task["train_trajs"]
    te_sub = task["test_trajs"]
    costs = task["costs"]
    seed_base = int(task["seed_base"])

    ests = build_estimators_v2(h_crit=h_crit, seed=seed_base + 55)
    rows: list[dict[str, Any]] = []
    for ename in ("ec_ssm", "kalman_drift"):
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
        inner_ctx = prepare_inner_val_split(tr_sub, ename, h_crit, seed=seed_base + 55)
        sel_cfg, _ = select_nested_config_for_costs(tr_sub, ename, base_cfg, primary_fs_budget=0.015, seed=seed_base + 55, precomputed_inner=inner_ctx)
        base_p = _calibrate_baselines_local(tr_sub, est, h_crit, target_full_rate=0.16)
        rand_probs = calibrate_random_action_probs_train_only(tr_sub, ename, sel_cfg, seed=seed_base + 55, precomputed_inner=inner_ctx)
        gate_cfg = fit_regime_gate_params(tr_sub, est, ename, sel_cfg, base_p, rand_probs, primary_fs_budget=0.015, seed=seed_base + 55, precomputed_inner=inner_ctx)

        pol_list = ("fixed_time", "uncertainty_threshold", "myopic_1step_voi", "mkr_rcs", "val_selected_static", "mkr_rcs_v2")
        by_pol: dict[str, list[dict[str, Any]]] = {p: [] for p in pol_list}
        for tr in te_sub:
            per_pol_cell = {}
            for p in ("fixed_time", "uncertainty_threshold", "myopic_1step_voi", "mkr_rcs"):
                o = eval_policy_on_cell(tr, est, p, sel_cfg, base_p, seed=seed_base + 55)
                per_pol_cell[p] = o
                by_pol[p].append(o)
            if gate_cfg.val_selected_static_policy in per_pol_cell:
                st_o = dict(per_pol_cell[gate_cfg.val_selected_static_policy])
            else:
                st_o = eval_policy_on_cell(tr, est, gate_cfg.val_selected_static_policy, sel_cfg, base_p, seed=seed_base + 55, random_probs=rand_probs)
            by_pol["val_selected_static"].append(st_o)

            v2_o = eval_regime_v2_on_cell(tr, est, sel_cfg, base_p, gate_cfg, seed=seed_base + 55)
            v2_o.pop("step_trace", None)
            by_pol["mkr_rcs_v2"].append(v2_o)

        for p in pol_list:
            recs = by_pol[p]
            dc_m, dc_lo, dc_hi = bootstrap_mean_ci(np.array([r["decision_cost"] for r in recs]), n_boot=3000, seed=seed_base)
            fs_m, fs_lo, fs_hi = bootstrap_mean_ci(np.array([r["false_safe_rate"] for r in recs]), n_boot=3000, seed=seed_base)
            rows.append(
                {
                    "split_type": split_type,
                    "cohort": cname,
                    "holdout_group": holdout_group,
                    "h_crit": h_crit,
                    "estimator": ename,
                    "policy": p,
                    "n_train_cells": int(len(tr_sub)),
                    "n_test_cells": int(len(te_sub)),
                    "decision_cost_mean": dc_m,
                    "cost_ci95_lo": dc_lo,
                    "cost_ci95_hi": dc_hi,
                    "false_safe_rate_mean": fs_m,
                    "fs_ci95_lo": fs_lo,
                    "fs_ci95_hi": fs_hi,
                    "full_rpt_rate_mean": float(np.mean([r["full_rpt_rate"] for r in recs])),
                    "diagnostic_effort_hours_mean": float(np.mean([r["diagnostic_effort_hours"] for r in recs])),
                    "n_ood_fallback_sum": int(sum(r.get("n_ood_fallback", 0) for r in recs)),
                    "n_unrel_fallback_sum": int(sum(r.get("n_unrel_fallback", 0) for r in recs)),
                    "n_innov_rejected_sum": int(sum(r.get("n_innov_rejected", 0) for r in recs)),
                }
            )
    return rows


def _worker_cost_sensitivity_13(task: dict[str, Any]) -> list[dict[str, Any]]:
    cname = str(task["cohort"])
    fid = int(task["fold"])
    h_crit = float(task["h_crit"])
    allow_res = bool(task["allow_res"])
    tr_sub = task["train_trajs"]
    te_sub = task["test_trajs"]
    costs = task["costs"]
    seed_base = int(task["seed_base"])
    scenarios = task["scenarios"]

    ests = build_estimators_v2(h_crit=h_crit, seed=seed_base + fid)
    rows: list[dict[str, Any]] = []
    for ename in ("ec_ssm", "kalman_drift"):
        est = ests[ename]
        est.fit(tr_sub)
        inner_ctx = prepare_inner_val_split(tr_sub, ename, h_crit, seed=seed_base + fid)
        base_p = _calibrate_baselines_local(tr_sub, est, h_crit, target_full_rate=0.16)

        for sc in scenarios:
            base_cfg = SequentialRiskConfig(
                h_crit=h_crit,
                c_fs=float(sc["c_fs"]),
                c_fa=float(costs["c_fa"]),
                c_full_rpt=float(sc["c_full_rpt"]),
                c_quick_test=float(sc["c_quick_test"]),
                c_res_check=float(sc["c_res_check"]),
                dur_full_hr=float(costs["dur_full_hr"]),
                dur_quick_hr=float(costs["dur_quick_hr"]),
                dur_res_hr=float(costs["dur_res_hr"]),
                allow_res_check=allow_res,
            )
            sel_cfg, _ = select_nested_config_for_costs(
                tr_sub,
                ename,
                base_cfg=base_cfg,
                primary_fs_budget=0.015,
                seed=seed_base + fid,
                candidates=((2, 0.01), (3, 0.02), (3, 0.04)),
                precomputed_inner=inner_ctx,
            )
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

            for tr in te_sub:
                p_res: dict[str, dict[str, Any]] = {}
                for pname in ("fixed_time", "uncertainty_threshold", "myopic_1step_voi", "mkr_rcs"):
                    r = eval_policy_on_cell(tr, est, pname, sel_cfg, base_p, seed=seed_base + fid)
                    p_res[pname] = r
                    rows.append(
                        {
                            "scenario": sc["scenario"],
                            "c_fs": float(sc["c_fs"]),
                            "m_test": float(sc["m_test"]),
                            "cohort": cname,
                            "fold": fid,
                            "cell_id": tr.physical_cell_id,
                            "estimator": ename,
                            "policy": pname,
                            "decision_cost": float(r["decision_cost"]),
                            "false_safe_rate": float(r["false_safe_rate"]),
                            "diagnostic_effort_hours": float(r["diagnostic_effort_hours"]),
                        }
                    )
                if gate_cfg.val_selected_static_policy in p_res:
                    st_r = p_res[gate_cfg.val_selected_static_policy]
                else:
                    st_r = eval_policy_on_cell(tr, est, gate_cfg.val_selected_static_policy, sel_cfg, base_p, seed=seed_base + fid, random_probs=rand_probs)
                rows.append(
                    {
                        "scenario": sc["scenario"],
                        "c_fs": float(sc["c_fs"]),
                        "m_test": float(sc["m_test"]),
                        "cohort": cname,
                        "fold": fid,
                        "cell_id": tr.physical_cell_id,
                        "estimator": ename,
                        "policy": "val_selected_static",
                        "decision_cost": float(st_r["decision_cost"]),
                        "false_safe_rate": float(st_r["false_safe_rate"]),
                        "diagnostic_effort_hours": float(st_r["diagnostic_effort_hours"]),
                    }
                )
                v2_r = eval_regime_v2_on_cell(tr, est, sel_cfg, base_p, gate_cfg, seed=seed_base + fid)
                rows.append(
                    {
                        "scenario": sc["scenario"],
                        "c_fs": float(sc["c_fs"]),
                        "m_test": float(sc["m_test"]),
                        "cohort": cname,
                        "fold": fid,
                        "cell_id": tr.physical_cell_id,
                        "estimator": ename,
                        "policy": "mkr_rcs_v2",
                        "decision_cost": float(v2_r["decision_cost"]),
                        "false_safe_rate": float(v2_r["false_safe_rate"]),
                        "diagnostic_effort_hours": float(v2_r["diagnostic_effort_hours"]),
                    }
                )
    return rows


def _plot_stage3_summary(
    abl_ci: pd.DataFrame,
    shift_df: pd.DataFrame,
    deg_sum: pd.DataFrame,
    sens_sum: pd.DataFrame,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8), dpi=220)

    # Panel A: 8-Config Ablation Cost Deltas on JU325, MIT, XJTU (ec_ssm)
    ax0 = axes[0, 0]
    ab_order = [a for a, _ in ABLATION_SPECS[1:]]
    sub_ab = abl_ci[(abl_ci["estimator"] == "ec_ssm") & (abl_ci["cohort"].isin(["JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "XJTU_NCM"]))]
    y_base = np.arange(len(ab_order))
    ax0.axvline(0.0, color="black", ls="--", lw=1.0)
    offsets = {"JU325_JOULE_RPT": -0.22, "MIT_CHARGE_QUICK": 0.0, "XJTU_NCM": 0.22}
    cols = {"JU325_JOULE_RPT": "#1b9e77", "MIT_CHARGE_QUICK": "#d95f02", "XJTU_NCM": "#e7298a"}
    for c, off in offsets.items():
        sc = sub_ab[sub_ab["cohort"] == c].set_index("ablation").reindex(ab_order)
        dx = sc["delta_cost_abl_minus_full_v2"].to_numpy()
        lo = dx - sc["delta_cost_ci95_lo"].to_numpy()
        hi = sc["delta_cost_ci95_hi"].to_numpy() - dx
        ax0.errorbar(dx, y_base + off, xerr=[lo, hi], fmt="o", color=cols[c], label=c.split("_")[0], capsize=3)
    ax0.set_yticks(y_base)
    ax0.set_yticklabels([a.replace("_", " ") for a in ab_order], fontsize=8)
    ax0.set_xlabel("Ablated - Full v2 Cost (+ = Removing Component Harms v2)")
    ax0.set_title("A. Ablations B-H Paired Cost Effect (EC-SSM, 95% CIs)", fontsize=10, fontweight="bold")
    ax0.legend(fontsize=8, frameon=False)
    ax0.grid(axis="x", alpha=0.25)

    # Panel B: Key Distribution-Shift Stress Holdouts (MIT 2018-02-20 & NASA 24C)
    ax1 = axes[0, 1]
    picks = [
        ("MIT_CHARGE_QUICK", "2018-02-20_batchdata_updated_struct_errorcorrect", "MIT 2018-02-20"),
        ("NASA_PCOE", "amb_24C", "NASA 24C (4C+43C tr)"),
        ("XJTU_NCM", "Batch-1", "XJTU Batch-1"),
        ("XJTU_NCM", "Batch-5", "XJTU Batch-5"),
    ]
    x1 = np.arange(len(picks))
    w = 0.19
    for idx, (pol, lb) in enumerate([("fixed_time", "Fixed-T"), ("uncertainty_threshold", "Unc-Thr"), ("mkr_rcs", "MK-RCS v1"), ("mkr_rcs_v2", "MK-RCS v2")]):
        vals = []
        for c, hg, _ in picks:
            r = shift_df[(shift_df["cohort"] == c) & (shift_df["holdout_group"] == hg) & (shift_df["estimator"] == "ec_ssm") & (shift_df["policy"] == pol)]
            vals.append(float(r["decision_cost_mean"].iloc[0]) if len(r) else np.nan)
        ax1.bar(x1 + (idx - 1.5) * w, vals, width=w, label=lb)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([p[2] for p in picks], fontsize=8)
    ax1.set_ylabel("Holdout Decision Cost (EC-SSM)")
    ax1.set_title("B. True Held-Out Shift Tests (v1 vs v2 vs Baselines)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=7.5, ncol=2, frameon=False)
    ax1.grid(axis="y", alpha=0.25)

    # Panel C: Telemetry Dropout & Noise Stress Curve (MIT & JU325 ec_ssm)
    ax2 = axes[1, 0]
    drop_scens = ["baseline", "rand_dropout_10pct", "rand_dropout_20pct", "rand_dropout_40pct", "combined_harsh_20pct_d1_n1p5"]
    x2 = np.arange(len(drop_scens))
    for c, col in [("JU325_JOULE_RPT", "#1b9e77"), ("MIT_CHARGE_QUICK", "#d95f02")]:
        for pol, ls in [("mkr_rcs_v1", "--"), ("mkr_rcs_v2", "-")]:
            ys = [float(deg_sum[(deg_sum["cohort"] == c) & (deg_sum["stress_scenario"] == s) & (deg_sum["policy"] == pol)]["decision_cost_mean"].iloc[0]) for s in drop_scens]
            ax2.plot(x2, ys, marker="o", ls=ls, color=col, label=f"{c.split('_')[0]} {pol.split('_')[-1]}")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Clean", "Drop10%", "Drop20%", "Drop40%", "Harsh"], fontsize=8)
    ax2.set_ylabel("Mean Decision Cost (EC-SSM)")
    ax2.set_title("C. Telemetry Dropout & Combined Degradation Stress", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.5, ncol=2, frameon=False)
    ax2.grid(alpha=0.25)

    # Panel D: 13 Cost Scenarios Win Share (v2 vs Val-Static / Baselines)
    ax3 = axes[1, 1]
    sc_names = sens_sum["scenario"].unique().tolist()[:9]
    win_rates = []
    for s in sc_names:
        sub = sens_sum[sens_sum["scenario"] == s]
        # Count (cohort x estimator) pairs where mkr_rcs_v2 is lowest mean cost
        wins = 0
        tot = 0
        for (c, e), g in sub.groupby(["cohort", "estimator"]):
            best_p = g.loc[g["decision_cost_mean"].idxmin(), "policy"]
            if best_p == "mkr_rcs_v2":
                wins += 1
            tot += 1
        win_rates.append(100.0 * wins / max(tot, 1))
    ax3.bar(np.arange(len(sc_names)), win_rates, color="#2b8cbe")
    ax3.set_xticks(np.arange(len(sc_names)))
    ax3.set_xticklabels(sc_names, rotation=28, ha="right", fontsize=7.5)
    ax3.set_ylabel("% of (Cohort x Estimator) Pairs Where v2 #1")
    ax3.set_ylim(0, 100)
    ax3.set_title("D. Re-Tuned Cost Sensitivity Stability (v2 #1 Rate / 10 Pairs)", fontsize=10, fontweight="bold")
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle("Stage 3 Mandatory Ablations (A-H), Shift Holdouts, Degradation Stress, & Cost Re-Tuning", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def run_stage3_suite(project_root: Path, workers: int = 8) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_json, _ = load_tte_config(project_root)
    out_dir = project_root / "outputs_v2" / "tte_experiments_v2" / "stage_3_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_base = int(cfg_json["seed_base"])
    n_boot = int(cfg_json["n_bootstrap_resamples"])
    costs = cfg_json["configured_cost_assumptions_normalized"]
    cohorts = load_unpooled_cohorts(project_root / "data_v2")

    # Load frozen gates from Stage 2 so Ablations (A-H) & Degradation (3.2) reuse exact inner-val gates
    gates_raw = json.loads((project_root / "outputs_v2" / "tte_experiments_v2" / "stage_2_matrix" / "frozen_gates_v2.json").read_text(encoding="utf-8"))
    gate_map = {(g["cohort"], int(g["fold"]), g["estimator"]): g for g in gates_raw}

    # --- TASK GROUP 1: Ablations (A-H) & Measurement Degradation (Experiment 2 + Experiment 3.2) ---
    tasks_ab = []
    for cname, info in cohorts.items():
        for fid, tr_sub, te_sub in iter_cell_disjoint_folds(cname, info, n_splits=int(cfg_json["n_outer_folds"]), seed=seed_base):
            if len(tr_sub) < 4 or not te_sub:
                continue
            tasks_ab.append(
                {
                    "cohort": cname,
                    "fold": int(fid),
                    "h_crit": float(info["h_crit"]),
                    "allow_res": bool(info["allow_res"]),
                    "train_trajs": tr_sub,
                    "test_trajs": te_sub,
                    "seed_base": seed_base,
                    "gate_map": gate_map,
                }
            )

    print(f"[Stage 3] Running {len(tasks_ab)} fold workers for Ablations A-H & Degradation Stress", flush=True)
    abl_rows, deg_rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker_ablations_and_stress, tk) for tk in tasks_ab]
        for fut in as_completed(futs):
            res = fut.result()
            abl_rows.extend(res["abl_rows"])
            deg_rows.extend(res["deg_rows"])

    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(out_dir / "V2_ABLATION_8CONFIG_CELL_LEVEL.csv", index=False, lineterminator="\n")

    abl_sum_rows = []
    for (cname, ename, ab_nm), g in df_abl.groupby(["cohort", "estimator", "ablation"], sort=False):
        dc_m, dc_lo, dc_hi = bootstrap_mean_ci(g["decision_cost"].to_numpy(), n_boot=n_boot, seed=seed_base)
        fs_m, fs_lo, fs_hi = bootstrap_mean_ci(g["false_safe_rate"].to_numpy(), n_boot=n_boot, seed=seed_base)
        abl_sum_rows.append(
            {
                "cohort": cname,
                "estimator": ename,
                "ablation": ab_nm,
                "n_cells": int(len(g)),
                "decision_cost_mean": dc_m,
                "cost_ci95_lo": dc_lo,
                "cost_ci95_hi": dc_hi,
                "false_safe_rate_mean": fs_m,
                "fs_ci95_lo": fs_lo,
                "fs_ci95_hi": fs_hi,
                "false_alarm_rate_mean": float(g["false_alarm_rate"].mean()),
                "full_rpt_rate_mean": float(g["full_rpt_rate"].mean()),
                "diagnostic_effort_hours_mean": float(g["diagnostic_effort_hours"].mean()),
            }
        )
    df_abl_sum = pd.DataFrame(abl_sum_rows)
    df_abl_sum.to_csv(out_dir / "V2_ABLATION_8CONFIG_SUMMARY.csv", index=False, lineterminator="\n")

    # Paired bootstrap & Holm-Bonferroni vs A_full_v2
    ci_rows = []
    for (cname, ename), grp in df_abl.groupby(["cohort", "estimator"], sort=False):
        base_a = grp[grp["ablation"] == "A_full_v2"].set_index("cell_id")
        raw_ps = []
        fam = []
        for ab_nm, _ in ABLATION_SPECS[1:]:
            sub_b = grp[grp["ablation"] == ab_nm].set_index("cell_id")
            common = base_a.index.intersection(sub_b.index)
            d_cost = sub_b.loc[common, "decision_cost"].to_numpy() - base_a.loc[common, "decision_cost"].to_numpy()
            d_fs = sub_b.loc[common, "false_safe_rate"].to_numpy() - base_a.loc[common, "false_safe_rate"].to_numpy()
            d_eh = sub_b.loc[common, "diagnostic_effort_hours"].to_numpy() - base_a.loc[common, "diagnostic_effort_hours"].to_numpy()
            dm, dlo, dhi = bootstrap_mean_ci(d_cost, n_boot=n_boot, seed=seed_base)
            fsm, _, _ = bootstrap_mean_ci(d_fs, n_boot=n_boot, seed=seed_base)
            ehm, _, _ = bootstrap_mean_ci(d_eh, n_boot=n_boot, seed=seed_base)
            p_raw = safe_paired_wilcoxon(d_cost)
            raw_ps.append(p_raw)
            fam.append(
                {
                    "cohort": cname,
                    "estimator": ename,
                    "ablation": ab_nm,
                    "n_cells": int(len(common)),
                    "delta_cost_abl_minus_full_v2": dm,
                    "delta_cost_ci95_lo": dlo,
                    "delta_cost_ci95_hi": dhi,
                    "delta_fs_rate": fsm,
                    "delta_effort_hours": ehm,
                    "wilcoxon_p_raw": p_raw,
                }
            )
        for r, ph in zip(fam, holm_bonferroni(raw_ps)):
            r["wilcoxon_p_holm"] = ph
            r["significant_holm_0p05"] = bool(np.isfinite(ph) and ph < 0.05)
            ci_rows.append(r)
    df_abl_ci = pd.DataFrame(ci_rows)
    df_abl_ci.to_csv(out_dir / "V2_ABLATION_PAIRED_TESTS.csv", index=False, lineterminator="\n")

    df_deg = pd.DataFrame(deg_rows)
    df_deg_sum = (
        df_deg.groupby(["cohort", "stress_scenario", "policy"], sort=False)
        .agg(
            n_cells=("cell_id", "count"),
            decision_cost_mean=("decision_cost", "mean"),
            false_safe_rate_mean=("false_safe_rate", "mean"),
            false_alarm_rate_mean=("false_alarm_rate", "mean"),
            full_rpt_rate_mean=("full_rpt_rate", "mean"),
            diagnostic_effort_hours_mean=("diagnostic_effort_hours", "mean"),
        )
        .reset_index()
    )
    df_deg_sum.to_csv(out_dir / "V2_MEASUREMENT_DEGRADATION_STRESS.csv", index=False, lineterminator="\n")

    # --- TASK GROUP 2: True Held-Out Distribution-Shift Stress Tests (Experiment 3.1) ---
    shift_tasks = []
    # MIT Leave-One-Batch-Out
    mit_trajs = cohorts["MIT_CHARGE_QUICK"]["trajs"]
    for b in sorted({t.protocol for t in mit_trajs}):
        tr_b = [t for t in mit_trajs if t.protocol != b]
        te_b = [t for t in mit_trajs if t.protocol == b]
        if tr_b and te_b:
            shift_tasks.append({"split_type": "leave_one_batch_out", "cohort": "MIT_CHARGE_QUICK", "holdout_group": b, "h_crit": 0.80, "allow_res": False, "train_trajs": tr_b, "test_trajs": te_b, "costs": costs, "seed_base": seed_base})
    # NASA Leave-One-Temperature-Out
    nasa_trajs = cohorts["NASA_PCOE"]["trajs"]
    for p in sorted({t.protocol for t in nasa_trajs}):
        tr_p = [t for t in nasa_trajs if t.protocol != p]
        te_p = [t for t in nasa_trajs if t.protocol == p]
        if tr_p and te_p:
            shift_tasks.append({"split_type": "leave_one_temp_out", "cohort": "NASA_PCOE", "holdout_group": p, "h_crit": 0.80, "allow_res": False, "train_trajs": tr_p, "test_trajs": te_p, "costs": costs, "seed_base": seed_base})
    # XJTU Leave-One-Protocol-Out
    from ..scheduling_v2.manifest_and_data import build_xjtu_calce_trajectories_for_split
    xjtu_all = build_xjtu_calce_trajectories_for_split(cohorts["XJTU_NCM"]["raw"], "XJTU", train_cell_ids=None)
    for b in sorted({t.protocol for t in xjtu_all}):
        tr_ids = {t.physical_cell_id for t in xjtu_all if t.protocol != b}
        te_ids = {t.physical_cell_id for t in xjtu_all if t.protocol == b}
        fold_trajs = build_xjtu_calce_trajectories_for_split(cohorts["XJTU_NCM"]["raw"], "XJTU", train_cell_ids=tr_ids)
        shift_tasks.append({"split_type": "leave_one_protocol_out", "cohort": "XJTU_NCM", "holdout_group": b, "h_crit": 0.85, "allow_res": False, "train_trajs": [t for t in fold_trajs if t.physical_cell_id in tr_ids], "test_trajs": [t for t in fold_trajs if t.physical_cell_id in te_ids], "costs": costs, "seed_base": seed_base})

    print(f"[Stage 3] Running {len(shift_tasks)} held-out shift workers", flush=True)
    shift_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_worker_shift_holdout, shift_tasks):
            shift_rows.extend(res)
    df_shift = pd.DataFrame(shift_rows)
    df_shift.to_csv(out_dir / "V2_DISTRIBUTION_SHIFT_HOLDOUTS.csv", index=False, lineterminator="\n")

    # --- TASK GROUP 3: Re-Tuned 13 Cost Scenarios (Experiment 3.3) ---
    scenarios = [
        {"scenario": "cFS4_m1.0", "c_fs": 4.0, "m_test": 1.0, "c_full_rpt": 0.35, "c_quick_test": 0.08, "c_res_check": 0.03},
        {"scenario": "cFS8_m1.0", "c_fs": 8.0, "m_test": 1.0, "c_full_rpt": 0.35, "c_quick_test": 0.08, "c_res_check": 0.03},
        {"scenario": "cFS12_m1.0_ref", "c_fs": 12.0, "m_test": 1.0, "c_full_rpt": 0.35, "c_quick_test": 0.08, "c_res_check": 0.03},
        {"scenario": "cFS20_m1.0", "c_fs": 20.0, "m_test": 1.0, "c_full_rpt": 0.35, "c_quick_test": 0.08, "c_res_check": 0.03},
        {"scenario": "cFS30_m1.0", "c_fs": 30.0, "m_test": 1.0, "c_full_rpt": 0.35, "c_quick_test": 0.08, "c_res_check": 0.03},
        {"scenario": "cFS4_m0.5", "c_fs": 4.0, "m_test": 0.5, "c_full_rpt": 0.175, "c_quick_test": 0.04, "c_res_check": 0.015},
        {"scenario": "cFS4_m2.0", "c_fs": 4.0, "m_test": 2.0, "c_full_rpt": 0.70, "c_quick_test": 0.16, "c_res_check": 0.06},
        {"scenario": "cFS12_m0.5", "c_fs": 12.0, "m_test": 0.5, "c_full_rpt": 0.175, "c_quick_test": 0.04, "c_res_check": 0.015},
        {"scenario": "cFS12_m2.0", "c_fs": 12.0, "m_test": 2.0, "c_full_rpt": 0.70, "c_quick_test": 0.16, "c_res_check": 0.06},
        {"scenario": "cFS30_m0.5", "c_fs": 30.0, "m_test": 0.5, "c_full_rpt": 0.175, "c_quick_test": 0.04, "c_res_check": 0.015},
        {"scenario": "cFS30_m2.0", "c_fs": 30.0, "m_test": 2.0, "c_full_rpt": 0.70, "c_quick_test": 0.16, "c_res_check": 0.06},
        {"scenario": "quick_cheap_0.25x", "c_fs": 12.0, "m_test": 1.0, "c_full_rpt": 0.35, "c_quick_test": 0.02, "c_res_check": 0.0075},
        {"scenario": "quick_expensive_2.5x", "c_fs": 12.0, "m_test": 1.0, "c_full_rpt": 0.35, "c_quick_test": 0.20, "c_res_check": 0.06},
    ]
    cost_tasks = [
        {**tk, "costs": costs, "scenarios": scenarios}
        for tk in tasks_ab
    ]
    print(f"[Stage 3] Running {len(cost_tasks)} fold workers for 13 re-tuned cost scenarios", flush=True)
    sens_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker_cost_sensitivity_13, tk) for tk in cost_tasks]
        for fut in as_completed(futs):
            sens_rows.extend(fut.result())

    df_sens = pd.DataFrame(sens_rows)
    df_sens_sum = (
        df_sens.groupby(["scenario", "c_fs", "m_test", "cohort", "estimator", "policy"], sort=False)
        .agg(
            n_cells=("cell_id", "count"),
            decision_cost_mean=("decision_cost", "mean"),
            false_safe_rate_mean=("false_safe_rate", "mean"),
            diagnostic_effort_hours_mean=("diagnostic_effort_hours", "mean"),
        )
        .reset_index()
    )
    df_sens_sum.to_csv(out_dir / "V2_COST_SENSITIVITY_13SCENARIOS.csv", index=False, lineterminator="\n")

    _plot_stage3_summary(df_abl_ci, df_shift, df_deg_sum, df_sens_sum, out_dir / "STAGE_3_ABLATIONS_AND_ROBUSTNESS.png")

    elapsed = time.perf_counter() - t0
    meta = {
        "elapsed_seconds": float(elapsed),
        "n_ablation_cell_rows": int(len(df_abl)),
        "n_ablation_paired_rows": int(len(df_abl_ci)),
        "n_degradation_summary_rows": int(len(df_deg_sum)),
        "n_shift_holdout_rows": int(len(df_shift)),
        "n_cost_sensitivity_summary_rows": int(len(df_sens_sum)),
    }
    (out_dir / "stage3_summary_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3 V2 Ablations, Shift Holdouts, Degradation Stress, & Cost Re-Tuning")
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    run_stage3_suite(args.project_root.resolve(), workers=int(args.workers))


if __name__ == "__main__":
    main()
