"""Stage 0 Audit: Passive EC-SSM vs Kalman mean equivalence, active update divergence, & CRLF/LF manifest audit."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..scheduling_v2.estimators_v2 import CorrectedECSSMV2, LinearKalmanDriftV2
from ..scheduling_v2.ju325_corrective_and_gate_d import _calibrate_baselines_local
from ..scheduling_v2.risk_constrained_scheduler import SequentialRiskConfig, _select_mkr_rcs_action, stable_cell_seed
from .common_eval import iter_cell_disjoint_folds, load_tte_config, load_unpooled_cohorts, select_nested_config_for_costs


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_step_trace_pair(traj, ec: CorrectedECSSMV2, kal: LinearKalmanDriftV2, h_crit: float) -> list[dict[str, Any]]:
    """Step-by-step open-loop passive comparison (t=0 anchor only, no subsequent updates)."""
    st_ec = ec.init_state(traj)
    st_kal = kal.init_state(traj)
    ec.observe_diagnostic(st_ec, traj, 0, "full_rpt")
    kal.observe_diagnostic(st_kal, traj, 0, "full_rpt")

    D = st_ec["D"]
    rows: list[dict[str, Any]] = []
    for t in range(1, len(traj.h_true)):
        p_ec = ec.predict_before_action(st_ec, traj, t)
        p_kal = kal.predict_before_action(st_kal, traj, t)
        y_t = float(traj.h_true[t])
        rows.append(
            {
                "cohort": traj.cohort,
                "cell_id": traj.physical_cell_id,
                "t": int(t),
                "dD": float(D[t] - D[t - 1]),
                "D": float(D[t]),
                "y_true": y_t,
                "ec_h_hat": float(p_ec.h_hat),
                "kal_h_hat": float(p_kal.h_hat),
                "abs_mean_diff": float(abs(p_ec.h_hat - p_kal.h_hat)),
                "ec_sigma": float(p_ec.sigma),
                "kal_sigma": float(p_kal.sigma),
                "abs_sigma_diff": float(abs(p_ec.sigma - p_kal.sigma)),
                "ec_cov95": int(abs(p_ec.h_hat - y_t) <= 1.959963984540054 * p_ec.sigma),
                "kal_cov95": int(abs(p_kal.h_hat - y_t) <= 1.959963984540054 * p_kal.sigma),
                "ec_rate_abs": float(p_ec.local_fade_rate_abs),
                "kal_rate_abs": float(p_kal.local_fade_rate_abs),
                "ec_rate_std": float(p_ec.rate_std),
                "kal_rate_std": float(p_kal.rate_std),
                "ec_cp_prob": float(p_ec.cp_prob),
                "kal_cp_prob": float(p_kal.cp_prob),
            }
        )
    return rows


def run_shared_action_trace_pair(
    traj,
    ec: CorrectedECSSMV2,
    kal: LinearKalmanDriftV2,
    cfg: SequentialRiskConfig,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Replay the EXACT same forced diagnostic action stream on EC-SSM vs Kalman so mean divergence isolates filter updates."""
    st_ec = ec.init_state(traj)
    st_kal = kal.init_state(traj)
    ec.observe_diagnostic(st_ec, traj, 0, "full_rpt")
    kal.observe_diagnostic(st_kal, traj, 0, "full_rpt")

    T = len(traj.h_true)
    q_avail = traj.quick_available_mask if traj.quick_available_mask is not None else np.full(T, traj.has_quick_test, dtype=bool)
    rows: list[dict[str, Any]] = []
    for t in range(1, T):
        p_ec = ec.predict_before_action(st_ec, traj, t)
        p_kal = kal.predict_before_action(st_kal, traj, t)
        y_t = float(traj.h_true[t])
        # Deterministic mixed action schedule exercising quick_test (every 3 steps when valid) and full_rpt (every 7 steps)
        if t % 7 == 0:
            action = "full_rpt"
        elif bool(traj.has_quick_test and q_avail[t]) and t % 3 == 0:
            action = "quick_test"
        else:
            action = "defer"
        rows.append(
            {
                "cohort": traj.cohort,
                "cell_id": traj.physical_cell_id,
                "t": int(t),
                "forced_action": action,
                "y_true": y_t,
                "ec_h_hat": float(p_ec.h_hat),
                "kal_h_hat": float(p_kal.h_hat),
                "abs_mean_diff": float(abs(p_ec.h_hat - p_kal.h_hat)),
                "ec_sigma": float(p_ec.sigma),
                "kal_sigma": float(p_kal.sigma),
                "abs_sigma_diff": float(abs(p_ec.sigma - p_kal.sigma)),
                "ec_eta_rec": float(st_ec["x"][2]),
            }
        )
        if action != "defer":
            ec.observe_diagnostic(st_ec, traj, t, action)
            kal.observe_diagnostic(st_kal, traj, t, action)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 Equivalence, Duplicate fit() & Reproducibility Audit")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    project_root = args.project_root.resolve()

    out_dir = project_root / "outputs_v2" / "tte_experiments_v2" / "stage_0_repro"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Audit all 417 cells in v1 ESTIMATOR_PREDICTION_METRICS.csv
    p_metrics = project_root / "outputs_v2" / "tte_experiments" / "phase_2_estimator_policy" / "ESTIMATOR_PREDICTION_METRICS.csv"
    df_m = pd.read_csv(p_metrics)
    ec_m = df_m[df_m["estimator"] == "ec_ssm"].set_index(["cohort", "cell_id"])
    ka_m = df_m[df_m["estimator"] == "kalman_drift"].set_index(["cohort", "cell_id"])
    joined = ec_m.join(ka_m, lsuffix="_ec", rsuffix="_kal")
    mae_diff = np.abs(joined["soh_mae_ec"] - joined["soh_mae_kal"])
    width_diff = np.abs(joined["mean_interval_width_ec"] - joined["mean_interval_width_kal"])
    cov95_diff = np.abs(joined["coverage_95_ec"] - joined["coverage_95_kal"])

    # 2. Export per-step passive & shared-active traces for 2 representative cells per cohort (10 cells)
    cohorts = load_unpooled_cohorts(project_root / "data_v2")
    passive_traces: list[dict[str, Any]] = []
    active_traces: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for cname, info in cohorts.items():
        h_crit = float(info["h_crit"])
        _, train_trajs, test_trajs = next(iter_cell_disjoint_folds(cname, info, n_splits=5, seed=42))
        ec = CorrectedECSSMV2(h_crit=h_crit, seed=42).fit(train_trajs)
        kal = LinearKalmanDriftV2(h_crit=h_crit, seed=42).fit(train_trajs)
        cfg = SequentialRiskConfig(h_crit=h_crit, allow_res_check=bool(info["allow_res"]))

        # Verify shared exposure params and median drift
        exp_diff = max(
            abs(ec.exp_params.alpha_ah - kal.exp_params.alpha_ah),
            abs(ec.exp_params.beta_cal - kal.exp_params.beta_cal),
            abs(ec.exp_params.gamma_dod - kal.exp_params.gamma_dod),
        )
        ec_init_rate = float(np.log1p(np.exp(float(np.clip(ec.z_r0_, -8.0, 4.0)))))
        kal_init_rate = float(-kal.r0_mean_)

        # Pick 2 representative cells per cohort: shortest/median and one reaching lowest h_true
        order = sorted(range(len(test_trajs)), key=lambda idx: float(np.min(test_trajs[idx].h_true)))
        picks = [test_trajs[order[0]], test_trajs[order[len(order) // 2]]]
        for tr in picks:
            pr = run_step_trace_pair(tr, ec, kal, h_crit)
            ar = run_shared_action_trace_pair(tr, ec, kal, cfg, seed=42)
            passive_traces.extend(pr)
            active_traces.extend(ar)
            df_p = pd.DataFrame(pr)
            df_a = pd.DataFrame(ar)
            summary_rows.append(
                {
                    "cohort": cname,
                    "cell_id": tr.physical_cell_id,
                    "n_steps": int(len(df_p)),
                    "exp_param_max_diff": float(exp_diff),
                    "ec_init_rate": ec_init_rate,
                    "kal_init_rate": kal_init_rate,
                    "init_rate_abs_diff": float(abs(ec_init_rate - kal_init_rate)),
                    "passive_max_mean_diff": float(df_p["abs_mean_diff"].max()),
                    "passive_max_sigma_diff": float(df_p["abs_sigma_diff"].max()),
                    "passive_ec_mae": float(np.mean(np.abs(df_p["ec_h_hat"] - df_p["y_true"]))),
                    "passive_kal_mae": float(np.mean(np.abs(df_p["kal_h_hat"] - df_p["y_true"]))),
                    "passive_ec_cov95": float(df_p["ec_cov95"].mean()),
                    "passive_kal_cov95": float(df_p["kal_cov95"].mean()),
                    "active_max_mean_diff": float(df_a["abs_mean_diff"].max()),
                    "active_mean_diff": float(df_a["abs_mean_diff"].mean()),
                    "active_ec_mae": float(np.mean(np.abs(df_a["ec_h_hat"] - df_a["y_true"]))),
                    "active_kal_mae": float(np.mean(np.abs(df_a["kal_h_hat"] - df_a["y_true"]))),
                    "active_max_eta_rec_abs": float(np.max(np.abs(df_a["ec_eta_rec"]))),
                }
            )

    pd.DataFrame(passive_traces).to_csv(out_dir / "EC_SSM_VS_KALMAN_STEP_TRACE_PASSIVE.csv", index=False, lineterminator="\n")
    pd.DataFrame(active_traces).to_csv(out_dir / "EC_SSM_VS_KALMAN_STEP_TRACE_ACTIVE.csv", index=False, lineterminator="\n")
    pd.DataFrame(summary_rows).to_csv(out_dir / "EC_SSM_VS_KALMAN_ACTIVE_VS_PASSIVE_SUMMARY.csv", index=False, lineterminator="\n")

    # 3. Audit manifest CRLF vs LF root cause BEFORE normalization
    v1_manifest_path = project_root / "outputs_v2" / "tte_experiments" / "FROZEN_PUBLICATION_MANIFEST.json"
    v1_manifest = json.loads(v1_manifest_path.read_text(encoding="utf-8"))
    eol_audit_rows = []
    for entry in v1_manifest["files"]:
        fp = project_root / entry["path"]
        raw = fp.read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        eol_audit_rows.append(
            {
                "path": entry["path"],
                "manifest_sha256": entry["sha256"],
                "raw_disk_sha256": sha256_bytes(raw),
                "lf_normalized_sha256": sha256_bytes(lf),
                "raw_has_crlf": bool(b"\r\n" in raw),
                "raw_equals_lf": bool(raw == lf),
                "raw_bytes": int(len(raw)),
                "lf_bytes": int(len(lf)),
            }
        )
    df_eol = pd.DataFrame(eol_audit_rows)
    df_eol.to_csv(out_dir / "MANIFEST_CRLF_VS_LF_AUDIT.csv", index=False, lineterminator="\n")

    # Summary JSON
    audit_json = {
        "n_cells_audited_in_v1_passive_metrics": int(len(joined)),
        "v1_passive_mae_max_abs_diff_across_all_417_cells": float(mae_diff.max()),
        "v1_passive_width95_median_abs_diff": float(width_diff.median()),
        "v1_passive_width95_max_abs_diff": float(width_diff.max()),
        "v1_passive_cov95_cells_differing": int((cov95_diff > 1e-9).sum()),
        "n_representative_cells_step_traced": int(len(summary_rows)),
        "passive_trace_max_mean_diff": float(max(r["passive_max_mean_diff"] for r in summary_rows)),
        "passive_trace_max_sigma_diff": float(max(r["passive_max_sigma_diff"] for r in summary_rows)),
        "active_trace_max_mean_diff": float(max(r["active_max_mean_diff"] for r in summary_rows)),
        "n_manifest_files_with_windows_crlf": int(df_eol["raw_has_crlf"].sum()),
        "n_manifest_csv_files_with_crlf": int(df_eol[df_eol["path"].str.endswith(".csv")]["raw_has_crlf"].sum()),
    }
    (out_dir / "stage0_audit_summary.json").write_text(json.dumps(audit_json, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit_json, indent=2))


if __name__ == "__main__":
    main()
