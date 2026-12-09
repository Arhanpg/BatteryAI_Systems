"""Step 5.4 & 5.5 Strictly Causal Single-Pack Retrospective Case-Study Replay (Exposure-Only vs. Pack-Aware)."""
from __future__ import annotations

from math import erf, sqrt
from typing import Any
import numpy as np
import pandas as pd


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def run_causal_pack_replay(
    feats_df: pd.DataFrame,
    h_crit_branch: float = 0.85,
    c_fs: float = 12.0,
    c_fa: float = 2.0,
    c_full: float = 0.35,
    warmup_checks: int = 12,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare strictly causal exposure-only vs pack-aware scheduling across the 69 verified capacity-check epochs.

    IMPORTANT SCIENTIFIC LIMITATIONS (always enforced):
      - Evaluates ONLY Cycles >= 125 where verified full Capacity_check Discharges exist.
      - Uses weakest parallel branch SOH (soh_min_branch) — NEVER fabricates 36 cell capacities.
      - Retrospective single-pack case study ONLY (N = 1 test-bench pack); never claim population statistics.
    """
    valid = feats_df[feats_df["has_valid_capacity_check"]].sort_values("cycle_num").reset_index(drop=True).copy()
    if len(valid) <= warmup_checks + 4:
        return pd.DataFrame(), {"replay_executed": False, "reason": "Insufficient valid capacity-check epochs"}

    # Extract causal feature matrices (known BEFORE deciding whether to run capacity check at cycle t)
    x_exp = np.column_stack([
        np.ones(len(valid)),
        valid["cycle_num"].to_numpy(dtype=float) / 400.0,
        valid["wltp_ah_since_check"].to_numpy(dtype=float) / 50.0,
        valid["wltp_cycles_since_check"].to_numpy(dtype=float) / 10.0,
    ])
    x_pack = np.column_stack([
        x_exp,
        valid["pre_check_dv_cell_max_v"].to_numpy(dtype=float),
        valid["pre_check_di_branch_max_a"].to_numpy(dtype=float) / 5.0,
        valid["r_it5101_median_ohm"].to_numpy(dtype=float) * 10.0,
    ])
    y_true = valid["soh_min_branch"].to_numpy(dtype=float)

    trace_rows: list[dict[str, Any]] = []
    policies = ("fixed_every_3_checks", "exposure_only_risk", "pack_aware_risk")

    for pol in policies:
        n_op = 0
        n_full = 0
        fs_cnt = 0
        fa_cnt = 0
        test_cost = 0.0
        dec_loss = 0.0
        abs_errs = []

        for t in range(warmup_checks, len(valid)):
            X_use = x_exp if pol == "exposure_only_risk" else x_pack
            X_tr = X_use[:t]
            y_tr = y_true[:t]
            lam_reg = 2.0
            d = X_tr.shape[1]
            w = np.linalg.solve(X_tr.T @ X_tr + lam_reg * np.eye(d), X_tr.T @ y_tr)
            res_sd = float(np.clip(np.std(y_tr - X_tr @ w), 0.015, 0.15))

            mu_hat = float(np.clip(X_use[t] @ w, 0.50, 1.10))
            sig_hat = float(res_sd * (1.0 + 0.05 * valid["wltp_cycles_since_check"].iloc[t]))
            abs_errs.append(abs(mu_hat - float(y_true[t])))

            p_fail_prior = _norm_cdf((h_crit_branch - mu_hat) / max(sig_hat, 1e-4))
            # Check value of running full branch capacity check vs Bayes deferral risk
            r_prior = min(c_fs * p_fail_prior, c_fa * (1.0 - p_fail_prior))

            if pol == "fixed_every_3_checks":
                action = "full_cap_check" if ((t - warmup_checks) % 3 == 0) else "defer"
            else:
                # Request capacity check when immediate uncertainty boundary risk or threshold proximity warrants checkup
                action = "full_cap_check" if (r_prior > c_full or (h_crit_branch - mu_hat) >= -1.0 * sig_hat and r_prior > 0.5 * c_full) else "defer"

            if action == "full_cap_check":
                n_full += 1
                test_cost += c_full
                d_field = 1 if float(y_true[t]) <= h_crit_branch else 0
            else:
                d_field = 1 if (c_fs * p_fail_prior >= c_fa * (1.0 - p_fail_prior)) else 0

            is_fail = float(y_true[t]) <= h_crit_branch
            if is_fail and d_field == 0:
                fs_cnt += 1
                dec_loss += c_fs
            elif (not is_fail) and d_field == 1:
                fa_cnt += 1
                dec_loss += c_fa
            n_op += 1

            trace_rows.append(
                {
                    "validation_scope": "SINGLE_PACK_RETROSPECTIVE_CASE_STUDY_BRANCH_LEVEL_ONLY",
                    "cycle_num": int(valid["cycle_num"].iloc[t]),
                    "policy": pol,
                    "h_crit_min_branch": float(h_crit_branch),
                    "soh_min_branch_true": float(y_true[t]),
                    "soh_branch_sum_pack": float(valid["soh_branch_sum"].iloc[t]),
                    "mu_hat": mu_hat,
                    "sigma_hat": sig_hat,
                    "action": action,
                    "d_field": int(d_field),
                    "is_fail": bool(is_fail),
                    "false_safe": int(is_fail and d_field == 0),
                    "false_alarm": int((not is_fail) and d_field == 1),
                    "pre_check_dv_cell_max_v": float(valid["pre_check_dv_cell_max_v"].iloc[t]),
                }
            )

    df_trace = pd.DataFrame(trace_rows)
    sum_rows = []
    for pol, g in df_trace.groupby("policy", sort=False):
        n_g = len(g)
        fr = float((g["action"] == "full_cap_check").mean())
        fs = float(g["false_safe"].mean())
        fa = float(g["false_alarm"].mean())
        t_c = c_full * fr
        d_l = c_fs * fs + c_fa * fa
        sum_rows.append(
            {
                "validation_scope": "SINGLE_PACK_RETROSPECTIVE_CASE_STUDY_BRANCH_LEVEL_ONLY",
                "policy": pol,
                "n_eval_epochs": int(n_g),
                "mae_min_branch_soh": float(np.mean(np.abs(g["mu_hat"] - g["soh_min_branch_true"]))),
                "full_check_rate": fr,
                "false_safe_rate": fs,
                "false_alarm_rate": fa,
                "mean_step_test_cost": t_c,
                "mean_step_decision_loss": d_l,
                "combined_cost": t_c + d_l,
            }
        )
    df_sum = pd.DataFrame(sum_rows)
    return df_trace, {"replay_executed": True, "summary": df_sum.to_dict(orient="records")}
