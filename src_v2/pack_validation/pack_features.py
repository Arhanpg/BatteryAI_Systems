"""Step 5.2 & 5.3 Pack-Aware Feature Derivation & Strict Capacity-Check Ground-Truth Audit."""
from __future__ import annotations

import numpy as np
import pandas as pd


def audit_capacity_check_events(semi_df: pd.DataFrame, cyc_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly verify which 'Capacity check Discharge' blocks represent complete reference capacity checks.

    Never fabricates 36 individual cell capacities from branch currents; evaluates branch-level
    (P1, P2, P3) and sum-of-branch / pack delivered Ah only on complete contiguous checkups.
    """
    cap_dis = semi_df[semi_df["semicycle"] == "Capacity check Discharge"].copy()
    cap_dis = cap_dis.sort_values(["cycle_num", "block_id"]).reset_index(drop=True)
    if len(cap_dis) == 0:
        return cap_dis

    cap_dis["ah_dis_branch_sum"] = cap_dis["ah_dis_p1"] + cap_dis["ah_dis_p2"] + cap_dis["ah_dis_p3"]
    # Complete reference discharge criteria per Readme:
    # - Discharging current (i_batt_median < -0.5 A)
    # - Starts near full charge (>= 48.0 V pack) and reaches cutoff region (<= 39.2 V pack or <= 3.0 V min cell)
    # - Meaningful contiguous duration (>= 2.5 h -> ~1.6-2.0 A discharge on nominal ~7.5-9.8 Ah pack)
    starts_full = cap_dis["v_start_v"] >= 48.0
    hits_cutoff = (cap_dis["v_min_v"] <= 39.2) | (cap_dis["v_cell_min_end"] <= 3.05)
    is_discharge_dir = cap_dis["i_batt_median_a"] <= -0.5
    long_enough = cap_dis["duration_hr"] >= 2.5
    is_valid_full_cap = starts_full & hits_cutoff & is_discharge_dir & long_enough

    reasons = []
    for i in range(len(cap_dis)):
        r_list = []
        if not is_discharge_dir.iloc[i]:
            r_list.append("non_discharge_current")
        if not starts_full.iloc[i]:
            r_list.append(f"low_v_start({cap_dis['v_start_v'].iloc[i]:.1f}V)")
        if not hits_cutoff.iloc[i]:
            r_list.append(f"no_cutoff_reached(vmin={cap_dis['v_min_v'].iloc[i]:.1f}V)")
        if not long_enough.iloc[i]:
            r_list.append(f"truncated_dur({cap_dis['duration_hr'].iloc[i]:.2f}h)")
        reasons.append("VALID_FULL_CAP_CHECK" if not r_list else ";".join(r_list))

    cap_dis["is_valid_full_capacity_check"] = is_valid_full_cap.to_numpy()
    cap_dis["audit_classification"] = reasons

    # Reference nominal / initial baseline from earliest 3 valid capacity checks
    valid_rows = cap_dis[cap_dis["is_valid_full_capacity_check"]]
    if len(valid_rows) >= 1:
        q0_pack = float(valid_rows["ah_dis_pack"].iloc[: min(3, len(valid_rows))].median())
        q0_br_sum = float(valid_rows["ah_dis_branch_sum"].iloc[: min(3, len(valid_rows))].median())
        q0_p1 = float(valid_rows["ah_dis_p1"].iloc[: min(3, len(valid_rows))].median())
        q0_p2 = float(valid_rows["ah_dis_p2"].iloc[: min(3, len(valid_rows))].median())
        q0_p3 = float(valid_rows["ah_dis_p3"].iloc[: min(3, len(valid_rows))].median())
    else:
        q0_pack = q0_br_sum = q0_p1 = q0_p2 = q0_p3 = np.nan

    cap_dis["soh_pack_hall"] = np.where(cap_dis["is_valid_full_capacity_check"] & np.isfinite(q0_pack), cap_dis["ah_dis_pack"] / q0_pack, np.nan)
    cap_dis["soh_branch_sum"] = np.where(cap_dis["is_valid_full_capacity_check"] & np.isfinite(q0_br_sum), cap_dis["ah_dis_branch_sum"] / q0_br_sum, np.nan)
    cap_dis["soh_p1"] = np.where(cap_dis["is_valid_full_capacity_check"] & np.isfinite(q0_p1), cap_dis["ah_dis_p1"] / q0_p1, np.nan)
    cap_dis["soh_p2"] = np.where(cap_dis["is_valid_full_capacity_check"] & np.isfinite(q0_p2), cap_dis["ah_dis_p2"] / q0_p2, np.nan)
    cap_dis["soh_p3"] = np.where(cap_dis["is_valid_full_capacity_check"] & np.isfinite(q0_p3), cap_dis["ah_dis_p3"] / q0_p3, np.nan)
    branch_arr = cap_dis[["soh_p1", "soh_p2", "soh_p3"]].to_numpy(dtype=float)
    min_b = np.full(len(cap_dis), np.nan, dtype=float)
    has_any = np.any(np.isfinite(branch_arr), axis=1)
    if np.any(has_any):
        min_b[has_any] = np.nanmin(branch_arr[has_any], axis=1)
    cap_dis["soh_min_branch"] = min_b
    return cap_dis


def build_pack_decision_epochs(cyc_df: pd.DataFrame, cap_audit_df: pd.DataFrame) -> pd.DataFrame:
    """Build cycle-level feature table linking prior WLTP operational imbalance/exposure to valid capacity checks."""
    df = cyc_df.sort_values("cycle_num").reset_index(drop=True).copy()
    valid_cap = cap_audit_df[cap_audit_df["is_valid_full_capacity_check"]].groupby("cycle_num", as_index=False).first()
    df = pd.merge(
        df,
        valid_cap[["cycle_num", "ah_dis_pack", "ah_dis_branch_sum", "soh_pack_hall", "soh_branch_sum", "soh_p1", "soh_p2", "soh_p3", "soh_min_branch"]],
        on="cycle_num",
        how="left",
        suffixes=("", "_capcheck"),
    )
    wltp_since = 0
    ah_since = 0.0
    temp_exp_since = 0.0
    last_dv = np.nan
    last_dt = np.nan
    last_di = np.nan

    rows = []
    for _, r in df.iterrows():
        is_cap = bool(pd.notna(r["soh_branch_sum"]))
        if r["file_kind"] == "WLTP":
            wltp_since += 1
            ah_since += float(r["ah_abs_pack"])
            temp_exp_since += float(r["ah_abs_pack"]) * float(np.exp(0.03 * (r["t_chamber_mean_c"] - 25.0)))
            last_dv = float(r["dv_cell_max_v"])
            last_dt = float(r["dt_cell_max_c"])
            last_di = float(r["di_branch_max_a"])
        rows.append(
            {
                "cycle_num": int(r["cycle_num"]),
                "file_kind": r["file_kind"],
                "has_valid_capacity_check": is_cap,
                "wltp_cycles_since_check": int(wltp_since),
                "wltp_ah_since_check": float(ah_since),
                "wltp_temp_exp_since_check": float(temp_exp_since),
                "pre_check_dv_cell_max_v": float(last_dv) if np.isfinite(last_dv) else float(r["dv_cell_max_v"]),
                "pre_check_dt_cell_max_c": float(last_dt) if np.isfinite(last_dt) else float(r["dt_cell_max_c"]),
                "pre_check_di_branch_max_a": float(last_di) if np.isfinite(last_di) else float(r["di_branch_max_a"]),
                "dv_cell_mean_v": float(r["dv_cell_mean_v"]),
                "dt_cell_mean_c": float(r["dt_cell_mean_c"]),
                "di_branch_mean_a": float(r["di_branch_mean_a"]),
                "r_it5101_median_ohm": float(r["r_it5101_median_ohm"]),
                "t_chamber_mean_c": float(r["t_chamber_mean_c"]),
                "soh_branch_sum": r["soh_branch_sum"],
                "soh_pack_hall": r["soh_pack_hall"],
                "soh_min_branch": r["soh_min_branch"],
                "soh_p1": r["soh_p1"],
                "soh_p2": r["soh_p2"],
                "soh_p3": r["soh_p3"],
            }
        )
        if is_cap:
            wltp_since = 0
            ah_since = 0.0
            temp_exp_since = 0.0
    return pd.DataFrame(rows)
