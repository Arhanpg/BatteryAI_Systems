"""Gate B/E Causal Feature Admissibility & Leakage Audit Contract.

Enforces strict causal operational features computed strictly from raw timestamped
signals up to the prediction horizon (never using future events, full-discharge
capacity equivalents, or array-index slicing of mismatched curves).
"""
from __future__ import annotations

from typing import Sequence
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

CAUSAL_OPERATIONAL_FEATURES: tuple[str, ...] = (
    "op_q_partial_ah",         # Discharged Ah observed in segment (explicitly NOT full capacity)
    "op_duration_s",           # Physical segment elapsed time (s)
    "op_c_rate_local",         # Mean |I_dis| / Q_nom (C-rate)
    "op_i_rms_a",              # RMS discharge current (A)
    "op_i_std_a",              # Current std deviation (A)
    "op_v_start_v",            # Initial discharge voltage (V)
    "op_v_end_v",              # Final discharge voltage (V)
    "op_dv_total_v",           # Total voltage drop across observed segment (V)
    "op_dv_180s_v",            # Fixed-time 180s early voltage drop (V; NaN if dur < 180s)
    "op_dq_180s_ah",           # Fixed-time 180s early discharged Ah (Ah; NaN if dur < 180s)
    "op_dq_vwin_ah",           # Discharged Ah across fixed voltage window [3.90V -> 3.70V] if crossed
    "op_dt_vwin_s",            # Duration across fixed voltage window [3.90V -> 3.70V] (s)
    "op_temp_mean_c",          # Measured surface/ambient temperature (C; NaN if unmeasured)
    "op_reached_lower_cutoff", # Binary attainment flag
)

PROHIBITED_FEATURE_PATTERNS: tuple[str, ...] = (
    "soh",
    "rul",
    "eol",
    "q_ref",
    "qdlin",
    "full_capacity",
    "summary_discharge",
    "future_",
    "interp_",
)


def extract_causal_segment_features(
    time_s: np.ndarray,
    current_a: np.ndarray,
    voltage_v: np.ndarray,
    temp_c: np.ndarray | None,
    q_nom_ah: float,
    v_win_hi: float = 3.90,
    v_win_lo: float = 3.70,
    polarity_negative_discharge: bool = True,
    lower_cutoff_v: float = 2.5,
) -> dict[str, float]:
    """Compute strictly causal features from a single raw discharge segment (t, I, V, T).

    Every quantity uses only samples within this segment sorted cleanly by elapsed time t.
    Fixed early window (180 s) is sliced strictly by physical elapsed time t - t[0] <= 180.0.
    """
    t = np.asarray(time_s, dtype=float).reshape(-1)
    i_raw = np.asarray(current_a, dtype=float).reshape(-1)
    v = np.asarray(voltage_v, dtype=float).reshape(-1)
    n = min(len(t), len(i_raw), len(v))
    t, i_raw, v = t[:n], i_raw[:n], v[:n]

    i_dis = np.clip(-i_raw, 0.0, None) if polarity_negative_discharge else np.clip(i_raw, 0.0, None)

    finite = np.isfinite(t) & np.isfinite(i_dis) & np.isfinite(v)
    t, i_dis, v = t[finite], i_dis[finite], v[finite]
    temp = None
    if temp_c is not None:
        arr_t = np.asarray(temp_c, dtype=float).reshape(-1)[:n][finite]
        arr_t = arr_t[np.isfinite(arr_t)]
        if len(arr_t) > 0:
            temp = arr_t

    if len(t) < 2:
        return {k: np.nan for k in CAUSAL_OPERATIONAL_FEATURES}

    dt = np.diff(t)
    pos = dt > 0
    if not np.any(pos):
        return {k: np.nan for k in CAUSAL_OPERATIONAL_FEATURES}

    t_rel = t - t[0]
    dur_s = float(np.sum(dt[pos]))
    dq_step = 0.5 * (i_dis[:-1][pos] + i_dis[1:][pos]) * dt[pos] / 3600.0
    q_partial = float(np.sum(dq_step))
    cum_q = np.concatenate([[0.0], np.cumsum(np.where(pos, 0.5 * (i_dis[:-1] + i_dis[1:]) * np.maximum(dt, 0.0) / 3600.0, 0.0))])

    active = i_dis > 0.015
    i_act = i_dis[active] if np.any(active) else i_dis
    c_local = float(np.mean(i_act) / q_nom_ah) if q_nom_ah > 0 else np.nan
    i_rms = float(np.sqrt(np.mean(i_act ** 2)))
    i_std = float(np.std(i_act))

    # Fixed physical time window: first 180 s
    if t_rel[-1] >= 180.0:
        idx_180 = int(np.searchsorted(t_rel, 180.0, side="right")) - 1
        idx_180 = max(1, min(idx_180, len(t_rel) - 1))
        dv_180 = float(v[0] - v[idx_180])
        dq_180 = float(cum_q[idx_180])
    else:
        dv_180 = np.nan
        dq_180 = np.nan

    # Fixed physical voltage crossing window [v_win_hi -> v_win_lo]
    if np.max(v) >= v_win_hi and np.min(v) <= v_win_lo:
        hi_indices = np.where(v <= v_win_hi)[0]
        lo_indices = np.where(v <= v_win_lo)[0]
        if len(hi_indices) > 0 and len(lo_indices) > 0 and lo_indices[0] > hi_indices[0]:
            s_idx, e_idx = int(hi_indices[0]), int(lo_indices[0])
            dq_vwin = float(cum_q[e_idx] - cum_q[s_idx])
            dt_vwin = float(t_rel[e_idx] - t_rel[s_idx])
        else:
            dq_vwin, dt_vwin = np.nan, np.nan
    else:
        dq_vwin, dt_vwin = np.nan, np.nan

    return {
        "op_q_partial_ah": q_partial,
        "op_duration_s": dur_s,
        "op_c_rate_local": c_local,
        "op_i_rms_a": i_rms,
        "op_i_std_a": i_std,
        "op_v_start_v": float(v[0]),
        "op_v_end_v": float(v[-1]),
        "op_dv_total_v": float(v[0] - v[-1]),
        "op_dv_180s_v": dv_180,
        "op_dq_180s_ah": dq_180,
        "op_dq_vwin_ah": dq_vwin,
        "op_dt_vwin_s": dt_vwin,
        "op_temp_mean_c": float(np.mean(temp)) if temp is not None else np.nan,
        "op_reached_lower_cutoff": float(np.min(v) <= lower_cutoff_v + 0.05),
    }


def validate_feature_admissibility(columns: Sequence[str]) -> list[str]:
    """Return any column names violating the causal operational admissibility contract."""
    violations: list[str] = []
    for col in columns:
        low = col.lower()
        for pat in PROHIBITED_FEATURE_PATTERNS:
            if pat in low:
                violations.append(f"{col} matches prohibited pattern '{pat}'")
    return violations


def run_source_identity_shortcut_diagnostic(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    group_col: str = "protocol_group_id",
    cell_col: str = "physical_cell_id",
) -> dict[str, float]:
    """Train cell-disjoint linear source/protocol classifier to quantify residual physical separability."""
    work = df[[cell_col, group_col, *feature_cols]].dropna(subset=[group_col]).copy()
    if work[group_col].nunique() < 2 or len(work) < 50:
        return {"balanced_accuracy": np.nan, "n_groups": float(work[group_col].nunique()), "n_rows": float(len(work))}

    X = work[list(feature_cols)].copy()
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0).to_numpy(dtype=float)
    std = np.std(X, axis=0)
    X = (X - np.mean(X, axis=0)) / np.where(std > 1e-8, std, 1.0)
    y = work[group_col].astype(str).to_numpy()
    groups = work[cell_col].astype(str).to_numpy()

    n_splits = min(4, int(work[cell_col].nunique()))
    if n_splits < 2:
        return {"balanced_accuracy": np.nan, "n_groups": float(work[group_col].nunique()), "n_rows": float(len(work))}

    gkf = GroupKFold(n_splits=n_splits)
    accs: list[float] = []
    for tr, te in gkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        clf = LogisticRegression(max_iter=300, C=1.0)
        clf.fit(X[tr], y[tr])
        preds = clf.predict(X[te])
        accs.append(float(np.mean(preds == y[te])))
    return {
        "cell_disjoint_accuracy": float(np.mean(accs)) if accs else np.nan,
        "n_groups": float(work[group_col].nunique()),
        "n_rows": float(len(work)),
    }
