"""Gate D — Canonical reference targets, cross-rate P0 bridging, and censoring-aware EOL logic."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd


def fit_same_cell_rate_bridge(
    events_df: pd.DataFrame,
    source_family: str = "XJTU",
    bridge_batch: str = "Batch-3",
    canonical_c: float = 1.0,
) -> dict[float, float]:
    """Learn additive capacity offset delta_r = Q(C=r) - Q(C=canonical) strictly from verified bridge cells.

    For XJTU, Batch-3 rotates every 5 cycles across {0.5C, 1C, 2C, 3C, 5C} on the SAME cell.
    Pairing adjacent cycles within each 5-cycle block yields unbiased same-cell rate offsets.
    """
    sub = events_df[
        (events_df.source_family == source_family)
        & (events_df.source_batch == bridge_batch)
        & events_df.is_diagnostic
        & (~events_df.is_quarantined)
    ].copy()
    if sub.empty:
        return {canonical_c: 0.0}

    sub["rate_bin"] = sub["discharge_c_rate"].round(2)
    offsets: dict[float, list[float]] = {}
    for cell_id, cg in sub.groupby("physical_cell_id"):
        cg = cg.sort_values("cycle_index")
        canon_rows = cg[(cg.rate_bin - canonical_c).abs() <= 0.08]
        if canon_rows.empty:
            continue
        c_cyc = canon_rows["cycle_index"].to_numpy()
        c_q = canon_rows["q_integrated_dis_ah"].to_numpy()
        for row in cg.itertuples(index=False):
            rb = float(row.rate_bin)
            if abs(rb - canonical_c) <= 0.08:
                continue
            # Interpolate nearest canonical 1C cycle within +/- 5 cycles (strictly local bridge)
            diffs = np.abs(c_cyc - row.cycle_index)
            if np.min(diffs) <= 5:
                q_canon_local = float(c_q[int(np.argmin(diffs))])
                offsets.setdefault(rb, []).append(float(row.q_integrated_dis_ah - q_canon_local))

    bridge = {canonical_c: 0.0}
    for rb, vals in sorted(offsets.items()):
        if len(vals) >= 3:
            bridge[rb] = float(np.median(vals))
    return bridge


def compute_eol_and_censoring(
    diag_df: pd.DataFrame,
    soh_threshold: float = 0.80,
    consecutive_k: int = 5,
) -> pd.DataFrame:
    """Compute EOL event index & termination code strictly from consecutive canonical diagnostic anchors.

    Enforces Rule Gate D: SOH_ref <= 0.80 for `consecutive_k` consecutive CANONICAL diagnostic
    observations (e=0). Preserves right-censored cells (observed_eol=False, eol_event_seq=NaN)
    and never assigns pseudo-RUL=0.
    """
    rows: list[dict[str, Any]] = []
    for cell_id, cg in diag_df.groupby("physical_cell_id", sort=True):
        cg = cg.sort_values("event_seq_index")
        canon = cg[cg.event_code == 0]
        all_diag = cg[cg.event_code.isin([0, 1])]
        if canon.empty:
            rows.append(
                {
                    "physical_cell_id": cell_id,
                    "source_family": str(cg.source_family.iloc[0]),
                    "source_batch": str(cg.source_batch.iloc[0]),
                    "n_canonical_anchors": 0,
                    "n_total_anchors": int(len(all_diag)),
                    "q_ref0_ah": float(all_diag.q_ref_p0_ah.iloc[0]) if not all_diag.empty else np.nan,
                    "soh_min_canon": np.nan,
                    "observed_eol": False,
                    "eol_event_seq_index": np.nan,
                    "eol_cycle_index": np.nan,
                    "eol_cum_ah_dis": np.nan,
                    "termination_code": "NO_CANONICAL_ANCHORS",
                }
            )
            continue

        soh_vals = canon["soh_ref"].to_numpy(dtype=float)
        below = soh_vals <= soh_threshold
        eol_idx = None
        run = 0
        for idx, flag in enumerate(below):
            run = run + 1 if flag else 0
            if run >= consecutive_k:
                eol_idx = idx - consecutive_k + 1
                break

        if eol_idx is not None:
            r_eol = canon.iloc[eol_idx]
            rows.append(
                {
                    "physical_cell_id": cell_id,
                    "source_family": str(cg.source_family.iloc[0]),
                    "source_batch": str(cg.source_batch.iloc[0]),
                    "n_canonical_anchors": int(len(canon)),
                    "n_total_anchors": int(len(all_diag)),
                    "q_ref0_ah": float(canon["q_ref0_ah"].iloc[0]),
                    "soh_min_canon": float(np.nanmin(soh_vals)),
                    "observed_eol": True,
                    "eol_event_seq_index": int(r_eol["event_seq_index"]),
                    "eol_cycle_index": int(r_eol["cycle_index"]),
                    "eol_cum_ah_dis": float(r_eol["cum_ah_dis_ah"]),
                    "termination_code": "TRUE_EOL",
                }
            )
        else:
            rows.append(
                {
                    "physical_cell_id": cell_id,
                    "source_family": str(cg.source_family.iloc[0]),
                    "source_batch": str(cg.source_batch.iloc[0]),
                    "n_canonical_anchors": int(len(canon)),
                    "n_total_anchors": int(len(all_diag)),
                    "q_ref0_ah": float(canon["q_ref0_ah"].iloc[0]),
                    "soh_min_canon": float(np.nanmin(soh_vals)),
                    "observed_eol": False,
                    "eol_event_seq_index": np.nan,
                    "eol_cycle_index": np.nan,
                    "eol_cum_ah_dis": np.nan,
                    "termination_code": "STUDY_TERMINATION",
                }
            )
    return pd.DataFrame(rows)


def build_reference_targets(
    events_df: pd.DataFrame,
    xjtu_bridge: dict[float, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct Gate D reference_targets, diagnostic_anchors, and censoring_manifest."""
    ev = events_df.copy()
    bridge = xjtu_bridge if xjtu_bridge is not None else fit_same_cell_rate_bridge(ev, "XJTU", "Batch-3", 1.0)

    ev["q_ref_p0_ah"] = np.nan
    ev["rate_offset_applied_ah"] = 0.0
    ev["q_ref0_ah"] = np.nan
    ev["soh_ref"] = np.nan

    # Assign raw P0-calibrated capacity on diagnostic rows only (never partial operational rows!)
    diag_mask = ev.is_diagnostic & (~ev.is_quarantined)
    for idx in ev.index[diag_mask]:
        row = ev.loc[idx]
        if row["event_code"] == 0:
            ev.at[idx, "q_ref_p0_ah"] = float(row["q_integrated_dis_ah"])
        elif row["source_family"] == "XJTU":
            rb = float(round(row["discharge_c_rate"], 2))
            # Match closest calibrated bridge key within 0.08C tolerance
            best_k = min(bridge.keys(), key=lambda k: abs(k - rb))
            if abs(best_k - rb) <= 0.12:
                off = bridge[best_k]
                ev.at[idx, "rate_offset_applied_ah"] = float(off)
                ev.at[idx, "q_ref_p0_ah"] = float(row["q_integrated_dis_ah"] - off)

    # Initial Q_ref(i, 0) under P0 per physical cell (first P0-calibrated diagnostic anchor)
    q0_map: dict[str, float] = {}
    for cell_id, cg in ev[diag_mask].groupby("physical_cell_id"):
        cg = cg.sort_values("event_seq_index")
        canon = cg[cg.event_code == 0]
        if not canon.empty:
            q0_map[cell_id] = float(canon.iloc[0]["q_integrated_dis_ah"])
        else:
            valid_p0 = cg.dropna(subset=["q_ref_p0_ah"])
            if not valid_p0.empty:
                q0_map[cell_id] = float(valid_p0.iloc[0]["q_ref_p0_ah"])

    for cell_id, q0 in q0_map.items():
        cmask = ev.physical_cell_id == cell_id
        ev.loc[cmask, "q_ref0_ah"] = q0
        dmask = cmask & diag_mask & ev["q_ref_p0_ah"].notna()
        ev.loc[dmask, "soh_ref"] = ev.loc[dmask, "q_ref_p0_ah"] / q0

    diag_df = ev[diag_mask].copy().reset_index(drop=True)
    cens_df = compute_eol_and_censoring(diag_df, soh_threshold=0.80, consecutive_k=5)
    return ev, diag_df, cens_df
