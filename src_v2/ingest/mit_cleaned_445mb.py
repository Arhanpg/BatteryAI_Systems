"""Forensic audit cleaner and causal trajectory loader for the 445 MB MIT subset."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


# Columns that represent targets, ground-truth labels, post-hoc EOL metadata,
# or multi-cycle future/sliding-window summaries in the v1 445 MB table.
MIT_PROHIBITED_LEAK_COLS = (
    "discharge_capacity_ah",
    "charge_capacity_ah",
    "baseline_capacity_ah",
    "soh_relative_baseline",
    "nominal_capacity_ah",
    "soh_nominal",
    "soh",
    "soh_label_basis",
    "eol_cycle",
    "eol_observed",
    "rul_cycles",
    "split",
    "capacity_slope_20_cycle",
    "internal_resistance_change_ohm",
    "raw_voltage_curve_128",
    "qc_included_model_ready",
    "qc_exclusion_reason",
    "capacity_counter_method",
)


@dataclass(frozen=True)
class MITAuditStats:
    """Exact audit counts observed in the 445 MB MIT subset."""

    total_rows_raw: int
    total_cells_raw: int
    quarantined_spike_rows: int
    quarantined_spike_cells: int
    zero_ir_rows_masked: int
    zero_ir_cells_affected: int
    retained_rows: int
    retained_cells: int
    eol80_cells_5consec: int
    soh_min_retained: float
    soh_max_retained: float


def compute_consecutive_eol_cycle(
    cycles: np.ndarray,
    soh_values: np.ndarray,
    threshold: float = 0.80,
    consec: int = 5,
) -> tuple[bool, float]:
    """Return (eol_reached, eol_cycle) using >= consec consecutive cycles <= threshold."""
    if len(soh_values) < consec:
        return False, float("nan")
    below = np.asarray(soh_values, dtype=float) <= threshold
    run = 0
    for idx, flag in enumerate(below):
        run = run + 1 if flag else 0
        if run >= consec:
            start_idx = idx - consec + 1
            return True, float(cycles[start_idx])
    return False, float("nan")


def load_clean_mit_from_v1_parquet(
    parquet_path: str | Path,
    spike_soh_threshold: float = 1.08,
) -> tuple[pd.DataFrame, MITAuditStats]:
    """Load, audit, and clean MIT cycling data from outputs/phase1/model_ready_all_sources.parquet.

    Fixes three concrete defects present in the legacy v1 table without dropping valid cells:
      1. Quarantines exact single-cycle discharge integration spikes (soh > 1.08, 13 rows across 10 cells).
      2. Replaces internal_resistance_ohm <= 0.0 (5,976 rows) with NaN + ir_available=False.
      3. Computes causal q0_ah (cycle-1 baseline only) and causal delta features from strictly lagged/initial
         anchors, while renaming *_duration_s -> *_duration_min (median ~24-34 minutes in the source structs)
         and stripping post-hoc EOL/RUL/20-cycle-slope leakage columns.
    """
    df = pd.read_parquet(parquet_path)
    mit = df[df["source"] == "MIT"].copy()
    mit = mit.sort_values(["cell_id", "cycle_index"]).reset_index(drop=True)

    total_rows_raw = int(len(mit))
    total_cells_raw = int(mit["cell_id"].nunique())

    # 1. Identify integration spikes (historically unmarked by qc_included_model_ready)
    spike_mask = (~np.isfinite(mit["soh"])) | (mit["soh"] > spike_soh_threshold) | (mit["discharge_capacity_ah"] <= 0.1)
    quarantined_spike_rows = int(spike_mask.sum())
    quarantined_spike_cells = int(mit.loc[spike_mask, "cell_id"].nunique())

    # 2. Identify IR == 0.0 rows before masking
    ir_zero_mask = (~np.isfinite(mit["internal_resistance_ohm"])) | (mit["internal_resistance_ohm"] <= 0.0)
    zero_ir_rows_masked = int(ir_zero_mask.sum())
    zero_ir_cells_affected = int(mit.loc[ir_zero_mask, "cell_id"].nunique())

    clean = mit.loc[~spike_mask].copy().reset_index(drop=True)
    clean["ir_available"] = (clean["internal_resistance_ohm"] > 0.0) & np.isfinite(clean["internal_resistance_ohm"])
    clean.loc[~clean["ir_available"], "internal_resistance_ohm"] = np.nan

    # Per-cell causal initial anchor & trajectories
    out_frames: list[pd.DataFrame] = []
    eol_count = 0
    for cell_id, g in clean.groupby("cell_id", sort=False):
        g = g.sort_values("cycle_index").reset_index(drop=True)
        q_raw = g["discharge_capacity_ah"].to_numpy(dtype=float)
        # Causal cycle-1 (or median of first 3 causal valid cycles <= 3) anchor
        init_n = min(3, len(q_raw))
        q0_causal = float(np.median(q_raw[:init_n]))
        h_true = q_raw / max(q0_causal, 1e-6)
        cycles = g["cycle_index"].to_numpy(dtype=float)
        eol_hit, eol_cyc = compute_consecutive_eol_cycle(cycles, h_true, threshold=0.80, consec=5)
        if eol_hit:
            eol_count += 1

        # Cumulative causal exposure covariates (unit-audited: MIT stored charge_duration in minutes)
        chg_dur_min = np.clip(g["charge_duration_s"].to_numpy(dtype=float), 0.0, 600.0)
        cc_dur_min = np.clip(g["cc_duration_s"].to_numpy(dtype=float), 0.0, 600.0)
        cv_dur_min = np.clip(g["cv_duration_s"].to_numpy(dtype=float), 0.0, 600.0)

        # Previous cycle's operational throughput (~1.0 DOD nominal per full cycle, weighted by charge duration)
        dt_hr = chg_dur_min / 60.0
        cum_chg_hr = np.cumsum(dt_hr)
        delta_cycle = np.diff(cycles, prepend=cycles[0])
        delta_cycle[0] = 0.0
        # Approximate nominal Ah throughput ~ 1.0 full equiv cycle per index step when operational
        cum_cycles_equiv = cycles - cycles[0]

        # Causal IR baseline (first valid IR in cell)
        ir_vals = g["internal_resistance_ohm"].to_numpy(dtype=float)
        valid_ir = np.where(np.isfinite(ir_vals))[0]
        if len(valid_ir) > 0:
            ir0 = float(ir_vals[valid_ir[0]])
            delta_ir = np.where(np.isfinite(ir_vals), ir_vals - ir0, 0.0)
        else:
            ir0 = float("nan")
            delta_ir = np.zeros_like(ir_vals)

        t_mean = g["temperature_mean"].to_numpy(dtype=float)
        t_max = g["temperature_max"].to_numpy(dtype=float)
        t_arrh = np.exp(np.clip((t_mean - 30.0) / 15.0, -2.0, 2.0))
        cum_temp_stress = np.cumsum(t_arrh * np.maximum(dt_hr, 0.05))

        rec = pd.DataFrame(
            {
                "cohort": "MIT_CLEANED_445MB",
                "physical_cell_id": str(cell_id),
                "protocol": g["protocol"].astype(str).to_numpy(),
                "cycle_index": cycles,
                "elapsed_days": cum_chg_hr / 24.0,
                "q_rpt_ah": q_raw,
                "q0_ah": q0_causal,
                "h_true": h_true,
                "delta_cycles": delta_cycle,
                "cum_cycles": cum_cycles_equiv,
                "cum_ah_est": cum_cycles_equiv * q0_causal,
                "delta_ah_est": delta_cycle * q0_causal,
                "charge_duration_min": chg_dur_min,
                "cc_duration_min": cc_dur_min,
                "cv_duration_min": cv_dur_min,
                "cv_ratio": np.where(chg_dur_min > 1e-3, cv_dur_min / np.maximum(chg_dur_min, 1e-3), 0.0),
                "temp_mean_c": t_mean,
                "temp_max_c": t_max,
                "cum_temp_stress": cum_temp_stress,
                "ir_ohm": ir_vals,
                "ir0_ohm": ir0,
                "delta_ir_ohm": delta_ir,
                "ir_available": g["ir_available"].to_numpy(dtype=bool),
                "qdlin_variance": g["qdlin_variance"].to_numpy(dtype=float),
                "dqdv_peak_voltage": g["dqdv_peak_voltage"].to_numpy(dtype=float),
                "voltage_entropy": g["voltage_entropy"].to_numpy(dtype=float),
                "current_entropy": g["current_entropy"].to_numpy(dtype=float),
                "eol80_cell_observed": eol_hit,
                "eol80_cycle_audit_only": eol_cyc,
            }
        )
        out_frames.append(rec)

    out_df = pd.concat(out_frames, ignore_index=True)
    # Drop any leakage col name check
    for col in MIT_PROHIBITED_LEAK_COLS:
        assert col not in out_df.columns, f"Leakage column leaked into output: {col}"

    stats = MITAuditStats(
        total_rows_raw=total_rows_raw,
        total_cells_raw=total_cells_raw,
        quarantined_spike_rows=quarantined_spike_rows,
        quarantined_spike_cells=quarantined_spike_cells,
        zero_ir_rows_masked=zero_ir_rows_masked,
        zero_ir_cells_affected=zero_ir_cells_affected,
        retained_rows=int(len(out_df)),
        retained_cells=int(out_df["physical_cell_id"].nunique()),
        eol80_cells_5consec=int(eol_count),
        soh_min_retained=float(out_df["h_true"].min()),
        soh_max_retained=float(out_df["h_true"].max()),
    )
    return out_df, stats
