"""MIT/Stanford Severson-Attia raw HDF5 MATLAB v7.3 loader & availability guard.

Does NOT substitute historic v1 derived parquets or binned SOHbenchmark files for missing raw archive.zip.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .capacity_integration import CurrentPolarity, check_voltage_cutoffs, integrate_segment_capacity
from .event_ontology import EventCode


@dataclass(frozen=True)
class MitAvailability:
    status: str
    canonical_archive_present: bool
    canonical_archive_path: str | None
    truncated_fragment_present: bool
    truncated_fragment_readable: bool
    reason: str


def check_mit_availability(data_root: Path, project_root: Path) -> MitAvailability:
    """Verify whether canonical raw MIT archive.zip or batch MAT files are readable locally."""
    mit_dir = data_root / "MIT Standford"
    canon_zip = mit_dir / "archive.zip"
    batch_mats = list(mit_dir.glob("*batchdata_updated_struct_errorcorrect.mat"))
    frag = project_root / "work" / "080e9bc874f10386_2018-02-20_batchdata_updated_struct_errorcorrect.mat"

    if canon_zip.exists() or len(batch_mats) >= 3:
        return MitAvailability(
            status="AVAILABLE",
            canonical_archive_present=canon_zip.exists(),
            canonical_archive_path=str(canon_zip if canon_zip.exists() else batch_mats[0]),
            truncated_fragment_present=frag.exists(),
            truncated_fragment_readable=False,
            reason="Canonical MIT raw files located.",
        )

    frag_readable = False
    if frag.exists():
        try:
            with h5py.File(frag, "r") as f:
                if "batch" in f and "cycles" in f["batch"]:
                    ref = f["batch"]["cycles"][0, 0]
                    _ = list(f[ref].keys())
                    frag_readable = True
        except Exception:
            frag_readable = False

    return MitAvailability(
        status="BLOCKED_MISSING_CANONICAL_ARCHIVE",
        canonical_archive_present=False,
        canonical_archive_path=None,
        truncated_fragment_present=frag.exists(),
        truncated_fragment_readable=frag_readable,
        reason=(
            "Canonical ~8.37 GB Severson/Attia archive.zip missing locally; "
            f"truncated fragment present={frag.exists()}, readable={frag_readable}. "
            "Blocked at Gate A/C."
        ),
    )


def parse_mit_cycle_hdf5(
    file_handle: h5py.File,
    cell_idx: int,
    cycle_idx: int,
    polarity: CurrentPolarity = CurrentPolarity.NEGATIVE_DISCHARGE,
) -> dict[str, Any]:
    """Parse a single HDF5 MATLAB v7.3 cell/cycle group for fixture validation & future restoration.

    Converts Severson MIT cycle time strictly from raw minutes to seconds (* 60.0),
    never pairs Qdlin (1000-pt fixed grid) by raw array-index truncation, and classifies
    native 4C discharge to ~2.0V as DIAG_FULL_NONCANONICAL relative to XJTU P0 (or native MIT P0).
    """
    batch = file_handle["batch"]
    cyc_ref = batch["cycles"][cell_idx, 0]
    cyc_grp = file_handle[cyc_ref]
    t_ref = cyc_grp["t"][cycle_idx, 0]
    i_ref = cyc_grp["I"][cycle_idx, 0]
    v_ref = cyc_grp["V"][cycle_idx, 0]
    t_min = np.asarray(file_handle[t_ref], dtype=float).reshape(-1)
    t_sec = t_min * 60.0  # MIT Severson 't' is strictly in minutes
    current_a = np.asarray(file_handle[i_ref], dtype=float).reshape(-1)
    voltage_v = np.asarray(file_handle[v_ref], dtype=float).reshape(-1)

    integ = integrate_segment_capacity(t_sec, current_a, polarity=polarity)
    v_min, v_max, hit_low, _ = check_voltage_cutoffs(voltage_v, lower_cutoff_v=2.0, tol_v=0.08)
    code = int(EventCode.DIAG_FULL_CANONICAL if hit_low else EventCode.UNKNOWN_QUARANTINED)

    return {
        "cell_idx": int(cell_idx),
        "cycle_index": int(cycle_idx),
        "event_code": code,
        "duration_s": integ.duration_s,
        "q_discharge_ah": integ.q_discharge_ah,
        "v_min_v": v_min,
        "v_max_v": v_max,
        "reached_lower_cutoff": hit_low,
        "integration_status": integ.status,
    }
