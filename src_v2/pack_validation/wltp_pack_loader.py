"""Incremental CORA doi:10.34810/DATA2395 WLTP Battery-Pack Loader & Schema/Gap Auditor."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any
import numpy as np
import pandas as pd
import requests

CORA_API_DATASET_URL = "https://dataverse.csuc.cat/api/datasets/:persistentId/?persistentId=doi:10.34810/DATA2395"

CELL_VOLTAGE_COLS: tuple[str, ...] = tuple(
    f"Voltage_Cell_P{b}S{s} [V]" for b in (1, 2, 3) for s in range(1, 13)
)
BRANCH_CURRENT_COLS: tuple[str, ...] = ("Current_Actual_P1 [A]", "Current_Actual_P2 [A]", "Current_Actual_P3 [A]")
BRANCH_VOLTAGE_COLS: tuple[str, ...] = ("Voltage_Actual_P1 [V]", "Voltage_Actual_P2 [V]", "Voltage_Actual_P3 [V]")
CELL_TEMP_COLS: tuple[str, ...] = tuple(
    f"Temperature_Cell_{pos}_P{b}S{s} [degC]" for b in (1, 2, 3) for s in range(1, 13) for pos in ("Top", "Bottom")
)


def parse_cycle_num_from_filename(filename: str) -> int:
    m = re.search(r"Cycle_(\d+)", filename)
    return int(m.group(1)) if m else -1


def fetch_cora_file_catalog(external_root: Path) -> list[dict[str, Any]]:
    external_root.mkdir(parents=True, exist_ok=True)
    meta_path = external_root / "cora_files_metadata.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    resp = requests.get(CORA_API_DATASET_URL, timeout=45)
    resp.raise_for_status()
    files = resp.json()["data"]["latestVersion"]["files"]
    meta_path.write_text(json.dumps(files, indent=2), encoding="utf-8")
    return files


def download_or_stream_parquet(
    file_info: dict[str, Any],
    cache_dir: Path | None,
    session: requests.Session | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load Parquet either from external local cache (if Capacity_check or already cached) or stream in-memory."""
    df_meta = file_info["dataFile"]
    fid = int(df_meta["id"])
    fname = df_meta["filename"]

    if cache_dir is not None:
        local_path = cache_dir / fname
        sample_path = cache_dir.parent / "sample_parquets" / fname
        if sample_path.exists() and sample_path.stat().st_size == int(df_meta.get("filesize", 0)):
            sha = hashlib.sha256(sample_path.read_bytes()).hexdigest()
            return pd.read_parquet(sample_path), sha
        if local_path.exists() and local_path.stat().st_size == int(df_meta.get("filesize", 0)):
            sha = hashlib.sha256(local_path.read_bytes()).hexdigest()
            return pd.read_parquet(local_path), sha

    sess = session or requests.Session()
    url = f"https://dataverse.csuc.cat/api/access/datafile/{fid}"
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=90)
            r.raise_for_status()
            raw_bytes = r.content
            break
        except Exception:
            if attempt == 2:
                raise
    sha = hashlib.sha256(raw_bytes).hexdigest()
    # Persist Capacity_check Parquets cleanly (~452 MB total); stream WLTP in-memory to protect local D: disk space
    if cache_dir is not None and "Capacity_check" in fname:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / fname).write_bytes(raw_bytes)
    return pd.read_parquet(io.BytesIO(raw_bytes)), sha


def summarize_cycle_dataframe(
    df: pd.DataFrame,
    filename: str,
    sha256_hex: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute cycle-level & semicycle-level measurements preserving exact gaps without interpolation across gaps."""
    cyc_num = parse_cycle_num_from_filename(filename)
    is_partial = "partial_data" in filename
    file_kind = "Capacity_check" if "Capacity_check" in filename else "WLTP"

    ts = pd.to_datetime(df["Timestamp"], errors="coerce")
    valid_ts = ts.notna()
    dt_sec = ts.diff().dt.total_seconds().to_numpy(dtype=float, copy=True)
    dt_sec[0] = 0.0
    neg_ts = int(np.sum(dt_sec < -1e-6))
    # Never integrate across gaps > 10s (per dataset Scientific Data gap documentation)
    gaps_gt10 = dt_sec > 10.0
    gaps_gt60 = dt_sec > 60.0
    dt_valid_hr = np.where((dt_sec > 0.0) & (dt_sec <= 10.0), dt_sec / 3600.0, 0.0)

    v_cells = df.loc[:, [c for c in CELL_VOLTAGE_COLS if c in df.columns]].to_numpy(dtype=float)
    t_cells_raw = df.loc[:, [c for c in CELL_TEMP_COLS if c in df.columns]].to_numpy(dtype=float)
    # Filter open/faulty thermistor sentinel readings outside physical battery bounds [-10, 120] C (e.g. P3S11 ~650 C)
    t_cells = np.where((t_cells_raw >= -10.0) & (t_cells_raw <= 120.0), t_cells_raw, np.nan)
    i_branches = df.loc[:, [c for c in BRANCH_CURRENT_COLS if c in df.columns]].to_numpy(dtype=float)

    dv_cell = np.nanmax(v_cells, axis=1) - np.nanmin(v_cells, axis=1) if v_cells.shape[1] else np.full(len(df), np.nan)
    dt_cell = np.nanmax(t_cells, axis=1) - np.nanmin(t_cells, axis=1) if t_cells.shape[1] else np.full(len(df), np.nan)
    di_branch = np.nanmax(i_branches, axis=1) - np.nanmin(i_branches, axis=1) if i_branches.shape[1] else np.full(len(df), np.nan)

    i_batt = pd.to_numeric(df["Current_Actual_Battery [A]"], errors="coerce").to_numpy(dtype=float)
    v_batt = pd.to_numeric(df["Voltage_Actual_Battery [V]"], errors="coerce").to_numpy(dtype=float)
    r_it = pd.to_numeric(df["Resistance_Actual_Battery_IT5101 [Ohm]"], errors="coerce").to_numpy(dtype=float)
    t_amb = pd.to_numeric(df["Temperature_IN_Chamber [degC]"], errors="coerce").to_numpy(dtype=float)

    cyc_summary = {
        "cycle_num": int(cyc_num),
        "filename": filename,
        "file_kind": file_kind,
        "is_partial_tag": bool(is_partial),
        "sha256": sha256_hex,
        "n_rows": int(len(df)),
        "t_start": str(ts.iloc[0]) if valid_ts.any() else "",
        "t_end": str(ts.iloc[-1]) if valid_ts.any() else "",
        "wall_span_hr": float((ts.iloc[-1] - ts.iloc[0]).total_seconds() / 3600.0) if valid_ts.all() and len(df) >= 2 else np.nan,
        "valid_integrated_hr": float(np.sum(dt_valid_hr)),
        "median_dt_s": float(np.nanmedian(dt_sec[1:])) if len(df) > 1 else np.nan,
        "max_gap_s": float(np.nanmax(dt_sec[1:])) if len(df) > 1 else 0.0,
        "n_gaps_gt10s": int(np.sum(gaps_gt10)),
        "n_gaps_gt60s": int(np.sum(gaps_gt60)),
        "neg_dt_count": neg_ts,
        "missing_cell_v_frac": float(np.isnan(v_cells).mean()) if v_cells.size else 1.0,
        "missing_cell_t_frac": float(np.isnan(t_cells).mean()) if t_cells.size else 1.0,
        "dv_cell_mean_v": float(np.nanmean(dv_cell)),
        "dv_cell_max_v": float(np.nanmax(dv_cell)),
        "dt_cell_mean_c": float(np.nanmean(dt_cell)),
        "dt_cell_max_c": float(np.nanmax(dt_cell)),
        "di_branch_mean_a": float(np.nanmean(di_branch)),
        "di_branch_max_a": float(np.nanmax(di_branch)),
        "r_it5101_median_ohm": float(np.nanmedian(r_it)),
        "t_chamber_mean_c": float(np.nanmean(t_amb)),
        "ah_abs_pack": float(np.sum(np.abs(np.nan_to_num(i_batt, nan=0.0)) * dt_valid_hr)),
        "ah_dis_pack": float(np.sum(np.maximum(-np.nan_to_num(i_batt, nan=0.0), 0.0) * dt_valid_hr)),
        "ah_dis_p1": float(np.sum(np.maximum(-np.nan_to_num(i_branches[:, 0], nan=0.0), 0.0) * dt_valid_hr)),
        "ah_dis_p2": float(np.sum(np.maximum(-np.nan_to_num(i_branches[:, 1], nan=0.0), 0.0) * dt_valid_hr)),
        "ah_dis_p3": float(np.sum(np.maximum(-np.nan_to_num(i_branches[:, 2], nan=0.0), 0.0) * dt_valid_hr)),
        "v_batt_min": float(np.nanmin(v_batt)),
        "v_batt_max": float(np.nanmax(v_batt)),
    }

    # Semicycle-level event breakdown (crucial because WLTP files can contain Capacity check Discharge and vice-versa)
    semi_rows: list[dict[str, Any]] = []
    # Preserve contiguous blocks rather than merging two separated discharges of same Semicycle name
    semi_str = df["Semicycle"].astype(str).to_numpy()
    block_ids = np.zeros(len(df), dtype=int)
    for idx in range(1, len(df)):
        is_new = (semi_str[idx] != semi_str[idx - 1]) or gaps_gt10[idx]
        block_ids[idx] = block_ids[idx - 1] + (1 if is_new else 0)

    for bid in range(int(block_ids[-1]) + 1 if len(block_ids) else 0):
        m = block_ids == bid
        g_idx = np.where(m)[0]
        if len(g_idx) < 2:
            continue
        sc_name = str(semi_str[g_idx[0]])
        # First sample of a contiguous block has cross-block dt omitted
        dt_b = dt_valid_hr[g_idx].copy()
        dt_b[0] = 0.0
        ib = np.nan_to_num(i_batt[g_idx], nan=0.0)
        ip = np.nan_to_num(i_branches[g_idx], nan=0.0)
        vb = v_batt[g_idx]
        rb = r_it[g_idx]
        tb = t_amb[g_idx]

        semi_rows.append(
            {
                "cycle_num": int(cyc_num),
                "block_id": int(bid),
                "filename": filename,
                "file_kind": file_kind,
                "semicycle": sc_name,
                "n_rows": int(len(g_idx)),
                "duration_hr": float(np.sum(dt_b)),
                "t_start": str(ts.iloc[g_idx[0]]),
                "t_end": str(ts.iloc[g_idx[-1]]),
                "i_batt_median_a": float(np.nanmedian(i_batt[g_idx])),
                "i_p1_median_a": float(np.nanmedian(i_branches[g_idx, 0])),
                "i_p2_median_a": float(np.nanmedian(i_branches[g_idx, 1])),
                "i_p3_median_a": float(np.nanmedian(i_branches[g_idx, 2])),
                "v_start_v": float(vb[0]),
                "v_end_v": float(vb[-1]),
                "v_min_v": float(np.nanmin(vb)),
                "v_max_v": float(np.nanmax(vb)),
                "v_cell_min_end": float(np.nanmin(v_cells[g_idx[-1]])) if v_cells.shape[1] else np.nan,
                "v_cell_max_start": float(np.nanmax(v_cells[g_idx[0]])) if v_cells.shape[1] else np.nan,
                "ah_dis_pack": float(np.sum(np.maximum(-ib, 0.0) * dt_b)),
                "ah_dis_p1": float(np.sum(np.maximum(-ip[:, 0], 0.0) * dt_b)),
                "ah_dis_p2": float(np.sum(np.maximum(-ip[:, 1], 0.0) * dt_b)),
                "ah_dis_p3": float(np.sum(np.maximum(-ip[:, 2], 0.0) * dt_b)),
                "ah_chg_pack": float(np.sum(np.maximum(ib, 0.0) * dt_b)),
                "dv_cell_mean_v": float(np.nanmean(dv_cell[g_idx])),
                "dv_cell_p95_v": float(np.nanpercentile(dv_cell[g_idx], 95)),
                "dv_cell_end_v": float(dv_cell[g_idx[-1]]),
                "dt_cell_mean_c": float(np.nanmean(dt_cell[g_idx])),
                "dt_cell_p95_c": float(np.nanpercentile(dt_cell[g_idx], 95)),
                "di_branch_mean_a": float(np.nanmean(di_branch[g_idx])),
                "di_branch_p95_a": float(np.nanpercentile(di_branch[g_idx], 95)),
                "r_it5101_median_ohm": float(np.nanmedian(rb)),
                "r_it5101_start_ohm": float(rb[0]),
                "r_it5101_end_ohm": float(rb[-1]),
                "t_chamber_mean_c": float(np.nanmean(tb)),
            }
        )

    return cyc_summary, semi_rows
