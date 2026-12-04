"""XJTU-SY raw MATLAB ingestion & causal event segmentation (Gate B / Gate C / Gate D).

Verified directly against XJTU Data Introduction-English.pdf & Codes/Extract_features/*.m:
- LISHEN 18650 NCM523, Q_nom = 2.0 Ah, V in [2.5, 4.2] V
- current_A > 0 -> CHARGE; current_A < 0 -> DISCHARGE (NEGATIVE_DISCHARGE)
- relative_time_min resets to 0 at step transitions inside each cycle_i struct; therefore
  each cycle MUST be split into contiguous sub-segments whenever dt <= 0 or current regime switches.
- Canonical reference protocol P0_XJTU = 1.0C (-2.0 A) full discharge to 2.5V (e=0).
- Noncanonical full-depth rates {0.2C, 0.5C, 2C, 3C, 5C} to 2.5V -> e=1.
- Quarantines anomalous voltage spikes (e.g., B1/battery-1 cyc 390 V=4.6397V) -> e=99.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import io
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.io

from .capacity_integration import (
    CurrentPolarity,
    check_voltage_cutoffs,
    compare_counter_discrepancy,
    integrate_segment_capacity,
)
from .common import DEFAULT_EXTERNAL_DATA_ROOT
from .event_ontology import EventCode
from .feature_admissibility import extract_causal_segment_features

Q_NOM_XJTU_AH = 2.0


def _infer_c_rate_from_desc(desc: str, default_i_a: float) -> float:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*C\s+discharge", desc, re.I)
    if m:
        return float(m.group(1))
    return float(abs(default_i_a) / Q_NOM_XJTU_AH)


def classify_xjtu_discharge_segment(
    batch: str,
    description: str,
    v_min: float,
    v_max: float,
    c_rate: float,
    duration_s: float,
    q_dis_ah: float,
    discrepancy_ok: bool,
) -> tuple[int, bool, str]:
    """Classify a discharge segment under the unified {0..7, 99} ontology."""
    # Quarantine corrupted voltage spikes or physically impossible voltage bounds
    if not np.isfinite(v_min) or not np.isfinite(v_max) or v_max > 4.25 or v_min < 2.30:
        return int(EventCode.UNKNOWN_QUARANTINED), False, f"VOLTAGE_ANOMALY_V=[{v_min:.4f},{v_max:.4f}]"
    if not np.isfinite(q_dis_ah) or q_dis_ah <= 0.005 or duration_s < 5.0:
        return int(EventCode.UNKNOWN_QUARANTINED), False, "TRIVIAL_OR_INVALID_DISCHARGE"

    dlow = description.lower()
    reached_2p5 = v_min <= 2.58
    reached_3p0 = v_min <= 3.08

    # Canonical check: full depth to 2.5V at 1.0C (-2.0A)
    if "[test capacity]" in dlow or batch in {"Batch-1", "Batch-2", "Batch-3"}:
        if reached_2p5:
            is_canonical_1c = abs(c_rate - 1.0) <= 0.12
            if not discrepancy_ok and batch in {"Batch-1", "Batch-2"} and q_dis_ah < 0.2:
                return int(EventCode.UNKNOWN_QUARANTINED), False, "TRUNCATED_OR_COUNTER_MISMATCH"
            if is_canonical_1c:
                return int(EventCode.DIAG_FULL_CANONICAL), True, "FULL_1C_TO_2.5V_CANONICAL"
            return int(EventCode.DIAG_FULL_NONCANONICAL), False, f"FULL_{c_rate:.2f}C_TO_2.5V_NONCANONICAL"

    # Non-test-capacity operational cycles
    if batch == "Batch-4":
        return int(EventCode.OP_PARTIAL_VOLTAGE), False, f"B4_PARTIAL_3V_{c_rate:.2f}C"
    if batch == "Batch-5":
        return int(EventCode.OP_DYNAMIC_RANDOM), False, "B5_RANDOM_WALK_DISCHARGE"
    if batch == "Batch-6":
        return int(EventCode.OP_PARTIAL_DURATION), False, "B6_GEO_FIXED_DURATION_DISCHARGE"

    if reached_2p5:
        if abs(c_rate - 1.0) <= 0.12:
            return int(EventCode.DIAG_FULL_CANONICAL), True, "FULL_1C_DISCHARGE"
        return int(EventCode.DIAG_FULL_NONCANONICAL), False, f"FULL_{c_rate:.2f}C_DISCHARGE"
    if reached_3p0:
        return int(EventCode.OP_PARTIAL_VOLTAGE), False, "PARTIAL_3V_CUTOFF"
    return int(EventCode.OP_PARTIAL_DURATION), False, "PARTIAL_DISCHARGE"


def _split_monotonic_subsegments(t_sec: np.ndarray, cur_a: np.ndarray, rest_thr: float = 0.03) -> list[tuple[int, int, str]]:
    """Split a single XJTU cycle into (start_idx, end_idx, regime) contiguous segments.

    Handles XJTU's relative_time_min resets at step transitions (dt < 0) and regime switches
    among {'charge', 'rest', 'discharge'}.
    """
    n = len(t_sec)
    if n < 2:
        return []
    regimes = np.where(cur_a > rest_thr, 1, np.where(cur_a < -rest_thr, -1, 0))
    dt = np.diff(t_sec)
    breaks = np.where((dt < -1e-6) | (regimes[:-1] != regimes[1:]))[0] + 1
    bounds = [0, *breaks.tolist(), n]
    label_map = {1: "charge", 0: "rest", -1: "discharge"}
    out: list[tuple[int, int, str]] = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e - s < 2:
            continue
        reg = label_map[int(regimes[s])]
        out.append((int(s), int(e), reg))
    return out


def parse_xjtu_mat_bytes(
    mat_bytes: bytes,
    batch: str,
    cell_file: str,
    archive_name: str,
    physical_cell_id: str,
    max_cycles: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse one XJTU .mat cell buffer into segment-level events & summary diagnostics."""
    mat = scipy.io.loadmat(io.BytesIO(mat_bytes), struct_as_record=True, squeeze_me=False, variable_names=["data", "summary"])
    del mat_bytes
    data_arr = mat["data"].reshape(-1)
    summary_arr = mat["summary"][0, 0]
    q_dis_summary = np.asarray(summary_arr["discharge_capacity_Ah"], dtype=float).reshape(-1)
    del mat
    gc.collect()

    events: list[dict[str, Any]] = []
    qc_rows: list[dict[str, Any]] = []
    cum_ah_total = 0.0
    cum_ah_dis = 0.0
    cum_rest_hr = 0.0
    cum_elapsed_hr = 0.0
    event_seq = 0

    n_cyc = len(data_arr) if max_cycles is None else min(len(data_arr), max_cycles)
    for cyc_pos in range(n_cyc):
        cyc = data_arr[cyc_pos]
        t_min = np.asarray(cyc["relative_time_min"], dtype=float).reshape(-1)
        t_sec = t_min * 60.0
        v_arr = np.asarray(cyc["voltage_V"], dtype=float).reshape(-1)
        i_arr = np.asarray(cyc["current_A"], dtype=float).reshape(-1)
        temp_arr = np.asarray(cyc["temperature_C"], dtype=float).reshape(-1) if "temperature_C" in cyc.dtype.names else None
        desc_raw = cyc["description"]
        desc = str(desc_raw.flat[0]) if isinstance(desc_raw, np.ndarray) and desc_raw.size else str(desc_raw)
        reported_q = float(q_dis_summary[cyc_pos]) if cyc_pos < len(q_dis_summary) else np.nan

        # Cycle-wide spike detector BEFORE sub-splitting (if terminal cycle corrupts during CV/rest/discharge)
        cyc_vmax = float(np.nanmax(v_arr)) if v_arr.size else np.nan
        cyc_vmin = float(np.nanmin(v_arr)) if v_arr.size else np.nan
        cyc_has_spike = (not np.isfinite(cyc_vmax)) or (not np.isfinite(cyc_vmin)) or cyc_vmax > 4.25 or cyc_vmin < 2.30

        segs = _split_monotonic_subsegments(t_sec, i_arr)
        cyc_rest_s = 0.0
        dis_segs_in_cyc = []
        for s, e, reg in segs:
            ts = t_sec[s:e]
            ia = i_arr[s:e]
            va = v_arr[s:e]
            ta = temp_arr[s:e] if temp_arr is not None else None
            integ = integrate_segment_capacity(ts, ia, polarity=CurrentPolarity.NEGATIVE_DISCHARGE)
            cum_ah_total += integ.q_abs_ah if np.isfinite(integ.q_abs_ah) else 0.0
            cum_elapsed_hr += integ.duration_s / 3600.0
            if reg == "rest":
                cyc_rest_s += integ.duration_s
                cum_rest_hr += integ.duration_s / 3600.0
            elif reg == "discharge":
                dis_segs_in_cyc.append((s, e, ts, ia, va, ta, integ))

        # Primary event records focus on each discharge event (carrying preceding rest dt_rest_hr & cum_ah)
        for s, e, ts, ia, va, ta, integ in dis_segs_in_cyc:
            if not np.isfinite(integ.q_discharge_ah) or integ.q_discharge_ah < 0.005:
                continue
            event_seq += 1
            v_min, v_max, hit_2p5, hit_4p2 = check_voltage_cutoffs(va, lower_cutoff_v=2.5, upper_cutoff_v=4.2, tol_v=0.08)
            if cyc_has_spike:
                v_max = max(v_max, cyc_vmax) if np.isfinite(v_max) and np.isfinite(cyc_vmax) else cyc_vmax
            delta_ah_dis = float(integ.q_discharge_ah)
            cum_ah_dis += delta_ah_dis
            c_local = float(np.mean(np.clip(-ia, 0.0, None)) / Q_NOM_XJTU_AH)
            c_desc = _infer_c_rate_from_desc(desc, float(np.mean(np.clip(-ia, 0.0, None))))
            disc_pct, disc_ok = compare_counter_discrepancy(delta_ah_dis, reported_q, tol_pct=1.0)

            code, is_canon, reason = classify_xjtu_discharge_segment(
                batch=batch,
                description=desc,
                v_min=v_min,
                v_max=v_max,
                c_rate=c_desc if "[test capacity]" in desc.lower() or batch in {"Batch-1", "Batch-2", "Batch-3", "Batch-4"} else c_local,
                duration_s=integ.duration_s,
                q_dis_ah=delta_ah_dis,
                discrepancy_ok=disc_ok,
            )

            feats = extract_causal_segment_features(
                time_s=ts,
                current_a=ia,
                voltage_v=va,
                temp_c=ta,
                q_nom_ah=Q_NOM_XJTU_AH,
                polarity_negative_discharge=True,
                lower_cutoff_v=2.5,
            )

            row: dict[str, Any] = {
                "physical_cell_id": physical_cell_id,
                "source_family": "XJTU",
                "source_batch": batch,
                "archive_filename": archive_name,
                "archive_member_id": cell_file,
                "cycle_index": int(cyc_pos + 1),
                "event_seq_index": int(event_seq),
                "event_code": int(code),
                "original_description": desc,
                "classification_reason": reason,
                "is_canonical_diag": bool(is_canon),
                "is_diagnostic": bool(code in (0, 1)),
                "is_operational": bool(code in (2, 3, 4)),
                "is_quarantined": bool(code == 99),
                "polarity_convention": CurrentPolarity.NEGATIVE_DISCHARGE.value,
                "discharge_c_rate": float(c_desc if code in (0, 1) else c_local),
                "q_integrated_dis_ah": delta_ah_dis,
                "q_reported_summary_ah": reported_q,
                "counter_discrepancy_pct": disc_pct,
                "counter_within_1pct_gate": disc_ok,
                "v_min_v": v_min,
                "v_max_v": v_max,
                "reached_lower_cutoff_2p5v": hit_2p5,
                "duration_s": float(integ.duration_s),
                "rest_before_hr": float(cyc_rest_s / 3600.0),
                "delta_ah_dis_ah": delta_ah_dis,
                "cum_ah_dis_ah": float(cum_ah_dis),
                "cum_ah_total_ah": float(cum_ah_total),
                "cum_rest_hr": float(cum_rest_hr),
                "cum_elapsed_hr": float(cum_elapsed_hr),
                "n_samples": int(integ.n_samples),
                "n_negative_dt": int(integ.n_negative_dt),
                "integration_status": integ.status,
                **feats,
            }
            events.append(row)

            if code in (0, 1) and not disc_ok:
                qc_rows.append(
                    {
                        "physical_cell_id": physical_cell_id,
                        "cycle_index": int(cyc_pos + 1),
                        "event_code": int(code),
                        "q_integrated_dis_ah": delta_ah_dis,
                        "q_reported_summary_ah": reported_q,
                        "discrepancy_pct": disc_pct,
                        "description": desc,
                    }
                )

    return events, qc_rows


def _worker_parse_member(task: tuple[str, str, str, str, str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    zip_path, member, batch, archive_name, phys_id = task
    with zipfile.ZipFile(zip_path) as z:
        raw_bytes = z.read(member)
    return parse_xjtu_mat_bytes(
        mat_bytes=raw_bytes,
        batch=batch,
        cell_file=member,
        archive_name=archive_name,
        physical_cell_id=phys_id,
    )


def ingest_all_xjtu(
    data_root: Path = DEFAULT_EXTERNAL_DATA_ROOT,
    batches: tuple[str, ...] | None = None,
    max_cells: int | None = None,
    workers: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ingest all 55 (or selected) XJTU cells deterministically using parallel workers."""
    xjtu_dir = data_root / "XJTU Dataset"
    tasks: list[tuple[str, str, str, str, str]] = []
    for zp in sorted(xjtu_dir.glob("drive-download-*.zip")):
        with zipfile.ZipFile(zp) as z:
            members = sorted(
                m for m in z.namelist()
                if m.endswith(".mat") and m != "Temperature_Compensation_Data.mat"
            )
            for member in members:
                batch = Path(member).parent.name
                if batches is not None and batch not in batches:
                    continue
                m_num = re.search(r"battery-(\d+)", Path(member).stem, re.I)
                cell_num = m_num.group(1) if m_num else Path(member).stem
                phys_id = f"XJTU:{batch}:battery-{cell_num}"
                tasks.append((str(zp), member, batch, zp.name, phys_id))
                if max_cells is not None and len(tasks) >= max_cells:
                    break
        if max_cells is not None and len(tasks) >= max_cells:
            break

    all_events: list[dict[str, Any]] = []
    all_qc: list[dict[str, Any]] = []
    eff_workers = min(workers, 3, len(tasks))
    if eff_workers > 1:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            futs = [pool.submit(_worker_parse_member, t) for t in tasks]
            for done_idx, fut in enumerate(as_completed(futs), 1):
                evs, qcs = fut.result()
                all_events.extend(evs)
                all_qc.extend(qcs)
                if done_idx % 5 == 0 or done_idx == len(futs):
                    print(f"[XJTU] {done_idx}/{len(futs)} cells parsed ({len(all_events)} events)", flush=True)
    else:
        for idx, t in enumerate(tasks, 1):
            evs, qcs = _worker_parse_member(t)
            all_events.extend(evs)
            all_qc.extend(qcs)
            if idx % 10 == 0 or idx == len(tasks):
                print(f"[XJTU] {idx}/{len(tasks)} cells parsed ({len(all_events)} events)", flush=True)

    ev_df = pd.DataFrame(all_events)
    if not ev_df.empty:
        ev_df = ev_df.sort_values(["physical_cell_id", "cycle_index", "event_seq_index"]).reset_index(drop=True)
    qc_df = pd.DataFrame(all_qc)
    if not qc_df.empty:
        qc_df = qc_df.sort_values(["physical_cell_id", "cycle_index"]).reset_index(drop=True)
    return ev_df, qc_df
