"""CALCE Arbin Excel (.xlsx/.xls) & Cadex (.txt/.csv) raw parser & event segmenter.

Fixes every historical Phase 1 defect verified in Stage 0:
1. Sorts workbooks chronologically via actual Date_Time inside workbooks (falling back to numeric MM/DD/YY),
   never lexicographic M_DD_YY filenames or Test_Time(s) nanoseconds.
2. Enforces verified NEGATIVE_DISCHARGE polarity (Current(A) < 0 -> discharge; > 0 -> charge).
3. Computes per-step delta Discharge_Capacity(Ah) & trapezoidal integral rather than taking raw
   cumulative Arbin workbook totals (which exceeded 14.1-61.7 Ah in v1).
4. Separates CS2_5/6/24/25 Step 5 0.2C (-0.22A) 4.2->2.7V diagnostic checkups (e=1) from
   Steps 6-9 restricted partial windows (e=2).
5. Quarantines A123 non-aging characterization folders, rate-sweep CS2_3/9, and corrupted workbooks.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .capacity_integration import (
    CurrentPolarity,
    check_voltage_cutoffs,
    compare_counter_discrepancy,
    integrate_segment_capacity,
)
from .common import DEFAULT_EXTERNAL_DATA_ROOT
from .event_ontology import EventCode
from .feature_admissibility import extract_causal_segment_features


def _filename_date_key(member_path: str) -> tuple[int, int, int, str]:
    tokens = Path(member_path).stem.split("_")
    for idx in range(len(tokens) - 3, -1, -1):
        a, b, c = tokens[idx], tokens[idx + 1], tokens[idx + 2]
        if a.isdigit() and b.isdigit() and c.isdigit() and len(c) == 2:
            mm, dd, yy = int(a), int(b), int(c)
            if 1 <= mm <= 12 and 1 <= dd <= 31:
                yr = 2000 + yy if yy < 70 else 1900 + yy
                return (yr, mm, dd, member_path)
    return (9999, 12, 31, member_path)


def _read_arbin_channel_sheet(raw_bytes: bytes, ext: str) -> tuple[pd.DataFrame | None, str]:
    bio = io.BytesIO(raw_bytes)
    if ext == ".xlsx":
        try:
            import openpyxl

            wb = openpyxl.load_workbook(bio, read_only=True, data_only=True)
            ch = next((s for s in wb.sheetnames if str(s).lower().startswith("channel")), None)
            if ch is None:
                wb.close()
                return None, ""
            ws = wb[ch]
            rows_iter = ws.iter_rows(values_only=True)
            header = next(rows_iter, None)
            if not header:
                wb.close()
                return None, str(ch)
            cols = [str(c) if c is not None else f"col_{idx}" for idx, c in enumerate(header)]
            data = [r[: len(cols)] for r in rows_iter if r and any(v is not None for v in r)]
            wb.close()
            if not data:
                return None, str(ch)
            return pd.DataFrame(data, columns=cols), str(ch)
        except Exception:
            bio.seek(0)
    with pd.ExcelFile(bio) as book:
        ch = next((s for s in book.sheet_names if str(s).lower().startswith("channel")), None)
        if ch is None:
            return None, ""
        df = pd.read_excel(book, sheet_name=ch)
        return df, str(ch)


def parse_calce_arbin_dataframe(
    df: pd.DataFrame,
    archive_name: str,
    member_path: str,
    channel_sheet: str,
    physical_cell_id: str,
    family: str,
    q_nom_ah: float,
    quarantine_archive: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Segment one Arbin workbook DataFrame cleanly into per-step discharge events."""
    cols = {str(c).strip().lower(): c for c in df.columns}
    req = {"test_time(s)", "current(a)", "voltage(v)", "step_index", "cycle_index"}
    if not req <= set(cols):
        return [], []

    t_s = pd.to_numeric(df[cols["test_time(s)"]], errors="coerce").to_numpy(dtype=float)
    i_a = pd.to_numeric(df[cols["current(a)"]], errors="coerce").to_numpy(dtype=float)
    v_v = pd.to_numeric(df[cols["voltage(v)"]], errors="coerce").to_numpy(dtype=float)
    step = pd.to_numeric(df[cols["step_index"]], errors="coerce").to_numpy(dtype=float)
    cyc = pd.to_numeric(df[cols["cycle_index"]], errors="coerce").to_numpy(dtype=float)
    dc = (
        pd.to_numeric(df[cols["discharge_capacity(ah)"]], errors="coerce").to_numpy(dtype=float)
        if "discharge_capacity(ah)" in cols
        else np.full_like(t_s, np.nan)
    )
    temp_col = next((c for k, c in cols.items() if "temp" in k), None)
    temp_c = pd.to_numeric(df[temp_col], errors="coerce").to_numpy(dtype=float) if temp_col else None
    dt_col = cols.get("date_time")
    dt_min_str = ""
    if dt_col is not None:
        parsed_dt = pd.to_datetime(df[dt_col], errors="coerce")
        if parsed_dt.notna().any():
            dt_min_str = str(parsed_dt.min())

    # Identify contiguous blocks by (Cycle_Index, Step_Index)
    valid = np.isfinite(t_s) & np.isfinite(i_a) & np.isfinite(v_v) & np.isfinite(step) & np.isfinite(cyc)
    if not np.any(valid):
        return [], []

    events: list[dict[str, Any]] = []
    qc_rows: list[dict[str, Any]] = []

    # Group sequentially at run boundaries of (cyc, step) without reordering rows
    change = np.where((cyc[1:] != cyc[:-1]) | (step[1:] != step[:-1]))[0] + 1
    bounds = [0, *change.tolist(), len(cyc)]
    seg_seq = 0
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e - s < 3:
            continue
        ia = i_a[s:e]
        # Must be predominantly discharging (NEGATIVE_DISCHARGE: mean < -0.02 A)
        mean_i = float(np.nanmean(ia))
        if not np.isfinite(mean_i) or mean_i >= -0.02:
            continue

        ts = t_s[s:e]
        va = v_v[s:e]
        ta = temp_c[s:e] if temp_c is not None else None
        dca = dc[s:e]
        cyc_id = int(cyc[s]) if np.isfinite(cyc[s]) else -1
        step_id = int(step[s]) if np.isfinite(step[s]) else -1

        integ = integrate_segment_capacity(ts, ia, polarity=CurrentPolarity.NEGATIVE_DISCHARGE)
        if not np.isfinite(integ.q_discharge_ah) or integ.q_discharge_ah < 0.01:
            continue

        # Compute Arbin step delta Discharge_Capacity (resets cumulative workbook bug!)
        finite_dc = dca[np.isfinite(dca)]
        q_step_counter = float(finite_dc[-1] - finite_dc[0]) if len(finite_dc) >= 2 else np.nan
        disc_pct, disc_ok = compare_counter_discrepancy(integ.q_discharge_ah, q_step_counter, tol_pct=1.0)
        v_min, v_max, hit_2p7, _ = check_voltage_cutoffs(va, lower_cutoff_v=2.7, tol_v=0.05)

        c_local = float(np.mean(np.clip(-ia, 0.0, None)) / q_nom_ah)
        has_spike = (not np.isfinite(v_max)) or (not np.isfinite(v_min)) or v_max > 4.35 or v_min < 1.80

        if quarantine_archive or has_spike:
            code = int(EventCode.UNKNOWN_QUARANTINED)
            reason = f"QUARANTINED_ARCHIVE_{archive_name}" if quarantine_archive else "VOLTAGE_ANOMALY"
            is_canon = False
        elif family == "CS2" and physical_cell_id in {"CALCE:CS2_5", "CALCE:CS2_6", "CALCE:CS2_24", "CALCE:CS2_25"}:
            # Step 5 (-0.22A = 0.2C) full 4.2->2.7V RPT check vs Step 9 restricted window
            if step_id == 5 and hit_2p7 and v_max >= 4.05:
                code = int(EventCode.DIAG_FULL_NONCANONICAL)
                reason = "CALCE_MIXED_STEP5_0.2C_RPT"
                is_canon = False
            else:
                code = int(EventCode.OP_PARTIAL_VOLTAGE)
                reason = f"CALCE_MIXED_STEP{step_id}_PARTIAL_WINDOW"
                is_canon = False
        elif hit_2p7 and integ.q_discharge_ah <= 1.35 * q_nom_ah:
            # Standard CS2/CX2 0.5C (-0.55A / -0.675A) full 2.7V discharge
            if abs(c_local - 0.5) <= 0.12:
                code = int(EventCode.DIAG_FULL_CANONICAL)
                reason = "CALCE_FULL_0.5C_TO_2.7V_CANONICAL"
                is_canon = True
            else:
                code = int(EventCode.DIAG_FULL_NONCANONICAL)
                reason = f"CALCE_FULL_{c_local:.2f}C_TO_2.7V"
                is_canon = False
        else:
            code = int(EventCode.OP_PARTIAL_VOLTAGE)
            reason = "CALCE_INCOMPLETE_CUTOFF"
            is_canon = False

        seg_seq += 1
        feats = extract_causal_segment_features(
            time_s=ts,
            current_a=ia,
            voltage_v=va,
            temp_c=ta,
            q_nom_ah=q_nom_ah,
            v_win_hi=3.90,
            v_win_lo=3.70,
            polarity_negative_discharge=True,
            lower_cutoff_v=2.7,
        )
        events.append(
            {
                "physical_cell_id": physical_cell_id,
                "source_family": "CALCE",
                "source_batch": family,
                "archive_filename": archive_name,
                "archive_member_id": member_path,
                "tester_channel_sheet": channel_sheet,
                "workbook_date_str": dt_min_str,
                "cycle_index": cyc_id,
                "step_index": step_id,
                "event_seq_index": seg_seq,
                "event_code": code,
                "original_description": f"Step_{step_id}_Sheet_{channel_sheet}",
                "classification_reason": reason,
                "is_canonical_diag": bool(is_canon),
                "is_diagnostic": bool(code in (0, 1)),
                "is_operational": bool(code in (2, 3, 4)),
                "is_quarantined": bool(code == 99),
                "polarity_convention": CurrentPolarity.NEGATIVE_DISCHARGE.value,
                "discharge_c_rate": c_local,
                "q_integrated_dis_ah": float(integ.q_discharge_ah),
                "q_reported_summary_ah": q_step_counter,
                "counter_discrepancy_pct": disc_pct,
                "counter_within_1pct_gate": disc_ok,
                "v_min_v": v_min,
                "v_max_v": v_max,
                "reached_lower_cutoff_2p7v": hit_2p7,
                "duration_s": float(integ.duration_s),
                "delta_ah_dis_ah": float(integ.q_discharge_ah),
                "n_samples": int(integ.n_samples),
                "n_negative_dt": int(integ.n_negative_dt),
                "integration_status": integ.status,
                **feats,
            }
        )
        if code in (0, 1) and not disc_ok:
            qc_rows.append(
                {
                    "physical_cell_id": physical_cell_id,
                    "archive_member_id": member_path,
                    "cycle_index": cyc_id,
                    "step_index": step_id,
                    "q_integrated_dis_ah": float(integ.q_discharge_ah),
                    "q_step_counter_ah": q_step_counter,
                    "discrepancy_pct": disc_pct,
                }
            )
    return events, qc_rows


def _parse_calce_archive(task: tuple[str, str, bool]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    zip_path_str, stem, quarantine_flag = task
    zp = Path(zip_path_str)
    family = "CS2" if stem.startswith("CS2_") else ("CX2" if stem.startswith("CX2_") else "A123")
    q_nom = 1.35 if family == "CX2" else 1.10
    phys_id = f"CALCE:{stem}"

    all_evs: list[dict[str, Any]] = []
    all_qc: list[dict[str, Any]] = []
    cum_dis = 0.0
    global_seq = 0

    with zipfile.ZipFile(zp) as z:
        members = [
            n
            for n in z.namelist()
            if n.lower().endswith((".xlsx", ".xls")) and not Path(n).name.startswith("~$")
        ]
        members_sorted = sorted(members, key=_filename_date_key)
        workbook_records: list[tuple[str, str, int, list[dict[str, Any]], list[dict[str, Any]]]] = []
        for idx, mem in enumerate(members_sorted):
            raw = z.read(mem)
            ext = Path(mem).suffix.lower()
            try:
                df, ch_sheet = _read_arbin_channel_sheet(raw, ext)
            except Exception:
                continue
            if df is None or df.empty:
                continue
            evs, qcs = parse_calce_arbin_dataframe(
                df=df,
                archive_name=zp.name,
                member_path=mem,
                channel_sheet=ch_sheet,
                physical_cell_id=phys_id,
                family=family,
                q_nom_ah=q_nom,
                quarantine_archive=quarantine_flag,
            )
            dt_key = evs[0]["workbook_date_str"] if (evs and evs[0]["workbook_date_str"]) else "9999-12-31"
            workbook_records.append((dt_key, mem, idx, evs, qcs))

        # Re-sort strictly by actual workbook Date_Time when present, with validated MM/DD/YY tie-break
        workbook_records.sort(key=lambda item: (item[0] if item[0] != "9999-12-31" else f"z_{item[2]:05d}"))
        for order_idx, (_, _, _, evs, qcs) in enumerate(workbook_records):
            for r in evs:
                global_seq += 1
                cum_dis += r["delta_ah_dis_ah"]
                r["workbook_order_index"] = order_idx
                r["event_seq_index"] = global_seq
                r["cum_ah_dis_ah"] = float(cum_dis)
                r["cum_ah_total_ah"] = float(cum_dis * 2.0)
            all_evs.extend(evs)
            all_qc.extend(qcs)
    return all_evs, all_qc


def ingest_calce_arbin_archives(
    data_root: Path = DEFAULT_EXTERNAL_DATA_ROOT,
    include_archives: tuple[str, ...] | None = None,
    workers: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ingest CALCE CS2/CX2 Arbin archives cleanly (quarantining A123/CS2_3/9/CX2_3/8)."""
    calce_dir = data_root / "University of maryland"
    quarantined_stems = {"CS2_3", "CS2_9", "CX2_3", "CX2_8"}
    tasks: list[tuple[str, str, bool]] = []
    for zp in sorted(calce_dir.glob("*.zip")):
        stem = zp.stem
        if not stem.startswith(("CS2_", "CX2_")):
            continue
        if stem in {"CS2_21", "CS2_8", "CX2_31", "CX2_4"}:
            continue # Cadex TXT archives handled separately / non-Arbin
        if include_archives is not None and stem not in include_archives:
            continue
        tasks.append((str(zp), stem, stem in quarantined_stems))

    all_evs: list[dict[str, Any]] = []
    all_qc: list[dict[str, Any]] = []
    eff_workers = min(workers, 4, len(tasks))
    if eff_workers > 1:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            futs = [pool.submit(_parse_calce_archive, t) for t in tasks]
            for done_idx, fut in enumerate(as_completed(futs), 1):
                evs, qcs = fut.result()
                all_evs.extend(evs)
                all_qc.extend(qcs)
                if done_idx % 5 == 0 or done_idx == len(futs):
                    print(f"[CALCE] {done_idx}/{len(futs)} archives parsed ({len(all_evs)} events)", flush=True)
    else:
        for idx, t in enumerate(tasks, 1):
            evs, qcs = _parse_calce_archive(t)
            all_evs.extend(evs)
            all_qc.extend(qcs)
            if idx % 5 == 0 or idx == len(tasks):
                print(f"[CALCE] {idx}/{len(tasks)} archives parsed ({len(all_evs)} events)", flush=True)

    ev_df = pd.DataFrame(all_evs)
    if not ev_df.empty:
        ev_df = ev_df.sort_values(["physical_cell_id", "event_seq_index"]).reset_index(drop=True)
    qc_df = pd.DataFrame(all_qc)
    return ev_df, qc_df
