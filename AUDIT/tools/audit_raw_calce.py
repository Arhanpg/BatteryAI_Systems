#!/usr/bin/env python3
"""
Phase 2 Raw CALCE Dataset Forensic Audit (Fast Streaming Reader)
Inspects all 91 ZIP archives in D:/Battery datasett/University of maryland/:
- Inventories every member in all 91 ZIPs (CALCE_FILE_INVENTORY.csv)
- Streams every Excel workbook inside all 43 CS2/CX2/A123 archives via openpyxl read_only / xlrd
- Samples non-cycling archives (Capacity, Impedance, PLN, SOC, SP1, SP2, SP3)
- Writes CALCE_*.csv and AUDIT/tools/calce_other_subfamilies_sample.json.
"""
from __future__ import annotations
import json, shutil, tempfile, zipfile
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd
import xlrd

CORPUS_ROOT = Path(r"D:\Battery datasett")
CALCE_DIR = CORPUS_ROOT / "University of maryland"
REPO_ROOT = CORPUS_ROOT / "EV_ACCELERATOR_PROJECT"
PARTS_DIR = REPO_ROOT / "outputs" / "phase1" / "parts" / "CALCE"
OUT_DATA = REPO_ROOT / "AUDIT" / "data"
OUT_TOOLS = REPO_ROOT / "AUDIT" / "tools"


def subfamily_of(name: str) -> str:
    for prefix in ("CS2_", "CX2_", "A123_", "Capacity", "Impedance", "PLN", "SOC", "SP1_", "SP2_", "SP3_"):
        if name.startswith(prefix):
            return prefix.rstrip("_")
    return "OTHER"


def to_float(x):
    if x is None or isinstance(x, bool):
        return np.nan
    try:
        return float(x)
    except (ValueError, TypeError):
        return np.nan


def parse_excel_stream(local: Path):
    ext = local.suffix.lower()
    if ext == ".xlsx":
        wb = openpyxl.load_workbook(local, read_only=True, data_only=True)
        try:
            sheets = [str(s) for s in wb.sheetnames]
            ch = next((s for s in sheets if s.lower().startswith("channel")), None)
            target = ch if ch is not None else (sheets[0] if sheets else None)
            if target is None:
                return {"status": "NO_SHEETS", "sheets": ";".join(sheets)}
            ws = wb[target]
            it = ws.iter_rows(values_only=True)
            header = next(it, None)
            if header is None:
                return {"status": "EMPTY_SHEET", "sheets": ";".join(sheets), "selected_sheet": target}
            cols_raw = [str(c) if c is not None else "" for c in header]
            cols = {c.strip().lower(): idx for idx, c in enumerate(cols_raw) if c}

            idx_dt = cols.get("date_time")
            idx_cyc = cols.get("cycle_index")
            idx_v = cols.get("voltage(v)")
            idx_i = cols.get("current(a)")
            idx_qd = cols.get("discharge_capacity(ah)")
            idx_ir = cols.get("internal_resistance(ohm)")
            idx_t = next((cols[k] for k in cols if "temp" in k), None)
            idx_tt = cols.get("test_time(s)")
            idx_step = cols.get("step_index")

            nrows = 0
            first_dt = ""
            last_dt = ""
            cyc_q = {}
            v_min, v_max = np.inf, -np.inf
            i_min, i_max = np.inf, -np.inf
            t_min, t_max = np.inf, -np.inf
            irs = []
            steps = set()
            tt_prev = None
            dts = []

            for row in it:
                nrows += 1
                if idx_dt is not None and idx_dt < len(row) and row[idx_dt] is not None:
                    s_dt = str(row[idx_dt])
                    if not first_dt:
                        first_dt = s_dt
                    last_dt = s_dt
                if idx_cyc is not None and idx_cyc < len(row):
                    c = to_float(row[idx_cyc])
                    if np.isfinite(c):
                        ci = int(c)
                        q = to_float(row[idx_qd]) if (idx_qd is not None and idx_qd < len(row)) else np.nan
                        if np.isfinite(q):
                            if ci not in cyc_q:
                                cyc_q[ci] = [q, q]
                            else:
                                if q < cyc_q[ci][0]: cyc_q[ci][0] = q
                                if q > cyc_q[ci][1]: cyc_q[ci][1] = q
                        elif ci not in cyc_q:
                            cyc_q[ci] = [np.nan, np.nan]
                if idx_v is not None and idx_v < len(row):
                    vv = to_float(row[idx_v])
                    if np.isfinite(vv):
                        if vv < v_min: v_min = vv
                        if vv > v_max: v_max = vv
                if idx_i is not None and idx_i < len(row):
                    ii = to_float(row[idx_i])
                    if np.isfinite(ii):
                        if ii < i_min: i_min = ii
                        if ii > i_max: i_max = ii
                if idx_t is not None and idx_t < len(row):
                    tv = to_float(row[idx_t])
                    if np.isfinite(tv):
                        if tv < t_min: t_min = tv
                        if tv > t_max: t_max = tv
                if idx_ir is not None and idx_ir < len(row) and (nrows % 50 == 1):
                    irv = to_float(row[idx_ir])
                    if np.isfinite(irv): irs.append(irv)
                if idx_step is not None and idx_step < len(row) and len(steps) < 30:
                    sv = to_float(row[idx_step])
                    if np.isfinite(sv): steps.add(int(sv))
                if idx_tt is not None and idx_tt < len(row) and nrows <= 5000:
                    ttv = to_float(row[idx_tt])
                    if np.isfinite(ttv):
                        if tt_prev is not None and ttv > tt_prev:
                            dts.append(ttv - tt_prev)
                        tt_prev = ttv
        finally:
            wb.close()
    else:
        book = xlrd.open_workbook(local)
        sheets = [str(s) for s in book.sheet_names()]
        ch = next((s for s in sheets if s.lower().startswith("channel")), None)
        target = ch if ch is not None else (sheets[0] if sheets else None)
        if target is None:
            return {"status": "NO_SHEETS", "sheets": ";".join(sheets)}
        sh = book.sheet_by_name(target)
        if sh.nrows == 0:
            return {"status": "EMPTY_SHEET", "sheets": ";".join(sheets), "selected_sheet": target}
        cols_raw = [str(sh.cell_value(0, c)) for c in range(sh.ncols)]
        cols = {c.strip().lower(): idx for idx, c in enumerate(cols_raw) if c}
        idx_dt = cols.get("date_time"); idx_cyc = cols.get("cycle_index"); idx_v = cols.get("voltage(v)")
        idx_i = cols.get("current(a)"); idx_qd = cols.get("discharge_capacity(ah)")
        idx_ir = cols.get("internal_resistance(ohm)"); idx_t = next((cols[k] for k in cols if "temp" in k), None)
        idx_tt = cols.get("test_time(s)"); idx_step = cols.get("step_index")
        nrows = sh.nrows - 1
        first_dt = str(sh.cell_value(1, idx_dt)) if (idx_dt is not None and sh.nrows > 1) else ""
        last_dt = str(sh.cell_value(sh.nrows - 1, idx_dt)) if (idx_dt is not None and sh.nrows > 1) else ""
        cyc_q = {}
        v_min, v_max = np.inf, -np.inf; i_min, i_max = np.inf, -np.inf; t_min, t_max = np.inf, -np.inf
        irs, steps, dts = [], set(), []
        tt_prev = None
        for r in range(1, sh.nrows):
            if idx_cyc is not None:
                c = to_float(sh.cell_value(r, idx_cyc))
                if np.isfinite(c):
                    ci = int(c)
                    q = to_float(sh.cell_value(r, idx_qd)) if idx_qd is not None else np.nan
                    if np.isfinite(q):
                        if ci not in cyc_q: cyc_q[ci] = [q, q]
                        else:
                            if q < cyc_q[ci][0]: cyc_q[ci][0] = q
                            if q > cyc_q[ci][1]: cyc_q[ci][1] = q
                    elif ci not in cyc_q:
                        cyc_q[ci] = [np.nan, np.nan]
            if idx_v is not None:
                vv = to_float(sh.cell_value(r, idx_v))
                if np.isfinite(vv): v_min = min(v_min, vv); v_max = max(v_max, vv)
            if idx_i is not None:
                ii = to_float(sh.cell_value(r, idx_i))
                if np.isfinite(ii): i_min = min(i_min, ii); i_max = max(i_max, ii)
            if idx_t is not None:
                tv = to_float(sh.cell_value(r, idx_t))
                if np.isfinite(tv): t_min = min(t_min, tv); t_max = max(t_max, tv)
            if idx_ir is not None and (r % 50 == 1):
                irv = to_float(sh.cell_value(r, idx_ir))
                if np.isfinite(irv): irs.append(irv)
            if idx_step is not None and len(steps) < 30:
                sv = to_float(sh.cell_value(r, idx_step))
                if np.isfinite(sv): steps.add(int(sv))
            if idx_tt is not None and r <= 5000:
                ttv = to_float(sh.cell_value(r, idx_tt))
                if np.isfinite(ttv):
                    if tt_prev is not None and ttv > tt_prev: dts.append(ttv - tt_prev)
                    tt_prev = ttv

    caps = [hi - lo for lo, hi in cyc_q.values() if np.isfinite(lo) and np.isfinite(hi)]
    p1_valid = sum(1 for cval in caps if cval >= 0.02)
    return {
        "status": "OK" if ch is not None else "NO_CHANNEL_SHEET",
        "sheets": ";".join(sheets),
        "selected_sheet": target,
        "rows": nrows,
        "columns": ";".join(cols_raw),
        "dt_min": first_dt,
        "dt_max": last_dt,
        "cycles": len(cyc_q),
        "cycle_min": min(cyc_q) if cyc_q else np.nan,
        "cycle_max": max(cyc_q) if cyc_q else np.nan,
        "p1_valid_cycles_ge_002": p1_valid,
        "cyc_cap_min": float(min(caps)) if caps else np.nan,
        "cyc_cap_max": float(max(caps)) if caps else np.nan,
        "v_min": float(v_min) if np.isfinite(v_min) else np.nan,
        "v_max": float(v_max) if np.isfinite(v_max) else np.nan,
        "i_min": float(i_min) if np.isfinite(i_min) else np.nan,
        "i_max": float(i_max) if np.isfinite(i_max) else np.nan,
        "temp_col": str(cols_raw[idx_t]) if idx_t is not None else "",
        "temp_min": float(t_min) if np.isfinite(t_min) else np.nan,
        "temp_max": float(t_max) if np.isfinite(t_max) else np.nan,
        "ir_median": float(np.median(irs)) if irs else np.nan,
        "dt_median_s": float(np.median(dts)) if dts else np.nan,
        "step_indices": ";".join(str(s) for s in sorted(steps)),
    }


def main():
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_TOOLS.mkdir(parents=True, exist_ok=True)

    inv_rows, workbook_rows = [], []
    other_archive_samples = {}
    tmp = Path(tempfile.mkdtemp(prefix="audit_calce_fast_"))

    try:
        for zp in sorted(CALCE_DIR.glob("*.zip")):
            subfam = subfamily_of(zp.name)
            with zipfile.ZipFile(zp) as z:
                infos = [m for m in z.infolist() if not m.is_dir()]
                for m in infos:
                    inv_rows.append({
                        "archive": zp.name, "subfamily": subfam, "archive_bytes": zp.stat().st_size,
                        "member_path": m.filename, "extension": Path(m.filename).suffix.lower() or "<no_ext>",
                        "compressed_bytes": m.compress_size, "uncompressed_bytes": m.file_size,
                    })
                if subfam in ("CS2", "CX2", "A123"):
                    for m in infos:
                        ext = Path(m.filename).suffix.lower()
                        if ext not in (".xlsx", ".xls", ".txt", ".csv"):
                            continue
                        if ext in (".txt", ".csv"):
                            with z.open(m.filename) as f:
                                head = f.read(1000).decode("utf-8", errors="replace").splitlines()[:3]
                            workbook_rows.append({
                                "archive": zp.name, "subfamily": subfam, "member": m.filename, "ext": ext,
                                "status": "TEXT_OR_CSV_MEMBER", "columns": " | ".join(head[:2]),
                            })
                            continue
                        local = tmp / f"{zp.stem}_{Path(m.filename).name}"
                        with z.open(m.filename) as src, open(local, "wb") as dst:
                            shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
                        try:
                            res = parse_excel_stream(local)
                            workbook_rows.append({"archive": zp.name, "subfamily": subfam, "member": m.filename, "ext": ext, **res})
                        except Exception as exc:
                            workbook_rows.append({"archive": zp.name, "subfamily": subfam, "member": m.filename, "ext": ext, "status": f"ERROR:{type(exc).__name__}", "columns": str(exc)[:300]})
                        finally:
                            local.unlink(missing_ok=True)
                else:
                    if subfam not in other_archive_samples:
                        sample_m = next((m for m in infos if Path(m.filename).suffix.lower() in (".xlsx", ".xls", ".txt", ".csv")), None)
                        if sample_m:
                            s_info = {"archive": zp.name, "member": sample_m.filename, "ext": Path(sample_m.filename).suffix.lower()}
                            if s_info["ext"] in (".txt", ".csv"):
                                with z.open(sample_m.filename) as f:
                                    s_info["head"] = f.read(1000).decode("utf-8", errors="replace").splitlines()[:6]
                            else:
                                local = tmp / f"sample_{zp.stem}_{Path(sample_m.filename).name}"
                                with z.open(sample_m.filename) as src, open(local, "wb") as dst:
                                    shutil.copyfileobj(src, dst, 1024 * 1024)
                                try:
                                    with pd.ExcelFile(local) as xls:
                                        s_info["sheets"] = [str(s) for s in xls.sheet_names]
                                        df0 = pd.read_excel(xls, sheet_name=xls.sheet_names[0], nrows=5)
                                        s_info["columns"] = [str(c) for c in df0.columns]
                                except Exception as exc:
                                    s_info["error"] = f"{type(exc).__name__}: {exc}"
                                finally:
                                    local.unlink(missing_ok=True)
                            other_archive_samples[subfam] = s_info
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    inv_df = pd.DataFrame(inv_rows)
    wb_df = pd.DataFrame(workbook_rows)
    inv_df.to_csv(OUT_DATA / "CALCE_FILE_INVENTORY.csv", index=False)
    wb_df.to_csv(OUT_DATA / "CALCE_WORKBOOK_INSPECTION.csv", index=False)
    (OUT_TOOLS / "calce_other_subfamilies_sample.json").write_text(json.dumps(other_archive_samples, indent=2), encoding="utf-8")

    cell_rows, proto_rows, flag_rows, chan_rows, prov_rows = [], [], [], [], []
    for archive_name, g in wb_df.groupby("archive", sort=True):
        stem = archive_name[:-4]
        cid = f"CALCE:{stem}"
        subfam = g.subfamily.iloc[0]
        ok = g[g.status == "OK"]
        part_path = PARTS_DIR / f"{stem}.parquet"
        part_rows = len(pd.read_parquet(part_path, columns=["cycle_index"])) if part_path.exists() else 0
        p1_cycles = int(pd.to_numeric(ok.p1_valid_cycles_ge_002, errors="coerce").fillna(0).sum()) if len(ok) else 0
        raw_cycles = int(pd.to_numeric(ok.cycles, errors="coerce").fillna(0).sum()) if len(ok) else 0
        statuses = g.status.value_counts().to_dict()

        cell_rows.append({
            "cell_id": cid, "archive": archive_name, "subfamily": subfam,
            "total_excel_csv_members": int(len(g)), "ok_channel_workbooks": int(len(ok)),
            "error_or_skipped_members": int(len(g) - len(ok)), "status_breakdown": json.dumps(statuses),
            "raw_total_observations": int(pd.to_numeric(ok.rows, errors="coerce").sum()) if len(ok) else 0,
            "raw_recognized_cycles": raw_cycles, "p1_valid_cycles_ge_002": p1_cycles, "part_parquet_rows": part_rows,
            "dt_start": str(ok.dt_min[ok.dt_min != ""].iloc[0]) if len(ok) and (ok.dt_min != "").any() else "",
            "dt_end": str(ok.dt_max[ok.dt_max != ""].iloc[-1]) if len(ok) and (ok.dt_max != "").any() else "",
            "cyc_cap_min_ah": float(ok.cyc_cap_min.min()) if len(ok) and ok.cyc_cap_min.notna().any() else np.nan,
            "cyc_cap_max_ah": float(ok.cyc_cap_max.max()) if len(ok) and ok.cyc_cap_max.notna().any() else np.nan,
            "v_min": float(ok.v_min.min()) if len(ok) and ok.v_min.notna().any() else np.nan,
            "v_max": float(ok.v_max.max()) if len(ok) and ok.v_max.notna().any() else np.nan,
            "i_min": float(ok.i_min.min()) if len(ok) and ok.i_min.notna().any() else np.nan,
            "i_max": float(ok.i_max.max()) if len(ok) and ok.i_max.notna().any() else np.nan,
            "temp_min_c": float(ok.temp_min.min()) if len(ok) and ok.temp_min.notna().any() else np.nan,
            "temp_max_c": float(ok.temp_max.max()) if len(ok) and ok.temp_max.notna().any() else np.nan,
            "ir_median_ohm": float(ok.ir_median.median()) if len(ok) and ok.ir_median.notna().any() else np.nan,
            "dt_median_s": float(ok.dt_median_s.median()) if len(ok) and ok.dt_median_s.notna().any() else np.nan,
        })
        if subfam == "A123":
            pclass = "A123_DYNAMIC_DRIVE_CYCLE" if "DST-US06-FUDS" in stem else "A123_LOW_RATE_OCV_CHAR"
            inc = "INCLUDED_MODEL_READY_NEEDS_ROLE_REVIEW"; lbasis = "relative_baseline"; conf = "MEDIUM_TEST_CONDITION_FOLDER_NOT_UNIQUE_CELL"
        elif cid in ("CALCE:CS2_3", "CALCE:CS2_9", "CALCE:CX2_3", "CALCE:CX2_8"):
            pclass = f"{subfam}_EXCLUDED_COUNTER_CORRUPTION"; inc = "EXCLUDED_CALCE_MANUAL_HOLDOUT"; lbasis = "excluded"; conf = "HIGH_CELL_ARCHIVE"
        elif part_rows == 0:
            pclass = f"{subfam}_ZERO_EXTRACTED_CYCLES"; inc = "EXCLUDED_ZERO_CYCLES"; lbasis = "none"; conf = "LOW_UNREADABLE_OR_NO_CHANNEL_SHEET"
        else:
            pclass = f"{subfam}_CYCLING_OR_PARTIAL_WINDOW"; inc = "INCLUDED_MODEL_READY"; lbasis = "nominal_capacity (1.10 CS2 / 1.35 CX2)"; conf = "HIGH_CELL_ARCHIVE"
        proto_rows.append({"cell_id": cid, "subfamily": subfam, "protocol_classification": pclass, "inclusion_status": inc, "label_basis": lbasis, "confidence_in_physical_identity": conf})
        chan_rows.append({"cell_id": cid, "subfamily": subfam, "has_voltage": bool(len(ok) and ok.v_min.notna().any()), "has_current": bool(len(ok) and ok.i_min.notna().any()), "has_temperature": bool(len(ok) and ok.temp_min.notna().any()), "has_ir": bool(len(ok) and ok.ir_median.notna().any())})
        prov_rows.append({"cell_id": cid, "archive": archive_name, "ok_workbooks": int(len(ok)), "part_parquet_exists": part_path.exists(), "part_rows": part_rows})
        flags = []
        if part_rows == 0: flags.append("ZERO_EXTRACTED_CYCLES")
        if cid in ("CALCE:CS2_3", "CALCE:CS2_9", "CALCE:CX2_3", "CALCE:CX2_8"): flags.append("CALCE_MANUAL_HOLDOUT")
        if subfam == "A123": flags.append("A123_CHARACTERIZATION_OR_DRIVE_CYCLE")
        if len(ok) and ok.cyc_cap_max.max() > 2.0: flags.append("HIGH_CYCLE_CAPACITY_GT_2AH")
        if len(ok) < len(g): flags.append("HAS_UNREADABLE_OR_NON_CHANNEL_MEMBERS")
        if flags: flag_rows.append({"cell_id": cid, "subfamily": subfam, "flags": ";".join(flags), "p1_cycles": p1_cycles, "part_rows": part_rows})

    pd.DataFrame(cell_rows).to_csv(OUT_DATA / "CALCE_CELL_LEVEL_STATISTICS.csv", index=False)
    pd.DataFrame(proto_rows).to_csv(OUT_DATA / "CALCE_PROTOCOL_AUDIT.csv", index=False)
    pd.DataFrame(flag_rows).to_csv(OUT_DATA / "CALCE_QUALITY_FLAGS.csv", index=False)
    pd.DataFrame(chan_rows).to_csv(OUT_DATA / "CALCE_CHANNEL_AVAILABILITY.csv", index=False)
    pd.DataFrame(prov_rows).to_csv(OUT_DATA / "CALCE_PROVENANCE_MANIFEST.csv", index=False)
    print(f"CALCE total inventory members (all 91 zips): {len(inv_df)}; inspected {len(wb_df)} members across {len(cell_rows)} CS2/CX2/A123 archives")


if __name__ == "__main__":
    main()
