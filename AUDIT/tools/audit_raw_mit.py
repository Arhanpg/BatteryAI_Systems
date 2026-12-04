#!/usr/bin/env python3
"""
Phase 3 Raw MIT/Stanford Forensic Audit
Inspects:
1. All files in D:\Battery datasett\MIT Standford\ (archives + PDFs)
2. The surviving Severson MAT v7.3 file in EV_ACCELERATOR_PROJECT\work\
3. All 141 per-cell Parquet parts in outputs\phase1\parts\MIT\
Outputs CSVs and summary JSON under AUDIT/data/ and AUDIT/tools/.
"""
from __future__ import annotations
import csv, json, os, shutil, zipfile
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

CORPUS_ROOT = Path(r"D:\Battery datasett")
MIT_DIR = CORPUS_ROOT / "MIT Standford"
REPO_ROOT = CORPUS_ROOT / "EV_ACCELERATOR_PROJECT"
WORK_MAT = REPO_ROOT / "work" / "080e9bc874f10386_2018-02-20_batchdata_updated_struct_errorcorrect.mat"
PARTS_DIR = REPO_ROOT / "outputs" / "phase1" / "parts" / "MIT"
INV_CSV = REPO_ROOT / "outputs" / "phase1" / "inventory.csv"
OUT_DATA = REPO_ROOT / "AUDIT" / "data"
OUT_TOOLS = REPO_ROOT / "AUDIT" / "tools"


def is_ref_dtype(dtype) -> bool:
    return h5py.check_dtype(ref=dtype) is not None


def deref(f: h5py.File, obj) -> np.ndarray:
    a = np.asarray(obj[()] if isinstance(obj, h5py.Dataset) else obj)
    if is_ref_dtype(a.dtype):
        vals = [deref(f, f[r]) for r in a.reshape(-1) if r]
        if len(vals) == 1:
            return vals[0]
        return np.asarray(vals, dtype=object)
    return np.asarray(a).squeeze()


def decode_h5_str(f: h5py.File, obj) -> str:
    try:
        arr = deref(f, obj)
        if arr.dtype.kind in ("U", "S"):
            return str(arr)
        flat = np.asarray(arr).reshape(-1)
        return "".join(chr(int(c)) for c in flat if int(c) > 0)
    except Exception:
        return ""


def inspect_mit_disk_inventory():
    rows = []
    for p in sorted(MIT_DIR.iterdir()):
        if not p.is_file():
            continue
        info = {
            "source_location": str(p.relative_to(CORPUS_ROOT)).replace("\\", "/"),
            "filename": p.name,
            "extension": p.suffix.lower(),
            "size_bytes": p.stat().st_size,
            "archive_readable": "",
            "member_count": "",
            "notes": "",
        }
        if p.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(p) as z:
                    ms = [m for m in z.infolist() if not m.is_dir()]
                    info["archive_readable"] = True
                    info["member_count"] = len(ms)
                    info["notes"] = f"Sample: {[m.filename for m in ms[:5]]}"
            except Exception as e:
                info["archive_readable"] = False
                info["notes"] = str(e)
        elif p.suffix.lower() == ".pdf":
            info["notes"] = "PDF documentation/paper in MIT Standford folder"
        rows.append(info)

    # Record missing archive.zip explicitly from Phase 1 inventory.csv
    if INV_CSV.exists():
        inv = pd.read_csv(INV_CSV)
        arch_rows = inv[(inv.source == "MIT") & (inv.archive == r"MIT Standford\archive.zip")]
        for _, r in arch_rows.iterrows():
            rows.append({
                "source_location": "MIT Standford/archive.zip (MISSING ON DISK)",
                "filename": r["member"],
                "extension": r["extension"],
                "size_bytes": int(r["member_bytes"]) if pd.notna(r["member_bytes"]) else "",
                "archive_readable": "MISSING_ARCHIVE",
                "member_count": "",
                "notes": "Recorded in outputs/phase1/inventory.csv; archive.zip no longer present on disk",
            })

    if WORK_MAT.exists():
        rows.append({
            "source_location": str(WORK_MAT.relative_to(CORPUS_ROOT)).replace("\\", "/"),
            "filename": WORK_MAT.name,
            "extension": ".mat",
            "size_bytes": WORK_MAT.stat().st_size,
            "archive_readable": "HDF5_MAT_V73_LEFTOVER_IN_WORK",
            "member_count": 1,
            "notes": "Leftover extracted member from archive.zip in EV_ACCELERATOR_PROJECT/work/",
        })
    return rows


def inspect_work_mat():
    if not WORK_MAT.exists():
        return {"exists": False}
    info = {"exists": True, "path": str(WORK_MAT), "cells": [], "shape_checks": []}
    try:
        f = h5py.File(WORK_MAT, "r")
    except OSError as exc:
        info["readable"] = False
        info["error"] = f"{type(exc).__name__}: {exc}"
        info["actual_size_bytes"] = WORK_MAT.stat().st_size
        return info
    with f:
        info["top_keys"] = list(f.keys())
        b = f["batch"]
        info["batch_keys"] = list(b.keys())
        summary_refs = np.asarray(b["summary"]).reshape(-1)
        cycle_refs = np.asarray(b["cycles"]).reshape(-1)
        policy_refs = np.asarray(b["policy"]).reshape(-1) if "policy" in b else None
        cycle_life_refs = np.asarray(b["cycle_life"]).reshape(-1) if "cycle_life" in b else None
        barcode_refs = np.asarray(b["barcode"]).reshape(-1) if "barcode" in b else None
        chan_refs = np.asarray(b["channel_id"]).reshape(-1) if "channel_id" in b else None

        info["n_summary"] = int(summary_refs.size)
        info["n_cycles"] = int(cycle_refs.size)

        for idx, ref in enumerate(summary_refs):
            s = f[ref]
            c = f[cycle_refs[idx]]
            s_keys = sorted(s.keys())
            c_keys = sorted(c.keys())
            q_arr = np.asarray(deref(f, s["QDischarge"]), dtype=float).reshape(-1)
            qc_arr = np.asarray(deref(f, s["QCharge"]), dtype=float).reshape(-1) if "QCharge" in s else np.array([])
            cyc_arr = np.asarray(deref(f, s["cycle"]), dtype=float).reshape(-1)
            ir_arr = np.asarray(deref(f, s["IR"]), dtype=float).reshape(-1) if "IR" in s else np.array([])
            tavg_arr = np.asarray(deref(f, s["Tavg"]), dtype=float).reshape(-1) if "Tavg" in s else np.array([])

            policy_str = decode_h5_str(f, f[policy_refs[idx]]) if policy_refs is not None and idx < policy_refs.size else ""
            barcode_str = decode_h5_str(f, f[barcode_refs[idx]]) if barcode_refs is not None and idx < barcode_refs.size else ""
            chan_str = decode_h5_str(f, f[chan_refs[idx]]) if chan_refs is not None and idx < chan_refs.size else ""
            try:
                cl = float(np.asarray(deref(f, f[cycle_life_refs[idx]])).reshape(-1)[0]) if cycle_life_refs is not None else np.nan
            except Exception:
                cl = np.nan

            # Sample cycle 10 (or 1) V vs Qdlin lengths to verify Phase 1 misalignment
            v_refs = np.asarray(c["V"]).reshape(-1) if "V" in c else np.array([])
            qd_refs = np.asarray(c["Qdlin"]).reshape(-1) if "Qdlin" in c else np.array([])
            sample_j = min(10, v_refs.size - 1) if v_refs.size > 0 else -1
            v_len = int(np.asarray(deref(f, f[v_refs[sample_j]])).size) if sample_j >= 0 else 0
            qd_len = int(np.asarray(deref(f, f[qd_refs[sample_j]])).size) if sample_j >= 0 and sample_j < qd_refs.size else 0
            v_sample = np.asarray(deref(f, f[v_refs[sample_j]]), dtype=float).reshape(-1) if v_len > 0 else np.array([])
            qd_sample = np.asarray(deref(f, f[qd_refs[sample_j]]), dtype=float).reshape(-1) if qd_len > 0 else np.array([])

            finite_q = q_arr[np.isfinite(q_arr) & (q_arr > 0)]
            info["cells"].append({
                "idx": idx,
                "barcode": barcode_str,
                "channel_id": chan_str,
                "policy": policy_str,
                "cycle_life_field": None if not np.isfinite(cl) else cl,
                "summary_keys": ";".join(s_keys),
                "cycles_keys": ";".join(c_keys),
                "n_summary_cycles": int(q_arr.size),
                "n_positive_q": int(finite_q.size),
                "n_nonfinite_or_zero_q": int(q_arr.size - finite_q.size),
                "q_min": float(np.min(finite_q)) if finite_q.size else None,
                "q_max": float(np.max(finite_q)) if finite_q.size else None,
                "q_first10_median": float(np.median(finite_q[:10])) if finite_q.size else None,
                "q_last": float(finite_q[-1]) if finite_q.size else None,
                "n_cycle_entries": int(v_refs.size),
                "sample_cycle_idx": sample_j,
                "sample_V_len": v_len,
                "sample_Qdlin_len": qd_len,
                "sample_V_first": float(v_sample[0]) if v_len else None,
                "sample_V_last": float(v_sample[-1]) if v_len else None,
                "sample_Qdlin_first": float(qd_sample[0]) if qd_len else None,
                "sample_Qdlin_last": float(qd_sample[-1]) if qd_len else None,
            })
    return info


def inspect_mit_parts():
    cell_rows, proto_rows, chan_rows, prov_rows = [], [], [], []
    files = sorted(PARTS_DIR.glob("*.parquet"))
    for pf in files:
        df = pd.read_parquet(pf)
        cid = str(df.cell_id.iloc[0])
        proto = str(df.protocol.iloc[0])
        q = pd.to_numeric(df.discharge_capacity_ah, errors="coerce")
        cyc = pd.to_numeric(df.cycle_index, errors="coerce")
        temp = pd.to_numeric(df.temperature_mean, errors="coerce")
        ir = pd.to_numeric(df.internal_resistance_ohm, errors="coerce")
        v = pd.to_numeric(df.voltage_mean, errors="coerce")
        i_m = pd.to_numeric(df.current_mean, errors="coerce")
        dqdv = pd.to_numeric(df.dqdv_peak_height, errors="coerce")

        cell_rows.append({
            "cell_id": cid,
            "part_file": pf.name,
            "protocol": proto,
            "rows": int(len(df)),
            "cycle_min": int(cyc.min()),
            "cycle_max": int(cyc.max()),
            "cycles_monotonic_unique": bool(cyc.is_monotonic_increasing and not cyc.duplicated().any()),
            "capacity_min_ah": float(q.min()),
            "capacity_first10_median_ah": float(q.iloc[:min(10, len(q))].median()),
            "capacity_max_ah": float(q.max()),
            "capacity_last_ah": float(q.iloc[-1]),
            "capacity_units": "Ah",
            "temp_min_mean_c": float(temp.min()) if temp.notna().any() else np.nan,
            "temp_max_mean_c": float(temp.max()) if temp.notna().any() else np.nan,
            "ir_median_ohm": float(ir.median()) if ir.notna().any() else np.nan,
            "voltage_mean_avg_v": float(v.mean()) if v.notna().any() else np.nan,
            "current_mean_avg_a": float(i_m.mean()) if i_m.notna().any() else np.nan,
            "dqdv_nan_pct": float(dqdv.isna().mean() * 100),
        })

        proto_rows.append({
            "cell_id": cid,
            "batch": proto,
            "protocol_classification": "fast_charging_LFP_A123_APR18650M1A" if "varcharge" not in proto else "variable_rate_fast_charging_LFP",
            "chemistry_documented": "LiFePO4 / graphite (Severson et al. 2019 Nature Energy)",
            "nominal_capacity_documented_ah": 1.10,
            "pipeline_nominal_capacity_ah": "NaN (uses relative_baseline)",
            "confidence_in_physical_identity": "MEDIUM_BATCH_INDEX_ONLY",
            "inclusion_status": "INCLUDED_MODEL_READY",
            "label_basis": "relative_baseline (median of first 10 positive cycles)",
            "unresolved_ambiguities": "Original archive.zip absent on disk; 2018-04-03_varcharge has only 2 cells; batch index does not preserve Severson cell barcode in cell_id",
        })

        chan_rows.append({
            "cell_id": cid,
            "voltage_pct_avail": float(df.voltage_mean.notna().mean() * 100),
            "current_pct_avail": float(df.current_mean.notna().mean() * 100),
            "temperature_pct_avail": float(df.temperature_mean.notna().mean() * 100),
            "ir_pct_avail": float(df.internal_resistance_ohm.notna().mean() * 100),
            "charge_duration_pct_avail": float(df.charge_duration_s.notna().mean() * 100),
            "charge_capacity_pct_avail": float(df.charge_capacity_ah.notna().mean() * 100),
            "qdlin_pct_avail": float(df.qdlin_min.notna().mean() * 100),
            "dqdv_pct_avail": float(df.dqdv_peak_height.notna().mean() * 100),
            "curve_128_nonnull_pct": float(df.raw_voltage_curve_128.notna().mean() * 100),
        })

        prov_rows.append({
            "cell_id": cid,
            "source_file": str(df.source_file.iloc[0]),
            "source_member": str(df.source_member.iloc[0]),
            "capacity_counter_method": str(df.capacity_counter_method.iloc[0]),
            "part_parquet": str(pf.relative_to(REPO_ROOT)).replace("\\", "/"),
            "raw_archive_on_disk": str(WORK_MAT.relative_to(CORPUS_ROOT)).replace("\\", "/") if "2018-02-20" in cid and WORK_MAT.exists() else "MISSING_ON_DISK",
        })

    return cell_rows, proto_rows, chan_rows, prov_rows


def main():
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_TOOLS.mkdir(parents=True, exist_ok=True)

    disk_inv = inspect_mit_disk_inventory()
    pd.DataFrame(disk_inv).to_csv(OUT_DATA / "MIT_FILE_INVENTORY.csv", index=False)

    work_info = inspect_work_mat()
    (OUT_TOOLS / "mit_work_mat_audit.json").write_text(json.dumps(work_info, indent=2), encoding="utf-8")

    cell_rows, proto_rows, chan_rows, prov_rows = inspect_mit_parts()
    pd.DataFrame(cell_rows).to_csv(OUT_DATA / "MIT_CELL_LEVEL_STATISTICS.csv", index=False)
    pd.DataFrame(proto_rows).to_csv(OUT_DATA / "MIT_PROTOCOL_AUDIT.csv", index=False)
    pd.DataFrame(chan_rows).to_csv(OUT_DATA / "MIT_CHANNEL_AVAILABILITY.csv", index=False)
    pd.DataFrame(prov_rows).to_csv(OUT_DATA / "MIT_PROVENANCE_MANIFEST.csv", index=False)

    print(f"MIT disk inventory rows: {len(disk_inv)}")
    print(f"MIT work mat cells: {len(work_info.get('cells', []))}")
    print(f"MIT parts audited: {len(cell_rows)}")
    if work_info.get("cells"):
        v_lens = [c["sample_V_len"] for c in work_info["cells"]]
        qd_lens = [c["sample_Qdlin_len"] for c in work_info["cells"]]
        eq = sum(1 for a, b in zip(v_lens, qd_lens) if a == b)
        print(f"2018-02-20 sample cycle V len min/max: {min(v_lens)}/{max(v_lens)}; Qdlin len min/max: {min(qd_lens)}/{max(qd_lens)}; V==Qdlin count: {eq}/{len(v_lens)}")


if __name__ == "__main__":
    main()
