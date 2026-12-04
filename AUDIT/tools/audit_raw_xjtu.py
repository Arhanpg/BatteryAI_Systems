#!/usr/bin/env python3
"""
Phase 4 Raw XJTU Dataset Forensic Audit
Inspects all 55 .mat battery files and code/readme members inside:
  - XJTU Dataset/drive-download-20260902T190928Z-1-001.zip
  - XJTU Dataset/drive-download-20260902T190928Z-1-002.zip
Streams one .mat member at a time to a temp folder and deletes immediately.
Writes AUDIT/data/XJTU_*.csv and AUDIT/tools/xjtu_raw_audit.json.
"""
from __future__ import annotations
import json, shutil, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io

CORPUS_ROOT = Path(r"D:\Battery datasett")
XJTU_DIR = CORPUS_ROOT / "XJTU Dataset"
REPO_ROOT = CORPUS_ROOT / "EV_ACCELERATOR_PROJECT"
PARTS_DIR = REPO_ROOT / "outputs" / "phase1" / "parts" / "XJTU"
OUT_DATA = REPO_ROOT / "AUDIT" / "data"
OUT_TOOLS = REPO_ROOT / "AUDIT" / "tools"


def main():
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_TOOLS.mkdir(parents=True, exist_ok=True)

    inv_rows, cell_rows, proto_rows, chan_rows, prov_rows, flag_rows = [], [], [], [], [], []
    code_notes = {}
    tmp = Path(tempfile.mkdtemp(prefix="audit_xjtu_"))
    try:
        for zp in sorted(XJTU_DIR.glob("drive-download*.zip")):
            with zipfile.ZipFile(zp) as z:
                for m in sorted(z.infolist(), key=lambda x: x.filename):
                    if m.is_dir():
                        continue
                    ext = Path(m.filename).suffix.lower()
                    inv_rows.append({
                        "archive": zp.name,
                        "member_path": m.filename,
                        "extension": ext,
                        "compressed_bytes": m.compress_size,
                        "uncompressed_bytes": m.file_size,
                        "batch": str(Path(m.filename).parent),
                    })
                    if ext in (".md", ".txt", ".m") and m.file_size < 100_000:
                        with z.open(m.filename) as f:
                            code_notes[f"{zp.name}::{m.filename}"] = f.read().decode("utf-8", errors="replace")[:2000]
                        continue
                    if ext != ".mat" or "battery-" not in m.filename.lower():
                        continue

                    local = tmp / Path(m.filename).name
                    with z.open(m.filename) as src, open(local, "wb") as dst:
                        shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
                    try:
                        mat = scipy.io.loadmat(local, squeeze_me=True, struct_as_record=False)
                        top_keys = sorted(k for k in mat.keys() if not k.startswith("__"))
                        summary = mat["summary"]
                        data = np.atleast_1d(mat["data"])
                        s_fields = sorted(summary._fieldnames) if hasattr(summary, "_fieldnames") else []
                        d_fields = sorted(data[0]._fieldnames) if len(data) and hasattr(data[0], "_fieldnames") else []

                        q_sum = np.asarray(summary.discharge_capacity_Ah, dtype=float).reshape(-1)
                        qc_sum = np.asarray(summary.charge_capacity_Ah, dtype=float).reshape(-1) if hasattr(summary, "charge_capacity_Ah") else np.array([])
                        # Sample cycles 0, mid, last for V, I, T, t, Q stats
                        v_mins, v_maxs, i_mins, i_maxs, t_mins, t_maxs, dts, durs = [], [], [], [], [], [], [], []
                        cyc_lens = []
                        neg_q_cycles = 0
                        nonfinite_q = int((~np.isfinite(q_sum)).sum())
                        nonpos_q = int((q_sum <= 0).sum())

                        # Sample up to 30 evenly-spaced cycles per cell (plus first 10) for V, I, T, t stats
                        sample_idx = sorted(set(list(range(min(10, len(data)))) + np.linspace(0, len(data) - 1, min(25, len(data)), dtype=int).tolist())) if len(data) else []
                        for j in sample_idx:
                            cyc = data[j]
                            v = np.asarray(cyc.voltage_V, dtype=float).reshape(-1)
                            cur = np.asarray(cyc.current_A, dtype=float).reshape(-1)
                            tm = np.asarray(cyc.relative_time_min, dtype=float).reshape(-1)
                            temp = np.asarray(cyc.temperature_C, dtype=float).reshape(-1)
                            cyc_lens.append(v.size)
                            if v.size:
                                v_mins.append(float(np.nanmin(v))); v_maxs.append(float(np.nanmax(v)))
                            if cur.size:
                                i_mins.append(float(np.nanmin(cur))); i_maxs.append(float(np.nanmax(cur)))
                            if temp.size:
                                t_mins.append(float(np.nanmin(temp))); t_maxs.append(float(np.nanmax(temp)))
                            if tm.size > 1:
                                durs.append(float(np.nanmax(tm) - np.nanmin(tm)))
                                dt_s = np.diff(tm) * 60.0
                                dt_pos = dt_s[dt_s > 0]
                                if dt_pos.size:
                                    dts.append(float(np.median(dt_pos)))

                        batch = str(Path(m.filename).parent)
                        cell_id = f"XJTU:{zp.stem}:{m.filename}"
                        finite_q = q_sum[np.isfinite(q_sum) & (q_sum > 0)]
                        first10_med = float(np.median(finite_q[:10])) if finite_q.size else np.nan
                        eol_hits = np.flatnonzero(finite_q <= 0.80 * first10_med) if np.isfinite(first10_med) else np.array([])
                        eol_cyc = int(eol_hits[0] + 1) if eol_hits.size else np.nan

                        cell_rows.append({
                            "cell_id": cell_id,
                            "archive": zp.name,
                            "member_path": m.filename,
                            "batch": batch,
                            "top_keys": ";".join(top_keys),
                            "summary_fields": ";".join(s_fields),
                            "data_fields": ";".join(d_fields),
                            "summary_len": int(q_sum.size),
                            "data_len": int(len(data)),
                            "valid_positive_q_count": int(finite_q.size),
                            "nonfinite_q": nonfinite_q,
                            "nonpositive_q": nonpos_q,
                            "samples_per_cycle_median": float(np.median(cyc_lens)) if cyc_lens else np.nan,
                            "dt_median_s": float(np.median(dts)) if dts else np.nan,
                            "cycle_duration_min_median": float(np.median(durs)) if durs else np.nan,
                            "cycle_duration_min_min": float(np.min(durs)) if durs else np.nan,
                            "cycle_duration_min_max": float(np.max(durs)) if durs else np.nan,
                            "v_min": float(np.min(v_mins)) if v_mins else np.nan,
                            "v_max": float(np.max(v_maxs)) if v_maxs else np.nan,
                            "i_min_a": float(np.min(i_mins)) if i_mins else np.nan,
                            "i_max_a": float(np.max(i_maxs)) if i_maxs else np.nan,
                            "temp_min_c": float(np.min(t_mins)) if t_mins else np.nan,
                            "temp_max_c": float(np.max(t_maxs)) if t_maxs else np.nan,
                            "q_min_ah": float(np.min(finite_q)) if finite_q.size else np.nan,
                            "q_first10_median_ah": first10_med,
                            "q_max_ah": float(np.max(finite_q)) if finite_q.size else np.nan,
                            "q_last_ah": float(finite_q[-1]) if finite_q.size else np.nan,
                            "q_ratio_last_to_first10": float(finite_q[-1] / first10_med) if finite_q.size and np.isfinite(first10_med) else np.nan,
                            "q_ratio_max_to_first10": float(np.max(finite_q) / first10_med) if finite_q.size and np.isfinite(first10_med) else np.nan,
                            "eol_cycle_rel_first10": eol_cyc,
                        })

                        # Protocol & quality flags
                        flags = []
                        if batch == "Batch-6":
                            flags.append("BATCH6_SIM_SATELLITE_PROTOCOL")
                        if batch == "Batch-4":
                            flags.append("BATCH4_R3_PARTIAL_OR_HIGH_RATE")
                        if batch == "Batch-5":
                            flags.append("BATCH5_RANDOM_WALK")
                        if finite_q.size and np.max(finite_q) / first10_med > 1.10:
                            flags.append("CAPACITY_SPIKE_GT_1.10_FIRST10")
                        if q_sum.size != len(data):
                            flags.append("SUMMARY_DATA_LENGTH_MISMATCH")

                        proto_rows.append({
                            "cell_id": cell_id,
                            "batch": batch,
                            "protocol_classification": f"XJTU_{batch}",
                            "nominal_capacity_documented_ah": 2.0,
                            "confidence_in_physical_identity": "HIGH_ARCHIVE_MEMBER",
                            "inclusion_status": "INCLUDED_MODEL_READY",
                            "label_basis": "relative_baseline (median of first 10 cycles)",
                            "flags": ";".join(flags) if flags else "none",
                        })
                        chan_rows.append({
                            "cell_id": cell_id,
                            "batch": batch,
                            "has_voltage": "voltage_V" in d_fields,
                            "has_current": "current_A" in d_fields,
                            "has_temperature": "temperature_C" in d_fields,
                            "has_time": "relative_time_min" in d_fields,
                            "has_capacity": "capacity_Ah" in d_fields,
                            "has_ir": False,
                        })
                        prov_rows.append({
                            "cell_id": cell_id,
                            "archive": zp.name,
                            "member_path": m.filename,
                            "uncompressed_bytes": m.file_size,
                            "part_parquet_exists": len(list(PARTS_DIR.glob(f"*{Path(m.filename).stem}*.parquet"))) > 0,
                        })
                        if flags:
                            flag_rows.append({"cell_id": cell_id, "batch": batch, "flags": ";".join(flags), "q_first10": first10_med, "q_min": float(np.min(finite_q)), "q_max": float(np.max(finite_q))})
                    finally:
                        local.unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    pd.DataFrame(inv_rows).to_csv(OUT_DATA / "XJTU_FILE_INVENTORY.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(OUT_DATA / "XJTU_CELL_LEVEL_STATISTICS.csv", index=False)
    pd.DataFrame(proto_rows).to_csv(OUT_DATA / "XJTU_PROTOCOL_AUDIT.csv", index=False)
    pd.DataFrame(chan_rows).to_csv(OUT_DATA / "XJTU_CHANNEL_AVAILABILITY.csv", index=False)
    pd.DataFrame(prov_rows).to_csv(OUT_DATA / "XJTU_PROVENANCE_MANIFEST.csv", index=False)
    pd.DataFrame(flag_rows).to_csv(OUT_DATA / "XJTU_QUALITY_FLAGS.csv", index=False)
    (OUT_TOOLS / "xjtu_raw_notes.json").write_text(json.dumps(code_notes, indent=2), encoding="utf-8")

    df = pd.DataFrame(cell_rows)
    print(f"XJTU cells audited: {len(df)}")
    print(df.groupby("batch").agg(
        cells=("cell_id", "count"),
        cycles_min=("summary_len", "min"),
        cycles_max=("summary_len", "max"),
        q_first10_med=("q_first10_median_ah", "median"),
        q_min_med=("q_min_ah", "median"),
        q_max_med=("q_max_ah", "median"),
        i_min=("i_min_a", "min"),
        i_max=("i_max_a", "max"),
        v_min=("v_min", "min"),
        v_max=("v_max", "max"),
        dur_med_min=("cycle_duration_min_median", "median"),
        dt_s=("dt_median_s", "median"),
    ).to_string())


if __name__ == "__main__":
    main()
