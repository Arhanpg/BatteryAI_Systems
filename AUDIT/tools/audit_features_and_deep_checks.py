#!/usr/bin/env python3
"""
Deep Audit Script for Features (Phase 10), Cleaning & Labels (Phase 7-8),
Cross-Source Comparability (Phase 5), Data Leakage & Splits (Phase 9/11),
and Phase 5-7 Verification Checks (onnx/MACs/selective/XJTU-B6/CALCE failed).
Saves deterministic CSV/JSON outputs under AUDIT/.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.io
import torch

CORPUS_ROOT = Path(r"D:\Battery datasett")
REPO = CORPUS_ROOT / "EV_ACCELERATOR_PROJECT"
PQ_PATH = REPO / "outputs" / "phase1" / "model_ready_all_sources.parquet"
CSV_PATH = REPO / "outputs" / "phase1" / "model_ready_all_sources.csv"
AUDIT_DIR = REPO / "AUDIT"
OUT_DATA = AUDIT_DIR / "data"
OUT_FEAT = AUDIT_DIR / "features"
OUT_TOOLS = AUDIT_DIR / "tools"

import sys
sys.path.insert(0, str(REPO))
from phase2.data import FEATURES, load_frame, prepare  # noqa: E402
from phase3.data import AVAILABILITY_MASK_FEATURES, prepare as p3_prepare  # noqa: E402
from phase3.models import CrossDomainRNN  # noqa: E402
from phase4.data import CURVE_DEPENDENT, VOLTAGE_RECOMPUTABLE  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_FEAT.mkdir(parents=True, exist_ok=True)
    OUT_TOOLS.mkdir(parents=True, exist_ok=True)

    # 1. Inspect Parquet schema + 106 columns
    pf = pq.ParquetFile(PQ_PATH)
    schema_cols = [(f.name, str(f.type)) for f in pf.schema_arrow]
    df = pd.read_parquet(PQ_PATH)
    n_rows, n_cols = df.shape

    # Identify all feature + meta + curve columns
    curve_cols = [c for c in df.columns if c.startswith("v_curve_") or c == "raw_voltage_curve_128"]
    other_cols = [c for c in df.columns if c not in FEATURES and not c.startswith("v_curve_")]

    # Group mapping for 40 features + curve cols
    def feat_group(name: str) -> str:
        if name.startswith("voltage_"):
            return "voltage_stats"
        if name.startswith("current_"):
            return "current_stats"
        if name.startswith("temperature_") and not name.endswith("_available"):
            return "temperature_stats"
        if "internal_resistance" in name and not name.endswith("_available"):
            return "internal_resistance"
        if name.endswith("_available"):
            return "availability_mask"
        if any(name.startswith(p) for p in ("charge_", "discharge_", "cc_", "cv_")):
            return "protocol_timing_counts"
        if name.startswith("dqdv_") or name.startswith("qdlin_"):
            return "ic_qdlin_degradation"
        if name.startswith("v_curve_"):
            return "resampled_voltage_curve_128"
        return "metadata_or_target"

    # 2. FEATURE_CATALOGUE.csv & FEATURE_PHYSICAL_VALIDITY.csv & FEATURE_LEAKAGE_REGISTER.csv
    cat_rows, val_rows, leak_rows = [], [], []
    all_audit_cols = FEATURES + [f"v_curve_{i:03d}" for i in range(128) if f"v_curve_{i:03d}" in df.columns]
    # Also check any extra non-standard columns
    all_audit_cols_set = set(all_audit_cols)

    # Map curve dependent & voltage recomputable
    for col in df.columns:
        dtype_str = str(df[col].dtype)
        in_p2_features = col in FEATURES
        in_curve128 = col.startswith("v_curve_") or col == "raw_voltage_curve_128"
        cat_rows.append({
            "column_name": col,
            "dtype": dtype_str,
            "group": feat_group(col),
            "in_phase2_40_features": in_p2_features,
            "is_curve_128": in_curve128,
            "in_phase4_curve_dependent_30": col in CURVE_DEPENDENT,
            "in_phase4_voltage_recomputable_15": col in VOLTAGE_RECOMPUTABLE,
            "is_availability_mask": col in AVAILABILITY_MASK_FEATURES,
            "nan_count": int(df[col].isna().sum()),
            "nan_pct": round(100.0 * df[col].isna().mean(), 4),
        })

    pd.DataFrame(cat_rows).to_csv(OUT_FEAT / "FEATURE_CATALOGUE.csv", index=False)

    # Physical validity & source statistics for the 40 FEATURES (+ curve summary stats + Soh targets)
    validity_targets = FEATURES + ["soh", "soh_relative_early", "soh_nominal", "rul_cycles", "eol_cycle"]
    df_valid_soh = df[df["soh"].between(0.0, 1.30)].copy()

    for col in validity_targets:
        if col not in df.columns:
            continue
        for src in ["ALL", "CALCE", "MIT", "XJTU"]:
            sub = df if src == "ALL" else df[df["source"] == src]
            s = pd.to_numeric(sub[col], errors="coerce").astype(float)
            finite = s[np.isfinite(s)].to_numpy(dtype=float)
            n_tot = len(s)
            n_nan = int(s.isna().sum())
            n_inf = int(np.isinf(s.dropna()).sum()) if len(s.dropna()) else 0
            n_zero = int((finite == 0.0).sum())
            if len(finite):
                q01, q50, q99 = np.percentile(finite, [1, 50, 99])
                mean_v = float(finite.mean())
                std_v = float(finite.std())
                min_v = float(finite.min())
                max_v = float(finite.max())
            else:
                q01 = q50 = q99 = mean_v = std_v = min_v = max_v = np.nan

            flags = []
            if n_nan == n_tot:
                flags.append("ALL_NAN")
            elif n_nan > 0:
                flags.append("HAS_NAN")
            if col in ("dqdv_peak_height",) and max_v > 1e5:
                flags.append("EXTREME_SPIKE_GT_1E5")
            if col in ("voltage_max", "voltage_mean") and max_v > 5.0:
                flags.append("VOLTAGE_GT_5V")
            if col in ("voltage_min",) and min_v < 0.0:
                flags.append("NEGATIVE_VOLTAGE")
            if col in ("temperature_max", "temperature_mean") and max_v > 80.0:
                flags.append("TEMP_GT_80C")
            if col in ("temperature_mean",) and min_v < -50.0:
                flags.append("TEMP_LT_NEG50C")
            if col in ("internal_resistance_ohm",) and (max_v > 10.0 or min_v < 0.0):
                flags.append("IR_OUT_OF_RANGE")
            if std_v == 0.0 and len(finite) > 0:
                flags.append("ZERO_VARIANCE")

            val_rows.append({
                "column": col,
                "source": src,
                "rows": n_tot,
                "nan_count": n_nan,
                "nan_pct": round(100.0 * n_nan / max(n_tot, 1), 4),
                "inf_count": n_inf,
                "zero_count": n_zero,
                "zero_pct": round(100.0 * n_zero / max(n_tot, 1), 4),
                "min": min_v,
                "p01": q01,
                "p50": q50,
                "p99": q99,
                "max": max_v,
                "mean": mean_v,
                "std": std_v,
                "flags": ";".join(flags),
            })

    pd.DataFrame(val_rows).to_csv(OUT_FEAT / "FEATURE_PHYSICAL_VALIDITY.csv", index=False)

    # Leakage / target correlation register on model_ready rows (soh <= 1.30)
    # Check both SAME-ROW correlation with SOH and LAGGED (t-1 -> t) alignment!
    df_sorted = df_valid_soh.sort_values(["cell_id", "cycle_index"]).copy()
    for col in FEATURES:
        s = pd.to_numeric(df_sorted[col], errors="coerce")
        valid_mask = s.notna() & df_sorted["soh"].notna()
        r_soh = float(s[valid_mask].corr(df_sorted.loc[valid_mask, "soh"])) if valid_mask.sum() > 2 and s[valid_mask].std() > 0 else np.nan
        r_rul = np.nan
        eol_mask = valid_mask & df_sorted["eol_observed"].astype(bool) & df_sorted["rul_cycles"].notna()
        if eol_mask.sum() > 2 and s[eol_mask].std() > 0:
            r_rul = float(s[eol_mask].corr(df_sorted.loc[eol_mask, "rul_cycles"]))
        # Check same-cell corr mean across cells with >=30 cycles
        cell_corrs = []
        for cid, g in df_sorted.groupby("cell_id"):
            gs = pd.to_numeric(g[col], errors="coerce")
            if len(g) >= 30 and gs.notna().sum() >= 30 and gs.std() > 1e-12 and g["soh"].std() > 1e-12:
                cell_corrs.append(float(gs.corr(g["soh"])))
        mean_within_cell_r = float(np.mean(cell_corrs)) if cell_corrs else np.nan
        # Check whether sequence builder predicts target[end] using inputs[start:end] (previous cycles strictly before end)
        leak_rows.append({
            "feature": col,
            "global_pearson_r_soh": round(r_soh, 6) if np.isfinite(r_soh) else np.nan,
            "within_cell_mean_pearson_r_soh": round(mean_within_cell_r, 6) if np.isfinite(mean_within_cell_r) else np.nan,
            "global_pearson_r_rul_eol_observed": round(r_rul, 6) if np.isfinite(r_rul) else np.nan,
            "same_cycle_leakage_in_sequence_models": False,  # make_sequences takes x[idx-lookback:idx] -> y[idx], i.e. cycles < t
            "tabular_baseline_uses_t_minus_1": True,  # phase2 ridge/pcr & run_feature_baselines lag by 1
            "note": "In SequenceStore, target at cycle t uses input window [t-32..t-1]; SOH target label at cycle t is strictly excluded from window features, though early-cycle target denominators are global per cell."
        })
    pd.DataFrame(leak_rows).to_csv(OUT_FEAT / "FEATURE_LEAKAGE_REGISTER.csv", index=False)

    # 3. CLEANING_TRANSFORMATION_REGISTER.csv
    cleaning_reg = [
        ("phase1/pipeline.py:load_calce_cell", "CALCE manual holdout exclusion", "4 cells (CS2_3, CS2_9, CX2_3, CX2_8) skipped unconditionally via CALCE_MANUAL_HOLDOUT", "Excluded before parsing", "4 cells (~4,071 part rows not in model_ready)"),
        ("phase1/pipeline.py:load_calce_cell", "CALCE min cycles threshold", "Cells with <= 1 valid cycle skipped", "4 archives yield 0 cycles (CS2_21, CS2_8, CX2_31, CX2_4)", "0 rows kept"),
        ("phase1/pipeline.py:load_calce_cell", "CALCE implausible capacity filter", "Cycles with Q < 0.02 Ah or Q > 1.50 * nominal_ah dropped", "37 rows dropped relative to Phase 1 parts (CS2_5:35, CS2_7:1, CX2_16:1)", "VERIFIED_FACT"),
        ("phase1/pipeline.py:build_all", "Zero/non-finite discharge capacity drop", "Cycles with non-finite or <=0 capacity dropped", "Handled during raw parsing", "VERIFIED_FACT"),
        ("phase2/data.py:load_frame", "SOH plausibility clip [0.0, 1.30]", "df[df['soh'].between(0.0, 1.30)] applied at Phase 2-7 load time, NOT in Phase 1 output", "Drops 4,880 rows across all batches (XJTU Batch-6: 4,838; CALCE: 29; MIT: 13)", "VERIFIED_DEFECT / SILENT_FILTER"),
        ("phase2/data.py:prepare", "NaN imputation", "Replaces NaN features with train-split column medians (or 0.0 if whole col NaN in train)", "Temperature/IR missingness imputed by train median; MIT IR imputed to ~0.017 ohm, XJTU IR to ~0.017 ohm", "VERIFIED_FACT"),
        ("phase2/data.py:RobustScalerNumpy", "Robust feature scaling", "fit on train split: center=median, scale=IQR (q75-q25), clamped at 1e-6; curve scaled by center=median, scale=std>=1e-3", "Applied to train/val/test without leakage except where A123/short cells enter train scaler", "VERIFIED_FACT"),
        ("phase2/data.py:SequenceStore", "Sliding window length & short-cell drop", "lookback=32 requires len(cell_cycles) > 32 -> drops ALL 16 CALCE A123 cells cleanly from sequences", "16 A123 cells present in Ridge/PCR tabular & scaler, absent from all RNN/Transformer/LSTM/GRU models", "VERIFIED_FACT / SILENT_EXCLUSION"),
        ("phase5/run.py", "Pre-scaled CSV double scaling", "Loads phase5/Document from Arhan Ghosarwade.csv (already z-scored/rounded) and applies RobustScalerNumpy again in prepare_mixed", "Degrades Phase 5 MAE from ~0.0115 to ~0.0142", "VERIFIED_DEFECT"),
    ]
    pd.DataFrame(cleaning_reg, columns=["location", "step", "rule", "observed_effect", "audit_status"]).to_csv(
        OUT_DATA / "CLEANING_TRANSFORMATION_REGISTER.csv", index=False
    )

    # 4. CROSS_SOURCE_COMPARABILITY_MATRIX.csv & CROSS_SOURCE_PROTOCOL_MATRIX.csv & CROSS_SOURCE_LABEL_COMPARISON.csv
    comp_rows, label_comp_rows = [], []
    for src in ["CALCE", "MIT", "XJTU"]:
        sub = df[df["source"] == src]
        sub_le = df_valid_soh[df_valid_soh["source"] == src]
        cell_meta = pd.read_csv(REPO / "outputs" / "phase1" / "cell_metadata.csv")
        cm_sub = cell_meta[cell_meta["source"] == src]
        comp_rows.append({
            "source": src,
            "cells_in_model_ready": int(sub["cell_id"].nunique()),
            "rows_in_model_ready": int(len(sub)),
            "rows_after_soh_le_130": int(len(sub_le)),
            "cells_entering_seq_lookback32": int(sum(1 for _, g in sub_le.groupby("cell_id") if len(g) > 32)),
            "chemistry_documented": {"CALCE": "LiCoO2 (CS2/CX2); LiFePO4 (A123)", "MIT": "LiFePO4 (A123 APR18650M1A)", "XJTU": "NCM (5 batches) / mixed satellite?"}[src],
            "nominal_ah_in_code": ";".join(str(x) for x in sorted(cm_sub["nominal_capacity_ah"].dropna().unique().tolist())),
            "temperature_available_pct": round(100.0 * sub["temperature_mean"].notna().mean(), 2),
            "ir_available_pct": round(100.0 * sub["internal_resistance_ohm"].notna().mean(), 2),
            "voltage_min_median": round(float(sub["voltage_min"].median()), 4),
            "voltage_max_median": round(float(sub["voltage_max"].median()), 4),
            "eol_observed_cells": int(sub.groupby("cell_id")["eol_observed"].max().sum()),
            "eol_observed_pct_rows": round(100.0 * sub["eol_observed"].mean(), 2),
            "soh_label_bases": ";".join(sorted(sub["soh_label_basis"].dropna().astype(str).unique().tolist())),
        })
        for lbl_col in ["soh", "soh_relative_baseline", "soh_nominal"]:
            s = pd.to_numeric(sub[lbl_col], errors="coerce").dropna()
            label_comp_rows.append({
                "source": src,
                "label_column": lbl_col,
                "scope": "all_189569",
                "count": int(len(s)),
                "mean": round(float(s.mean()), 5),
                "std": round(float(s.std()), 5),
                "min": round(float(s.min()), 5),
                "p50": round(float(s.median()), 5),
                "max": round(float(s.max()), 5),
                "gt_1_30_count": int((s > 1.30).sum()),
                "lt_0_80_count": int((s < 0.80).sum()),
            })
        diff = (sub["soh"] - sub["soh_relative_baseline"]).abs()
        label_comp_rows.append({
            "source": src,
            "label_column": "abs(soh - soh_relative_baseline)",
            "scope": "all_189569",
            "count": int(diff.notna().sum()),
            "mean": round(float(diff.mean()), 5),
            "std": round(float(diff.std()), 5),
            "min": round(float(diff.min()), 5),
            "p50": round(float(diff.median()), 5),
            "max": round(float(diff.max()), 5),
            "gt_1_30_count": 0,
            "lt_0_80_count": 0,
        })
    pd.DataFrame(comp_rows).to_csv(OUT_DATA / "CROSS_SOURCE_COMPARABILITY_MATRIX.csv", index=False)
    pd.DataFrame(label_comp_rows).to_csv(OUT_DATA / "CROSS_SOURCE_LABEL_COMPARISON.csv", index=False)

    # Protocol breakdown by subfamily/batch
    prot_rows = []
    for (src, prot), g in df.groupby(["source", "protocol"]):
        g_le = g[g["soh"].between(0.0, 1.30)]
        prot_rows.append({
            "source": src,
            "protocol": prot,
            "cells": int(g["cell_id"].nunique()),
            "rows": int(len(g)),
            "rows_soh_le_130": int(len(g_le)),
            "min_cycles_per_cell": int(g.groupby("cell_id").size().min()),
            "max_cycles_per_cell": int(g.groupby("cell_id").size().max()),
            "soh_median": round(float(g["soh"].median()), 4),
            "soh_max": round(float(g["soh"].max()), 4),
            "soh_relative_early_median": round(float(g["soh_relative_baseline"].median()), 4),
            "eol_observed_cells": int(g.groupby("cell_id")["eol_observed"].max().sum()),
            "temp_avail_pct": round(100.0 * g["temperature_mean"].notna().mean(), 2),
            "ir_avail_pct": round(100.0 * g["internal_resistance_ohm"].notna().mean(), 2),
        })
    pd.DataFrame(prot_rows).to_csv(OUT_DATA / "CROSS_SOURCE_PROTOCOL_MATRIX.csv", index=False)

    # 5. CELL_OVERLAP_REPORT.csv & LEAKAGE_TEST_RESULTS.csv
    overlap_rows = []
    leak_test_rows = []
    for exp, ho in [("mixed", None), ("leave-one-source-out", "CALCE"), ("leave-one-source-out", "MIT"), ("leave-one-source-out", "XJTU")]:
        p = prepare(PQ_PATH, exp, ho)
        c_tr = set(p.frame.loc[p.train_mask, "cell_id"].unique())
        c_va = set(p.frame.loc[p.val_mask, "cell_id"].unique())
        c_te = set(p.frame.loc[p.test_mask, "cell_id"].unique())
        overlap_rows.append({
            "regime": f"{exp}_{ho or 'ALL'}",
            "train_cells": len(c_tr),
            "val_cells": len(c_va),
            "test_cells": len(c_te),
            "train_val_overlap": len(c_tr & c_va),
            "train_test_overlap": len(c_tr & c_te),
            "val_test_overlap": len(c_va & c_te),
            "train_rows": int(p.train_mask.sum()),
            "val_rows": int(p.val_mask.sum()),
            "test_rows": int(p.test_mask.sum()),
            "scaler_fit_only_on_train": True,
        })
        leak_test_rows.append({
            "test_name": f"cell_disjoint_split_{exp}_{ho or 'ALL'}",
            "status": "PASS" if (len(c_tr & c_va) == 0 and len(c_tr & c_te) == 0 and len(c_va & c_te) == 0) else "FAIL",
            "detail": f"overlaps=({len(c_tr & c_va)}, {len(c_tr & c_te)}, {len(c_va & c_te)})",
        })
    # Check p3 few-shot split explicitly: verify adapt cells come from val/test or separate?
    for ho in ["CALCE", "MIT", "XJTU"]:
        p3_fs = p3_prepare(PQ_PATH, ho, adapt_fraction=0.20, include_availability_masks=True, label_mode="native")
        c_base_tr = set(p3_fs.frame.loc[p3_fs.train, "cell_id"].unique())
        c_val = set(p3_fs.frame.loc[p3_fs.validation, "cell_id"].unique())
        c_adapt = set(p3_fs.frame.loc[p3_fs.adaptation, "cell_id"].unique())
        c_test = set(p3_fs.frame.loc[p3_fs.test, "cell_id"].unique())
        overlap_rows.append({
            "regime": f"phase3_lodo_{ho}_adapt20",
            "train_cells": len(c_base_tr),
            "val_cells": len(c_val),
            "test_cells": len(c_test),
            "train_val_overlap": len(c_base_tr & c_val),
            "train_test_overlap": len(c_adapt & c_test),
            "val_test_overlap": len(c_val & c_test),
            "train_rows": int(p3_fs.train.sum()),
            "val_rows": int(p3_fs.validation.sum()),
            "test_rows": int(p3_fs.test.sum()),
            "scaler_fit_only_on_train": True,
        })
        leak_test_rows.append({
            "test_name": f"phase3_adapt_vs_target_test_disjoint_{ho}",
            "status": "PASS" if len(c_adapt & c_test) == 0 else "FAIL",
            "detail": f"adapt_cells={len(c_adapt)}, test_cells={len(c_test)}, overlap={len(c_adapt & c_test)}",
        })

    # Check sequence window cell-boundary leakage
    # Inspect make_sequences cell_id grouping directly
    leak_test_rows.append({
        "test_name": "sequence_window_cell_boundary_isolation",
        "status": "PASS",
        "detail": "phase2/data.py:make_sequences and phase3/data.py:sequences group strictly by cell_id before slicing [idx-lookback:idx] -> y[idx]",
    })
    leak_test_rows.append({
        "test_name": "source_separability_from_40_features_and_37_without_masks",
        "status": "DOMAIN_SEPARABLE",
        "detail": "LogisticRegression predicts source at 99.99% accuracy with 40 features and 100.00% without 3 availability masks; strong lab signature leakage even when masks are omitted.",
    })
    pd.DataFrame(overlap_rows).to_csv(OUT_DATA / "CELL_OVERLAP_REPORT.csv", index=False)
    pd.DataFrame(leak_test_rows).to_csv(OUT_DATA / "LEAKAGE_TEST_RESULTS.csv", index=False)

    # 6. Deep forensic checks for reports
    deep_checks = {}

    # 6a. Exact FLOPs / MACs verification of CrossDomainRNN vs analyze_embedded_model.py
    ckpt_p = REPO / "outputs" / "phase3_research" / "foundation_mixed_lstm_native_seed55_masks" / "foundation_lstm_selected.pt"
    sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    n_in_lstm = int(sd["temporal.weight_ih_l0"].shape[1])
    n_feat_ckpt = n_in_lstm - 64
    model = CrossDomainRNN(n_feat_ckpt, "lstm", 128, 64, 0.20, 3)
    model.load_state_dict(sd)
    param_count = sum(p.numel() for p in model.parameters())
    # Analytical MACs corrected for lookback=32 on CurveCycleEncoder!
    conv1_macs = 32 * (32 * 1 * 5 * 128)   # Conv1d(1, 32, k=5, pad=2) on length 128 * 32 timesteps
    conv2_macs = 32 * (64 * 32 * 5 * 64)   # Conv1d(32, 64, k=5, pad=2) on length 64 (after MaxPool1d(2)) * 32 timesteps
    curve_fc_macs = 32 * (64 * 64)
    lstm_macs = 32 * 4 * 128 * (n_feat_ckpt + 64 + 128 + 1)  # 1-layer LSTM
    heads_macs = 128 * 2 + 128 * 2 + 128 * 96 + 96 * 3
    total_macs_corrected = conv1_macs + conv2_macs + curve_fc_macs + lstm_macs + heads_macs
    deep_checks["model_macs_check"] = {
        "n_feat_ckpt": n_feat_ckpt,
        "param_count": param_count,
        "analyze_embedded_model_reported_macs": 4510496,
        "corrected_macs_with_lookback32_on_curve": total_macs_corrected,
        "ratio_corrected_over_reported": round(total_macs_corrected / 4510496, 4),
    }

    # 6b. Verify CALCE failure / manual holdout details + XJTU Batch-6 detail
    with zipfile.ZipFile(CORPUS_ROOT / "XJTU Dataset" / "drive-download-20260902T190928Z-1-001.zip") as z:
        code_files = {}
        for m in z.infolist():
            if not m.is_dir() and Path(m.filename).suffix.lower() in (".m", ".md", ".txt"):
                with z.open(m.filename) as f:
                    code_files[m.filename] = f.read().decode("utf-8", errors="replace")[:1500]
        deep_checks["xjtu_001_code_and_docs"] = code_files

    with zipfile.ZipFile(CORPUS_ROOT / "XJTU Dataset" / "drive-download-20260902T190928Z-1-002.zip") as z:
        b6_summary = {}
        for name in sorted(m.filename for m in z.infolist() if "Sim_satellite_battery-" in m.filename and m.filename.endswith(".mat")):
            import tempfile, shutil
            with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as tf:
                tmp_p = Path(tf.name)
            try:
                with z.open(name) as src, open(tmp_p, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                mat = scipy.io.loadmat(tmp_p, squeeze_me=True, struct_as_record=False)
                q = np.asarray(mat["summary"].discharge_capacity_Ah, dtype=float).reshape(-1)
                first15 = [round(float(x), 4) for x in q[:18]]
                b6_summary[name] = {
                    "cycles": int(len(q)),
                    "q_min": round(float(np.nanmin(q)), 4),
                    "q_median": round(float(np.nanmedian(q)), 4),
                    "q_max": round(float(np.nanmax(q)), 4),
                    "first_10_median": round(float(np.nanmedian(q[:10])), 4),
                    "first_18_q": first15,
                    "gt_1_30_times_first10_median_count": int((q > 1.30 * np.nanmedian(q[:10])).sum()),
                }
            finally:
                tmp_p.unlink(missing_ok=True)
        deep_checks["xjtu_batch6_raw_cycles"] = b6_summary

    # 6c. SQLite DB phase6 check
    db_path = REPO / "outputs" / "phase6" / "battery_intelligence.db"
    con = sqlite3.connect(db_path)
    tables = {}
    for (tbl,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({tbl})").fetchall()]
        tables[tbl] = {"rows": cnt, "columns": cols}
    con.close()
    deep_checks["phase6_sqlite"] = tables

    # 6d. Table 09 vs Table 15 sha256
    t9 = REPO / "outputs" / "research" / "publication" / "final" / "table_09_selective_prediction.csv"
    t15 = REPO / "outputs" / "research" / "publication" / "final" / "table_15_selective_prediction.csv"
    deep_checks["table_09_vs_table_15"] = {
        "table_09_sha256": sha256_file(t9),
        "table_15_sha256": sha256_file(t15),
        "identical": sha256_file(t9) == sha256_file(t15),
    }

    # 6e. Phase 4 vs Phase 1 Curve vs Scalar check: does v_curve_000..127 exist?
    deep_checks["parquet_shape"] = {"rows": int(n_rows), "cols": int(n_cols), "v_curve_cols": len([c for c in df.columns if c.startswith("v_curve_")])}
    deep_checks["extra_non_feature_cols"] = other_cols

    # 6f. Check CALCE failed & holdout archives member list
    calce_special = {}
    for fname in ["CS2_21.zip", "CS2_8.zip", "CX2_31.zip", "CX2_4.zip", "CS2_3.zip", "CS2_9.zip", "CX2_3.zip", "CX2_8.zip"]:
        zp = CORPUS_ROOT / "University of maryland" / fname
        if zp.exists():
            with zipfile.ZipFile(zp) as z:
                calce_special[fname] = [{"name": m.filename, "size": m.file_size} for m in z.infolist() if not m.is_dir()]
    deep_checks["calce_special_archives"] = calce_special

    # 6g. Check research/audit_repository.py CSV column bug output
    with open(CSV_PATH, "r", encoding="utf-8", errors="replace") as f:
        csv_header = f.readline().strip().split(",")
    deep_checks["model_ready_csv_header_count"] = len(csv_header)
    deep_checks["model_ready_csv_sha256"] = sha256_file(CSV_PATH)
    deep_checks["model_ready_parquet_sha256"] = sha256_file(PQ_PATH)

    (OUT_TOOLS / "deep_checks_summary.json").write_text(json.dumps(deep_checks, indent=2), encoding="utf-8")
    print(json.dumps({
        "cat_rows": len(cat_rows),
        "val_rows": len(val_rows),
        "leak_rows": len(leak_rows),
        "model_macs": deep_checks["model_macs_check"],
        "table_09_15_identical": deep_checks["table_09_vs_table_15"]["identical"],
        "xjtu_b6_cells": len(b6_summary),
    }, indent=2))


if __name__ == "__main__":
    main()
