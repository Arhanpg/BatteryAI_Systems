#!/usr/bin/env python3
"""
Phases 6, 7, 8, 9 Forensic Audit Script
Inspects outputs/phase1/parts/, model_ready_all_sources.parquet, Document from Arhan Ghosarwade.csv,
cleaning/exclusions, SOH/RUL/EOL labels, 40 features + 128-pt curves, Phase 4 formula mismatch,
feature redundancy/source-separability, and split integrity.
Writes machine-readable CSVs/JSONs under AUDIT/data/, AUDIT/features/, AUDIT/tools/.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(r"D:\Battery datasett\EV_ACCELERATOR_PROJECT")
sys.path.insert(0, str(REPO_ROOT))

from phase2.data import FEATURES, load_frame, prepare as p2_prepare, make_sequences as p2_seq
from phase3.data import prepare as p3_prepare, prepare_mixed as p3_mixed, sequences as p3_seq, AVAILABILITY_MASK_FEATURES
from phase4.data import voltage_prefix_features

P1_DIR = REPO_ROOT / "outputs" / "phase1"
P1_PARQUET = P1_DIR / "model_ready_all_sources.parquet"
P5_CSV = REPO_ROOT / "phase5" / "Document from Arhan Ghosarwade.csv"
OUT_DATA = REPO_ROOT / "AUDIT" / "data"
OUT_FEAT = REPO_ROOT / "AUDIT" / "features"
OUT_TOOLS = REPO_ROOT / "AUDIT" / "tools"


def main():
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_FEAT.mkdir(parents=True, exist_ok=True)
    OUT_TOOLS.mkdir(parents=True, exist_ok=True)

    # 1. Load parts/ vs model_ready_all_sources.parquet
    part_files = sorted((P1_DIR / "parts").glob("*/*.parquet"))
    parts_summary = []
    parts_rows_total = 0
    for pf in part_files:
        d = pd.read_parquet(pf, columns=["source", "cell_id", "protocol", "cycle_index", "discharge_capacity_ah"])
        parts_rows_total += len(d)
        parts_summary.append({
            "part_file": str(pf.relative_to(REPO_ROOT)).replace("\\", "/"),
            "source": str(d.source.iloc[0]),
            "cell_id": str(d.cell_id.iloc[0]),
            "protocol": str(d.protocol.iloc[0]),
            "part_rows": int(len(d)),
            "cap_min": float(d.discharge_capacity_ah.min()),
            "cap_max": float(d.discharge_capacity_ah.max()),
        })
    parts_df = pd.DataFrame(parts_summary)

    df = pd.read_parquet(P1_PARQUET)
    df_filtered = load_frame(P1_PARQUET)  # applies soh.between(0.0, 1.30)

    # Exclusions between parts/ -> model_ready -> load_frame
    mr_counts = df.groupby("cell_id").size().to_dict()
    lf_counts = df_filtered.groupby("cell_id").size().to_dict()
    excl_rows = []
    for _, r in parts_df.iterrows():
        cid = r["cell_id"]
        mr_n = mr_counts.get(cid, 0)
        lf_n = lf_counts.get(cid, 0)
        if mr_n != r["part_rows"] or lf_n != mr_n:
            excl_rows.append({
                "source": r["source"],
                "cell_id": cid,
                "protocol": r["protocol"],
                "part_rows": r["part_rows"],
                "model_ready_rows": mr_n,
                "dropped_in_phase1_qc": r["part_rows"] - mr_n,
                "after_soh_130_filter_rows": lf_n,
                "dropped_by_soh_130_filter": mr_n - lf_n,
            })
    pd.DataFrame(excl_rows).to_csv(OUT_DATA / "DATA_EXCLUSION_REGISTER.csv", index=False)

    # 2. Missingness report across all 106 columns by source
    miss_rows = []
    for col in df.columns:
        if col == "raw_voltage_curve_128":
            n_null = int(df[col].isna().sum())
            miss_rows.append({
                "column": col, "dtype": str(df[col].dtype),
                "total_missing": n_null, "total_missing_pct": round(100.0 * n_null / len(df), 4),
                "calce_missing_pct": round(100.0 * df.loc[df.source == "CALCE", col].isna().mean(), 4),
                "mit_missing_pct": round(100.0 * df.loc[df.source == "MIT", col].isna().mean(), 4),
                "xjtu_missing_pct": round(100.0 * df.loc[df.source == "XJTU", col].isna().mean(), 4),
            })
            continue
        row = {"column": col, "dtype": str(df[col].dtype)}
        n_null = int(df[col].isna().sum())
        row["total_missing"] = n_null
        row["total_missing_pct"] = round(100.0 * n_null / len(df), 4)
        for src in ("CALCE", "MIT", "XJTU"):
            sub = df.loc[df.source == src, col]
            row[f"{src.lower()}_missing_pct"] = round(100.0 * float(sub.isna().mean()), 4)
        miss_rows.append(row)
    pd.DataFrame(miss_rows).to_csv(OUT_DATA / "MISSINGNESS_REPORT.csv", index=False)

    # 3. Outlier report on 40 FEATURES
    out_rows = []
    for f in FEATURES:
        s = pd.to_numeric(df[f], errors="coerce").astype(float)
        fin = s[np.isfinite(s)]
        if len(fin) == 0:
            continue
        q01, q50, q99 = fin.quantile([0.01, 0.50, 0.99]).tolist()
        iqr = float(fin.quantile(0.75) - fin.quantile(0.25))
        n_inf = int(np.isinf(s).sum())
        out_rows.append({
            "feature": f,
            "count_finite": int(len(fin)),
            "count_nan": int(s.isna().sum()),
            "count_inf": n_inf,
            "min": float(fin.min()),
            "p01": float(q01),
            "median": float(q50),
            "p99": float(q99),
            "max": float(fin.max()),
            "mean": float(fin.mean()),
            "std": float(fin.std()),
            "iqr": iqr,
        })
    pd.DataFrame(out_rows).to_csv(OUT_DATA / "OUTLIER_REPORT.csv", index=False)

    # 4. SOH > 1.30 and Label Audit
    high_soh = df[df.soh > 1.30]
    high_summary = high_soh.groupby(["source", "protocol", "cell_id", "soh_label_basis"], dropna=False).agg(
        high_rows=("soh", "count"),
        soh_min=("soh", "min"),
        soh_max=("soh", "max"),
        cap_min=("discharge_capacity_ah", "min"),
        cap_max=("discharge_capacity_ah", "max"),
    ).reset_index()
    high_summary.to_csv(OUT_DATA / "SOH_GT_130_BREAKDOWN.csv", index=False)

    soh_audit_rows = []
    rul_audit_rows = []
    eol_audit_rows = []
    for (src, cid), g in df.groupby(["source", "cell_id"], sort=True):
        g = g.sort_values("cycle_index")
        eol_obs = bool(g.eol_observed.any())
        eol_c = float(g.eol_cycle.iloc[0]) if pd.notna(g.eol_cycle.iloc[0]) else np.nan
        neg_rul_all = int((g.rul_cycles < 0).sum())
        valid_rul_p3 = int((g.eol_observed.astype(bool) & np.isfinite(g.rul_cycles) & (g.rul_cycles >= 0)).sum())
        gt130 = int((g.soh > 1.30).sum())
        soh_audit_rows.append({
            "source": src, "cell_id": cid, "protocol": str(g.protocol.iloc[0]), "split": str(g.split.iloc[0]),
            "rows": int(len(g)), "rows_le_130": int(len(g) - gt130), "rows_gt_130": gt130,
            "soh_label_basis": str(g.soh_label_basis.iloc[0]),
            "nominal_capacity_ah": float(g.nominal_capacity_ah.iloc[0]) if pd.notna(g.nominal_capacity_ah.iloc[0]) else np.nan,
            "baseline_capacity_ah": float(g.baseline_capacity_ah.iloc[0]),
            "soh_min": float(g.soh.min()), "soh_max": float(g.soh.max()),
            "soh_rel_min": float(g.soh_relative_baseline.min()), "soh_rel_max": float(g.soh_relative_baseline.max()),
        })
        rul_audit_rows.append({
            "source": src, "cell_id": cid, "split": str(g.split.iloc[0]), "rows": int(len(g)),
            "eol_observed": eol_obs, "eol_cycle": eol_c, "negative_rul_rows": neg_rul_all,
            "nonnegative_observed_rul_rows": valid_rul_p3,
            "enters_sequence_store_gt32": int((len(g) - gt130) > 32),
        })
        eol_audit_rows.append({
            "source": src, "cell_id": cid, "protocol": str(g.protocol.iloc[0]), "split": str(g.split.iloc[0]),
            "rows": int(len(g)), "cycle_min": int(g.cycle_index.min()), "cycle_max": int(g.cycle_index.max()),
            "eol_observed": eol_obs, "eol_cycle": eol_c,
            "final_soh": float(g.soh.iloc[-1]),
            "censoring_status": "EOL_OBSERVED" if eol_obs else "RIGHT_CENSORED",
        })
    pd.DataFrame(soh_audit_rows).to_csv(OUT_DATA / "SOH_LABEL_AUDIT.csv", index=False)
    pd.DataFrame(rul_audit_rows).to_csv(OUT_DATA / "RUL_LABEL_AUDIT.csv", index=False)
    pd.DataFrame(eol_audit_rows).to_csv(OUT_DATA / "EOL_CENSORING_AUDIT.csv", index=False)

    # 5. Phase 8: Feature Redundancy, Source Separability & Phase 4 Formula Comparison
    num_df = df_filtered[FEATURES].copy()
    corr = num_df.corr().abs()
    high_corr_pairs = []
    cols_list = list(corr.columns)
    for i in range(len(cols_list)):
        for j in range(i + 1, len(cols_list)):
            val = corr.iloc[i, j]
            if pd.notna(val) and val >= 0.90:
                high_corr_pairs.append({"feature_a": cols_list[i], "feature_b": cols_list[j], "abs_pearson_r": round(float(val), 4)})
    high_corr_pairs.sort(key=lambda x: -x["abs_pearson_r"])

    # Per-source feature availability
    avail_rows = []
    for f in FEATURES:
        s_all = df_filtered[f]
        avail_rows.append({
            "feature": f,
            "calce_nonnull_pct": round(100.0 * float(df_filtered.loc[df_filtered.source == "CALCE", f].notna().mean()), 2),
            "mit_nonnull_pct": round(100.0 * float(df_filtered.loc[df_filtered.source == "MIT", f].notna().mean()), 2),
            "xjtu_nonnull_pct": round(100.0 * float(df_filtered.loc[df_filtered.source == "XJTU", f].notna().mean()), 2),
            "calce_std": float(df_filtered.loc[df_filtered.source == "CALCE", f].std()) if df_filtered.loc[df_filtered.source == "CALCE", f].notna().sum() > 1 else np.nan,
            "mit_std": float(df_filtered.loc[df_filtered.source == "MIT", f].std()) if df_filtered.loc[df_filtered.source == "MIT", f].notna().sum() > 1 else np.nan,
            "xjtu_std": float(df_filtered.loc[df_filtered.source == "XJTU", f].std()) if df_filtered.loc[df_filtered.source == "XJTU", f].notna().sum() > 1 else np.nan,
        })
    pd.DataFrame(avail_rows).to_csv(OUT_FEAT / "FEATURE_SOURCE_AVAILABILITY.csv", index=False)

    # Check source predictability (LogisticRegression on train->test with and without masks)
    from sklearn.linear_model import LogisticRegression
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import RobustScaler
    from sklearn.metrics import accuracy_score
    source_sep = {}
    for mask_flag, feat_set in [("with_masks_40", FEATURES), ("without_masks_37", [f for f in FEATURES if f not in AVAILABILITY_MASK_FEATURES])]:
        tr_sub = df_filtered[df_filtered.split == "train"]
        te_sub = df_filtered[df_filtered.split == "test"]
        imp = SimpleImputer(strategy="median").fit(tr_sub[feat_set])
        sc = RobustScaler().fit(imp.transform(tr_sub[feat_set]))
        Xtr = sc.transform(imp.transform(tr_sub[feat_set]))
        Xte = sc.transform(imp.transform(te_sub[feat_set]))
        clf = LogisticRegression(max_iter=300).fit(Xtr, tr_sub["source"])
        source_sep[mask_flag] = round(float(accuracy_score(te_sub["source"], clf.predict(Xte))), 4)

    # Phase 1 vs Phase 4 voltage_prefix_features(fraction=1.0) on 200 sampled rows
    sample = df_filtered.sample(n=200, random_state=42)
    p4_diffs = {k: [] for k in ("voltage_mean", "voltage_std", "voltage_skew", "voltage_kurtosis", "voltage_entropy", "dqdv_peak_height", "dqdv_peak_voltage", "qdlin_min", "qdlin_variance", "qdlin_log_abs_min")}
    for _, r in sample.iterrows():
        c = np.asarray(r["raw_voltage_curve_128"], dtype=float)
        recomp = voltage_prefix_features(c)
        for k in p4_diffs:
            p1_v = float(r[k]) if pd.notna(r[k]) else np.nan
            p4_v = float(recomp[k])
            if np.isfinite(p1_v) and np.isfinite(p4_v):
                p4_diffs[k].append((p1_v, p4_v, abs(p1_v - p4_v)))
    p4_mismatch_summary = {}
    for k, vals in p4_diffs.items():
        if vals:
            p1_arr = np.array([v[0] for v in vals])
            p4_arr = np.array([v[1] for v in vals])
            p4_mismatch_summary[k] = {
                "n": len(vals),
                "p1_median": float(np.median(p1_arr)),
                "p4_median": float(np.median(p4_arr)),
                "mae": float(np.mean(np.abs(p1_arr - p4_arr))),
                "ratio_p4_over_p1_median": float(np.median(p4_arr) / np.median(p1_arr)) if abs(np.median(p1_arr)) > 1e-12 else None,
            }

    # 6. Phase 9: Split Integrity, Cell Overlap & Phase 5 CSV Comparison
    split_rows = []
    # Check mixed split
    cell_splits = df.groupby("cell_id")["split"].nunique()
    split_rows.append({"experiment": "phase1_raw_model_ready", "cells_in_multiple_splits": int((cell_splits > 1).sum()), "total_cells": int(df.cell_id.nunique()), "total_rows": int(len(df))})

    for exp_name, fn_prep in [
        ("mixed", lambda: p3_mixed(P1_PARQUET)),
        ("lodo_CALCE", lambda: p3_prepare(P1_PARQUET, "CALCE")),
        ("lodo_MIT", lambda: p3_prepare(P1_PARQUET, "MIT")),
        ("lodo_XJTU", lambda: p3_prepare(P1_PARQUET, "XJTU")),
    ]:
        d3 = fn_prep()
        c_tr = set(d3.frame.loc[d3.train, "cell_id"])
        c_va = set(d3.frame.loc[d3.validation, "cell_id"])
        c_ad = set(d3.frame.loc[d3.adaptation, "cell_id"])
        c_te = set(d3.frame.loc[d3.test, "cell_id"])
        s_tr = p3_seq(d3, d3.train, 32)
        s_va = p3_seq(d3, d3.validation, 32)
        s_te = p3_seq(d3, d3.test, 32)
        seq_cells_tr = len(set(x[0] for x in s_tr.info))
        seq_cells_va = len(set(x[0] for x in s_va.info))
        seq_cells_te = len(set(x[0] for x in s_te.info))
        split_rows.append({
            "experiment": exp_name,
            "train_cells_frame": len(c_tr), "val_cells_frame": len(c_va), "adapt_cells_frame": len(c_ad), "test_cells_frame": len(c_te),
            "overlap_tr_va": len(c_tr & c_va), "overlap_tr_te": len(c_tr & c_te), "overlap_va_te": len(c_va & c_te),
            "overlap_ad_te": len(c_ad & c_te),
            "train_seq_cells": seq_cells_tr, "val_seq_cells": seq_cells_va, "test_seq_cells": seq_cells_te,
            "train_sequences": len(s_tr), "val_sequences": len(s_va), "test_sequences": len(s_te),
        })
    pd.DataFrame(split_rows).to_csv(OUT_DATA / "SPLIT_INTEGRITY_REPORT.csv", index=False)

    # Check which cells are dropped by lookback=32
    short_cells = df_filtered.groupby(["source", "cell_id", "split"]).size().reset_index(name="valid_rows")
    short_cells = short_cells[short_cells.valid_rows <= 32]
    short_cells.to_csv(OUT_DATA / "SHORT_CELLS_DROPPED_BY_LOOKBACK32.csv", index=False)

    # Check Phase 5 CSV ("Document from Arhan Ghosarwade.csv") vs Phase 1
    p5_df = pd.read_csv(P5_CSV, usecols=["source", "cell_id", "cycle_index", "voltage_mean", "discharge_capacity_ah", "soh", "split"], low_memory=False)
    merged_p5 = df[["source", "cell_id", "cycle_index", "voltage_mean", "discharge_capacity_ah", "soh", "split"]].merge(
        p5_df, on=["source", "cell_id", "cycle_index"], suffixes=("_p1", "_p5")
    )
    # Check if p5 voltage_mean equals RobustScaler(p1 voltage_mean) on all rows vs train rows!
    vm1 = df["voltage_mean"].to_numpy(float)
    med_all = np.nanmedian(vm1); q10, q90 = np.nanpercentile(vm1, [10, 90])
    med_tr = np.nanmedian(df.loc[df.split == "train", "voltage_mean"]); q10t, q90t = np.nanpercentile(df.loc[df.split == "train", "voltage_mean"], [10, 90])
    scaled_all = (merged_p5["voltage_mean_p1"] - med_all) / (q90 - q10)
    scaled_tr = (merged_p5["voltage_mean_p1"] - med_tr) / (q90t - q10t)
    # Also check StandardScaler!
    std_all = (merged_p5["voltage_mean_p1"] - np.nanmean(vm1)) / np.nanstd(vm1)
    iqr25_75 = np.nanpercentile(vm1, 75) - np.nanpercentile(vm1, 25)
    iqr_all = (merged_p5["voltage_mean_p1"] - med_all) / iqr25_75
    p5_check = {
        "p5_rows": len(p5_df),
        "matched_rows": len(merged_p5),
        "soh_max_abs_diff": float((merged_p5["soh_p1"] - merged_p5["soh_p5"]).abs().max()),
        "vm_mae_vs_robust10_90_all": float((scaled_all - merged_p5["voltage_mean_p5"]).abs().mean()),
        "vm_mae_vs_robust10_90_train": float((scaled_tr - merged_p5["voltage_mean_p5"]).abs().mean()),
        "vm_mae_vs_iqr25_75_all": float((iqr_all - merged_p5["voltage_mean_p5"]).abs().mean()),
        "vm_mae_vs_zscore_all": float((std_all - merged_p5["voltage_mean_p5"]).abs().mean()),
    }

    summary = {
        "parts_files": len(part_files),
        "parts_rows_total": parts_rows_total,
        "model_ready_rows": int(len(df)),
        "model_ready_cells": int(df.cell_id.nunique()),
        "load_frame_rows_soh_le_130": int(len(df_filtered)),
        "load_frame_cells": int(df_filtered.cell_id.nunique()),
        "rows_soh_gt_130": int((df.soh > 1.30).sum()),
        "high_corr_pairs_ge_090_count": len(high_corr_pairs),
        "high_corr_pairs_top25": high_corr_pairs[:25],
        "source_separability_logreg_test_acc": source_sep,
        "phase4_vs_phase1_formula_mismatch": p4_mismatch_summary,
        "short_cells_dropped_by_lookback32_count": int(len(short_cells)),
        "phase5_csv_comparison": p5_check,
    }
    (OUT_TOOLS / "audit_phase6_to_9_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
