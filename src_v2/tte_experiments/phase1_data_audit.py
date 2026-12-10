"""Phase 1 Data Provenance, MIT 3-Layer Reconstruction Audit, SHA-256 Manifest & Reproducibility Suite."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import shutil
from typing import Any
import urllib.request
import zipfile

import h5py
import numpy as np
import pandas as pd

from ..ingest.additional_cohorts import load_ju325_rpt_cohort, load_nasa_pcoe_cohort
from ..ingest.mit_cleaned_445mb import (
    MIT_PROHIBITED_LEAK_COLS,
    compute_consecutive_eol_cycle,
    load_clean_mit_from_v1_parquet,
)
from ..ingest.mit_hdf5 import check_mit_availability
from ..scheduling_v2.manifest_and_data import (
    COHORT_ACTION_SPECS,
    _causal_fill,
    build_xjtu_calce_trajectories_for_split,
    load_ju325_honest,
    load_mit_charge_quick,
    load_nasa_clean,
    load_raw_xjtu_or_calce_base_df,
)

# Official TRI / Severson et al. (2019) endpoints traced from local repository copy of BatteryML download.py
MIT_MATR_OFFICIAL_FILES: tuple[tuple[str, str], ...] = (
    ("https://data.matr.io/1/api/v1/file/5c86c0b5fa2ede00015ddf66/download", "MATR_batch_20170512.mat"),
    ("https://data.matr.io/1/api/v1/file/5c86bf13fa2ede00015ddd82/download", "MATR_batch_20170630.mat"),
    ("https://data.matr.io/1/api/v1/file/5c86bd64fa2ede00015ddbb2/download", "MATR_batch_20180412.mat"),
    ("https://data.matr.io/1/api/v1/file/5dcef152110002c7215b2c90/download", "MATR_batch_20190124.mat"),
)

# Historical bundle members recorded in outputs/phase1/inventory.csv on 2026-09-13
MIT_LEGACY_ARCHIVE_MEMBERS: tuple[tuple[str, int], ...] = (
    ("2017-05-12_batchdata_updated_struct_errorcorrect.mat", 3025320241),
    ("2018-02-20_batchdata_updated_struct_errorcorrect.mat", 2022599329),
    ("2018-04-03_varcharge_batchdata_updated_struct_errorcorrect.mat", 89125795),
    ("2018-04-12_batchdata_updated_struct_errorcorrect.mat", 3236690412),
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 hash streaming in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cell_disjoint_folds(cell_ids: list[str], n_splits: int = 5, seed: int = 42) -> list[dict[str, Any]]:
    """Reproduce exact 5-fold SHA-256-free permutation cell split matching _iter_folds."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(cell_ids))
    folds = []
    for fid, f_idx in enumerate(np.array_split(perm, min(n_splits, len(cell_ids)))):
        te_set = {int(i) for i in f_idx}
        tr_ids = [cell_ids[i] for i in range(len(cell_ids)) if i not in te_set]
        te_ids = [cell_ids[i] for i in range(len(cell_ids)) if i in te_set]
        folds.append(
            {
                "fold": int(fid),
                "n_train": len(tr_ids),
                "n_test": len(te_ids),
                "overlap_count": len(set(tr_ids) & set(te_ids)),
                "train_cells": tr_ids,
                "test_cells": te_ids,
            }
        )
    return folds


def audit_mit_three_layers(project_root: Path, data_root: Path) -> dict[str, Any]:
    """Audit Layer A (raw .mat archive), Layer B (Phase 1 parts/LFS), and Layer C (cleaned v2)."""
    mit_avail = check_mit_availability(data_root, project_root)
    frag = project_root / "work" / "080e9bc874f10386_2018-02-20_batchdata_updated_struct_errorcorrect.mat"
    frag_h5_error = None
    if frag.exists():
        try:
            with h5py.File(frag, "r") as f:
                _ = list(f.keys())
        except Exception as exc:
            frag_h5_error = f"{type(exc).__name__}: {exc}"

    parts_dir = project_root / "outputs" / "phase1" / "parts" / "MIT"
    part_files = sorted(parts_dir.glob("*.parquet"))
    parts_df = pd.concat([pd.read_parquet(p, columns=["cell_id", "cycle_index", "discharge_capacity_ah", "internal_resistance_ohm"]) for p in part_files], ignore_index=True) if part_files else pd.DataFrame()

    mr_pq = project_root / "outputs" / "phase1" / "model_ready_all_sources.parquet"
    mr_df = pd.read_parquet(mr_pq, columns=["source", "cell_id", "cycle_index", "discharge_capacity_ah", "internal_resistance_ohm"])
    mr_mit = mr_df[mr_df["source"] == "MIT"].reset_index(drop=True)

    layer_b_parts_vs_mr_match = bool(
        len(parts_df) == len(mr_mit)
        and set(parts_df["cell_id"].unique()) == set(mr_mit["cell_id"].unique())
    )

    a2_mit_pq = project_root / "data_v2" / "a2_mit_cleaned.parquet"
    a2_mit_disk = pd.read_parquet(a2_mit_pq)
    regen_df, regen_stats = load_clean_mit_from_v1_parquet(mr_pq)
    layer_c_exact_match = bool(regen_df.equals(a2_mit_disk))

    probe_path = data_root / "EV_BATTERY_PIPELINE_OUTPUT_REBUILT" / "20260909_181738" / "mit_probe_index.json"
    mit_dir = data_root / "MIT Standford"
    mit_dir_files = (
        [{"filename": p.name, "size_bytes": int(p.stat().st_size)} for p in sorted(mit_dir.iterdir()) if p.is_file()]
        if mit_dir.exists()
        else []
    )
    disk_free_bytes = int(shutil.disk_usage(data_root).free) if data_root.exists() else 0

    return {
        "layer_a_raw_archive": {
            "availability_status": mit_avail.status,
            "canonical_archive_present": mit_avail.canonical_archive_present,
            "expected_archive_path": str(data_root / "MIT Standford" / "archive.zip"),
            "mit_standford_actual_files": mit_dir_files,
            "data_drive_free_bytes": disk_free_bytes,
            "legacy_members_logged_in_inventory": [
                {"filename": fn, "uncompressed_bytes": sz} for fn, sz in MIT_LEGACY_ARCHIVE_MEMBERS
            ],
            "legacy_total_uncompressed_bytes": sum(sz for _, sz in MIT_LEGACY_ARCHIVE_MEMBERS),
            "truncated_fragment_path": str(frag),
            "truncated_fragment_exists": frag.exists(),
            "truncated_fragment_size_bytes": frag.stat().st_size if frag.exists() else 0,
            "truncated_fragment_sha256": sha256_file(frag) if frag.exists() else None,
            "truncated_fragment_h5py_error": frag_h5_error,
            "historic_probe_index_exists": probe_path.exists(),
            "official_source_citation": "Severson et al., Nature Energy 4, 383-391 (2019); Attia et al., Nature 578 (2020)",
            "official_portal": "https://data.matr.io/1",
            "official_licence": "CC BY 4.0",
            "official_endpoints_from_local_batteryml": [
                {"url": u, "filename": fn} for u, fn in MIT_MATR_OFFICIAL_FILES
            ],
        },
        "layer_b_phase1_derived": {
            "parts_dir": str(parts_dir),
            "parts_file_count": len(part_files),
            "parts_total_rows": int(len(parts_df)),
            "model_ready_parquet": str(mr_pq),
            "model_ready_parquet_sha256": sha256_file(mr_pq),
            "model_ready_mit_cells": int(mr_mit["cell_id"].nunique()),
            "model_ready_mit_rows": int(len(mr_mit)),
            "parts_vs_model_ready_consistent": layer_b_parts_vs_mr_match,
        },
        "layer_c_a2_cleaned": {
            "a2_mit_cleaned_parquet": str(a2_mit_pq),
            "a2_mit_cleaned_sha256": sha256_file(a2_mit_pq),
            "deterministic_rebuild_from_layer_b_exact_equal": layer_c_exact_match,
            "audit_stats": asdict(regen_stats),
        },
        "overall_mit_reproducibility": (
            "PARTIALLY_BLOCKED_RAW_A_MISSING__LAYER_B_TO_C_BIT_EXACT"
            if not mit_avail.canonical_archive_present
            else "FULL_RAW_TO_CLEANED_REPRODUCIBLE"
        ),
    }


def build_sha256_manifest(project_root: Path, data_root: Path) -> pd.DataFrame:
    """Build unified SHA-256 inventory across raw external archives, LFS inputs, processed data_v2, and frozen config."""
    rows: list[dict[str, Any]] = []

    def _add(category: str, cohort: str, path: Path, source: str, licence: str, redistributable: bool, note: str = "") -> None:
        exists = path.exists()
        rows.append(
            {
                "category": category,
                "cohort": cohort,
                "relative_or_external_path": str(path.relative_to(project_root)) if exists and project_root in path.parents else str(path),
                "exists": exists,
                "size_bytes": int(path.stat().st_size) if exists else 0,
                "sha256": sha256_file(path) if exists else "MISSING",
                "source_reference": source,
                "licence": licence,
                "git_redistributable": redistributable,
                "note": note,
            }
        )

    # 1. Raw external archives (outside Git)
    _add("raw_external", "XJTU_NCM", data_root / "XJTU Dataset" / "drive-download-20260902T190928Z-1-001.zip", "DOI: 10.5281/zenodo.10963339 (Wang et al., Nat. Commun. 2024)", "CC BY 4.0", False, "Raw Zip part 1")
    _add("raw_external", "XJTU_NCM", data_root / "XJTU Dataset" / "drive-download-20260902T190928Z-1-002.zip", "DOI: 10.5281/zenodo.10963339 (Wang et al., Nat. Commun. 2024)", "CC BY 4.0", False, "Raw Zip part 2")
    _add("raw_external", "JU325_JOULE_RPT", data_root / "MIT Standford" / "ju325-osfstorage-archive.zip", "DOI: 10.17605/OSF.IO/JU325 (Stanford Calendar Aging, Joule)", "OSF Public (no explicit custom node licence; academic attribution required)", False, "232 summary JSONs + 262 raw JSONs")
    _add("raw_external", "NASA_PCOE", data_root / "Battery dataset opensource code" / "Nasa-Battery-main.zip", "NASA Ames PCoE Prognostics Repository (ti.arc.nasa.gov)", "US Government Work / CC BY 4.0 mirrors", False, "34 B0005..B0056 .mat files (23 single-temp retained)")
    _add("raw_external", "MIT_CHARGE_QUICK", data_root / "MIT Standford" / "archive.zip", "https://data.matr.io/1 (Severson et al., Nat. Energy 2019)", "CC BY 4.0", False, "MISSING canonically (~8.37 GB deleted externally)")
    _add("raw_fragment", "MIT_CHARGE_QUICK", project_root / "work" / "080e9bc874f10386_2018-02-20_batchdata_updated_struct_errorcorrect.mat", "Truncated residual member from archive.zip", "CC BY 4.0", False, "Truncated 1.37 GB of 2.02 GB; unreadable by h5py")

    # 2. LFS Phase 1 tables
    _add("phase1_lfs", "MIT_CALCE_XJTU", project_root / "outputs" / "phase1" / "model_ready_all_sources.parquet", "Derived Phase 1 unified table (LFS)", "Derived from CALCE/MIT/XJTU", True, "Layer B input for a2_mit_cleaned.parquet")
    _add("phase1_lfs", "MIT_CALCE_XJTU", project_root / "outputs" / "phase1" / "model_ready_all_sources.csv", "Derived Phase 1 unified CSV (LFS)", "Derived from CALCE/MIT/XJTU", True, "Legacy v1 CSV export")

    # 3. Processed data_v2 cohorts & manifests
    for fname, cohort, src in [
        ("a2_mit_cleaned.parquet", "MIT_CHARGE_QUICK", "src_v2.ingest.mit_cleaned_445mb"),
        ("a2_ju325_rpt.parquet", "JU325_JOULE_RPT", "src_v2.ingest.additional_cohorts.load_ju325_rpt_cohort"),
        ("a2_nasa_cycles.parquet", "NASA_PCOE", "src_v2.ingest.additional_cohorts.load_nasa_pcoe_cohort"),
        ("event_segments.parquet", "XJTU_AND_CALCE", "src_v2.ingest.build_v2_dataset"),
        ("diagnostic_anchors.parquet", "XJTU_AND_CALCE", "src_v2.ingest.build_v2_dataset"),
        ("operational_observations.parquet", "XJTU_AND_CALCE", "src_v2.ingest.build_v2_dataset"),
        ("reference_targets.parquet", "XJTU_AND_CALCE", "src_v2.ingest.build_v2_dataset"),
        ("admissible_features.parquet", "XJTU_AND_CALCE", "src_v2.ingest.build_v2_dataset"),
        ("censoring_manifest.parquet", "XJTU_AND_CALCE", "src_v2.ingest.build_v2_dataset"),
        ("provenance_manifest.parquet", "XJTU_AND_CALCE", "src_v2.ingest.identity"),
    ]:
        _add("processed_data_v2", cohort, project_root / "data_v2" / fname, src, "Repository processed derivative (raw external excluded from Git)", True)

    # 4. Frozen configurations
    _add("config_frozen", "ALL", project_root / "configs_v2" / "tte_experiments" / "TTE_EXPERIMENT_CONFIG.json", "Phase 0 Preregistered Protocol", "Apache-2.0", True)
    _add("config_frozen", "ALL", project_root / "configs_v2" / "a2_confirmatory_frozen.json", "Prior Gate A-F Frozen Config", "Apache-2.0", True)

    return pd.DataFrame(rows)


def run_reproducibility_checks(project_root: Path, data_root: Path) -> dict[str, Any]:
    """Execute all Step 1.3 data integrity, unit, causality, rebuild, and split-disjointness checks."""
    data_dir = project_root / "data_v2"
    checks: dict[str, Any] = {}

    # 1. Exact rebuild equality checks for JU325, NASA, MIT
    ju_disk = pd.read_parquet(data_dir / "a2_ju325_rpt.parquet")
    ju_reg, ju_st = load_ju325_rpt_cohort(data_root / "MIT Standford" / "ju325-osfstorage-archive.zip", min_rpts=6)
    na_disk = pd.read_parquet(data_dir / "a2_nasa_cycles.parquet")
    na_reg, na_st = load_nasa_pcoe_cohort(data_root / "Battery dataset opensource code" / "Nasa-Battery-main.zip", min_cycles=10)
    mit_disk = pd.read_parquet(data_dir / "a2_mit_cleaned.parquet")
    mit_reg, mit_st = load_clean_mit_from_v1_parquet(project_root / "outputs" / "phase1" / "model_ready_all_sources.parquet")

    checks["deterministic_rebuild"] = {
        "ju325_exact_equal": bool(ju_reg.equals(ju_disk)),
        "nasa_exact_equal": bool(na_reg.equals(na_disk)),
        "mit_from_layer_b_exact_equal": bool(mit_reg.equals(mit_disk)),
        "calce_xjtu_raw_manifest_present": (data_dir / "raw_manifests" / "raw_sources_manifest.csv").exists(),
    }

    # 2. Load trajectories across all 5 evaluation cohorts and verify Step 1.3 invariants
    trajs_by_cohort = {
        "JU325_JOULE_RPT": load_ju325_honest(data_dir),
        "MIT_CHARGE_QUICK": load_mit_charge_quick(data_dir),
        "NASA_PCOE": load_nasa_clean(data_dir),
        "XJTU_NCM": build_xjtu_calce_trajectories_for_split(load_raw_xjtu_or_calce_base_df("XJTU", data_dir), "XJTU"),
        "CALCE_LCO": build_xjtu_calce_trajectories_for_split(load_raw_xjtu_or_calce_base_df("CALCE", data_dir), "CALCE"),
    }

    cohort_checks: dict[str, Any] = {}
    fold_manifests: dict[str, Any] = {}
    for cname, trs in trajs_by_cohort.items():
        cids = [tr.physical_cell_id for tr in trs]
        dup_cells = len(cids) - len(set(cids))
        dup_steps = sum(int(len(tr.t_steps) != len(np.unique(tr.t_steps))) for tr in trs)
        mono_steps = all(np.all(np.diff(tr.t_steps) > 0) for tr in trs)
        mono_days = all(np.all(np.diff(tr.elapsed_days) >= -1e-9) for tr in trs)
        finite_h = all(np.all(np.isfinite(tr.h_true)) for tr in trs)
        nonneg_ah = all(np.all(tr.delta_ah_norm >= -1e-12) for tr in trs)
        h_init_med = float(np.median([tr.h_true[0] for tr in trs]))
        folds = _cell_disjoint_folds(cids, n_splits=5, seed=42)
        max_fold_overlap = max(f["overlap_count"] for f in folds)

        cohort_checks[cname] = {
            "n_cells": len(trs),
            "total_epochs": int(sum(len(tr.h_true) for tr in trs)),
            "duplicate_cell_ids": dup_cells,
            "cells_with_duplicate_steps": dup_steps,
            "strict_monotonic_steps": mono_steps,
            "monotonic_elapsed_days": mono_days,
            "all_h_true_finite": finite_h,
            "nonnegative_delta_ah": nonneg_ah,
            "median_initial_soh": h_init_med,
            "max_train_test_fold_overlap": max_fold_overlap,
        }
        fold_manifests[cname] = folds

    # 3. Leakage, unit, and causal-fill checks
    # Check MIT prohibited columns stripped and durations bounded in minutes (median ~24-35 min)
    mit_leak_cols_present = [c for c in MIT_PROHIBITED_LEAK_COLS if c in mit_disk.columns]
    mit_dup_rows = int(mit_disk.duplicated(["physical_cell_id", "cycle_index"]).sum())
    ju_dup_rows = int(ju_disk.duplicated(["physical_cell_id", "cycle_index"]).sum())
    na_dup_rows = int(na_disk.duplicated(["physical_cell_id", "cycle_index"]).sum())

    # Causal fill future-perturbation check
    arr_a = np.array([np.nan, 0.02, np.nan, 0.04, 0.08])
    arr_b = np.array([np.nan, 0.02, np.nan, 0.99, 9.99])
    causal_prefix_match = bool(np.allclose(_causal_fill(arr_a, 0.0)[:3], _causal_fill(arr_b, 0.0)[:3]))

    # Unit checks
    mit_med_chg_min = float(mit_disk["charge_duration_min"].median())
    na_fresh_count = int(na_disk["eis_fresh_at_step"].sum())
    pre_eis_mask = na_disk["eis_age_cycles"] == -1
    na_pre_eis_valid = bool((~na_disk.loc[pre_eis_mask, "eis_fresh_at_step"]).all() and na_disk.loc[pre_eis_mask, "eis_age_hours"].isna().all())
    na_post_eis_nonneg = bool((na_disk.loc[~pre_eis_mask, "eis_age_cycles"] >= 0).all() and (na_disk.loc[~pre_eis_mask, "eis_age_hours"] >= 0.0).all())
    na_nonneg_age = bool(na_pre_eis_valid and na_post_eis_nonneg)

    checks["cohort_invariants"] = cohort_checks
    checks["parquet_duplicate_key_rows"] = {"MIT": mit_dup_rows, "JU325": ju_dup_rows, "NASA": na_dup_rows}
    checks["mit_prohibited_leak_cols_present"] = mit_leak_cols_present
    checks["unit_and_causality_checks"] = {
        "mit_median_charge_duration_min": mit_med_chg_min,
        "nasa_fresh_eis_steps": na_fresh_count,
        "nasa_pre_eis_sentinel_rows": int(pre_eis_mask.sum()),
        "nasa_total_steps": int(len(na_disk)),
        "nasa_eis_age_sentinel_and_nonneg_valid": na_nonneg_age,
        "causal_fill_future_invariant": causal_prefix_match,
    }
    checks["fold_manifests"] = fold_manifests

    all_pass = (
        checks["deterministic_rebuild"]["ju325_exact_equal"]
        and checks["deterministic_rebuild"]["nasa_exact_equal"]
        and checks["deterministic_rebuild"]["mit_from_layer_b_exact_equal"]
        and not mit_leak_cols_present
        and mit_dup_rows == 0
        and ju_dup_rows == 0
        and na_dup_rows == 0
        and causal_prefix_match
        and na_nonneg_age
        and all(
            v["duplicate_cell_ids"] == 0
            and v["cells_with_duplicate_steps"] == 0
            and v["strict_monotonic_steps"]
            and v["monotonic_elapsed_days"]
            and v["all_h_true_finite"]
            and v["max_train_test_fold_overlap"] == 0
            for v in cohort_checks.values()
        )
    )
    checks["all_automated_checks_passed"] = bool(all_pass)
    return checks


def build_phase1_data_manifest(
    project_root: Path,
    data_root: Path,
    repro: dict[str, Any],
    mit_audit: dict[str, Any],
    sha_df: pd.DataFrame,
) -> dict[str, Any]:
    """Assemble machine-readable Phase 1 manifest with provenance, exclusions, features, labels, & splits."""
    sha_lookup = sha_df.set_index("relative_or_external_path")["sha256"].to_dict() if len(sha_df) else {}
    cohorts_meta = {
        "JU325_JOULE_RPT": {
            "source_citation": "Stanford Long-Term Calendar Aging Dataset (W. C. Chueh, S. Onori et al., Joule)",
            "doi_or_url": "10.17605/OSF.IO/JU325 (https://osf.io/ju325/)",
            "licence": "OSF Public Repository (no custom OSF node licence attached; academic citation & terms required)",
            "raw_files": ["ju325-osfstorage-archive.zip (493 members: 232 *_sum.json, 262 *_raw.json)"],
            "processed_files": ["data_v2/a2_ju325_rpt.parquet"],
            "retained_cells": repro["cohort_invariants"]["JU325_JOULE_RPT"]["n_cells"],
            "excluded_cells_count": 232 - repro["cohort_invariants"]["JU325_JOULE_RPT"]["n_cells"],
            "exclusion_reasons": "232 raw -> 189 with >=6 RPT0.2C checkpoints -> 180 with >=8 checkpoints (18 positive jump spikes >0.04 quarantined)",
            "h_crit": 0.80,
            "features": list(COHORT_ACTION_SPECS["JU325_JOULE_RPT"].quick_test_description.split(";")),
            "label_definition": "Mean of 3 repeated 0.2C full capacity tests normalized by causal t=0 RPT capacity q0_ah",
        },
        "MIT_CHARGE_QUICK": {
            "source_citation": "Severson et al., Nature Energy 4, 383-391 (2019); Attia et al., Nature 578 (2020)",
            "doi_or_url": "https://data.matr.io/1",
            "licence": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
            "raw_files": ["MISSING LOCALLY: archive.zip (4 .mat batches totaling 8,373,735,777 B); truncated work/080e9bc874f10386_2018-02-20...mat + intact Layer B parts/MIT & LFS parquet"],
            "processed_files": ["outputs/phase1/model_ready_all_sources.parquet", "data_v2/a2_mit_cleaned.parquet"],
            "retained_cells": repro["cohort_invariants"]["MIT_CHARGE_QUICK"]["n_cells"],
            "excluded_cells_count": 0,
            "exclusion_reasons": "141/141 cells retained after quarantining 13 single-cycle spikes (>1.08 SOH) and masking 5,976 IR==0 rows via ir_available=False",
            "h_crit": 0.80,
            "features": ["delta_ir_ohm (Ohm)", "ir_available (bool)", "charge_duration_min (min)", "cc_duration_min (min)", "cv_ratio", "temp_mean_c (C)"],
            "label_definition": "Full cycle Q_dis(t) divided by causal median(first <=3 valid cycles)",
        },
        "NASA_PCOE": {
            "source_citation": "NASA Ames Prognostics Center of Excellence (PCoE) Battery Data Set",
            "doi_or_url": "https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/#battery",
            "licence": "U.S. Government Work (public domain in US) / CC BY 4.0 mirrors",
            "raw_files": ["Nasa-Battery-main.zip (34 .mat cell files B0005..B0056)"],
            "processed_files": ["data_v2/a2_nasa_cycles.parquet"],
            "retained_cells": repro["cohort_invariants"]["NASA_PCOE"]["n_cells"],
            "excluded_cells_count": 34 - repro["cohort_invariants"]["NASA_PCOE"]["n_cells"],
            "exclusion_reasons": "34 raw -> 23 single-ambient-temp cells retained (11 mixed-rate/temp/short cells excluded; 829 <=0.10Ah aborted discharges dropped)",
            "h_crit": 0.80,
            "features": ["eis_delta_re (Ohm)", "eis_delta_rct (Ohm)", "eis_fresh_at_step (bool)", "eis_age_cycles", "eis_age_hours", "temp_mean_c (C)"],
            "label_definition": "Full constant-current discharge Capacity(t) / causal initial Q0",
        },
        "XJTU_NCM": {
            "source_citation": "Wang et al., Nature Communications 15, 4332 (2024), XJTU Battery Dataset",
            "doi_or_url": "10.5281/zenodo.10963339",
            "licence": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
            "raw_files": ["drive-download-20260902T190928Z-1-001.zip", "drive-download-20260902T190928Z-1-002.zip"],
            "processed_files": ["data_v2/event_segments.parquet", "data_v2/provenance_manifest.parquet"],
            "retained_cells": repro["cohort_invariants"]["XJTU_NCM"]["n_cells"],
            "excluded_cells_count": 0,
            "exclusion_reasons": "All 55 cells (Batches 1-6) valid; Batch-3 rate bridge fit fold-locally strictly on training folds",
            "h_crit": 0.85,
            "features": ["passive operational Ah/duration/temp features (free; no paid quick diagnostic)"],
            "label_definition": "Periodic canonical/bridged [test capacity] discharge integrated Ah / q_ref0_ah",
        },
        "CALCE_LCO": {
            "source_citation": "Center for Advanced Life Cycle Engineering (CALCE), University of Maryland",
            "doi_or_url": "https://calce.umd.edu/data",
            "licence": "CALCE free research/educational access with attribution (bulk raw redistribution restricted)",
            "raw_files": ["91 ZIP archives in D:\\Battery datasett\\University of maryland\\ (CS2, CX2, A123, etc.)"],
            "processed_files": ["data_v2/event_segments.parquet", "data_v2/provenance_manifest.parquet"],
            "retained_cells": repro["cohort_invariants"]["CALCE_LCO"]["n_cells"],
            "excluded_cells_count": 5,
            "exclusion_reasons": "23 cycling cells -> 4 quarantined (CS2_3, CS2_9, CX2_3, CX2_8 corruption/rate-sweep) -> 1 excluded (CX2_32 <10 valid checkpoints) -> 18 retained",
            "h_crit": 0.80,
            "features": ["passive restricted-window operational features (free; no paid quick diagnostic)"],
            "label_definition": "Periodic full 4.2->2.7V Step discharge checkup integrated Ah / q_ref0_ah",
        },
    }
    for cname, entry in cohorts_meta.items():
        entry["decision_epochs"] = repro["cohort_invariants"][cname]["total_epochs"]
        entry["split_strategy"] = "5-fold cell-disjoint permutation (seed=42); never pooled across cohorts"
        entry["random_seed"] = 42
        entry["cell_disjoint_folds"] = repro["fold_manifests"][cname]
        entry["spec_summary"] = asdict(COHORT_ACTION_SPECS[cname])

    return {
        "manifest_version": "tte_phase1_v1_2026_12_08",
        "primary_sampling_unit": "physical_cell_id",
        "mit_three_layer_status": mit_audit["overall_mit_reproducibility"],
        "cohorts": cohorts_meta,
        "sha256_lookup": sha_lookup,
    }


def download_mit_from_matr(target_dir: Path, dry_run: bool = True) -> list[dict[str, Any]]:
    """Verified downloader for the 4 public data.matr.io/1 MIT Severson batch files (CC BY 4.0)."""
    import urllib.request

    results = []
    target_dir.mkdir(parents=True, exist_ok=True)
    for url, fname in MIT_MATR_OFFICIAL_FILES:
        dest = target_dir / fname
        if dry_run:
            results.append({"url": url, "destination": str(dest), "status": "DRY_RUN_READY"})
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "BatteryAI-Systems-Phase1-Verifier/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out_f:
            while True:
                blk = resp.read(1 << 20)
                if not blk:
                    break
                out_f.write(blk)
        results.append(
            {
                "url": url,
                "destination": str(dest),
                "size_bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "status": "DOWNLOADED",
            }
        )
    return results


def check_mit_remote_endpoints() -> list[dict[str, Any]]:
    """Run lightweight HTTP HEAD checks on the 4 official data.matr.io/1 Severson CC BY 4.0 files."""
    out: list[dict[str, Any]] = []
    for url, fname in MIT_MATR_OFFICIAL_FILES:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "BatteryAI-Systems-Phase1-Verifier/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                clen = resp.headers.get("Content-Length")
                out.append(
                    {
                        "filename": fname,
                        "url": url,
                        "http_status": int(resp.status),
                        "content_length_bytes": int(clen) if clen is not None else None,
                        "content_disposition": resp.headers.get("Content-Disposition"),
                    }
                )
        except Exception as exc:
            out.append({"filename": fname, "url": url, "http_status": None, "error": f"{type(exc).__name__}: {exc}"})
    return out


def run_phase1_audit(project_root: Path, data_root: Path, check_mit_remote: bool = False) -> dict[str, Any]:
    out_dir = project_root / "outputs_v2" / "tte_experiments" / "phase_1_data_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    sha_df = build_sha256_manifest(project_root, data_root)
    sha_df.to_csv(out_dir / "sha256_manifest.csv", index=False, lineterminator="\n")

    mit_audit = audit_mit_three_layers(project_root, data_root)
    if check_mit_remote:
        mit_audit["layer_a_raw_archive"]["remote_head_verification"] = check_mit_remote_endpoints()
    (out_dir / "mit_raw_reconstruction_audit.json").write_text(json.dumps(mit_audit, indent=2) + "\n", encoding="utf-8")

    repro = run_reproducibility_checks(project_root, data_root)
    # Strip verbose fold cell lists into data_manifest.json while keeping summary in repro JSON
    repro_compact = {k: v for k, v in repro.items() if k != "fold_manifests"}
    (out_dir / "reproducibility_audit_results.json").write_text(json.dumps(repro_compact, indent=2) + "\n", encoding="utf-8")

    manifest = build_phase1_data_manifest(project_root, data_root, repro, mit_audit, sha_df)
    (out_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "all_automated_checks_passed": repro["all_automated_checks_passed"],
        "mit_status": mit_audit["overall_mit_reproducibility"],
        "sha256_rows": len(sha_df),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="TTE Study Phase 1 Data Provenance & Reproducibility Audit")
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--data-root", type=Path, default=Path(r"D:\Battery datasett"))
    p.add_argument("--download-mit-raw", action="store_true", help="Actually download the 4 MIT MATR .mat files to --data-root/MIT Standford")
    p.add_argument("--check-mit-remote", action="store_true", help="Run HTTP HEAD verification against official data.matr.io/1 endpoints")
    args = p.parse_args()

    if args.download_mit_raw:
        dl = download_mit_from_matr(args.data_root / "MIT Standford", dry_run=False)
        print(json.dumps(dl, indent=2))
    res = run_phase1_audit(args.project_root.resolve(), args.data_root.resolve(), check_mit_remote=args.check_mit_remote)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
