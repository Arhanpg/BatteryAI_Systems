"""Stage 0 orchestrator: audit 445MB MIT, JU325, NASA PCoE, XJTU, CALCE & freeze A2 cohort manifest."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .additional_cohorts import load_ju325_rpt_cohort, load_nasa_pcoe_cohort
from .mit_cleaned_445mb import load_clean_mit_from_v1_parquet


def build_stage0_cohorts(project_root: str | Path = ".") -> dict:
    root = Path(project_root).resolve()
    data_v2 = root / "data_v2"
    out_metrics = root / "outputs_v2" / "a2_metrics"
    out_metrics.mkdir(parents=True, exist_ok=True)
    data_v2.mkdir(parents=True, exist_ok=True)

    # 1. Audited MIT from 445MB legacy file
    mit_pq = root / "outputs" / "phase1" / "model_ready_all_sources.parquet"
    mit_df, mit_stats = load_clean_mit_from_v1_parquet(mit_pq)
    mit_df.to_parquet(data_v2 / "a2_mit_cleaned.parquet", index=False)

    # 2. JU325 Joule Declassified Multi-Diagnostic RPT cohort
    ju325_zip = Path(r"D:\Battery datasett\MIT Standford\ju325-osfstorage-archive.zip")
    ju_df, ju_stats = load_ju325_rpt_cohort(ju325_zip, min_rpts=6)
    ju_df.to_parquet(data_v2 / "a2_ju325_rpt.parquet", index=False)

    # 3. NASA PCoE EIS + Thermal Shift cohort
    nasa_zip = Path(r"D:\Battery datasett\Battery dataset opensource code\Nasa-Battery-main.zip")
    nasa_df, nasa_stats = load_nasa_pcoe_cohort(nasa_zip, min_cycles=10)
    nasa_df.to_parquet(data_v2 / "a2_nasa_cycles.parquet", index=False)

    # 4. Existing verified XJTU & CALCE raw-ingested event_segments.parquet
    es = pd.read_parquet(data_v2 / "event_segments.parquet")
    xjtu = es[es["source_family"] == "XJTU"].copy()
    calce = es[es["source_family"] == "CALCE"].copy()

    def _summarize_es(df: pd.DataFrame, name: str, chem: str, q_ref: str) -> dict:
        valid = df[~df["is_quarantined"]].copy()
        diag = valid[valid["event_code"].isin([0, 1]) & valid["q_ref0_ah"].notna()]
        cells = int(diag["physical_cell_id"].nunique())
        eol80 = int((diag.groupby("physical_cell_id")["soh_ref"].min() <= 0.80).sum())
        return {
            "cohort": name,
            "chemistry_nominal": chem,
            "status": "VERIFIED_RAW_LOCAL",
            "independent_cells": cells,
            "total_records": int(len(valid)),
            "diag_records": int(len(diag)),
            "eol80_cells": eol80,
            "nominal_q_ah": q_ref,
            "has_quick_diagnostic_proxy": True,
            "source_origin": "raw_ingested_data_v2_event_segments.parquet",
        }

    manifest_rows = [
        _summarize_es(xjtu, "XJTU_NCM", "LISHEN 18650 NCM523", "2.00"),
        _summarize_es(calce, "CALCE_CS2_CX2", "UMD LCO Prismatic", "1.10 / 1.35"),
        {
            "cohort": "MIT_CLEANED_445MB",
            "chemistry_nominal": "A123 LFP APR18650M1A",
            "status": "CLEANED_DERIVED_445MB_AUDITED",
            "independent_cells": mit_stats.retained_cells,
            "total_records": mit_stats.retained_rows,
            "diag_records": mit_stats.retained_rows,
            "eol80_cells": mit_stats.eol80_cells_5consec,
            "nominal_q_ah": "1.10",
            "has_quick_diagnostic_proxy": True,
            "source_origin": f"outputs/phase1/model_ready_all_sources.parquet (quarantined {mit_stats.quarantined_spike_rows} >1.08 spikes; masked {mit_stats.zero_ir_rows_masked} IR==0 rows)",
        },
        {
            "cohort": "JU325_JOULE_RPT",
            "chemistry_nominal": "Multi-format Commercial RPT Archive (4 Q-tiers)",
            "status": "VERIFIED_LOCAL_ARCHIVE",
            "independent_cells": ju_stats.retained_cells,
            "total_records": ju_stats.retained_rows,
            "diag_records": ju_stats.retained_rows,
            "eol80_cells": ju_stats.eol80_cells,
            "nominal_q_ah": "0.1-3.3 (stratified)",
            "has_quick_diagnostic_proxy": True,
            "source_origin": "D:/Battery datasett/MIT Standford/ju325-osfstorage-archive.zip (RPT0.2C + RPT_HighC + Res_SS + Calendar_DateTime)",
        },
        {
            "cohort": "NASA_PCOE",
            "chemistry_nominal": "NASA 18650 Li-ion (4C / 24C / 43-44C)",
            "status": "VERIFIED_LOCAL_ARCHIVE",
            "independent_cells": nasa_stats.retained_cells,
            "total_records": nasa_stats.retained_rows,
            "diag_records": nasa_stats.retained_rows,
            "eol80_cells": nasa_stats.eol80_cells,
            "nominal_q_ah": "~2.00",
            "has_quick_diagnostic_proxy": True,
            "source_origin": "D:/Battery datasett/Battery dataset opensource code/Nasa-Battery-main.zip (Discharge + EIS Re/Rct)",
        },
        {
            "cohort": "EXTERNAL_CLAIMED_UNVERIFIED",
            "chemistry_nominal": "RWTH / PPL / Oxford OBDD1 / Physical E2W",
            "status": "NOT_PRESENT_LOCALLY_NEVER_FABRICATED",
            "independent_cells": 0,
            "total_records": 0,
            "diag_records": 0,
            "eol80_cells": 0,
            "nominal_q_ah": "N/A",
            "has_quick_diagnostic_proxy": False,
            "source_origin": "Verified absent from D:/Battery datasett; Stage 6 delivers HIL controller benchmark & protocol spec without synthetic field readings.",
        },
    ]

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(data_v2 / "a2_cohort_manifest.csv", index=False)

    # Repeatability & SOH statistics on JU325
    ju_rep_sd = ju_df["rpt_repeat_sd_ah"].dropna()
    ju_rep_rel = (ju_df["rpt_repeat_sd_ah"] / ju_df["q0_ah"]).dropna()

    summary = {
        "mit_445mb_audit": {
            "total_rows_raw": mit_stats.total_rows_raw,
            "total_cells_raw": mit_stats.total_cells_raw,
            "quarantined_spike_rows": mit_stats.quarantined_spike_rows,
            "quarantined_spike_cells": mit_stats.quarantined_spike_cells,
            "zero_ir_rows_masked": mit_stats.zero_ir_rows_masked,
            "zero_ir_cells_affected": mit_stats.zero_ir_cells_affected,
            "retained_rows": mit_stats.retained_rows,
            "retained_cells": mit_stats.retained_cells,
            "eol80_cells_5consec": mit_stats.eol80_cells_5consec,
            "soh_min_retained": mit_stats.soh_min_retained,
            "soh_max_retained": mit_stats.soh_max_retained,
        },
        "ju325_audit": {
            "raw_cells": ju_stats.raw_cells,
            "retained_cells": ju_stats.retained_cells,
            "retained_rows": ju_stats.retained_rows,
            "quarantined_rows": ju_stats.quarantined_rows,
            "eol80_cells": ju_stats.eol80_cells,
            "rpt02c_repeat_sd_ah_mean": float(ju_rep_sd.mean()),
            "rpt02c_repeat_sd_ah_median": float(ju_rep_sd.median()),
            "rpt02c_repeat_sd_rel_mean": float(ju_rep_rel.mean()),
            "rpt02c_repeat_sd_rel_p95": float(ju_rep_rel.quantile(0.95)),
            "tier_cell_counts": ju_df.groupby("protocol")["physical_cell_id"].nunique().to_dict(),
        },
        "nasa_audit": {
            "raw_cells": nasa_stats.raw_cells,
            "retained_cells": nasa_stats.retained_cells,
            "retained_rows": nasa_stats.retained_rows,
            "quarantined_rows": nasa_stats.quarantined_rows,
            "eol80_cells": nasa_stats.eol80_cells,
            "temp_cell_counts": nasa_df.groupby("protocol")["physical_cell_id"].nunique().to_dict(),
        },
        "xjtu_n_cells": int(xjtu.loc[~xjtu["is_quarantined"] & xjtu["event_code"].isin([0, 1]), "physical_cell_id"].nunique()),
        "calce_n_cells": int(calce.loc[~calce["is_quarantined"] & calce["event_code"].isin([0, 1]), "physical_cell_id"].nunique()),
    }
    with open(out_metrics / "stage0_cohort_audit.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = build_stage0_cohorts(Path(__file__).resolve().parents[2])
    print(json.dumps(res, indent=2))
