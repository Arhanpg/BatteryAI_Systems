"""Stage 1 end-to-end Gate A-E build runner for verified XJTU and CALCE raw archives."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from ..eval.splits import build_frozen_splits
from .calce_arbin_cadex import ingest_calce_arbin_archives
from .common import DATA_V2_ROOT, DEFAULT_EXTERNAL_DATA_ROOT, RESEARCH_DEV_ROOT, utc_now_iso, write_json
from .event_ontology import export_ontology_config
from .feature_admissibility import (
    CAUSAL_OPERATIONAL_FEATURES,
    run_source_identity_shortcut_diagnostic,
    validate_feature_admissibility,
)
from .identity import run_gate_a
from .target_policy import build_reference_targets, fit_same_cell_rate_bridge
from .xjtu_mat import ingest_all_xjtu


def run_stage1_pipeline(
    data_root: Path = DEFAULT_EXTERNAL_DATA_ROOT,
    out_dir: Path = DATA_V2_ROOT,
    reports_dir: Path = RESEARCH_DEV_ROOT / "reports",
    workers: int = 8,
    include_calce: bool = True,
) -> dict:
    """Execute Gates A-E over all available verified raw archives (never uses historic v1 outputs)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    export_ontology_config()

    # Gate A: Provenance & human verification manifest
    print("[Stage 1] Running Gate A provenance & identity scan...", flush=True)
    gate_a_summary = run_gate_a(data_root=data_root, out_dir=out_dir, reports_dir=reports_dir)
    prov_df = pd.read_parquet(out_dir / "provenance_manifest.parquet")

    # Gate B/C: Raw ingestion for verified XJTU (55 cells) & CALCE
    print("[Stage 1] Ingesting raw XJTU archives...", flush=True)
    xjtu_ev, xjtu_qc = ingest_all_xjtu(data_root=data_root, workers=workers)
    if include_calce:
        print("[Stage 1] Ingesting raw CALCE archives...", flush=True)
        calce_ev, calce_qc = ingest_calce_arbin_archives(data_root=data_root, workers=workers)
        events_df = pd.concat([xjtu_ev, calce_ev], ignore_index=True)
        qc_df = pd.concat([xjtu_qc, calce_qc], ignore_index=True)
    else:
        events_df = xjtu_ev
        qc_df = xjtu_qc
    print("[Stage 1] Computing Gate D reference targets & Gate E splits...", flush=True)

    # Gate D: Reference targets, same-cell rate bridge, and 5-consecutive-anchor EOL censoring
    xjtu_bridge = fit_same_cell_rate_bridge(events_df, "XJTU", "Batch-3", canonical_c=1.0)
    events_df, diag_df, cens_df = build_reference_targets(events_df, xjtu_bridge=xjtu_bridge)

    # Admissibility check on operational feature columns
    violations = validate_feature_admissibility(CAUSAL_OPERATIONAL_FEATURES)
    if violations:
        raise RuntimeError(f"Feature admissibility violation: {violations}")

    op_df = events_df[events_df.is_operational & (~events_df.is_quarantined)].copy().reset_index(drop=True)
    feat_cols = [
        "physical_cell_id",
        "source_family",
        "source_batch",
        "protocol_group_id" if "protocol_group_id" in op_df.columns else "source_batch",
        "cycle_index",
        "event_seq_index",
        "event_code",
        "delta_ah_dis_ah",
        "cum_ah_dis_ah",
        *CAUSAL_OPERATIONAL_FEATURES,
    ]
    # Attach protocol_group_id from provenance manifest
    pg_map = prov_df.set_index("physical_cell_id")["protocol_group_id"].to_dict()
    events_df["protocol_group_id"] = events_df["physical_cell_id"].map(pg_map).fillna(events_df["source_batch"])
    op_df["protocol_group_id"] = op_df["physical_cell_id"].map(pg_map).fillna(op_df["source_batch"])

    admissible_df = events_df[
        ["physical_cell_id", "source_family", "source_batch", "protocol_group_id", "cycle_index", "event_seq_index", "event_code", "delta_ah_dis_ah", "cum_ah_dis_ah", *CAUSAL_OPERATIONAL_FEATURES]
    ].copy()

    # Source/protocol separability audit on XJTU B4-B6 causal operational features
    xjtu_mixed_op = op_df[(op_df.source_family == "XJTU") & (op_df.source_batch.isin(["Batch-4", "Batch-5", "Batch-6"]))]
    shortcut_diag = run_source_identity_shortcut_diagnostic(
        xjtu_mixed_op,
        feature_cols=list(CAUSAL_OPERATIONAL_FEATURES),
        group_col="source_batch",
        cell_col="physical_cell_id",
    )

    # Persist canonical data_v2 outputs
    events_df.to_parquet(out_dir / "event_segments.parquet", index=False)
    diag_df.to_parquet(out_dir / "diagnostic_anchors.parquet", index=False)
    op_df.to_parquet(out_dir / "operational_observations.parquet", index=False)
    events_df[["physical_cell_id", "source_family", "source_batch", "cycle_index", "event_seq_index", "event_code", "is_diagnostic", "is_canonical_diag", "q_integrated_dis_ah", "q_ref_p0_ah", "q_ref0_ah", "soh_ref"]].to_parquet(
        out_dir / "reference_targets.parquet", index=False
    )
    admissible_df.to_parquet(out_dir / "admissible_features.parquet", index=False)
    cens_df.to_parquet(out_dir / "censoring_manifest.parquet", index=False)
    qc_df.to_csv(out_dir / "raw_manifests" / "capacity_integration_qc_flags.csv", index=False)

    # Gate E: Freeze cell-disjoint splits
    splits_summary = build_frozen_splits(prov_df, out_dir=out_dir / "splits")

    # Save master Gate summary JSON
    summary = {
        "created_at_utc": utc_now_iso(),
        "gate_a": gate_a_summary,
        "xjtu_rate_bridge_ah": {str(k): v for k, v in xjtu_bridge.items()},
        "event_counts": {str(k): int(v) for k, v in events_df.event_code.value_counts().sort_index().items()},
        "total_events": int(len(events_df)),
        "diagnostic_anchors": int(len(diag_df)),
        "operational_observations": int(len(op_df)),
        "quarantined_events": int(events_df.is_quarantined.sum()),
        "qc_gt1pct_flags": int(len(qc_df)),
        "censoring_summary": {
            "total_cells": int(len(cens_df)),
            "observed_eol_cells": int(cens_df.observed_eol.sum()),
            "termination_counts": cens_df.termination_code.value_counts().to_dict(),
        },
        "shortcut_diagnostic_xjtu_mixed": shortcut_diag,
        "splits": splits_summary["splits"],
    }
    write_json(out_dir / "stage1_gate_summary.json", summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Build EC-SSM v2 Gate A-E dataset.")
    p.add_argument("--data-root", type=Path, default=DEFAULT_EXTERNAL_DATA_ROOT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--skip-calce", action="store_true")
    args = p.parse_args()
    res = run_stage1_pipeline(data_root=args.data_root, workers=args.workers, include_calce=not args.skip_calce)
    print("Stage 1 build complete:", res["event_counts"], "total_events=", res["total_events"])


if __name__ == "__main__":
    main()
