"""Create a versioned, reviewable final-data decision package.

This program never alters Phase 1 data.  It reconciles the model-ready rows,
per-source extracted parts and source archive inventory, then creates a
*conditional* manifest.  A human must provide source documentation before a
cell can be marked scientifically confirmed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "outputs" / "phase1" / "model_ready_all_sources.csv"
PARTS = ROOT / "outputs" / "phase1" / "parts"
INVENTORY = ROOT / "outputs" / "phase1" / "inventory.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def part_for(source: str, cell_id: str) -> Path | None:
    stem = str(cell_id).split(":")[-1]
    candidates = list((PARTS / source).glob(f"{stem}.parquet"))
    return candidates[0] if candidates else None


def part_summary(path: Path | None) -> dict:
    if path is None:
        return {"part_file": None, "part_rows": 0, "part_capacity_min_ah": np.nan,
                "part_capacity_max_ah": np.nan, "part_cycle_monotonic": None}
    try:
        frame = pd.read_parquet(path)
        cap_col = next((c for c in ("discharge_capacity_ah", "capacity_ah", "capacity") if c in frame), None)
        cyc_col = next((c for c in ("cycle_index", "cycle", "Cycle_Index") if c in frame), None)
        cap = pd.to_numeric(frame[cap_col], errors="coerce") if cap_col else pd.Series(dtype=float)
        cyc = pd.to_numeric(frame[cyc_col], errors="coerce") if cyc_col else pd.Series(dtype=float)
        return {"part_file": str(path.relative_to(ROOT)), "part_rows": int(len(frame)),
                "part_capacity_min_ah": float(cap.min()) if len(cap) else np.nan,
                "part_capacity_max_ah": float(cap.max()) if len(cap) else np.nan,
                "part_cycle_monotonic": bool(cyc.is_monotonic_increasing and not cyc.duplicated().any()) if len(cyc) else None}
    except Exception as exc:  # evidence report must survive optional parquet backend failures
        return {"part_file": str(path.relative_to(ROOT)), "part_rows": 0, "part_read_error": type(exc).__name__,
                "part_capacity_min_ah": np.nan, "part_capacity_max_ah": np.nan, "part_cycle_monotonic": None}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build non-destructive final dataset review artifacts")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "research" / "data_integrity" / "final_audit")
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.data, low_memory=False)
    inv = pd.read_csv(INVENTORY) if INVENTORY.exists() else pd.DataFrame()
    records, high = [], []
    for (source, cell), group in frame.groupby(["source", "cell_id"], sort=True):
        group = group.sort_values("cycle_index")
        cap = pd.to_numeric(group.discharge_capacity_ah, errors="coerce")
        soh = pd.to_numeric(group.soh, errors="coerce")
        part = part_summary(part_for(source, cell))
        family = "A123" if "A123" in cell else ("Batch-6" if "Batch-6" in str(group.protocol.iloc[0]) else "aging_candidate")
        review = []
        if family == "A123": review.append("protocol_role_unverified")
        if family == "Batch-6": review.append("batch6_capacity_semantics_unverified")
        if (soh > 1.30).any(): review.append("soh_above_130pct_requires_label_review")
        if not group.cycle_index.is_monotonic_increasing or group.cycle_index.duplicated().any(): review.append("cycle_order_review")
        if part.get("part_cycle_monotonic") is False: review.append("extracted_part_cycle_order_review")
        decision = "PENDING_SOURCE_SEMANTIC_REVIEW" if review else "PROVISIONALLY_INCLUDED_EXISTING_PHASE1_CONTRACT"
        row = {"source": source, "cell_id": cell, "protocol": str(group.protocol.iloc[0]), "family": family,
               "rows": int(len(group)), "source_file_count": int(group.source_file.nunique()),
               "source_member_count": int(group.source_member.nunique()), "cycle_start": int(group.cycle_index.min()),
               "cycle_end": int(group.cycle_index.max()), "capacity_min_ah": float(cap.min()), "capacity_median_ah": float(cap.median()),
               "capacity_max_ah": float(cap.max()), "soh_min": float(soh.min()), "soh_median": float(soh.median()),
               "soh_max": float(soh.max()), "label_bases": ";".join(sorted(group.soh_label_basis.astype(str).unique())),
               "existing_phase1_status": "included_model_ready", "recommended_final_status": decision,
               "review_reasons": ";".join(review) if review else "none", **part}
        records.append(row)
        if (soh > 1.30).any():
            out = group.loc[soh > 1.30, ["source", "cell_id", "protocol", "cycle_index", "discharge_capacity_ah", "soh", "soh_label_basis", "source_file", "source_member"]].copy()
            out["review_reason"] = "SOH above 1.30 is a review flag, not automatic corruption"
            high.append(out)
    cells = pd.DataFrame(records)
    cells.to_csv(args.output / "final_cell_inclusion_manifest.csv", index=False)
    cells[cells.source.eq("CALCE")].to_csv(args.output / "calce_reconstruction.csv", index=False)
    cells[cells.family.eq("A123")].to_csv(args.output / "a123_inclusion_decisions.csv", index=False)
    cells[cells.family.eq("Batch-6")].to_csv(args.output / "xjtu_batch6_review.csv", index=False)
    pd.concat(high, ignore_index=True).to_csv(args.output / "high_soh_outlier_review.csv", index=False) if high else pd.DataFrame().to_csv(args.output / "high_soh_outlier_review.csv", index=False)
    archive_by_source = inv.groupby("source").agg(archive_count=("archive", "nunique"), member_count=("member", "count")).reset_index().to_dict("records") if len(inv) else []
    manifest = {"dataset_version": "v004_candidate_not_frozen", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "model_ready_path": str(args.data), "model_ready_sha256": sha256(args.data), "rows": int(len(frame)),
                "cells": int(frame.cell_id.nunique()), "source_rows": {k:int(v) for k,v in frame.source.value_counts().items()},
                "source_archives": archive_by_source,
                "immutability": "No source data, Phase 1 part, label, split, or model-ready record was edited by this audit.",
                "freeze_status": "NOT_FROZEN_PENDING_ORIGINAL_DATASET_PROTOCOL_REVIEW",
                "required_before_freeze": ["Resolve A123 protocol roles from primary documentation", "Resolve XJTU Batch-6 denominator and protocol semantics", "Resolve every flagged high-SOH label definition", "Record an explicit include/exclude decision per cell"]}
    (args.output / "final_dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    pending = int(cells.recommended_final_status.ne("PROVISIONALLY_INCLUDED_EXISTING_PHASE1_CONTRACT").sum())
    decision = "# Final data-quality decision\n\n**Decision: CONDITIONAL — DATASET NOT FROZEN.**\n\n"
    decision += f"The existing Phase 1 dataset remains intact ({len(frame):,} records / {len(cells)} cells). {pending} cells require source-semantic review. "
    decision += "This package provides traceability and comparison to saved extraction parts; it is not an independent raw-archive reconstruction. Do not rerun confirmatory experiments on a new dataset version until primary source documentation has been reviewed and decisions are recorded.\n"
    (args.output / "final_data_quality_decision.md").write_text(decision)
    print(json.dumps({"rows": len(frame), "cells": len(cells), "pending_semantic_review_cells": pending, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
