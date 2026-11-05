"""Trace source-archive provenance without silently reparsing or changing data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description="Create CALCE/XJTU/MIT protocol-review evidence from Phase 1 provenance")
    p.add_argument("--inventory", type=Path, default=ROOT / "outputs" / "phase1" / "inventory.csv")
    p.add_argument("--cell-audit", type=Path, default=ROOT / "outputs" / "research" / "data_integrity" / "cell_audit_manifest.csv")
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "research" / "data_integrity" / "raw_source_audit")
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(args.inventory); cells = pd.read_csv(args.cell_audit)
    archive_summary = inv.groupby("source").agg(archives=("archive", "nunique"), members=("member", "size"), bytes=("member_bytes", "sum")).reset_index()
    calce = cells[cells.source.eq("CALCE")].copy()
    calce["review_class"] = "cycling_candidate"
    calce.loc[calce.cell_id.str.contains("A123", na=False), "review_class"] = "A123_characterisation_or_drive_protocol_review"
    xjtu = cells[cells.source.eq("XJTU")].copy()
    xjtu["review_class"] = "standard_XJTU_review"
    xjtu.loc[xjtu.protocol.str.contains("Batch-6", case=False, na=False), "review_class"] = "Batch-6_semantics_and_nominal_capacity_review"
    mit = cells[cells.source.eq("MIT")].copy(); mit["review_class"] = "MIT_summary_QDischarge_contract"
    calce.to_csv(args.output / "calce_protocol_audit.csv", index=False); xjtu.to_csv(args.output / "xjtu_protocol_audit.csv", index=False); mit.to_csv(args.output / "mit_protocol_audit.csv", index=False)
    archive_summary.to_csv(args.output / "archive_inventory_summary.csv", index=False)
    result = {"raw_provenance": "Phase 1 inventory.csv and per-row source_file/source_member fields", "archive_summary": archive_summary.to_dict(orient="records"),
              "calce_a123_cells_requiring_role_review": int(calce.review_class.str.contains("A123").sum()),
              "xjtu_batch6_cells_requiring_semantic_review": int(xjtu.review_class.str.contains("Batch-6").sum()),
              "limit": "This produces reproducible provenance and review queues. It does not substitute for consulting original dataset documentation or a controlled raw-archive re-extraction."}
    (args.output / "raw_source_audit.json").write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
