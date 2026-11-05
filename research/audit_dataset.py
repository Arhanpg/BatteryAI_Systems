"""Stage 1: forensic, traceable audit of the Phase 1 model-ready dataset.

The script never edits raw data. It creates evidence tables and a manifest for
the current research-clean contract. Scientific exclusions remain decisions for
the documented protocol, not automatic convenience filters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "outputs" / "phase1" / "model_ready_all_sources.csv"
REQUIRED = {"source", "cell_id", "protocol", "cycle_index", "discharge_capacity_ah", "soh", "soh_label_basis", "split", "eol_observed", "rul_cycles", "source_file", "source_member"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(4 * 1024 * 1024): h.update(block)
    return h.hexdigest()


def q(values, n):
    return float(values.quantile(n)) if len(values) else np.nan


def main():
    p = argparse.ArgumentParser(description="Build auditable cell/record-level quality evidence from Phase 1 data")
    p.add_argument("--data", type=Path, default=DEFAULT); p.add_argument("--chunksize", type=int, default=50000)
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "research" / "data_integrity")
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if not args.data.exists(): raise FileNotFoundError(f"Required model-ready dataset missing: {args.data}")
    columns = set(pd.read_csv(args.data, nrows=1).columns)
    missing = REQUIRED - columns
    if missing: raise ValueError(f"Dataset schema missing required columns: {sorted(missing)}")
    cell_rows, quality_rows, raw_rows = [], [], []
    total = 0
    for chunk in pd.read_csv(args.data, chunksize=args.chunksize, low_memory=False):
        total += len(chunk)
        for (source, cell), g in chunk.groupby(["source", "cell_id"], sort=False):
            cap = pd.to_numeric(g.discharge_capacity_ah, errors="coerce")
            soh = pd.to_numeric(g.soh, errors="coerce")
            cycle = pd.to_numeric(g.cycle_index, errors="coerce")
            eol = pd.to_numeric(g.eol_cycle, errors="coerce")
            rul = pd.to_numeric(g.rul_cycles, errors="coerce")
            # Negative RUL after EOL is expected for this dataset contract.
            # Only a negative value at/before a recorded EOL is inconsistent.
            record_flags = pd.DataFrame({
                "nonfinite_capacity": ~np.isfinite(cap), "nonpositive_capacity": cap <= 0,
                "nonfinite_soh": ~np.isfinite(soh), "soh_below_zero": soh < 0, "soh_above_130pct": soh > 1.30,
                "duplicate_cycle": cycle.duplicated(keep=False),
                "negative_rul_before_or_at_eol": (rul < 0) & eol.notna() & (cycle <= eol),
            })
            flagged = record_flags.any(axis=1)
            quality_rows.append(pd.DataFrame({"source": source, "cell_id": cell, "cycle_index": cycle, "row_index_in_chunk": g.index,
                **{name: record_flags[name].to_numpy() for name in record_flags}, "warning_any": flagged.to_numpy()}))
            raw_rows.append({"source": source, "cell_id": cell, "rows": len(g), "source_files": ";".join(sorted(g.source_file.astype(str).unique())),
                             "source_members": int(g.source_member.astype(str).nunique())})
    flags = pd.concat(quality_rows, ignore_index=True)
    # Aggregate raw-derived quality evidence over complete cells. The full input
    # is read again here to keep the first pass chunk-memory bounded.
    full = pd.read_csv(args.data, low_memory=False)
    for (source, cell), g in full.groupby(["source", "cell_id"], sort=False):
        cap = pd.to_numeric(g.discharge_capacity_ah, errors="coerce"); soh = pd.to_numeric(g.soh, errors="coerce")
        cycle = pd.to_numeric(g.cycle_index, errors="coerce")
        expected_monotonic = bool(cycle.is_monotonic_increasing and not cycle.duplicated().any())
        family = "CS2" if ":CS2_" in cell else ("CX2" if ":CX2_" in cell else ("A123" if ":A123_" in cell else "other"))
        nominal = {"CS2": 1.10, "CX2": 1.35}.get(family)
        warnings = []
        if not expected_monotonic: warnings.append("cycle_order_or_duplicate")
        if (cap <= 0).any(): warnings.append("nonpositive_capacity")
        if (soh < 0).any() or (soh > 1.30).any(): warnings.append("soh_outside_review_range")
        if family == "A123": warnings.append("characterisation_protocol_review_required")
        cell_rows.append({"source": source, "cell_id": cell, "protocol": str(g.protocol.iloc[0]), "family": family, "rows": len(g),
            "cycle_min": int(cycle.min()), "cycle_max": int(cycle.max()), "cycles_monotonic_unique": expected_monotonic,
            "capacity_min_ah": float(cap.min()), "capacity_median_ah": float(cap.median()), "capacity_max_ah": float(cap.max()),
            "capacity_iqr_ah": float(q(cap,.75)-q(cap,.25)), "nominal_capacity_ah": nominal,
            "soh_min": float(soh.min()), "soh_median": float(soh.median()), "soh_max": float(soh.max()),
            "soh_label_bases": ";".join(sorted(g.soh_label_basis.astype(str).unique())), "eol_observed": bool(g.eol_observed.any()),
            "split": ";".join(sorted(g.split.astype(str).unique())), "source_file": str(g.source_file.iloc[0]),
            "source_members": int(g.source_member.astype(str).nunique()), "inclusion_status": "included_model_ready",
            "warnings": ";".join(warnings) if warnings else "none"})
    cells = pd.DataFrame(cell_rows).sort_values(["source", "cell_id"])
    exclusions = full.loc[~full.qc_included_model_ready.astype(bool), ["source", "cell_id", "source_file", "source_member", "qc_exclusion_reason"]].drop_duplicates()
    label = cells[["source", "cell_id", "protocol", "rows", "soh_min", "soh_median", "soh_max", "soh_label_bases", "eol_observed"]]
    capacity = cells[["source", "cell_id", "family", "capacity_min_ah", "capacity_median_ah", "capacity_max_ah", "nominal_capacity_ah", "warnings"]]
    cells.to_csv(args.output / "cell_audit_manifest.csv", index=False); flags.to_csv(args.output / "record_quality_audit.csv", index=False)
    label.to_csv(args.output / "label_distribution_by_cell.csv", index=False); exclusions.to_csv(args.output / "dataset_exclusions.csv", index=False)
    capacity.to_csv(args.output / "capacity_unit_audit.csv", index=False)
    manifest = {"dataset_role": "research_clean", "raw_evidence_location": str(ROOT / "outputs" / "phase1" / "parts"), "model_ready_dataset": str(args.data),
        "sha256": sha256(args.data), "rows": int(len(full)), "cells": int(full.cell_id.nunique()), "sources": full.source.value_counts().to_dict(),
        "schema_columns": list(full.columns), "audit_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inclusion_rule": "Existing Phase 1 model-ready QC contract; audit flags are warnings/review evidence unless listed as a documented exclusion.",
        "known_limit": "This audit validates extracted/model-ready evidence. Raw archive re-parsing is a separate controlled Phase 1 rerun."}
    (args.output / "clean_dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    summary = {"rows": int(len(full)), "cells": int(len(cells)), "source_cells": cells.source.value_counts().to_dict(),
               "flagged_records": int(flags.warning_any.sum()), "cells_with_warnings": int((cells.warnings != "none").sum()),
               "exclusion_rows_retained_in_model_ready": int(len(exclusions))}
    (args.output / "label_audit.json").write_text(json.dumps({"summary": summary, "manifest": manifest}, indent=2))
    reports = ROOT / "reports"; reports.mkdir(exist_ok=True)
    (reports / "data_quality_report.md").write_text("# Data quality report\n\n" + "\n".join(f"- {k}: {v}" for k,v in summary.items()) + "\n\nWarnings are review prompts, not automatic evidence of corruption. CALCE A123 entries are explicitly marked for characterisation-protocol review.\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
