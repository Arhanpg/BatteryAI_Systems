"""Validate hard data-contract invariants and emit an explicit Gate 1 decision."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description="Validate research-clean dataset invariants without changing data")
    p.add_argument("--data", type=Path, default=ROOT / "outputs" / "phase1" / "model_ready_all_sources.csv")
    p.add_argument("--audit", type=Path, default=ROOT / "outputs" / "research" / "data_integrity")
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "research" / "data_integrity" / "validation_gate.json")
    args = p.parse_args()
    d = pd.read_csv(args.data, usecols=["source", "cell_id", "cycle_index", "split", "soh", "eol_observed", "eol_cycle", "rul_cycles"], low_memory=False)
    cells = d[["source", "cell_id", "split"]].drop_duplicates()
    duplicate_cell_splits = cells.groupby(["source", "cell_id"]).split.nunique()
    duplicate_cycles = d.duplicated(["source", "cell_id", "cycle_index"]).sum()
    monotonic_failures = sum(not g.cycle_index.is_monotonic_increasing for _, g in d.groupby(["source", "cell_id"], sort=False))
    hard = {"missing_sources": sorted({"CALCE", "MIT", "XJTU"} - set(d.source.unique())),
            "cells_in_multiple_splits": int((duplicate_cell_splits > 1).sum()), "duplicate_source_cell_cycle_rows": int(duplicate_cycles),
            "nonmonotonic_cells": int(monotonic_failures), "nonfinite_or_negative_soh": int((d.soh.isna() | (d.soh < 0)).sum()),
            "negative_rul_at_or_before_eol": int(((d.rul_cycles < 0) & d.eol_observed & (d.cycle_index <= d.eol_cycle)).sum())}
    hard_pass = not any(bool(v) for v in hard.values())
    audit = json.loads((args.audit / "label_audit.json").read_text()) if (args.audit / "label_audit.json").exists() else {}
    outcome = {"gate": "Gate 1 — data integrity", "hard_checks": hard, "hard_checks_pass": hard_pass,
               "review_required": [f"SOH values above 1.30: {int((d.soh > 1.30).sum())} rows. These require source/label interpretation, not automatic deletion.",
                                   "CALCE A123 characterisation protocols require documented inclusion rationale before a confirmatory paper claim.",
                                   "XJTU Batch-6 cells require raw-source semantic audit before a claim that all shifts are electrochemical domain shift."],
               "audit_summary": audit.get("summary", {}),
               "decision": "CONDITIONAL_PASS" if hard_pass else "NO_GO",
               "decision_reason": "Hard split/order/schema invariants pass; protocol/label warnings remain mandatory research-review items." if hard_pass else "Hard data contract failure requires correction before confirmatory benchmark."}
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(outcome, indent=2)); print(json.dumps(outcome, indent=2))


if __name__ == "__main__": main()
