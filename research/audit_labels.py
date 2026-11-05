"""Audit native versus relative-early SOH labels by public source.

This addresses whether CALCE's poor cross-source result is a true domain shift
or merely a target-definition mismatch. It does not overwrite Phase 1 labels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "outputs" / "phase1" / "model_ready_all_sources.csv"


def main():
    p = argparse.ArgumentParser(description="Audit SOH label consistency across CALCE, MIT and XJTU")
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "research" / "label_audit")
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    columns = ["source", "cell_id", "cycle_index", "discharge_capacity_ah", "soh", "soh_label_basis", "soh_nominal", "soh_relative_baseline", "nominal_capacity_ah"]
    frame = pd.read_csv(args.data, usecols=lambda c: c in columns, low_memory=False)
    rows = []
    for (source, cell), g in frame.groupby(["source", "cell_id"], sort=False):
        g = g.sort_values("cycle_index").copy()
        cap = g.discharge_capacity_ah.replace([np.inf, -np.inf], np.nan)
        early = cap.dropna().iloc[:10]
        base = float(np.median(early)) if len(early) else np.nan
        if not np.isfinite(base) or base <= 0:
            continue
        g["relative_early_soh"] = cap / base
        g["native_minus_relative_early"] = g.soh - g.relative_early_soh
        rows.append(g)
    audited = pd.concat(rows, ignore_index=True)
    summary = audited.groupby("source").agg(
        rows=("cell_id", "size"), cells=("cell_id", "nunique"), native_mean=("soh", "mean"), native_std=("soh", "std"),
        relative_early_mean=("relative_early_soh", "mean"), relative_early_std=("relative_early_soh", "std"),
        label_difference_mae=("native_minus_relative_early", lambda x: float(np.mean(np.abs(x)))),
        label_difference_bias=("native_minus_relative_early", "mean"),
    ).reset_index()
    basis = audited.groupby(["source", "soh_label_basis"], dropna=False).size().rename("rows").reset_index()
    summary.to_csv(args.output / "source_label_summary.csv", index=False)
    basis.to_csv(args.output / "label_basis_counts.csv", index=False)
    # Small, inspectable audit table; the full source dataset remains unchanged.
    audited[["source", "cell_id", "cycle_index", "soh", "relative_early_soh", "native_minus_relative_early"]].to_csv(args.output / "per_cycle_label_comparison.csv", index=False)
    result = {
        "purpose": "Target-definition sensitivity audit; not a claim that relative-early is the correct universal SOH label.",
        "data": str(args.data), "sources": summary.to_dict(orient="records"),
        "next_experiment": "Run matched LODO experiments with --label-mode native and --label-mode relative_early. If CALCE improves only after harmonisation, report label definition as a confound rather than calling it pure domain shift.",
    }
    (args.output / "label_audit.json").write_text(json.dumps(result, indent=2))
    (args.output / "README.md").write_text("# Label audit\n\nThis audit compares the existing Phase 1 SOH target against a per-cell relative-to-first-ten-cycles target. It does not replace labels automatically. Use it to motivate the controlled `--label-mode` sensitivity experiment.\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
