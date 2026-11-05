"""Validation-selected, multi-seed Phase 3 paper tables.

Architecture selection is done exclusively on validation SOH RMSE. Held-out
test results are summarized only after that selection is frozen.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description="Summarize multi-seed LODO research experiments without test-based selection")
    p.add_argument("--input", type=Path, default=ROOT / "outputs" / "phase3_research")
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "research" / "phase3_summary")
    p.add_argument("--required-seeds", type=int, default=5)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in args.input.glob("lodo_*/metrics.json"):
        d = json.loads(path.read_text())
        rows.append({
            "run": str(path.parent), "source": d["holdout_source"], "mode": d["mode"], "model": d["model"],
            "seed": d["seed"], "label_mode": d.get("label_mode", "native"), "availability_masks_included": d.get("availability_masks_included", True),
            "validation_soh_rmse": d["validation_soh"]["rmse"], "validation_soh_mae": d["validation_soh"]["mae"],
            "test_soh_mae": d["test_soh"]["mae"], "test_soh_rmse": d["test_soh"]["rmse"],
            "test_rul_mae_cycles": d["test_rul"]["mae"], "test_rul_count": d["test_rul"]["count"],
        })
    if not rows:
        raise RuntimeError("No research metrics found. Run the multi-seed commands first.")
    runs = pd.DataFrame(rows)
    group = ["source", "mode", "model", "label_mode", "availability_masks_included"]
    summary = runs.groupby(group).agg(
        seeds=("seed", "nunique"), validation_soh_rmse_mean=("validation_soh_rmse", "mean"), validation_soh_rmse_std=("validation_soh_rmse", "std"),
        test_soh_mae_mean=("test_soh_mae", "mean"), test_soh_mae_std=("test_soh_mae", "std"),
        test_soh_rmse_mean=("test_soh_rmse", "mean"), test_soh_rmse_std=("test_soh_rmse", "std"),
        test_rul_mae_mean=("test_rul_mae_cycles", "mean"), test_rul_count=("test_rul_count", "mean"),
    ).reset_index()
    # The paper's primary selection population is native labels with availability
    # masks. Every other condition is an ablation/sensitivity analysis.
    primary = summary[(summary.label_mode == "native") & (summary.availability_masks_included)]
    selected = primary.sort_values("validation_soh_rmse_mean").groupby(["source", "mode"], as_index=False).first()
    selected["selection_rule"] = "lowest mean validation SOH RMSE across seeds; test metrics were not consulted"
    completeness = summary.assign(seed_complete=lambda x: x.seeds.ge(args.required_seeds))
    runs.to_csv(args.output / "all_runs.csv", index=False)
    summary.to_csv(args.output / "model_family_summary.csv", index=False)
    selected.to_csv(args.output / "validation_selected_models.csv", index=False)
    completeness.to_csv(args.output / "seed_completeness.csv", index=False)
    text = ["# Phase 3 research summary", "", "Model family selection is based **only** on mean validation SOH RMSE across seeds. Test metrics appear after selection.", ""]
    for _, row in selected.iterrows():
        text.append(f"- {row.source} / {row['mode']}: {row.model.upper()} selected by validation RMSE {row.validation_soh_rmse_mean:.4f}; post-selection test MAE {row.test_soh_mae_mean:.4f} ± {row.test_soh_mae_std:.4f} across seeds.")
    text.extend(["", "RUL metrics use only sequences whose end-of-life was observed. They must not be generalized to censored cells."])
    (args.output / "README.md").write_text("\n".join(text))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
