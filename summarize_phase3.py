"""Create a reproducible comparison of all completed Phase 3 experiments."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs" / "phase3"
OUT = ROOT / "outputs" / "phase3_summary"


def main():
    rows=[]
    for metrics_path in sorted(SOURCE.glob("*/metrics.json")):
        d=json.loads(metrics_path.read_text())
        rows.append({
            "holdout_source":d["holdout_source"], "mode":d["mode"], "model":d["model"],
            "test_soh_mae":d["test_soh"]["mae"], "test_soh_rmse":d["test_soh"]["rmse"], "test_soh_r2":d["test_soh"]["r2"],
            "test_rul_mae_cycles":d["test_rul"]["mae"], "test_rul_rmse_cycles":d["test_rul"]["rmse"], "test_rul_r2":d["test_rul"]["r2"],
            "coverage_95":d["conformal"]["test_95_coverage"], "mean_interval_width":d["conformal"]["mean_interval_width"],
            "base_epochs":d["base_epochs"], "adapt_epochs":d["adapt_epochs"], "output":str(metrics_path.parent),
        })
    result=pd.DataFrame(rows).sort_values(["holdout_source","mode","test_soh_mae"])
    if len(result)!=12: raise RuntimeError(f"Expected 12 Phase 3 results, found {len(result)}")
    OUT.mkdir(parents=True,exist_ok=True); result.to_csv(OUT/"phase3_comparison.csv",index=False)
    zero=result[result["mode"].eq("zero_shot")].sort_values("test_soh_mae").groupby("holdout_source",as_index=False).first()
    few=result[result["mode"].eq("few_shot")].sort_values("test_soh_mae").groupby("holdout_source",as_index=False).first()
    lines=["# Phase 3 outcome", "", "## Best SOH result by protocol", ""]
    for label,frame in [("Zero-shot",zero),("Few-shot adaptation",few)]:
        lines.extend([f"### {label}", ""])
        for _,r in frame.iterrows():
            lines.append(f"- {r.holdout_source}: {r.model.upper()} SOH MAE {r.test_soh_mae:.4f}, RUL MAE {r.test_rul_mae_cycles:.1f} cycles, 95% coverage {r.coverage_95:.1%}.")
        lines.append("")
    lines.extend(["## Decision", "", "- Phase 3 execution is complete: all 12 specified experiments produced metrics.", "- A single universal cross-domain model was not established. Treat few-shot results as a labelled-customer-pilot simulation, not zero-telemetry deployment proof.", "- Do not progress any model to automated safety or warranty decisions without real pack telemetry and calibrated field validation."])
    (OUT/"phase3_outcome.md").write_text("\n".join(lines),encoding="utf-8")
    print(result.to_string(index=False))


if __name__ == "__main__": main()
