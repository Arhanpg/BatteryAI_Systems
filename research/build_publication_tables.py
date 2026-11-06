"""Create transparent CSV paper tables from verified lightweight outputs only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def save(out: Path, name: str, rows) -> dict:
    frame = pd.DataFrame(rows); path = out / name; frame.to_csv(path, index=False)
    return {"file": name, "rows": len(frame), "columns": list(frame.columns)}


def main():
    p = argparse.ArgumentParser(description="Generate publication CSVs without inventing missing results")
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "research" / "publication" / "final")
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True); manifest = []
    integrity = ROOT / "outputs" / "research" / "data_integrity"
    cells = pd.read_csv(integrity / "cell_audit_manifest.csv")
    manifest.append(save(args.output, "table_01_dataset_summary.csv", cells.groupby("source").agg(cells=("cell_id","count"), rows=("rows","sum"), eol_observed_cells=("eol_observed","sum")).reset_index()))
    manifest.append(save(args.output, "table_02_label_quality.csv", pd.read_csv(integrity / "label_distribution_by_cell.csv")))
    phase3 = pd.read_csv(ROOT / "outputs" / "research" / "phase3_summary" / "model_family_summary.csv")
    primary = phase3[phase3["label_mode"].eq("native") & phase3["availability_masks_included"].eq(True)]
    manifest.append(save(args.output, "table_03_lodo_soh.csv", primary[primary["mode"].eq("zero_shot")]))
    manifest.append(save(args.output, "table_05_few_shot_results.csv", primary[primary["mode"].eq("few_shot")]))
    manifest.append(save(args.output, "table_10_rul_results.csv", primary[["source","mode","model","label_mode","availability_masks_included","test_rul_mae_mean","test_rul_count"]]))
    ablation = phase3[(phase3.model.eq("lstm")) & ((phase3.label_mode.ne("native")) | (~phase3.availability_masks_included))]
    manifest.append(save(args.output, "table_12_ablation_results.csv", ablation))
    baseline_rows=[]
    for file in (ROOT / "outputs" / "research" / "feature_baselines").glob("*/metrics.json"):
        d=json.loads(file.read_text())
        for result in d["selected"]: baseline_rows.append({"heldout_source":d["holdout_source"],"label_mode":d["label_mode"],"availability_masks_included":d["availability_masks_included"],"family":result["family"],"validation_soh_rmse":result["validation_soh_rmse"],"test_soh_mae":result["test_soh"]["mae"],"test_soh_rmse":result["test_soh"]["rmse"],"test_soh_r2":result["test_soh"]["r2"],"test_cells":result["test_soh_cell_bootstrap"]["independent_cells"]})
    manifest.append(save(args.output, "table_04_baseline_comparison.csv", baseline_rows))
    phase4_rows=[]; conformal=[]; ood=[]
    for path in sorted((ROOT / "outputs" / "phase4_research").glob("seed*/metrics.json")):
        d=json.loads(path.read_text()); seed=int(path.parent.name.removeprefix("seed"))
        for candidate in ("baseline_foundation","partial_robust_lstm"):
            for fraction, value in d[candidate].items(): phase4_rows.append({"seed":seed,"candidate":candidate,"telemetry_fraction":float(fraction),**{f"soh_{k}":v for k,v in value["soh"].items()},**{f"rul_{k}":v for k,v in value["rul"].items()}})
        conformal.append({"seed":seed,**d["full_telemetry_conformal"],"note":"Empirical full-input test coverage only; no domain-shift guarantee."})
        for source, value in d["ood"]["held_out_source_screening"].items(): ood.append({"seed":seed,"heldout_source":source,**value,"note":d["ood"]["claim_limit"]})
    manifest.append(save(args.output, "table_06_partial_telemetry.csv", phase4_rows))
    manifest.append(save(args.output, "table_07_conformal_calibration.csv", conformal))
    manifest.append(save(args.output, "table_08_ood_detection.csv", ood))
    deployment = ROOT / "outputs" / "phase5_research" / "seed11" / "comparison.csv"
    manifest.append(save(args.output, "table_11_deployment_comparison.csv", pd.read_csv(deployment) if deployment.exists() else [{"status":"MISSING: deployment benchmark not available"}]))
    # Tables not measured by this code are explicitly disclosed, not fabricated.
    selective = ROOT / "outputs" / "research" / "reliability" / "selective_prediction.csv"
    manifest.append(save(args.output, "table_09_selective_prediction.csv", pd.read_csv(selective) if selective.exists() else [{"status":"NOT_MEASURED", "reason":"Run run_selective_prediction.py first."}]))
    # Targeted post-audit studies are optional until their commands complete;
    # retain an explicit status row rather than manufacturing a result.
    lodo_partial = ROOT / "outputs" / "lodo_partial_telemetry" / "lodo_partial_summary.csv"
    manifest.append(save(args.output, "table_13_lodo_partial_telemetry.csv", pd.read_csv(lodo_partial) if lodo_partial.exists() else [{"status":"NOT_MEASURED", "reason":"Run research/run_lodo_partial_telemetry.py first."}]))
    grouped = ROOT / "outputs" / "research" / "reliability" / "grouped_conformal.json"
    manifest.append(save(args.output, "table_14_grouped_conformal.csv", pd.DataFrame([json.loads(grouped.read_text())]) if grouped.exists() else [{"status":"NOT_MEASURED", "reason":"Run evaluate_grouped_conformal.py first."}]))
    manifest.append(save(args.output, "table_15_selective_prediction.csv", pd.read_csv(selective) if selective.exists() else [{"status":"NOT_MEASURED", "reason":"Run run_selective_prediction.py first."}]))
    within = ROOT / "outputs" / "research" / "reliability" / "within_source_ood.csv"
    manifest.append(save(args.output, "table_16_within_source_ood.csv", pd.read_csv(within) if within.exists() else [{"status":"NOT_MEASURED", "reason":"Run run_within_source_ood.py first."}]))
    embedded = ROOT / "outputs" / "phase_mcu" / "final" / "embedded_resource_analysis.json"
    manifest.append(save(args.output, "table_17_embedded_feasibility.csv", pd.DataFrame([json.loads(embedded.read_text())]) if embedded.exists() else [{"status":"NOT_MEASURED", "reason":"Run deployment feasibility tools first."}]))
    (args.output / "tables_manifest.json").write_text(json.dumps({"aggregation":"source files preserve seed/run provenance; no unavailable metric was synthesized.","tables":manifest}, indent=2))
    print(json.dumps({"output":str(args.output),"tables":len(manifest)}, indent=2))


if __name__ == "__main__": main()
