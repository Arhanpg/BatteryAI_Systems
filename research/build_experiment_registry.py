"""Build a non-destructive registry of completed, incomplete and failed runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1024 * 1024): h.update(b)
    return h.hexdigest()


def state(directory: Path, expected: tuple[str, ...]) -> tuple[str, str]:
    missing = [name for name in expected if not (directory / name).exists() or (directory / name).stat().st_size == 0]
    return ("COMPLETED", "") if not missing else ("INTERRUPTED", "missing: " + ", ".join(missing))


def read_json(path: Path) -> dict:
    try: return json.loads(path.read_text())
    except (OSError, ValueError): return {}


def main():
    p = argparse.ArgumentParser(description="Generate auditable experiment registry from existing output directories")
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "experiments" / "experiment_registry.csv")
    args = p.parse_args(); rows = []
    groups = [("phase3_lodo", ROOT / "outputs" / "phase3_research", ("config.json", "metrics.json", "final.pt", "test_predictions.csv")),
              ("phase3_foundation", ROOT / "outputs" / "phase3_research", ("config.json", "metrics.json", "foundation_lstm_selected.pt", "test_predictions.csv")),
              ("phase4_reliability", ROOT / "outputs" / "phase4_research", ("config.json", "metrics.json", "partial_robust_lstm.pt", "safety_decisions.csv")),
              ("lodo_partial_telemetry", ROOT / "outputs" / "lodo_partial_telemetry", ("config.json", "metrics.json", "baseline_lstm.pt", "partial_robust_lstm.pt", "predictions.csv")),
              ("phase5_deployment", ROOT / "outputs" / "phase5_research", ("config.json", "deployment_report.json", "comparison.csv"))]
    commit = "unknown"
    try:
        import subprocess
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception: pass
    for family, base, expected in groups:
        if not base.exists(): continue
        candidates = base.glob("**/metrics.json") if "phase5" not in family else base.glob("**/deployment_report.json")
        for metrics in candidates:
            directory = metrics.parent; config = read_json(directory / "config.json"); result = read_json(metrics)
            if family == "phase3_lodo" and not directory.name.startswith("lodo_"): continue
            if family == "phase3_foundation" and not directory.name.startswith("foundation_"): continue
            # Ignore old smoke paths in publication registry, but disclose them as exploratory elsewhere.
            if "smoke" in str(directory).lower(): continue
            status, reason = state(directory, expected)
            run_id = hashlib.sha256(str(directory.relative_to(ROOT)).encode()).hexdigest()[:16]
            checkpoint = None
            for candidate in (directory / "final.pt", directory / "foundation_lstm_selected.pt", directory / "partial_robust_lstm.pt", directory / "baseline_lstm.pt"):
                if candidate.exists():
                    checkpoint = str(candidate.relative_to(ROOT)); break
            rows.append({"run_id": run_id, "experiment_family": family, "dataset_version": config.get("data", config.get("evaluation_data", "unknown")),
                "model_name": config.get("model", "foundation_lstm" if family == "phase3_foundation" else "partial_robust_lstm" if family in {"phase4_reliability", "lodo_partial_telemetry"} else "deployment"),
                "heldout_source": result.get("holdout_source"), "evaluation_mode": result.get("mode"), "seed": result.get("seed", config.get("seed")),
                "telemetry_condition": config.get("fractions"), "label_definition": result.get("label_mode", config.get("label_mode")),
                "config_hash": file_hash(directory / "config.json") if (directory / "config.json").exists() else None, "code_commit": commit,
                "start_time": None, "end_time": None, "status": status, "metrics_path": str(metrics.relative_to(ROOT)),
                "predictions_path": str((directory / "test_predictions.csv").relative_to(ROOT)) if (directory / "test_predictions.csv").exists() else None,
                "checkpoint_path": checkpoint,
                "failure_reason": reason})
    args.output.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).sort_values(["experiment_family", "heldout_source", "seed"], na_position="last").to_csv(args.output, index=False)
    summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "registry": str(args.output), "runs": len(rows),
               "status_counts": pd.Series([r["status"] for r in rows]).value_counts().to_dict()}
    (args.output.parent / "experiment_registry_summary.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))


if __name__ == "__main__": main()
