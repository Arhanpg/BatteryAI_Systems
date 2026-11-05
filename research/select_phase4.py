"""Select a Phase 4 checkpoint by validation metric only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def best_validation_rmse(history: Path) -> float:
    with history.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError(f"Empty Phase 4 history: {history}")
    return min(float(row["validation_soh_rmse"]) for row in rows)


def main():
    p = argparse.ArgumentParser(description="Select Phase 4 partial-cycle model using validation SOH RMSE only")
    p.add_argument("--input", type=Path, default=ROOT / "outputs" / "phase4_research")
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "research" / "phase4_selection.json")
    args = p.parse_args(); candidates = []
    for directory in sorted(args.input.glob("seed*")):
        checkpoint, history, metrics, config = (directory / name for name in ("partial_robust_lstm.pt", "partial_training_history.csv", "metrics.json", "config.json"))
        if not all(path.exists() and path.stat().st_size > 0 for path in (checkpoint, history, metrics, config)):
            continue
        result = json.loads(metrics.read_text())
        settings = json.loads(config.read_text())
        candidates.append({
            "run": str(directory), "checkpoint": str(checkpoint), "seed": int(settings["seed"]),
            "validation_soh_rmse": best_validation_rmse(history),
            "foundation_checkpoint": result["foundation_checkpoint"],
        })
    if not candidates:
        raise RuntimeError("No complete Phase 4 seed outputs found. Run research\\run_phase4_multiseed.py first.")
    selected = min(candidates, key=lambda row: row["validation_soh_rmse"])
    result = {"selection_rule": "lowest validation SOH RMSE across Phase 4 seeds; test metrics were not used", "candidates": candidates, "selected": selected}
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
