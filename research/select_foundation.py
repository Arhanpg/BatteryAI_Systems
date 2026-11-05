"""Select one foundation checkpoint using validation RMSE only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description="Select Phase 3 foundation checkpoint from validation metrics")
    p.add_argument("--input", type=Path, default=ROOT / "outputs" / "phase3_research")
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "research" / "foundation_selection.json")
    args = p.parse_args(); candidates = []
    for metrics_path in args.input.glob("foundation_mixed_lstm_*/metrics.json"):
        d = json.loads(metrics_path.read_text())
        candidates.append({"run": str(metrics_path.parent), "checkpoint": str(metrics_path.parent / "foundation_lstm_selected.pt"),
                           "seed": d["seed"], "validation_soh_rmse": d["validation_soh"]["rmse"], "test_soh": d["test_soh"]})
    if not candidates:
        raise RuntimeError("No five-seed foundation metrics found")
    chosen = min(candidates, key=lambda x: x["validation_soh_rmse"])
    result = {"selection_rule": "lowest validation SOH RMSE; test metrics were not used", "candidates": candidates, "selected": chosen}
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
