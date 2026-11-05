"""Launch the preregistered primary Phase 3 multi-seed grid."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_directory(source: str, mode: str, model: str, seed: str) -> Path:
    return ROOT / "outputs" / "phase3_research" / f"lodo_{source}_{mode}_{model}_native_masks_seed{seed}"


def completed(path: Path, source: str, mode: str, model: str, seed: str) -> bool:
    """Return true only for a structurally complete run with matching identity."""
    metrics, config, checkpoint, predictions = (path / name for name in ("metrics.json", "config.json", "final.pt", "test_predictions.csv"))
    if not all(item.exists() and item.stat().st_size > 0 for item in (metrics, config, checkpoint, predictions)):
        return False
    try:
        recorded = json.loads(metrics.read_text())
        return (recorded.get("holdout_source") == source and recorded.get("mode") == mode
                and recorded.get("model") == model and int(recorded.get("seed")) == int(seed)
                and recorded.get("label_mode") == "native" and recorded.get("availability_masks_included") is True)
    except (ValueError, OSError, TypeError):
        return False


def main():
    p = argparse.ArgumentParser(description="Run 5-seed LODO LSTM/GRU grid with cell-level evaluation")
    p.add_argument("--seeds", default="11,22,33,44,55")
    p.add_argument("--epochs", type=int, default=50); p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--modes", default="zero_shot,few_shot")
    p.add_argument("--sources", default="CALCE,MIT,XJTU")
    p.add_argument("--models", default="lstm,gru")
    p.add_argument("--bootstrap-repeats", type=int, default=1000)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                   help="Skip only completed outputs matching this primary protocol (default: true).")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    grid = [(s, m, mode, seed) for s in args.sources.split(",") for mode in args.modes.split(",") for m in args.models.split(",") for seed in args.seeds.split(",")]
    skipped = sum(completed(run_directory(s, mode, m, seed), s, mode, m, seed) for s, m, mode, seed in grid)
    print(f"Primary grid: {len(grid)} runs; {skipped} complete, {len(grid)-skipped} pending. Selection is validation-only; each run has cell bootstrap CIs.")
    for source, model, mode, seed in grid:
        output = run_directory(source, mode, model, seed)
        if args.resume and completed(output, source, mode, model, seed):
            print(f"SKIP complete: {output.name}")
            continue
        command = [sys.executable, "-B", str(ROOT / "run_phase3.py"), "--holdout-source", source, "--model", model, "--mode", mode, "--seed", seed,
                   "--epochs", str(args.epochs), "--batch-size", str(args.batch_size), "--bootstrap-repeats", str(args.bootstrap_repeats)]
        print(" ".join(command))
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
