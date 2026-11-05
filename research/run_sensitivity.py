"""Controlled label and missingness ablations for the research paper."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def execute(command, dry):
    print(" ".join(command))
    if not dry:
        subprocess.run(command, cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description="Run source-leakage and label-definition sensitivity experiments")
    p.add_argument("--seeds", default="11,22,33,44,55")
    p.add_argument("--epochs", type=int, default=50); p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--bootstrap-repeats", type=int, default=1000); p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    # Keep architecture/protocol fixed. The first block removes availability
    # masks; the second harmonises SOH labels. Neither uses test data for choice.
    for source in ("CALCE", "MIT", "XJTU"):
        for seed in args.seeds.split(","):
            common = [sys.executable, "-B", str(ROOT / "run_phase3.py"), "--holdout-source", source, "--model", "lstm", "--mode", "zero_shot", "--seed", seed,
                      "--epochs", str(args.epochs), "--batch-size", str(args.batch_size), "--bootstrap-repeats", str(args.bootstrap_repeats)]
            execute(common + ["--no-include-availability-masks"], args.dry_run)
            execute(common + ["--label-mode", "relative_early"], args.dry_run)


if __name__ == "__main__":
    main()
