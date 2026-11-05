"""Train the all-source foundation LSTM under the fixed five-seed protocol."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description="Run five independent all-source foundation LSTM seeds")
    p.add_argument("--seeds", default="11,22,33,44,55"); p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128); p.add_argument("--bootstrap-repeats", type=int, default=1000)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    for seed in args.seeds.split(","):
        command = [sys.executable, "-B", str(ROOT / "run_phase3_foundation.py"), "--seed", seed, "--epochs", str(args.epochs),
                   "--batch-size", str(args.batch_size), "--bootstrap-repeats", str(args.bootstrap_repeats)]
        print(" ".join(command))
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
