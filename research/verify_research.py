"""Lightweight integrity checks for completed research artefacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def check(name, condition, detail):
    return {"name": name, "passed": bool(condition), "detail": detail}


def main():
    p = argparse.ArgumentParser(description="Verify datasets, selections, summaries and registry are structurally complete")
    p.add_argument("--output", type=Path, default=ROOT / "reports" / "test_validation_report.md")
    args = p.parse_args(); checks = []
    data = ROOT / "outputs" / "phase1" / "model_ready_all_sources.csv"
    checks.append(check("model_ready_dataset", data.exists() and data.stat().st_size > 100_000_000, "CSV must be real data, not a tiny LFS pointer."))
    gate = ROOT / "outputs" / "research" / "data_integrity" / "validation_gate.json"
    checks.append(check("data_gate", gate.exists(), "Run research/audit_dataset.py and research/validate_dataset.py."))
    summary = ROOT / "outputs" / "research" / "phase3_summary" / "seed_completeness.csv"
    if summary.exists():
        table = pd.read_csv(summary); checks.append(check("primary_seed_completeness", bool(table.seed_complete.all()), "Every primary model family must have five seeds."))
    else: checks.append(check("primary_seed_completeness", False, "Missing phase3 summary."))
    for name in ("foundation_selection.json", "phase4_selection.json"):
        path = ROOT / "outputs" / "research" / name
        valid = False
        if path.exists():
            try: valid = Path(json.loads(path.read_text())["selected"]["checkpoint"]).exists()
            except (KeyError, ValueError, TypeError): pass
        checks.append(check(name, valid, "Selected checkpoint must exist locally."))
    registry = ROOT / "outputs" / "experiments" / "experiment_registry.csv"
    checks.append(check("experiment_registry", registry.exists() and registry.stat().st_size > 0, "Registry records completed/interrupted runs."))
    passed = all(row["passed"] for row in checks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Test and validation report", "", f"Overall: **{'PASS' if passed else 'FAIL'}**", ""]
    lines += [f"- {'PASS' if row['passed'] else 'FAIL'} — `{row['name']}`: {row['detail']}" for row in checks]
    args.output.write_text("\n".join(lines) + "\n")
    print(json.dumps({"passed": passed, "checks": checks, "report": str(args.output)}, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__": main()
