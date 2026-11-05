"""Stage 0: inventory repository, LFS status, environment and data artefacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LFS_SIGNATURE = b"version https://git-lfs.github.com/spec/v1"


def sha256(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk): digest.update(block)
    return digest.hexdigest()


def command(*args: str) -> dict:
    try:
        p = subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=False)
        return {"command": list(args), "returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except OSError as exc:
        return {"command": list(args), "error": f"{type(exc).__name__}: {exc}"}


def data_file(path: Path, required_columns: list[str]) -> dict:
    row = {"path": str(path), "exists": path.exists(), "required_columns": required_columns}
    if not path.exists(): return row
    row["size_bytes"] = path.stat().st_size
    with path.open("rb") as stream: prefix = stream.read(256)
    row["is_git_lfs_pointer"] = prefix.startswith(LFS_SIGNATURE)
    row["sha256"] = sha256(path) if not row["is_git_lfs_pointer"] else None
    if path.suffix.lower() == ".csv" and not row["is_git_lfs_pointer"]:
        header = prefix.decode("utf-8", errors="replace").splitlines()[0].split(",") if prefix else []
        row["readable"] = bool(header)
        row["schema_missing_columns"] = sorted(set(required_columns) - set(header))
    elif path.suffix.lower() == ".parquet":
        row["readable"] = prefix.startswith(b"PAR1")
    return row


def main():
    p = argparse.ArgumentParser(description="Audit repository/data availability without changing experiments")
    p.add_argument("--data-root", type=Path, default=ROOT.parent, help="Folder containing raw CALCE/MIT/XJTU directories")
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "research" / "reproducibility")
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    required = ["cell_id", "source", "cycle_index", "split", "soh", "rul_cycles", "eol_observed", "raw_voltage_curve_128"]
    model_csv = ROOT / "outputs" / "phase1" / "model_ready_all_sources.csv"
    model_parquet = ROOT / "outputs" / "phase1" / "model_ready_all_sources.parquet"
    raw_dirs = {name: args.data_root / name for name in ("University of maryland", "MIT Standford", "XJTU Dataset")}
    inventory = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "repository_root": str(ROOT),
        "git": {"head": command("git", "rev-parse", "HEAD"), "status": command("git", "status", "--short", "--branch"),
                "lfs_files": command("git", "lfs", "ls-files", "--size"), "lfs_status": command("git", "lfs", "status")},
        "environment": {"python": sys.version, "platform": platform.platform(), "disk": shutil.disk_usage(ROOT)._asdict()},
        "files": {str(path.relative_to(ROOT)): {"bytes": path.stat().st_size, "sha256": sha256(path)}
                  for path in (ROOT / "requirements.txt", ROOT / "RESEARCH_PROTOCOL.md", ROOT / "RESEARCH_RUNBOOK.md") if path.exists()},
        "experiments": {"phase3_research_metrics": len(list((ROOT / "outputs" / "phase3_research").glob("**/metrics.json"))),
                        "phase4_research_metrics": len(list((ROOT / "outputs" / "phase4_research").glob("**/metrics.json")))},
    }
    availability = {"created_at_utc": inventory["created_at_utc"], "data_root": str(args.data_root),
                    "model_ready": [data_file(model_csv, required), data_file(model_parquet, required)],
                    "raw_source_directories": {name: {"path": str(path), "exists": path.is_dir(),
                                                       "file_count": sum(1 for _ in path.rglob("*") if _.is_file()) if path.is_dir() else 0}
                                               for name, path in raw_dirs.items()},
                    "run_eligibility": {}}
    eligible = all(item["exists"] and not item.get("is_git_lfs_pointer", False) and item.get("readable", False)
                   for item in availability["model_ready"])
    availability["run_eligibility"] = {"phase3_to_phase5": eligible,
        "reason": "Model-ready CSV/Parquet exist, are not LFS pointers, and have readable signatures/schema." if eligible else "Model-ready data unavailable, pointer-only, unreadable, or schema-incompatible."}
    (args.output / "repository_inventory.json").write_text(json.dumps(inventory, indent=2))
    (args.output / "data_availability_report.json").write_text(json.dumps(availability, indent=2))
    report = ["# Initial repository audit", "", f"- Git HEAD: `{inventory['git']['head'].get('stdout', 'unknown')}`", f"- Model-ready CSV: `{model_csv}`", f"- Phase 3 metric files: {inventory['experiments']['phase3_research_metrics']}", f"- Phase 4 metric files: {inventory['experiments']['phase4_research_metrics']}", "", "The audit verifies file reality rather than treating Git LFS pointer files as datasets. See machine-readable JSON reports for checksums and availability."]
    reports = ROOT / "reports"; reports.mkdir(exist_ok=True)
    (reports / "initial_repository_audit.md").write_text("\n".join(report))
    print(json.dumps({"inventory": str(args.output / "repository_inventory.json"), "availability": str(args.output / "data_availability_report.json"), "eligible": eligible}, indent=2))


if __name__ == "__main__": main()
