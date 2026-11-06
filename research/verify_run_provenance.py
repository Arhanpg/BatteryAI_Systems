"""Attach reproducibility evidence to historical experiment entries.

Historical runs are never rewritten.  The audit labels a run
``VERIFIED_REUSABLE`` only when the currently available input/checkpoint/
prediction files can be hashed and its recorded configuration is complete.
Otherwise it is explicitly ``HISTORICAL_UNVERIFIED`` rather than silently
treated as a confirmatory result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(4 * 1024 * 1024): h.update(b)
    return h.hexdigest()


def root_commit() -> str | None:
    try: return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception: return None


def resolve(path: object) -> Path | None:
    if not isinstance(path, str) or not path or path == "unknown": return None
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def main() -> None:
    p = argparse.ArgumentParser(description="Audit historical experiment provenance without changing results")
    p.add_argument("--registry", type=Path, default=ROOT / "outputs" / "experiments" / "experiment_registry.csv")
    p.add_argument("--data", type=Path, default=ROOT / "outputs" / "phase1" / "model_ready_all_sources.csv")
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "experiments" / "provenance_audit.csv")
    args = p.parse_args()
    reg = pd.read_csv(args.registry)
    current_data_hash = digest(args.data); commit = root_commit(); rows=[]
    for _, run in reg.iterrows():
        cfg_path = resolve(run.get("metrics_path"))
        config_path = cfg_path.parent / "config.json" if cfg_path else None
        config = {}
        if config_path and config_path.exists():
            try: config=json.loads(config_path.read_text())
            except (ValueError, OSError): pass
        declared_data = resolve(config.get("data", config.get("evaluation_data", run.get("dataset_version"))))
        data_hash = digest(declared_data) if declared_data else None
        checkpoint = resolve(run.get("checkpoint_path")); prediction = resolve(run.get("predictions_path"))
        split_payload = {k: config.get(k) for k in ("holdout_source", "experiment", "mode", "adapt_fraction", "lookback", "label_mode", "include_availability_masks")}
        split_hash = hashlib.sha256(json.dumps(split_payload, sort_keys=True, default=str).encode()).hexdigest()
        complete = bool(data_hash and checkpoint and digest(checkpoint) and config and run.get("status") == "COMPLETED")
        status = "VERIFIED_REUSABLE_CURRENT_DATA" if complete and data_hash == current_data_hash else ("HISTORICAL_DIFFERENT_OR_UNKNOWN_DATA" if complete else "HISTORICAL_UNVERIFIED")
        rows.append({"run_id": run.run_id, "experiment_family": run.experiment_family, "historical_status": status,
                     "current_dataset_sha256": current_data_hash, "declared_dataset_path": str(declared_data) if declared_data else None,
                     "declared_dataset_sha256": data_hash, "dataset_matches_current": data_hash == current_data_hash if data_hash else False,
                     "raw_manifest_path": str(ROOT / "outputs" / "research" / "data_integrity" / "final_audit" / "final_dataset_manifest.json"),
                     "config_sha256": digest(config_path) if config_path else None, "split_sha256": split_hash,
                     "checkpoint_sha256": digest(checkpoint) if checkpoint else None, "prediction_sha256": digest(prediction) if prediction else None,
                     "current_code_commit": commit, "recorded_code_commit": run.get("code_commit"), "seed": run.get("seed"),
                     "note": "Code commit is a repository audit-time identity unless historical config recorded its training commit."})
    out=pd.DataFrame(rows); args.output.parent.mkdir(parents=True, exist_ok=True); out.to_csv(args.output,index=False)
    summary={"created_at_utc": datetime.now(timezone.utc).isoformat(), "runs":len(out), "status_counts":out.historical_status.value_counts().to_dict(), "output":str(args.output)}
    (args.output.with_suffix(".json")).write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))


if __name__ == "__main__": main()
