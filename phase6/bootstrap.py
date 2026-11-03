from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

from phase2.data import FEATURES, load_frame
from phase3.train import ROOT


OUT = ROOT / "outputs" / "phase6"
PHASE3 = ROOT / "outputs" / "phase3" / "foundation_mixed_lstm"
PHASE4 = ROOT / "outputs" / "phase4"


def initialize_database(path: Path):
    with sqlite3.connect(path) as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS telemetry_events (
          event_id TEXT PRIMARY KEY, received_at TEXT NOT NULL, battery_id TEXT NOT NULL,
          source_name TEXT, payload_hash TEXT NOT NULL, previous_hash TEXT, event_hash TEXT NOT NULL, payload_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS predictions (
          prediction_id TEXT PRIMARY KEY, event_id TEXT NOT NULL, created_at TEXT NOT NULL,
          model_version TEXT NOT NULL, soh REAL NOT NULL, rul_cycles REAL NOT NULL,
          interval_low REAL NOT NULL, interval_high REAL NOT NULL, predictive_std REAL NOT NULL,
          ood_score REAL NOT NULL, ood_flag INTEGER NOT NULL, action TEXT NOT NULL, fault_signature TEXT NOT NULL,
          FOREIGN KEY(event_id) REFERENCES telemetry_events(event_id)
        );
        CREATE INDEX IF NOT EXISTS ix_predictions_battery ON telemetry_events(battery_id, received_at);
        """)


def bootstrap():
    OUT.mkdir(parents=True, exist_ok=True)
    required = [PHASE3 / "foundation_lstm_selected.pt", PHASE3 / "preprocessor.pkl", PHASE4 / "partial_robust_lstm.pt", PHASE4 / "ood_reference.pkl", PHASE4 / "metrics.json"]
    missing = [str(p) for p in required if not p.exists()]
    if missing: raise FileNotFoundError("Phase 6 requires completed Phase 3/4 artifacts: " + ", ".join(missing))
    registry = {
      "service": "Battery Intelligence API", "model_version": "telemetry_router_v1", "purpose": "decision support only",
      "models": {"foundation_lstm_full_telemetry_v1": str(PHASE3 / "foundation_lstm_selected.pt"), "partial_robust_lstm_v1": str(PHASE4 / "partial_robust_lstm.pt")},
      "routing_policy": "Use foundation_lstm_full_telemetry_v1 only when all 32 cycles are complete; otherwise use partial_robust_lstm_v1.",
      "preprocessor": str(PHASE3 / "preprocessor.pkl"), "foundation_metrics": str(PHASE3 / "metrics.json"),
      "ood_reference": str(PHASE4 / "ood_reference.pkl"), "phase4_metrics": str(PHASE4 / "metrics.json"),
      "required_features": FEATURES, "voltage_curve_points": 128, "history_cycles": 32,
      "limits": ["Public laboratory-cell model; OEM pack calibration and field validation required.", "Not a safety-certified controller.", "Fault output is a signature hypothesis, not component diagnosis."]
    }
    (OUT / "model_registry.json").write_text(json.dumps(registry, indent=2))
    frame = load_frame(ROOT / "outputs" / "phase1" / "model_ready_all_sources.parquet")
    columns = ["temperature_max", "internal_resistance_change_ohm", "voltage_std", "dqdv_peak_height"]
    thresholds = {source: {c: float(group.loc[group.split.eq("train"), c].dropna().quantile(.99)) for c in columns}
                  for source, group in frame.groupby("source")}
    (OUT / "fault_signature_thresholds.json").write_text(json.dumps(thresholds, indent=2))
    initialize_database(OUT / "battery_intelligence.db")
    return {"output": str(OUT), "registry": str(OUT / "model_registry.json"), "database": str(OUT / "battery_intelligence.db"), "sources": sorted(thresholds), "features": len(FEATURES)}


def main():
    p = argparse.ArgumentParser(description="Initialize Phase 6 registry, fault thresholds and audit database")
    p.add_argument("--dry-run", action="store_true"); args = p.parse_args()
    if args.dry_run:
        print(json.dumps({"phase": 6, "required_phase3": str(PHASE3), "required_phase4": str(PHASE4), "output": str(OUT)}, indent=2)); return
    print(json.dumps(bootstrap(), indent=2))


if __name__ == "__main__": main()
