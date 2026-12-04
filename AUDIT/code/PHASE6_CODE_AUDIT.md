# Code Audit: Phase 6 (`phase6/bootstrap.py`, `phase6/app.py`, `run_phase6_phase7.py`)

## 1. `phase6/bootstrap.py` (69 lines)
- **Purpose:** Creates `outputs/phase6/model_registry.json`, `fault_signature_thresholds.json`, and initializes SQLite database `battery_intelligence.db` (`telemetry_events`, `predictions`).
- **Defects:**
  1. **Stale artifact paths (`L15–16`):** Hardcodes `PHASE3 = ROOT / "outputs" / "phase3" / "foundation_mixed_lstm"` and `PHASE4 = ROOT / "outputs" / "phase4"`, ignoring `outputs/research/foundation_selection.json` and `outputs/research/phase4_selection.json`!
  2. `thresholds` (L54–55): Computes 99th percentiles from `model_ready_all_sources.parquet` filtered by `soh.between(0, 1.30)` (`load_frame`).

## 2. `phase6/app.py` (143 lines)
- **Purpose:** FastAPI service exposing `/health`, `/v1/models`, `/v1/predict`, `/v1/telemetry`, `/v1/fleet/summary`, and `/v1/batteries/{battery_id}/history`.
- **Defects:**
  1. **Partial-telemetry inference mismatch (`VERIFIED_DEFECT`, HIGH, L65–71):** When `cycle.telemetry_completeness < 0.999`, `_vectorize` truncates `voltage_curve_128` via zero-order hold (`observed = max(2, round(128 * completeness))`) and sets **all 30** `CURVE_DEPENDENT` features to `0.0` (`values[i, self.curve_feature_indexes] = 0.0`) — **without** calling `voltage_prefix_features()` to recompute the 15 `VOLTAGE_RECOMPUTABLE` features! This directly contradicts `phase4/data.py::PartialTelemetryDataset` (which recomputes those 15 features during training and evaluation). Also note minimum `observed` is `2` in `app.py:66` vs `4` in `phase4/data.py:91`.
  2. **Model routing mismatch (`L85–87`):** Routes to `partial_robust_lstm_v1` if *any* of the 32 cycles has `completeness < 0.999`, otherwise routes to `foundation_lstm_full_telemetry_v1`. Note: `phase5/run.py:217` recommended `partial_robust_lstm` as default, whereas `phase6/app.py` routes complete telemetry to `foundation`.
  3. **SQLite hash-chain race & ordering fragility (`L110–113`):** Reads `SELECT event_hash FROM telemetry_events ORDER BY received_at DESC LIMIT 1` without `BEGIN IMMEDIATE` transaction locking; concurrent requests can fork the hash chain. Also `utcnow()` uses ISO strings with variable `+00:00` formatting.
  4. **Silent threshold fallback (`L75`):** `source_name` defaults to `"OEM_UNCALIBRATED"`, which is not in `fault_signature_thresholds.json`, so `_signature` silently falls back to `"MIT"` 99th-percentile thresholds!
  5. **Deprecated FastAPI hook (`L120`):** Uses `@app.on_event("startup")` (deprecated in newer FastAPI versions in favor of `lifespan`).
  6. **Negative RUL clamping (`L102`):** Clamps `max(0.0, rul)` silently without reporting whether `rul` prediction was extrapolated below zero.
