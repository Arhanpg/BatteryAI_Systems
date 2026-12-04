# Code Audit: Phase 7 (`phase7/run.py`, `run_phase6_phase7.py`, `create_phase5_7_report.py`)

## 1. `phase7/run.py` (34 lines) & `run_phase6_phase7.py` (6 lines)
- **Purpose:** Generates shadow-pilot readiness package in `outputs/phase7/`: `pilot_data_contract.json`, `oem_pilot_intake_template.csv`, `shadow_action_distribution.csv`, `shadow_source_coverage.csv`, `shadow_pilot_report.json`, and `PILOT_PROTOCOL.md`.
- **Defects:**
  1. **Points to exploratory Phase 4/5 outputs (`L13–15`):** Hardcodes `outputs/phase4/safety_decisions.csv` and `outputs/phase5/deployment_report.json` (key `"best_measured_variant_by_soh_mae"`), rather than the research-protocol `outputs/phase4_research/` and `outputs/phase5_research/`.
  2. **Contract vs Model Input Gap:** `pilot_data_contract.json` (`L17`) specifies 19 pack-level telemetry fields (`pack_nominal_kwh`, `odometer_km`, `soc_pct`, `pack_voltage_v`, `cell_voltage_min_v`, etc.), whereas Phase 6 API and Phase 3/4 models require 40 cycle-level Phase-1 features + 128-point `voltage_curve_128` (`phase6/app.py:27–36`). No pack-to-cell or raw-CAN-to-Phase-1 feature adapter exists!

## 2. `create_phase5_7_report.py` (252 lines)
- **Purpose:** Generates `output/pdf/EV_Battery_Phase5_to_Phase7_Engineering_Report.pdf` using `reportlab`.
- **Defects:**
  - Hardcodes numerical results inline as string literals (e.g., `"1.38% MAE"`, `"46.39 cycles"`, `"21,017 prediction sequences"`, `"0.86 ms"`, `"294.4 KiB"`, `"188.7 KiB"`) rather than reading them programmatically from `comparison.csv` or `deployment_report.json`!
  - Notably, `21,017` sequences and `1.38%` MAE correspond to the `Phase 5` run on `Document from Arhan Ghosarwade.csv` (see Phase 5 & Phase 12 audits).
