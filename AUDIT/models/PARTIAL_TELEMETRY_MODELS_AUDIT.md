# Model Audit: Partial-Telemetry Robustness (`PartialTelemetryDataset` & `partial_robust_lstm`)

**Implementations Audited:** [`phase4/data.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase4/data.py), [`phase4/run.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase4/run.py), [`research/run_lodo_partial_telemetry.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/research/run_lodo_partial_telemetry.py), [`phase6/app.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase6/app.py)

---

## 1. Architecture & Fine-Tuning Setup

- **`partial_robust_lstm`** uses the exact same **`CrossDomainRNN`** architecture (`147,655` parameters) initialized from the selected Phase 3 foundation checkpoint (`foundation_lstm_selected.pt`, `seed55` for `phase4_research`).
- Unfreezes all parameters and fine-tunes (`fit_partial`, up to `20` epochs, `lr=3e-4`, `patience=6`, `reversal_weight=0.0`) on training sequences randomly masked/truncated to fractions `{0.25, 0.50, 0.75, 1.00}`, early-stopped on validation `fraction=0.50`.
- Across all 5 `phase4_research` seeds (`11–55`), early stopping triggered at epoch `7` or `8` (best validation epoch `1` or `2`, `val_rmse = 0.0890–0.0948`).

## 2. Verified Implementation Defects

1. **Formula Mismatch (`voltage_prefix_features` vs Phase 1, `VERIFIED_DEFECT`, HIGH):** See `AUDIT/17_PARTIAL_TELEMETRY_AUDIT.md` — `qdlin_min` (`495x`), `qdlin_variance` (`0.014x`), `voltage_entropy` (`0.55x`), `dqdv_peak_height` (`4.5x`).
2. **Production Routing Inconsistency (`phase6/app.py:71`, `VERIFIED_DEFECT`, HIGH):** Phase 6 FastAPI zeroes all 30 `CURVE_DEPENDENT` features without recomputing the 15 `VOLTAGE_RECOMPUTABLE` features via `voltage_prefix_features()`, starving `partial_robust_lstm` of the very features it was fine-tuned to expect.
3. **Non-Monotonic Degradation (`table_06_partial_telemetry.csv`, `VERIFIED_FACT`):** Both frozen `baseline_foundation` and fine-tuned `partial_robust_lstm` perform worse at `fraction=0.75` (`0.4831` and `0.0422` mean MAE) than at `fraction=0.50` (`0.1880` and `0.0364`) and `fraction=0.25` (`0.2512` and `0.0415`) across seeds!

*(Detailed metric tables are recorded in [`AUDIT/17_PARTIAL_TELEMETRY_AUDIT.md`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/17_PARTIAL_TELEMETRY_AUDIT.md).)*
