# Phase 1: Codebase Architecture & End-to-End Dependency Audit

**Scope:** All source code in `D:\Battery datasett\EV_ACCELERATOR_PROJECT\` (78 `.py` files, 1 `.ps1` script) and sibling legacy/utility packages (`EV_BATTERY_PIPELINE_REBUILD_V2/`, `EV_Battery_Feature_Pipeline_Package/`, `EV_Battery_Dataset_Auditor_Package/`, `ev_battery_recursive_to_csv (1).py`, `private_reports/create_project_summary.py`).

---

## 1. End-to-End Execution & Dependency Map

```text
[Raw Archives on D:\Battery datasett]
  ├── University of maryland/*.zip (CALCE CS2_*, CX2_*, A123_*; ignores Capacity/Impedance/PLN/SOC/SP1-3)
  ├── MIT Standford/archive.zip (MISSING ON DISK; 4 MAT-v7.3 files recorded in inventory.csv; 1 leftover in work/)
  └── XJTU Dataset/drive-download*.zip (Batch-1..Batch-6 *.mat)
        │
        ▼ (phase1/pipeline.py :: main -> calce/mit/xjtu -> event_features -> Parts.save)
[outputs/phase1/parts/<source>/<cell>.parquet]  (235 per-cell parquet files: CALCE 39, MIT 141, XJTU 55)
        │
        ▼ (phase1/pipeline.py :: add_labels_splits)
[outputs/phase1/model_ready_all_sources.{parquet,csv}]  (189,569 rows, 231 cells, 106 columns)
  ├── Excluded at QC: CALCE_MANUAL_HOLDOUT (4 cells) + implausible CALCE capacities
  ├── SOH label: nominal_capacity (CS2=1.10, CX2=1.35) OR median(first 10 cycles) (A123, MIT, XJTU)
  ├── RUL label: eol_cycle - cycle_index (only populated if soh <= 0.80 observed; negative after EOL)
  └── Split: SHA256(42:cell_id) sorted 70% train / 15% validation / 15% test per source
        │
        ├──────────────────────────────────────────────────────┐
        ▼ (phase2/data.py :: prepare -> load_frame)            ▼ (phase3/data.py :: prepare / prepare_mixed)
  Filter soh.between(0.0, 1.30) -> 184,689 rows          Filter soh.between(0.0, 1.30) [or _soh_target if relative_early]
  Fit MedianImputer + RobustScalerNumpy on train         Fit MedianImputer + RobustScalerNumpy on train
  Select 40 FEATURES (incl. 3 *_available masks)         Fit log1p(rul_cycles >= 0) mean/std on train
        │                                                      │
        ▼ (phase2/train.py)                                    ├─► (research/run_feature_baselines.py) Ridge & PCR on LODO
  Ridge, PCR, FeatureGRU, Hierarchical, DomainMultiTask        ├─► (phase3/train.py) LODO LSTM vs GRU (zero_shot / few_shot)
  (Exploratory outputs/phase2/)                                ├─► (phase3/foundation.py) All-source LSTM (5 seeds -> select_foundation.py)
                                                               │         │
                                                               │         ▼ (phase4/run.py & phase4/data.py)
                                                               │   PartialTelemetryDataset (voltage-prefix surrogate + mask CURVE_DEPENDENT)
                                                               │   Fine-tune foundation -> partial_robust_lstm.pt (5 seeds -> select_phase4.py)
                                                               │   OOD median/MAD + conformal multiplier + fault signatures + safety_decisions.csv
                                                               │         │
                                                               │         ├──► (research/run_lodo_partial_telemetry.py) Strict LODO partial study
                                                               │         ├──► (research/evaluation/*) Grouped conformal, selective pred, synthetic OOD
                                                               │         ▼ (phase5/run.py)
                                                               │   CPU/GPU FP32, GPU FP16, CPU dynamic INT8, 30% L1 prune, ONNX export
                                                               │   [DEFAULT INPUT BUG: reads phase5/Document from Arhan Ghosarwade.csv if present!]
                                                               │         │
                                                               │         ├──► (research/deployment/*) ONNX, dynamic INT8, MACs/weight proxy, replay
                                                               │         ▼ (phase6/bootstrap.py & phase6/app.py)
                                                               │   FastAPI service (/v1/predict, /v1/telemetry) + SQLite hash-chain audit DB
                                                               │   Routes complete -> foundation_lstm; incomplete -> partial_robust_lstm
                                                               │         ▼ (phase7/run.py)
                                                               │   Shadow-pilot data contract, OEM template, action/source coverage CSVs
        ▼ (research/audit_*.py, validate_dataset.py, data_quality/finalize_data_audit.py, measurement_semantics/*)
  Non-destructive validation gates, provenance manifests, & exploratory raw-event audits
```

---

## 2. Major Cross-Module Architectural & Code Defects

| ID | Classification | Confidence | Location | Summary of Observed Implementation Issue |
|---|---|---|---|---|
| **ARCH-01** | `VERIFIED_DEFECT` | HIGH | `phase5/run.py:24,156` & `phase5/Document from Arhan Ghosarwade.csv` | **Phase 5 evaluates on a pre-scaled/rounded CSV by default.** `phase5/run.py` defaults `--data` to `PHASE5_CSV` (`Document from Arhan Ghosarwade.csv`), whose numeric features (`voltage_mean=-0.5356`, `discharge_capacity_ah=5.5859`) differ completely from `model_ready_all_sources.parquet` (`voltage_mean=3.1687`, `discharge_capacity_ah=3.2826`), and whose `raw_voltage_curve_128` values are rounded to 4 decimals. `prepare_mixed` then fits a *second* `RobustScalerNumpy` on top of those pre-scaled values before feeding them into Phase 3/4 checkpoints trained on unscaled-then-train-scaled Phase 1 Parquet! |
| **ARCH-02** | `VERIFIED_DEFECT` | HIGH | `phase4/data.py:31-60` vs `phase1/pipeline.py:57-119` | **Phase 4 partial-cycle feature formulas do not match Phase 1 feature definitions.** In `phase4/data.py::voltage_prefix_features`: (a) `voltage_entropy` uses `min(16, len//2)` bins and natural log (`np.log`), whereas Phase 1 uses 32 bins and `np.log2`; (b) `_moments` computes biased skew/kurtosis (`bias=True` equivalent), whereas Phase 1 uses `scipy.stats.skew/kurtosis(..., bias=False)`; (c) `qdlin_min/variance/skew/kurtosis/log_abs_min` are computed on `dv = np.gradient(v)` (voltage bin step!) instead of `Qdlin` (discharge capacity in Ah!), and `qdlin_log_abs_min` uses `np.log` instead of `np.log10`; (d) `dqdv_peak_height` is `1/|dv|` (inverse voltage step per bin) rather than `|dQ/dV|` in Ah/V! |
| **ARCH-03** | `VERIFIED_DEFECT` | HIGH | `phase1/pipeline.py:82-119` | **`resample_curve` & `dq_features` misalign `V` and `Qdlin` in MIT & scramble drive cycles in CALCE.** In `dq_features(q, v)` (`phase1/pipeline.py:103`), `n = min(q.size, v.size); q, v = q[:n], v[:n]` truncates mismatched-length arrays index-by-index. If MIT `Qdlin` (1,000-pt fixed voltage grid) and `V` (variable-length raw cycle trace) have different lengths or grid ordering, truncating/pairing by index is physically invalid. In `resample_curve`, if `q.size != v.size`, it falls back to sample-index interpolation; if `q.size == v.size`, it sorts by `q` (`np.argsort(q)`), scrambling non-monotonic charge/discharge drive cycles like CALCE A123. |
| **ARCH-04** | `VERIFIED_DEFECT` | HIGH | `phase1/pipeline.py:133-138` | **Naive CC/CV segmentation (`cv = charge & (v >= vmax - 0.01)`).** Applied uniformly to all protocols (including dynamic drive profiles, where transient voltage spikes reach `vmax`), defining CV duration/samples without checking constant-voltage hold or step index. |
| **ARCH-05** | `VERIFIED_DEFECT` | HIGH | `phase2/train.py:76-78` | **`DomainMultiTask` MC-dropout evaluation drops aleatoric variance.** In `phase2/train.py:77`, `eval_deep(..., mc>0)` sets `std = torch.stack(draws).std(0)` (epistemic std only) and discards the learned log-variance `sout[:,1]`, whereas `mc=0` uses `torch.exp(0.5 * sout[:,1])`. (Fixed in `phase3/train.py:57` via law of total variance `sqrt(mean(vars) + var(draws))`.) |
| **ARCH-06** | `VERIFIED_DEFECT` | HIGH | `phase2/models.py:8` | **Dead dropout syntax in `FeatureGRU`.** `dropout=dropout if 1>1 else 0` is literally `1>1` (always `0`, though single-layer `nn.GRU` ignores internal `dropout` anyway). |
| **ARCH-07** | `VERIFIED_DEFECT` | HIGH | `phase6/bootstrap.py:15-16` vs `research/select_*.py` | **Phase 6 & Phase 7 point to exploratory `outputs/phase3` and `outputs/phase4` paths instead of `outputs/phase3_research` / `outputs/phase4_research` / `outputs/phase5_research`.** `phase6/bootstrap.py` hardcodes `PHASE3 = ROOT / "outputs" / "phase3" / "foundation_mixed_lstm"` and `PHASE4 = ROOT / "outputs" / "phase4"`, and `phase7/run.py:13-15` hardcodes `outputs/phase4/safety_decisions.csv` and `outputs/phase5/deployment_report.json` (which uses key `best_measured_variant_by_soh_mae`, unlike `phase5_research` which renamed it `lowest_observed_test_mae_variant_not_a_selection_rule`). |
| **ARCH-08** | `VERIFIED_FACT` | HIGH | `phase1/pipeline.py:282` | **Missing raw MIT `archive.zip` breaks fresh Phase 1 re-execution.** `mit()` hardcodes `cfg.root / SOURCES["MIT"] / "archive.zip"`, which is absent on disk in `D:\Battery datasett\MIT Standford\`. |
| **ARCH-09** | `VERIFIED_DEFECT` | HIGH | `phase4/run.py:175` vs `phase6/app.py:93` | **Inconsistent conformal denominator/multiplier usage in Phase 6 API.** `phase6/app.py:92` computes `std` using `np.var(draws)` (ddof=0, matching `phase3/train.py:57`), and uses `self.phase4["full_telemetry_conformal"]["multiplier"]` or `self.phase3["conformal"]["calibration_multiplier"]`. However, when `partial=True` in `phase6/app.py:71`, `values[i, self.curve_feature_indexes] = 0.0` masks *all 30* `CURVE_DEPENDENT` features (including `voltage_*` and `dqdv_*`!), **without** recomputing `VOLTAGE_RECOMPUTABLE` features as `phase4/data.py::PartialTelemetryDataset` does during training/evaluation! Thus Phase 6 API inference for partial telemetry does **not** match Phase 4's training/evaluation feature pipeline! |
| **ARCH-10** | `VERIFIED_DEFECT` | HIGH | `phase6/app.py:111` | **SQLite audit hash-chain uses `ORDER BY received_at DESC LIMIT 1` with ISO strings & no transaction lock.** Concurrent requests could read the same `previous_hash` (forking the chain), and `phase6/app.py` uses `uvicorn` default single-worker only by convention; additionally `source_name` defaults to `"OEM_UNCALIBRATED"` while `_signature` falls back to `"MIT"` 99th-percentile thresholds (`phase6/app.py:75`) silently! |
| **ARCH-11** | `VERIFIED_DEFECT` | HIGH | `research/build_publication_tables.py:59` | **Duplicate table generation.** `table_09_selective_prediction.csv` and `table_15_selective_prediction.csv` both read the exact same `selective_prediction.csv` file (`build_publication_tables.py:52,59`). |
| **ARCH-12** | `VERIFIED_FACT` | HIGH | `train_accelerator.py` | **Dead/standalone legacy course script.** `train_accelerator.py` implements an older single-feature (`soh` lookback=16) GRU/LSTM benchmark reading `archive.zip`, unused by the Phase 1–7 pipeline. |

---

## 3. Reproducibility & Seed Handling Assessment

- **Phase 1 (`phase1/pipeline.py`):** Deterministic SHA-256 cell-wise splits (`seed=42`); deterministic CPU math. Re-execution blocked by missing `MIT Standford/archive.zip` (though cached `outputs/phase1/parts/` exist).
- **Phase 2 (`phase2/train.py`):** Sets `random`, `np.random`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, but does **not** set `torch.backends.cudnn.deterministic = True` or `DataLoader` `generator=`, so GPU runs are not bit-reproducible.
- **Phase 3 (`phase3/train.py`):** Sets `torch.backends.cudnn.benchmark = True` (line 24), which introduces **non-deterministic cuDNN algorithm selection** across runs even with fixed seed! Also `evaluation` uses stochastic MC dropout (`model.train()`, `mc=20`) without resetting a dedicated generator, so `evaluate()` values vary slightly between calls.
- **Phase 4 (`phase4/data.py` & `phase4/run.py`):** `PartialTelemetryDataset` uses `self.rng = np.random.default_rng(seed)` inside `__getitem__` when `augment=True` with `DataLoader(..., shuffle=True)`. Note: `phase4/run.py:165` uses `partial_val = PartialTelemetryDataset(..., fraction=0.50)` deterministically, while `phase4_selection.json` selects across seeds based on `validation_soh_rmse` at `fraction=0.50` (`select_phase4.py:18`) rather than full+partial composite.
- **Unit Tests (`tests/`):** 14/14 tests pass when run from `EV_ACCELERATOR_PROJECT`, covering **only** `research/measurement_semantics/`. Zero automated tests exist for `phase1`–`phase7`, feature formulas, label logic, or API endpoints.
