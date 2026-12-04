# Potential Investigation Areas (Strictly Audit-Grounded Priorities)

*(Grounded strictly in verified defects and missing evidence from this audit; not an invented architecture proposal.)*

1. **P0 — Raw Source Provenance Restoration & Schema Harmonization:**
   - Locate or verify the original Severson MIT `archive.zip` checksums; fix `phase1/pipeline.py` MIT time-unit conversion (`t * 60` s), MIT `Qdlin` vs `V` alignment, step-index CC/CV segmentation, and CALCE cumulative-vs-incremental `Qd(Ah)`.
   - Separate characterization (`A123`) and partial-DoD cycling (`CS2_5,6,24,25`, `XJTU Batch-6`) from full-cycle SOH regression rather than clipping SOH `> 1.30` silently in `load_frame()`.
2. **P0 — Fix Critical Engineering Bugs Before Re-Running Confirmatory Experiments:**
   - Switch `phase5/run.py` default `--data` to `model_ready_all_sources.parquet` (eliminate double-scaling of `Document from Arhan Ghosarwade.csv`).
   - Harmonize `phase4/data.py::voltage_prefix_features()` with Phase 1 formulas and invoke it inside `phase6/app.py`.
   - Fix `analyze_embedded_model.py` MACs formula (`* lookback` on `CurveCycleEncoder` Conv1d + Linear, removing `5.67x` undercount vs `25.59M` true MACs) and verify ONNX parity via `onnxruntime`.
   - Fix `verify_run_provenance.py` `.parquet` vs `.csv` hash comparison bug and `build_publication_tables.py` `table_09`/`table_15` duplicate.
3. **P1 — Complete Missing Controlled Baselines & Ablations:**
   - Run `run_selective_prediction.py` (`table_09`), multi-seed `phase5_research` (all 5 seeds), paired cell-level significance tests, `no_curve` vs `with_curve` ablation, `domain_weight = 0` vs `0.03` ablation, and within-lab leave-one-batch-out evaluation.
   - Add strong non-linear tabular baselines (`LightGBM` / `XGBoost` / `MLP` on 1-cycle lag and rolling summary statistics).
4. **P2 — Principled Right-Censored RUL & Recalibrated OOD / Conformal Uncertainty:**
   - Replace pooled `27,250` OOD threshold with per-source / normalized Mahalanobis thresholds; adopt time-series/cell-exchangeable conformal methods that avoid `0.48` SOH width blow-up.
