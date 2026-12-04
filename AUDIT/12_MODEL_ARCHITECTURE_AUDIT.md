# Phase 12: Model Architecture Audit

**Evidence Sources:** [`phase2/models.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase2/models.py), [`phase3/models.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase3/models.py), [`AUDIT/models/MODEL_CONFIGURATION_MATRIX.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/models/MODEL_CONFIGURATION_MATRIX.csv), and subsystem reports:
- [`AUDIT/models/BASELINE_MODELS_AUDIT.md`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/models/BASELINE_MODELS_AUDIT.md)
- [`AUDIT/models/RECURRENT_MODELS_AUDIT.md`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/models/RECURRENT_MODELS_AUDIT.md)
- [`AUDIT/models/DOMAIN_TRANSFER_MODELS_AUDIT.md`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/models/DOMAIN_TRANSFER_MODELS_AUDIT.md)
- [`AUDIT/models/PARTIAL_TELEMETRY_MODELS_AUDIT.md`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/models/PARTIAL_TELEMETRY_MODELS_AUDIT.md)

---

## 1. Unified Model Family Inventory

1. **Linear / Tabular (`Ridge`, `PCR`):** Scikit-learn linear baselines (`phase2` static & `research/run_feature_baselines` 1-cycle lagged). `0` neural parameters, `0` sequence memory, `0` voltage curve usage.
2. **Tabular Recurrent (`FeatureGRU`):** 1-layer `nn.GRU(40, 112)` -> `Linear(112, 1)` with `1.30 * sigmoid`, `51,857` params. *(Phase 2 only.)*
3. **Curve + Tabular Hierarchical (`Hierarchical`, `DomainMultiTask`):** Phase 2 1D-CNN `CurveEncoder(1->24->48->64)` + `nn.GRU(104, 112)`. `82,562` and `94,266` params respectively.
4. **Confirmatory Multimodal Recurrent (`CrossDomainRNN` — `LSTM` / `GRU`):** `CurveCycleEncoder(1->32->64->64)` + 1-layer `LSTM` (`147,655` params w/ masks; `146,119` no masks) or `GRU` (`117,703` params) + `Dropout(0.20)` + heteroscedastic `soh_head(mu, logvar)`, `rul_head(mu, logvar)`, and DANN `domain_head(hidden->96->3)`.
5. **Partial-Telemetry Fine-Tuned Model (`partial_robust_lstm`):** Same `CrossDomainRNN(LSTM)` architecture fine-tuned on synthetic voltage-prefix masking (`Phase 4`).

## 2. Architecture-Level Scientific Findings

- **Compact, Hardware-Plausible Parameter Count (`147,655` params / ~`583` KiB FP32) — BUT Higher Compute Than Reported:** Combining 1D-CNN per-cycle curve encoding with a 1-layer 128-unit LSTM keeps weights lightweight (~147k params), though executing `CurveCycleEncoder` across `lookback=32` timesteps costs ~32x more Conv1d MACs than `analyze_embedded_model.py` calculated.
- **Unisolated Novelty / Missing Ablations (`MISSING_EVIDENCE`):**
  - No `CrossDomainRNN` *without* `CurveCycleEncoder` (tabular-only LSTM/GRU) exists in `phase3_research`.
  - No `domain_weight = 0.0` vs `0.03` ablation exists to verify whether DANN gradient reversal helps or hurts.
  - No Transformer / TCN / PatchTST / gradient-boosted tree (XGBoost/LightGBM) baseline was tested.
- **Last-Step Temporal Pooling Bottleneck:** Outputting only `temporal(z)[0][:, -1]` compresses all 32 cycles through a single 1-layer hidden state before predicting heteroscedastic SOH and RUL simultaneously.
