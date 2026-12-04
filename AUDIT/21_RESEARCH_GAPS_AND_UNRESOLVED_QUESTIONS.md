# Phase 21: Research Gaps, Unresolved Questions & Missing Evidence

**Summary:** Consolidates the genuinely unknown, untested, and unresolved scientific/engineering questions uncovered across Phases 0–20. (See supporting registers: [`OPEN_SCIENTIFIC_QUESTIONS.md`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/research/OPEN_SCIENTIFIC_QUESTIONS.md), [`POTENTIAL_INVESTIGATION_AREAS.md`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/research/POTENTIAL_INVESTIGATION_AREAS.md), [`MISSING_EXPERIMENTS_REGISTER.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/research/MISSING_EXPERIMENTS_REGISTER.csv).)

---

## 1. Unproven & Missing Evidence Gaps (`MISSING_EVIDENCE` / `NOT_TESTED`)

1. **Source Reconstruction Blockers:**
   - **MIT/Stanford (`archive.zip` missing):** Fresh end-to-end Phase 1 re-parsing of all 141 MIT cells cannot be reproduced on disk until the original 4 Severson et al. / Attia et al. `.mat` files (`2017-05-12`, `2018-02-20`, `2018-04-03_varcharge`, `2018-04-12` per `outputs/phase1/inventory.csv`) are restored and independently verified against `outputs/phase1/parts/MIT/`.
   - **Physical Cell Identity (`gate1_1` & `gate1_2`):** `measurement_semantics_v2` stopped at `STOP_FOR_HUMAN_REVIEW`; neither MIT nor XJTU raw event reconstruction has been implemented.
2. **Unisolated Architectural Claims (Zero Controlled Ablations):**
   - **128-pt Voltage Curve CNN (`CurveCycleEncoder`) marginal benefit:** Phase 3/4 never trained a tabular-only LSTM/GRU (`no_curve`) on identical Phase 3 preprocessing, so whether the CNN improves LODO or mixed SOH/RUL over raw tabular LSTM/GRU is unknown (`NOT_TESTED`).
   - **Domain Adversarial Gradient Reversal (`domain_weight=0.03` vs `0.0`):** Never ablated; unknown whether DANN actually helps or degrades LODO transfer (`NOT_TESTED`).
   - **Stronger Non-Linear Tabular & Modern Sequence Baselines:** Only Ridge and PCR were tested as tabular baselines (`phase2` lacked temporal lag; `research/run_feature_baselines.py` tested Ridge/PCR only). Gradient-boosted trees (`XGBoost`, `LightGBM`), MLP, 1D-TCN, and Transformer/PatchTST remain untested (`NOT_TESTED`).
3. **Selective Prediction Unexecuted (`table_09` & `table_15`):**
   - Risk-coverage abstention curves via `research/evaluation/run_selective_prediction.py` were never run (`NOT_MEASURED`), and Phase 7's thresholded action policy (`HEALTHY`, `MANUAL_REVIEW`, `ABSTAIN`) uses uncalibrated heuristic cutoffs (`width > 0.15`, `high < 0.70/0.80/0.90`).
4. **Embedded / Real-World Deployment Evidence (`NOT_TESTED`):**
   - Static INT8 quantization (`quantization.json`: `"NOT_ATTEMPTED"`).
   - MCU/NPU flash, peak activation RAM, power, and board latency (only host laptop CPU/RTX 3050 forward pass timed).
   - ONNX Runtime numerical equivalence verification (`phase5/run.py` & `export_selected_model.py` exports unverified).
   - Pack-level / vehicle BMS/CAN field telemetry validation (only lab cell datasets evaluated; Phase 6 `battery_intelligence.db` has 0 logged predictions).

## 2. Methodological Ambiguities Requiring Scientific Resolution (`SCIENTIFIC_AMBIGUITY`)

1. **Separating Electrochemical Shift from Engineering/Label Artifacts:** Once the MIT 60x duration-unit bug, MIT `Qdlin`/`V` index misalignment, CALCE cumulative `Qd` vs XJTU reset `Qd`, mixed nominal vs relative SOH labels, and XJTU Batch-6 full/partial cycling are fixed, how much *true* cross-chemistry (LCO vs LFP vs NCM) SOH degradation gap actually remains?
2. **Batch-Disjoint vs Cell-Hash Splits:** Because random cell-hash splits scatter replicate twin cells from identical C-rate/temperature protocols across train/val/test, the true generalization error to *unseen operating protocols / C-rates / temperatures* (leave-one-batch-out or leave-one-protocol-out) inside each lab is unknown.
3. **Consistent SOH Denominator & Censored Survival Modeling:** Given `56.6%` missing EOL (`72.3%` on MIT) and spurious `eol_cycle = 1..3` on partial cycling (`CS2_5,6,24,25`, `XJTU Batch-6`), how should RUL and SOH be jointly modeled (e.g., survival/hazard heads or reference-capacity SOH vs state-of-energy) without survivorship bias?
