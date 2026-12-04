# Phase 11: Data Leakage & Split Integrity Audit

**Primary Code & Artifacts:** [`phase1/pipeline.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase1/pipeline.py), [`phase2/data.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase2/data.py), [`phase3/data.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase3/data.py), [`AUDIT/data/SPLIT_INTEGRITY_REPORT.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/SPLIT_INTEGRITY_REPORT.csv)

---

## 1. Cell-Disjoint Split Verification (`VERIFIED_FACT`)

* **Split Algorithm (`phase1/pipeline.py:368–375`):** Per source, cells are sorted deterministically by `SHA256("42:" + cell_id)` and partitioned `70%` train / `15%` validation / `15%` test.
* **Observed Row & Cell Counts (`model_ready_all_sources.parquet`):**
  - `train`: `137,213` rows across `161` cells (CALCE `24`, MIT `99`, XJTU `38`)
  - `validation`: `30,307` rows across `36` cells (CALCE `6`, MIT `21`, XJTU `9`)
  - `test`: `22,049` rows across `34` cells (CALCE `5`, MIT `21`, XJTU `8`)
  - **Disjointness:** `train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅` (**0 overlapping cells** across mixed and all 3 LODO splits).
* **Sequence Windows Isolation (`VERIFIED_FACT`):** Both `phase2/data.py::make_sequences` and `phase3/data.py::sequences` group strictly by `cell_id` before forming sliding windows `[t-32 .. t-1] -> t`. No window ever crosses a battery boundary or looks ahead to cycle `>= t`.
* **Scaler & Imputer Fit Scope (`VERIFIED_FACT`):** `MedianImputer`, `RobustScalerNumpy`, and `log1p(rul)` stats (`rul_mean`, `rul_std`) are fit exclusively on `train_mask` (`base_train` in Phase 3). *(Except note that in `mixed` and `lodo_MIT`/`lodo_XJTU`, the 16 excluded `A123` cells still contribute 36 rows into the train scaler, though with robust percentiles their impact is minor.)*

---

## 2. Subtle Leakage, Alignment & Comparability Defects Identified

| ID | Class | Conf. | Finding & Evidence |
| :--- | :--- | :--- | :--- |
| `LEAK-01` | `VERIFIED_DEFECT` | HIGH | **Phase 2 Tabular vs Sequence Alignment Mismatch (`phase2/data.py:133`):** Phase 2 `ridge` and `pcr` use contemporaneous cycle-$t$ features (`make_static`) to predict cycle-$t$ SOH, whereas `GRU`/`LSTM` use strictly prior cycles `[t-32..t-1]`. Fixed in `research/run_feature_baselines.py:26`. |
| `LEAK-02` | `VERIFIED_DEFECT` | HIGH | **Batch / Environmental Group-Level Leakage Across Random-Hash Mixed Splits (`SCIENTIFIC_AMBIGUITY`):** Sorting by `SHA256(cell_id)` spreads nearly-identical test conditions (`2017-05-12`, `2018-04-12`, `CS2_33..38`, `XJTU Batch-1..6`) across `train`, `validation`, and `test`. An in-distribution LSTM only needs to interpolate among twin cells from the same batch and C-rate recipe rather than generalizing to unseen cycling conditions or batches (leave-one-batch-out was never tested!). |
| `LEAK-03` | `VERIFIED_FACT` | HIGH | **Source Identity / Lab-Protocol Separability (`100.00%` without masks):** `LogisticRegression` classifies lab source (`CALCE`/`MIT`/`XJTU`) at **99.99%** accuracy using all 40 features and **100.00%** without the 3 availability masks — driven by the 60x MIT duration-unit bug (`charge_duration_s`), constant zero `qdlin_min` in XJTU, distinct operating voltage ranges, and 100% NaN IR/Temp patterns. |
| `LEAK-04` | `VERIFIED_DEFECT` | HIGH | **Phase 3 Zero-Shot LODO Validation Split Ambiguity (`phase3/data.py`):** In `lodo_<SRC>`, `validation` consists solely of validation cells from the **two source labs** (never the target lab). Hyperparameter/model selection (`GRU` vs `LSTM` in `lodo_XJTU`) and conformal multipliers (`q`) are thus tuned on non-target labs and fail to generalize under target shift. |
| `LEAK-05` | `VERIFIED_DEFECT` | MEDIUM | **Physical Cell Identity Unproven Across MIT/CALCE Archives (`research/measurement_semantics`):** `gate1_1` stopped for human review because whether multiple batch entries or protocol segments correspond to physically reused channels vs independent fresh cells could not be proven solely from derived Parquet files without raw-source restoration (`archive.zip`). |
