# Gate E: Cell-Disjoint Frozen Splits & Operational Admissibility Report

- **Causal Operational Feature Violations:** `0` prohibited substrings in `CAUSAL_OPERATIONAL_FEATURES` (`data_v2/admissible_features.parquet`).
- **XJTU B4–B6 Protocol Separability Shortcut Audit:** `99.85%` cell-disjoint cross-validated protocol accuracy over `24,068` operational rows (`source_batch in {B4, B5, B6}`), empirically proving why event-conditioned observation models (`h_e`) are mandatory instead of pooled tabular regression.
- **Frozen Split SHA256 Manifests (`data_v2/splits/`):**
  - `R1` (`r1_xjtu_b456_folds.json`, `8` folds): `613d40be091c2ec3...`
  - `R2` (`r2_xjtu_lopo_folds.json`, `2` folds): `0ae207bbdc16b433...`
  - `R3` (`r3_xjtu_b123_censoring_folds.json`, `5` folds): `4c297e34fb29f99b...`
  - `R4` (`r4_cross_lab_transfer.json`, `1` fold): `e1b976f7a22864a3...`
- **Decision:** **PASS.**
