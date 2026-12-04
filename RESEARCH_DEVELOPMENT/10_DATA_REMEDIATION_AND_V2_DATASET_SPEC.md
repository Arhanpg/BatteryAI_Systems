# Stage 1 Data Remediation & v2 Dataset Specification (Gates A–E)

**Build Manifest:** [`data_v2/stage1_gate_summary.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/data_v2/stage1_gate_summary.json)  
**Builder Pipeline:** [`src_v2/ingest/build_v2_dataset.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/ingest/build_v2_dataset.py)

---

## 1. Gate Summary & Verified Cohort Disposition

| Gate | Requirement | Observed Verification Outcome | Status |
| :--- | :--- | :--- | :---: |
| **Gate A** | Primary-source cell identity & quarantine | `259` provenance rows: `55` XJTU VERIFIED, `63` CALCE reviewed (`19` eligible CS2/CX2 aging, `36` A123 quarantined, `4` CS2_3/9/CX2_3/8 quarantined, `4` Cadex duplicate/quarantined), `141` MIT `BLOCKED_MISSING_CANONICAL_ARCHIVE` | **PASS (Scope Scoped)** |
| **Gate B** | Signal sign, timestamp monotonicity & $\le 1\%$ counter QC | All XJTU & CALCE Arbin sources verified `NEGATIVE_DISCHARGE`. `relative_time_min` phase resets segmented at $\Delta t < 0$. Arbin cumulative counter bug fixed via step delta. **Zero (`0`)** diagnostic anchors failed $>1\%$ trapezoidal QC (`capacity_integration_qc_flags.csv` empty). | **PASS** |
| **Gate C** | Unified event ontology `{0..7, 99}` segmentation | `95,028` verified events: `e=0` (`16,204`), `e=1` (`16,491`), `e=2` (`35,661`), `e=3` (`6,943`), `e=4` (`12,400`), `e=99` quarantined (`7,329` incl. XJTU B1 spike `V=4.6397V` + B5 corrupted RW + CALCE CS2/CX2 quarantined archives) | **PASS** |
| **Gate D** | Canonical reference $P_0$, same-cell bridge & 5-consec EOL | XJTU Batch-3 bridge fit: `0.2C: +0.1170`, `0.5C: +0.0224`, `1.0C: 0.0`, `2.0C: -0.0064`, `3.0C: +0.0043`, `5.0C: +0.0280 Ah`. Censoring manifest (`74` eligible cells): `6` `TRUE_EOL`, `48` `STUDY_TERMINATION` (preserved right-censored), `20` `NO_CANONICAL_ANCHORS` (`e=1` only). | **PASS** |
| **Gate E** | Physical-cell-disjoint frozen splits & admissibility check | Zero prohibited patterns in `CAUSAL_OPERATIONAL_FEATURES`; frozen SHA256 splits `R1` (`8` folds), `R2` (`2` folds), `R3` (`5` folds XJTU B1-B3), `R4` (`1` fold). Protocol separability audit across XJTU B4-B6 = `99.85%` (confirming need for protocol-aware likelihood!). | **PASS** |

---

## 2. Exact Event Distribution by Family & Batch

| Source :: Batch :: Event Code | Count | Physical Meaning |
| :--- | ---: | :--- |
| `XJTU::Batch-1::0` / `1` / `99` | `3,210` / `8` / `1` | `1.0C` canonical checks (`0`), `cyc 1 0.2C` checks (`1`), `cyc 390 V=4.6397V` quarantined (`99`) |
| `XJTU::Batch-2::0` / `1` | `3,727` / `15` | `3C` stress with `1.0C` full checks (`0`) & `0.2C` initial checks (`1`) |
| `XJTU::Batch-3::0` / `1` | `920` / `3,696` | Rotating `{0.5, 1, 2, 3, 5}C` same-cell rate bridge (`e=0` at `1C`, `e=1` other rates) |
| `XJTU::Batch-4::0` / `1` / `2` | `945` / `8` / `4,725` | Mixed `{0.5..5}C` to `3.0V` (`e=2`) + periodic `1.0C` `[test capacity]` (`e=0`) |
| `XJTU::Batch-5::0` / `4` / `99` | `173` / `12,400` / `16` | Random walk operational (`e=4`), periodic `1.0C` `[test capacity]` (`e=0`), `16` trivial/corrupt (`99`) |
| `XJTU::Batch-6::1` / `3` | `1,461` / `6,943` | Fixed-duration GEO operational (`e=3`) + `0.5C` `[test capacity]` (`e=1`, bridged via B3) |
| `CALCE::CS2::0/1/2/99` | `1,742` / `4,270` / `25,989` / `1,721` | `0.5C` canonical (`0`), `0.2C Step 5` / non-0.5C (`1`), partial Steps `6-9` (`2`), `CS2_3/9` (`99`) |
| `CALCE::CX2::0/1/2/99` | `5,487` / `7,033` / `4,947` / `5,591` | `0.5C` canonical (`0`), non-0.5C full (`1`), incomplete (`2`), `CX2_3/8` (`99`) |
