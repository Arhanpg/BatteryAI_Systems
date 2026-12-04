# Phase 7: Cross-Dataset Comparability & Domain-Shift Audit

**Evidence Sources:**
- [`AUDIT/data/CROSS_SOURCE_COMPARABILITY_MATRIX.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/CROSS_SOURCE_COMPARABILITY_MATRIX.csv)
- [`AUDIT/data/CROSS_SOURCE_PROTOCOL_MATRIX.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/CROSS_SOURCE_PROTOCOL_MATRIX.csv)
- [`AUDIT/data/CROSS_SOURCE_LABEL_COMPARISON.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/CROSS_SOURCE_LABEL_COMPARISON.csv)
- [`AUDIT/features/FEATURE_PHYSICAL_VALIDITY.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/features/FEATURE_PHYSICAL_VALIDITY.csv)

---

## 1. Cross-Source Physical, Chemistry & Telemetry Matrix

| Dimension | CALCE (Univ. of Maryland) | MIT / Stanford (Severson et al.) | XJTU | Cross-Source Comparability Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Cells (model-ready / seq)** | `35` / `19` (`16` A123 dropped) | `141` / `141` (`4` batches) | `55` / `55` (`6` batches) | Heavy class imbalance (`MIT` = `62.1%` of rows) |
| **Chemistries** | `LiCoO2` (CS2/CX2) + `LiFePO4` (A123) | `LiFePO4` / graphite (`A123 APR18650M1A`) | `LiNiCoMnO2` (NCM) (mixed Batches 1–6) | Genuine cathode chemistry differences (`3.1V` LFP plateau vs `3.8V` LCO/NCM) |
| **Nominal Capacity** | `1.10 Ah` (CS2), `1.35 Ah` (CX2), unmapped `A123` (`~2.3`? / dynamic Ah) | `1.10 Ah` (datasheet, unused by Phase 1!) | `~2.0 Ah` (unused by Phase 1!) | Only CS2/CX2 use `soh_nominal`; MIT/XJTU/A123 use `soh_relative_baseline` |
| **Voltage Window (median)** | `2.70 V – 4.20 V` | `2.00 V – 3.60 V` | `2.50 V – 4.20 V` | `voltage_min` / `voltage_max` almost completely partition LFP vs LCO/NCM |
| **Temperature Channel** | `0.08%` (`36` A123 rows only; **99.92% NaN**) | `100.0%` (`~34.2°C` median; `400°C` outlier) | `100.0%` (`~24.4°C` median) | Binary missingness distinguishes CALCE CS2/CX2 from MIT+XJTU |
| **Internal Resistance (IR)** | `100.0%` (`~0.089` $\Omega$ median) | `100.0%` (`~0.016` $\Omega$ median) | **`0.0%` (`100% NaN`)** | Binary missingness distinguishes XJTU from CALCE+MIT |
| **Time Units in Phase 1** | **Seconds** (`charge_duration_s ~ 3,661`) | **Minutes** mislabeled `_s` (`~26.8`) | **Seconds** (`~2,960`) | **60x implicit unit mismatch** in duration & slope features (`VERIFIED_DEFECT`) |
| **Capacity Curve (`qdlin_*`)** | Cumulative workbook `Qd` (`min ~ +13.9 Ah`) | Interpolated `Qdlin` (`min ~ -0.00025 Ah`) | Per-cycle reset `Qd` (`min = 0.0` constant!) | **Three incompatible physical meanings** under identical column names |
| **Protocol Mixing** | Partial-V (`56%`: CS2_5,6,24,25), standard CC-CV (`CS2/CX2`), short OCV/DST (`A123`) | Multi-step fast-charging policies (`2017-05-12` to `2018-04-12`) | Fixed/random/satellite GEO (`Batch-1..6`) | Domain shift combines *both* real electrochemistry and protocol/unit artifacts |

---

## 2. Label Semantics Divergence Across Sources (`CROSS_SOURCE_LABEL_COMPARISON.csv`)

- **CALCE Native vs Relative SOH:** `mean(soh) = 0.4590` vs `mean(soh_relative_baseline) = 0.8586` (mean abs diff `0.4087`, max `7.825`). Why? Four partial-voltage cells (`CS2_5, CS2_6, CS2_24, CS2_25`) start and remain in a narrow voltage window yielding `~0.22–0.29 Ah` relative to `1.10 Ah` nominal (`soh_nominal ~ 0.22`), yet look ~`0.87` relative to their own first 10 cycles!
- **MIT EOL Threshold Shift:** Normalizing MIT by `median(first 10) ≈ 1.07 Ah` instead of `1.10 Ah` shifted almost all `2017-05-12` (`46` cells) and `2018-04-12` (`46` cells) minimum SOH values to **`0.803–0.89`**, resulting in **`0` EOL-observed cells** in those batches; **`100%` (39/39)** of MIT `eol_observed` cells come from `2018-02-20`.
- **XJTU Batch-6 Distortion:** Normalizing shallow eclipse discharges by `first-10 median = 1.0675 Ah` inflated all full `~2.0 Ah` reference discharges to `soh = 1.33–1.91`, causing `load_frame()` to silently drop `4,838 / 8,404` rows (`57.6%` of Batch-6) and retain only shallow partial-discharge depth values as "SOH labels".

---

## 3. Bottom-Line Scientific Conclusion on LODO Shift

Cross-source LODO experiments in this repository do **NOT** measure pure electrochemical or cell-to-cell domain generalization in isolation. Instead, `lodo_{CALCE, MIT, XJTU}` confounds:
1. Genuine electrochemical chemistry & temperature shift (LFP vs LCO vs NCM), **with**
2. Incompatible SOH definitions (nominal vs early-median vs partial-discharge DoD), **and**
3. Engineering unit/formula/missingness artifacts (60x time-unit bug on MIT, cumulative vs reset `qdlin_min`, `temperature_available`, `internal_resistance_ohm_available`).
