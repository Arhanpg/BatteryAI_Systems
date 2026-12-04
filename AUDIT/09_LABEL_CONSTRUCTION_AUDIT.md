# Phase 9: Target & Label Construction Audit (SOH, RUL, EOL)

**Primary Code & Artifacts:** [`phase1/pipeline.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase1/pipeline.py), [`phase3/data.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase3/data.py), [`outputs/research/label_audit/label_audit.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/research/label_audit/label_audit.json), [`AUDIT/data/SOH_LABEL_AUDIT.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/SOH_LABEL_AUDIT.csv), [`AUDIT/data/RUL_LABEL_AUDIT.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/RUL_LABEL_AUDIT.csv), [`AUDIT/data/EOL_CENSORING_AUDIT.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/EOL_CENSORING_AUDIT.csv)

---

## 1. Mixed SOH Label Definitions (`VERIFIED_DEFECT`, HIGH)

In `phase1/pipeline.py:358–360`:
- **`soh_nominal`** = `discharge_capacity_ah / nominal_capacity_ah` (populated **only for CALCE CS2 [`1.10` Ah] and CX2 [`1.35` Ah]**, representing `44,162 / 44,198 = 99.92%` of CALCE rows, `23.30%` of total dataset).
- **`soh_relative_baseline`** = `discharge_capacity_ah / median(first 10 cycles)` (used via `.fillna()` for **CALCE A123, ALL 141 MIT cells, and ALL 55 XJTU cells** = `145,407` rows, `76.70%` of total dataset).
- **Mean / Distribution Divergence Across Sources (`FEATURE_PHYSICAL_VALIDITY.csv`):**
  - **CALCE (`44,198` rows):** `mean = 0.4590`, `median = 0.3023`, `min = 0.0304`, `max = 1.4993`. Driven by 4 long partial-voltage-window cells (`CS2_5, CS2_6, CS2_24, CS2_25` = `24,867` rows = `56.3%` of CALCE!) whose median `soh_nominal` is **`0.215–0.266`**, whereas `soh_relative_early` mean on CALCE is **`~0.859`** (`diff = ~0.40 SOH`!).
  - **MIT (`117,729` rows):** `mean = 0.9649`, `median = 0.9815`, `min = 0.7459`, `max = 2.6995` (mostly flat plateau around `0.98`, narrow range `0.80–1.01`).
  - **XJTU (`27,642` rows):** `mean = 1.0745`, `median = 1.0159`, `min = 0.1040`, `max = 1.9063` (Batch-6 orbital cycles distort native SOH above `1.0`!).
- **Global Per-Cell Denominator Leakage Note (`SCIENTIFIC_AMBIGUITY`):** For cells with `< 10` cycles (e.g., all 16 CALCE A123 cells with `2` or `6` cycles), `median(first 10 cycles)` normalizes by the entire cell lifetime. For longer cells, normalization depends on cycles `1..10`, which strictly precede test windows `[t-32..t-1] -> t` only once `t > 42`.

---

## 2. EOL & RUL Right-Censoring and Post-EOL Negatives (`VERIFIED_DEFECT`, HIGH)

1. **Heavy Right-Censoring (`FEATURE_CATALOGUE.csv`):**
   - `eol_cycle` (`soh <= 0.80`) is observed in only **`79 / 231` cells (`34.2%` of cells; `82,299 / 189,569 = 43.41%` of rows)**:
     - **MIT:** Only `39 / 141` cells (`27.7%` of cells; **`19.57%`** of rows) reach `soh <= 0.80` (`94,695` MIT rows have `NaN` RUL!). Many Severson cells end right at `~0.80–0.82` or above.
     - **CALCE:** `20 / 35` cells (`19 CS2/CX2` + `1` A123 at `-10°C`) reach `<= 0.80` (**`99.92%` of CALCE rows** have `eol_observed = True`, only `34` rows NaN).
     - **XJTU:** `20 / 55` cells (`36.4%` of cells; `54.63%` of rows) have `eol_observed = True` (`12,541` rows NaN).
2. **Spurious Early `eol_cycle = 1..3` on Partial Cycling (`FEATURE_PHYSICAL_VALIDITY.csv:175-177`):**
   - On CALCE `CS2_5, CS2_6, CS2_24, CS2_25` and XJTU Batch-6, initial partial cycles already register `soh <= 0.80`, setting **`eol_cycle = 1`, `2`, or `3`**.
   - As a result, `rul_cycles = eol_cycle - cycle_index` becomes **deeply negative** after cycle 2–3: **`min = -6,959.0` cycles on CALCE (`median = -1,329.0`)** and **`min = -1,299.0` on XJTU (`median = -105.0`)**!
3. **Training Consequences (`phase2` vs `phase3`):**
   - `phase2/train.py` fails to mask `rul_cycles < 0`, regressing a strictly positive `softplus` RUL head against `-6,959`.
   - `phase3/data.py:100` filters `rul_cycles >= 0`, which drops all post-EOL rows — leaving only **`1,336` RUL evaluation rows** across all CALCE LODO test data (`5.4%` of CALCE sequences!) and **`6,365`** out of `21,017` mixed test sequences (`30.3%`).
   - Thus RUL metrics do **not** reflect long-life censored batteries (`72.3%` of MIT cells and `63.6%` of XJTU cells are excluded from RUL evaluation entirely), creating severe **survivorship / early-failure selection bias**.
