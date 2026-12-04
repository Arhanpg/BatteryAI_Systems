# Local Raw Data Availability & Verified Signal Conventions (Stage 0)

**Generated (UTC):** 2026-12-04T18:17:00Z  
**Workspace Root Inspected:** `D:\Battery datasett`

---

## 1. Cohort-by-Cohort Availability Matrix

| Cohort | Required Source | Local Path | Status on Disk | Cell / Record Scope Verified | Suitability for EC-SSM v2 |
|---|---|---|---|---|---|
| **XJTU** (LiShen 18650 NCM523, 2.0 Ah) | Zenodo 10963339 (`Batch-1`..`Batch-6`) | `D:\Battery datasett\XJTU Dataset\drive-download-20260902T190928Z-1-001.zip` (1,768,122,031 B) & `-002.zip` (668,663,143 B) | **PRESENT & INTACT** | All `55` `.mat` cells + `Codes/*.m` + `Data Introduction-English.pdf` + `Temperature_Compensation_Data.mat`. Note `Batch-6/Sim_satellite_battery-4.mat` is in `-001.zip`; `-1,2,3,5,6,7,8` in `-002.zip`. | **PRIMARY COHORT READY** (pending Stage 1 Gate A–E parser & frozen manifests). B4–B6 = 24 naturally mixed-event cells; B1–B3 = 31 full-depth / multi-rate cells. |
| **CALCE** (UMD Arbin / Cadex) | calce.umd.edu/data | `D:\Battery datasett\University of maryland\*.zip` | **PRESENT & INTACT** | `91` ZIP archives (`2,153` members): `CS2` (`13` zips incl. `CS2_5/6/24/25`, `CS2_3/9`, `CS2_8/21`, `CS2_7`, `CS2_33..38`), `CX2` (`12` zips), `A123` (`16` zips = 2 physical cells `A1-007`/`A1-008` in OCV/DST/US06/FUDS characterization), plus `48` auxiliary zips (`Capacity*`, `Impedance*`, `PLN*`, `SOC*`, `SP1..3*`) + `4` non-targeted TXT/CSV archives (`CS2_21`, `CS2_8`, `CX2_31`, `CX2_4`). | **AUXILIARY / CROSS-LAB COHORT READY** (after Stage 1 raw Arbin step reconstruction, workbook chronological sort via `Date_Time`, and quarantine of `A123` & duplicate/truncated TXT). `CS2_5, CS2_6, CS2_24, CS2_25` verified to have periodic `0.2C` Step 5 full RPT + Steps 6–9 partial windows. |
| **MIT/Stanford** (Severson/Attia A123 LFP 1.1 Ah) | data.matr.io/1 (`2017-05-12`, `2017-06-30`, `2018-04-12` / `archive.zip`) | Missing canonical `archive.zip` (~8.37 GB). Truncated fragment at `EV_ACCELERATOR_PROJECT\work\080e9bc874f10386_2018-02-20_batchdata_updated_struct_errorcorrect.mat` (1,367,343,104 B) | **BLOCKED — CANONICAL ARCHIVE MISSING** | Historic Phase 1 `parts/MIT/` contains 141 derived `.parquet` tables (`2017-05-12` [46], `2018-02-20` [47], `2018-04-03_varcharge` [2], `2018-04-12` [46]). Folder `MIT Standford\` contains unrelated Onori/Stanford datasets (`8jnr5` LG M50T, `ju325` joule_declass, `COBRAPRO`, `ML_SOC_Estimation`) and processed `SOHbenchmark-main.zip` (`min_batch-*.mat`), plus 3 Onori PDFs (`106.pdf`, `1-s2.0-S2352340921001785-main.pdf`, `692f51...pdf`). | **MARKED BLOCKED AT GATE A/C.** Cannot use historic v1 `parts/MIT/` or binned `SOHbenchmark` to substitute for raw `archive.zip`. R3 synthetic censoring runs on verified XJTU B1–B3 (31 cells) until canonical MIT `archive.zip` is restored. |
| **NASA Randomized Battery Usage (RW)** | NASA PCoE RW repository | *Not found* on `D:\Battery datasett` (`Nasa-Battery-main.zip` 215.4 MB contains only 34 constant-current PCoE files `B0005.mat`..`B0044.mat`) | **MISSING LOCALLY** | None (RW 28-cell cohort not mounted). | Report reduced external cohort evidence cleanly; optional `src_v2/ingest/nasa_rw.py` schema/fixture adapter supported without pretending dataset exists locally. |
| **Oxford OBDD1** | Oxford ORA (`Oxford_Battery_Degradation_Dataset_1.mat`) | *Not found* on `D:\Battery datasett` (`Oxford-Lithium-Ion-Battery-SOC-prediction-AI-main.zip` 838 KB has `.ipynb` + PNGs only) | **MISSING LOCALLY** | None (8 pouch Artemis cells not mounted). | Report reduced external cohort evidence cleanly; optional `src_v2/ingest/oxford_obdd1.py` schema/fixture adapter supported. |

---

## 2. Raw Signal Polarity, Metadata, and Protocol Evidence Verified Directly in Stage 0

### 2.1 XJTU Raw Signal Verification (`Data Introduction-English.pdf`, `Codes/Extract_features/main_*.m`, & Raw `.mat` Inspection)
- **Nominal cell specs (`Data Introduction-English.pdf` p. 1):** LISHEN 18650 `LiNi0.5Co0.2Mn0.3O2`, $Q_{\text{nom}} = 2.0\text{ Ah}$ (`2000 mAh`), $V_{\text{nom}} = 3.6\text{ V}$, $V_{\max}=4.2\text{ V}$, $V_{\min}=2.5\text{ V}$, cycler `ACTS-5V10A-GGS-D` @ `1 Hz`.
- **Verified Current Polarity Convention:**
  - `current_A > 0` = **CHARGE** (confirmed directly in `Codes/Extract_features/get_CC_data.m`: `find(cycle_i_data.current_A > 0)` and in Cycle 1 `I=[-0.40, +1.00]` where $+1.00\text{ A} = 0.5\text{C}$ charge).
  - `current_A < 0` = **DISCHARGE** (`-0.40 A = 0.2C`, `-1.00 A = 0.5C`, `-2.00 A = 1C`, `-4.00 A = 2C`, `-6.00 A = 3C`, `-10.00 A = 5C`).
- **Verified Raw Cycle Descriptions (`data[i].description`) & Protocol Behavior:**
  - **Batch-1 (`2C`, 8 cells):** Cyc 1 = `'0.5C charge and 0.2C discharge [test capacity]'` ($V \in [2.5, 4.2]$); Cyc $2\dots N$ = `'2C charge and 1C discharge'` ($V \in [2.5, 4.2]$). Note check needed in Stage 1 for reported 4.6397 V spike.
  - **Batch-2 (`3C`, 15 cells):** Cyc 1 = `'0.5C charge and 0.2C discharge [test capacity]'`; Cyc $2\dots N$ = `'3C charge and 1C discharge'`.
  - **Batch-3 (`R2.5`, 8 cells):** Cyc 1 = `'0.5C charge and 0.2C discharge [test capacity]'`; rotating every 5 cycles (`{0.5C, 1C, 2C, 3C, 5C}` full discharge to `2.5V`). Source script `main_3.m` used `findpeaks` + non-causal `spline`. **Provides exact same-cell multi-rate bridge ($0.5\text{C}\leftrightarrow 1\text{C}\leftrightarrow 2\text{C}\leftrightarrow 3\text{C}\leftrightarrow 5\text{C}$ + initial $0.2\text{C}$)!**
  - **Batch-4 (`R3`, 8 cells):** Cyc 1 = `'0.5C charge and 0.2C discharge [test capacity]'`; every 6 cycles (`2..6`, `8..12`, ...): `'2C charge and {0.5,1,2,3,5}C discharge to 3V'` (`OP_PARTIAL_VOLTAGE`, truncated at 3.0 V); every 6th cycle starting at `cyc=7` (`7, 13, 19, ...`): `'2C charge and 1C discharge [test capacity]'` ($V \in [2.5, 4.2]$).
  - **Batch-5 (`RW`, 8 cells):** Cyc `1..20`: `'0.5C charge and random discharge'` (`[2,8] A`, `2..6 min` or `3.0V`, `OP_DYNAMIC_RANDOM`); every 11th cycle starting at `cyc=21` (`21, 32, 43, ...`): `'1C charge and 1C discharge [test capacity]'` ($V \in [2.5, 4.2]$); operational cycles in between: `'3C charge and random discharge'`.
  - **Batch-6 (`Sim_satellite`, 8 cells):** Cyc 1 = `'0.5C charge and 0.2C discharge [test capacity]'` (`~1.98–2.00 Ah`); GEO duty cycles: `'2.0C charge and 0.67C discharge'` (`1.334 A` for orbital eclipse durations 5–72 min, $V \ge 3.44\text{ V}$, `0.111–1.556 Ah`, `OP_PARTIAL_DURATION`); approx every 5–6 cycles (`7, 13, 19, 24, ...`): `'1.0C charge and 0.5C discharge [test capacity]'` ($V \in [2.5, 4.2]$, `~1.92 Ah` initially).
  - **Primary Rate Mismatch Confirmed:** Initial Cyc 1 `[test capacity]` is **0.2C**, B4/B5 periodic `[test capacity]` is **1.0C**, and B6 periodic `[test capacity]` is **0.5C** — directly justifying `DIAG_FULL_NONCANONICAL` vs `DIAG_FULL_CANONICAL` rate calibration!

### 2.2 CALCE Raw Signal Verification (`University of maryland\*.zip`)
- **Verified Current Polarity Convention (Arbin Excel workbooks):**
  - `Current(A) > 0` = **CHARGE** (`Charge_Capacity(Ah)` increments cleanly on `Step_Index=2,3` or `6,7`).
  - `Current(A) < 0` = **DISCHARGE** (`Discharge_Capacity(Ah)` increments cleanly on `Step_Index=5, 7, 9`, e.g., `-0.22 A`, `-0.55 A`, `-1.35 A`).
- **Root Cause of Historic CALCE High-SOH & Counter Bugs:**
  - Arbin workbooks accumulate `Discharge_Capacity(Ah)` across multiple cycles inside each Excel workbook (`dc_max` up to `25.5 Ah` in `CS2_5`, `36.1 Ah` in `CS2_24`, `54.3 Ah` in `CX2_16`, `61.7 Ah` in `CX2_34`!).
  - `CS2_5` & `CS2_6` cycle `3.3–3.78V <-> 2.70V` (lower partial window, `Step_Index=6..9`) and periodically perform a full `4.20V -> 2.70V` `-0.22A` (0.2C) checkup on `Step_Index=5` (`1.116 Ah` in sample workbook!).
  - `CS2_24` & `CS2_25` cycle `4.20V <-> 3.78V` (upper partial window, `Step_Index=6..9`) with periodic `-0.22A` full `4.20V -> 2.70V` checkups on `Step_Index=5`!
  - `CS2_3` (`CS2_3_10_04_12.xlsx`) executes multi-rate sweeps within each workbook (`-0.11A`, `-0.22A`, `-0.55A`, `-1.10A`, `-1.65A`, `-2.20A` on `Step_Index=6,11,16,21,26,31`).
  - `A123_*` (`16` ZIPs) contain multi-temperature OCV and DST/US06/FUDS dynamic drive characterization workbooks on two cells (`A1-007`, `A1-008`), where one Arbin `Cycle_Index=1` concatenates initial discharge + DST + US06 + FUDS (`dc_max = 4.027 Ah` for a `1.1 Ah` cell!). Must be quarantined (`NON_AGING_CHARACTERIZATION`).
  - **`identity_evidence.py` Bug Found:** Line 29 selects `Test_Time(s)` instead of `Date_Time`, yielding bogus `1970-01-01 00:00:00.000147` workbook dates in `calce_workbook_metadata.csv`. Stage 1 parser reads actual `Date_Time` + Arbin Excel date ordering.

