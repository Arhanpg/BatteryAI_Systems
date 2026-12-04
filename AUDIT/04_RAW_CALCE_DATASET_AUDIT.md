# Phase 2: Raw CALCE (University of Maryland) Dataset Forensic Audit

**Audit Scope:** All 91 ZIP archives in `D:\Battery datasett\University of maryland\` (`2,153` archive members, `4,656,952,721` bytes = `4.66 GB` uncompressed), all `1,390` Excel/CSV/TXT members inside the 43 `CS2`/`CX2`/`A123` archives inspected via streaming parsers, sampled members from the remaining 48 archives (`Capacity`, `Impedance`, `PLN`, `SOC`, `SP1`–`SP3`), `outputs/phase1/parts/CALCE/*.parquet`, and `model_ready_all_sources.parquet`.  
**Generated Data Manifests:**
- [`CALCE_FILE_INVENTORY.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/CALCE_FILE_INVENTORY.csv) (2,153 members across all 91 ZIP archives)
- [`CALCE_WORKBOOK_INSPECTION.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/CALCE_WORKBOOK_INSPECTION.csv) (1,390 member parses across 43 archives)
- [`CALCE_CELL_LEVEL_STATISTICS.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/CALCE_CELL_LEVEL_STATISTICS.csv) (43 archive-level summaries)
- [`CALCE_PROTOCOL_AUDIT.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/CALCE_PROTOCOL_AUDIT.csv)
- [`CALCE_QUALITY_FLAGS.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/CALCE_QUALITY_FLAGS.csv)
- [`CALCE_CHANNEL_AVAILABILITY.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/CALCE_CHANNEL_AVAILABILITY.csv)
- [`CALCE_PROVENANCE_MANIFEST.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/CALCE_PROVENANCE_MANIFEST.csv)
- [`calce_other_subfamilies_sample.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/tools/calce_other_subfamilies_sample.json)

---

## 1. Corpus Inventory Across All 91 CALCE Archives (`VERIFIED_FACT`, HIGH)

Total members across all **91 ZIP archives**: **2,153 files** (`1,019 .xlsx`, `735 .csv`, `284 .txt`, `97 .xls`, `16 .mat`, `1 .db`, `1 .ini`), **`4,656,952,721` bytes uncompressed**.

| Subfamily | ZIP Archives | Total Members | Uncompressed Size | Phase 1 Ingestion Status | Physical / Protocol Role |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `CS2` | 15 | 607 | `1.518 GB` | **11 included, 2 excluded, 2 failed (`0` rows)** | LiCoO2 prismatic, `1.10 Ah` nominal (`32,180` rows in `parts/CALCE`) |
| `CX2` | 12 | 745 | `1.650 GB` | **8 included, 2 excluded, 2 failed (`0` rows)** | LiCoO2 prismatic, `1.35 Ah` nominal (`16,090` rows in `parts/CALCE`) |
| `A123` | 16 | 39 | `0.269 GB` | **16 included (`2–6` cycles each -> dropped by `lookback=32`)** | LFP `18650`, 8 OCV & 8 DST/US06/FUDS temp-condition folders (`36` rows total!) |
| `Capacity` | 5 | 67 | `0.291 GB` | **IGNORED by Phase 1** | PLN cell initialization/capacity tests (`.xls`/`.xlsx`, multiple `Channel_*` sheets) |
| `Impedance` | 5 | 629 | `0.002 GB` | **IGNORED by Phase 1** | EIS frequency sweeps (`.csv`, e.g. `0.0125 Hz..`) for PLN cells |
| `PLN` | 1 | 1 | `0.000 GB` | **IGNORED by Phase 1** | `PLN_Number_SOC_Temp_StoragePeriod.xlsx` calendar storage metadata table |
| `SOC` | 8 | 24 | `0.688 GB` | **IGNORED by Phase 1** | `PL12`/`PL14` `0%–100%` SOC 2C cycling (`SOC_0-100_2C.zip`, thermal rise tests) |
| `SP1` / `SP2` / `SP3` | 29 (`8+13+8`) | 41 | `0.239 GB` | **IGNORED by Phase 1** | `SP20` cell incremental-OCV, aging & multi-temp cycling tests |
| **Total** | **91** | **2,153** | **`4.657 GB`** | **43 parsed (`48` ignored = 52.7% of ZIPs)** | **35 included in `model_ready_all_sources.parquet` (`44,198` rows; only 19 pass `lookback=32`)** |

---

## 2. Streaming Inspection Findings Across the 43 Parsed Archives (`VERIFIED_FACT`, HIGH)

Inspecting all `1,390` Excel/CSV/TXT files across the 43 `CS2`/`CX2`/`A123` archives:
- **`OK` `Channel_*` workbooks parsed:** `955` (`541` `CS2`, `412` `CX2`, `2` `A123`) containing **`15,871,024` raw time-series observations** (`8,481,681` `CS2`, `7,337,655` `CX2`, `51,688` `A123`).
- **Four Failed Cells (`ZERO_EXTRACTED_CYCLES`) — Root Cause Verified (`VERIFIED_DEFECT`, HIGH):**
  - **`CS2_21.zip`** (`22 .txt`), **`CS2_8.zip`** (`35 .txt`), **`CX2_31.zip`** (`80 .txt`), and **`CX2_4.zip`** (`121 .txt` + `107 .csv` with UTF-16 BOM) failed in Phase 1 **solely because they store raw test logs as Arbin/Maccor tab-delimited `.txt`/`.csv` files instead of `.xlsx`/`.xls`**, which `phase1/pipeline.py` never attempts to read (`CALCE_WORKBOOK_INSPECTION.csv`: `383` `TEXT_OR_CSV_MEMBER` rows across 6 cells).
  - Crucially, the raw `.txt` header explicitly includes `Time`, `mV`, `mA`, **`Temperature`**, and `Capacity`, meaning usable data (including temperature!) exists on disk for those 4 dropped cells.
- **Additional File-Format Anomalies Inside Included Archives:**
  - **Chartsheet-first workbooks (`44` files):** `openpyxl` raises `AttributeError: 'Chartsheet' object has no attribute 'iter_rows'` on `34` `A123_*`, `4` `CS2_*` (e.g., `CS2_24/CS2_24_8_19_13.xlsx`), and `6` `CX2_*` (e.g., `CX2_3/cx2_3_6_10_11.xlsx`) files whose first sheet is a Chartsheet or non-`Channel_*` sheet.
  - **MS Office temp lock files (`3` `BadZipFile`s):** `~$A1-007-*.xlsx` lock files are zipped inside `A123_DST-US06-FUDS-0.zip`, `A123_DST-US06-FUDS-40.zip`, and `A123_OCV30-20120625.zip`.
  - **Misnamed `.xls` files (`4` `XLRDError`s):** `CS_2_5_15_12_calibration.xls` and calibration sheets in `CS2_24`, `CS2_25`, `CS2_5`, `CS2_6` have `.xls` extension while actually formatted as `.xlsx`.
  - **Empty/non-channel workbook:** `CX2_34/CX2_34_8_16_10.xlsx` (`NO_CHANNEL_SHEET`) uses a non-`Channel_*` sheet name with empty rows.

---

## 3. Channel Availability, Cumulative Counters, Holdouts & Sensor Anomalies

1. **Near-Total Absence of Temperature in `CS2` & `CX2` Excel Workbooks (`VERIFIED_FACT`, HIGH):**
   - `has_temperature = False` across **100% (`27/27`)** of `CS2` and `CX2` `.xlsx` cell archives (`CALCE_CHANNEL_AVAILABILITY.csv`), whereas `Internal_Resistance(Ohm)` is populated across all `23` parsed `CS2`/`CX2` archives (`0.0706–0.1790 Ω` median in cycling cells). Only `A123_DST-US06-FUDS-20` has temperature among the `955` `OK` workbooks.
   - Consequence: `temperature_available` in `model_ready_all_sources.parquet` is `0.0` for all **`44,162`** `CS2`/`CX2` rows vs `1.0` for all `117,729` MIT and `27,642` XJTU rows (and all `36` CALCE `A123` rows) — creating a direct lab-identity channel leak (`ISS-016`).

2. **Manual Holdouts (`CALCE:CS2_3`, `CS2_9`, `CX2_3`, `CX2_8`) Verified Against Raw Counters (`VERIFIED_FACT`, HIGH):**
   - `CS2_3`: workbook `cyc_cap_max = 6.213 Ah`, reversed sheet timestamps (`2012-09 -> 2011-09`), `833` raw vs `329` Phase-1 cycles.
   - `CS2_9`: workbook `cyc_cap_max = 6.700 Ah`, timestamps `2011-10 -> 2011-09`, `180` raw cycles.
   - `CX2_3`: **`89,648` raw recognized cycles vs `3,504` valid `>= 0.02 Ah` cycles** (`cyc_cap_max = 5.665 Ah`, chronological reversal `2013 -> 2010`), mixed with `2 .txt` files.
   - `CX2_8`: workbook cumulative `Discharge_Capacity(Ah)` reaches **`142.57 Ah`** over just `30` raw cycles (`parts/CALCE` = `32` rows).

3. **Unresolved Counter & Sensor Bugs in Included `CS2`/`CX2` Cells (`VERIFIED_DEFECT`, HIGH):**
   - **Cumulative/multi-discharge capacity leakage into included cells:** Even *after* excluding the 4 manual holdouts, raw workbook `cyc_cap_max_ah` exceeds nominal capacity (`1.10 / 1.35 Ah`):
     - `CS2_7`: **`2.453 Ah`** (`SOH = 2.23`); `CX2_16`: **`12.497 Ah`** (`SOH = 9.26` -> truncated by `soh <= 1.30` in `load_frame()`, leaving `42` rows > 1.30 in Parquet); `CS2_24`: `1.472 Ah`; `CS2_25`: `1.533 Ah`; `CS2_5`: `1.513 Ah`; `CS2_6`: `1.419 Ah`.
     - These residual high capacities stem from `phase1/pipeline.py` reading multi-cycle or non-resetting `Discharge_Capacity(Ah)` Arbin counters directly rather than integrating `I(t) dt` over clean single cycles.
   - **Chronological Ordering Error Across Multi-Workbook Sequences:** Notice in `CALCE_CELL_LEVEL_STATISTICS.csv` that alphabetical workbook sorting inside ZIPs frequently orders later years/dates **after or before** earlier ones (`CS2_33`: `dt_start 2010-09-27` -> `dt_end 2010-09-06`; `CS2_34`: `09-24 -> 09-08`; `CS2_35`: `10-08 -> 09-08`; `CS2_3` & `CS2_9`: `2012 -> 2011`; `CX2_3`: `2013 -> 2010`), because Arbin filenames use `M_DD_YY` string sorting without zero-padded dates (`10_14_11` sorts before `9_4_11`). `phase1/pipeline.py:240` also increments `offset += len(g)` rather than `Date_Time` chronological sorting + `max(cycle)`.
   - **Voltage Polarity / Over-range Glitches:** Raw time-series `CS2_5` (`v_min = -2.5382 V`, `v_max = 5.3099 V`) and `CS2_6` (`v_min = -2.5440 V`, `v_max = 5.2748 V`) contain inverted/over-range terminal voltage samples (`phase1` retains `voltage_min = -2.538 V` verbatim).
   - **Partial-Window Cells & False EOL:** `CS2_5` (`6,918` model-ready rows), `CS2_6` (`6,242`), `CS2_24` (`4,987`), `CS2_25` (`6,720`) represent **`24,867 / 44,198 = 56.26%`** of all included CALCE rows and begin near partial capacity windows, causing Phase 1 to assign **`eol_cycle = 1..3`** and **`rul_cycles` down to `-6,959`**.

4. **Physical-Identity & Lookback Issue on All 16 `A123_*` Archives (`SCIENTIFIC_AMBIGUITY` / `VERIFIED_DEFECT`, HIGH):**
   - Each `A123_*` ZIP represents a **temperature/test condition** (`0, 10, 20, 25, 30, 40, 50, -10 °C` for OCV and `DST-US06-FUDS`), NOT necessarily 16 physically distinct batteries, and only `2–6` `cycle_index` values survive into `model_ready_all_sources.parquet` (`36` rows total).
   - All `16` A123 cells are **retained in `model_ready_all_sources.parquet`**, **included in `RobustScalerNumpy` and Phase 2 tabular Ridge/PCR**, and **silently dropped (`0` sequences) by every Phase 2–4 recurrent model with `lookback=32`**.
