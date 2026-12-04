# Phase 4: Raw XJTU (Xi'an Jiaotong University) Dataset Forensic Audit

**Audit Scope:** All archives in `D:\Battery datasett\XJTU Dataset\`, all 75 members inside `drive-download-20260902T190928Z-1-001.zip` (`1,768,122,031` B) and `drive-download-20260902T190928Z-1-002.zip` (`668,663,143` B), MATLAB `Codes/` scripts, all 55 `.mat` battery files, and downstream `outputs/phase1/parts/XJTU/*.parquet` and `model_ready_all_sources.parquet`.  
**Generated Data Manifests:**
- [`XJTU_FILE_INVENTORY.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/XJTU_FILE_INVENTORY.csv) (75 rows across both archives)
- [`XJTU_CELL_LEVEL_STATISTICS.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/XJTU_CELL_LEVEL_STATISTICS.csv) (all 55 cells inspected directly from `.mat` structs)
- [`XJTU_PROTOCOL_AUDIT.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/XJTU_PROTOCOL_AUDIT.csv)
- [`XJTU_CHANNEL_AVAILABILITY.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/XJTU_CHANNEL_AVAILABILITY.csv)
- [`XJTU_PROVENANCE_MANIFEST.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/XJTU_PROVENANCE_MANIFEST.csv)
- [`XJTU_QUALITY_FLAGS.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/data/XJTU_QUALITY_FLAGS.csv)

---

## 1. Archive Topology & Provenance (`VERIFIED_FACT`, HIGH)

1. **Five Archives on Disk under `D:\Battery datasett\XJTU Dataset\`:**
   - **Used cycling archives (2):**
     - `drive-download-20260902T190928Z-1-001.zip` (`1,768,122,031` B): contains 48 battery `.mat` files (`Batch-1` [8], `Batch-2` [15], `Batch-3` [8], `Batch-4` [8], `Batch-5` [8], plus `Batch-6/Sim_satellite_battery-4.mat`), `Temperature_Compensation_Data.mat` (`16,727,915` B), `Data Introduction-English.pdf` (`234,734` B), and 18 `Codes/` files (`17` MATLAB `.m` + `Codes/readme.md`).
     - `drive-download-20260902T190928Z-1-002.zip` (`668,663,143` B): contains the remaining 7 `Batch-6` `.mat` files (`Sim_satellite_battery-1, 2, 3, 5, 6, 7, 8`).
     - Combined across both archives: **75 non-directory members** totaling **`2,902,758,959` bytes (`2.90 GB` uncompressed)**.
   - **Unused auxiliary repositories on disk (3):**
     - `SOHbenchmark-main.zip` (`437,513,033` B), `XJTU-Battery-Dataset-Papers-Summary-main.zip` (`20,826,196` B), `Battery-dataset-preprocessing-code-library-main.zip` (`1,882,515` B) — present in corpus root, never parsed by `phase1/pipeline.py`.

2. **Cross-Archive Shard Split Notice (`Batch-6`):**
   - `Sim_satellite_battery-4.mat` resides inside `-001.zip`, while batteries `1, 2, 3, 5, 6, 7, 8` reside in `-002.zip` (an artifact of Google Drive multi-part ZIP splitting, NOT a separate experimental batch). Every one of the `55` raw battery `.mat` files has a matching per-cell Parquet in `outputs/phase1/parts/XJTU/` (`55/55`, `True`).

---

## 2. Internal MATLAB Schema & Channel Availability (`VERIFIED_FACT`, HIGH)

Inspecting every `.mat` file directly with `scipy.io.loadmat`:
- **Top-level keys:** Uniform `data;summary` across all 55 files.
- **`summary` struct fields (10):** `cycle_life`, `discharge_capacity_Ah`, `charge_capacity_Ah`, `discharge_mean_voltage`, `charge_mean_voltage`, `discharge_median_voltage`, `charge_median_voltage`, `discharge_power_Wh`, `charge_power_Wh`, `description`.
- **`data[cycle]` struct fields (8):** `voltage_V`, `current_A`, `temperature_C`, `relative_time_min`, `capacity_Ah`, `power_Wh`, `system_time`, `description`.
- **Lengths & Completeness:** `summary_len == data_len` across **all 55 cells** (`0` mismatches, `0` non-finite or non-positive discharge capacity entries), totaling exactly **`27,642` raw cycles** — matching `outputs/phase1/model_ready_all_sources.parquet` (`27,642` XJTU rows, `100%` `qc_included_model_ready=True`).
- **Channels & Sampling:** Uniform `dt_median_s = 1.02 s` across all 55 cells (`4,825–6,991.5` samples/cycle median). Voltage, current, temperature, relative time, and capacity are 100% present (`55/55`); internal resistance / EIS is absent (`0/55`, `has_ir = False`).

---

## 3. Batch-by-Batch Protocol, Electrical Bounds & Aging Coverage (`VERIFIED_FACT`, HIGH)

Nominal cell specification (XJTU 18650 ternary/NMC-graphite): **2.0 Ah** nominal capacity, **2.5–4.2 V** voltage window. Raw measured medians across the 6 batches:

| Batch | Cells | Cycles / Cell | Total Rows | `q_first10` Med (Ah) | `q_min` Med (Ah) | `q_max` Med (Ah) | `I` Min..Max (A) | `V` Min..Max (V) | `T` Range (°C) | Cycle Dur Med (min) | Cells Reaching 80% Rel EOL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Batch-1` (`2C_battery-*`) | 8 | `390–420` | `3,219` | `1.8970` | `1.5970` | `1.9995` | `-2.00..+4.00` | `2.500..4.6397*` | `19.2–33.0` | `57.01` | **`0 / 8`** (`min ratio 0.8196`) |
| `Batch-2` (`3C_battery-*`) | 15 | `131–322` | `3,742` | `1.8905` | `1.5980` | `1.9840` | `-2.00..+6.00` | `2.497..4.200` | `19.6–41.8` | `56.66` | **`0 / 15`** (`min ratio 0.8349`) |
| `Batch-3` (`R2.5_battery-*`) | 8 | `527–667` | `4,616` | `1.9010` | `1.5595` | `2.0100` | `-10.00..+4.00` | `2.479..4.200` | `19.3–56.3` | `54.11` | **`0 / 8`** (`min ratio 0.8315`) |
| `Batch-4` (`R3_battery-*`) | 8 | `601–799` | `5,678` | `1.8663` | `1.4035` | `1.9880` | `-10.00..+4.00` | `2.500..4.200` | `18.8–46.5` | `54.06` | **`8 / 8`** (`cyc 582–762`) |
| `Batch-5` (`RW_battery-*`) | 8 | `186–340` | `1,983` | `1.7965` | `1.4315` | `1.9400` | `-8.00..+6.00` | `2.500..4.204` | `19.3–40.1` | `42.56` | **`4 / 8`** (`cyc 206–326`) |
| `Batch-6` (`Sim_satellite-*`) | 8 | `908–1,301` | `8,404` | **`1.0675`** | **`0.1110`** | **`1.9910`** | `-1.34..+4.00` | `2.499..4.200` | `17.1–32.4` | `61.00` | **`8 / 8` AT CYCLE 2 (FALSE!)** |

*\*`Batch-1/2C_battery-1.mat` reaches an anomalous `4.6397 V` peak (above the 4.20 V cutoff of all other 54 cells).*

---

## 4. Scientific Defects & Phase 1 Ingestion Mismatches

### 4.1 Catastrophic `Batch-6` Mixed-DoD / Check-up Protocol Mishandling (`VERIFIED_DEFECT`, HIGH — `ISS-008`, `ISS-009`)
- **What exists in the raw files (`deep_checks_summary.json`):** Every `Batch-6/Sim_satellite_battery-*.mat` alternates **orbital partial-DoD cycles** (`0.111, 0.445, 0.756, 0.912, 1.023, 1.112, 1.201, ... Ah`) with **periodic full `[test capacity]` diagnostic check-ups every 6th cycle** (`cycles 1, 7, 13, ...` measuring `~1.92–2.04 Ah`). For `Sim_satellite_battery-1..8`, the raw discharge capacity of cycles `1..18` is:
  `[1.991, 0.111, 0.445, 0.756, 0.912, 1.023, 1.922, 1.112, 1.201, 1.245, 1.290, 1.334, 1.928, ...]` Ah.
- **How original XJTU authors handled it (`Codes/Extract_features/main_6.m`, `Codes/data_resample_6.m`):** Explicitly searched `contains(battery.data(i).description, '[test capacity]')` and ran `capacity_interp(...)` to assign true interpolated full-capacity SOH across intermediate partial cycles.
- **What `phase1/pipeline.py` did instead:** Ignored `description`, grouped all 8,404 orbital and check-up cycles uniformly, computed `first10_median = 1.0675 Ah` (depressed by the shallow early cycles!), and produced `SOH = 0.1040–1.9063`, yielding **`4,838` rows (`57.57%` of Batch-6) with `SOH > 1.30`**.
- **Downstream Silent Deletion (`phase2/data.py:92`):** `load_frame()` applies `df = df[df["soh"] <= 1.30]`, **deleting all 4,838 full check-up and deep orbital cycles** (`3,566` shallow cycles remain!) and stamping `eol_cycle = 2.0` (`0.111 / 1.0675 = 0.104 <= 0.80`), creating negative `rul_cycles` down to `-1,299`.

### 4.2 High Right-Censoring & Nominal Omission (`VERIFIED_FACT` / `VERIFIED_DEFECT`, HIGH)
- Across `Batch-1` (`8`), `Batch-2` (`15`), and `Batch-3` (`8`), **0 / 31 cells** cross `0.80 * first10_median` (`31` cells completely right-censored under Phase 1's EOL rule; only `12/47` non-Batch-6 cells cross 80% relative EOL).
- `phase1/pipeline.py` omits XJTU (`2.0 Ah`) from `NOMINAL_AH` (`nominal_capacity_ah = NaN`), unlike CALCE CS2/CX2. Using documented `2.0 Ah` changes starting SOH on Batches 1–5 from `~1.00` (rel) to `0.90–0.95` (`q_first10 = 1.797–1.901 Ah`), directly altering whether Batches 1–3 (`q_min ~ 1.56–1.60 Ah`, `0.78–0.80 * 2.0 Ah`) cross true 80% EOL (`1.60 Ah`).

### 4.3 Unused Original MATLAB Feature Code & `Temperature_Compensation_Data.mat` (`VERIFIED_FACT`, MEDIUM)
- `phase1/pipeline.py` bypasses `Codes/` (no use of CC/CV segmentation rules or `capacity_interp`) and resets `qdlin_min = 0.0` (`qdlin_log_abs_min = -12.0` zero-variance across all `27,642` XJTU rows in `model_ready_all_sources.parquet`). `Temperature_Compensation_Data.mat` is uninspected by any script in `phase1`–`phase7`.
