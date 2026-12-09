# WLTP Battery-Pack Data, Schema & Gap Audit (`doi:10.34810/DATA2395`)

**Dataset:** *Lithium-Ion Battery Pack Cycling Dataset with CC-CV Charging and WLTP/Constant Discharge Profiles* (`de la Vega Hernández et al., Universitat Politècnica de Catalunya, 2025`, **CC BY 4.0**)  
**Audited Coverage:** **410 / 410** cycle Parquet files (`115` `Capacity_check` files + `295` `WLTP` files; `132` telemetry columns; `~0.32–0.40 s` CAN cadence).  
**External Storage Location:** `D:\Battery datasett\WLTP_Pack_DATA2395\` (`115` capacity Parquets cached locally outside Git; `295` WLTP cycles streamed & summarized deterministically — zero raw pack data committed to GitHub).

---

## 1. Topology & Telemetry Semantics
- **System Configuration:** **One single physical 3P12S pack** (`3` parallel branches `P1..P3` $\times$ `12` series Panasonic NCR18650B cells = `36` cells total). Not `36` independent test systems.
- **Channel Ontology ([WLTP_PACK_SCHEMA.csv](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_5_wltp_pack/WLTP_PACK_SCHEMA.csv)):**
  - `36` individual BMS cell voltages (`Voltage_Cell_P1S1..P3S12 [V]`)
  - `3` parallel branch currents (`Current_Actual_P1..P3 [A]`, `~0.01 A` resolution) + total pack Hall current (`Current_Actual_Battery [A]`, quantized `0.1 A`)
  - `72` cell surface temperatures (`Top`/`Bottom`) + `2` chamber ambient sensors + `ITECH IT5101` bus-bar pack resistance (`Resistance_Actual_Battery_IT5101 [Ohm]`)
  - Continuous `Semicycle` stage labels (`WLTP`, `Constant Charge`, `Capacity check Charge`, `Capacity check Discharge`, `Stand by`, `Fast Charge/Discharge`). **Important Finding:** Some `_WLTP_` files (e.g., `Cycle_012`) also embed short `Capacity check` segments, so event parsing MUST group by contiguous `(Semicycle, <=10 s gap)` blocks rather than relying on filenames alone (`1,824` blocks across `410` cycles).

---

## 2. Sensor Quality, Open-Thermistor Defect & Gap Findings
1. **Thermistor Fault Discovery (`P3S11`):** Both `Temperature_Cell_Top_P3S11 [degC]` and `Temperature_Cell_Bottom_P3S11 [degC]` read **`649.0–654.6 °C`** continuously (100% stuck open-circuit sentinel). Masking to physical battery bounds `[-10.0, 120.0] °C` across the remaining `70` functional cell thermistors isolates true thermal spread without contaminating $\Delta T_{\mathrm{cell}}(t)$.
2. **Temporal Gaps (`>10 s` / `>60 s`):** Audited per row without interpolating across gaps; cross-gap `dt` is zeroed so cumulative Ah integration never fabricates charge over maintenance/standby pauses. Within-semicycle timestamps maintain `0.32–0.40 s` cadence (`max_gap <= 0.45 s` inside continuous discharges; only `1` cross-semicycle `>60 s` gap flagged at cycle level because cycle-level `Capacity check Discharge` spans pause boundaries in `partial_data`).
3. **Dynamic WLTP Imbalance Signal Evolution:** Across `Cycles 1–410`, maximum cell-voltage spread $\Delta V_{\mathrm{cell}}(t)$ during dynamic WLTP segments climbs systematically from **`~0.55–0.70 V` (`Cycles 1–20`) to `~1.15–1.50 V` (`Cycles 250–410`)**, providing an informative pack-health & branch-imbalance indicator.
