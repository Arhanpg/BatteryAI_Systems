# Gate B: Polarity, Timestamps & Independent Capacity Integration QC Report

- **Signal Polarity:** `NEGATIVE_DISCHARGE` verified on all raw XJTU (`.mat`) and CALCE Arbin (`.xlsx`/`.xls`) waveforms ($I < 0 \implies$ discharge).
- **Timestamp Resets:** XJTU `relative_time_min` phase resets segmented at $\Delta t < 0$; CALCE workbooks sorted chronologically via actual internal `Date_Time` + numeric `(MM, DD, YY)` tie-breaker.
- **Arbin Counter Bug Remediation:** Cumulative multi-workbook `Discharge_Capacity(Ah)` (`up to 61.7 Ah`) replaced with per-step delta $\Delta Q$ verified against trapezoidal $\int I_{\text{dis}}\,dt / 3600$.
- **QC Outliers (> 1% Counter Discrepancy):** **`0` diagnostic anchors flagged** ([`capacity_integration_qc_flags.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/data_v2/raw_manifests/capacity_integration_qc_flags.csv) has zero rows).
- **Decision:** **PASS.**
