# Gate A: Identity, Provenance & Primary-Source Audit Report

- **Total provenance records:** `259` ([`data_v2/provenance_manifest.parquet`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/data_v2/provenance_manifest.parquet))
- **XJTU (LISHEN 18650 NCM523, $2.0\,\mathrm{Ah}$):** `55` verified physical cells across `Batch-1` (`8`), `Batch-2` (`15`), `Batch-3` (`8`), `Batch-4` (`8`), `Batch-5` (`8`), `Batch-6` (`8`). All `55` `VERIFIED_INCLUDE_AGING`.
- **CALCE (University of Maryland CS2/CX2 LCO & A123 LFP):** `63` records inspected -> `19` eligible longitudinal CS2/CX2 cells (`15` `VERIFIED_INCLUDE_AGING` + `4` `VERIFIED_INCLUDE_MIXED_AUXILIARY`), `36` `A123_*` `REJECTED_NON_AGING_CHARACTERIZATION` (sharing physical `A1-007`/`A1-008`), `4` `CS2_3/9/CX2_3/8` `QUARANTINED_RATE_SWEEP_OR_MIXED`, `4` Cadex `CADEX_AUXILIARY_DUPLICATE_REVIEWED`.
- **MIT (Severson et al. 2019):** `141` `MIT::UNRESOLVED` / `BLOCKED_MISSING_CANONICAL_ARCHIVE` (canonical `archive.zip` missing; `work/*.mat` truncated to `1.37 GB`).
- **NASA RW & Oxford OBDD1:** `MISSING_LOCALLY`.
- **Decision:** **PASS FOR XJTU (`55`) & CALCE (`19`); MIT/NASA/OXFORD BLOCKED/EXCLUDED.**
