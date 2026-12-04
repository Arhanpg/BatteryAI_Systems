# Gate D: Reference Capacity Policy, Cross-Rate Bridge & Censoring Report

- **Same-Cell Rate Bridge (`XJTU Batch-3`, $P_0 = 1.0\,\mathrm{C}$):**
  - `0.2C`: `+0.11696 Ah` | `0.5C`: `+0.02238 Ah` | `1.0C`: `0.00000 Ah` | `2.0C`: `-0.00643 Ah` | `3.0C`: `+0.00429 Ah` | `5.0C`: `+0.02798 Ah`
- **Censoring-Aware 5-Consecutive-Anchor EOL Policy (`74` total cells):**
  - `TRUE_EOL`: `6` cells
  - `STUDY_TERMINATION` (preserved right-censored, `eol_event_seq=NaN`): `48` cells
  - `NO_CANONICAL_ANCHORS` (all diagnostic checks non-canonical `e=1` only, e.g. `Batch-6` `0.5C`): `20` cells
- **Decision:** **PASS.**
