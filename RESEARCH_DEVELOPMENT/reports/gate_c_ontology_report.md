# Gate C: Measurement Event Ontology Classification Report (`v2.0.0`)

- **Total Segmented Events:** `95,028` across verified XJTU & CALCE raw streams (`legacy 0–5 retired -> unified {0,1,2,3,4,5,6,7,99}`).
- **Observed Event Counts:**
  - `e=0` (`DIAG_FULL_CANONICAL`): `16,204`
  - `e=1` (`DIAG_FULL_NONCANONICAL`): `16,491`
  - `e=2` (`OP_PARTIAL_VOLTAGE`): `35,661`
  - `e=3` (`OP_PARTIAL_DURATION`): `6,943`
  - `e=4` (`OP_DYNAMIC_RANDOM`): `12,400`
  - `e=99` (`UNKNOWN_QUARANTINED`): `7,329` (including XJTU `Batch-1/2C_battery-1` `cyc 390` `4.6397V` spike, `16` Batch-5 trivial/corrupt RW pulses, and quarantined CALCE `CS2_3/9`, `CX2_3/8` members)
- **Decision:** **PASS.**
