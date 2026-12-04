# Unified Measurement Event Ontology Specification (`v2.0.0`)

**Source Config:** [`configs_v2/event_ontology.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/configs_v2/event_ontology.json)  
**Implementation:** [`src_v2/ingest/event_ontology.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/ingest/event_ontology.py)

This ontology retires all conflicting historical `{0..5}` integer labels from earlier v1 exploratory artifacts and standardizes **every segment across all sources** onto `{0, 1, 2, 3, 4, 5, 6, 7, 99}`:

| Event Code | Symbolic Name | Category | Requires Full Cutoff? | Updates Health Likelihood? | Dataset Mappings |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **`0`** | `DIAG_FULL_CANONICAL` | `diagnostic` | Yes | Yes | XJTU `1.0C` (`-2.0 A`) to `2.5 V` (`Batch-1..5`, `[test capacity]`); CALCE standard `0.5C` to `2.7 V` |
| **`1`** | `DIAG_FULL_NONCANONICAL` | `diagnostic` | Yes | Yes | XJTU `{0.2C, 0.5C, 2C, 3C, 5C}` to `2.5 V` (`Batch-1/2` cyc 1, `Batch-3`, `Batch-6` `[test capacity] 0.5C`); CALCE `CS2_5/6/24/25` `Step 5` `0.2C` (`-0.22 A`) `4.2 -> 2.7 V` |
| **`2`** | `OP_PARTIAL_VOLTAGE` | `operational` | No | Yes | XJTU `Batch-4` `{0.5..5}C` to `3.0 V` raised cutoff; CALCE `CS2_5/6/24/25` `Steps 6–9` restricted voltage windows (`3.78->2.7V`, `4.2->3.78V`) |
| **`3`** | `OP_PARTIAL_DURATION` | `operational` | No | Yes | XJTU `Batch-6` GEO fixed-duration (`~40 min` at `0.667C`) incomplete discharge |
| **`4`** | `OP_DYNAMIC_RANDOM` | `operational` | No | Yes | XJTU `Batch-5` random-walk discharge pulses (`1..5 A` / dynamic current profiles) |
| **`5`** | `CHARGE_CC` | `auxiliary` | No | No | Constant-current charge sub-segments (advances $\Delta A$ throughput & cumulative history only) |
| **`6`** | `CHARGE_CV` | `auxiliary` | No | No | Constant-voltage hold charge sub-segments (auxiliary/throughput tracking only) |
| **`7`** | `REST_RELAXATION` | `state_transition_only` | No | No | Zero-current relaxation intervals ($\Delta \tau_k$ driving reversible relaxation state $\eta_k$ only) |
| **`99`** | `UNKNOWN_QUARANTINED` | `quarantined` | No | No | XJTU `Batch-1/2C_battery-1` `cyc 390` `4.6397V` spike; CALCE `A123_*`, rate-sweep `CS2_3/9`, `CX2_3/8`, Cadex duplicates, corrupted files |
