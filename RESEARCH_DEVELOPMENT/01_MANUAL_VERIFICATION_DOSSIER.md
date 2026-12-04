# Complete Manual & Human Verification Dossier (Gate 1.2 / Gate A / Final Audit)

**Reviewer:** `BatteryAI_v2_PrimarySource_Forensic_Audit`  
**Verification Date:** 2026-12-04  
**Scope Verified:** All open human-review queues across `outputs/research/measurement_semantics_v2/manifests/identity_review_decisions.csv` (235 legacy candidates), `outputs/research/data_integrity/final_audit/` (37 `PENDING_SOURCE_SEMANTIC_REVIEW` cells + 4,880 >1.30 SOH rows + 4 extra CALCE parquet cells + 4 skipped Cadex TXT/CSV archives), and `duplicate_content_audit.csv` (7 duplicate pairs).

---

## 1. Summary of Verified Decisions

| Cohort / Scope | Candidates Inspected | Verified Include (Primary / Auxiliary) | Quarantined / Rejected (Documented Reason) | Remains UNRESOLVED / Blocked | Primary Source / Raw Evidence Used |
|---|---:|---:|---:|---:|---|
| **XJTU (`Batch-1`..`Batch-6`)** | 55 | **55** (B1–B3 = 31 full/multi-rate; B4–B6 = 24 mixed-event) | 0 cells (1 terminal cycle `B1/battery-1 cyc 390` quarantined for `4.6397 V` spike) | 0 | `Data Introduction-English.pdf`, `Codes/Extract_features/main_1..6.m`, `get_CC_data.m`, `get_partial_data.m`, all 55 `.mat` files in `drive-download-*-001.zip` & `-002.zip`. |
| **CALCE `CS2` & `CX2` Aging** | 15 (`CS2_7,33..38`; `CX2_16,32..38`) | **15** | 0 | 0 | Arbin `Channel_1-xxx` sheets inside ZIPs; verified `Current(A)<0` discharge polarity & multi-workbook continuations (`Date_Time` ordered). |
| **CALCE `CS2` Mixed-Window** | 4 (`CS2_5, CS2_6, CS2_24, CS2_25`) | **4** (auxiliary mixed-event; never naive cumulative counter) | 0 (raw Arbin cumulative `Discharge_Capacity(Ah)` corrupted v1 SOH >1.30 -> repaired by step segmentation) | 0 | Raw `.xlsx/.xls` inspecting `Step_Index`: Steps 6–9 cycle restricted voltage windows (`3.3–3.78->2.70V` or `4.20->3.78V`); `Step_Index=5` executes `0.2C (-0.22A)` full `4.20->2.70V` RPT checkups. |
| **CALCE Rate-Sweep / Mixed Quarantine** | 4 (`CS2_3, CS2_9, CX2_3, CX2_8`) | 0 | **4 quarantined** (rate-sweep/mixed-format characterization; excluded from uniform aging cohort) | 0 | Raw workbooks show `CS2_3`/`CS2_9` step through `-0.11A..-2.20A` (`0.1C..2C`) inside each single-cycle workbook (`cyc=1..1`); `CX2_3` mixes `.txt`/`.xlsx`; `CX2_8` is single-cycle tests. |
| **CALCE `A123_*` (`16` ZIPs)** | 16 legacy entries | 0 | **16 rejected (`NON_AGING_CHARACTERIZATION`)** | 0 | Raw ZIPs inspected: each ZIP contains **`A1-007` (`Channel_1-005`)** and **`A1-008` (`Channel_1-006`)** undergoing 1–6 cycle temperature-controlled OCV or concatenated DST+US06+FUDS drive characterization (`dc_max = 4.027 Ah` for `1.1 Ah` cell). |
| **CALCE Skipped Cadex TXT/CSV** | 4 ZIPs (`CS2_21, CS2_8, CX2_31, CX2_4`) | 0 | **4 documented Cadex auxiliary** (excluded from primary calibration; exact duplicate text logs verified) | 0 | Raw tab-separated headers verified (`Time` in min, `Duration` in s, `mV`, `mA`, positive charge / negative discharge). |
| **Duplicate Content Pairs (`duplicate_content_audit.csv`)** | 7 pairs | 0 deleted (all preserved & flagged) | 3 MS Office temp lockfiles (`~$*.xlsx`, `sha256 a964ec392e04`), 4 exact-byte Cadex duplicate logs in `CX2_31.zip` & `CX2_4.zip` | 0 | Direct byte & SHA-256 verification inside source ZIPs. |
| **MIT/Stanford (`archive.zip`)** | 141 legacy records (incl. 10 >1.30 SOH cells) | 0 | 0 | **141 UNRESOLVED / BLOCKED** | Canonical ~8.37 GB `archive.zip` missing locally (`work/080e9bc874f10386_2018-02-20_...mat` is truncated 1.37 GB fragment). Cannot resolve 124-vs-141 roster or verify physical continuations between `2017-05-12` and `2018-02-20` without official archive restoration. |

---

## 2. Explicit Resolution of Open `final_audit` & High-SOH Questions

1. **XJTU `Batch-6` (`8` cells, `4,838` of `4,880` rows > 1.30 SOH in `xjtu_batch6_review.csv`):**
   - **Root Cause Verified:** Raw `.mat` `description` strings + `Codes/Extract_features/main_6.m` + `Data Introduction-English.pdf` confirm Batch-6 simulates Geosynchronous Earth Orbit (GEO) eclipse cycles: `2.0C` charge + `0.667C (1.334 A)` fixed-duration (`5–72 min`) partial discharge (`0.111–1.556 Ah`), punctuated approximately every 5–6 cycles by a `1.0C charge and 0.5C discharge [test capacity]` full `2.5V` RPT (`~1.92–2.04 Ah`), plus Cycle 1 at `0.2C` (`~1.98–2.00 Ah`). Phase 1 normalized all cycles by `median(first 10) = 1.0675 Ah`, inflating genuine `0.5C [test capacity]` RPT cycles to `SOH = 1.85–1.91`.
   - **v2 Resolution:** Segment `[test capacity]` cycles as `DIAG_FULL_NONCANONICAL` (`e=1`, `0.5C` vs `0.2C` cyc 1) and GEO eclipse discharges as `OP_PARTIAL_DURATION` (`e=3`), linked to canonical `1.0C` $P_0^{\text{XJTU}}$ via Batch-3's verified same-cell multi-rate bridge (`0.5C <-> 1.0C`). Zero >1.30 SOH anomaly remains.
2. **CALCE `CS2_5`, `CS2_6`, `CS2_24`, `CS2_25` (`29` flagged rows in `calce_reconstruction.csv`, `soh_max` `1.290..1.499`):**
   - **Root Cause Verified:** Raw Excel inspection confirms Arbin `Discharge_Capacity(Ah)` runs cumulatively across up to 100 partial micro-cycles per workbook (`dc_max` up to `25.5 Ah` in `CS2_5` and `36.1 Ah` in `CS2_24`), while `Step_Index=5` executes genuine `0.2C (-0.22 A)` full `4.2->2.7V` checkups (`~0.95–1.12 Ah`) amidst restricted partial-voltage cycling (`3.78–2.70V` in `CS2_5/6`; `4.20–3.78V` in `CS2_24/25`).
   - **v2 Resolution:** Never use raw `Discharge_Capacity(Ah)` cycle max-min blindly; reset per step/polarity transition, verify against trapezoidal $\int I\,dt$, extract `Step 5` `0.2C` full checkups as `e=1` (`DIAG_FULL_NONCANONICAL`) and Steps 6–9 as `e=2` (`OP_PARTIAL_VOLTAGE`).
3. **CALCE `A123` (`16` entries in `a123_inclusion_decisions.csv`):**
   - **Root Cause & Decision Verified:** All 16 archives contain shared physical cells `A1-007` (`Channel_1-005`) and `A1-008` (`Channel_1-006`) across temperature characterization & drive profiles (`Cycle_Index=1` sums initial discharge + DST + US06 + FUDS = `4.027 Ah`). **Excluded from v2 aging/SOH benchmark** (`REJECTED_NON_AGING_CHARACTERIZATION`).
4. **CALCE Extra 4 Cells (`CS2_3, CS2_9, CX2_3, CX2_8`) & `identity_evidence.py` Bug:**
   - Verified raw multi-rate (`0.1C..2C` in `CS2_3/9`) / mixed-format (`CX2_3`) / snapshot (`CX2_8`) semantics and quarantined from primary homogeneous aging folds.
   - Logged and bypassed legacy `identity_evidence.py` line 29 bug where `Test_Time(s)` was parsed as `Date_Time` (`1970-01-01 00:00:00.000147`).
5. **XJTU `Batch-1/2C_battery-1.mat` Cycle 390 Spike:**
   - Directly verified at raw index `6262` (`4.6397 V`): quarantined as `99=UNKNOWN_QUARANTINED` rather than clipped.
6. **MIT `10` High-SOH Cells & `141` Candidate Records:**
   - Remain **explicitly UNRESOLVED / BLOCKED** because canonical `archive.zip` is missing locally; never coerced to VERIFIED or substituted by historic `parts/MIT/`.
