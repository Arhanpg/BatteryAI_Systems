# Manual Inspection & Verification Register (Phase 0 & Phase 1 Audit)

**Verification Date:** 2026-12-09  
**Branch:** `research/tte-offline-strengthening`  
**Verification Scope:** Direct in-session manual inspection of raw external archives under `D:\Battery datasett\`, `MIT Standford\`, all processed `data_v2/` tables, legacy open-review CSV queues, frozen configurations, and official public `data.matr.io/1` endpoints.  
**Verification Method Disclaimer:** Every check below was directly executed and inspected in-session against actual files, archive headers, DataFrame queries, and live HTTP HEAD responses. This register documents direct digital/code/data verification — not physical laboratory hardware testing.

---

## 1. Direct Inspection of `D:\Battery datasett\MIT Standford\`

Direct directory listing and ZIP archive entry inspection confirmed exact contents (7 files; canonical Severson `archive.zip` absent):

| File on Disk | Size (Bytes) | Direct ZIP / Header Inspection Finding | Cohort Mapping Status |
| --- | ---: | --- | --- |
| `ju325-osfstorage-archive.zip` | 1,698,119,378 | Contains `493` entries: `joule_declass_sum.zip` (`232 *_sum.json`), `joule_declass_raw.zip` (`262 *_raw.json`) | Verified source for **`JU325_JOULE_RPT`** (`sha256=b8932eb1430d0df677583cdb0f17bd94f58c62c4e558e75e637e5a5b3bcfae35`) |
| `8jnr5-osfstorage-archive.zip` | 2,153,883,308 | Single inner ZIP: `SL_Dataset_SECL_INR21700-M50T.zip` | Verified unrelated to Severson et al. (Stanford/SECL INR21700-M50T) |
| `ML_SOC_Estimation_ACS_Energy_Letters-main.zip` | 2,419,725,355 | `128` entries (`Raw_data/1_Capacity_test`, `6_10Deg`, `7_35Deg` `YX01..YX08` `.xlsx`) | Verified unrelated to Severson 2019 |
| `COBRAPRO-main.zip` | 6,128,587 | `125` MATLAB DFN simulation code files | Verified unrelated simulation codebase |
| `1-s2.0-S2352340921001785-main.pdf` | 1,097,987 | Data in Brief companion PDF (`DIB106894`) | Reference PDF only |
| `106.pdf` | 1,387,102 | Local reference PDF | Reference PDF only |
| `692f51_fd0b9cf2c0184d799696bd584e6c9928.pdf` | 1,709,264 | Local reference PDF | Reference PDF only |
| *(Missing)* `archive.zip` | 0 *(was ~8.37 GB)* | Absent on disk; only residual `work/080e9bc874f10386_2018-02-20_batchdata_updated_struct_errorcorrect.mat` (`1,367,343,104 B`) remains and fails `h5py` EOF check (`stored_eof=2022599329`) | **`MIT_CHARGE_QUICK`** runs from verified Layer B (`parts/MIT/*.parquet` & LFS `model_ready_all_sources.parquet`) -> Layer C (`a2_mit_cleaned.parquet`) |

### Live Public Source & Disk-Capacity Check for MIT Raw Restoration
- Live HTTP `HEAD` requests against all 4 `https://data.matr.io/1/api/v1/file/.../download` endpoints (2026-12-09) returned **`200 OK`**:
  1. `2017-05-12_batchdata_updated_struct_errorcorrect.mat` — `3,025,320,241 B` (exact match to historical `outputs/phase1/inventory.csv` row 2154)
  2. `2017-06-30_batchdata_updated_struct_errorcorrect.mat` — `2,007,331,155 B`
  3. `2018-04-12_batchdata_updated_struct_errorcorrect.mat` — `3,236,690,412 B` (exact match to `inventory.csv` row 2157)
  4. `2019-01-24_batchdata_updated_struct_errorcorrect.mat` — `2,601,295,745 B`
- Total size required: **`10,870,637,553 B` (~10.12 GiB)**. Local drive `D:` currently has **`2,599,026,688 B` (~2.42 GiB)** free (`Get-PSDrive D`), so downloading raw `.mat` Layer A onto `D:` without deleting user-owned archives is physically blocked on this host. Hence **Layer A stays documented as external optional restoration (`python -m src_v2.tte_experiments.phase1_data_audit --download-mit-raw`), while Layer B -> C determinism is 100% verified locally.**

---

## 2. Cell-by-Cell Inclusion, Exclusion & Threshold Reconciliation (All 417 Cells)

Directly inspected via Python queries over `data_v2/*.parquet`, `provenance_review.csv` (all 260 rows), `gate12_verified_decisions.csv`, and `identity_review_decisions.csv`:

| Cohort | Raw Count | Retained | Excluded / Quarantined IDs & Verified Cause | Threshold & EOL Audit Note |
| --- | ---: | ---: | --- | --- |
| **`JU325_JOULE_RPT`** | 232 | **180** | `232 -> 189` (`>=6` RPT0.2C checkpoints in `a2_ju325_rpt.parquet`); **`9` cells dropped** (`C00026`, `C00027` [`tier_3p2Ah`, 6 RPTs]; `C00071`–`C00076` [`tier_1p8Ah`, 6–7 RPTs]; `C00102` [`tier_0p2Ah`, 7 RPTs]) for having `<8` checkpoints; `18` positive jump spikes `>0.04` quarantined. | `h_crit = 0.80`; `98` cells `<= 0.80`; `95` hit 2-consecutive rule. Calendar exposure only (no intervening Ah counter in summary JSONs). |
| **`MIT_CHARGE_QUICK`** | 141 | **141** | `0` cells excluded (`141` in Layer B `parts/MIT` = `141` in `a2_mit_cleaned.parquet`); **`13` spike rows** (`>1.08 SOH` across `10` cells) quarantined; **`5,976` `IR==0` rows** (`25` cells) masked via `ir_available=False`. | `h_crit = 0.80`; **`39` cells** hit `<= 0.80` (and `>=2` thinned decision epochs); `eol_cells_at_hcrit_native_k = 0` in `a2_confirmatory_manifest.csv` reflects thinned decision spacing exceeding `k=5` consecutive steps. |
| **`NASA_PCOE`** | 34 | **23** | **`11` excluded** (`B0033`, `B0038`, `B0039`, `B0040`, `B0042`, `B0043`, `B0044`, `B0049`, `B0050`, `B0051`, `B0052`) per `additional_cohorts.py:295` for mixed ambient temperatures, mixed currents, or short trajectories (`4C: 9`, `24C: 10`, `43C: 4` retained); `829` aborted `<=0.10 Ah` discharges excluded; `67` pre-first-EIS rows carry `eis_age_cycles = -1` / `eis_fresh_at_step = False`; `797/1,965` steps have fresh EIS. | `h_crit = 0.80`; `16` cells `<= 0.80`, `15` hit 3-consecutive rule. |
| **`XJTU_NCM`** | 55 | **55** | All `55` cells (Batches 1–6) verified `VERIFIED_INCLUDE_AGING`; `1` spike (`Batch-1/battery-1 cyc 390`, `4.6397V`) quarantined as `event_code=99`; Batch-6 `[test capacity]` anchors bridged via training-fold Batch-3 rate bridge. | **`h_crit = 0.85`** (distinct application-margin cohort; **only `1/55` reaches `<= 0.80`**; `35/55` reach `<= 0.85`; `19/55` hit `>=2` consecutive thinned epochs `<= 0.85`). |
| **`CALCE_LCO`** | 23 cycling (+40 non-aging/aux) | **18** | From `provenance_review.csv`: `36` non-aging characterization (`A123_*`), `4` Cadex TXT/CSV auxiliary (`CS2_8/21`, `CX2_4/31`), `4` rate-sweep/mixed quarantined (`CS2_3`, `CS2_9`, `CX2_3`, `CX2_8`) -> `19` aging cells (`15` CS2/CX2 + `4` mixed-window `CS2_5,6,24,25`) -> **`1` excluded (`CALCE:CX2_32`)**: verified directly in `reference_targets.parquet` (`11` `soh_ref` rows, `2` `<=0.1 Ah`, leaving only `9` valid anchors `< 10` minimum). | `h_crit = 0.80`; `18/18` reach `<= 0.80`; `17` hit 5-consecutive rule; small cohort caveat (`N=18`, `3–4` test cells/fold). |

---

## 3. Resolution Status of Legacy Open Human-Review Queues

1. **`outputs/research/data_integrity/final_audit/final_cell_inclusion_manifest.csv` (`37` legacy `PENDING_SOURCE_SEMANTIC_REVIEW` rows):** Directly cross-checked against `data_v2/provenance_review.csv` (`260` lines) and `data_v2/stage1_gate_summary.json` — all XJTU Batch-6 (`8` cells), CALCE CS2/CX2/A123 (`36 + 4 + 4 + 19` entries), and XJTU spike semantics (`ISS-002..020` in `AUDIT/EVIDENCE_AND_ISSUE_REGISTER.csv`) have been resolved in the `data_v2/` schema (`XJTU` Batches 1–6 = `55`, `CALCE` cycling = `19 -> 18`), leaving ONLY **MIT raw Layer A reconstruction (`141` rows)** documented as an upstream raw-archive absence limitation (resolved at Layer B->C for this study's cleaned dataset, and live HTTP `200` verified at `data.matr.io/1`).
2. **Gate 0 / Phase 0 Freeze Manual Verification:** Verified every entry of [TTE_EXPERIMENT_CONFIG.json](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/configs_v2/tte_experiments/TTE_EXPERIMENT_CONFIG.json) (`estimators=4`, `primary_policies=5`, `n_random_seeds_phase2=30`, `n_bootstrap_resamples=3000`, `predeclared_false_safe_targets={0.01, 0.02}`, `anti_leakage_rules` all `true`) and confirmed `outputs_v2/a2_confirmatory_metrics/` remains unmodified.
3. **Phase 2 Sign-Off:** Phase 0 & Phase 1 manual inspection and automated verification checks are **VERIFIED & COMPLETE (`PASS` for Phase 0; `PASS WITH LIMITATIONS` for Phase 1)**. Approved to proceed directly to Phase 2.
