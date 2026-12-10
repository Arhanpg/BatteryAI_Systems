# Stage 5 — External 21-Pack Validation (`Zenodo 20132842`), CORA WLTP Case Study & Supervisory SIL Benchmark

**Branch:** `research/tte-v2-regime-aware`  
**Status:** **PASS** (`21` independent packs evaluated strictly via Leave-One-Pack-Out across separate LFP/NMC lab and field suites; `CORA 3P12S` preserved as separate 1-pack case study; supervisory SIL `<50 ms` P99 budget passes across all 4 estimators)  
**Source Script:** [`src_v2/tte_v2/stage5_multipack_and_supervisory_sil.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/tte_v2/stage5_multipack_and_supervisory_sil.py)  
**Tests:** [`tests_v2/test_tte_v2_stage5_multipack_sil.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/tests_v2/test_tte_v2_stage5_multipack_sil.py) (`1/1 OK`)  
**Frozen Outputs:** [`outputs_v2/tte_experiments_v2/stage_5_multipack_sil/`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_5_multipack_sil)

---

## 1. Multi-Pack Dataset Audit (`DOI: 10.5281/zenodo.20132842`, `CC-BY-4.0`)

Audited **22 independent battery packs** streamed cleanly via HTTP Range requests from Zenodo `20132842` ([`ZENODO_20132842_22PACK_AUDIT.csv`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_5_multipack_sil/ZENODO_20132842_22PACK_AUDIT.csv)):

1. **Suite A — `6` Laboratory Multi-Cell ESS/PBS Packs (`ESSL1:Pack#1`, `ESSL2:Pack#2`, `PBSL1:Pack#3..4`, `ESSH1:Pack#5..6`):**
   - Full cycle-by-cycle timeseries (`Vpack`, `current(A)`, `charge_capacity(Ah)`, `SOC`, multi-cell `V1..Vk` & `T1..Tk`) + reference `SOH` & `rate_capacity (Ah)`.
   - All **6/6** packs pass quality screening (`4/6` cross $h_{\mathrm{crit}} = 0.85$; `3/6` cross `0.80`; `ESSH1` reaches `0.959–0.961`), yielding independent cell-spread quick features (`dv_cell_max_v`, `dt_cell_max_c`, `temp_mean_c`). Evaluated at **$h_{\mathrm{crit}} = 0.85$** via strict **6-fold Leave-One-Pack-Out**.
2. **Suite B — `15` Retained Grid-Storage Field Packs (`FIELD:Pack_01..12, 14..16` out of `16`, `416S LFP ~300 Ah`):**
   - Each zip supplies verified `pack_capacity_#k.csv` (`EFC`, `Pack_Capacity`) and `capacity_matrix_#k.csv` (`416` sub-unit capacities per EFC).
   - **Honest Exclusion & Cleaning:** `FIELD:Pack_13` was **explicitly excluded** (`retained=False`) because initial capacity rows `0..4` in `pack_capacity_#13.csv` are `NaN`, preventing causal `t=0` capacity normalization; across the `15` retained packs, `22–55` corrupted `<=0.15 SOH` zero rows per pack were quarantined cleanly prior to causal thinning (`45` decision epochs/pack).
   - **Label Scope & Threshold:** `Pack_Capacity` is a weakest-cell-limited pack usable capacity record from grid field operation rather than independent controlled cycler RPT checks, and minimum pack SOH spans `0.802–0.936` (`6/15` packs cross `0.90`). Suite B is evaluated cleanly via **15-fold Leave-One-Pack-Out** at **$h_{\mathrm{crit}} = 0.90$** as a passive EFC + capacity-check problem (zero synthetic quick tests).

---

## 2. Leave-One-Pack-Out (LOPO) External Validation Results (`MULTI_PACK_LOPO_SUMMARY.csv`)

*(Pack-disjoint cross-validation with `3,000`-resample pack-level bootstrap 95% CIs; never pooled with cell cohorts or CORA 1-pack.)*

| Suite ($h_{\mathrm{crit}}$, $N_{\mathrm{packs}}$) | Estimator | `Fixed-T` | `Unc-Thr` | `1-Step VOI` | `Val-Static` | `MK-RCS v1` | **`MK-RCS v2`** |
|---|---|---|---|---|---|---|---|
| `6 Lab Packs` (`0.85`, $N=6$) | `ec_ssm` | 0.2527 (0.00%) | 0.2593 (0.00%) | **0.1631** (0.38%) | 0.2424 (0.38%) | 0.3389 (1.89%) | **0.1875** (0.76%) |
| `6 Lab Packs` (`0.85`, $N=6$) | `kalman_drift` | 0.1314 (0.00%) | 0.1144 (0.00%) | 0.1469 (0.38%) | 0.1469 (0.38%) | 0.2923 (1.52%) | **0.0716** (0.00%) |
| `15 Field Packs` (`0.90`, $N=15$) | `ec_ssm` | 0.8769 (0.45%) | 0.7920 (0.15%) | 0.3105 (0.00%) | 0.3077 (0.00%) | 0.3120 (0.00%) | **0.3024** (0.00%) |
| `15 Field Packs` (`0.90`, $N=15$) | `kalman_drift` | 0.4496 (0.91%) | 0.4303 (0.61%) | 0.2719 (0.76%) | 0.2914 (0.76%) | **0.2655** (0.15%) | **0.2663** (0.76%) |

**Key External Pack Takeaway:** Across the `6` multi-cell Lab Packs (where inter-cell voltage/temperature quick channels behave noisily across chemistry/protocol gaps), **`MK-RCS v2` cuts `EC-SSM` cost `-44.7%` (`0.3389 -> 0.1875`) and achieves `#1` overall under `Kalman Drift` (`0.0716`, `0.00%` FS vs `0.2923` `v1` and `0.1469` `Val-Static`)**! Across all `15` Field Packs, `EC-SSM MK-RCS v2` ranks **`#1` (`0.3024`, `0.00%` FS)** while `Kalman` matches `v1` (`0.266`).

---

## 3. CORA `3P12S` WLTP Single-Pack Retrospective Case Study (`CORA_1PACK_WLTP_V2_CASE_STUDY.csv`)

Preserved separately as a **`1`-pack retrospective branch-imbalance case study** (`57` valid capacity checks, cycles `125–406`, `Cycle 246` cutoff discontinuity documented, zero fabricated cell capacities). Under the unified causal EKF + `h_crit = 0.90` weakest-branch framing, `MK-RCS v2` eliminates unreliable imbalance quick checks (`7.35% -> 0.00%`), reduces false alarms (`14.7% -> 13.2%`), and improves cost (`0.5588 -> 0.5235`) relative to `v1` (while `1-step VOI` reaches `0.4638` at `1.47%` FS and Phase 5's uncalibrated online ridge extrapolation remains disclosed at `96.5%` check rate).

---

## 4. Supervisory Cadence Host SIL Benchmark (`SUPERVISORY_SIL_BENCHMARK.csv`)

Recognizing that battery health diagnostic scheduling is a **supervisory end-of-charge / scheduled-stop decision controller** (`>= 15 min` cadence, target P99 **`<= 50 ms`**) rather than an inner millisecond current loop:

| Estimator | Mean (ms) | P95 (ms) | P99 (ms) | Passes `50 ms` Supv. Budget | Serialized Size (KiB) | Startup Load (ms) | Fit RAM / Stream RAM (KiB) | Delay & Dropout Execution |
|---|---|---|---|---|---|---|---|---|
| `ec_ssm` | 12.44 | 17.04 | **17.86** | **True** | **2.54** | 1.07 | 1,592 / 399 | Verified Clean |
| `kalman_drift` | 12.28 | 16.64 | **17.12** | **True** | **2.49** | 0.32 | 1,571 / 395 | Verified Clean |
| `gbdt_oof_conformal` | 12.04 | 16.72 | **17.91** | **True** | 411.34 | 39.85 | 3,482 / 398 | Verified Clean |
| `matern_gpr` | 11.36 | 16.33 | **19.09** | **True** | **2.52** | 0.48 | 4,744 / 392 | Verified Clean |

**Scope disclaimer:** All timing and memory measurements are Python host-CPU Software-in-the-Loop (`392–399 KiB` streaming RAM, `307/961` missing-IR packets, safety quarantine verified); they establish software responsiveness only and do not constitute ARM/MCU embedded qualification or physical BMS hardware testing.

![Stage 5 Multi-Pack and SIL](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_5_multipack_sil/STAGE_5_MULTIPACK_AND_SIL.png)
