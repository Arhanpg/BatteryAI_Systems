# Phase 5 Experiment Report: Public WLTP Battery-Pack Audit & Case Study

**Branch:** `research/tte-offline-strengthening`  
**External Dataset:** `doi:10.34810/DATA2395` (`CC BY 4.0`, `3P12S` 36-cell NCR18650B pack under Tesla Model 3 WLTP duty)  
**Execution Time:** `291.82 s` (all `410` cycle Parquets ingested/audited cleanly)  
**Phase 5 Disposition:** **PASS WITH LIMITATIONS** *(100% dataset schema, gap, open-thermistor `P3S11`, and 69/139 capacity-check audit completed; pack-total never reaches EOL & switches cutoff at Cycle 246, so retrospective replay is explicitly scoped as a `1`-pack weakest-branch exploratory case study)*

---

## 1. Scientific Purpose & Unpooled Controls
Assess Hypothesis **H5 (Automotive Relevance)**: verify whether our causal ingestion and diagnostic-scheduling pipeline handles pack-level CAN telemetry ($\Delta V_{\mathrm{cell}}$, $\Delta T_{\mathrm{cell}}$, $\Delta I_{\mathrm{branch}}$, pack $R_{\mathrm{IT5101}}$) under dynamic WLTP profiles, and test via an explicit capacity-label feasibility gate what level of retrospective validation is scientifically defensible without inventing cell-level ground truth. Kept **strictly unpooled** from the 5 lab cell cohorts.

---

## 2. Pack-Level Signal & Capacity Findings ([WLTP_PACK_DATA_AUDIT.md](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/RESEARCH_DEVELOPMENT/TTE_OFFLINE_STUDY/WLTP_PACK_DATA_AUDIT.md), [WLTP_PACK_CAPACITY_CHECK_AUDIT.md](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/RESEARCH_DEVELOPMENT/TTE_OFFLINE_STUDY/WLTP_PACK_CAPACITY_CHECK_AUDIT.md))
- **Cycles & Semicycles:** `410` cycles (`1,824` contiguous semicycle blocks). `139` `Capacity check Discharge` blocks yielded **`69` valid complete checks (`Cycles 125–406`)** and `70` incomplete/truncated early-cycle blocks (`Cycles 1–124`).
- **Sensor Integrity Audit:** Identified stuck open-circuit readings (`649–655 °C`) on `Temperature_Cell_{Top,Bottom}_P3S11`, filtered cleanly via `[-10, 120] °C` range validation on the remaining `70` sensors.
- **Voltage Spread as Parallel-Imbalance Indicator:** During WLTP driving, max 36-cell spread $\Delta V_{\mathrm{cell}}$ grows substantially from early cycles (`~0.55–0.70 V`) to late cycles (`~1.15–1.50 V`) and correlates negatively with weakest-branch capacity (`r = -0.382` with `soh_min_branch`).

![WLTP Pack Case Study](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_5_wltp_pack/WLTP_PACK_CASE_STUDY_FIGURES/PHASE_5_WLTP_PACK_CASE_STUDY.png)

---

## 3. Single-Pack Retrospective Branch-Imbalance Replay (`WLTP_PACK_REPLAY_RESULTS.csv`)

Evaluated strictly causally across the `57` post-warmup validated capacity checks (`Cycles >= 125`, limiting-branch target `soh_min_branch <= 0.85`, scenario penalties `c_FS=12, c_FA=2, c_full=0.35`):

| Policy (`N=1` physical pack, 57 checks) | MAE ($\hat h_{\min\text{ branch}}$) | Full Check Rate | False-Safe Rate | False-Alarm Rate | Test Cost | Decision Loss | Combined Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_every_3_checks` | 0.0764 | 33.3% | 3.51% | 26.32% | 0.1167 | 0.9474 | 1.0640 |
| `exposure_only_risk` | **0.0719** | 96.5% | **0.00%** | 3.51% | 0.3377 | **0.0702** | **0.4079** |
| `pack_aware_risk` (+$\Delta V_{\text{cell}}, \Delta I_{\text{br}}, R_{\text{IT}}$) | 0.0764 | 96.5% | 1.75% | **1.75%** | 0.3377 | 0.2456 | 0.5833 |

### Honest Scientific Interpretation & Negative Replay Finding
1. **Adaptive Checkups vs Fixed Cadence:** Because weakest-branch capacity fluctuates frequently below `0.85` (`40.6%` of checkups) across `Cycles 125–406`, adaptive Bayes risk avoids the `3.51%` false-safe / `26.32%` false-alarm errors of fixed periodic checking by triggering checkups continuously (`96.5%` rate).
2. **Why `pack_aware_risk` Did Not Beat `exposure_only_risk` Here:** Adding extra linear covariates ($\Delta V_{\mathrm{cell}}$, $\Delta I_{\mathrm{branch}}$, $R_{\mathrm{IT5101}}$) on an expanding sample size of only `t=12..68` checks slightly increased online Ridge variance (`MAE 0.0764` vs `0.0719`) and incurred one additional miss (`1.75%` vs `0.00%`). Thus, **on a `1`-pack small-epoch series with non-stationary `38.4 V -> 36.0 V` cutoff changes**, `doi:10.34810/DATA2395` **validates signal ingestion, imbalance tracking ($\Delta V_{\mathrm{cell}}$, $\Delta I_{\mathrm{branch}}$), and broken-sensor isolation (`P3S11`) — NOT scheduler superiority over simpler exposure models or pack-level EOL generalization.**

---

## 4. Gate 5 Readiness & Transition to Phase 6
- **Gate 5 Disposition:** **PASS WITH LIMITATIONS** (`WLTP_PACK_DATA_AUDIT.md`, `WLTP_PACK_CAPACITY_CHECK_AUDIT.md`, `PHASE_5_PACK_VALIDATION_REPORT.md` satisfy every provenance, schema, label-integrity, and non-overclaiming requirement).
- **Recommendation:** **PROCEED TO PHASE 6** (generalization stress tests, cross-cohort transfer, SIL timing consolidation, and statistical audit).
