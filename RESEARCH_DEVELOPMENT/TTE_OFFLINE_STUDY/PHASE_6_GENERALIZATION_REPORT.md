# Phase 6 — Generalization Stress Tests, Unpooled Cross-Cohort Transfer & CPU-Host SIL Benchmarks

**Programme:** BatteryAI Systems — IEEE TTE Offline Research Strengthening Programme  
**Phase Status:** **PASS WITH LIMITATIONS** (all 5 cohort stress-test suites, all 4 unpooled zero-shot transfer directions, and all 4 CPU-host SIL timing benchmarks completed cleanly; severe regime-shift failure modes on `NASA amb_24C` and `MIT 2018-02-20` and a missed `<5 ms` CPU-host P99 latency target on `961`-packet replay are explicitly surfaced rather than smoothed over)  
**Source Script:** [`src_v2/tte_experiments/phase6_generalization.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/tte_experiments/phase6_generalization.py)  
**Test Suite:** [`tests_v2/test_tte_phase6_generalization.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/tests_v2/test_tte_phase6_generalization.py) (`1/1 OK`)  
**Frozen Outputs:** [`outputs_v2/tte_experiments/phase_6_generalization/`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_6_generalization)

---

## 1. Scientific Purpose & Leakage Discipline

Phase 6 evaluates whether within-cohort 5-fold CV performance survives **non-random distribution shifts** across batches, ambient temperatures, charging/discharging protocols, capacity tiers, and cross-chemistry/cross-protocol transfers, and benchmarks the streaming Software-in-the-Loop (SIL) controller execution overhead across all four estimators:

- **Zero target-domain tuning:** All estimator parameters, `MK-RCS` hyperparameters `(H, eps)`, baseline uncertainty thresholds, and `random_train_calibrated` action probabilities are fitted **exclusively** on the held-in training groups (or source cohort in cross-cohort transfer) before evaluation on untouched holdout groups/target cohorts.
- **No pooling across cohorts or thresholds:** `XJTU_NCM` remains strictly separated at $h_{\mathrm{crit}} = 0.85$, while `JU325_JOULE_RPT`, `MIT_CHARGE_QUICK`, `NASA_PCOE`, and `CALCE_LCO` remain separated at $h_{\mathrm{crit}} = 0.80$.
- **Strict hardware vs SIL separation:** All timing and memory measurements (`COMPUTATIONAL_BENCHMARK_RESULTS.csv` and `sil_trace_*.json`) are labeled `HOST_CPU_SOFTWARE_IN_THE_LOOP_NOT_EMBEDDED_MCU` and establish Python CPU-host execution characteristics only, not automotive MCU timing or physical pack telemetry.

---

## 2. Within-Cohort Regime Stress Tests (`GENERALIZATION_RESULTS.csv`, 190 rows)

All stress tests evaluate `ec_ssm` and `kalman_drift` across 5 policies (`fixed_time`, `uncertainty_threshold`, `myopic_1step_voi`, `mkr_rcs`, `random_train_calibrated`) on every single held-out group with 3,000-resample cell-level bootstrap 95% CIs (`cost_ci95_lo/hi`, `fs_ci95_lo/hi`).

### 2.1 MIT Leave-One-Batch-Out (`MIT_CHARGE_QUICK`, $h_{\mathrm{crit}} = 0.80$)

| Holdout Batch ($N_{\mathrm{train}} \to N_{\mathrm{test}}$) | Estimator | `fixed_time` Cost (FS%) | `uncertainty_threshold` Cost (FS%) | `myopic_1step_voi` Cost (FS%) | `mkr_rcs` Cost (FS%, Effort) | `random_train_calibrated` Cost (FS%) |
|---|---|---|---|---|---|---|
| `2017-05-12` (`95 -> 46`) | `ec_ssm` | 0.0627 (0.00%) | 0.0788 (0.00%) | **0.0033** (0.00%) | 0.0370 (0.00%, 13.9h) | 0.0420 (0.00%) |
| `2017-05-12` (`95 -> 46`) | `kalman_drift` | 0.1162 (0.00%) | 0.1216 (0.00%) | **0.0330** (0.00%) | 0.0603 (0.00%, 19.7h) | 0.1166 (0.00%) |
| **`2018-02-20`** (`94 -> 47`) | `ec_ssm` | 0.4395 (3.22%) | **0.1754** (0.82%) | 0.6181 (5.12%) | 0.5934 (4.70%, 8.0h) | 0.6131 (4.83%) |
| **`2018-02-20`** (`94 -> 47`) | `kalman_drift` | **0.1391** (0.62%) | 0.1480 (0.61%) | 0.4555 (3.38%) | 0.4362 (2.92%, 11.8h) | 0.4787 (3.13%) |
| `2018-04-03_varcharge` (`139 -> 2`) | `ec_ssm` | 0.0505 (0.00%) | 0.0724 (0.00%) | **0.0007** (0.00%) | 0.0133 (0.00%, 2.9h) | 0.0287 (0.00%) |
| `2018-04-03_varcharge` (`139 -> 2`) | `kalman_drift` | 0.0505 (0.00%) | 0.0678 (0.00%) | **0.0140** (0.00%) | 0.0313 (0.00%, 4.8h) | 0.0885 (0.00%) |
| `2018-04-12` (`95 -> 46`) | `ec_ssm` | 0.0562 (0.00%) | 0.0688 (0.00%) | **0.0026** (0.00%) | 0.0311 (0.00%, 17.6h) | 0.0333 (0.00%) |
| `2018-04-12` (`95 -> 46`) | `kalman_drift` | 0.0954 (0.00%) | 0.0947 (0.00%) | **0.0235** (0.00%) | 0.0537 (0.00%, 24.3h) | 0.0807 (0.00%) |

**Stress-test finding:** `2018-02-20` is a genuine named domain-shift failure mode. Under leave-one-batch-out, `MK-RCS` drops full-RPT rate to `5.08%` (`ec_ssm`) / `6.37%` (`kalman_drift`) and suffers `4.70%` / `2.92%` false-safe rates (`0.5934` / `0.4362` cost), whereas `uncertainty_threshold` (`ec_ssm`: `0.1754`, `FS=0.82%`) and `fixed_time` (`kalman_drift`: `0.1391`, `FS=0.62%`) maintain `<1%` risk. Meanwhile, on the three benign batches (`2017-05-12`, `2018-04-03_varcharge`, `2018-04-12`), every policy reaches `0.00%` FS and `myopic_1step_voi` / `MK-RCS` beat `fixed_time`.

### 2.2 NASA Leave-One-Temperature-Out (`NASA_PCOE`, $h_{\mathrm{crit}} = 0.80$)

| Holdout Temp ($N_{\mathrm{train}} \to N_{\mathrm{test}}$) | Estimator | `fixed_time` Cost (FS%) | `uncertainty_threshold` Cost (FS%) | `myopic_1step_voi` Cost (FS%) | `mkr_rcs` Cost (FS%, Effort) | `random_train_calibrated` Cost (FS%) |
|---|---|---|---|---|---|---|
| **`amb_24C`** (`13 -> 10`) | `ec_ssm` | **0.2531** (0.37%) | 0.2823 (0.47%) | 2.0815 (15.62%) | 1.8558 (14.74%, 65.8h) | 0.2958 (0.32%) |
| **`amb_24C`** (`13 -> 10`) | `kalman_drift` | **0.1858** (0.47%) | 0.2406 (0.78%) | 2.0249 (16.37%) | 1.1605 (9.06%, 49.0h) | 0.4024 (1.49%) |
| `amb_43C` (`19 -> 4`) | `ec_ssm` | 0.0538 (0.00%) | 0.0561 (0.00%) | **0.0060** (0.00%) | 0.0115 (0.00%, 3.8h) | 0.1378 (0.00%) |
| `amb_43C` (`19 -> 4`) | `kalman_drift` | 0.0538 (0.00%) | 0.0718 (0.00%) | **0.0021** (0.00%) | 0.0190 (0.00%, 7.1h) | 0.0806 (0.00%) |
| `amb_4C` (`14 -> 9`) | `ec_ssm` | 0.1546 (0.82%) | 0.1872 (0.98%) | **0.0078** (0.00%) | 0.0249 (0.00%, 18.4h) | 0.1085 (0.76%) |
| `amb_4C` (`14 -> 9`) | `kalman_drift` | 0.3506 (2.45%) | 0.2952 (1.96%) | 0.3743 (3.10%) | **0.2945** (2.29%, 14.8h) | 0.3944 (3.08%) |

**Stress-test finding:** Holding out **`24°C`** while training only on the bimodal extremes (`4°C` + `43°C`) causes severe miscalibration in both `myopic_1step_voi` (`15.62%`–`16.37%` FS) and `MK-RCS` (`14.74%` FS on `ec_ssm`, `9.06%` FS on `kalman_drift`; 95% CIs `[3.99%, 27.14%]` and `[2.59%, 16.02%]`), because `24°C` EIS impedance-to-SOH bias breaks interpolation between `4°C` and `43°C`. `fixed_time` wins comfortably at `24°C` (`0.2531` / `0.1858`), whereas at `43°C` and `4°C` `ec_ssm`, active policies cut cost well below `fixed_time` at `0.00%` FS.

### 2.3 XJTU Leave-One-Protocol-Out (`XJTU_NCM`, $h_{\mathrm{crit}} = 0.85$, All 6 Batches)

| Holdout Batch ($N_{\mathrm{train}} \to N_{\mathrm{test}}$) | `ec_ssm` `fixed_time` (FS%) | `ec_ssm` `VOI` (FS%) | `ec_ssm` `MK-RCS` (FS%) | `kalman` `fixed_time` (FS%) | `kalman` `MK-RCS` (FS%) |
|---|---|---|---|---|---|
| `Batch-1` (`47 -> 8`) | **0.0757** (0.00%) | 0.0907 (0.00%) | 0.0919 (0.00%) | 0.1019 (0.37%) | **0.0508** (0.00%) |
| `Batch-2` (`40 -> 15`) | 0.0814 (0.20%) | **0.0497** (0.00%) | 0.0577 (0.00%) | 0.0796 (0.20%) | **0.0291** (0.00%) |
| `Batch-3` (`47 -> 8`) | 0.1765 (0.00%) | **0.1533** (0.00%) | 0.1600 (0.00%) | 0.3935 (2.80%) | **0.0661** (0.00%) |
| `Batch-4` (`47 -> 8`) | 0.1220 (0.43%) | **0.0681** (0.00%) | 0.1121 (0.11%) | 0.1592 (0.84%) | **0.0611** (0.00%) |
| `Batch-5` (`47 -> 8`) | 0.5710 (4.35%) | 0.5090 (4.14%) | **0.3205** (2.30%) | 0.5710 (4.35%) | **0.4860** (3.81%) |
| `Batch-6` (`47 -> 8`) | 0.1687 (0.81%) | **0.0881** (0.00%) | 0.1211 (0.00%) | 0.2160 (1.33%) | **0.0917** (0.00%) |

**Stress-test finding:** Under `kalman_drift`, `MK-RCS` ranks #1 on **all 6/6** XJTU protocols (with `0.00%` FS on Batches 1, 2, 3, 4, and 6). Under `ec_ssm`, the previously flagged `Batch-1` weakness persists (`fixed_time` `0.0757` vs `MK-RCS` `0.0919`), `myopic_1step_voi` wins Batches 2/3/4/6, and `MK-RCS` wins `Batch-5` (`0.3205` vs `0.5090` VOI / `0.5710` fixed).

### 2.4 JU325 Leave-One-Capacity-Tier-Out & CALCE Subcohort Holdout ($h_{\mathrm{crit}} = 0.80$)

- **JU325 tiers:**
  - `tier_0p2Ah` (`143 -> 37`): `ec_ssm` `MK-RCS` achieves `#1` cost **`0.0807`** (`0.00%` FS) vs `fixed_time` `0.1684`; under `kalman_drift`, `uncertainty_threshold` leads (`0.1219`, `0.42%` FS) vs `MK-RCS` (`0.1610`, `0.70%` FS).
  - `tier_1p3Ah` (`101 -> 79`): `kalman_drift` `MK-RCS` achieves `#1` cost **`0.1184`** (`0.47%` FS) vs `fixed_time` `0.1430` (`0.27%` FS); under `ec_ssm`, `random_train_calibrated` (`0.1756`) and `fixed_time` (`0.1856`) slightly edge `MK-RCS` (`0.2060`, `1.13%` FS) while `uncertainty_threshold` (`0.9061`, `5.38%` FS) and `VOI` (`0.8585`, `6.84%` FS) collapse.
  - `tier_1p8Ah` (`174 -> 6`, small holdout): `fixed_time` and `uncertainty_threshold` tie at `0.0334` (`0.00%` FS) vs `MK-RCS` `0.1787` (`ec_ssm`) / `0.1317` (`kalman_drift`), driven by unnecessary false alarms (`3.3%`–`5.0%`) on a tiny zero-failure subcohort.
  - `tier_3p2Ah` (`122 -> 58`): `MK-RCS` dominates both estimators (`kalman` **`0.1476`**, `0.28%` FS; `ec_ssm` **`0.1855`**, `0.62%` FS) vs `fixed_time` `0.3902`/`0.3399` and `uncertainty_threshold` `0.5546`/`0.2400`.
- **CALCE subcohorts (`N=18` total, wide CIs):**
  - `CS2` (`7 train -> 11 test`): `ec_ssm MK-RCS` wins (`0.2130`, `95% CI [0.1568, 0.2806]`, `0.40%` FS, `99.3h`) while `kalman VOI` wins `kalman_drift` (`0.1915`, `[0.0760, 0.3277]`, `1.13%` FS) vs `kalman MK-RCS` (`0.2339`, `0.70%` FS).
  - `CX2` (`11 train -> 7 test`): `ec_ssm MK-RCS` wins (`0.2478`, `95% CI [0.2110, 0.2773]`, `0.00%` FS) and `kalman VOI` edges `kalman MK-RCS` (`0.2463` vs `0.2814`). Because $N \le 11$ per test split, CIs span `~0.12–0.30` cost units and preclude strong population claims.

---

## 3. Unpooled Cross-Cohort Zero-Shot Transfer (`CROSS_COHORT_TRANSFER_RESULTS.csv`, 40 rows)

All parameters are trained strictly on the source cohort and applied zero-shot to the untouched destination cohort, preserving the destination's native $h_{\mathrm{crit}}$ threshold (`0.85` on XJTU, `0.80` on MIT/CALCE).

| Transfer Direction ($N_{\mathrm{src}} \to N_{\mathrm{dst}}$, Target $h_{\mathrm{crit}}$) | Estimator | `fixed_time` Cost (FS%) | `UNC` Cost (FS%) | `VOI` Cost (FS%) | `MK-RCS` Cost (FS%, Effort) | `random_cal` Cost |
|---|---|---|---|---|---|---|
| `MIT -> XJTU` (`141 -> 55`, `0.85`) | `ec_ssm` | 0.1842 (0.94%) | 0.1725 (0.87%) | 0.2727 (2.23%) | **0.1432** (0.66%, 38.6h) | 0.2176 |
| `MIT -> XJTU` (`141 -> 55`, `0.85`) | `kalman_drift` | 0.1995 (0.63%) | 0.1986 (0.73%) | **0.1573** (0.76%) | 0.2043 (0.63%, 85.0h) | 0.2531 |
| `XJTU -> MIT` (`55 -> 141`, `0.80`) | `ec_ssm` | 0.1956 (1.17%) | 0.1613 (0.74%) | 0.0898 (0.46%) | **0.0874** (0.07%, 42.4h) | 0.1988 |
| `XJTU -> MIT` (`55 -> 141`, `0.80`) | `kalman_drift` | 0.2040 (1.24%) | 0.1933 (0.88%) | 0.2297 (1.86%) | **0.1385** (0.83%, 21.9h) | 0.2179 |
| `CALCE -> XJTU` (`18 -> 55`, `0.85`) | `ec_ssm` | 0.1925 (0.66%) | 0.1514 (0.45%) | **0.1005** (0.00%) | 0.1264 (0.00%, 77.4h) | 0.2501 |
| `CALCE -> XJTU` (`18 -> 55`, `0.85`) | `kalman_drift` | 0.1680 (0.85%) | 0.1748 (0.98%) | **0.1185** (0.71%) | 0.1385 (0.63%, 36.5h) | 0.2119 |
| `MIT -> CALCE` (`141 -> 18`, `0.80`) | `ec_ssm` | 0.3545 (1.29%) | 0.3688 (1.70%) | 1.0118 (8.12%) | **0.3192** (1.40%, 42.2h) | 0.5011 |
| `MIT -> CALCE` (`141 -> 18`, `0.80`) | `kalman_drift` | 0.4155 (1.47%) | 0.3479 (1.03%) | 0.5213 (3.29%) | **0.2640** (0.65%, 71.2h) | 0.3977 |

**Finding:** `MK-RCS` achieves lower zero-shot transfer cost than `fixed_time` in **7 of 8** transfer cells and ranks `#1` overall in **5 of 8** (`MIT->XJTU ec_ssm`, `XJTU->MIT ec_ssm/kalman_drift`, `MIT->CALCE ec_ssm/kalman_drift`), whereas `myopic_1step_voi` suffers catastrophic transfer misses (`8.12%` FS on `MIT->CALCE ec_ssm`) or edges `MK-RCS` on `CALCE->XJTU` (`0.00%` FS for both on `ec_ssm`, `VOI` uses less conservative full RPTs). Zero-shot `MIT->CALCE ec_ssm` retains `1.40%` FS (`>1%`), confirming that cross-chemistry zero-shot use still requires destination-domain calibration before safety deployment.

---

## 4. Computational Overhead & CPU-Host SIL Controller Benchmark (`COMPUTATIONAL_BENCHMARK_RESULTS.csv`, 4 rows)

Measured on the Windows x64 CPU host across `961` sequential streaming packets (`307` missing IR packets) generated from held-out `JU325` trajectories using [`run_streaming_sil_v2`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/scheduling_v2/sil_controller_v2.py):

| Estimator | Fit Time (s) | Fit Peak RAM (KiB) | Stream Peak RAM (KiB) | Mean Packet Latency (ms) | P95 Latency (ms) | P99 Latency (ms) | Max Latency (ms) | Passes `<5.0 ms` P99 Budget | Safety Interlock Verified |
|---|---|---|---|---|---|---|---|---|---|
| `ec_ssm` | 0.4884 | 1571.16 | 394.96 | 6.968 | 9.950 | 14.052 | 16.046 | **False** | **True** |
| `kalman_drift` | 0.5656 | 1569.27 | 392.38 | 6.845 | 9.649 | 12.965 | 14.659 | **False** | **True** |
| `gbdt_oof_conformal` | 8.0400 | 3477.56 | 392.42 | 6.635 | 7.863 | 8.467 | 16.349 | **False** | **True** |
| `matern_gpr` | 0.4969 | 4744.74 | 389.86 | 7.070 | 10.123 | 14.117 | 18.275 | **False** | **True** |

**Critical engineering finding:** While streaming memory stays minimal (`~390–395 KiB` peak, ~1.5–4.7 MiB training RAM), the **full per-packet estimator + Monte Carlo path-risk (`n_qmc=128`) controller call** runs at **`6.63–7.07 ms` mean / `8.47–14.12 ms` P99** in pure Python on the host CPU — exceeding the strict `5.0 ms` P99 target (`passes_5ms_p99_budget = False` for all 4 estimators), unlike the earlier lightweight scheduler-only loop (`2.204 ms` P99 in `outputs_v2/a2_confirmatory_sil_trace.json`). However, every missing-IR packet (`307/961`) is handled cleanly (`uses_all_packet_fields = True`, `uses_future_traj_proxy = False`) and the safety quarantine interlock triggers deterministically (`safety_quarantine = 1`, `safety_interlock_verified = True`). Optimizing `n_qmc` vectorization or compiling risk scoring to C/NumPy ahead of any future embedded target is explicitly identified as engineering work rather than claimed as real-time ready.

---

## 5. Figure & Gate Verdict

![Phase 6 Generalization and SIL](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_6_generalization/PHASE_6_GENERALIZATION_AND_SIL.png)

- **Comparison with prior study:** Preserves every previously reported failure case (`MIT 2018-02-20`, `NASA 24C`, `XJTU Batch-1`) alongside full 5-policy, 2-estimator (`ec_ssm`, `kalman_drift`), 3,000-bootstrap CI breakdowns, unpooled transfer across 4 pairs, and honest `passes_5ms_p99_budget = False` CPU-host SIL profiling across all 4 estimators.
- **Gate Verdict:** **PASS WITH LIMITATIONS** — reproducible stress tests, honest non-pooled transfer reporting, and exact host-CPU SIL latency characterization are complete and traceably frozen; genuine scientific limitations under `NASA 24C` bimodal gap, `MIT 2018-02-20` degradation shift, small `CALCE` sample size ($N=18$), and Python host SIL `>5 ms` P99 latency are documented as manuscript scope boundaries.
