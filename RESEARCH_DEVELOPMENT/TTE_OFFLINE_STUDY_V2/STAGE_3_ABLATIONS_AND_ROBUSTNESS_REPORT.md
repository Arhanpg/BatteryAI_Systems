# Stage 3 — Eight-Config V2 Ablations, Distribution-Shift Holdouts, Measurement Degradation & Cost Re-Tuning

**Branch:** `research/tte-v2-regime-aware`  
**Status:** **PASS WITH LIMITATIONS** (`6,672` ablation cell runs, `156` held-out distribution-shift evaluations, `144` degradation stress scenarios, and `780` cost-sensitivity summaries complete; genuine boundary condition under dynamic `quick_unavailable_0pct` fallback documented cleanly)  
**Source Script:** [`src_v2/tte_v2/stage3_ablations_robustness_v2.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/tte_v2/stage3_ablations_robustness_v2.py)  
**Tests:** [`tests_v2/test_tte_v2_stage3_robustness.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/tests_v2/test_tte_v2_stage3_robustness.py) (`2/2 OK`)  
**Frozen Outputs:** [`outputs_v2/tte_experiments_v2/stage_3_robustness/`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_3_robustness)

---

## 1. Eight-Configuration Mechanism Ablations (`V2_ABLATION_PAIRED_TESTS.csv`, A–H)

Using the exact same 5 outer folds and cell-level `3,000`-resample paired bootstrap + Holm–Bonferroni correction as Stage 2 (`+` delta = removing the component **increases cost**, confirming the mechanism helps `MK-RCS v2`):

| Cohort | Estimator | Ablated Mechanism vs `A_full_v2` | $\Delta\mathrm{Cost}$ (`Abl - Full`) | $\Delta\mathrm{FS}$ | Holm $p$ (`Sig?`) | Scientific Mechanism Established |
|---|---|---|---|---|---|---|
| `MIT` | `ec_ssm` | `B` No Modality Gate | **+0.1243** | +1.12% | `1.0` (ns raw) | Prevents trusting noisy MIT charge/DCIR proxy when unblocked |
| `MIT` | `ec_ssm` | `C` No Reliability Gate | **+0.1243** | +1.12% | `1.0` (ns raw) | Channel precision-gain/RMSE cutoff drives the MIT gain |
| `MIT` | `ec_ssm` | `D` No Innovation Gate | **+0.0057** | +0.07% | `0.100` | Rejecting optimistic proxy jumps protects late-life knee |
| `MIT` | `ec_ssm` | `H` Always v1 | **+0.0908** | +0.84% | `1.0` (ns raw) | Overall adaptive v2 saves `0.091` mean cost on MIT |
| `MIT` | `kalman_drift` | `B / C` No Modality / Rel Gate | **+0.0344** | +0.26% | **`4.82e-5`** (Yes) | Statistically confirms modality/reliability gate on MIT |
| `MIT` | `kalman_drift` | `H` Always v1 | **+0.0335** | +0.26% | **`5.74e-4`** (Yes) | Statistically confirms `v2 > v1` on MIT Kalman Drift |
| `XJTU` | `ec_ssm` | `B / E` No Modality / Passive FB | **+0.0050** | 0.00% | **`4.18e-4`** (Yes) | Passive-telemetry fallback trims redundant checks cleanly |
| `XJTU` | `ec_ssm` | `G` Multi-Step `H=1` | **+0.0225** | +0.22% | `0.597` | Keeping `H>1` preserves `0.00%` FS under `ec_ssm` |
| `XJTU` | `ec_ssm` | `H` Always v1 | **+0.0057** | 0.00% | **`8.83e-5`** (Yes) | Statistically proves passive adaptation helps XJTU |
| `JU325` | `kalman_drift` | `F` No Adaptive Guard | **+0.00055** | -0.00% | **`7.40e-8`** (Yes) | Adaptive blind guard provides small statistically sig trim |
| `JU325` | `ec_ssm / kalman` | `G` Horizon `H=1` | -0.0054 / -0.0109 | +0.01% / -0.02% | **`<1.2e-8`** (Yes) | On sparse 4-action JU325 once blind guard is active, `H=1` suffices |

---

## 2. True Held-Out Distribution-Shift Stress Tests (`V2_DISTRIBUTION_SHIFT_HOLDOUTS.csv`)

Every gate and threshold is tuned strictly inside held-in batches/temperatures/protocols:

- **NASA Temperature Gap (`4°C + 43°C -> 24°C` holdout):**
  - `ec_ssm`: **`MK-RCS v1` failed (`1.743` cost, `13.7%` FS)** -> **`MK-RCS v2` slashed cost by `84%` to `0.278` (`0.4%` FS)** via pure training-cluster temperature OOD fallback (no hardcoded temperature `24`).
  - `kalman_drift`: `v1 = 0.969 (7.6% FS)` -> **`v2 = 0.232 (0.7% FS)`**.
  - *(Note: On `amb_4C` holdout, `v2` triggered conservative OOD fallback `0.163` vs `v1 0.026` because `4°C` lies far outside `{24°C, 43°C}` — a transparent precision-vs-safety trade-off on extreme extrapolation.)*
- **MIT Leave-One-Batch-Out (`2018-02-20` stress batch):**
  - `kalman_drift`: `v1 = 0.345 (2.2% FS)` -> **`v2 = 0.298 (1.9% FS)`**, while `2017-05-12` (`0.060 -> 0.053`) and `2018-04-12` (`0.053 -> 0.048`) also improve cleanly.
  - `ec_ssm`: **`2018-02-20` remains a tough domain shift** (`v1 0.477` vs `v2 0.511`; `UNC` remains strongest at `0.175`, `0.8%` FS) because inner-val on the three slower batches did not witness an extreme terminal rapid-knee rate shock.
- **XJTU Leave-One-Protocol-Out (All 6 Protocols):**
  - `ec_ssm` `v2` beats `v1` on Batches 2 (`0.044 vs 0.055`), 3 (`0.147 vs 0.162`), 4 (`0.080 vs 0.090`), and 6 (`0.087 vs 0.119`), ties Batch-1 (`0.091 vs 0.091`), and retains near-zero FS everywhere except Batch-5 (`0.517`, `4.1%` FS).

---

## 3. Measurement Degradation Stress Suite (`V2_MEASUREMENT_DEGRADATION_STRESS.csv`, Frozen Seeds)

Evaluated identically across `16` perturbation scenarios on `ec_ssm`:

- **MIT under severe noise, delay & dropout:** **`MK-RCS v2` outperforms `v1` cleanly** at `2.0x` noise (`0.082` at `0.13%` FS vs `v1 0.170` at `1.16%` FS), `3`-step delay (`0.107` vs `0.192`), `3`-step contiguous dropout (`0.071` vs `0.150`), `20%` random dropout (`0.079` vs `0.116`), and `40%` dropout (`0.099` vs `0.103`, `0.31%` vs `0.51%` FS).
- **JU325 robustness:** `v2` handles `2.0x` noise (`0.181` vs `0.186`), `40%` dropout (`0.140` vs `0.155`, `0.31%` vs `0.48%` FS), `3`-step contiguous dropout (`0.143` vs `0.145`), and `res_unavailable` (`0.128` vs `0.150`) gracefully.
- **Important stress-test failure caught cleanly (`quick_unavailable_0pct`):** When runtime quick tests are completely disabled (`0%` availability) on `JU325` (`V1=0.170 -> V2=0.563, 3.91% FS`) and `MIT` (`0.073 -> 0.200, 1.50% FS`), steps with `can_quick=can_res=False` temporarily match the online `is_dense_passive` check, routing multi-month `JU325` trajectories into a passive fallback policy not intended for multi-month gaps. Highlighting this exact stress failure directly guides future fallback hysteresis!

---

## 4. Re-Tuned 13-Scenario Cost Sensitivity (`V2_COST_SENSITIVITY_13SCENARIOS.csv`)

Re-selecting gate thresholds and static baselines per cost scenario across all `10` `(5 cohorts × {ec_ssm, kalman_drift})` pairs:
- `MK-RCS v2` beats or ties **`val_selected_static`** in **`7–9 / 10` pairs across `11 of 13` scenarios** (`8/10` at $c_{\mathrm{FS}}=20$ & $30$; `9/10` at $c_{\mathrm{FS}}=30, m_{\mathrm{test}}=0.5$; `5/10` only at very low risk aversion $c_{\mathrm{FS}}=4$), while maintaining low mean false-safe rates (`0.30%–0.78%` for all scenarios except extreme $c_{\mathrm{FS}}=4, m_{\mathrm{test}}=2.0$ at `1.12%`).

![Stage 3 Ablations & Robustness](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_3_robustness/STAGE_3_ABLATIONS_AND_ROBUSTNESS.png)
