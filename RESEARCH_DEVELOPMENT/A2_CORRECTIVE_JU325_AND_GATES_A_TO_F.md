# A2 Corrective JU325 Campaign & Gates A–F Full Technical Report

**Generated:** 2026-12-07  
**Configuration:** [a2_confirmatory_frozen.json](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/configs_v2/a2_confirmatory_frozen.json)  
**Primary Artifacts:** `outputs_v2/a2_confirmatory_metrics/*` and `outputs_v2/a2_confirmatory_figures/confirmatory_fig1..4.png`

---

## 1. Gate A: Mathematical Risk Rigor & Physical Exposure Guard
- **Correlated Joint Path-Crossing & CVaR (`estimators_v2.py`):** Replaced marginal maximum $\max_k P(h_{t+k} \le h_{\text{crit}})$ with deterministic 256-point Quasi-Monte-Carlo simulation across correlated future horizon intervals $\Delta D_{t+1..t+H}$, explicitly modeling random slope uncertainty (`rate_std`), stochastic regime diffusion, and knee transition probability (`cp_prob`). Both joint crossing probability $\rho_t^{\text{joint}}(H) = P(\min_{k=1..H} h_{t+k} \le h_{\text{crit}} \mid \mathcal{F}_t)$ and excess tail CVaR shortfall are computed.
- **Primal-Dual Risk-Budgeted Control (`risk_constrained_scheduler.py`):** Replaced the heuristic scalar risk-debt update with a dual risk multiplier $\lambda_t \in [0.5, 48.0]$ updated via causal Robbins-Monro stochastic subgradient steps, coupled with a retirement bypass (`already_retired` uses 1-step Bayes VOI instead of multi-step in-field hazard) and reducibility check (`rho_defer - post_rho >= max(0.2*eps, 0.01)`).
- **Physical Fade Blind Guard (Audit 4B):** Replaced step counts (`8` steps) with scale-invariant SOH-fade exposure: $\text{fade}_{\text{anchor}} = \Delta D_{\text{anchor}} \cdot \max(\hat{r}_t + 1.645 \sigma_{r,t},\; r_{\text{norm}} + 0.5 r_{\text{knee}})$ compared against `safe_fade_limit = max(min(0.45 * margin, 0.08), 1.5 * med_d * r_norm)` and calendar bound `365 * margin_ratio` days. This stops excessive testing on slow-aging JU325 cells while rapidly catching fast-fading uncharacterized cells (`rate_std` high).

## 2. Section 7 JU325 Corrective Sweep (`ju325_corrective_sweep.csv`, 73 Configurations)

### 2.1 Physical Blind Guard vs. Legacy Step Guard (`ec_ssm`, 5-fold, $n=180$)
| Blind Guard Mode | Full RPT% | Quick% | Res% | Combined Cost | False-Safe% | Bay Hr/Cell |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `physical_fade_guard` | 11.06% | 22.83% | 1.62% | **0.1519** | **0.53%** | 22.53 |
| `legacy_step_8_guard` | 9.87% | 34.45% | 2.77% | 0.2859 | 1.52% | 24.59 |
| `no_blind_guard` | 9.68% | 14.66% | 4.71% | 0.3462 | 2.26% | 21.07 |

### 2.2 Six Knee Hazard Models (`JU325`, 5-fold, $n=180$, $H=3, \epsilon=0.02$)
| Knee Hazard Model | `ec_ssm` Cost | `ec_ssm` FS% | `ec_ssm` RPT% | `kalman_drift` Cost | `kalman_drift` FS% | `kalman_drift` RPT% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `constant_rate` | 0.1473 | 0.53% | 9.54% | 0.1124 | 0.28% | 9.07% |
| `piecewise_rate` | 0.1536 | 0.54% | 11.41% | **0.1087** | 0.20% | 10.26% |
| `bayesian_changepoint` | 0.1519 | 0.53% | 11.06% | 0.1100 | 0.20% | 10.90% |
| `hidden_state` | **0.1465** | **0.51%** | 11.17% | 0.1097 | 0.21% | 9.36% |
| `scenario_mc` | 0.1619 | 0.56% | 11.99% | 0.1126 | **0.20%** | 10.75% |
| `dro_moment` | 0.1513 | 0.53% | 11.06% | 0.1130 | 0.23% | 10.38% |

### 2.3 Horizon Sweep (`ec_ssm`, 5-fold) & Noise Perturbation (Folds 0–1, $n=72$)
- Across $H \in \{1, 2, 3, 6, 12\}$ (`eps=0.02`), `H=12` reduces cost to **0.1213** (`0.33%` FS, `10.04%` RPT) vs `H=1` (`0.1431`, `0.51%` FS).
- **4-Action vs 3-Action (`JU325`):** `ec_ssm` `4action_with_res_check` achieves `0.1519` (`1.62%` `res_check`) vs `3action_no_res_check` `0.1484`; `kalman_drift` achieves `0.1100` (`4action`) vs `0.1101` (`3action`). Thus cheap `Res_SS` provides selective early checks (~`0.8–5.7%` depending on estimator) at comparable overall cost.
- **Noise Perturbation (`1x -> 2x -> 5x` SD):** Under `2x` noise perturbation on `ec_ssm`, MK-RCS cost stays **0.1304** (`0.45%` FS) vs `uncertainty_threshold` `0.2016` (`0.56%` FS) and `fixed_time` `0.2356` (`0.15%` FS). Under extreme `5x` corruption, MK-RCS shifts smoothly to `0.1860` (`0.75%` FS) vs `uncertainty_threshold` `0.1722` (`0.22%` FS, `16.3%` RPT) and `fixed_time` `0.2415`.

## 3. Gate D Generalization & Sensitivity Analysis (`confirmatory_gate_d_*.csv`)

### 3.1 Within-Cohort Holdouts & Cross-Cohort Transfer (`ec_ssm`)
- **JU325 Leave-One-Tier-Out:** Beats FIX & UNC on `tier_0p2Ah` (`0.0807` vs `0.1684`/`0.1647`, `0.00%` FS) and `tier_3p2Ah` (`0.1863` vs `0.3399`/`0.2400`); competitive on `tier_1p3Ah` (`0.2068` vs `0.1856` FIX, `0.9061` UNC).
- **MIT Leave-One-Batch-Out:** Beats FIX & UNC on 3 of 4 batches (`2017-05-12`: `0.0400`, `2018-04-03`: `0.0133`, `2018-04-12`: `0.0314`); on fast-degrading `2018-02-20`, `uncertainty_threshold` reaches lower cost (`0.1754` vs `0.5914`).
- **NASA Leave-One-Temp-Out:** Strong on `amb_43C` (`0.0115`, `0.00%` FS) and `amb_4C` (`0.0249`, `0.00%` FS), whereas holding out middle temperature `amb_24C` from `4C+43C` (`n=13` train) degrades to `1.7557` (`13.9%` FS).
- **XJTU Leave-One-Protocol-Out (with strictly fold-local Batch-3 bridge):** Lower cost than FIX on `Batch-2`, `Batch-3`, `Batch-4`, `Batch-5` (`0.3220` vs `0.5710`), and `Batch-6` (`0.1254` vs `0.1687`); `Batch-1` FIX is `0.0757` vs MKR `0.0945`.
- **Cross-Cohort Unpooled Zero-Shot Transfer (`has_quick_test=False`):**
  - `MIT -> XJTU (0.85)`: MK-RCS **0.1446** (`0.68%` FS) vs FIX `0.1842` / UNC `0.1725`.
  - `XJTU -> MIT (0.80)`: MK-RCS **0.0763** (`0.15%` FS) vs FIX `0.1956` / UNC `0.1613`.
  - `CALCE -> XJTU (0.85)`: MK-RCS **0.1231** (`0.00%` FS) vs FIX `0.1925` / UNC `0.1514`.
  - `MIT -> CALCE (0.80)`: MK-RCS **0.3192** vs FIX `0.3545` / UNC `0.3688`.

### 3.2 Separated Threshold & Stress Sensitivities (`confirmatory_gate_d_sensitivities.csv`)
- **0.80 vs 0.85 Thresholds:** On `XJTU` (`n=18` test fold), `0` cells reach `0.80` (`cost=0.0461`, `0.00%` FS), while `14/18` reach `0.85` (MKR **0.0991**, `0.00%` FS vs FIX `0.1563`, UNC `0.2205`).
- **Missing Quick Observations:** Under `50%` and `100%` dropout on `JU325`, MKR stays robust (`0.1057` and `0.1211`, `0.07%` FS vs FIX `0.2187`). On `MIT`, removing noisy quick tests shifts MKR toward full RPTs (`14.4%` RPT) and cuts MIT test cost from `0.1861` (`1.31%` FS) down to `0.0963` (`0.37%` FS), confirming that MIT quick-test uncertainty at $\le 0.85$ explains the modest MIT `ec_ssm` sensitivity gap.
- **Sensor Bias (`+10% Ah, +5C`), RPT Noise (`3x`), & Calendar-Only Exposure:** On `JU325` and `XJTU`, MKR consistently outperforms FIX (`0.1015` vs `0.2424` on JU325 sensor bias; `0.1021` vs `0.1563` on XJTU sensor bias).

## 4. Gate E & F Verification Summary
- **SIL Controller (`confirmatory_sil_benchmark.json`):** `n_packets_timed = 961`, `n_missing_ir_packets = 307`, `mean = 1.214 ms`, `p95 = 1.733 ms`, `p99 = 2.204 ms` (`< 5.0 ms`), `max = 3.277 ms`, `safety_interlock_verified = true`. **Physical hardware bench (48–72V pack/BMS) remains absent.**
- **Automated Verification (`task-373`):** `27 / 27` tests in `tests_v2` (`30.24s`) and `6 / 6` tests in `tests.test_measurement_semantics_gate12_raw` (`0.002s`) pass.
