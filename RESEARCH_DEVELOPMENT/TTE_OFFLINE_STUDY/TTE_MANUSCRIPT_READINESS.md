# IEEE TTE Manuscript Readiness & Frozen Scientific Specification (Phase 7)

**Target Venue:** *IEEE Transactions on Transportation Electrification* (Regular Paper, Double-Column, 8-Page Strict Target, Conventional Subscription Route — Zero Open Access Fee)  
**Working Title:** *Risk-Aware Multi-Action Diagnostic Scheduling for Electric-Vehicle Batteries Under Heterogeneous Telemetry and Diagnostic Constraints*  
**Verified Institutional Affiliation:** Indian Institute of Information Technology Dharwad, Karnataka, India *(Confirm final author list and email correspondence before portal submission.)*  
**Frozen Experimental Evidence Base:** `TTE_OFFLINE_STRENGTHENING_V1_2026_12_08` (`417` cells, `24,126` decision epochs across `5` unpooled public cell cohorts + `1` external `36`-cell / `3`-branch WLTP physical test-bench battery pack across `410` cycles / `69` valid capacity checks)

---

## 1. Manuscript Release Gate Checklist (Gates 1–6)

| Release Criterion | Status | Exact Verified Evidence & Scope Limitation |
|---|---|---|
| **Gate 1 — Data Integrity** | **PASS WITH LIMITATIONS** | All 5 cell cohorts & 1 WLTP pack source/DOI/licence recorded ([DATA_PROVENANCE_AND_LICENCES.md](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/RESEARCH_DEVELOPMENT/TTE_OFFLINE_STUDY/DATA_PROVENANCE_AND_LICENCES.md)); SHA-256 manifest verified; zero temporal/cell leakage. Honest MIT limitation documented: `data.matr.io/1` live `HEAD 200 OK` (`10.87 GB`), canonical raw `.zip` not re-downloaded locally (`~2.0 GB` free disk), audited derivative [`data_v2/a2_mit_cleaned.parquet`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/data_v2/a2_mit_cleaned.parquet) hashed and invariant tests passing. |
| **Gate 2 — Complete Comparisons** | **PASS** | `4` estimators × `5` primary policies × `5` unpooled cohorts (`8,340` cell outcomes + `50,040` seed-level training-calibrated random trials across `30` seeds); cell-level 3,000-bootstrap CIs & Holm–Bonferroni tests (`PAIRED_STATISTICAL_TESTS.csv`). |
| **Gate 3 — Cost & Pareto Robustness** | **PASS** | `13` re-tuned cost scenarios ($c_{\mathrm{FS}} \in \{4, 8, 12, 20, 30\}$, $m_{\mathrm{test}} \in \{0.5, 1, 2\}$, quick-cost splits); explicit Pareto frontiers showing exact cohorts/regimes where proposed controller dominates (`JU325`, `NASA ec_ssm` cost, `XJTU kalman_drift`) and where simpler policies dominate (`MIT`, `XJTU ec_ssm`). |
| **Gate 4 — Scientific Explanation** | **PASS** | Out-of-fold risk calibration audited across `93,168` test points (Platt/conformal cuts ECE on `MIT` `0.263 -> 0.0064` & `XJTU` `0.270 -> 0.0164`); `MIT` loss traced to noisy `quick_test` + `2018-02-20` shift (`0.1427 -> 0.0731` without quick_test); `XJTU` loss traced to passive telemetry (`VOI` `0.0675` vs `0.0811`); ablations A–G measured with CIs. |
| **Gate 5 — Automotive Pack Relevance** | **PASS WITH LIMITATIONS** | CORA `doi:10.34810/DATA2395` audited across `410/410` Parquets: broken `P3S11` thermistor isolated, `Cycle 246` cutoff shift caught, `36`-cell $\Delta V_{\mathrm{cell,max}}$ correlates with weakest-branch capacity ($r = -0.382$, $p = 0.0012$). Presented strictly as a **1-pack retrospective branch-imbalance case study** (`57` post-warmup checks, no fabricated cell capacities, no pack EOL). |
| **Gate 6 — Manuscript Specification** | **READY FOR DRAFTING** | Exact code-verified equations & Algorithm 1 assembled below; CPU-host SIL timing (`6.63–7.07 ms` mean, `8.47–14.12 ms` P99, `passes_5ms_p99_budget=False`) cleanly separated from automotive MCU/hardware claims; internal jargon stripped checklist ready. |

---

## 2. Exact Mathematical Formulation (Verified Against Source Code)

> Every equation and constant below is transcribed directly from [`estimators_v2.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/scheduling_v2/estimators_v2.py) and [`risk_constrained_scheduler.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/scheduling_v2/risk_constrained_scheduler.py) rather than idealized prose.

### 2.1 Strictly Causal Cumulative Physical Exposure

For cell/system trajectory $i$ at decision epoch $t \ge 1$ with step elapsed time $\Delta \tau_{i,t}^{\mathrm{hr}} \ge 0$, normalized charge throughput step $\Delta Q_{i,t}^{\mathrm{norm}} \ge 0$, depth-of-discharge step $\Delta \mathrm{DoD}_{i,t} \ge 0$, and observed temperature $T_{i,t}$ ($^\circ\mathrm{C}$), causal exposure increment $\Delta D_{i,t}$ (`compute_causal_exposure_v2`) is:

$$
\Delta D_{i,0} = 0, \qquad \Delta D_{i,t} = \alpha_{\mathrm{Ah}}\,\Delta Q_{i,t}^{\mathrm{norm}} + \beta_{\mathrm{cal}}\,\exp\!\Big(\mathrm{clip}\big(\kappa_T (T_{i,t} - 25),\, -2.5,\, 2.5\big)\Big)\frac{\Delta \tau_{i,t}^{\mathrm{hr}}}{24} + \gamma_{\mathrm{DoD}}\,\Delta \mathrm{DoD}_{i,t}
$$

with $\kappa_T = 0.03\;\mathrm{^\circ C^{-1}}$, cumulative exposure $D_{i,t} = \sum_{s=0}^{t} \Delta D_{i,s}$, and non-negative training-fold weights $(\alpha_{\mathrm{Ah}}, \beta_{\mathrm{cal}}, \gamma_{\mathrm{DoD}})$ solved via regularized ridge projection (`fit_causal_exposure_v2`). Note that on `JU325`, normalized Ah step is absent (`cum_ah_norm = 0`) and temperature defaults to `25°C`, making $\Delta D_{i,t}$ a calendar-plus-test proxy.

### 2.2 Diagnostic Action Ontology & Heteroscedastic Observation Models

At decision epoch $t$, the scheduler selects $a_t \in \mathcal{A}_t \subseteq \{\mathrm{defer}, \mathrm{res\_check}, \mathrm{quick\_test}, \mathrm{full\_rpt}\}$, constrained by physical action availability:
- **Full reference performance test ($\mathrm{full\_rpt}$):** Always admissible ($c_{\mathrm{full}} = 0.35$, nominal bay time $3.5\;\mathrm{h}$); observes $z_t^{\mathrm{full}} = h_{i,t}$ with repeatability noise $\sigma_{\mathrm{full}} = \max(\sigma_{\mathrm{rpt},i}, 10^{-3})$.
- **Quick diagnostic ($\mathrm{quick\_test}$):** Admissible only when cohort possesses an independent fast measurement (`JU325` high-rate RPT, `MIT` fast-charge window features, `NASA` fresh EIS check; $c_{\mathrm{quick}} = 0.08$, duration $0.25\;\mathrm{h}$). Predicted mean and heteroscedastic noise (`HeteroscedasticQuickModelV2`) are:
  $$
  z_t^{\mathrm{quick}} = \mathrm{clip}\!\big(w_\mu^\top \tilde{x}_t + b_\mu,\, 0.25,\, 1.06\big), \qquad \sigma_{\mathrm{quick},t} = \mathrm{clip}\!\Big(\sqrt{\exp(w_\sigma^\top \tilde{x}_t + b_\sigma)},\, 0.008,\, 0.12\Big)
  $$
  where causal feature vector $\tilde{x}_t$ concatenates cohort quick features, current $D_{i,t}$, and $\ln(1 + \mathrm{elapsed\_days}_t)$; if the `ir_available` indicator is zero, $\sigma_{\mathrm{quick},t} \leftarrow \min\!\big(\sqrt{\sigma_{\mathrm{quick},t}^2 + \sigma_{\mathrm{miss\_IR}}^2},\, 0.14\big)$ (missing-IR variance inflation).
- **Resistance-only check ($\mathrm{res\_check}$):** Admissible only on `JU325` when `allow_res_check=True` (`Res_SS` steady-state resistance proxy, $c_{\mathrm{res}} = 0.03$, duration $0.05\;\mathrm{h}$), using regularized ridge mapping over `[quick_delta_res_rel, D_t, ln(1 + elapsed_days_t)]` and constant OOF residual $\sigma_{\mathrm{res}}$.
- **Passive telemetry defer ($\mathrm{defer}$):** Zero active test cost ($c_{\mathrm{defer}} = 0$, $0\;\mathrm{h}$); updates state belief via causal propagation only.

### 2.3 State-Space & Nonparametric Estimators (Fold-Local Training)

Before action selection at epoch $t$, every estimator yields a causal belief tuple $(\hat{h}_t, \sigma_t, \hat{r}_t, \sigma_{r,t}, \pi_{\mathrm{cp},t})$:

1. **Corrected Empirical-Bayes Knee-Aware EKF (`EC-SSM`, `CorrectedECSSMV2`):**
   Three-state latent vector $x_t = [h_{\mathrm{eff},t},\; z_{r,t},\; \eta_{\mathrm{rec},t}]^\top$ with predicted health $h_t = H^\top x_t = h_{\mathrm{eff},t} + \eta_{\mathrm{rec},t}$ ($H = [1, 0, 1]^\top$). Across inter-observation step $\Delta D_t = D_t - D_{\mathrm{last}}$, softplus fade rate is $r(z_{r}) = \ln(1 + \exp(\mathrm{clip}(z_r, -8, 4)))$ and transient recovery decay is $\phi_t = 0.70 \exp(-\Delta D_t / 0.15)$:
   $$
   f(x_{\mathrm{last}}, \Delta D_t) = \begin{bmatrix} h_{\mathrm{eff}} - r(z_r)\,\Delta D_t \\ z_r \\ \phi_t\,\eta_{\mathrm{rec}} \end{bmatrix}, \qquad F_t = \begin{bmatrix} 1 & -\sigma_{\mathrm{sig}}(z_r)\Delta D_t & 0 \\ 0 & 1 & 0 \\ 0 & 0 & \phi_t \end{bmatrix}
   $$
   with diagonal process covariance $Q_t = \mathrm{diag}\big(\sigma_h^2 \Delta D_t,\, \sigma_{z_r}^2 \Delta D_t,\, \sigma_\eta^2(1 - \phi_t^2)\big)$. On diagnostic observation $z_t$ with nominal variance $R_{\mathrm{base}} = \sigma_a^2$, innovation $\nu_t = z_t - H^\top x_t$ undergoes Huber gating for noisy tests ($a \neq \mathrm{full\_rpt}$, $k_{\mathrm{eff}} = \max(k_{\mathrm{Huber}}, 4)$):
   $$
   R_{\mathrm{eff},t} = \begin{cases} R_{\mathrm{base}}, & a_t = \mathrm{full\_rpt} \text{ or } \frac{|\nu_t|}{\sqrt{H^\top P_t H + R_{\mathrm{base}}}} \le k_{\mathrm{eff}}, \\ R_{\mathrm{base}} \left(\frac{|\nu_t|}{k_{\mathrm{eff}}\sqrt{H^\top P_t H + R_{\mathrm{base}}}}\right)^2, & \text{otherwise}, \end{cases}
   $$
   followed by standard Joseph-form Kalman covariance update $P_t^+ = (I - K_t H^\top)P_t(I - K_t H^\top)^\top + R_{\mathrm{eff},t} K_t K_t^\top$ and Markov Bayesian change-point posterior update $\pi_{\mathrm{cp},t}$ (`update_cp_posterior`).

2. **Linear Kalman Drift (`kalman_drift`, `LinearKalmanDriftV2`):**
   Two-state linear Gaussian tracker $x_t = [h_t, \dot{h}_t]^\top$ with transition $F_t = \begin{bmatrix} 1 & \Delta D_t \\ 0 & 1 \end{bmatrix}$, diagonal process noise $Q_t = \mathrm{diag}(q_h^2 \Delta D_t, q_r^2 \Delta D_t)$ fitted from training lag-(1,2) increments, observation $H = [1, 0]$, and Joseph-form update without Huber downweighting or transient recovery state.

3. **Cell-Grouped Out-of-Fold Conformal GBDT (`gbdt_oof_conformal`, `OOFConformalGBDTEstimatorV2`):**
   Trains three `GradientBoostingRegressor` models (squared-error median $\hat{h}_{\mathrm{med}}$, $\alpha=0.025$ lower quantile $\hat{h}_{0.025}$, $\alpha=0.975$ upper quantile $\hat{h}_{0.975}$) over 9 causal anchor features `[d_now, ah_now, days_now, temp_now, d_since, h_anc, sig_anc, slope_anc, d_since * slope_anc]` at strides $\{1,3,6\}$. Inner **cell-disjoint** OOF folds compute per-cell 90th-percentile normalized residuals and finite-sample quantile multiplier $q_{\mathrm{conf}} \in [0.85, 3.0]$ at level $\min(0.95(1 + 1/M_{\mathrm{cal}}), 0.995)$; predictive std is $\sigma_t = \max\big(q_{\mathrm{conf}} \frac{\hat{h}_{0.975}-\hat{h}_{0.025}}{2 \cdot 1.96},\, \sigma_{\min}\big)$ fused with precision-weighted scalar Bayesian updates upon active measurements.

4. **Matérn-3/2 Gaussian Process Regression (`matern_gpr`, `MaternGPRV2`):**
   Parametric sublinear prior mean $m(D) = 1 + \beta_1 D + \beta_2 \sqrt{\max(D,0)}$ plus kernel $k(d, d') = \sigma_f^2 \big(1 + \frac{\sqrt{3}|d-d'|}{\ell}\big)\exp\!\big(-\frac{\sqrt{3}|d-d'|}{\ell}\big) + \sigma_{\mathrm{noise}}^2 \delta_{dd'}$, conditioning sequentially over a sliding window of the last 30 observed diagnostics $(d_{\mathrm{obs}}, y_{\mathrm{obs}}, \sigma_{\mathrm{obs}}^2)$.

### 2.4 Joint Path-Crossing Risk, Tail CVaR Shortfall & Primal-Dual Objective (`MK-RCS`)

Given pre-action belief $(\hat{h}_t, \sigma_{\mathrm{eff},t})$ (where $\sigma_{\mathrm{eff},t} = \sigma_t \cdot s_{\mathrm{ACI},t}$ when ACI is active), current fade rate $\hat{r}_t$, change-point posterior $\pi_{\mathrm{cp},t}$, and upcoming physical exposure horizon $\{d_k\}_{k=1}^{H}$ estimated from the causal mean of recent observed steps:

- **One-step immediate decision risk:** For normal-CDF crossing probability $p_{\mathrm{fail}}(\mu, \sigma) = \Phi\!\big((h_{\mathrm{crit}} - \mu)/\sigma\big)$ and post-action variance reduction $\sigma_{\mathrm{post}}^2(a) = (1 - w_a)\sigma_{\mathrm{eff}}^2$ with Kalman gain weight $w_a = \sigma_{\mathrm{eff}}^2 / (\sigma_{\mathrm{eff}}^2 + \sigma_a^2)$, minimum Bayes decision loss is:
  $$
  R_{\mathrm{Bayes}}(\mu, \sigma) = \min\!\Big(c_{\mathrm{FS}}\,p_{\mathrm{fail}}(\mu, \sigma),\;\; c_{\mathrm{FA}}\,(1 - p_{\mathrm{fail}}(\mu, \sigma))\Big)
  $$
  and retired regime occurs when $c_{\mathrm{FS}}\,p_{\mathrm{fail}}(\hat{h}_t, \sigma_{\mathrm{eff},t}) \ge c_{\mathrm{FA}}(1 - p_{\mathrm{fail}}(\hat{h}_t, \sigma_{\mathrm{eff},t}))$, where only positive 1-step VOI tests are permitted.
- **Correlated Joint Path-Crossing Risk & Shortfall CVaR (`bayesian_changepoint` model, $M=128$ Halton QMC paths for $\mathrm{defer}$, $9$-point Gauss-Hermite preposterior $\times M=64$ paths for test actions):**  
  Across each QMC trajectory $m \in \{1,\dots,M\}$, initial state $h_0^{(m)} = \mu + \sigma z_0^{(m)}$ evolves via drift $r^{(m)}$ and stochastic Markov knee indicator $I_k^{(m)} = \mathbf{1}\{u_{\mathrm{cp}}^{(m)} \le \pi_{\mathrm{cp},t}\} \lor \mathbf{1}\{\mathrm{prox}(h_{k-1}^{(m)}) > 0.65\}$, giving path-minimum health $h_{\min}^{(m)} = \min_{0 \le k \le H} h_k^{(m)}$:
  $$
  \rho_H(a) = \mathbb{E}_{z \mid a}\!\left[\frac{1}{M}\sum_{m=1}^{M} \mathbf{1}\!\left\{h_{\min}^{(m)} \le h_{\mathrm{crit}}\right\}\right], \qquad \mathrm{CVaR}_{0.05}(a) = \mathbb{E}_{z \mid a}\!\left[\text{mean of largest }\lceil 0.05M \rceil\text{ values of } \max(h_{\mathrm{crit}} - h_{\min}^{(m)}, 0)\right]
  $$
  Note explicitly in the paper: $\rho_H(a)$ is a **calibrated forward-horizon empirical/QMC joint crossing estimator** under the fitted transition model, **not** an analytic distribution-free finite-sample safety guarantee proof.
- **Primal-Dual Objective & Physical Blind Guard:**  
  With combined immediate/next-step expected decision loss $\bar{R}_{\mathrm{step}}(a)$, test fee $c(a)$ (plus queue penalty when enabled), dual risk multiplier $\lambda_t \in [0.5, \lambda_{\max}]$, and CVaR weight $w_{\mathrm{CVaR}}$:
  $$
  J_{\lambda_t}(a) = \bar{R}_{\mathrm{step}}(a) + c(a) + \lambda_t\,\rho_H(a) + w_{\mathrm{CVaR}}\,\mathrm{CVaR}_{0.05}(a)
  $$
  The physical blind guard checks accumulated upper-confidence fade $\Delta D_{\mathrm{anc}}(\hat{r}_t + 1.645\,\sigma_{r,t}) \ge \min(f_{\mathrm{margin}}\cdot \max(\hat{h}_t - h_{\mathrm{crit}}, 0.015), D_{\max})$ or calendar ceiling $\Delta \mathrm{days}_{\mathrm{anc}} \ge \tau_{\max} \cdot \mathrm{clip}(\frac{\max(\hat{h}_t - h_{\mathrm{crit}}, 0.015)}{0.15}, 0.25, 1.5)$. Additionally, an unmonitored `defer` is overridden **only** when either the blind guard trips OR reducible risk satisfies $\rho_H(\mathrm{defer}) > \epsilon_{\mathrm{eff}}$ AND $\rho_H(\mathrm{defer}) - \rho_H(a_{\mathrm{best\_test}}) \ge \max(0.20\epsilon_{\mathrm{eff}}, 0.010)$, selecting the cheapest admissible test capable of keeping post-test crossing risk near $\epsilon_{\mathrm{eff}}$.
- **Causal Online Updates (Strict Post-Selection Order):**  
  After selecting $a_t$ (with optional random safety audit quota $p_{\mathrm{audit}} = 0.05$), updating belief and computing operational decision $d_{\mathrm{field},t} \in \{0,1\}$, full RPTs update the IPW-ACI conformal scale $s_{\mathrm{ACI},t+1} = \mathrm{clip}(s_{\mathrm{ACI},t} \exp(\gamma\,\min(w_{\mathrm{IPW}},3)(e_t - 0.05)), 0.65, 2.50)$, quick/res checks execute precision-weighted anchor updates $D_{\mathrm{anc}} \leftarrow D_{\mathrm{anc}} + w_a(D_t - D_{\mathrm{anc}})$, and the dual multiplier updates via projected Robbins–Monro step:
  $$
  \lambda_{t+1} = \mathrm{clip}\!\Big(\lambda_t + \eta_\lambda\big(s_{\mathrm{FS},t} - \epsilon_{\mathrm{risk}}\big),\;\; 0.5,\;\; \lambda_{\max}\Big)
  $$
  where $s_{\mathrm{FS},t} = w_{\mathrm{IPW}}\mathbf{1}\{\text{FS on }\mathrm{full\_rpt}\}$ if tested, else $p_{\mathrm{fail}}(\hat{h}_t^+,\sigma_t^+)(1 - d_{\mathrm{field},t})$.

---

## 3. Code-Matched Algorithm 1 (`replay_cell_v2` + `_select_mkr_rcs_action`)

```text
Algorithm 1: Causal MK-RCS Sequential Diagnostic Scheduling Loop
Input: Fitted estimator E, trajectory prefix features x_0:t, horizon H, risk target eps_risk, ACI params, dual init lambda_0
Initialize: State x_0, P_0; anchor (D_anc=D_0, day_anc=day_0); s_ACI = 1.0; B_excess = 0.0; lambda = lambda_0
For t = 0, 1, ..., T-1 do
  1. Compute causal exposure increment dD_t and cumulative D_t using only records <= t.
  2. Predict pre-action state belief (h_hat_t, sigma_t, r_hat_t, sigma_r_t, pi_cp_t) <- E.predict(state, t).
  3. Apply ACI uncertainty scale: sigma_eff <- s_ACI * sigma_t.
  4. If t == 0: select a_t = full_rpt (baseline reference).
  5. Else:
       a. Compute effective risk budget eps_eff <- clip(eps_risk * clip(1 - 0.5*B_excess, 0.40, 1.20), 0.002, 0.25).
       b. If already_retired (c_FS * p_fail >= c_FA * (1 - p_fail)):
            select a_t in admissible A_t maximizing 1-step VOI - c(a) (defer if none positive).
       c. Else:
            i.   Evaluate QMC joint path-crossing rho_H(defer), CVaR(defer), and GH-9 preposterior
                 (rho_H(a), CVaR(a)) for each admissible diagnostic a in A_t\{defer}.
            ii.  Evaluate Lagrangian cost J_lambda(a) for all a in A_t.
            iii. Evaluate physical exposure/calendar blind guard (blind_violated) and reducible risk check:
                 hard_trigger <- (rho_H(defer) > eps_eff) and (rho_H(defer) - rho_H(best_test) >= max(0.20*eps_eff, 0.010)).
            iv.  If neither blind_violated nor hard_trigger: a_det = argmin_a J_lambda(a).
                 Else: select cheapest admissible diagnostic (res_check -> quick_test -> full_rpt)
                       satisfying post-test risk feasibility tolerance.
       d. Randomized safety audit draw: if a_det != full_rpt and U_t < p_audit:
            a_t <- full_rpt, propensity <- p_audit; else a_t <- a_det, propensity <- 1.0.
       e. Update risk-excess tracker B_excess <- max(B_excess + (rho_H(defer) - eps_risk), -0.5*eps_risk)
          on defer, or max(B_excess - 0.5*eps_risk, -0.5*eps_risk) otherwise.
  6. If a_t != defer: update estimator state E.observe(state, t, a_t) and refresh post-action belief;
     if a_t == full_rpt: reset anchors (D_anc, day_anc) and update IPW-ACI s_ACI;
     if a_t in {quick_test, res_check}: apply Kalman precision-weighted anchor update.
  7. Evaluate post-action Bayes field retirement d_field,t and accumulate realized cost + decision loss (t >= 1).
  8. Update primal-dual multiplier lambda <- clip(lambda + eta_lambda * (s_FS,t - eps_risk), 0.5, lambda_max).
EndFor
```

---

## 4. Target 8-Page IEEE TTE Double-Column Paper Outline

| Page Budget | Manuscript Section | Primary Content & Frozen Figure / Table Mapping |
|---|---|---|
| **p. 1** | Title, Abstract & Section I: Introduction | Fleet battery health scheduling problem; heterogeneity of BMS vs RPT telemetry; clear summary of regime-dependent findings & 4 contributions; zero "hardware proof" overclaims. |
| **p. 2** | Section II: Related Work | EV SOH estimation, active diagnostic sensing / VOI, sequential test design (Wikner & Lesser; Prakash et al.; Kröger et al.), uncertainty calibration, WLTP pack monitoring. |
| **p. 2.5–4** | Section III: Problem Formulation & MK-RCS Methodology | **Fig. 1** (compact architecture), action ontology, exact causal exposure & 4 estimator formulations (`EC-SSM`, `kalman_drift`, `gbdt_oof_conformal`, `matern_gpr`), joint QMC crossing risk + Algorithm 1. |
| **p. 4–5** | Section IV: Datasets, Experimental Protocol & Leak-Free Controls | **Table I** (5 unpooled cohorts: 417 cells + 1 WLTP pack, separate `0.80` vs `0.85` thresholds, exclusions), inner-fold calibration & leak-free 30-seed random baseline protocol. |
| **p. 5–7** | Section V: Experimental Results & Scientific Analysis | **Table II / Fig. 4** (full 4×5 unpooled matrix + cell bootstrap CIs & Holm tests), **Fig. 3** (calibration vs OOF reliability), **Fig. 5 & 6** (Pareto frontiers & 2D cost heatmaps), **Fig. 7 & 8** (`MIT 2018-02-20`/`XJTU` diagnostics + ablations A–G), **Table III / Fig. 9** (CORA WLTP 1-pack case study & regime stress tests + CPU SIL note). |
| **p. 7.2–7.6** | Section VI: Discussion, Operating Boundaries & Limitations | Explicit operational decision rule on when MK-RCS is warranted (sparse multi-action RPT regimes like `JU325`) vs when simpler VOI/UNC wins; honest MIT raw-download disk limitation, 1-pack WLTP scope, no embedded MCU proof. |
| **p. 7.6–8.0** | Section VII: Conclusion & Verified References | Concise verified takeaway + ~35–42 peer-reviewed IEEE/Elsevier references formatted in IEEE style (zero overlength pages). |

---

## 5. Internal-to-Publication Language Sanitization Checklist

Before submitting to IEEE TTE, perform a regex search ensuring **zero occurrences** of internal engineering terms inside the `.tex` manuscript:

- Remove all occurrences of `"A2"`, `"Gate 0"`–`"Gate 6"`, `"Gate A"`–`"Gate F"`, `"Corrective campaign"`, `"Initial manuscript"`, `"Phase 0"`–`"Phase 7"`, `"TTE Offline Strengthening"`, and repository file paths (`src_v2/...`, `outputs_v2/...`, `DATA_PROVENANCE_...`).
- Replace with formal scientific terminology: *"leak-free experimental protocol"*, *"joint path-crossing chance objective"*, *"5-fold cell-disjoint cross-validation"*, *"stress-test holdouts"*, *"retrospective single-pack branch-imbalance replay"*.

---

## 6. Reference Verification Plan (35–42 Peer-Reviewed Targets; Zero Fabricated Citations)

**Rule enforced in Phase 7:** Only dataset DOIs verified in our Phase 1/5 audits are quoted verbatim below; external journal citations (IEEE TTE, IEEE TIE, IEEE TPE, J. Power Sources, Nature Energy, Reliab. Eng. Syst. Saf.) must have exact author lists, titles, volume/page numbers, and DOIs pulled live from CrossRef/IEEE Xplore during LaTeX bibliography compilation rather than recalled from memory.

- **Verified Dataset Records Already Checked in Programme:**
  1. Stanford Fast-Charging LFP (`MIT` cohort): Severson et al., *Nature Energy* (2019), official `data.matr.io/1` repository (`2017-05-12`, `2018-02-20`, `2018-04-03`, `2018-04-12`).
  2. Stanford Long-Term Calendar Aging (`JU325`): Chueh, Onori et al., `doi:10.17605/OSF.IO/JU325`.
  3. NASA PCoE Prognostics Battery Dataset (`NASA_PCOE`): Saha & Goebel, NASA Ames Prognostics Center of Excellence.
  4. XJTU Li-ion Battery Aging Dataset (`XJTU_NCM`, `doi:10.5281/zenodo.10963339`): Wang et al. (*Nature Communications* / Zenodo repository).
  5. CALCE Battery Research Group (`CALCE_LCO`, `CS2`/`CX2`): Pecht et al., University of Maryland CALCE.
  6. External 36-Cell WLTP Pack Dataset (`doi:10.34810/DATA2395`): CORA Research Data Repository / *Scientific Data*.
- **Mandatory Competing / Methodological Literature Categories to Verify & Cite (~35–42 total entries):**
  - *EV battery SOH & degradation monitoring (6–8 refs)* — IEEE TTE, IEEE TIE, Energy Storage Materials.
  - *Condition-based RPT & sequential battery testing (5–6 refs)* — specifically verify exact bibliographic details for Wikner & Lesser (2024, J. Power Sources / capacity-change RPT scheduling), Prakash et al. (2026, sequential cost-aware Bayesian experimental design), Kröger et al. (42-cell dynamic experimental design), plus related RPT reduction studies.
  - *BMS pack imbalance, WLTP driving cycles, & multi-cell diagnostics (6–8 refs)* — IEEE TTE / IEEE TPE pack balancing & weakest-cell papers.
  - *EIS & fast impedance/resistance diagnostics vs full RPT cost (5–6 refs)*.
  - *Active sensing, VOI, POMDP/Primal-Dual risk-constrained scheduling & CVaR (6–7 refs)*.
  - *Adaptive conformal inference (ACI), IPW selection-bias debiasing, and calibrated uncertainty in reliability engineering (5–6 refs)* — Gibbs & Candès (ACI), Vovk / conformal prediction, proper scoring / calibration.

---

## 7. Single-Command Reproduction Reference

```powershell
# Reproduce all frozen tables and rebuild FROZEN_PUBLICATION_MANIFEST.json (CPU-only):
python -m src_v2.tte_experiments.run_all_tte_phases --phases 1 2 3 4 5 6 --workers 8 --check-mit-remote

# Dry-run verification or manifest re-freeze only:
python -m src_v2.tte_experiments.run_all_tte_phases --dry-run --rebuild-manifest

# Full verification test suites:
python -m unittest discover -s tests_v2
python -m unittest tests.test_measurement_semantics_gate12_raw
```
