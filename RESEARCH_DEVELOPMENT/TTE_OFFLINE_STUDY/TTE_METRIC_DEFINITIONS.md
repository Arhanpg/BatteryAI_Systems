# Preregistered Metric Definitions & Statistical Protocol

**Protocol ID:** `TTE_OFFLINE_STRENGTHENING_V1_2026_12_08`  
**Primary Sampling Unit:** Physical battery cell (`physical_cell_id`), NOT individual decision epochs (epochs within a cell are temporally correlated).

---

## 1. Estimator Evaluation Metrics (Reported Separately from Downstream Scheduling Cost)
For each `(cohort, fold, estimator, cell_id)` across eligible post-$t_0$ steps ($t \ge 1$) before action observation:
- **SOH MAE:** $\frac{1}{T-1}\sum_{t=1}^{T-1} |h_t - \hat{h}_t|$.
- **SOH RMSE:** $\sqrt{\frac{1}{T-1}\sum_{t=1}^{T-1} (h_t - \hat{h}_t)^2}$.
- **SOH Bias:** $\frac{1}{T-1}\sum_{t=1}^{T-1} (\hat{h}_t - h_t)$.
- **$R^2$ (Within-Cell & Fold-Pooled):** $1 - \frac{\sum (h_t - \hat{h}_t)^2}{\sum (h_t - \bar{h})^2}$, reported where SOH variance across evaluation steps is well-defined.
- **90% & 95% Interval Coverage:** Empirical fraction of steps satisfying $|h_t - \hat{h}_t| \le z_{\alpha/2}\sigma_{\mathrm{eff},t}$ with $z_{0.05}=1.64485$ (`90%`) and $z_{0.025}=1.95996$ (`95%`), plus IPW-debiased observed coverage on audited/RPT points in Phase 4.
- **Mean Interval Width (95%):** $\frac{1}{T-1}\sum_{t=1}^{T-1} 2 \cdot 1.95996 \cdot \sigma_{\mathrm{eff},t}$.
- **Threshold-Crossing Risk Calibration & Brier Score (Phase 4):** Comparing predicted crossing risk $\rho_t^{\mathrm{joint}}(H)$ against observed trajectory indicator $Y_{t,H} = \mathbb{I}(\min_{k=1..H, t+k < T} h_{t+k} \le h_{\mathrm{crit}})$ across valid horizons:
  $$\mathrm{Brier} = \frac{1}{|S|}\sum_{t \in S} (\rho_t^{\mathrm{joint}}(H) - Y_{t,H})^2$$
  plus binned reliability calibration curves (ECE / predicted vs empirical rate).

---

## 2. Diagnostic Scheduling Policy Metrics
Let $N_{\mathrm{op}} = T - 1$ be the number of scheduling decision opportunities per cell ($t=1 \dots T-1$; $t=0$ initializes the baseline anchor):
- **Action Rates:**
  - `full_rpt_rate` = $n_{\mathrm{full\_rpt}} / N_{\mathrm{op}}$
  - `quick_test_rate` = $n_{\mathrm{quick\_test}} / N_{\mathrm{op}}$ (`0.0` where no independent quick test exists)
  - `res_check_rate` = $n_{\mathrm{res\_check}} / N_{\mathrm{op}}$ (`0.0` outside `JU325_JOULE_RPT`)
  - `defer_rate` = $n_{\mathrm{defer}} / N_{\mathrm{op}}$
- **Accumulated Diagnostic Effort (`diagnostic_effort_hours` / bay hours per cell):**
  $$E_{\mathrm{cell}} = 3.5\, n_{\mathrm{full\_rpt}} + 0.25\, n_{\mathrm{quick\_test}} + 0.05\, n_{\mathrm{res\_check}}$$
- **False-Safe Rate (`false_safe_rate`):** Fraction of decision opportunities where true health violates threshold ($h_t \le h_{\mathrm{crit}}$) AND the post-action controller field decision fails to flag retirement ($d_{\mathrm{field},t} = 0$).
  - **Predeclared Reference Targets (Phase 3):** Primary stringent target `< 1.0%` (`0.01`); secondary comparison `< 2.0%` (`0.02`).
- **False-Alarm Rate (`false_alarm_rate`):** Fraction of opportunities where $h_t > h_{\mathrm{crit}}$ AND $d_{\mathrm{field},t} = 1$.
- **Normalized Mean Step Test Cost:**
  $$C_{\mathrm{test}} = \frac{1}{N_{\mathrm{op}}} \left( c_{\mathrm{full}}\, n_{\mathrm{full\_rpt}} + c_{\mathrm{quick}}\, n_{\mathrm{quick\_test}} + c_{\mathrm{res}}\, n_{\mathrm{res\_check}} \right)$$
- **Normalized Mean Step Decision Loss:**
  $$L_{\mathrm{dec}} = \frac{1}{N_{\mathrm{op}}} \left( c_{\mathrm{FS}}\, n_{\mathrm{false\_safe}} + c_{\mathrm{FA}}\, n_{\mathrm{false\_alarm}} \right)$$
- **Mean Normalized Combined Cost (`decision_cost` / `mean_step_combined_cost`):**
  $$C_{\mathrm{comb}} = C_{\mathrm{test}} + L_{\mathrm{dec}}$$

> **Cost Scenario Disclaimer:** Configured penalties ($c_{\mathrm{FS}}=12.0$, $c_{\mathrm{FA}}=2.0$, $c_{\mathrm{full}}=0.35$, $c_{\mathrm{quick}}=0.08$, $c_{\mathrm{res}}=0.03$) and durations (`3.5h`, `0.25h`, `0.05h`) are **dimensionless relative scenario assumptions** for risk-versus-effort optimization. They are **not** measured currency prices, service-centre tariffs, or commercial battery warranty charges.

---

## 3. Cell-Level Statistical Inference
1. All primary metrics are first reduced to **one row per `(cohort, fold, cell_id, estimator, policy)`**.
2. Summary means and **95% confidence intervals** use **$\ge 3{,}000$ paired bootstrap resamples over battery cells** (`physical_cell_id`).
3. Pairwise comparisons (`MK-RCS` vs each comparator per cohort & estimator) use **paired Wilcoxon signed-rank tests across cell-level outcomes**, corrected per `(cohort, estimator)` family via **Holm–Bonferroni step-down adjustment**.
4. **No pooled cross-cohort p-values:** `JU325`, `MIT`, `NASA`, `XJTU` ($h_{\mathrm{crit}}=0.85$), and `CALCE` ($N=18$) are NEVER pooled into a single aggregate $p$-value or composite cost score.
