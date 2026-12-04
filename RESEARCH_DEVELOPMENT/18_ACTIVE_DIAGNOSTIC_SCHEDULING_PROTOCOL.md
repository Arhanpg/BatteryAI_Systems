# Active Diagnostic Check-Up Scheduling Protocol (`R5`)

1. **Decision Variable (`diagnostic_scheduler.py`):** At each operational step $k$ on a held-out cell trajectory under causal filtering, let predictive uncertainty on $q_{\text{eff},k}$ be $\sigma_k = \sqrt{\mathbf{e}^\top \mathbf{P}_{k|k-1}\mathbf{e}}$.
2. **Causal Trigger Policy:** Given tolerance risk threshold $\delta_{\text{risk}} \in [0.015, 0.08]\,\mathrm{Ah}$, confidence multiplier $z_\alpha = 1.96$, minimum cooldown $c_{\min} = 2$ events, and optional maximum check-up spacing guard $m_{\max} = 100$ events:
   $$
   \text{Trigger}_k = \mathbf{1}\!\left\{\text{since}_k \ge c_{\min} \;\wedge\; \bigl(z_\alpha \sigma_k > \delta_{\text{risk}} \;\vee\; \text{since}_k \ge m_{\max}\bigr)\right\}.
   $$
3. **Simulation Without Data Fabrication:** Evaluated on real held-out XJTU B4–B6 trajectories (`N=24`) by replaying causal filtering while selectively requesting/unmasking the next available true diagnostic check-up only when the scheduler fires (or at nearest check-up horizon), comparing:
   - **Adaptive EC-SSM Trigger:** $z_\alpha \sigma_k > \delta_{\text{risk}}$ across a sweep of $\delta_{\text{risk}}$ values.
   - **Matched-Budget Uniform Schedule:** fixed-interval periodic check-ups matched to the exact trigger count.
   - **Matched-Budget Random Schedule:** seeded random check-up selection with identical average budget.
4. **Theoretical Bound Comparison:** Compare empirical spacing against stationary scalar Riccati bound $p_\infty = (2w/I_{\text{op}}) / (\sqrt{w^2 + 4w/I_{\text{op}}} + w)$ and note explicitly when $z_\alpha \sqrt{p_\infty} \le \delta_{\text{risk}}$ ($m^* = \infty$).
