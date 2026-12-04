# EC-SSM Proposed Mathematical Formulation (Stage 2 — Frozen Before Experiments)

**Model:** Event-Conditioned Latent-Health State-Space Estimator (`EC-SSM`)  
**Code Implementation:** [`src_v2/models/`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/models/) (`state_dynamics.py`, `observation_bank.py`, `ekf.py`, `rts_smoother.py`, `innovation_gate.py`, `intermittent_anchor_em.py`, `diagnostic_scheduler.py`, `ec_ssm.py`)

---

## 1. Separation of Latent Health from Observation Protocol

Let $k = 1, \dots, T_i$ index strictly chronological discharge/check-up events for physical cell $i$, generated after verified Stage 1 Gate A–E raw segmentation under unified ontology $\mathcal{E} = \{0, 1, 2, 3, 4, 5, 6, 7, 99\}$.

Instead of equating partial operational discharged Ampere-hours to full capacity or regressing against offline-interpolated pseudo-labels, EC-SSM maintains a compact 3-dimensional latent health state at event $k$:
$$
\mathbf{x}_k = \begin{bmatrix} q_k \\ r_k \\ \eta_k \end{bmatrix} \in \mathbb{R}^3
$$
where:
- $q_k > 0$: latent baseline canonical reference capacity ($\mathrm{Ah}$) referenced to canonical protocol $P_0$ (for XJTU: $1.0\,\mathrm{C}$ discharge to $2.5\,\mathrm{V}$; for CALCE CS2/CX2: $0.5\,\mathrm{C}$ discharge to $2.7\,\mathrm{V}$).
- $r_k \in \mathbb{R}$: unconstrained log-fade latent rate such that irreversible capacity fade per $\mathrm{Ah}$ throughput is strictly positive $\phi_{\text{fade}}(r_k) = \operatorname{softplus}(r_k) = \ln(1 + e^{r_k}) > 0$.
- $\eta_k \in \mathbb{R}$: transient reversible relaxation / polarization capacity offset ($\mathrm{Ah}$), induced by rest recovery $\Delta \tau_k$ and dissipated over discharged throughput $\Delta A_k$.

---

## 2. State Dynamics & Resolved Convention A vs Convention B

Between event $k-1$ and event $k$, let causal elapsed increments be $\Delta A_k = \max(\text{delta\_ah}_k, 0) \ge 0$ (discharged $\mathrm{Ah}$), $\Delta \tau_k = \max(\text{delta\_rest\_hr}_k, 0) \ge 0$ ($\mathrm{hr}$), and cumulative calendar time $\tau_k \ge \tau_{k-1} \ge 0$.

1. **Relaxation Evolution (`include_eta`):**
   $$
   \gamma_k = \exp\!\left(-\frac{\Delta A_k}{\ell_{\text{rec}}}\right), \qquad
   \eta_{k|k-1} = \gamma_k \eta_{k-1} + \alpha_{\text{rec}}\left(1 - e^{-\Delta \tau_k / \tau_{\text{rec}}}\right) + w_{\eta,k}
   $$
2. **Fade Rate Evolution:**
   $$
   r_{k|k-1} = r_{k-1} + \left(\beta_{r,C^2} C_{k}^2 + \beta_{r,T} \Delta T_k\right) \Delta A_k + w_{r,k}
   $$
3. **Time-Partition-Invariant Calendar Aging (`include_calendar_sqrt_tau`):**
   Resolved Stage 0 defect ($\sqrt{\Delta \tau}$ is non-additive across arbitrary sub-segment splits): exact telescoping difference
   $$
   \Delta(\sqrt{\tau})_k = \max\!\left(\sqrt{\tau_k} - \sqrt{\tau_{k-1}},\, 0\right)
   $$
4. **Convention B (Default, Covariance-Consistent) vs Convention A (`G W G^T` Pushforward):**
   - **Convention B (Primary Default):** $q_k$ represents irreversible baseline capacity and $\eta_k$ enters linearly at observation time:
     $$
     q_{k|k-1} = q_{k-1} - \operatorname{softplus}(r_{k-1})\,\Delta A_k - \lambda_{\text{cal}}\,\Delta(\sqrt{\tau})_k + w_{q,k}, \qquad y_{\text{diag0},k} = q_k + \eta_k + \varepsilon_{0,k}
     $$
     with diagonal SPD process covariance $\mathbf{W}_k = \operatorname{diag}(v_q, v_r, v_\eta)$.
   - **Convention A (Comparator):** $q_k$ represents total deliverable capacity ($q_{k|k-1} = q_{k-1} - \text{irrev}_k + (\eta_{k|k-1} - \eta_{k-1}) + w_{q,k}$) so $y_{\text{diag0},k} = q_k + \varepsilon_{0,k}$, requiring exact pushforward noise covariance $\mathbf{W}_k = \mathbf{G}\mathbf{W}_{\text{base}}\mathbf{G}^\top$ where $w_{\eta,k}$ correlates $q_k$ and $\eta_k$. Both conventions are implemented and tested identically in [`state_dynamics.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/models/state_dynamics.py).
   - **Zero-Increment SPD Floor (`delta_ah=0, delta_rest_hr=0`):** $\operatorname{Var}(w_{\eta,k}) = \frac{1}{2}\sigma_\eta^2 \max\!\bigl((1-\gamma_k^2) + (1-e^{-2\Delta\tau_k/\tau_{\text{rec}}}),\, 10^{-4}\bigr) + \epsilon_{\text{min}}$ with $\epsilon_{\text{min}} = 10^{-10}$, guaranteeing $\lambda_{\min}(\mathbf{W}_k) > 0$.

---

## 3. Event-Conditioned Observation Bank $h_{e}(\mathbf{x}_k, \mathbf{u}_k)$

Let $q_{\text{eff},k} = q_k + \mathbf{1}_{\{\text{Conv B} \wedge \text{has\_eta\_obs}\}}\,\eta_k$. Each event code $e_k$ invokes a distinct forward observation model ([`observation_bank.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/models/observation_bank.py)):

1. **Canonical Diagnostic Anchor ($e_k = 0$):**
   $$
   y_k = q_{\text{eff},k} + \varepsilon_{0,k}, \qquad R_{0,k} = \sigma_{\text{diag0}}^2
   $$
2. **Non-Canonical Diagnostic Check-up ($e_k = 1$, Rate/Cutoff Bridge):**
   Parameterized via scale-invariant rate deviation $\Delta C_k = C_k - C_{\text{ref}}$ (default $C_{\text{ref}} = 1.0\,\mathrm{C}$ for XJTU):
   $$
   \hat{y}_k = \bigl(1 + \mathbf{1}_{\text{bilinear}}(\phi_{c1}\Delta C_k + \phi_{t1}\Delta T_k)\bigr)\,q_{\text{eff},k} + b_{c1}\Delta C_k + b_{t1}\Delta T_k, \qquad R_{1,k} = \sigma_{\text{diag0}}^2 + \sigma_{\text{cal1}}^2 (\Delta C_k)^2
   $$
   Default sets `allow_bilinear_e1 = False` (offset-only $b_{c1}\Delta C_k$) to eliminate slope-intercept collinearity over narrow relative capacity intervals $q_{\text{eff}} / Q_{\text{nom}} \in [0.8, 1.0]$.
3. **Operational Discharge Events ($e_k \in \{2, 3, 4\}$):**
   For partial-voltage ($e=2$), partial-duration ($e=3$), and dynamic random-walk ($e=4$) segments using standardized causal covariates $(c_{\text{norm},k}, \Delta v_{\text{norm},k})$ standardized strictly on training cells:
   $$
   g_{e}(\mathbf{u}_k) = \phi_{0,e} + \phi_{c,e}\,c_{\text{norm},k} + \phi_{v,e}\,\Delta v_{\text{norm},k}, \qquad
   b_{e}(\mathbf{u}_k) = b_{0,e} + b_{c,e}\,c_{\text{norm},k} + b_{v,e}\,\Delta v_{\text{norm},k}
   $$
   $$
   \hat{y}_k = g_e(\mathbf{u}_k)\,q_{\text{eff},k} + b_e(\mathbf{u}_k), \qquad
   \log R_e(\mathbf{u}_k) = \operatorname{clip}\!\left(g_{0,e} + g_{c,e} C_k + \frac{g_{\Delta v,e}}{\max(\Delta V_k, 0.05)} + g_{I,\text{std},e}\,\sigma_{I,k},\, [-12, 2]\right)
   $$
4. **Non-Observation / Quarantined Events ($e_k \in \{5, 6, 7, 99\}$):** Charge CC/CV, rest, and flagged voltage/counter anomalies advance dynamics ($k-1 \to k$) with **zero measurement update** (`has_obs = False`).

---

## 4. Causal Filtering, Innovation Gating & Training-Only EM

- **Strictly Causal Inference (`filter_sequence_causal`):** Uses analytic Jacobian $\mathbf{F}_k$ and Joseph-form symmetric covariance update:
  $$
  \mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}_k\mathbf{H}_k)\mathbf{P}_{k|k-1}(\mathbf{I} - \mathbf{K}_k\mathbf{H}_k)^\top + \mathbf{K}_k R_{\text{eff},k}\mathbf{K}_k^\top
  $$
  where soft Huber innovation gating scales $R_{\text{eff},k} = R_{e,k} \cdot \max\!\bigl(1, (\|\nu_k / \sqrt{S_k}\| / k_H)^2\bigr)$ ($k_H = 2.5$) for operational/bridged events ($e_k \neq 0$).
- **Zero Anchor-Score Leakage:** When scoring diagnostic target $q_{\text{true},k}$ at diagnostic step $k \in \{0, 1\}$, accuracy and NLL are ALWAYS evaluated on the **prior prediction $\hat{\mathbf{x}}_{k|k-1}$ (`before_anchor`)** BEFORE updating the filter with $y_k$. Under **Regime A (zero-shot)**, held-out diagnostic updates are disabled completely (`allow_diagnostic_updates=False`); under **Regime B (causal online anchoring)**, verified past anchors up to $k-1$ inform future predictions $k, k+1, \dots$.
- **Intermittent-Anchor EM + Whole-Cell Bootstrap (`fit_ec_ssm_em`, `ECSSMEstimator`):** On **training cells only**, E-step runs forward EKF + RTS lag-1 smoother ([`rts_smoother.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/models/rts_smoother.py)); M-step updates $\sigma_{\text{diag0}}$, rate bridge $b_{c1}$ (strictly gated on cells possessing both $e=0$ and $e=1$), errors-in-variables operational bank weights via exact moment $\mathbb{E}[\mathbf{m}\mathbf{m}^\top] = \hat{\mathbf{m}}\hat{\mathbf{m}}^\top + v_{\text{eff}}\mathbf{b}\mathbf{b}^\top$, L-BFGS-B log-variance heteroscedastic weights, and process noise $\sigma_q, \sigma_r, \sigma_\eta$. Total active scalar parameters across 1 operational mode: **$\le 20$** (even across all 3 operational modes `{2,3,4}`: **$40 \le 45$**).
- **Epistemic Uncertainty:** Re-fitting $B$ whole-cell bootstrap resamples over training cells decomposes predictive variance into filtering/observation variance plus epistemic parameter variance $\operatorname{Var}_{\text{ep},k} + \bar{P}_{k}$.

---

## 5. Local Scalar Riccati Contraction Bound (Active Scheduling Proxy)

Around slow fade rate ($\sigma_r \approx 0$), treating $p_m = \operatorname{Var}(q_m \mid \mathbf{y}_{1:m}^{\text{op}})$ under local constant operational Fisher information $I_{\text{op}} = \phi_{\text{eff}}^2 / R_{\text{op}} > 0$ yields the 1D Riccati recursion:
$$
p_m = \frac{p_{m-1} + w}{1 + I_{\text{op}}(p_{m-1} + w)}, \qquad p_0 > 0,\, w > 0.
$$
Its exact rationalized stationary fixed point (eliminating subtractive cancellation for large $I_{\text{op}}$, [`diagnostic_scheduler.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/models/diagnostic_scheduler.py)) is:
$$
p_\infty = \frac{2w / I_{\text{op}}}{\sqrt{w^2 + 4w / I_{\text{op}}} + w}.
$$
**Explicit Boundary:** Whenever $z_\alpha \sqrt{p_\infty} \le \delta_{\text{risk}}$, the scalar bound predicts $m^* = \infty$ (unbounded operational sufficiency unless rare anomalies, drift, or a maximum calendar/cycle guard intervenes); hence deployed scheduling combines $z_\alpha \sigma_k > \delta_{\text{risk}}$ with explicit cooldown and maximum spacing guards.
