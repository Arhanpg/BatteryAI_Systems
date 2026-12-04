# Physical Stress-Test Matrix (Stage 5)

To evaluate robustness beyond clean benchmark folds, held-out XJTU B4–B6 cells (`Regime B`) are evaluated under five physically grounded perturbations (`seed=42`, evaluated strictly via `predicted_before_anchor=True`):

| Stress ID | Physical Corruption Mode | Magnitude / Parameter | Target Failure Mechanism Tested |
| :---: | :--- | :--- | :--- |
| **`S1_current_sensor_bias`** | Systematic current transducer offset $+5\%$ on operational segments | $I_{\text{op}} \mapsto 1.05 I_{\text{op}}$, $Q_{\text{partial}} \mapsto 1.05 Q_{\text{partial}}$ | Huber innovation gating vs un-gated drift |
| **`S2_voltage_noise_spike`** | Heavy-tailed $3\sigma$ Gaussian + occasional $5\%$ transient $V$ spikes on operational windows | $10\%$ events perturbed $\pm 0.25\,\mathrm{V}$ | Soft Huber vs hard $\chi^2$ rejection stability |
| **`S3_missing_op_burst`** | Contiguous dropout blocking 40% of operational updates mid-life | Mask operational events `[0.3T .. 0.7T]` | Graceful fallback to open-loop dynamics + expanded uncertainty $\sigma_k$ |
| **`S4_wrong_initial_prior`** | Initial capacity prior miscalibrated by $-0.15\,\mathrm{Ah}$ (`~7.5% SOH`) | $q_{\text{init,prior}} \leftarrow q_{\text{init,prior}} - 0.15$ | Online recovery speed under early operational/diagnostic anchoring |
| **`S5_rate_shift_unseen`** | Unseen extreme C-rate perturbation on non-canonical anchors ($+1.5\,\mathrm{C}$) | $\Delta C$ stress shift in observation covariates | Extrapolation sensitivity vs bounded clipping |
