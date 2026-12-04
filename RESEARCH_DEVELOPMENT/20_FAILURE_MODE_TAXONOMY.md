# Verified Error & Failure Mode Taxonomy

1. **`FM1_RATE_UNBRIDGED_OFFSET`:** Persistent additive bias on non-canonical `e=1` anchors (`0.5C` vs `1.0C`) when training lacks same-cell multi-rate overlap (e.g., training Batch-6 alone without Batch-3). Detected via `rate_bridge_identifiable=False`.
2. **`FM2_ZEROSHOT_LOT_SHIFT`:** Constant initial offset under Regime A (`allow_diagnostic_updates=False`) caused by cell-to-cell nominal beginning-of-life manufacturing spread ($\sim \pm 0.04\,\mathrm{Ah}$) before any diagnostic anchor is observed.
3. **`FM3_LOW_FISHER_OPERATIONAL`:** Operational segments with minimal capacity sensitivity (e.g., short fixed-$\Delta t$ pulses at flat OCV plateau where $\Delta V$ change is noise-dominated) yielding low $I_{\text{op}} = \phi^2 / R_e$, making operational filtering nearly neutral (`EC-SSM ~ A1_no_op_update`).
4. **`FM4_EARLY_KNEE_ACCELERATION`:** Sudden late-life non-linear capacity knee where local $\operatorname{softplus}(r_k)$ lags abrupt fade-rate acceleration until updated by subsequent anchors or operational contraction.
5. **`FM5_RELAXATION_TRANSIENT_SPIKE`:** Immediate post-rest high-capacity jump ($\eta_k > 0$) following extended calendar rest pauses, causing positive residual outliers if $\eta_k$ state is disabled (`A2_no_eta`).
6. **`FM6_CROSS_CHEMISTRY_SCALE_SHIFT`:** Direct Ampere-hour parameterization fails when transferring across different cell designs (`XJTU 2.0 Ah NCM` vs `CALCE 1.10/1.35 Ah LCO`) unless recast onto dimensionless normalized capacity ($q_k / Q_{\text{nom}}$).
