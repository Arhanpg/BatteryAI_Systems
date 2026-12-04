# Open Scientific Questions (Categorized by Research Domain)

## A. Electrochemistry & Data Semantics
1. What are the true cell-chemistry, nominal-capacity, cutoff-voltage, and test-recipe mappings across all 48 unparsed CALCE ZIPs (`Capacity`, `Impedance`, `PLN`, `SOC`, `SP1`–`SP3`) and all 16 `A123` characterization archives?
2. Why did `MIT Standford/` replace `archive.zip` (Severson LFP) with OSF Onori-Lab archives (`8jnr5`, `ju325`, `COBRAPRO`, `ML_SOC_Estimation`), and do any cells overlap?
3. On XJTU Batch-6 (`Sim_satellite_battery-1..8`), should reference `~2.0 Ah` full-discharge cycles (every 6th cycle) serve as the true SOH capacity curve while shallow orbital cycles serve as operational stress features?
4. On CALCE `CS2_5, CS2_6, CS2_24, CS2_25`, are the ~0.22–0.27 Ah cycles deliberate partial-SOC / narrow-voltage-window cycling? If so, why were they included directly in nominal-capacity SOH regression alongside full 0–100% DoD CS2 cells (`CS2_33..38`)?

## B. Cross-Domain Transfer & Modeling
5. After fixing Phase 1 unit bugs (MIT minutes -> seconds, `Qdlin` vs cumulative `Qd` vs `V`), removing binary source indicators, and harmonizing SOH labels, does neural cross-lab LODO actually beat well-regularized tree/linear models?
6. Does `CurveCycleEncoder` + `CrossDomainRNN` materially improve accuracy over tabular-only `LSTM`/`GRU` when temporal leakage (`t-1` -> `t`), unit bugs, and curve misalignment are corrected?
7. Does DANN (`domain_weight=0.03`) provide measurable transfer improvement over `domain_weight=0.0`?
8. Under within-lab leave-one-batch-out or leave-one-temperature-out (e.g., MIT `2017-05-12` -> `2018-04-12`, XJTU Batch-1..3 -> Batch-4/5, CALCE `CS2` -> `CX2`), how well does `CrossDomainRNN` generalize across protocol shifts of identical chemistry?

## C. Uncertainty, Partial Telemetry & Deployment
9. Why does cell-grouped max-residual conformal produce `0.40–0.48` SOH intervals (too wide to be actionable), and can cluster-randomized / weighted / adaptive conformal inference achieve `~90–95%` empirical coverage at `< 0.05` SOH width?
10. When `voltage_prefix_features()` uses exact Phase 1 formulas (base-2 log, `32` bins, sample skewness, curve-consistent `dQ/dV`), does `partial_robust_lstm` become monotonic across fractions (`1.0 < 0.75 < 0.50 < 0.25`) and generalize better in LODO?
11. What is the true end-to-end latency and static INT8 / TFLite-Micro / CMSIS-NN feasibility when running MC dropout + scalers + feature extraction + corrected CNN MACs on a real microcontroller or automotive NPU?
