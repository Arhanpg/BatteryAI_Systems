# Stage 5 Active Scheduling (`R5`) & Stress-Test Robustness Matrix

## R5 Active Diagnostic Check-Up Scheduling Pareto
| policy | delta_risk_ah | mean_triggers_per_cell | baseline_anchors_per_cell | checkup_savings_pct | mean_p95_abs_err_ah |
| --- | --- | --- | --- | --- | --- |
| ec_ssm_active_trigger | 0.0150 | 107.7917 | 107.7917 | 0.0000 | 0.0290 |
| matched_uniform | 0.0150 | 107.7917 | 107.7917 | 0.0000 | 0.0290 |
| matched_random | 0.0150 | 107.7917 | 107.7917 | 0.0000 | 0.0297 |
| ec_ssm_active_trigger | 0.0250 | 96.3750 | 107.7917 | 10.5914 | 0.0291 |
| matched_uniform | 0.0250 | 96.3750 | 107.7917 | 10.5914 | 0.0292 |
| matched_random | 0.0250 | 96.3750 | 107.7917 | 10.5914 | 0.0296 |
| ec_ssm_active_trigger | 0.0350 | 51.8750 | 107.7917 | 51.8748 | 0.0329 |
| matched_uniform | 0.0350 | 51.8750 | 107.7917 | 51.8748 | 0.0360 |
| matched_random | 0.0350 | 51.8750 | 107.7917 | 51.8748 | 0.0404 |
| ec_ssm_active_trigger | 0.0500 | 26.1667 | 107.7917 | 75.7248 | 0.0463 |
| matched_uniform | 0.0500 | 26.1667 | 107.7917 | 75.7248 | 0.0502 |
| matched_random | 0.0500 | 26.1667 | 107.7917 | 75.7248 | 0.0767 |
| ec_ssm_active_trigger | 0.0800 | 12.0000 | 107.7917 | 88.8674 | 0.0900 |
| matched_uniform | 0.0800 | 12.0000 | 107.7917 | 88.8674 | 0.1072 |
| matched_random | 0.0800 | 12.0000 | 107.7917 | 88.8674 | 0.2160 |

## Physical Stress-Test Matrix (`S0..S5` on XJTU B4–B6 Regime B)
| stress_id | n_cells | cell_mean_mae_ah | cell_mean_nll | pooled_cov95 |
| --- | --- | --- | --- | --- |
| S0_clean | 24.0000 | 0.0114 | -2.8120 | 0.9880 |
| S1_current_bias_5pct | 24.0000 | 0.0149 | -1.9393 | 0.9385 |
| S2_voltage_noise_spikes | 24.0000 | 0.0125 | -2.6883 | 0.9787 |
| S3_missing_op_burst | 24.0000 | 0.0112 | -2.8117 | 0.9880 |
| S4_wrong_init_prior | 24.0000 | 0.0124 | -2.8369 | 0.9903 |
| S5_unseen_rate_shift | 24.0000 | 0.0138 | -2.6334 | 0.9621 |
