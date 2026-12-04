# Stage 6 Ablation Study & Negative Controls (R1 XJTU B4–B6, Regime B)

## Ablations A1–A7 & Negative Control N1
| model_name | n_cells | cell_mean_mae_ah | cell_mean_nll | cell_mean_crps_ah | pooled_cov95 |
| --- | --- | --- | --- | --- | --- |
| ec_ssm | 24.0000 | 0.0124 | -2.6792 | 0.0095 | 0.9544 |
| ec_ssm_no_op | 24.0000 | 0.0110 | -2.7934 | 0.0088 | 0.9857 |
| ec_ssm_no_eta | 24.0000 | 0.0125 | -2.6619 | 0.0096 | 0.9470 |
| ec_ssm_homoscedastic | 24.0000 | 0.0122 | -2.6979 | 0.0094 | 0.9586 |
| ec_ssm_bilinear_bridge | 24.0000 | 0.0124 | -2.6792 | 0.0095 | 0.9544 |
| ec_ssm_gate_hard_chi2 | 24.0000 | 0.0121 | -2.7075 | 0.0093 | 0.9671 |
| ec_ssm_convention_a | 24.0000 | 0.0125 | -2.6407 | 0.0097 | 0.9382 |
| ec_ssm_neural_residual | 24.0000 | 0.0164 | -2.2833 | 0.0122 | 0.8709 |
| ec_ssm_op_shuffle | 24.0000 | 0.0205 | -0.5827 | 0.0168 | 0.7487 |

## Paired Comparisons vs `ec_ssm`
| comparator | mae_diff_ec_minus_comp | p_wilcoxon_mae | p_holm_mae | nll_diff_ec_minus_comp | p_holm_nll |
| --- | --- | --- | --- | --- | --- |
| ec_ssm_no_op | 0.0014 | 0.0366 | 0.2199 | 0.1142 | 1.0000 |
| ec_ssm_no_eta | -0.0001 | 0.1074 | 0.5369 | -0.0173 | 1.0000 |
| ec_ssm_homoscedastic | 0.0002 | 0.4389 | 1.0000 | 0.0187 | 1.0000 |
| ec_ssm_bilinear_bridge | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 |
| ec_ssm_gate_hard_chi2 | 0.0003 | 0.9218 | 1.0000 | 0.0283 | 1.0000 |
| ec_ssm_convention_a | -0.0002 | 0.1688 | 0.6752 | -0.0385 | 0.5035 |
| ec_ssm_neural_residual | -0.0040 | 0.0010 | 0.0067 | -0.3959 | 0.0017 |
| ec_ssm_op_shuffle | -0.0081 | 0.0000 | 0.0000 | -2.0964 | 0.0000 |

## Additional Negative Controls N2–N4
| control_id | n_cells | cell_mean_mae_ah | cell_mean_nll | pooled_cov95 | extra_note |
| --- | --- | --- | --- | --- | --- |
| N2_cross_cell_label_shuffle | 24.0000 | 0.0574 | 6.2848 | 0.4673 | PASS_DEGRADED |
| N3_chronological_reversal | 24.0000 | 0.0217 | -2.2048 | 0.9339 | PASS_DEGRADED |
| N4_missing_bridge_b6 | 8.0000 | nan | nan | nan | rate_bridge_identifiable=False; reason=NOT_IDENTIFIABLE_NO_SAME_CELL_BRIDGE_SUPPORT |
