# Uncertainty Calibration & Statistical Inference Plan

1. **Uncertainty Decomposition (`EC-SSM`):**
   $$
   \sigma_{\text{total}, k}^2 = \underbrace{\bar{P}_{k|k-1}[q_{\text{eff}}]}_{\text{filtering + measurement uncertainty}} + \underbrace{\operatorname{Var}_{b=1\dots B}\!\bigl(\hat{q}_k^{(b)}\bigr)}_{\text{whole-cell bootstrap parameter uncertainty}}
   $$
2. **Cell-Level Equal Weighting:** Every metric (`MAE`, `RMSE`, `Bias`, `Gaussian NLL`, `CRPS`, `95% PICP`, `95% Interval Score`) is first averaged per `physical_cell_id` across that cell's held-out diagnostic events, then aggregated across `N` held-out physical cells so long-lived cells cannot disproportionately inflate precision.
3. **Whole-Cell Bootstrap Confidence Intervals:** Non-parametric cell-level bootstrap (`10,000` resamples, RNG seed `42`, [`src_v2/eval/bootstrap.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/eval/bootstrap.py)) computes 95% confidence intervals on cell-mean losses and paired cell-loss differences (`EC-SSM - baseline`).
4. **Confirmatory Paired Hypothesis Tests & Multiple-Comparison Control:** Two-sided paired Wilcoxon signed-rank test + exact paired sign-flip permutation test (`<= 18` exact $2^N$ signs, $>18$ $50{,}000$ MC flips) across physical cells, adjusted by **Holm-Bonferroni** step-down FWER control across comparators (`src_v2/eval/hypothesis_tests.py`).
5. **Calibration Diagnostics:** Empirical `95% PICP` (target $0.95$), mean interval width `Width95 (Ah)`, proper Interval Score (`IS95`), and 10-bin Probability Integral Transform (`PIT`) Uniform ECE.
