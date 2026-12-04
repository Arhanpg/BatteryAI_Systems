# Phase 16: Uncertainty Quantification, Calibration & OOD Detection Audit

**Primary Evidence Sources:**
- [`outputs/research/publication/final/table_07_conformal_calibration.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/research/publication/final/table_07_conformal_calibration.csv)
- [`outputs/research/reliability/grouped_conformal.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/research/reliability/grouped_conformal.json)
- [`outputs/research/publication/final/table_08_ood_detection.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/research/publication/final/table_08_ood_detection.csv)
- [`outputs/research/reliability/within_source_ood.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/research/reliability/within_source_ood.json)
- [`outputs/research/publication/final/table_09_selective_prediction.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/research/publication/final/table_09_selective_prediction.csv)

---

## 1. Conformal Prediction Calibration & Exchangeability Failures

1. **Standard Split Conformal Misses Nominal 95% Coverage (`table_07_conformal_calibration.csv` — `VERIFIED_DEFECT`, HIGH):**
   - Across all 5 Phase 4 seeds, the 95% validation conformal multiplier (`q ≈ 2.27–2.66`) yields empirical test coverage of **`87.87%, 89.18%, 89.72%, 91.07%, 88.06%`** (**mean `89.18%`**, falling **5.82 percentage points below** nominal 95%!).
   - **Root cause:** Validation (`33` cells) and test (`32` cells) are only exchangeable *at the cell level*, NOT at the cycle/sequence level! A single outlier cell in test shifts thousands of correlated sequence residuals simultaneously.
2. **Sequence-Split vs Cell-Grouped Max-Residual Conformal (`grouped_conformal.json` — `VERIFIED_FACT`):**
   - Under target **90%** coverage on mixed test (`21,017` sequences, `32` cells):
     - `sequence_split` (`q=0.01355`): Overall pointwise coverage = **`80.07%`**. Per-source: CALCE `96.88%`, XJTU `93.42%`, MIT **`72.94%`** — collapsing to **`7.12%`** on `MIT:2018-04-12...39` and **`14.72%`** on `MIT:2017-05-12...11`!
     - `cell_grouped_max_residual` (`q=0.09740`): Taking max residual per validation cell yields **`99.98%`** test coverage, at the cost of massive interval widths (**mean `0.3945` SOH**, median `0.1948` SOH — spanning nearly the entire useful battery lifetime `1.0 -> 0.6`!).
   - At target **95%** coverage: `sequence_split` gets **`86.24%`** (`13.89%` on `MIT:2018-04-12...39`), whereas `cell_grouped_max_residual` inflates width to **mean `0.4826` SOH** (`99.98%` coverage).
3. **Heteroscedastic Variance Composition (`phase3/train.py:57` vs `phase2/train.py:77`):**
   - Phase 3 & Phase 4 correctly combine epistemic MC variance and learned aleatoric variance ($\sigma = \sqrt{\mathbb{E}[\exp(\text{logvar})] + \text{Var}(\mu_{\text{MC}})}$), fixing Phase 2 `eval_deep()`'s bug that discarded aleatoric variance.

---

## 2. Out-of-Distribution (OOD) Screening Audit

1. **Cross-Lab OOD Screening (`table_08_ood_detection.csv`):**
   - Uses diagonal robust Mahalanobis distance `sqrt(mean(((x - median)/(1.4826*MAD))^2))` on the last cycle's feature vector (`ood_reference.pkl`).
   - Reported AUROC across all 5 identical deterministic seeds: CALCE `0.9978` (`TPR 95.3%`, `FPR 2.5%` at train 99th-pct threshold `1,563.5`), MIT `1.0000` (`TPR 100%`, `FPR 0%` at threshold `328.9`), **XJTU `0.8324` (`TPR = 0.0%`!! `FPR = 0.70%` at threshold `32,971.3`)**.
   - **Critical OOD Defect (`VERIFIED_DEFECT`, HIGH):** Because CALCE + MIT training rows contain massive extreme feature spikes (`dqdv_peak_height` / resistance outliers), the non-XJTU training 99th-percentile threshold balloons to **`32,971.3`**, resulting in **zero (`0.0%`) true positive detection** when XJTU arrives as the held-out source!
   - Furthermore, as noted in `table_08`, separating MIT/CALCE/XJTU primarily detects static lab protocol/mask differences (`100%` linear separability even without masks), not electrochemical anomaly or field failure.
2. **Within-Source Synthetic Corruption OOD (`within_source_ood.json` — `VERIFIED_DEFECT`, HIGH):**
   - Threshold selected at mixed validation 99th percentile = **`27,249.62`**.
   - Even when MIT/XJTU synthetic gaussian noise or sensor bias yields `AUROC = 0.9998–1.0000`, **TPR at the actual operating threshold (`27,249.62`) is `0.0000`–`0.0007` (0.00%–0.07%)**! That means the deployed validation threshold completely fails to flag synthetic noise, bias, or stuck-at faults on MIT and XJTU!
   - For **CALCE** (`gaussian_noise` AUROC `0.539`, `stuck_at_feature` AUROC `0.469`, `missing_temp` AUROC `0.500`), the detector performs **at or below random chance**.
   - Across ALL sources, `missing_temperature_proxy` achieves AUROC **`0.385–0.500`** (worse than random on MIT because MIT normalized temperature sits near 0).

---

## 3. Selective Prediction / Abstention (`table_09` & `table_15`)

* **Status (`NOT_TESTED`):** Both `outputs/research/publication/final/table_09_selective_prediction.csv` and duplicate `table_15_selective_prediction.csv` contain only:
  `NOT_MEASURED,Run run_selective_prediction.py first.`
* Consequently, risk-coverage trade-offs (whether `predictive_std` abstention actually lowers SOH error on accepted predictions) remain **unverified on disk**.
