# Stage 0 — V1 Preservation, EC-SSM/Kalman Equivalence Proof & Reproducibility Audit

**Branch:** `research/tte-v2-regime-aware` (branched from preserved permanent v1 baseline `v1-tte-offline-baseline` at commit `bcd98c8`)  
**Status:** **PASS**  
**Source Script:** [`src_v2/tte_experiments/stage0_equivalence_and_repro.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/tte_experiments/stage0_equivalence_and_repro.py)  
**Regression Tests:** [`tests_v2/test_tte_v2_stage0_equivalence.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/tests_v2/test_tte_v2_stage0_equivalence.py)  
**Outputs:** [`outputs_v2/tte_experiments_v2/stage_0_repro/`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_0_repro)

---

## 1. Permanent Preservation of Version 1 Baseline

- Version 1 (`Phases 0–7`, commit `bcd98c8`) is permanently preserved under Git tag `v1-tte-offline-baseline` and branch `v1-tte-offline-baseline` on `origin/Arhanpg/BatteryAI_Systems`.
- All v1 summary tables, figures, and reports in [`outputs_v2/tte_experiments/`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments) remain untouched numerically.

---

## 2. Investigation of Identical Passive `EC-SSM` and `Kalman Drift` MAEs

A review flagged identical passive open-loop `SOH MAE` values between `EC-SSM` and `Kalman Drift` across all 5 cohorts (`JU325 0.1325`, `MIT 0.0640`, `NASA 0.1254`, `XJTU 0.0748`, `CALCE 0.1086`). Inspection of [`estimators_v2.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/scheduling_v2/estimators_v2.py) and step-by-step trace export across all **417 cells** and **10 representative cells** proves this is an **exact mathematical consequence of shared open-loop initialization**, **NOT** a copy-paste bug:

1. **Identical shared exposure & median drift initialization:** Both estimators call `fit_causal_exposure_v2(train_trajs)` and compute the identical training median exposure-normalized fade rate $r_{\mathrm{med}}$:
   - `LinearKalmanDriftV2`: $x_0 = [h_{\mathrm{true},0},\; -r_{\mathrm{med}}]^\top$.
   - `CorrectedECSSMV2`: $x_0 = [h_{\mathrm{true},0},\; z_{r,0}, 0]^\top$ with $z_{r,0} = \ln(\exp(r_{\mathrm{med}}) - 1)$, whose softplus prediction $\ln(1 + \exp(z_{r,0})) \equiv r_{\mathrm{med}}$.
2. **Exact open-loop point equivalence when zero subsequent updates fire (`t >= 1`):** After the shared $t=0$ `full_rpt` observation has zero innovation, $\eta_{\mathrm{rec},t}$ stays identically $0$, so both predict $\hat{h}_{t} = \mathrm{clip}(h_{\mathrm{true},0} - r_{\mathrm{med}}(D_t - D_0), 0.20, 1.06)$ at every step $t \ge 1$.
   - Across all **417 cells** in [`ESTIMATOR_PREDICTION_METRICS.csv`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_2_estimator_policy/ESTIMATOR_PREDICTION_METRICS.csv): $\max_i |\mathrm{MAE}_{\mathrm{EC},i} - \mathrm{MAE}_{\mathrm{Kal},i}| = 3.33 \times 10^{-16}$ (IEEE-754 ULP rounding), while **95% prediction interval widths differ** ($\mathrm{median}|\Delta W_{95}| = 0.0788$, $\max|\Delta W_{95}| = 0.5965$) and **`125 / 417` cells differ in `coverage_95`** because covariance propagation ($P_t$, process noise $Q_t$, EKF softplus Jacobian, and transient recovery variance) is completely independent.
3. **Closed-loop diagnostic updates diverge cleanly in both mean & MAE:** When `quick_test` / `full_rpt` updates fire every 3/7 steps across the 10 representative trace cells ([`EC_SSM_VS_KALMAN_ACTIVE_VS_PASSIVE_SUMMARY.csv`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_0_repro/EC_SSM_VS_KALMAN_ACTIVE_VS_PASSIVE_SUMMARY.csv)), step-level means diverge up to `0.2576` (`NASA:B0056`), activating `EC-SSM` recovery state $\eta_{\mathrm{rec}}$ (`max |eta_rec| = 0.1010`) and Huber innovation gating.
4. **Duplicate `LinearKalmanDriftV2.fit()` removed:** The shadowed first `def fit(...)` block (`lines 908–926`) in [`estimators_v2.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/scheduling_v2/estimators_v2.py) was removed cleanly while retaining the active lag-(1,2) quantile `fit()` implementation intact.

| Cohort | Rep. Cell | Passive Max $|\Delta \hat{h}|$ | Passive Max $|\Delta \sigma|$ | Active Max $|\Delta \hat{h}|$ | Active EC MAE vs Kal MAE | Max $|\eta_{\mathrm{rec}}|$ |
|---|---|---:|---:|---:|---|---:|
| `JU325` | `JU325:C00243` | `0.00e+00` | `0.0621` | `0.1258` | `0.0584` vs `0.0267` | `0.0158` |
| `MIT` | `2018-02-20_0` | `0.00e+00` | `0.2126` | `0.0596` | `0.0224` vs `0.0139` | `0.0021` |
| `NASA` | `NASA:B0056` | `0.00e+00` | `0.0909` | `0.2576` | `0.0419` vs `0.0430` | `0.1010` |
| `XJTU` | `Batch-3:bat-6` | `0.00e+00` | `0.0373` | `0.0814` | `0.0334` vs `0.0210` | `0.0417` |
| `CALCE` | `CALCE:CS2_37` | `0.00e+00` | `0.0370` | `0.0973` | `0.0555` vs `0.0442` | `0.0684` |

---

## 3. Reproducibility & CI Blockers Resolved

1. **Missing `requests` dependency in CI & [`requirements.txt`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/requirements.txt):**
   - Root cause: `wltp_pack_loader.py` imports `requests`, which was absent from `requirements.txt` and `.github/workflows/ci_tests_v2.yml`.
   - Fix: Pinned `requests>=2.31,<3.0` (along with `scikit-learn`, `pyarrow`, `matplotlib`, `scipy`, `pandas`, `numpy`, `h5py`) in `requirements.txt` and added `requests` installation + import verification step to [`.github/workflows/ci_tests_v2.yml`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/.github/workflows/ci_tests_v2.yml).
2. **Manifest SHA-256 mismatch on Ubuntu Linux CI (`MANIFEST_CRLF_VS_LF_AUDIT.csv`):**
   - Root cause: Direct audit verified **`47` of `89` v1 manifest files (`31` CSVs)** had Windows `CRLF` (`\r\n`) on the Windows working tree when pandas `.to_csv()` ran without explicit `lineterminator="\n"`, whereas Git stored `LF` (`i/lf`) in its object database — causing Linux `ubuntu-latest` CI checkouts (`w/lf`) to produce different byte SHA-256 digests than Windows-generated hashes (`50f8f25daf16...`).
   - Fix: Enforced `lineterminator="\n"` across all `src_v2/tte_experiments/*.py` and `src_v2/pack_validation/*.py` CSV writers, enforced `text eol=lf` in [`.gitattributes`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/.gitattributes), normalized all `45` affected CSV/JSON/MD/YML files cleanly to `LF` (verified `DataFrame.equals() == True` on `FULL_4_ESTIMATOR_5_POLICY_RESULTS.csv`), and rebuilt `FROZEN_PUBLICATION_MANIFEST.json` (`90` files, `21,000,953` LF bytes) with cross-OS LF assertions in `test_tte_v2_stage0_equivalence.py`.
3. **MIT Raw-Source Provenance Boundary:** Unchanged and documented honestly: `data.matr.io/1` endpoints verified `HTTP 200` (`10.87 GB`), canonical `.mat` archive not re-downloaded onto constrained `D:` disk, so claims remain scoped strictly to deterministic Layer B→C reproduction from audited parquet artifacts.
