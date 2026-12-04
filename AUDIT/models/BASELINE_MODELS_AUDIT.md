# Model Audit: Linear & Tabular Baselines (`Ridge`, `PCR`)

**Implementations Audited:**
1. [`phase2/models.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase2/models.py), [`phase2/train.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase2/train.py) (`static_train`, lines 51–65)
2. [`research/run_feature_baselines.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/research/run_feature_baselines.py) (75 lines)

---

## 1. Architecture & Preprocessing

* **`Ridge`:** Custom NumPy $\ell_2$-regularized linear regression (`phase2/train.py:26-30::NumpyRidge`, used by both `phase2` and `research/run_feature_baselines.py`). Zero hidden states, zero voltage-curve encoder. Uses the 40 scaled tabular features (with training-median imputation + train 10th–90th percentile robust scaling).
* **`PCR` (Principal Component Regression):** Custom SVD-based PCA (`phase2/train.py:32-36::NumpyPCR`) -> `NumpyRidge(alpha=alpha)`.
* **Hyperparameter Grid (`run_feature_baselines.py`):** Exhaustive grid over `alpha in {0.1, 1.0, 10.0}` and `components in {8, 16, 24, 32}`, selected strictly on validation SOH RMSE. (Note: Phase 2 `static_train` fixed `--ridge-alpha=2.0` and `--pca-components=24` without validation tuning.)

## 2. Temporal Alignment Bug in Phase 2 vs Fixed Research Baselines

* **`VERIFIED_DEFECT` (HIGH) in Phase 2 (`phase2/train.py:51–65`):** Phase 2's `ridge` and `pcr` use `make_static()`, which regresses cycle $t$ `soh` on **cycle $t$ contemporaneous features**, AND evaluates over all `22,045` mixed test rows (`34` cells) vs sequence models' `21,017` (`32` cells, `lookback=32`).
* **Fixed in Research Suite (`research/run_feature_baselines.py:26`):** Extracts `store[i][0][-1]` (the `[t-1]` engineered feature vector from the `lookback=32` `SequenceStore`) so tabular baselines predict cycle $t$ from cycle $t-1$ on the exact same sequence cell/row counts (`24,635` CALCE / `87,924` MIT / `19,290` XJTU in LODO).

## 3. Observed Performance Summary (`table_04_baseline_comparison.csv` & `REPORTED_VS_RECALCULATED_METRICS.csv`)

| Regime | Model | Best Val Params | Test Rows / Cells | Test SOH MAE | Test SOH RMSE | Test SOH $R^2$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `phase2/mixed` (same-cycle) | `pcr` | `k=24, alpha=2.0` | `22,045 / 34` | `0.03561` | `0.05172` | `+0.8157` |
| `phase2/mixed` (same-cycle) | `ridge` | `alpha=2.0` | `22,045 / 34` | `0.03705` | `0.05184` | `+0.8148` |
| `research/lodo_CALCE` (`t-1`) | `ridge` | `alpha=0.1` | `24,635 / 15` | **`0.19353`** | `0.26835` | **`+0.1225`** |
| `research/lodo_CALCE` (`t-1`) | `pcr` | `k=24, alpha=0.1` | `24,635 / 15` | `0.20918` | `0.26989` | **`+0.1124`** |
| `research/lodo_MIT` (`t-1`) | `ridge` | `alpha=0.1` | `87,924 / 108` | `0.88474` | `0.89919` | `-392.199` |
| `research/lodo_MIT` (`t-1`) | `pcr` | `k=16, alpha=10` | `87,924 / 108` | `0.24271` | `0.27707` | `-36.332` |
| `research/lodo_XJTU` (`t-1`) | `ridge` | `alpha=10` | `19,290 / 49` | `0.20442` | `0.24856` | `-1.716` |
| `research/lodo_XJTU` (`t-1`) | `pcr` | `k=24, alpha=10` | `19,290 / 49` | `0.16189` | `0.20440` | `-0.837` |

**Key Audit Observation:** On `lodo_CALCE`, linear `ridge` (`0.1935` MAE, $R^2 = +0.122$) actually outperforms every Phase 3 deep sequence model (`0.263–0.427` MAE, all negative $R^2$), whereas linear models catastrophically fail to extrapolate MIT LFP trajectories (`Ridge` `0.885` MAE, $R^2 = -392.2$). Note also that non-linear tree/kernel tabular baselines (`LightGBM`, `XGBoost`, `RandomForest`, `MLP`) were **never tested** (`MISSING_EVIDENCE`).
