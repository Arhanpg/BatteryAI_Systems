# Code Audit: Phase 3 (`phase3/data.py`, `phase3/models.py`, `phase3/train.py`, `phase3/foundation.py`, `run_phase3*.py`)

## 1. `phase3/data.py` (153 lines)
- **Purpose:** Prepares LODO (`prepare`) and mixed-source (`prepare_mixed`) datasets with optional availability-mask ablation (`include_availability_masks`) and CALCE label sensitivity (`label_mode` in `{"native", "relative_early"}`), plus `log1p(rul_cycles)` standardization.
- **Key Logic & Findings:**
  - `_cell_mask` (L33–41): Splits held-out source cells into `adaptation` (`~20%`) and `test` (`~80%`) deterministically by `sha256(str(cell_id))[:8] / 0xFFFFFFFF < 0.20`, with fallback to slice if empty or full. Cell-disjoint.
  - `_apply_label_mode` (L53–75): Under `relative_early`, recomputes `_soh_target = discharge_capacity_ah / median(first 10 non-NaN cycles)` per cell, then filters `_soh_target.between(0.0, 1.30)` (L75).
  - RUL handling (L99–101, L145–148): Fixes Phase 2's negative-RUL bug by requiring `frame.rul_cycles.ge(0)`. Computes `rul_mean, rul_std` of `log1p(rul_cycles)` on `train` observed-EOL rows only, and standardizes `r = (log1p(raw_rul) - rul_mean) / rul_std`.
  - `_curve_vector` & `_feature_vector`: Inherited from `phase2.data` (`MedianImputer`, `RobustScalerNumpy`, `_curve`).

## 2. `phase3/models.py` (63 lines)
- `CurveCycleEncoder` (L23–35): `Conv1d(1->32, k=5, pad=2) -> GELU -> MaxPool1d(2) -> Conv1d(32->64, k=5, pad=2) -> GELU -> AdaptiveAvgPool1d(1) -> Linear(64->dim) -> GELU`. (Larger than Phase 2's `24->48` encoder!)
- `CrossDomainRNN` (L38–63): Supports `recurrent="lstm"` or `"gru"` (1-layer, `hidden=128`), `Dropout(0.20)` after final hidden state, `soh_head` (`1.30 * sigmoid` mean, linear logvar), `rul_head` (linear mean & logvar in standardized `log1p` space), and DANN `domain_head` (`hidden->96->GELU->Dropout->3`).

## 3. `phase3/train.py` (126 lines) & `run_phase3.py` (4 lines)
- **Key Findings:**
  - `set_seed` (L22–24): Sets `torch.backends.cudnn.benchmark = True`, which makes GPU training non-deterministic across runs!
  - `evaluate` (L47–64): Properly combines aleatoric and epistemic variance: `sd = sqrt(mean(exp(so[:,1])) + var(draws, unbiased=False))` (L57). Uses `model.train()` for MC dropout (`mc=20`) and restores `model.eval()` at L63. Note: RUL predictions use `expm1(mean(rdraws) * rul_std + rul_mean)` without bias correction for Jensen's inequality in exp-transform (`exp(mu)` vs `exp(mu + sigma^2/2)`), and can theoretically output slightly negative RUL if standardized prediction `< -rul_mean/rul_std`.
  - `train_base` (L67–87): `val` evaluation inside training loop (L79) runs with `mc=20` stochastic dropout! Thus early-stopping `best_validation_rmse` has slight MC noise. Saves `base_best.pt` and reloads it at L86.
  - `adapt` (L90–104): For `few_shot`, freezes `model.curve` and `model.temporal` (L95) and fine-tunes ONLY `soh_head`, `rul_head`, `domain_head` (note `domain_head` has zero loss weight in L102) on `adaptation` cells for `adapt_epochs=12` at `lr=3e-4`, without validation early stopping in `adapt()`. Saves `final.pt`.
  - Conformal calibration (L120): Computes `q = np.quantile(np.abs(vy - vp) / np.maximum(vs, 1e-6), 0.95)` on **validation** data (which for `few_shot` is still the two *source* validation splits, NOT the held-out target domain!).

## 4. `phase3/foundation.py` (102 lines) & `run_phase3_foundation.py` (4 lines)
- Trains `CrossDomainRNN(..., recurrent="lstm")` on `prepare_mixed` (all 3 sources' `train` splits), selects `foundation_lstm_selected.pt` by `validation_soh_rmse`, calibrates conformal multiplier `q` on validation, computes 1,000-repeat `cell_bootstrap` CIs on test, and saves `preprocessor.pkl`, `feature_contract.json`, `MODEL_CARD.md`.
- Note: Like `phase3/train.py`, `foundation.py` is called with `dropout=0.20` and `torch.backends.cudnn.benchmark=True`.
