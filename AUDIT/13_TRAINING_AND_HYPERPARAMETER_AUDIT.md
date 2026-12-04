# Phase 13: Training & Hyperparameter Configuration Audit

**Primary Evidence Sources:**
- [`AUDIT/experiments/CONFIGURATION_DIFFERENCES.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/experiments/CONFIGURATION_DIFFERENCES.csv) (154 runs)
- [`AUDIT/experiments/TRAINING_COMPLETENESS_MATRIX.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/experiments/TRAINING_COMPLETENESS_MATRIX.csv) (157 directories)
- [`phase2/train.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase2/train.py), [`phase3/train.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase3/train.py), [`phase3/foundation.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase3/foundation.py), [`phase4/run.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase4/run.py)

---

## 1. Training Configurations Across Families

| Family | Epochs (Config) | Batch Size | Lookback | Hidden | Dropout | LR | Weight Decay | RUL Wt | Domain Wt | Patience | MC Dropout | Seeds |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `phase2` (`lodo_*`) | 50 | 128 | 32 | 112 | 0.20 | `1e-3` | `1e-4` | 0.15 | 0.03 | 8 | 20 | `42` |
| `phase2` (`mixed`) | 35 | 128 | 32 | 112 | 0.20 | `1e-3` | `1e-4` | 0.15 | 0.03 | 8 | 20 | `42` |
| `phase3_exploratory` | 50 (+12 adapt) | 128 | 32 | 128 | 0.20 | `1e-3` (`3e-4` adapt) | `1e-4` | 0.15 | 0.03 | 8 | 20 | `42` |
| `phase3_research` | 50 (+12 adapt) | 128 | 32 | 128 | 0.20 | `1e-3` (`3e-4` adapt) | `1e-4` | 0.15 | 0.03 | 8 | 20 | `11,22,33,44,55` |
| `phase4_research` | 20 | 128 | 32 | 128 | 0.20 | `3e-4` | `1e-4` | 0.15 | 0.03 | 6 | 20 | `11,22,33,44,55` |
| `lodo_partial_telemetry` | 50 + 20 | 128 | 32 | 128 | 0.20 | `1e-3` / `3e-4` | `1e-4` | 0.15 | 0.03 | 8 | 20 | `11,22,33,44,55` |
| Smoke runs (`phase3_smoke`, `phase4_smoke`) | 1 | 512 | 32 | 128 | 0.20 | `1e-3` / `3e-4` | `1e-4` | 0.15 | 0.03 | 1 | 1 | `11,12` |

---

## 2. Hyperparameter Tuning vs Fixed Heuristic Settings

1. **No Systematic Neural Hyperparameter Search (`VERIFIED_FACT`):**
   - Across all 95 Phase 3 research runs and 5 Phase 4 research runs, neural hyperparameters (`hidden=128`, `dropout=0.20`, `lr=1e-3`, `weight_decay=1e-4`, `rul_weight=0.15`, `domain_weight=0.03`, `patience=8`) are **identical constants**.
   - **Only tabular baselines** (`research/run_feature_baselines.py`) perform validation-grid hyperparameter tuning (`alpha in {0.1, 1.0, 10.0}`, `components in {8, 16, 24, 32}`).
2. **Domain Reversal Schedule (`domain_weight=0.03`):**
   - `phase3/train.py` uses DANN gradient reversal up to `0.03` during base training, yet `adapt()` (few-shot) and `fit_partial()` (Phase 4) set `reversal_weight=0.0`, and `analyze_embedded_model.py` notes `domain_head` (`hidden -> 96 -> 3`) remains attached in checkpoints even though it is unused at inference time.

---

## 3. Early Stopping, Convergence, & Determinism Audit (`TRAINING_COMPLETENESS_MATRIX.csv`)

1. **Non-Deterministic CUDA Backend (`VERIFIED_DEFECT`, HIGH):**
   - `phase3/train.py:24` enables `torch.backends.cudnn.benchmark = True`, which selects non-deterministic cuDNN algorithms across runs even with fixed PyTorch/NumPy seeds.
2. **Stochastic Validation Early-Stopping Noise (`VERIFIED_DEFECT`, MEDIUM):**
   - In `phase3/train.py:79`, validation RMSE inside each training epoch runs with `mc=20` stochastic dropout active (`model.train()`), injecting Monte Carlo variance into the checkpoint selection criterion (`best_val_rmse_hist`), whereas Phase 2 runs `mc=0` during training and `mc=20` only at final evaluation!
3. **Boundary Convergence Patterns (`TRAINING_COMPLETENESS_MATRIX.csv`):**
   - Several `phase3_research` runs hit the epoch cap without early stopping or stopped near epoch 1:
     - `lodo_CALCE_zero_shot_lstm_native_masks` best epochs: `49, 49, 50, 49, 50` (out of 50; still improving at cap across all 5 seeds!).
     - `lodo_CALCE_zero_shot_lstm_native_no_masks` best epochs: `50, 50, 50, 49, 50` (out of 50!).
     - `lodo_CALCE_few_shot_lstm_native_masks` runs up to epoch `62` (`50 + 12` adapt epochs), best epoch `44–50`.
     - Conversely, `lodo_XJTU_few_shot_lstm_native_masks_seed44` best base epoch is **`1.0`** (`val_rmse=0.0745`), and `seed55` is **`2.0`**, while `phase4_research` stops very quickly at epochs **`7–8`** (best epoch **`1.0`–`2.0`** of 20!) because fine-tuning starts from the converged Phase 3 `seed55` checkpoint and evaluates val at `fraction=0.50`.
4. **Phase 2 Negative-RUL Loss Target Defect (`VERIFIED_DEFECT`, HIGH):**
   - `phase2/data.py:148-150` leaves post-EOL negative `rul_cycles < 0` in `rul_mask`, so `phase2/train.py:104,106` trains `Hierarchical` and `DomainMultiTask` on negative targets down to `-6,959` against a strictly positive `softplus` head. Fixed in Phase 3 (`rul_cycles >= 0` + standardized `log1p`).
