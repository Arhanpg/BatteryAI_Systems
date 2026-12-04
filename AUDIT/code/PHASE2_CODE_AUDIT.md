# Code Audit: Phase 2 (`phase2/data.py`, `phase2/models.py`, `phase2/train.py`, `run_phase2.py`)

## 1. `phase2/data.py` (170 lines)
- **Purpose:** Shared Phase 1 contract loader (`load_frame`), feature list (`FEATURES`, 40 features), train-only `MedianImputer` and `RobustScalerNumpy` (10th–90th percentile IQR), lazy `SequenceStore`, static and sequential dataset builders.
- **Key Findings:**
  - `FEATURES` (L14–22): 40 columns (8 voltage stats, 8 current stats, 5 temperature stats, 2 resistance, 3 duration, 4 sample counts, 2 dQ/dV, 5 `qdlin_*`, 3 `*_available` masks). Deliberately excludes `discharge_capacity_ah`, `charge_capacity_ah`, `soh*`, `rul*`, `eol*`, `capacity_slope_20_cycle`.
  - `load_frame` (L70–92): Silently filters `d.loc[d.soh.between(0.0, 1.30)].copy()` (L92), dropping 4,880 rows with `soh > 1.30` before returning. Falls back silently from `.parquet` to `.csv` on `ImportError`/`OSError` (L80–85).
  - `prepare` (L95–119): Fits `MedianImputer` and `RobustScalerNumpy` on `train_mask` only (no test leakage). Computes `_regime` using `capacity_slope_20_cycle` quantiles (33%/67%) on `train_mask` only.
  - `_curve` (L122–130): Parses whitespace-separated string or array of length 128; silently returns `np.zeros(128)` if unparseable or non-finite!
  - `make_static` (L133–135) vs `make_sequences` (L138–154): **Task mismatch:** `make_static` (used by Phase 2 Ridge/PCR) uses cycle `i` features to predict cycle `i` SOH (`d.loc[mask]`), whereas `make_sequences` uses cycles `[i-32, i)` to predict cycle `i` SOH! (Later fixed in `research/run_feature_baselines.py:26`.)

## 2. `phase2/models.py` (41 lines)
- `FeatureGRU` (L6–9): 1-layer GRU (`hidden=96` default in class, overridden by CLI `--hidden=112`), `dropout=dropout if 1>1 else 0` (always 0), head `1.30 * sigmoid(Linear(hidden, 1))`.
- `CurveEncoder` (L11–15): `Conv1d(1->24, k=5, pad=2) -> GELU -> MaxPool1d(2) -> Conv1d(24->48, k=5, pad=2) -> GELU -> AdaptiveAvgPool1d(1) -> Linear(48->dim) -> GELU`.
- `Hierarchical` (L17–23): `CurveEncoder` + `GRU(n_features+64, hidden)` + `Dropout` + `soh` (`1.30 * sigmoid`) + `rul` (`softplus`).
- `DomainMultiTask` (L33–41): Extends `Hierarchical` with heteroscedastic 2-output heads (`soh`, `rul`), gradient-reversal `domain` head (`hidden->96->3`), and `regime` head (`hidden->3`). Note: `soh` head uses `1.30 * sigmoid` for mean and raw linear output for `logvar` (unbounded); `rul` head uses `softplus` for mean (always `> 0`) even on raw unscaled `rul_cycles` (which can be negative after EOL!).

## 3. `phase2/train.py` (127 lines) & `run_phase2.py` (4 lines)
- **Purpose:** Trains `ridge`, `pcr`, `gru`, `hierarchical`, `domain_mtl` in `mixed` or `leave-one-source-out` modes.
- **Key Defects:**
  1. `static_train` (L51–65): Uses `make_static` (contemporaneous cycle features) rather than lagged `[i-32, i)` features, and evaluates on `len(te)` rows whereas `deep_train` drops the first `lookback=32` rows of each cell.
  2. `eval_deep` (L76–78): When `mc > 0` (`domain_mtl`), computes `std = torch.stack(draws).std(0)` (epistemic only), ignoring learned aleatoric variance `exp(sout[:,1])`! Also `eval_deep` does NOT set `model.eval()` back explicitly after `if mc: model.train()`, though next epoch calls `model.train()` and final calls occur after loop.
  3. `deep_train` (L97): In `DomainMultiTask` / `Hierarchical`, `rm` (`rul_mask`) includes rows where `eol_observed` is True AND `rul_cycles < 0` (post-EOL)! Because `Hierarchical` and `DomainMultiTask` force `rul_mean = softplus(...) > 0`, training against negative `rul_cycles` creates an impossible target!
  4. `deep_train` (L109–114): `best.pt` is saved on `val_soh['rmse']`, but `eval_deep` during training (L108) runs with `mc=0` (deterministic), whereas final evaluation (L114) runs with `mc=20`!
  5. `main` (L124–126): `for m in models: args.model = m` mutates `args.model` in-place during loop (harmless, logged in `config.json` per model).
