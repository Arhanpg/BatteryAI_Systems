# Model Audit: Recurrent & Hybrid Sequence Models (`FeatureGRU`, `Hierarchical`, `DomainMultiTask`, `CrossDomainRNN`)

**Implementations Audited:** [`phase2/models.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase2/models.py), [`phase3/models.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase3/models.py)

---

## 1. Architecture & Parameter Inventory (`MODEL_CONFIGURATION_MATRIX.csv`)

| Model Class | Phase | Curve Encoder | Temporal Backbone | Hidden | Parameters | Checkpoint Bytes | Output Heads |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| `FeatureGRU` | 2 | None (tabular only) | 1-layer `nn.GRU(40, 112)` | 112 | `51,857` | `210,097` | `soh` (`1.30 * sigmoid`) |
| `Hierarchical` | 2 | `CurveEncoder`: `Conv1d(1->24->48)->Linear(48->64)` | 1-layer `nn.GRU(104, 112)` | 112 | `82,562` | `334,909` | `soh`, `rul` (`softplus`) |
| `DomainMultiTask` | 2 | `CurveEncoder` (`24->48->64`) | 1-layer `nn.GRU(104, 112)` | 112 | `94,266` | `383,129` | `soh` (mu, logvar), `rul` (mu, logvar), `domain(3)`, `regime(3)` |
| `CrossDomainRNN` (GRU, w/ masks) | 3/4 | `CurveCycleEncoder`: `Conv1d(1->32->64)->Linear(64->64)` | 1-layer `nn.GRU(40+masks+64, 128)` | 128 | `117,703` | `477,216` (`base_best`) | `soh` (mu, logvar), `rul` (mu, logvar), `domain(3)` |
| `CrossDomainRNN` (LSTM, w/ masks) | 3/4 | `CurveCycleEncoder` (`32->64->64`) | 1-layer `nn.LSTM(40+masks+64, 128)` | 128 | **`147,655`** | `597,024` (`base_best`) | `soh` (mu, logvar), `rul` (mu, logvar), `domain(3)` |
| `CrossDomainRNN` (LSTM, no masks) | 3 | `CurveCycleEncoder` (`32->64->64`) | 1-layer `nn.LSTM(40+64, 128)` | 128 | `146,119` | `590,880` (`base_best`) | `soh` (mu, logvar), `rul` (mu, logvar), `domain(3)` |

*(Verified directly from checkpoint tensor `temporal.weight_ih_l0` in [`deep_checks_summary.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/tools/deep_checks_summary.json): `n_feat_ckpt = 40` (`37` core features + `3` binary availability masks), giving LSTM input size `40 + 64 = 104` and **`147,655`** total parameters. Dropping the `3` binary masks (`no_masks`) reduces input size by `3`, removing `4 * 128 * 3 = 1,536` weights to yield `146,119` parameters.)*

## 2. Architectural & Numerical Findings

1. **`FeatureGRU` Dead Conditional Dropout (`phase2/models.py:8`, `VERIFIED_DEFECT`, LOW):**
   `dropout=dropout if 1>1 else 0` is a constant false guard `1 > 1` (single-layer GRU cannot use internal recurrent dropout anyway, so recurrent dropout is always `0`).
2. **Last-Step Pooling Only (`phase2/models.py:21`, `phase3/models.py:57`):**
   `self.temporal(z)[0][:, -1]` discards hidden states from steps `0..30`, relying solely on the step `t-1` final recurrent state rather than attention or multi-scale pooling over `[t-32..t-1]`.
3. **Bounded `1.30 * sigmoid` SOH Head:**
   Forces predicted SOH strictly into `(0, 1.30)` — consistent with `load_frame()`'s `soh <= 1.30` filter, but structurally incapable of predicting unclipped XJTU Batch-6 or MIT formation-jump SOH > 1.30 without re-normalizing targets.
4. **Phase 2 Mixed Sequence Comparison (`Phase 2` only, single seed 42):**
   - `phase2/mixed/gru` (tabular only, `51,857` params): **`0.00934` MAE** (`RMSE 0.01908`, $R^2 0.9757$).
   - `phase2/mixed/domain_mtl` (with `CurveEncoder` + MTL, `94,266` params): **`0.00915` MAE** (`RMSE 0.02048`, $R^2 0.9720$).
   - `phase2/mixed/hierarchical` (`82,562` params): **`0.03224` MAE** (`RMSE 0.05036`, $R^2 0.8308`) — degraded likely due to training unweighted raw positive/negative `rul_cycles` through a `softplus` head!
   - **Notable Absence:** There is **no ablation in Phase 3/4** comparing `CrossDomainRNN` *with* vs *without* `CurveCycleEncoder` on identical Phase 3 preprocessing, leaving the standalone marginal benefit of the 128-point curve CNN unisolated in the confirmatory research suite! (`MISSING_EVIDENCE`)
