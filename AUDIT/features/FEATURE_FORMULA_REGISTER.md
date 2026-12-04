# Feature Formula Register (Phase 1 Full vs Phase 4 Partial Recompute)

**Sources:** [`phase1/pipeline.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase1/pipeline.py) (`L52–149`), [`phase4/data.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase4/data.py) (`L12–61`), [`AUDIT/tools/audit_phase6_to_9_summary.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/tools/audit_phase6_to_9_summary.json)

| Feature Group / Name | Phase 1 Formula (`phase1/pipeline.py`) | Phase 4 Partial Formula (`phase4/data.py:voltage_prefix_features`) | Verified `frac=1.0` Median Ratio (P4 / P1) | Audit Classification |
| :--- | :--- | :--- | :---: | :--- |
| `voltage_mean`, `std`, `min`, `max` | Computed on raw cycle $V(t)$ across full cycle (all steps) | Computed on observed prefix of resampled `v_curve_128` | `0.998x` / `1.010x` | `VERIFIED_FACT` (minor resampling difference) |
| `voltage_skew`, `voltage_kurtosis` | `scipy.stats.skew/kurtosis(..., bias=False)` | Biased population moments (`mean(z^3)`, `mean(z^4)-3`) on `v_curve_128` | `0.955x` / `0.846x` | `VERIFIED_DEFECT` |
| `voltage_slope` | `np.polyfit(np.arange(x.size), v, 1)[0]` on raw cycle trace (`phase1/pipeline.py:75`, `1/sample`) | `np.polyfit(np.arange(len(v)), v, 1)[0]` on observed curve prefix (`phase4/data.py:49`, `1/bin`) | Sampling-rate & grid-length scale diff | `VERIFIED_DEFECT` |
| `voltage_entropy` | Histogram `bins=32`, **base-2** (`np.log2`) | Histogram `bins=min(16, len//2)`, **natural log (`np.log`)** | **`0.551x`** (`2.25` vs `4.08`) | `VERIFIED_DEFECT` (HIGH) |
| `dqdv_peak_height` | Collapses duplicate sorted `v` via `np.unique`, smooths `q` via `signal.savgol_filter(q, window, 2)`, takes `max(|np.gradient(qs, v)|)` (`phase1/pipeline.py:106–118`) | `1.0 / np.maximum(np.abs(dv), 1e-5)` (unit `bin/V`, clips at `1e5`) | **`4.510x`** (`100,000` vs `22,174`) | `VERIFIED_DEFECT` (HIGH) |
| `dqdv_peak_voltage` | Voltage at `argmax(|dQ/dV|)` | `v[argmax(1/|dv|)]` on resampled curve | `1.000x` | `POTENTIAL_DEFECT` |
| `qdlin_min` | `np.min(Qdlin)` (Ah — or cumulative Ah on CALCE) | `np.min(np.gradient(v))` (V/bin!!) | **`495.17x`** (`-0.0894` vs `-0.00018`) | `VERIFIED_DEFECT` (HIGH) |
| `qdlin_variance` | `np.var(Qdlin)` ($\text{Ah}^2$) | `np.var(np.gradient(v))` ($\text{V}^2/\text{bin}^2$) | **`0.014x`** (`0.00221` vs `0.1579`) | `VERIFIED_DEFECT` (HIGH) |
| `qdlin_skew`, `qdlin_kurtosis` | Sample moments of `Qdlin` | Biased moments of `dv = np.gradient(v)` | Formula & unit mismatch | `VERIFIED_DEFECT` (HIGH) |
| `qdlin_log_abs_min` | `np.log10(max(abs(np.min(q)), 1e-12))` (`phase1/pipeline.py:100`) | **`np.log`**`(np.maximum(np.abs(dv).min(), 1e-12))` | **`3.798x`** (`-13.46` vs `-3.54`) | `VERIFIED_DEFECT` (HIGH) |
| Remaining 15 `CURVE_DEPENDENT` (`current_*`, `*_samples`, `*_duration_s`) | From raw time series (`I`, `step`, `t`) | Zeroed to scaled `0.0` (training median) when `fraction < 1.0` | Set to `0.0` (`median` surrogate) | `VERIFIED_FACT` |
| Non-curve 10 features (`temperature_*`, `internal_resistance_*`, `*_available`) | Extracted / NaN-masked | Left intact during `phase4/data.py` (`temperature_*` zeroed only in `run_within_source_ood.py`) | Identical | `VERIFIED_FACT` |
