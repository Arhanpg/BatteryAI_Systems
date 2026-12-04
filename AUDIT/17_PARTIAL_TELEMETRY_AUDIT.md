# Phase 17: Partial Telemetry Audit (Phase 4 & LODO Partial Study)

**Primary Evidence Sources:**
- [`phase4/data.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase4/data.py) (`PartialTelemetryDataset`, `voltage_prefix_features`)
- [`phase4/run.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase4/run.py) & [`research/run_lodo_partial_telemetry.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/research/run_lodo_partial_telemetry.py)
- [`outputs/research/publication/final/table_06_partial_telemetry.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/research/publication/final/table_06_partial_telemetry.csv)
- [`outputs/lodo_partial_telemetry/lodo_partial_summary.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs/lodo_partial_telemetry/lodo_partial_summary.csv)
- [`phase6/app.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase6/app.py) & [`AUDIT/tools/audit_phase6_to_9_summary.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/tools/audit_phase6_to_9_summary.json)

---

## 1. Surrogate Design & Verified Formula Defects

1. **Prefix Construction on Non-Uniform Curve Representation (`VERIFIED_DEFECT`, HIGH):**
   - `PartialTelemetryDataset` slices `raw_voltage_curve_128[:observed]` (`observed = max(4, round(128 * fraction))`) and pads the remainder via zero-order hold.
   - Because `resample_curve()` in Phase 1 constructed `raw_voltage_curve_128` unevenly across sources (for MIT sometimes indexed by `argsort(Qdlin)`, for CALCE/XJTU indexed across charge+rest+discharge sample time), taking index `[0:32]` (`fraction=0.25`) does not represent a clean fixed-SoC or fixed-time partial charge window!
2. **Severe Feature Formula Divergence (`VERIFIED_DEFECT`, HIGH — Verified on 200 Cycles at `fraction=1.0`):**
   Even with **100% of the 128-point curve visible**, `voltage_prefix_features()` produces numbers incompatible with Phase 1 (`audit_phase6_to_9_summary.json`):
   - `voltage_entropy`: `np.log` + `<=16` bins vs Phase 1 `np.log2` + `32` bins -> median `2.25` vs `4.08` (**0.55x**).
   - `qdlin_min`: `np.gradient(v)` (V/bin) instead of `Qdlin` (Ah) -> median `-0.0894` vs `-0.00018` (**495.2x**!).
   - `qdlin_variance`: `Var(dv)` vs `Var(Qdlin)` -> median `0.00221` vs `0.1579` (**0.014x**!).
   - `qdlin_log_abs_min`: `np.log(|dv|)` vs `np.log10(|Qdlin|)` -> median `-13.46` vs `-3.54` (**3.80x**).
   - `dqdv_peak_height`: `1/|dv|` saturating at `100,000` vs `|dQ/dV|` -> median `100,000` vs `22,174` (**4.51x**).
3. **`prefix_25` and `voltage_only` Are Identical (`VERIFIED_DEFECT`, HIGH):**
   - `research/run_lodo_partial_telemetry.py:26` assigns `fraction=0.25` to both `prefix_25` and `voltage_only`, producing virtually identical test MAE across every source/model (e.g., XJTU baseline `0.438853` vs `0.438851`).
4. **Phase 6 API Does NOT Recompute the 15 Voltage Features (`VERIFIED_DEFECT`, HIGH):**
   - `phase6/app.py:66-71` masks **all 30 `CURVE_DEPENDENT` features to `0.0`** on incomplete telemetry without calling `voltage_prefix_features()`, and uses `observed = max(2, ...)` vs Phase 4's `max(4, ...)`. Therefore Phase 6 production partial-telemetry inputs do not match Phase 4 training inputs!

---

## 2. Quantitative Results Across Mixed & Strict LODO Partial Telemetry

### 2.1 Mixed-Source All-Lab Partial Telemetry (`table_06_partial_telemetry.csv`, 5 Seeds)
- **Frozen `baseline_foundation`:** Collapses completely under partial prefixes: SOH MAE jumps from `0.0116` (`100%`) to **`0.4831` (`75%`)**, **`0.1880` (`50%`)**, and **`0.2512` (`25%`)** (all negative $R^2$: `-5.61` to `-16.74`!). Notice `75%` is dramatically worse than `50%` or `25%` — a non-monotonic pathology caused by the formula mismatch + out-of-distribution zero-order hold padding!
- **Fine-tuned `partial_robust_lstm` (`phase4_research`):**
  - Restores in-distribution partial SOH MAE to `0.037–0.046` (`75%`), `0.032–0.044` (`50%`), and `0.028–0.051` (`25%`), and slightly improves full-input SOH MAE (`0.0101` vs `0.0116`), while RUL MAE rises from `~51` cycles (`100%`) to `145–193` cycles under partial prefixes ($R^2 \approx 0.00$–$0.37$).
  - Non-monotonicity remains: `fraction=0.75` (`0.037–0.046`) performs *worse* than `fraction=0.50` (`0.032–0.044`) across every seed!

### 2.2 Strict LODO Partial Telemetry (`lodo_partial_summary.csv`, 5 Seeds)
| Held-Out Lab | Model | `full` MAE | `missing_temp` MAE | `prefix_50` MAE | `prefix_25` MAE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| CALCE | `baseline_lstm` | `0.3721` | `0.3720` | `0.4080` | `0.3803` |
| CALCE | `partial_robust_lstm` | `0.4234` | `0.4234` | `0.3483` | `0.3284` |
| MIT | `baseline_lstm` | `0.0552` | `0.0591` | `0.0443` | `0.0477` |
| MIT | `partial_robust_lstm` | `0.0666` | `0.0669` | `0.0682` | `0.0550` |
| XJTU | `baseline_lstm` | `0.0847` | `0.0840` | `0.4460` | `0.4389` |
| XJTU | `partial_robust_lstm` | `0.0848` | `0.0841` | `0.2415` | `0.2243` |

- **Scientific verdict:** Fine-tuning for partial telemetry **hurts full-input zero-shot generalization** on CALCE (`0.423` vs `0.372`) and MIT (`0.067` vs `0.055`), fails to recover usable LODO accuracy under partial prefixes on XJTU (`0.224–0.241` MAE) and CALCE (`0.328–0.348`), and only shows clear benefit over `baseline_lstm` on in-distribution mixed cells (`table_06`) and on XJTU partial collapse mitigation (`0.446 -> 0.241`).
