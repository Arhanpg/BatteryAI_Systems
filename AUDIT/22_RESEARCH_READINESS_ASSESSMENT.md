# Phase 22: Scientific & Research Readiness Assessment

*(Note: This audit documents factual readiness, verified defects, and missing evidence across the existing repository without modifying any model, data, or code.)*

---

## 1. Subsystem-by-Subsystem Readiness Scorecard

| Subsystem / Claim Area | Current Status | Key Supporting Evidence | Major Blockers / Defects |
| :--- | :---: | :--- | :--- |
| **Raw Dataset Provenance (`raw -> Phase 1`)** | **INCOMPLETE / BLOCKED (MIT)** | CALCE (`91` ZIPs) & XJTU (`2` ZIPs) verified on disk; `235` parts -> `189,569` rows. | `MIT Standford/archive.zip` missing (`1.37 GB` truncated fragment in `work/`); physical-cell identity (`gate1_1`/`gate1_2`) unverified. |
| **Phase 1 Ingestion & Feature Integrity** | **DEFECTIVE (CRITICAL)** | Clean schema/no NaNs on 31 core features; cell-disjoint splits work (`0` overlap). | MIT `60x` time-unit bug (`minutes` vs `_s`); MIT `Qdlin`/`V` index mismatch (`1.6e8` `dqdv_peak_height`); XJTU constant `qdlin_min = 0.0`; CALCE cumulative `Qd`; `temperature_available == temperature_mean_available`; `400°C` / `6.6V` / `-2.5V` outliers. |
| **SOH / RUL / EOL Label Validity** | **CONFOUNDED** | Exact math in `phase1` & `phase3` (`rul >= 0` fixed Phase 2 negative RUL). | Mixes `soh_nominal` (CS2/CX2) with `soh_relative_baseline` (A123/MIT/XJTU); XJTU Batch-6 full cycles clipped by `soh <= 1.30`; CALCE partial-V cells give `eol_cycle = 1..3`; `72.3%` MIT right-censored from RUL. |
| **Mixed-Source In-Distribution Benchmark** | **HIGH INTERNAL ACCURACY (CONFOUNDED)** | Recomputed `0.0107–0.0116` SOH MAE ($R^2 \approx 0.96$–$0.97$); `0` NaN/dup predictions; 5 seeds complete. | Random cell-hash splits share twin protocols across train/val/test; `67.5%` MIT-weighted; all 16 `A123` cells silently dropped by `lookback=32`; missing tree/Transformer/tabular-only baselines. |
| **LODO Cross-Domain Transfer** | **NEGATIVE / PARTIAL EVIDENCE** | 95 runs (`5` seeds), lagged Ridge/PCR baselines, masks ablation & `relative_early` ablation reproducible on Parquet. | Zero-shot CALCE fails (`0.35–0.43` MAE, negative $R^2$ — worse than Ridge `0.194`!); zero-shot XJTU modest (`0.082`, $R^2 \approx 0.08$); no `domain_weight=0` or `no_curve` ablations; `100%` source separability without masks. |
| **Partial-Telemetry Robustness (`Phase 4`)** | **DEFECTIVE IMPLEMENTATION** | Improves mixed partial MAE (`0.483 -> 0.042` at 75%); 5 seeds complete. | `voltage_prefix_features()` uses wrong units/formulas (`495x` `qdlin_min`, `0.55x` entropy); `prefix_25 == voltage_only`; Phase 6 API fails to call it; non-monotonic (`75% < 50%`); hurts LODO full MAE. |
| **Uncertainty, Conformal & OOD Screening** | **DEFECTIVE CALIBRATION / THRESHOLDS** | Heteroscedastic MC+aleatoric variance correctly combined in Phase 3+; `cell_bootstrap` sound (`1,000x`). | Sequence conformal misses 95% (`89.2%`); grouped max-residual width unusable (`0.40–0.48` SOH); OOD gets **`0.0%` TPR** on XJTU & `0.00–0.07%` TPR on MIT/XJTU synthetic noise (`threshold = 27,250`); selective prediction `NOT_MEASURED`. |
| **Deployment & Edge Readiness (`Phase 5–7`)** | **MISALIGNED & HOST-ONLY** | ONNX files exist; FastAPI/SQLite scaffolding exists; `phase7` honestly disclaims field pilot. | Phase 5 runs on double-scaled pre-scaled CSV (`0.0142` vs `0.0116`); `analyze_embedded_model` undercounts CNN MACs `32x`; dyn-INT8 `3–4x` slower on CPU; static INT8 untested; ONNX parity unverified; `phase6` DB empty (`0` rows) & stale paths; no CAN-to-feature adapter. |

---

## 2. Publication & Deployment Risk Determination

* **Can the existing engineering system claim validated field/EV-BMS or MCU deployment?** **No** (`VERIFIED_FACT`). All measurements come from three lab cell repositories on a laptop CPU/GPU (`quantization`, `replay`, `phase5`), `static_int8` is unattempted, and the Phase 7 CAN schema has no feature-extraction bridge to the model.
* **Can the existing mixed-source SOH benchmark (~1.16% MAE) support an engineering prototype / benchmark study?** **Only with explicit caveats** (`HUMAN_REVIEW_REQUIRED`), and currently **`Phase 5` & `Phase 6` (`README.md`) numbers conflict with `Phase 3` Parquet** because `Phase 5` defaulted to `Document from Arhan Ghosarwade.csv`.
* **Can a scientific manuscript claim cross-domain electrochemical generalization or domain-invariant learning today?** **No (`NOT_SUPPORTED` without resolving verified defects):** Zero-shot CALCE fails below linear Ridge, XJTU Batch-6 labels and CALCE partial-V cells distort SOH, MIT `charge_duration_s` has a `60x` unit bug, `qdlin_min` encodes lab identity, `CurveCycleEncoder` & DANN lack isolated ablations, selective prediction (`table_09`) was never executed, and `Phase 4` partial formulas mismatch Phase 1.
* **Recommended Research Gate Posture:** Maintain **`NOT_FROZEN` / `BLOCKED_FOR_SUBMISSION`** until the `P0` defects documented in [`EVIDENCE_AND_ISSUE_REGISTER.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/EVIDENCE_AND_ISSUE_REGISTER.csv) are resolved cleanly in a follow-up remediation phase.
