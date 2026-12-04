# Feature Redundancy & Multicollinearity Report

**Sources:** [`AUDIT/tools/audit_phase6_to_9_summary.json`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/tools/audit_phase6_to_9_summary.json), [`AUDIT/features/FEATURE_CATALOGUE.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/features/FEATURE_CATALOGUE.csv), [`AUDIT/features/FEATURE_PHYSICAL_VALIDITY.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/features/FEATURE_PHYSICAL_VALIDITY.csv)

---

## 1. Exact Structural Redundancies

1. **`temperature_available` $\equiv$ `temperature_mean_available` (`|r| = 1.0000`, `VERIFIED_DEFECT`):**
   - Both binary columns are identically `1` on MIT+XJTU+A123 (`145,407` rows) and `0` on CS2+CX2 (`44,162` rows). Two columns in `FEATURES` encode the identical CALCE-vs-(MIT+XJTU) bit.
2. **40 Unused `*_available` Columns in `model_ready_all_sources.parquet` (`VERIFIED_FACT`):**
   - `phase1/pipeline.py:376-377` generates an `int8` availability column for *every* numeric column (`voltage_mean_available`, `discharge_capacity_ah_available`, even `temperature_available_available`), adding 40 columns where 37 are 100% constant `1` except `charge_duration_s_available` (`1` zero row).
3. **Two Zero-Variance Constants on XJTU (`27,642` rows):**
   - `qdlin_min = 0.0` (`std = 0.0`) and `qdlin_log_abs_min = -12.0` (`std = 0.0`) across every XJTU row, alongside `temperature_available = 1.0`, `temperature_mean_available = 1.0`, and `internal_resistance_ohm_available = 0.0`.

## 2. High-Collinearity Pairs (`|r| >= 0.90`: `20` Pairs Across 40 Features)

| Feature A | Feature B | $\|r\|$ (Pearson) | Physical / Structural Cause |
| :--- | :--- | :---: | :--- |
| `temperature_available` | `temperature_mean_available` | `1.0000` | Identical binary indicator |
| `voltage_mean` | `voltage_max` | `0.9504` | LFP (`3.1V`/`3.6V`) vs LCO/NCM (`3.85V`/`4.2V`) chemistry bimodal cluster |
| `cv_samples` | `internal_resistance_ohm_available` | `0.9501` | XJTU (`IR=0`) has ~1,651 CV samples vs MIT/CALCE (`IR=1`) having ~62–189 |
| `qdlin_skew` | `temperature_available` | `0.9478` | CALCE (`temp=0`, `skew=+1.37`) vs MIT (`temp=1`, `skew=-0.95`) separation |
| `current_std` | `qdlin_skew` | `0.9361` | Lab protocol signature cluster (`CALCE` ~0.45A vs `MIT` ~3.4A) |
| `temperature_std` | `temperature_max` | `0.9270` | MIT 400°C thermocouple outlier spike co-drives both std (`290`) and max (`400`) |
| `voltage_skew` | `voltage_kurtosis` | `0.9224` | Moment relationship on asymmetric plateau curves |
| `temperature_std` | `temperature_slope` | `0.9208` | Same outlier/gradient effect |
| `voltage_mean` | `voltage_min` | `0.9185` | LFP 2.0V/3.1V vs LCO/NCM 2.7V/3.8V bimodal clustering |
| `charge_samples` | `cv_samples` | `0.9174` | Long charge durations co-occur with dense sampling (XJTU `2,836` vs MIT `513`) |
| `voltage_mean` | `voltage_std` | `0.9169` | Chemistry cluster signature |
| `current_std` | `current_max` / `current_min` | `0.9169` / `0.9101` | Fast-charge current scale signature |
| `charge_duration_s` | `cc_duration_s` | `0.9112` | Part-whole time relationship (`charge = cc + cv`) |
| `charge_samples` | `cc_samples` | `0.9001` | Part-whole sample count (`charge_samples` vs `cc_samples`) |

**Implication:** The 40-feature space has low effective intrinsic rank globally because **inter-lab protocol/chemistry/unit differences dominate over within-cell degradation variance**! That explains both why `PCA` reaches strong compression in `PCR` and why linear source classification hits `100.00%` without masks.
