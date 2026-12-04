# Feature Stability, Within-Cell Sensitivity & Source-Shift Report

**Sources:** [`AUDIT/features/FEATURE_LEAKAGE_REGISTER.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/features/FEATURE_LEAKAGE_REGISTER.csv), [`AUDIT/features/FEATURE_PHYSICAL_VALIDITY.csv`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/AUDIT/features/FEATURE_PHYSICAL_VALIDITY.csv)

---

## 1. Global vs Within-Cell Correlation Inversion (`FEATURE_LEAKAGE_REGISTER.csv`)

Comparing **global** Pearson $r(f, \text{SOH})$ across all `184,689` rows against **mean within-cell** Pearson $r(f, \text{SOH})$ across cells with $\ge 30$ cycles exposes severe Simpson's-paradox reversals between cross-lab correlation and genuine cycle-aging trend:

| Feature | Global $r$ with SOH | Mean Within-Cell $r$ with SOH | Scientific Interpretation |
| :--- | :---: | :---: | :--- |
| `voltage_std` | **`+0.7265`** | **`-0.7176`** | **Total sign flip!** Globally, MIT LFP has high `voltage_std` (0.52V) & high SOH (0.98) while CALCE LCO partial cycling has low `voltage_std` (0.20V) & low `soh_nominal` (0.22). Within each cell, `voltage_std` tracks hysteresis/spread or shifts oppositely (`-0.72`). |
| `qdlin_variance` | `+0.0025` | **`+0.7911`** | Globally uncorrelated ($r=0.002$) due to lab-scale differences (`0.048` CALCE vs `0.417` XJTU vs MIT `37,722` outliers), yet **strongly correlated with SOH within single cells (`+0.791`)**! |
| `current_entropy` | `-0.2033` | **`-0.7832`** | Strong within-cell degradation marker (`-0.783`) masked globally (`-0.203`) by cross-lab C-rate regimes. |
| `cc_samples` | `+0.3519` | **`+0.7944`** | Strong within-cell degradation marker (shorter CC phase as cell ages and hits voltage ceiling earlier), diluted globally (`+0.352`). |
| `cv_samples` | `+0.2196` | **`-0.6268`** | **Sign flip!** Within cells, polarization stretches CV phase as SOH drops (`-0.627`); globally XJTU/MIT differences invert the slope (`+0.220`). |
| `charge_duration_s` | `-0.3647` | **`+0.4177`** | **Sign flip!** Driven by the MIT 60x unit bug (MIT = `26.8` w/ high SOH vs CALCE = `3,661` w/ low `soh_nominal`). |
| `qdlin_skew` | **`-0.8207`** | `-0.4000` | Dominated globally by lab indicator (`CALCE +1.37` vs `MIT -0.95`), exaggerating correlation by >2x. |
| `internal_resistance_ohm` | `-0.7810` | `-0.7794` | Consistently strong both within-cell and globally where measured (CALCE & MIT), but **100% NaN on XJTU**. |
| `temperature_available` | **`+0.8063`** | *(undefined / constant per cell)* | Pure CALCE-vs-MIT/XJTU proxy (`CALCE` `soh_nominal` mean `0.459` vs MIT `0.965`). |

## 2. Scientific Implication for LODO Cross-Domain Transfer

* Because linear and sequence models trained on raw robust-scaled features see **massive global correlations dominated by lab artifacts** (`voltage_std` $+0.73$, `qdlin_skew` $-0.82$, `temperature_available` $+0.81$, `charge_duration_s` $-0.36$) whose **physical within-cell slopes point in the opposite direction** (`-0.72`, $+0.42$ for `charge_duration_s`, $-0.63$ for `cv_samples`), mixed-source fitting exploits lab-identification shortcuts that actively mislead cross-domain LODO predictions — especially when predicting held-out CALCE!
