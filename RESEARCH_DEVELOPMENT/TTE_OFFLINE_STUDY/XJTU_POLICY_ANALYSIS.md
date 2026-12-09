# XJTU Policy Dissection & Simplification Analysis (`XJTU_NCM`, $h_{\mathrm{crit}}=0.85$)

**Data Source:** [XJTU_DISSECTION_RESULTS.csv](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_4_calibration_ablations/XJTU_DISSECTION_RESULTS.csv), [RISK_CALIBRATION_RESULTS.csv](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_4_calibration_ablations/RISK_CALIBRATION_RESULTS.csv)  
**Primary Finding Investigated:** On `XJTU_NCM` (`55` cells, `3,618` epochs, passive-only actions, `h_crit=0.85`), `myopic_1step_voi` (`0.0675`) significantly outperforms `mkr_rcs` (`0.0811`) under `ec_ssm` (`p_holm = 4.4e-7`), even though `mkr_rcs` wins `8/9` cost scenarios under `kalman_drift` (`0.1302`).

---

## 1. Batch-by-Batch Cost vs. Safety Breakdown (`ec_ssm`)

| XJTU Batch | `mkr_rcs` Cost (FS% / RPT%) | `myopic_1step_voi` Cost (FS% / RPT%) | `fixed_time` Cost (FS% / RPT%) | Cost Diff (`MK - VOI`) |
| --- | --- | --- | --- | ---: |
| `Batch-1` | 0.0915 (**0.00%** / 25.08%) | 0.0900 (**0.00%** / 22.54%) | **0.0757** (**0.00%** / 16.32%) | +0.0015 |
| `Batch-2` | 0.0641 (**0.00%** / 15.07%) | **0.0551** (**0.00%** / 12.49%) | 0.0814 (0.20% / 16.03%) | +0.0090 |
| `Batch-3` | 0.0998 (**0.00%** / 25.04%) | **0.0790** (**0.00%** / 19.10%) | 0.1106 (0.38% / 16.30%) | +0.0208 |
| `Batch-4` | 0.0797 (**0.00%** / 20.32%) | **0.0684** (**0.00%** / 17.10%) | 0.1220 (0.43% / 16.12%) | +0.0113 |
| `Batch-5` | 0.0825 (**0.00%** / 23.57%) | **0.0559** (**0.00%** / 15.97%) | 0.5710 (4.35% / 13.85%) | +0.0266 |
| `Batch-6` | 0.0841 (**0.00%** / 23.15%) | **0.0674** (**0.00%** / 17.51%) | 0.1914 (1.13% / 16.00%) | +0.0167 |

---

## 2. Three Quantified Mechanisms Explaining Why 1-Step VOI Wins on `XJTU + ec_ssm`

1. **Zero Safety Ceiling Remaining:** Because passive telemetry arrives continuously at every decision epoch and the threshold is `0.85` (where `35/55` cells cross gently vs cliff events), **both** `myopic_1step_voi` and `mkr_rcs` achieve **`0.0000%` false-safe rate across all 6 batches**. `MK-RCS` pays higher test effort (`46.45 h` vs `37.61 h`, `21.15%` vs `16.82%` full RPT rate) without reducing decision errors.
2. **No Intermediate Quick Diagnostic Action:** `XJTU_NCM` has `has_quick_test = False` (binary action space `{defer, full_rpt}`). Thus `MK-RCS` cannot offload uncertainty onto cheap quick tests (`c_quick=0.08`) before scheduling `full_rpt` (`c_full=0.35`).
3. **Conservative `ec_ssm` Risk Prior + Physical Blind Guard Over-Triggering:**
   - In open-loop passive prediction (`RISK_CALIBRATION_RESULTS.csv`), `ec_ssm` predicts mean 3-step crossing probability `0.3091` while realized `0.85` crossings are only `0.0388` (`ECE_raw = 0.2703`, vs `0.0164` after Platt calibration).
   - Meanwhile, **`Ablation D_No_Physical_Blind_Guard`** proves that removing the blind guard on `XJTU` significantly **reduces** cost (`0.0811 -> 0.0759`, `ΔCost = -0.0053`, 95% CI `[-0.0076, -0.0031]`, `p = 3.25e-6`, `-3.44 h`) while preserving `0.000%` FS!
4. **Scientific Regime Boundary:** When continuous free operational telemetry tracks a smooth `0.85` application margin with an already-conservative filter (`ec_ssm`, `cov95 = 99.6%`) and **no** cheap quick-test option, **1-step VOI is strictly preferable**; multi-step risk scheduling adds value only when intervals are sparse (`JU325`), quick diagnostics can triage (`JU325`/`NASA`), or the underlying estimator has tighter under-covering drift (`kalman_drift`, where `VOI` jumps to `2.18%` FS vs `MK-RCS` `0.69%`).
