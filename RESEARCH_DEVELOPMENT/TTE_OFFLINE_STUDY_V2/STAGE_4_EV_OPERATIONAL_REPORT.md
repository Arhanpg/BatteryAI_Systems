# Stage 4 — EV Operational Economics & Empirical Dwell-Overlap Grounding

**Branch:** `research/tte-v2-regime-aware`  
**Status:** **PASS** (parameterized operational scenario & break-even framework calibrated against empirical real-EV parking/charging dwell distributions from the `TUMFTM` 7-BEV dataset, `CC-BY-NC-4.0`, with zero fabricated monetary tariffs)  
**Source Script:** [`src_v2/tte_v2/stage4_ev_operational_economics.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/tte_v2/stage4_ev_operational_economics.py)  
**Tests:** [`tests_v2/test_tte_v2_stage4_ev_ops.py`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/tests_v2/test_tte_v2_stage4_ev_ops.py) (`2/2 OK`)  
**Frozen Outputs:** [`outputs_v2/tte_experiments_v2/stage_4_ev_ops/`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_4_ev_ops)

---

## 1. Real-EV Operational Data Provenance Audit

1. **`TUMFTM/electric-vehicle-uds-dataset` (`>72,000 km`, 7 BEVs: `CUP1..5` & `ID1..2`, `CC-BY-NC-4.0`):** Provides real-world OBD/UDS operational histograms including `idle_period_duration` (`vid=1292`, `2,510` track parking events), `track_duration` (`vid=1291`), `ambient_air_temp` (`vid=15`), `cell_voltage_delta` (`vid=1295`), and `hv_temp_delta` (`vid=1289`). Used strictly for **real operational parking/dwell distributions and stress context**, NOT for capacity-fade SOH labels (which are absent from UDS summary histograms).
   - Empirical track parking medians range from **`45 min` (`ID1`) to `345 min` (`CUP5`)**, with `q90` overnight/weekend stops reaching **`18.25 h–72.0 h`**.
   - **Action-Window Fit Fractions:** Low-duration diagnostics (`3 min` resistance check and `15 min` quick diagnostic) fit inside **`63.8%–85.2%`** of empirical `TUMFTM` parking stops without overflowing dwell, whereas a **`3.5 h` (`210 min`) full RPT** fits inside only **`29.3%–53.4%`** (mean **`40.6%`**), generating **`1.33–1.99 h`** expected spillover per unplanned full RPT.
2. **2025 *Nature Communications* 300-EV Repository (`HoraceLiu1010/Multi-modal-SOH-estimation-framework`, `doi:10.1038/s41467-025-56485-7`):** Explicitly audited on GitHub; full 300-EV telemetry requires external institutional portal registration (`ivstskl.changan.com.cn`), GitHub contains only a 1-EV sample (`EV_feild_data_sample`), and the authors explicitly note that OEM OCV tables are excluded and **BMS-reported SOC** substitutes for capacity calculation. Consequently, SOH values from that workflow are **not independent laboratory reference capacity tests**.

---

## 2. Parameterized EV Scenarios & Closed-Form Dwell-Overlap Model

For every cell trajectory and policy (`Stage 2` action counts under `ec_ssm` and `kalman_drift`), active vehicle unavailable spillover hours are computed without charging downtime against scheduled idle periods:

$$
\tau_{\mathrm{unavail}, i} = n_{\mathrm{res},i}\max(\tau_{\mathrm{res}} - W_s, 0) + n_{\mathrm{quick},i}\max(\tau_{\mathrm{quick}} - W_s, 0) + n_{\mathrm{full},i}\, p_{\mathrm{unplanned},s}\,\max(\tau_{\mathrm{full}} - W_s, 0)
$$

$$
C_{\mathrm{total},i}^{(s)} = \frac{C_{\mathrm{diag},i} + w_{\mathrm{dt},s}\,\tau_{\mathrm{unavail},i} + C_{\mathrm{FS},i} + C_{\mathrm{FA},i}}{n_{\mathrm{opp},i}}
$$

across three normalized, non-monetary operational archetypes:
- **Scenario A — Private Passenger EV:** $W = 2.50\;\mathrm{h}$, $p_{\mathrm{unplanned}} = 0.297$ (scaled from empirical `TUMFTM` overnight parking availability), $w_{\mathrm{dt}} = 0.10/\mathrm{h}$, $1.6\;\mathrm{veh\text{-}h/day}$.
- **Scenario B — Depot Fleet EV:** $W = 1.50\;\mathrm{h}$, $p_{\mathrm{unplanned}} = 0.65$, $w_{\mathrm{dt}} = 0.30/\mathrm{h}$, $8.0\;\mathrm{veh\text{-}h/day}$.
- **Scenario C — High-Utilization Fleet EV:** $W = 0.35\;\mathrm{h}$ (`21 min` turnaround; quick `15 min` & res `3 min` fit with zero spillover), $p_{\mathrm{unplanned}} = 0.90$, $w_{\mathrm{dt}} = 0.75/\mathrm{h}$, $14.0\;\mathrm{veh\text{-}h/day}$.

---

## 3. High-Utilization Fleet Outcomes & Break-Even Boundaries (`EV_DOWNTIME_BREAKEVEN_BOUNDARIES.csv`)

*(EC-SSM Scenario C normalized operational cost & exact closed-form break-even $w_{\mathrm{dt}}^\star$ relative to downtime-free base cost.)*

| Cohort | `Fixed-T` Tot (Unavail h) | `Val-Static` Tot (Unavail h) | `MK-RCS v1` Tot (Unavail h) | **`MK-RCS v2` Tot (Unavail h)** | High-Util Dominance / Break-Even $w_{\mathrm{dt}}^\star$ |
|---|---|---|---|---|---|
| `JU325` | 0.583 (22.5 h) | 0.425 (16.0 h) | 0.381 (16.3 h) | **0.379** (16.3 h) | `MK-RCS v2` **strictly dominates for all $w_{\mathrm{dt}} \ge 0$** vs Fixed-T, Val-Static, and v1 |
| `MIT` | 0.490 (25.3 h) | 0.534 (32.5 h) | 0.267 (9.1 h) | **0.253** (13.6 h) | `v2` **strictly dominates for all $w_{\mathrm{dt}} \ge 0$** vs Fixed-T & Val-Static; beats v1 for $w_{\mathrm{dt}} < 0.891/\mathrm{h}$ |
| `NASA` | 0.530 (38.3 h) | 0.368 (42.5 h) | 0.362 (43.1 h) | **0.349** (42.6 h) | `v2` **strictly dominates for all $w_{\mathrm{dt}} \ge 0$** vs Fixed-T, Val-Static, and v1 |
| `XJTU` | 0.514 (29.4 h) | **0.465** (32.7 h) | 0.531 (37.6 h) | 0.490 (35.0 h) | Beats `Fixed-T` for $w_{\mathrm{dt}} < 0.973/\mathrm{h}$ and beats v1 for all $w_{\mathrm{dt}} \ge 0$; `Val-Static` (`VOI`) dominates passive-only |
| `CALCE` | **0.828** (29.5 h) | 1.171 (80.3 h) | 1.192 (82.2 h) | 1.175 (80.8 h) | `Fixed-T` wins for $w_{\mathrm{dt}} > 0.328/\mathrm{h}$ due to high active RPT rate on small $N=18$ cohort |

![Stage 4 Operational Economics](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_4_ev_ops/STAGE_4_EV_OPERATIONAL_ECONOMICS.png)
