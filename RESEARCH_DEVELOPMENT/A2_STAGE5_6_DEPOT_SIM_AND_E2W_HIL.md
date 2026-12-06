# Candidate A2 Stage 5 & 6 — Swapping Depot Discrete-Event Simulation & E2W HIL Controller Benchmark

**Source Data:** [stage5_swap_depot_simulation.csv](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_metrics/stage5_swap_depot_simulation.csv), [stage6_hil_benchmark.json](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_metrics/stage6_hil_benchmark.json)  
**Plot:** [fig4_stage5_depot_queue_and_hil.png](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/a2_figures/fig4_stage5_depot_queue_and_hil.png)

> [!WARNING]
> **Cost & Hardware Scope Boundary:** No partner battery-swapping company tariff table or physical 48–72 V E2W hardware testbench exists locally. Stage 5 evaluates three explicitly labeled station sensitivity scenarios (`conservative_low_penalty`, `base_balanced`, `severe_congested_peak`), and Stage 6 reports a software-in-the-loop (HIL) CPU controller timing & safety-interlock benchmark over real cell replay packets.

---

## 1. Stage 5 Discrete-Event Swapping Depot Queue Results (Eq 4)

Coupled fleets ($N=60\text{--}100$ packs, $Q_{\max}=3\text{--}4$ simultaneous diagnostic bays, $7.5\text{--}10.0$ bay-hours/slot, `full_rpt = 3.5 h / 3.2 kWh`, `quick_test = 0.25 h / 0.25 kWh`) evaluated using `ec_ssm` across held-out `MIT_Fleet` and `JU325_Fleet` packs:

| Fleet Pool | Scenario | `fixed_time` Cost / Bay-h / Deferrals | `uncertainty_threshold` Cost / Bay-h / Deferrals | `optimised_maintenance` Cost / Bay-h / Deferrals | `myopic_expected_voi` Cost / Bay-h / Deferrals | `risk_budgeted_dr_vio` Cost / Bay-h / Deferrals | `queue_aware_dr_vio` Cost / Bay-h / Deferrals |
|---|---|---:|---:|---:|---:|---:|---:|
| **MIT** | `conservative_low` (`60` packs) | 0.2690 / 329.0 / 1665 | 0.1942 / 308.0 / 1663 | 0.2043 / 294.0 / 1508 | 0.0826 / 42.0 / 0 | 0.1503 / 276.5 / 31 | **0.0825** / **41.8** / **0** |
| **MIT** | `base_balanced` (`80` packs) | 0.4885 / 329.0 / 2556 | 0.2908 / 308.0 / 2520 | 0.2962 / 301.0 / 2371 | **0.0715** / 102.0 / 10 | 0.1271 / 325.8 / 104 | 0.0780 / **86.0** / **0** |
| **MIT** | `severe_congested` (`100` packs, 3 bays) | 0.6705 / 329.0 / 3456 | 0.4699 / 308.0 / 3396 | 0.4962 / 301.0 / 3240 | 0.0804 / 115.5 / 103 | 0.1173 / 332.8 / 281 | **0.0607** / **107.3** / **47** |
| **JU325** | `conservative_low` (`60` packs) | 0.8421 / 343.0 / 561 | 0.7459 / 336.0 / 1590 | 0.7744 / 287.0 / 803 | 0.4277 / 255.0 / 88 | **0.3734** / 358.5 / 152 | 0.4475 / 265.8 / **3** |
| **JU325** | `base_balanced` (`80` packs) | 1.3862 / 343.0 / 1286 | 1.2160 / 336.0 / 2460 | 1.2232 / 318.5 / 1607 | 0.6638 / 313.0 / 862 | 0.6734 / 369.3 / 924 | **0.4901** / 374.0 / **633** |
| **JU325** | `severe_congested` (`100` packs, 3 bays) | 2.2396 / 343.0 / 1731 | 2.1448 / 336.0 / 3209 | 2.1798 / 322.0 / 2254 | 2.0908 / 305.0 / 1866 | 2.0343 / 353.3 / 1967 | **1.7544** / **305.3** / **1733** |

**Key Coupled-Queue Findings:**
1. **Congestion Collapse of Naive Policies vs Graceful `queue_aware_dr_vio`:** Under `severe_congested_peak` (`100` packs, `3` bays), fixed/threshold policies saturate the diagnostic bays and pile up `3,240–3,456` queue deferrals (`MIT_Fleet`), driving total cost up to `0.470–0.671` and false-safe rates of `1.25%–1.71%`. By shifting low-margin tests onto quick checks (`261` quick vs only `12` full RPTs) via the queue shadow price $\lambda_Q q_t$, **`queue_aware_dr_vio` slashes total station cost to `0.0607` (`-87.1%` vs threshold, `-91.0%` vs fixed_time), cuts bay-hours by `65%–67%` (`107.25 h` vs `308–329 h`), cuts test energy to `103.65 kWh` (vs `281.6–300.8 kWh`), and achieves the lowest false-safe rate (`0.24%`) with only `47` deferrals.**
2. **Station-Level Turnaround Advantage on `JU325_Fleet`:** Even on `JU325`, `queue_aware_dr_vio` beats EVERY single baseline in both `base_balanced` (`0.4901` vs `1.2160–1.3862`, **-60% to -65%**) and `severe_congested_peak` (`1.7544` vs `2.0343–2.2396`, **-16% to -22%**), reducing `JU325_Fleet` false-alarm waste from `25.5%` (`fixed_time`) down to **`1.15%`**.

---

## 2. Stage 6 E2W Embedded BMS HIL Controller Benchmark & 48–72 V Protocol Spec

Implemented in [e2w_hil_interface.py](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/scheduling/e2w_hil_interface.py) (`E2WHILController` + `E2WBMSPacket`) using causal float32/64 scalar math (no heavy deep network required on-pack):

- **Measured CPU Latency (500 timed decisions, `ec_ssm`):**
  - Mean: **`0.131 ms`** (`0.251 ms` P95, **`0.336 ms` P99**, `0.468 ms` max) — passes the **`< 5.0 ms`** embedded BMS/cloud decision budget by **>14× headroom** (`p99 = 0.336 ms`).
- **Deterministic BMS Safety Interlocks Verified:** Hard threshold override (`pack_temp_max_c >= 55.0 °C` or `cell_imbalance_mv >= 120.0 mV`) immediately returns `safety_quarantine` with `safety_override_triggered = True`, independent of probabilistic VOI state.
- **Recommended Physical 48–72 V E2W Bench Readiness Gate (Next Step Before Field Deployment):**
  1. Connect `48 V / 60 V / 72 V` (`13S–20S` LFP/NMC) CAN/UART BMS gateway emitting `E2WBMSPacket` summaries per swap docking event.
  2. Calibrate depot-specific $d_{\text{quick}}$ (10–15 min DCIR + partial $dV/dQ$ window at station charger) vs $d_{\text{full}}$ (3–4 h `0.2C`–`0.5C` reference check) and empirical $\sigma_{\text{quick}}$ from 10–15 paired bench packs before commercial tariff lock-in.
