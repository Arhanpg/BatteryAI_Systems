# WLTP Pack Capacity-Check Label & Feasibility Audit (Step 5.3 Gate)

**Audit Table:** [WLTP_PACK_CAPACITY_AUDIT_TABLE.csv](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_5_wltp_pack/WLTP_PACK_CAPACITY_AUDIT_TABLE.csv)  
**Feasibility Gate Verdict:** **`LIMITED_TO_BRANCH_IMBALANCE_CASE_STUDY` (Full-Pack EOL Replay `NOT_SUPPORTED`; Branch-Minimum Exploratory Case Study `SUPPORTED` on `Cycles 125–406`)**

---

## 1. Block-by-Block Capacity-Check Screening (`139` Discharge Blocks -> `69` Valid Complete Checks)
Applying strict physical discharge completeness rules (`v_start >= 48.0 V`, cutoff `v_min <= 39.2 V` or `v_cell_min <= 3.05 V`, `I_med <= -0.5 A`, contiguous `duration >= 2.5 h`) yields:
- **`69` Valid Complete Capacity-Check Discharges** spanning **`Cycles 125–406`** (`duration = 4.46–4.59 h`, pack sum `ah_dis_branch_sum = 7.86–8.63 Ah`).
- **`70` Rejected / Partial Blocks (`Cycles 1–124` & embedded snippets):**
  - `35` blocks aborted early before reaching pack cutoff (`vmin = 40.2–41.9 V`, all labeled `_partial_data`).
  - `35` blocks exhibited net positive/charge current or `<1.3 h` truncated fragments (`non_discharge_current`).

---

## 2. Critical Label Limitations Prevent Pack-EOL or Individual Cell Claims
1. **Zero Cell-Level Capacity Labels:** Because `12` series cells share a single branch current `I_b(t)`, individual cell discharge capacities cannot be measured independently. We NEVER synthesize 36 cell SOH labels.
2. **Mid-Campaign Cutoff Voltage Change (`Cycle 246`):** For `Cycles 125–245` (`30` valid checks), capacity discharges terminate at `38.4 V`. Starting at **`Cycle 246` (`39` valid checks through `406`)**, lower discharge cutoff drops to **`36.0 V`**, releasing additional end-of-discharge Ah and inflating pack-sum relative capacity (`0.969` early vs `1.013–1.083` after Cycle 246; overall `soh_branch_sum` correlation with cycle count is `r = +0.032`). Pack-sum capacity never falls below **`0.922`**, so **pack-level EOL (`0.80` or `0.85`) is never reached**.
3. **Masking Parallel-Branch Weakening:** While pack sum stays flat (`~1.0`), **parallel branch imbalance widens steadily**: Branch `P3` fades/delivers progressively less (`soh_min_branch` correlates **`r = -0.384`** with cycle number and **`r = -0.382`** with pre-check dynamic `ΔV_cell,max`), dipping below **`0.85`** on **`28 / 69` (`40.6%`)** valid checks (`19 / 69` below `0.80`) as healthier Branch `P2` picks up load.

---

## 3. Honest Gate Decision
- We **DO NOT** claim pack-level EOL detection (`h <= 0.80`) or 36-cell diagnostic scheduling validation.
- We **DO** satisfy Step 5.4/5.5 transparently as an exploratory **Single-Pack Retrospective Branch-Imbalance Case Study (`Cycles 125–406`, `N=1` pack)** on weakest-branch SOH (`soh_min_branch <= 0.85`), comparing causal exposure-only vs pack-aware scheduling without overclaiming counterfactual causality.
