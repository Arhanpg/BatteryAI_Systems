# Target, Cross-Rate Reference Bridging & Censoring Policy (Gate D)

**Implementation:** [`src_v2/ingest/target_policy.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/ingest/target_policy.py), [`src_v2/ingest/capacity_integration.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/src_v2/ingest/capacity_integration.py)

---

## 1. Signal Sign, Polarity & Independent Trapezoidal Integration

1. **Strict Polarity Contract:** Every XJTU (`.mat`) and CALCE Arbin (`.xlsx`/`.xls`) source follows verified `NEGATIVE_DISCHARGE` polarity ($I_{\text{dis}}(t) = \max(-I(t), 0)$).
2. **Independent Capacity Integral:** For every monotonic sub-segment after splitting timestamp resets ($\Delta t \le 0$ in XJTU `relative_time_min`) and step boundaries:
   $$
   Q_{\text{int,dis}} = \frac{1}{3600} \sum_{j: \Delta t_j > 0} \frac{I_{\text{dis},j} + I_{\text{dis},j+1}}{2}\,\Delta t_j.
   $$
3. **Arbin Cumulative Counter Fix:** Historic v1 ingestion read cumulative Arbin workbook totals up to `61.7 Ah` (over 50x physical `1.1 Ah`). Stage 1 computes exact step deltas $\Delta Q_{\text{Arbin}} = Q_{\text{step},\text{end}} - Q_{\text{step},\text{start}}$ AND flags any discrepancy $>1.0\%$ against trapezoidal integration (`capacity_integration_qc_flags.csv`).

---

## 2. Canonical Protocol Reference $P_0$ & Same-Cell Cross-Rate Bridge

- **Canonical XJTU Reference ($P_{0,\text{XJTU}}$):** `1.0C` (`-2.0 A`) constant-current full discharge to `2.5 V` (`event_code = 0`).
- **Same-Cell Bridge (`XJTU Batch-3`):** Batch-3 cells cycle periodically through $\{0.5, 1.0, 2.0, 3.0, 5.0\}\,\mathrm{C}$ on the **same physical cell**. Pairing adjacent cycles within $\pm 5$ cycles of each `1.0C` checkup fits training-fold rate offsets $\delta_r = \operatorname{median}\bigl(Q(C=r) - Q(C=1.0)\bigr)$ to convert non-canonical `event_code = 1` anchors (e.g., `Batch-6` `0.5C` checkups) onto canonical `q_ref_p0_ah` without distorting model training.
- **CALCE Reference ($P_{0,\text{CALCE}}$):** `0.5C` discharge (`-0.55 A` CS2 / `-0.675 A` CX2) to `2.7 V` (`Q_nom = 1.10 / 1.35 Ah`).
- **Prohibition:** Partial operational discharges ($e \in \{2, 3, 4\}$) NEVER populate `q_ref_p0_ah` (`NaN`), never become pseudo-labels via offline interpolation, and enter estimation purely via $h_e(\mathbf{x}_k, \mathbf{u}_k)$.

---

## 3. Strictly Censoring-Aware EOL Definition

- **Rule:** End-of-Life (`observed_eol = True`) occurs at the first canonical (`e = 0`) diagnostic anchor initiating **5 consecutive canonical anchors** with $\text{SOH}_{\text{ref}} = Q_{\text{ref},P_0} / Q_{\text{ref},0} \le 0.80$.
- **Right-Censoring Preservation:** Any cell whose consecutive canonical trail never reaches 5 consecutive $\le 0.80$ observations retains `observed_eol = False`, `eol_event_seq_index = NaN`, and explicit `termination_code` (`RIGHT_CENSORED` or `NO_CANONICAL_ANCHORS`). Pseudo-RUL $= 0$ imputation is **strictly forbidden**.
