# Model Audit: Domain Adaptation & LODO Transfer (`DomainMultiTask`, `CrossDomainRNN`)

**Implementations Audited:** [`phase2/models.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase2/models.py), [`phase3/models.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase3/models.py), [`phase3/train.py`](file:///D:/Battery%20datasett/EV_ACCELERATOR_PROJECT/phase3/train.py)

---

## 1. Domain Adaptation Mechanisms Implemented

1. **Gradient Reversal Layer (`phase3/models.py:8-20` `class _Reverse` + `domain_head`):**
   - Applies gradient reversal (`-reversal_weight * grad`) into a 2-layer domain classifier (`hidden -> 96 -> GELU -> Dropout -> 3`).
   - During `train_base`, `reversal_weight` schedules gradually up to `0.03` (`domain_weight=0.03`).
   - **Critical Gap:** No ablation (`domain_weight = 0.0` vs `0.03`) was run anywhere in `phase3_research`! Therefore there is **zero experimental evidence** proving DANN reversal improves cross-lab transfer (`MISSING_EVIDENCE`).
2. **Few-Shot Target Adaptation (`phase3/train.py:90-104`, `adapt()`):**
   - Splits 20% of held-out target source cells as `target_adapt`, **freezes** `model.curve` and `model.temporal`, and updates only linear heads (`soh_head`, `rul_head`, `domain_head` — though `domain_head` gets zero gradient in `adapt()`) for `12` epochs at `lr=3e-4` with **no validation early stopping**.
   - Keeping the LSTM/CNN feature extractor frozen means if target-source features occupy an uncalibrated feature/scaling regime (such as CALCE `voltage_mean ~ 3.85V` vs MIT `3.10V` or unit-mismatched `charge_duration_s`), linear output heads alone have limited capacity to re-map internal representations — which helps explain why `lodo_CALCE` only moves from `0.3736` zero-shot MAE to `0.3533` few-shot MAE (`LSTM`), whereas `lodo_MIT` improves strongly from `0.0592` to `0.0238`.
3. **Domain Separability vs Domain Invariance (`VERIFIED_FACT`):**
   - Even when the 3 availability masks are removed, a linear `LogisticRegression` classifier distinguishes `CALCE`/`MIT`/`XJTU` at **`100.00%` accuracy** (`audit_phase6_to_9_summary.json`), driven by 60x time-unit mismatches (`charge_duration_s`), constant source-specific columns (`qdlin_min = 0.0` on XJTU), and distinct nominal voltage plateaus (LFP 3.1V vs LCO/NCM 3.8V).
   - Ablation on masks (`no_masks` vs `masks` across 5 seeds): removing masks actually **improved** mean zero-shot MAE on MIT (`0.0537` vs `0.0592`), slightly degraded CALCE (`0.4272` vs `0.3736`), and left XJTU virtually unchanged (`0.0820` vs `0.0816`).
