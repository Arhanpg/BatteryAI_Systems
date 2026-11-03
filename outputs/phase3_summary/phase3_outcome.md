# Phase 3 outcome

## Best SOH result by protocol

### Zero-shot

- CALCE: LSTM SOH MAE 0.2758, RUL MAE 222.6 cycles, 95% coverage 92.4%.
- MIT: LSTM SOH MAE 0.0409, RUL MAE 196.8 cycles, 95% coverage 100.0%.
- XJTU: LSTM SOH MAE 0.0832, RUL MAE 218.9 cycles, 95% coverage 84.0%.

### Few-shot adaptation

- CALCE: GRU SOH MAE 0.2967, RUL MAE 74.2 cycles, 95% coverage 100.0%.
- MIT: GRU SOH MAE 0.0226, RUL MAE 163.0 cycles, 95% coverage 100.0%.
- XJTU: LSTM SOH MAE 0.0783, RUL MAE 156.2 cycles, 95% coverage 100.0%.

## Decision

- Phase 3 execution is complete: all 12 specified experiments produced metrics.
- A single universal cross-domain model was not established. Treat few-shot results as a labelled-customer-pilot simulation, not zero-telemetry deployment proof.
- Do not progress any model to automated safety or warranty decisions without real pack telemetry and calibrated field validation.