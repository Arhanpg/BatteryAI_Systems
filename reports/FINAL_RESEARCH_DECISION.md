# Final research decision

## Recommendation: CONDITIONAL GO

## Evidence available
- Data gate: **CONDITIONAL_PASS**.
- Primary five-seed groups complete: **True**.
- Registered completed experiment artefacts: **116**.
- Selected Phase 4 checkpoint: `D:\Battery datasett\EV_ACCELERATOR_PROJECT\outputs\phase4_research\seed55\partial_robust_lstm.pt` (validation RMSE 0.0890).

## Data issues and limitations
- 4,880 records have SOH above 1.30; these remain label-definition review evidence, not silent deletions.
- 16 CALCE A123 protocol records require an explicit characterisation-versus-aging inclusion rationale.
- Eight XJTU Batch-6 cells require raw-source semantic review before cross-domain conclusions are attributed solely to electrochemistry.
- RUL is reported only where EOL is observed; it is not a universal RUL claim for censored cells.
- OOD results are public-source shift screening, not real OEM/fleet OOD proof.
- Deployment results are host laptop CPU/GPU measurements; no MCU/NPU/power/vehicle claim is supported.

## Manuscript decision
The completed experiments support drafting a carefully scoped research manuscript. Before submission, complete the documented raw-source protocol review and either add selective-risk/MCU-proxy studies or clearly omit those claims. Do not describe the work as validated on real EV packs, BMS telemetry, or an MCU unless those measurements are added.
