# Measurement Semantics v2 — Gate 0–1

This package performs a non-destructive provenance audit for the v2 research
direction. It does **not** change historical Phase 1 outputs, construct new
SOH labels, alter splits, classify measurement events, or train models.

Run in order:

```powershell
& $py -m research.measurement_semantics.preflight --data-root 'D:\Battery datasett'
& $py -m research.measurement_semantics.provenance --data-root 'D:\Battery datasett'
& $py -m research.measurement_semantics.validate
& $py -m unittest tests.test_measurement_semantics_gate1 -v
```

Outputs are isolated below `outputs/research/measurement_semantics_v2/`.
The Gate 1 report is expected to stop at `STOP_FOR_HUMAN_REVIEW`: archive and
member traceability alone cannot verify a physical battery identity.
