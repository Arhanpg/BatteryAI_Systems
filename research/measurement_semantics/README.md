# Measurement Semantics v2 — Gate 0, Gate 1/1.1, Gate 1.2, and exploratory Gate 2

This package performs a non-destructive provenance audit for the v2 research
direction. It does **not** change historical Phase 1 outputs, construct new
SOH labels, alter splits, classify measurement events, or train models.

Run in order:

```powershell
& $py -m research.measurement_semantics.preflight --data-root 'D:\Battery datasett'
& $py -m research.measurement_semantics.provenance --data-root 'D:\Battery datasett'
& $py -m research.measurement_semantics.identity_evidence --data-root 'D:\Battery datasett' --primary-relevant-only
& $py -m research.measurement_semantics.validate
& $py -m unittest tests.test_measurement_semantics_gate1 -v
```

Outputs are isolated below `outputs/research/measurement_semantics_v2/`.
The Gate 1 report is expected to stop at `STOP_FOR_HUMAN_REVIEW`: archive and
member traceability alone cannot verify a physical battery identity.

The exploratory Gate 2 command is safe to run after Gate 1.1, but its outputs
are explicitly provisional and must not be used to construct v2 labels or
train models:

```powershell
& $py -m research.measurement_semantics.classify_events
& $py -m unittest tests.test_measurement_semantics_exploratory -v
```

Gate 1.2 creates an auditable template for an actual reviewer; it does not
automatically verify identities:

```powershell
& $py -m research.measurement_semantics.identity_review
```

Gate 2.1 begins with raw CALCE workbook V/I/time reconstruction. It is
exploratory and does not authorize labels or training:

```powershell
& $py -m research.measurement_semantics.reconstruct_raw_events `
  --data-root 'D:\Battery datasett' --sources CALCE
& $py -m unittest tests.test_measurement_semantics_gate12_raw -v
```
