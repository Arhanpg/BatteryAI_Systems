# Project Overview

This repository contains the completed seven-phase BatteryAI Systems workflow.

## Data and evaluation discipline

The CALCE, MIT, and XJTU sources remain traceable through the pipeline. Battery
cells, rather than individual cycle rows, define the data splits. Missing physical
signals are represented through availability features instead of fabricated values.

## Deployment decision

The Phase 5 comparison selected the foundation LSTM on RTX 3050 GPU FP16 for
complete telemetry. CPU dynamic INT8 reduced serialized model size but was slower
on the measured laptop. The tested unstructured pruning configuration reduced
quality without reducing dense checkpoint size, so it was not selected.

## Product decision

The Phase 6 API routes complete 32-cycle histories to the foundation model and
incomplete histories to the partial-robust model. The Phase 7 package is a
shadow-pilot readiness package only. It does not claim an OEM field pilot or
production validation.

See `outputs/phase3_summary/phase3_outcome.md`, `outputs/phase5/comparison.md`,
and `outputs/phase7/shadow_pilot_report.json` for the detailed saved results.
