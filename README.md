# BatteryAI Systems

BatteryAI Systems is an end-to-end EV battery-health engineering project built
for the AI Accelerator Architectures course. It turns CALCE, MIT, and XJTU public
laboratory battery sources into a reproducible pipeline for State of Health (SOH),
Remaining Useful Life (RUL), uncertainty-aware decisions, hardware-aware
deployment evaluation, a local API, and shadow-pilot readiness.

## Seven completed phases

- **Phase 1:** extraction, cleaning, labels, 40 deployable physical features,
  128-point voltage curves, and battery-cell-disjoint splits.
- **Phase 2:** Ridge, PCR, GRU, hierarchical curve-aware, and domain multi-task
  model benchmarks.
- **Phase 3:** cross-domain LSTM/GRU testing, uncertainty calibration, and the
  all-source LSTM foundation checkpoint.
- **Phase 4:** partial-telemetry robustness, OOD detection, abstention, action
  policy, and signature hypotheses.
- **Phase 5:** CPU/GPU FP32, GPU FP16, CPU dynamic INT8, pruning, ONNX export,
  and held-out deployment comparison.
- **Phase 6:** FastAPI model routing, SQLite audit storage, and fleet endpoints.
- **Phase 7:** OEM/fleet intake template, telemetry data contract, and a
  shadow-pilot readiness package.

## Repository map

```text
phase1/ ... phase7/     Implementation modules
outputs/                Checkpoints, metrics, predictions, and reports
output/pdf/             Engineering reports generated from saved artifacts
run_phase*.py           Phase entry points
requirements-*.txt      Phase-specific dependencies
```

## Deployment result

For complete telemetry, the measured candidate is the foundation LSTM on RTX
3050 GPU FP16: 147,655 parameters, 294.4 KiB serialized state, 0.86 ms online
latency, 1.38 percentage-point SOH MAE, and 46.39-cycle RUL MAE. The Phase 6 API
routes incomplete telemetry to the partial-robust model.

## Current limits

This repository uses public laboratory-cell data. It is not evidence of direct
compatibility with all OEM battery packs, component-level fault diagnosis, safety
certification, warranty automation, or field validation. Deployment requires
authorized BMS/CAN telemetry, customer-specific calibration, verified outcomes,
and a controlled shadow pilot.

---

## Project claim

This is a **hardware-aware battery-health deployment study**, not a claim that lab
cells are production two-wheeler telemetry.  It trains a common GRU/LSTM SOH
workload from all three supplied source families and compares FP32, dynamic INT8,
and magnitude-pruned variants on CPU.  The deployable candidate is then exported
to ONNX for TensorRT / NPU compilation experiments when that hardware is available.

## Data contract

The run is rejected unless all three local families are present:

| Source | Folder | Target |
| --- | --- | --- |
| CALCE | `University of maryland` | normalized per-cell discharge capacity |
| MIT/Stanford | `MIT Standford` | normalized `batch.summary.QDischarge` capacity |
| XJTU | `XJTU Dataset` | normalized `summary.discharge_capacity_Ah` |

Cells - not cycle rows - are split into train/validation/test.  Every source is
kept as a source/protocol field, and all capacities are normalized to each cell's
first usable cycles.  This prevents the different nominal capacities from becoming
the prediction target.

## Run

Use the existing local virtual environment after installing the project requirements:

```powershell
cd 'D:\Battery datasett\EV_ACCELERATOR_PROJECT'
..\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe train_accelerator.py --root 'D:\Battery datasett' --all-sources --architecture gru
```

MIT is stored as four large MATLAB-v7.3 members in `archive.zip`.  The script
extracts each member one at a time into `work/`, processes it, then removes it; do
not interrupt it while it is processing a member.  The first full run is expected
to take hours and needs substantial free disk space for one extracted MIT member.

## Course deliverables

1. Reproducible all-source data manifest and cell-wise splits.
2. FP32 LSTM/GRU baseline plus accuracy, model-size, and latency measurements.
3. Dynamic INT8 and magnitude-pruning ablations.
4. A deployment report containing the Pareto plot and an ONNX handoff for GPU/NPU.

The recommended thesis is: **for cross-protocol battery SOH inference, how much
accuracy can be retained while moving a recurrent model from FP32 to resource-
constrained accelerator-friendly forms?**

## Scientific limits

Do not market this as validated component-level fault identification or a real
two-wheeler battery-passport product.  The supplied sources are laboratory-cell
studies and require field/CAN telemetry for that claim.
