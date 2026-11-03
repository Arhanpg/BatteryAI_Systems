# Phase 1 - research-grade multi-source feature pipeline

This is the data-foundation phase of BatteryTrust AI. It processes **all three
required source families** and fails if any source yields no usable cell:

- CALCE cycling studies (`CS2`, `CX2`, and `A123` archives)
- MIT/Stanford Severson batch data (`archive.zip`)
- XJTU cycling batches (`drive-download*.zip`)

It writes a resumable, provenance-preserving dataset. It does not train a model.

## Output contract

`outputs/phase1/` contains:

- `inventory.csv` - every archive member discovered, including skipped members and reasons.
- `schema_manifest.json` - observed source schemas and extraction configuration.
- `parts/<source>/<cell>.parquet` - one cleaned, feature-rich cycle table per cell; enables safe resume.
- `cell_metadata.csv`, `split_assignment.csv`, `model_ready_all_sources.parquet`.
- `feature_dictionary.csv`, `quality_report.json`, and `run_manifest.json`.

The model-ready table includes native features, missingness masks, labels, source and
protocol identifiers, and a cell-wise train/validation/test assignment.  It deliberately
does **not** fit a scaler on all data. Downstream training must fit normalization only on
`split == train`.

## Install

```powershell
..\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe -m pip install -r requirements-phase1.txt
```

## Full run

```powershell
..\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe run_phase1.py `
  --root 'D:\Battery datasett' `
  --output 'D:\Battery datasett\EV_ACCELERATOR_PROJECT\outputs\phase1' `
  --work-dir 'D:\Battery datasett\EV_ACCELERATOR_PROJECT\work' `
  --all-sources --resume
```

The MIT archive contains multi-gigabyte MATLAB v7.3 members. The pipeline extracts
**one member at a time** into `--work-dir`, processes it, writes per-cell parts, and
deletes the temporary member. Ensure the work drive has at least 5 GB free. Do not
put the work directory inside the raw dataset directories.

## GPU note

Feature extraction is dominated by ZIP decompression, Excel/MATLAB parsing, and disk
I/O; an RTX 3050 will not materially accelerate those steps. GPU is reserved for Phase 2
model training. This pipeline avoids a fake GPU dependency and uses deterministic CPU
numerics. It records hardware configuration for reproducibility.

## Scientific guardrails

- A cell is never split across train/validation/test.
- CALCE workbook order is determined by instrument timestamps, not filename order.
- CALCE file-boundary capacity counters are reconstructed per file/cycle.
- SOH is reported both relative to early-cycle baseline and, where verified, nominal capacity.
- `RUL` is only populated after observed EOL; otherwise it remains null rather than invented.
- Signals absent from a source stay null with an explicit `*_available` mask.
- Public lab cells are not evidence of real two-wheeler pack fault localization.
