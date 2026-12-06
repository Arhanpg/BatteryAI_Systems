# Lossless Forensic Markdown Export Runbook

## What the generator preserves

`scripts/create_forensic_markdown.py` makes a resumable Markdown export of a
chosen directory tree.

- Every processed file is SHA-256 hashed and written as canonical Base64
  segments in Markdown. This is lossless for every file type, including `.mat`,
  `.xlsx`, `.csv`, model checkpoints, images, and opaque binaries.
- `.mat` files additionally receive MATLAB variable/dataset metadata whenever
  SciPy or HDF5 support is available. The canonical Base64 records retain all
  original MATLAB data even if semantic parsing is unavailable.
- Text/source files additionally receive readable UTF-8-with-surrogateescape
  renderings.
- ZIP files receive member-path, byte-size, and CRC manifests. With
  `--expand-archives`, each member is also written as a lossless Base64 record.
- `forensic_manifest.csv` maps every source path and SHA-256 to Markdown parts.
- `EXPORT_SUMMARY.json` and standard output report the final Markdown and
  manifest locations.

The exporter intentionally writes outside the Git checkout. A full export can
be larger than the source corpus because Base64 and readable text add overhead.

## Preflight

```powershell
cd 'D:\Battery datasett\EV_ACCELERATOR_PROJECT'
$py = 'D:\Battery datasett\EV_Battery_Feature_Pipeline_Package\.venv\Scripts\python.exe'

& $py -B .\scripts\create_forensic_markdown.py `
  --root 'D:\Battery datasett' `
  --output 'E:\BatteryAI_FULL_FORENSIC_EXPORT' `
  --max-part-mib 32 `
  --binary-block-mib 18 `
  --include-git `
  --expand-archives `
  --exclude 'D:\Battery datasett\FULL_FORENSIC_AUDIT_EXPORT_SMOKE' `
  --dry-run
```

Choose an output drive with at least the `estimated_required_bytes` printed by
the preflight. Do not put the export inside a source directory that is being
exported.

## Full export

```powershell
& $py -B .\scripts\create_forensic_markdown.py `
  --root 'D:\Battery datasett' `
  --output 'E:\BatteryAI_FULL_FORENSIC_EXPORT' `
  --max-part-mib 32 `
  --binary-block-mib 18 `
  --include-git `
  --expand-archives `
  --exclude 'D:\Battery datasett\FULL_FORENSIC_AUDIT_EXPORT_SMOKE'
```

For an interrupted export, rerun exactly the same command with `--resume`.

```powershell
& $py -B .\scripts\create_forensic_markdown.py `
  --root 'D:\Battery datasett' `
  --output 'E:\BatteryAI_FULL_FORENSIC_EXPORT' `
  --max-part-mib 32 `
  --binary-block-mib 18 `
  --include-git `
  --expand-archives `
  --exclude 'D:\Battery datasett\FULL_FORENSIC_AUDIT_EXPORT_SMOKE' `
  --resume
```

At completion the program prints:

```text
FINAL_MARKDOWN_DIRECTORY=...
FINAL_MANIFEST=...
```

## Smoke test

Before a full run, use a separate temporary output directory:

```powershell
& $py -B .\scripts\create_forensic_markdown.py `
  --root 'D:\Battery datasett' `
  --output 'D:\Battery datasett\FULL_FORENSIC_AUDIT_EXPORT_SMOKE' `
  --max-files 1 `
  --max-part-mib 8 `
  --binary-block-mib 4 `
  --allow-insufficient-space
```
