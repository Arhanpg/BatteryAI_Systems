# Full Forensic Audit Register

## Purpose

This directory is the Git-friendly entry point for the forensic record of the
`D:\Battery datasett` corpus.  It deliberately does **not** copy raw datasets
into Markdown.  The original files are the lossless record; their locations,
sizes, hashes (where collected), member paths, and schemas are the auditable
evidence.

Copying raw values into Markdown would be both lossy in practice and
incompatible with the repository constraints: this root contains 46,462 files
and 35,936,260,991 bytes (about 35.94 GB).  A lossless Markdown duplication
would exceed the requested 100 MB combined limit by more than 359 times before
Markdown formatting overhead.  No raw file is deleted, transformed, or
silently excluded by this register.

## Root corpus snapshot

Snapshot reviewed on 2026-12-01 (local workspace):

| Root item | Files | Bytes | Role / contents |
|---|---:|---:|---|
| `EV_ACCELERATOR_PROJECT` | 2,081 | 15,133,899,351 | Research code, phase outputs, tests, reports, reproducibility records, and local model artefacts. |
| `MIT Standford` | 7 | 6,282,050,981 | Downloaded MIT/Stanford and related source archives. |
| `EV_Battery_Feature_Pipeline_Package` | 44,143 | 4,938,917,914 | Local Python environment and feature-pipeline package; the virtual environment is not suitable for Git. |
| `University of maryland` | 91 | 3,997,500,240 | CALCE source ZIP archives. |
| `XJTU Dataset` | 5 | 2,897,006,918 | XJTU and related downloaded archives. |
| `EV_BATTERY_PIPELINE_OUTPUT` | 10 | 1,021,512,073 | Earlier pipeline output artefacts. |
| `Battery dataset opensource code` | 11 | 898,395,185 | Downloaded open-source code/archive material. |
| `EV_BATTERY_PIPELINE_OUTPUT.zip` | 1 | 751,888,016 | Archived pipeline output. |
| `BATTERY_DATA_AUDIT.yaml` | 1 | 11,212,517 | Machine-readable historical audit. |
| `BATTERY_DATA_AUDIT.yaml.md` | 1 | 1,377,259 | Human-readable historical dataset/code audit. |
| `Tattva logo.png` | 1 | 779,339 | Project image asset. |
| `private_reports` | 5 | 774,960 | Private report material; do not add to a public repository without review. |
| `EV Battery Startup Market Validation (1).pdf` | 1 | 216,090 | Market-validation document. |
| `EV_BATTERY_PIPELINE_OUTPUT_REBUILT` | 4 | 213,302 | Rebuilt pipeline outputs. |
| `BatteryAI_Systems_remote_inspect` | 67 | 146,190 | Remote repository inspection material. |
| `EV_Battery_Feature_Pipeline_Package (1)` | 4 | 141,534 | Secondary package copy. |
| `EV_BATTERY_PIPELINE_REBUILD_V2` | 25 | 98,474 | Rebuild scripts/configuration. |
| `EV_Battery_Dataset_Auditor_Package` | 3 | 72,590 | Dataset auditor package. |
| `ev_battery_recursive_to_csv (1).py` | 1 | 58,058 | Data-conversion source file. |

The table accounts for the corpus snapshot above; minor files below the table
threshold are retained in the workspace and are covered by the inventory
manifests below.

## Evidence chain

The following versioned files provide the detailed, reproducible evidence.  A
reviewer should use them rather than a copied Markdown data dump.

| Evidence | What it records |
|---|---|
| `../BATTERY_DATA_AUDIT.yaml.md` | Historical recursive audit: 3,447 artifacts including archive members, schemas, code/config inspection, risks, and provenance notes. It intentionally omits raw values. |
| `../outputs/research/measurement_semantics_v2/manifests/source_archive_manifest.csv` | Source archive path, SHA-256, byte size, cited source URL/DOI, and readability status. |
| `../outputs/research/measurement_semantics_v2/manifests/source_member_manifest.csv` | ZIP-member paths, member sizes, source/cell candidates, duplicate flags, and identity-review status. |
| `../outputs/research/measurement_semantics_v2/manifests/identity_evidence_manifest.csv` | Raw-member-level identity evidence and continuation candidates. |
| `../outputs/research/measurement_semantics_v2/manifests/duplicate_content_audit.csv` | Exact-content duplicate candidates; it does not authorize data deletion. |
| `../outputs/research/measurement_semantics_v2/audit/gate1_1_identity_evidence_report.md` | Gate 1.1 findings and explicit limits of physical-cell identity claims. |
| `../outputs/research/data_integrity/raw_source_audit/raw_source_audit.json` | Earlier source/protocol audit result. |
| `../outputs/research/reproducibility/repository_inventory.json` | Repository-level reproducibility inventory. |
| `../reports/initial_repository_audit.md` | Repository audit narrative. |

## Review conclusions

1. The repository contains a substantial, traceable public-lab battery-data
   research workflow, not a field-validated OEM pack dataset.
2. Archive/member hashes and paths can establish local file provenance.  They
   cannot alone prove that files from separate CALCE campaigns are the same
   physical cell or a valid continuation.
3. Exact duplicate candidates must remain retained and flagged until a source
   protocol decision is documented; they must not be silently removed.
4. Generated large model/data artefacts, virtual environments, raw datasets,
   and multi-gigabyte dumps must remain outside ordinary Git history.  They can
   be shared through an external archival store with checksums if required.
5. The existing `.gitignore` already excludes the two multi-gigabyte local
   research dumps and selected regenerable exploratory CSVs.  This is correct
   for GitHub reliability and does not discard the local evidence.

## What may be committed

Safe, reviewable material for GitHub includes source code, tests, small JSON,
CSV manifests, Markdown reports, experiment configurations, compact metrics,
and this register.  Before committing any file under `private_reports`, raw
data directories, model checkpoints, virtual environments, ZIP archives, or
files larger than GitHub's 100 MB normal-file limit, perform a separate
licensing/privacy/reproducibility review.

## Integrity statement

This register is an index and interpretation layer, not a replacement for raw
data.  It makes no claim that every raw row has been transcribed into Markdown,
because such a claim would be false under the stated size constraint.  The
manifest paths, hashes, and raw member names permit a reviewer to locate and
verify every inventoried source artifact without data loss.
