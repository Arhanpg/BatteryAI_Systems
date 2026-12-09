# Dataset Provenance, Licences, and Integrity Manifest

**Study:** IEEE TTE Offline Strengthening Programme (`TTE_OFFLINE_STRENGTHENING_V1_2026_12_08`)  
**Machine-Readable Manifests:** [data_manifest.json](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_1_data_audit/data_manifest.json), [sha256_manifest.csv](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_1_data_audit/sha256_manifest.csv)  
**Zero Pooling:** Five battery-cell cohorts remain strictly separated due to chemistry, operational protocol, diagnostic action definitions, and health threshold (`0.80` vs `0.85`).

---

## 1. Cohort Summary, Citations, Licences, and Local Raw Status

| Cohort | Cells (Epochs) | Threshold | Citation & Public Source | Licence & Reuse Terms | Local Raw Archive Status |
| --- | ---: | ---: | --- | --- | --- |
| **`JU325_JOULE_RPT`** | 180 (9,306) | 0.80 | Stanford Long-Term Calendar Aging Dataset, Chueh & Onori et al. (*Joule*), DOI: `10.17605/OSF.IO/JU325` (`https://osf.io/ju325/`) | OSF Public Repository (no custom OSF node licence attached; academic citation & OSF terms required; raw JSONs kept outside Git) | `D:\Battery datasett\MIT Standford\ju325-osfstorage-archive.zip` (`1,698,119,378 B`, `sha256=b8932eb1430d0df677583cdb0f17bd94f58c62c4e558e75e637e5a5b3bcfae35`) — **PRESENT & INTACT** |
| **`MIT_CHARGE_QUICK`** | 141 (8,052) | 0.80 | Severson et al., *Nature Energy* 4, 383–391 (2019); Attia et al., *Nature* 578 (2020); TRI `https://data.matr.io/1` | **CC BY 4.0** (attribution required; raw `.mat` files kept outside Git) | **RAW `archive.zip` ABSENT ON DISK** (truncated `1.37 GB` `work/080e9bc874f10386_2018-02-20...mat`, `sha256=ea417c63...`); intact Layer B LFS `model_ready_all_sources.parquet` (`190,457,694 B`, `sha256=46a59682...`) & 141 `parts/MIT/*.parquet` |
| **`NASA_PCOE`** | 23 (1,965) | 0.80 | NASA Ames PCoE Prognostics Data Repository (`https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/#battery`) | U.S. Government Work / CC BY 4.0 public mirrors (attribution, no warranty; raw zips kept outside Git) | `D:\Battery datasett\Battery dataset opensource code\Nasa-Battery-main.zip` (`215,439,432 B`, `sha256=712b1adaa170dc7d2749d5ade32b90e2275cb0515d110500609dc26a7997e368`) — **PRESENT & INTACT** (`23` single-temp cells of `34` raw) |
| **`XJTU_NCM`** | 55 (3,618) | **0.85** | Wang et al., *Nature Communications* 15, 4332 (2024), DOI: `10.5281/zenodo.10963339` | **CC BY 4.0** (attribution required; raw `.zip` archives kept outside Git) | `drive-download-20260902T190928Z-1-001.zip` (`1,768,122,031 B`, `sha256=209903b2...`) & `-002.zip` (`668,663,143 B`, `sha256=5cd03d46...`) — **PRESENT & INTACT** |
| **`CALCE_LCO`** | 18 (1,185) | 0.80 | Center for Advanced Life Cycle Engineering (CALCE), Univ. of Maryland (`https://calce.umd.edu/data`) | Free academic/research use with attribution; bulk raw redistribution restricted (kept strictly outside Git) | `91` ZIP archives in `D:\Battery datasett\University of maryland\` verified intact in `data_v2/raw_manifests/raw_sources_manifest.csv` (`4` corrupted quarantined, `CX2_32` excluded) |

---

## 2. Planned External Phase 5 Dataset (Strictly Audited Before Use)
- **Dataset:** *Lithium-Ion Battery Pack Cycling Dataset with CC-CV Charging and WLTP/Constant Discharge Profiles* (*Scientific Data*, CORA Research Data Repository, DOI: `10.34810/DATA2395`, `https://dataverse.csuc.cat/dataset.xhtml?persistentId=doi:10.34810%2Fdata2395`).
- **Topology & Licence Caution:** Single physical battery test bench (`3` parallel branches $\times$ `12` series Panasonic NCR18650B cells = `36` voltage channels, `72` temperature channels, `3` branch current channels). Kept strictly separate from the `5` cell cohorts; Phase 5 will first execute a standalone capacity-label feasibility & licence audit before deciding whether replay is scientifically supportable.

---

## 3. Repository Redistribution & Git Storage Policy
- **Raw External Archives:** All large `.zip` / `.mat` / `.json` raw datasets remain externally at `D:\Battery datasett\` and are NEVER committed to GitHub.
- **LFS Assets:** Legacy Phase 1 `outputs/phase1/model_ready_all_sources.parquet` and `.csv` are tracked via `.gitattributes` Git LFS.
- **Processed `data_v2/` Tables:** Compact cleaned Parquet tables (`0.17–19.3 MB`) and reproducibility manifests (`< 2 MB`) are versioned with SHA-256 hashes in [sha256_manifest.csv](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments/phase_1_data_audit/sha256_manifest.csv).
