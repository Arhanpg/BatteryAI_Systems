# IEEE TTE Version 2 Manuscript Readiness & Publication Specification

**Target Venue:** *IEEE Transactions on Transportation Electrification* (Regular Paper, Double-Column `\documentclass[journal]{IEEEtran}`, 8–10 pages including references, conventional subscription route — zero open-access publication fee)  
**Working Title:** *Regime-Aware Modality-Gated Diagnostic Scheduling for Electric-Vehicle Batteries Under Heterogeneous Telemetry and Safety Constraints*  
**Verified Institutional Affiliation:** Indian Institute of Information Technology Dharwad, Karnataka, India *(Confirm final author list and correspondence details prior to ScholarOne submission.)*  
**LaTeX Draft Artifact:** [`ieee_tte_v2_manuscript.tex`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/RESEARCH_DEVELOPMENT/TTE_OFFLINE_STUDY_V2/ieee_tte_v2_manuscript.tex)  
**Architecture Figure:** [`FIG_1_SYSTEM_ARCHITECTURE_V2.png`](file:///d:/Battery%20datasett/EV_ACCELERATOR_PROJECT/outputs_v2/tte_experiments_v2/stage_6_manuscript/FIG_1_SYSTEM_ARCHITECTURE_V2.png)  
**Final Readiness Verdict:** **READY FOR SUBMISSION PREPARATION (WITH DOCUMENTED EMPIRICAL SCOPE BOUNDARIES)**

---

## 1. Publication Requirement Matrix (V1 Blockers Resolved)

| Requirement | V1 Weakness | Verified V2 Resolution & Exact Evidence | Status |
|---|---|---|---|
| **Core Research Question & Contribution** | Claimed universal `MK-RCS` superiority despite failing on `MIT` & `XJTU` | Repositioned around **Regime-Aware Modality-Gated `MK-RCS v2`**, explaining *when* multi-step risk scheduling helps (`JU325`, `21-pack LOPO`) and autonomously falling back via observable features (`Val-Static`, `1-step VOI`, innovation filter, `1°C` OOD guard) | **Resolved** |
| **Passive `EC-SSM`/`Kalman` MAE Audit** | Flagged as suspected copy-paste defect | Mathematically proved identical open-loop mean propagation (`max |diff| = 3.33e-16`), independent uncertainty (`125/417` differ in `cov95`), closed-loop update divergence (`up to 0.2576`), duplicate `fit()` removed, and regression-tested | **Resolved** |
| **Complete Policy Matrix & Leak-Free Comparators** | Needed full 4-estimator × leak-free comparator + `Val-Static` | Complete `4 × 7 × 5 = 11,676`-cell evaluation; `MK-RCS v2` beats `Val-Static` in `14/20` pairs (`6` Holm-sig wins, `1` loss on `JU325 GPR`) and improves `MIT ec_ssm` (`0.1427 -> 0.0519` at `0.09%` FS) | **Resolved** |
| **Causal Ablations & OOD Robustness** | Needed mechanism isolation beyond one-step VOI | `8`-config ablations `A–H` (`6,672` cells, `70` Holm tests) prove modality, reliability, innovation, and passive fallback gains; `NASA 24°C` shift cut `-84%` (`1.743 -> 0.278`); `11/13` cost scenarios favor `v2`; `quick_unavailable_0pct` fallback gap honestly documented | **Resolved** |
| **EV Operational Economics** | Abstract normalized test fees without vehicle dwell grounding | Grounded in `TUMFTM` 7-BEV (`>72,000 km`, `2,510` stop events) dwell histograms across Private, Depot, & High-Util EV scenarios (`3m/15m` checks fit `63.8%–85.2%` of stops vs `40.6%` full RPT); closed-form break-even downtime tolerance derived with zero fabricated monetary tariffs | **Resolved** |
| **Multi-Pack External Validation** | Only 1 `CORA 3P12S` pack (`57` checks, `96.5%` naive rate) | Added `21` independent packs (`DOI: 10.5281/zenodo.20132842`; `FIELD:Pack_13` honestly excluded): `6` Lab Packs LOPO (`kalman v2 = 0.0716`, `0.00%` FS, `#1`), `15` Field Packs LOPO (`ec_ssm v2 = 0.3024`, `0.00%` FS, `#1`); `CORA` kept separate as `1`-pack case study | **Resolved** |
| **Supervisory Latency Scope & Reproducibility** | Unmatched `5 ms` inner-loop failure; missing `requests`; Windows `CRLF` CI hash mismatch | Re-scoped to supervisory dispatch cadence (`>=15 min`, `P99 = 17.12–19.09 ms <= 50 ms` across all 4 estimators); pinned dependencies; normalized `LF` across both v1 & v2 frozen manifests | **Resolved** |

---

## 2. Two-Column Manuscript Map (Target 9–10 Pages Double-Column IEEEtran)

1. **Title, Abstract & Section I — Introduction (p. 1–1.8):** Fleet battery telemetry heterogeneity, why static schedulers under-test sparse knees or over-test noisy proxies, the revised causal research question, and 5 crisp verifiable contributions.
2. **Section II — Related Work (p. 1.8–2.5):** EV SOH estimation & causal uncertainty (`Severson 2019`, `Attia 2020`, `Gibbs & Candès 2021` ACI), condition-based RPT & sequential BOED differentiation (`Wikner & Lesser 2024`, `Prakash et al. 2027`, `Kröger et al. 2025`), and EV pack/operational telemetry (`Zenodo 20132842`, `CORA DATA2395`, `TUMFTM UDS`, `Liu et al. 2025`).
3. **Section III — System Architecture & Formulations (p. 2.5–4.5):** **Fig. 1** architecture diagram, causal exposure $\Delta D_{i,t}$, action ontology & heteroscedastic observation noise, 4 estimators (including explicit Remark 1 explaining passive `EC-SSM`/`Kalman` equality), QMC path crossing $\rho_H(a)$ + $\mathrm{CVaR}_{0.05}$, primal-dual update, online modality/reliability/innovation/OOD gating, and Algorithm 1 (`MK-RCS v2`).
4. **Section IV — Datasets, Leak-Free Protocol & Operational Grounding (p. 4.5–5.5):** **Table I** (`417` cells across `5` unpooled cohorts, separate `0.80` vs `0.85` thresholds + `21` Zenodo packs [`0.85` vs `0.90`] + `1` CORA WLTP pack), strict inner-fold validation rules for `Val-Static`, `Rand-Tr` (`30` seeds), and `RegimeGateConfig`, plus **Table II** EV dwell archetypes (`TUMFTM`).
5. **Section V — Experimental Results & Mechanism Analysis (p. 5.5–8.5):** **Table III & Fig. 2** (`4 × 7 × 5` matrix, CIs, Holm tests, cohort Pareto frontiers), **Fig. 3** (A–H ablations, shift holdouts, noise/dropout sensitivity, 13-cost robustness), **Table IV & Fig. 4** (EV operational scenario costs & break-even downtime boundaries), **Table V & Fig. 5** (`21`-pack LOPO external validation, CORA case study, and supervisory SIL metrics).
6. **Section VI — Operating Boundaries & Limitations (p. 8.5–9.2):** When `MK-RCS v2` wins vs when simpler `VOI`/`Fixed-T` suffices, explicit failure boundaries (`quick_unavailable_0pct`, `MIT 2018-02-20 ec_ssm`, `JU325 GPR`, small `CALCE` $N=18$), MIT raw Layer A storage disclosure, and strict separation of host-CPU SIL from embedded MCU/physical HIL qualification.
7. **Section VII — Conclusion & References (p. 9.2–10.0):** Concise synthesis + verified BibTeX references (`0` unverified/synthetic citations).

---

## 3. Single-Command Reproduction Reference (Version 2)

```powershell
# Reproduce all Version 2 stages (0, 2, 3, 4, 5, 6) and rebuild FROZEN_V2_PUBLICATION_MANIFEST.json:
python -m src_v2.tte_v2.run_all_v2_stages --stages 0 2 3 4 5 6 --workers 8

# Dry-run verification & frozen V2 manifest integrity check:
python -m src_v2.tte_v2.run_all_v2_stages --dry-run --rebuild-manifest

# Full test suite verification (Version 1 + Version 2 + Gate 1.2 Raw Semantics):
python -m unittest discover -s tests_v2 -p "test_*.py"
python -m unittest tests.test_measurement_semantics_gate12_raw
```
