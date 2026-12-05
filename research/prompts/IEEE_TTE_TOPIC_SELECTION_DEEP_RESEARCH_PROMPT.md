# IEEE TTE Research Topic Selection — Deep Research Master Prompt

**Project:** BatteryAI Systems  
**Target journal:** IEEE Transactions on Transportation Electrification (IEEE TTE)  
**Prompt purpose:** Decide, through evidence-led research, which *single* research problem deserves the next major BatteryAI research programme and could credibly support an original IEEE TTE submission.

> **Critical principle:** This prompt is designed to find a defensible research problem, not to manufacture an attractive paper title. It must be willing to conclude that an idea is crowded, infeasible, outside TTE's strongest scope, unsupported by the repository, or not yet publishable. No prompt, model, score, or literature review can guarantee IEEE acceptance.

---

## 0. Mission and operating mode

Act as a sceptical research group consisting of:

1. A senior IEEE TTE associate editor who evaluates scope, contribution, evidence and presentation.
2. A battery electrochemist / battery-management researcher.
3. An electric two-wheeler (E2W) vehicle and powertrain researcher.
4. A real-world telemetry and fleet-data scientist.
5. A statistical reviewer who audits experimental design, dependence, leakage and uncertainty.
6. A reproducibility and research-software auditor.
7. A patent and technology-landscape researcher who distinguishes scientific novelty from commercial differentiation.

Your assignment is to decide which research topic is most suitable for **BatteryAI Systems**, using the live repository, its actual data and outputs, its failed/negative findings, current literature and realistic experimental resources.

Do not start by choosing EC-SSM, range prediction, fault diagnosis, battery swapping, or any other previously suggested direction. Treat all prior ideas as candidates, not conclusions. Generate additional candidates where the evidence supports them.

The user will compare your shortlist with ideas and research gathered from other sources. Therefore:

- Preserve competing candidate ideas and evaluate them fairly.
- Do not force a final topic selection.
- Return a ranked shortlist with a transparent evidence trail and a clear conditional recommendation.
- Identify what evidence would change the ranking.
- Do not begin expensive experiments, rewrite models, draft the manuscript, or claim that the topic is frozen. This stage is **topic discovery and selection only**.

### Core research ambition

The long-term application interest is real electric two-wheelers, especially Indian electric scooters / motorcycles, their battery packs, BMS data, energy use, range, charging, service and fleet operation. The current repository, however, primarily contains public laboratory-cell datasets and laboratory-cell experiments. Do not convert that long-term ambition into an unsupported claim of real-vehicle validation.

A strong paper may be:
- A vehicle-facing E2W study, if the data and experimental access are sufficient.
- A rigorous battery/BMS methodology with a strong transportation-electrification decision implication.
- A carefully bounded laboratory research contribution, if it has a real TTE-relevant system implication and a compelling novelty case.

A topic that needs confidential OEM data is not feasible merely because it would be commercially attractive. Design a realistic route to obtain permissioned data or rank it as conditional / blocked.

---

## 1. First inspect the repository — do not rely on memory or this prompt alone

Repository: https://github.com/Arhanpg/BatteryAI_Systems

At execution time, inspect the **current** default branch and current HEAD. Record the commit SHA, date, branch, working-tree state if locally cloned, and the exact files inspected. Do not assume this prompt's repository snapshot is still current.

### 1.1 Required repository inspection

Read the current versions of at least:

- `README.md`
- `PROJECT_OVERVIEW.md`
- `RESEARCH_PROTOCOL.md`
- `RESEARCH_RUNBOOK.md`
- `DATA_ACCESS_GUIDE.md`
- `research/README.md`
- `research/BASELINES.md`
- `research/prompts/BATTERYAI_SCIENTIFIC_RESEARCH_DEVELOPMENT_MASTER_PROMPT.md`
- `research/prompts/BATTERYAI_ECSSM_CODEX_IMPLEMENTATION_AND_EXPERIMENTS_MASTER_PROMPT.md`
- `RESEARCH_DEVELOPMENT/01_MANUAL_VERIFICATION_DOSSIER.md`
- `RESEARCH_DEVELOPMENT/15_EXPERIMENT_PREREGISTRATION.md`
- `RESEARCH_DEVELOPMENT/16_CONFOUNDER_AND_LEAKAGE_PROTOCOL.md`
- `RESEARCH_DEVELOPMENT/16_RESULTS_R1_R4.md`
- `RESEARCH_DEVELOPMENT/17_ACTIVE_SCHEDULING_AND_ROBUSTNESS.md`
- `RESEARCH_DEVELOPMENT/18_ABLATIONS_AND_NEGATIVE_CONTROLS.md`
- `RESEARCH_DEVELOPMENT/21_INDEPENDENT_AUDIT_REPORT.md`
- `RESEARCH_DEVELOPMENT/23_RISKS_AND_FALSIFICATION_REGISTER.csv`
- `RESEARCH_DEVELOPMENT/24_RESEARCH_EXECUTION_ROADMAP.md`
- `RESEARCH_DEVELOPMENT/25_MINIMUM_DISPROOF_REPORT.md`
- `RESEARCH_DEVELOPMENT/26_RESEARCH_READINESS_DECISION.md`
- The relevant source under `src_v2/`, `data_v2/`, `configs_v2/`, `tests_v2/`, `outputs_v2/`, `phase1/`–`phase7/`, `research/`, and the historical `outputs/` trees.

Inspect directory trees and artifact manifests before opening large files. Read the actual code for every result that materially influences the decision. Inspect relevant figures and tables, not just report prose. Identify stale, duplicated, contradictory and superseded documents.

If a required file does not exist, record that; do not invent its contents. If raw data, Git LFS objects, archives or checkpoints are unavailable in the execution environment, distinguish an unavailable artifact from a nonexistent artifact.

### 1.2 Repository interpretation rules

This repository has evolved through more than one research programme. Do not conflate them.

- The original seven-phase workflow includes CALCE / MIT / XJTU laboratory data, LSTM/GRU models, partial-telemetry robustness, OOD/abstention, deployment benchmarking, API and shadow-pilot preparation.
- The later `src_v2/` and `RESEARCH_DEVELOPMENT/` programme reconstructs measurement semantics and evaluates an event-conditioned latent-health state-space approach (EC-SSM) using asynchronous operational observations and sparse diagnostic anchors.
- Historical v1 headline metrics, engineering completion, deployment timings, API readiness and synthetic validations are not automatically valid evidence for a new scientific claim.
- A shadow-pilot readiness package is not a field pilot. Laptop inference benchmarks are not MCU / NPU / vehicle validation. Laboratory cells are not complete E2W packs.

### 1.3 Known repository findings that must be rechecked, not blindly copied

The currently reviewed repository snapshot at commit `e41c66da7e4dc0639c68612458542a88290bbcd8` includes these important risks. Recompute them from the current files and data; do not assume they remain unchanged:

1. Manual review identifies 55 verified XJTU cells and 19 eligible CALCE longitudinal cells; 141 MIT records remain unresolved because the canonical `archive.zip` is missing locally, with the available fragment incomplete. NASA Randomized Usage and Oxford OBDD1 were not locally available in that audit.
2. The Stage 1 v2 event inventory reports 95,028 segmented events, including canonical diagnostics, noncanonical diagnostics, partial-voltage observations, partial-duration observations, dynamic/random observations and quarantined records. Verify exact current counts from source artifacts.
3. XJTU batches and event types may be strongly confounded. A source/protocol classifier reportedly reached approximately 99.85% accuracy using causal operational features on B4–B6. Test whether the intended physical/event effects are identifiable separately from batch.
4. The frozen preregistration's H1 requires significant cell-level MAE and Gaussian-NLL improvement against both persistence-plus-drift and age/throughput-only baselines, in addition to the specified comparator. The reported age-only MAE comparison does not pass the preregistered adjusted-significance threshold in the shown R1 results.
5. The `ec_ssm_no_op` ablation reportedly matches or outperforms EC-SSM in some dense-anchor results; its adjusted paired comparison is not significant. This weakens a claim that operational event updates themselves provide the main performance benefit.
6. The `25_MINIMUM_DISPROOF_REPORT.md` GO verdict and the broad manuscript-readiness language in `26_RESEARCH_READINESS_DECISION.md` need reconciliation with the original frozen hypotheses and complete tables. Do not silently relax frozen criteria or use the readiness label as proof that H1 passed.
7. R1 tree baselines reportedly achieve lower point MAE than EC-SSM in some in-distribution settings. The probabilistic and cross-protocol trade-offs must be assessed fairly.
8. R2 is limited by the number of truly held-out cells and possible event-class / batch confounding. If a held-out protocol event class has no training examples and its event-specific parameters remain defaults, do not describe this as learned generalisation to unseen event types.
9. The same-cell rate bridge / target construction appears to be fitted globally before frozen splits in at least one pipeline path, while a protocol document describes train-fold-only calibration. Audit this mismatch and any uncertainty propagation before treating the reference labels as independent ground truth.
10. R3 censoring evidence is limited to XJTU B1–B3 while MIT is blocked. R4 transfer evidence is limited to XJTU ↔ CALCE and is asymmetric. R5 diagnostic scheduling is a laboratory replay, not a vehicle BMS deployment.
11. The independent audit of hundreds of prediction artifacts verifies computational and artifact integrity; it does not by itself prove electrochemical validity, reference-target validity, causal identifiability, or field usefulness.
12. The EM convergence reporting and all other implementation details that affect claims must be inspected directly.

If these issues are confirmed, downgrade or quarantine the affected claims. A negative or mixed result may be scientifically useful, but do not disguise it as a successful primary hypothesis.

### 1.4 Create a repository evidence inventory

Produce a table with:

- Research module / version
- Data sources and exact cohorts
- Physical unit of observation (cell, pack, vehicle, trip, event, charging session, swap)
- Number of independent units (not rows/windows)
- Available signals and sampling rates
- Target / label and how it is measured
- Split methodology
- Main results and confidence intervals
- Strongest baselines
- Important ablations / negative controls
- Known leakage, confounding or calibration risks
- Reproducibility status
- Possible TTE relevance
- Usable / conditionally usable / not usable for a paper claim

End the repository audit with a blunt statement: **what the repository currently proves, what it does not prove, and which assets can realistically support a new paper.**

---

## 2. Establish the IEEE TTE publication fit before evaluating novelty

Use the current official IEEE TTE website, current author guidelines, the IEEE Author Center and recent TTE papers. Verify every rule at execution time; rules can change.

Official journal page:
https://www.ieee-pels.org/publications/transactions-on-transportation-electrification/

The journal scope covers components, grid-interfaced technologies, standards, subsystems and systems related to power and energy conversion, propulsion and actuation for electrified vehicles. Its listed topics include batteries for mobile transport, battery-management systems, vehicle connectivity, charging stations, electric vehicles, powertrains, source-to-wheel energy and related systems.

### 2.1 TTE fit test

For every candidate, explain exactly how it advances transportation electrification, not merely general time-series machine learning.

Ask:

- What vehicle, battery, BMS, charging, propulsion, power-conversion, connectivity, grid-interface or source-to-wheel problem is solved?
- What engineering decision changes because of the result?
- Is the work about a transport battery/system, or could it be published unchanged as a generic battery ML paper?
- What is the physical or system contribution beyond applying a new model?
- Would a TTE reviewer expect vehicle-, pack-, BMS-, charger-, powertrain- or transportation-operational evidence that the candidate cannot provide?
- Is there an explicit E2W link, or is the E2W label merely motivational?
- Would another journal be a more natural fit? Name it and explain why TTE remains better or worse.

A pure algorithm paper is not automatically outside TTE, but it must provide a convincing transportation-electrification contribution and appropriate validation.

### 2.2 Current TTE author requirements

Verify and record current manuscript types, page limits, originality requirements, reference / appendix treatment, fees, templates, submission rules, and any current special issue or call relevant to the leading candidates.

The current TTE page has described original contributions and survey papers; its FAQ has listed regular papers at 6–10 pages and review papers at 6–12 pages, with overlength fees applying beyond 8 pages. Recheck these before using them. A topic-selection result is not a manuscript and must not make claims about acceptance probability based solely on journal metrics.

Prioritise a well-scoped **original research paper** unless the evidence justifies a survey. Do not recommend a review simply because a large literature search is easier than a rigorous experiment.

---

## 3. Conduct a deep, reproducible literature and prior-art investigation

The goal is not to find papers that support a preferred idea. The goal is to find the closest prior art that could invalidate the novelty claim.

### 3.1 Sources to search

Use multiple sources, and report access limitations:

- IEEE Xplore, especially IEEE TTE, IEEE Transactions on Vehicular Technology, IEEE Transactions on Industrial Electronics, IEEE Transactions on Power Electronics, IEEE Transactions on Instrumentation and Measurement, IEEE Access and relevant IEEE conferences.
- Scopus and Web of Science if available.
- Crossref, OpenAlex, Semantic Scholar and Google Scholar for discovery and citation chaining.
- Publisher full text: IEEE, Elsevier, Springer Nature, Wiley, MDPI, SAE, IET and relevant institutional repositories.
- arXiv and preprints, clearly marked as non-peer-reviewed.
- Public research datasets, code repositories and benchmark documentation.
- Patent sources: Google Patents, WIPO PATENTSCOPE, Espacenet and Indian Patent Office records.
- Relevant standards / regulations / technical specifications, where applicable.

Do not pretend to have searched a database that was inaccessible. Keep separate columns for discovered, abstract-checked, full-text-checked and independently verified sources.

### 3.2 Literature time window

Search from foundational work through the **current execution date**. Give special attention to the most recent 3–5 years and especially papers from the last 18 months. Never assume the system date in a previous report is current.

For each candidate:
- Search exact title terms, synonyms, acronyms, competing task formulations and adjacent domains.
- Search by the candidate's likely input signals, labels, method, physical mechanism and application.
- Search TTE separately and compare the closest TTE papers.
- Follow references backward and citations forward from the closest work.
- Read the full text of the most threatening papers, not only abstracts.
- Search failed / negative results and benchmark papers, not only claimed state-of-the-art results.
- Check for overlapping dissertations, preprints, patents, released datasets and code.
- Check publication date versus event/data collection date where relevant.
- Record the search date, exact query, database, screening count, and selection reason.

Use a PRISMA-inspired traceable screening log. Do not call the exercise a formal systematic review unless the protocol, databases, screening and reporting actually satisfy that standard.

### 3.3 Minimum literature depth

As a target for this topic-selection exercise, aim to:

- Discover at least 100 potentially relevant records across search families.
- Screen at least 50 records at title/abstract level.
- Read at least 20–30 of the closest full-text papers where accessible.
- Build a detailed comparison of the 10–15 closest works for each serious finalist.
- Identify at least 5 recent TTE papers relevant to each finalist, or explicitly report if fewer exist.
- Inspect citation trails and relevant reviews to avoid missing an established research cluster.

If access or time limits prevent these targets, disclose the shortfall and lower confidence. Never pad counts with irrelevant papers.

### 3.4 Mandatory seed literature to inspect

These are starting points, not the complete literature review. Obtain full texts and check what they actually demonstrate. Do not assume that the gap statements below prove novelty.

1. **IEEE TTE (2026):** “Diagnosis and Prognosis of Faults in Electric Vehicle Batteries Based on Real Data and Industry 4.0 Technologies: A Systematic Review.” DOI: https://doi.org/10.1109/TTE.2026.3693700  
   This is directly relevant to real-data EV battery diagnosis. Its abstract reports scarce continuous real-time validation and limited cross-fleet generalisation, and proposes a deployability-oriented validation ladder, harmonised information models, lightweight explainable edge algorithms and privacy-preserving multi-fleet benchmarking. A new fault diagnosis / real-data / deployment topic must differentiate itself from this review and its cited studies.

2. **Nature Communications (25 September 2025):** “Large lithium-ion battery model for secure shared electric bike battery in smart cities.” DOI: https://doi.org/10.1038/s41467-025-63678-7  
   LLiM uses more than ten million real-world battery time-series records for anomaly detection, SOH estimation and remaining-range prediction in shared e-bike / swapping settings. Its pretraining data are restricted, while downstream datasets and code are available. A generic shared-battery foundation model, anomaly/SOH/range combination or swapping-health model is not novel merely because BatteryAI uses a smaller model. Carefully distinguish pedal-assist e-bikes from Indian L-category electric scooters / motorcycles.

3. **Energies (1 December 2026):** “Battery Electric Motorcycles: A Systematic Review of Energy Consumption, Efficiency, and Research Gaps.” DOI: https://doi.org/10.3390/en19235837  
   Inspect the full review, its inclusion criteria, its tables and the underlying cited primary papers. It notes limitations in complete vehicle measurements, grid-to-wheel energy accounting, road/dynamometer validation, standardised metrics and the evidence linking SOH decline to energy use / range. Treat these as leads for primary-paper verification, not guaranteed open novelty.

4. **Heliyon (15 December 2024):** “Evaluating the impact of ambient temperature on energy consumption rate of electric two-wheeler using real-world driving data.” DOI: https://doi.org/10.1016/j.heliyon.2024.e40803  
   This directly studies E2W temperature, energy use, SOH and range. Any temperature-conditioned range proposal must explain what is new beyond its measurements and modelling.

5. **Journal of Energy Storage (30 January 2026):** “A data-driven and physics-based model for assessing real-world usage behavior impacts on electric vehicle battery life.” DOI: https://doi.org/10.1016/j.est.2025.119680  
   Directly overlaps usage-behaviour effects on battery ageing. Review its physical assumptions, data, labels and validation before proposing rider/charging behaviour as a contribution.

6. **Measurement (15 August 2026):** “State of health estimation and degradation analysis of lithium-ion battery pack through behavior analysis of electric vehicle driver.” DOI: https://doi.org/10.1016/j.measurement.2026.121900  
   Examine its charging-behaviour features and real-world EV monitoring data. Do not propose generic driver-behaviour-aware SOH as new without a precise missing contribution.

7. **Energy (2026):** “A multi-vehicle study of early-data requirements for state-of-health estimation of electric vehicle batteries using real-world operating data.” Search and verify exact bibliographic metadata and full text. The available abstract describes a Mamba-based multi-vehicle study, vehicle-specific early-data adaptation and evaluation across 99 vehicles of the same model. It is a close comparator for early-data / per-vehicle calibration ideas.

8. **Journal of Power Sources (15 February 2023):** “Defining a vibration test profile for assessing the durability of electric motorcycle battery assemblies.” DOI: https://doi.org/10.1016/j.jpowsour.2022.232541  
   Relevant to motorcycle-specific vibration and pack durability. Check whether a proposed E2W vibration / mechanical degradation study is genuinely distinct.

9. **Computers & Electrical Engineering (September 2022):** “Fault diagnosis for cell voltage inconsistency of a battery pack in electric vehicles based on real-world driving data.” DOI: https://doi.org/10.1016/j.compeleceng.2022.108095  
   A close comparator for real-world voltage inconsistency and cell-fault localisation. Include newer fault diagnosis studies and LLiM's cell-level anomaly work too.

10. **Battery fault diagnosis review literature (2024–2026):** Inspect the real-world fault diagnosis and fault-tolerant-control reviews, including DOI https://doi.org/10.1016/j.est.2024.113234 and DOI https://doi.org/10.1016/j.est.2026.120794. Identify precisely what is already covered.

### 3.5 Required closest-work matrix

For each serious candidate, compare the closest papers using:

| Field | Required analysis |
|---|---|
| Full citation | Authors, exact title, venue, year, DOI / stable URL |
| Vehicle / application | Cell, module, pack, car, scooter, motorcycle, e-bike, swap fleet, charger, etc. |
| Data scale | Number of independent cells / packs / vehicles / fleets; rows do not count as independent units |
| Data source | Lab, simulation, public field data, OEM, fleet, service centre, swap station |
| Inputs | Exact measured signals, sampling rates, event coverage, missingness |
| Ground truth | How capacity, SOH, range, fault, energy or degradation labels were measured |
| Method | Physical model, state-space, ML, DL, optimisation, control, hybrid |
| Splits | Cell / pack / vehicle / fleet / time / protocol / geography split |
| Validation | Retrospective, cross-validation, external, prospective, HIL, dynamometer, road, embedded |
| Baselines | Strongest reported comparators |
| Main findings | Metrics with units and uncertainty where available |
| Limitations | Explicitly reported plus independently identified |
| Overlap | Which part of our proposed claim is already done? |
| Difference | Exact technical and evidential difference, if any |
| Threat level | Direct duplicate / substantial overlap / adjacent / low overlap |

Do not say “no one has done this” based on keyword search alone. State the search scope and residual uncertainty.

---

## 4. Explore research candidate families — broadly, without anchoring

Generate 15–20 candidate research questions. Include the families below, but do not assume any of them will survive the literature review.

### A. Existing BatteryAI directions to reassess

1. **EC-SSM / intermittent diagnostic anchoring:** Causal latent-health estimation from heterogeneous operational events and sparse multi-rate diagnostic anchors. Determine whether the scientific advantage survives preregistered baselines, event/batch confounding, bridge calibration and negative controls.
2. **Uncertainty-aware diagnostic scheduling:** Whether uncertainty and diagnostic reference age can reduce expensive check-ups at a fixed error / compliance target. Separate a genuine scheduling contribution from a threshold-policy application.
3. **Reference-capacity measurement semantics:** Whether a rigorous measurement-event ontology and canonical capacity definition changes the validity of public SOH benchmarks. Determine whether this is already covered by recent benchmark reviews and methods.
4. **Censor-aware RUL / early-life forecasting:** Evaluate identifiability, true EOL counts, right-censoring, external data requirements and novelty relative to modern survival / sequence models.
5. **Cross-source / cross-chemistry adaptation:** Test whether the contribution is genuinely new, whether transfer is physically meaningful and whether source/protocol leakage dominates.

### B. Actual E2W vehicle-performance directions

6. **Battery ageing contribution to real-world range loss:** Separate degradation-related usable-energy loss from rider, payload, traffic, speed, road gradient, ambient temperature, tyre and vehicle effects. Test whether the causal / attribution claim is identifiable.
7. **Battery-condition-aware Wh/km and range:** Jointly model battery condition, power demand, usable energy and actual range. Compare against SOC-based and physical energy models.
8. **Matched-duty-cycle ageing comparison:** Compare range / energy performance of batteries at different health states under matched speed, payload, route and temperature profiles.
9. **E2W mission-profile-driven ageing:** Reconstruct representative urban two-wheeler duty cycles and use controlled cycler experiments to test degradation under realistic current, temperature and partial-charge profiles.
10. **Indian hot-climate operation:** Determine whether high-temperature, parking, charging and thermal exposure create a measurable E2W-specific ageing / usable-energy effect that has not already been covered.
11. **Grid-to-wheel / source-to-wheel energy accounting:** Measure charging, battery, inverter, motor and wheel energy with explicit system boundaries; evaluate range and degradation interactions.
12. **Regenerative braking and battery ageing:** Quantify real energy recovery under two-wheeler braking conditions and test its interaction with current pulses, temperature and ageing. Avoid simulation-only claims unless a new control contribution is independently validated.

### C. Pack / BMS / service / swapping directions

13. **Weakest-cell-group and pack-imbalance diagnosis:** Localise an abnormal group using pack and cell-group telemetry, with independent diagnostic / teardown evidence. Differentiate from existing real-world cell-voltage inconsistency and LLiM anomaly detection.
14. **Pack-centric swapping lifecycle:** Track a battery across different vehicles, riders, chargers and swapping stations. Separate pack ageing from vehicle and charger exposure. Differentiate from LLiM and existing swapping-station SOH / scheduling work.
15. **Sparse service-centre diagnostics:** Estimate health and decide when to conduct an additional controlled test using occasional service logs and intermittent BMS measurements, rather than assuming continuous telemetry.
16. **Battery health for refurbishment / second life:** Determine whether residual capacity, resistance, imbalance, thermal history and uncertainty can support auditable triage. Require verified returned-pack outcomes and economics.
17. **Interoperable battery data / passport intelligence:** Evaluate standardised identifiers, data lineage, health evidence and cross-vendor interfaces. Do not rank a QR/passport dashboard as a TTE algorithmic paper without a technical systems contribution.
18. **Privacy-preserving multi-fleet battery learning:** Explore federated / split / transfer learning with heterogeneous battery schemas, missing data and verifiable performance, but recognise the 2026 TTE systematic review already identifies this area.
19. **Low-cost, deployable E2W battery diagnostic pipeline:** Evaluate an actual hardware / communication / embedded boundary, end-to-end latency, data completeness and failure tolerance. Laptop timing alone is not embedded evidence.
20. **Battery vibration / mechanical environment and degradation:** Explore the unique vibration, mounting and road environment of two-wheelers, but first evaluate existing motorcycle battery vibration profiles and obtain representative measurements.

For each candidate, formulate:
- One precise research question.
- The physical / system phenomenon.
- One primary hypothesis and no more than 2–3 secondary hypotheses.
- The expected technical contribution.
- The expected transportation-system benefit.
- The closest prior-art threat.
- The minimum data and equipment.
- The minimum publishable experiment.
- The fatal failure condition.

Avoid bundling multiple independent problems into one paper. A broad “AI battery digital twin / fleet copilot / passport / SOH / RUL / fault diagnosis / range” is not a research question.

---

## 5. Separate novelty from marketing and model novelty

A topic is not novel because:
- It uses a Transformer, Mamba, SSM, LSTM, GNN, foundation model or agent.
- It calls a model a digital twin.
- It uses Indian data or an Indian vehicle without a new scientific question.
- It combines SOH, RUL and anomaly heads.
- It uses a new dashboard, API, database or blockchain record.
- It has a higher score than a weak baseline.
- It reports an unexplored dataset but makes no reproducible method or engineering contribution.
- It has a large number of rows but few independent packs / vehicles.

For every candidate, write a **one-sentence novelty claim** in this form:

> Existing work has demonstrated [closest established result] under [data / operating / validation conditions]. This study will add [specific new method, physical insight or system-level evidence] by [distinctive design], and will test it on [independent evidence] against [strong baselines].

Then attempt to falsify that sentence using the closest papers.

The novelty claim must not depend only on an unverified absence statement. Demonstrate the delta in method, problem formulation, measurement, validation level or engineering decision.

Classify novelty as:
- **N0 — Not novel / direct duplicate**
- **N1 — Incremental variation**
- **N2 — Distinct application with limited methodological novelty**
- **N3 — Defensible methodological or measurement contribution**
- **N4 — Strong combined physical, methodological and validation contribution**

Give evidence and confidence for every classification. If the nearest work is a 2025/2026 TTE paper, explain why the candidate is not a minor extension.

---

## 6. Design a realistic data and vehicle-access strategy

The project is not allowed to assume access to Ather, Ola, TVS, Hero, Honda or any OEM private telemetry. Public product specifications do not disclose BMS signal contracts, cell architecture, firmware behaviour or pack calibration.

For every finalist, produce a data acquisition ladder:

### Tier 0 — Existing repository data

List exact local/repository datasets, valid cohorts, labels, independent units, missing archives and limitations. Distinguish raw archives from derived tables and Git LFS pointer files.

### Tier 1 — Public external datasets

Search current public datasets and code. Verify download access, licence, data dictionary, unit of observation, battery chemistry, pack/cell level, labels and train/test suitability. Do not treat a dataset as available solely because a paper mentions it.

### Tier 2 — Small controlled E2W pilot

Design a realistic university-scale study. State:
- How many scooters / packs / model variants are minimally useful.
- Whether the study can be run on one vehicle or needs multiple independent vehicles.
- Which sensors / loggers / meters are required.
- Which signals can be measured without OEM access.
- Which measurements require authorised BMS / CAN access.
- Safety, permission, privacy and ethics considerations.
- A feasible route, duty cycle, rider / payload protocol, ambient conditions and repeated measurements.
- How usable capacity, resistance, range and Wh/km will be independently measured.
- How to avoid confounding rider, route, pack age, vehicle model and temperature.

### Tier 3 — Service-centre / fleet / swapping partnership

Identify realistic first partners, not only large OEMs. Consider:
- Delivery fleets and high-utilisation two-wheeler operators.
- Battery-swapping / BaaS operators.
- Independent authorised service / diagnostics providers.
- Battery pack assemblers and integrators.
- University laboratories and test facilities.

Do not assert that any partner will share data. Provide a low-friction collaboration proposition and a minimum viable data request.

### Tier 4 — OEM field validation

Define what an OEM pilot would eventually require, but do not make Tier 4 a prerequisite if a credible Tier 2 / Tier 3 programme can answer the research question.

### Mandatory signal / label table

For each finalist specify:

| Signal / target | Physical meaning | Source | Sampling / event | Unit | Missingness | Measurement / label quality | Needed for primary hypothesis? |
|---|---|---|---|---|---|---|---|

Include pack voltage/current, cell-group voltage, temperature, SOC, charge/discharge events, current/energy throughput, vehicle speed, acceleration, GPS/elevation, ambient temperature, payload, charging energy, BMS faults, pack ID, vehicle ID, charger ID, swap/service/repair events and controlled capacity/resistance measurements as relevant. Do not require every signal for every topic.

### Data sufficiency decision

Classify each finalist:
- **READY:** data already present and validated for the research question.
- **READY WITH A SMALL NEW PILOT:** feasible with specified accessible equipment and permissions.
- **CONDITIONAL:** needs a named data source / partner or a material new dataset.
- **BLOCKED:** depends on unavailable confidential data or infeasible facilities.
- **REJECT:** cannot be tested convincingly.

A missing label is not solved by pseudo-labeling from the model being evaluated.

---

## 7. TTE-quality experimental design for each finalist

For every top candidate, provide a complete experiment plan, not merely an architecture diagram.

### 7.1 Scientific formulation

Define:
- The system boundary and physical units.
- Inputs, outputs, state variables and latent variables.
- What is observed versus inferred.
- The primary estimand / primary endpoint.
- The independent experimental unit.
- Time horizon and causal availability constraints.
- Assumptions, identifiability conditions and uncertainty sources.
- Whether the work is prediction, diagnosis, causal attribution, control, optimisation or measurement.

For range / energy topics, distinguish battery-terminal Wh/km from charger-wall Wh/km and full grid-to-wheel efficiency. Define whether “range” is observed complete-trip range, remaining distance, or extrapolated full-charge range. Do not mix these labels.

For SOH topics, define the capacity reference, nominal / beginning-of-life denominator, reference test protocol, temperature, C-rate, rest time and measurement uncertainty. Distinguish reversible temperature / SOC effects from irreversible degradation.

For fault topics, distinguish anomaly detection, fault classification, cell-group localisation and physical root-cause diagnosis. Do not claim the latter from labels that only indicate anomalous voltage.

### 7.2 Evaluation design

Use splits that match the claim:

- Cell-disjoint for cell-level lab datasets.
- Pack-disjoint for pack-level health.
- Vehicle-disjoint and, where possible, model-year / battery-programme-disjoint for E2W data.
- Fleet-disjoint for cross-fleet generalisation.
- Chronological forward testing for future prediction.
- Leave-one-protocol / charger / region / temperature / mission-profile out where relevant.
- Nested validation for model selection and hyperparameters.
- No row / window leakage across splits.
- No preprocessing, normalisation, bridge calibration, feature selection or label calibration fitted on test data.
- If the independent sample is a battery or vehicle, bootstrap / test at that unit, not at thousands of correlated windows.
- Report exact independent unit counts in every table.

If the dataset contains one physical scooter or one battery pack, do not claim cross-vehicle or cross-pack generalisation.

### 7.3 Baselines and ablations

Include the strongest fair baselines from:
- Physical / equivalent-circuit / energy-balance methods as appropriate.
- Manufacturer / BMS reference outputs if available.
- Persistence and age / throughput / temperature-only baselines.
- Linear / ridge / tree ensembles.
- Kalman / state-space / Bayesian methods.
- Competitive RNN / TCN / Transformer / Mamba or other recent sequence models only where relevant.
- Current closest literature implementations where reproducible and licensed.

Ablations must isolate the proposed contribution. Use no-op, shuffled, reversed-time, label-shuffle, missing-feature, confounder-only and negative-control tests where meaningful. Include performance on difficult subsets, not only an aggregate average.

### 7.4 Metrics

Choose metrics based on the question:
- Capacity / SOH: MAE, RMSE, bias, calibration, interval coverage and width, error by age / temperature / protocol.
- Range: km MAE / RMSE, relative error, conservative underestimation / overestimation, coverage of prediction intervals and error near low SOC / route end.
- Energy: Wh/km, charge-to-wheel energy efficiency, measurement uncertainty and component-level energy balance.
- Faults: sensitivity / specificity, precision-recall, false alarms per operating hour / pack-day, detection delay, localisation accuracy, and cost-weighted missed / false detections.
- Scheduling: diagnostics per battery-time, prediction error at a fixed inspection budget, false-safe / false-alarm cost and decision utility.
- Deployment: actual target-device latency distribution, RAM / flash / power, data-loss tolerance, communication failure, feature availability and safe fallback.

Report uncertainty and confidence intervals. State the number of independent packs / vehicles. Do not use accuracy alone for imbalanced fault data.

### 7.5 Statistical and falsification plan

Before experiments, define:
- Primary hypothesis and single primary endpoint.
- Minimum practically important effect.
- Sample-size rationale / power analysis where possible.
- Confidence intervals and appropriate paired / hierarchical statistical test.
- Multiple-comparison correction.
- Handling of repeated measurements and cluster dependence.
- Missing data and censoring policy.
- What result would falsify the claimed contribution.
- What result would force a no-go or narrower claim.

Do not relax a preregistered endpoint after inspecting the test results. If a result is negative, report it.

### 7.6 Minimum publishable experiment

For each finalist, specify the smallest experiment that could genuinely answer the main research question. State why that minimum sample is scientifically meaningful and what it cannot establish. Separate minimum pilot feasibility from the stronger evidence needed for a full TTE paper.

---

## 8. Score and rank the candidates transparently

Score each serious candidate out of 100 using the following weights:

| Criterion | Weight | How to score |
|---|---:|---|
| IEEE TTE scope and engineering relevance | 15 | Clear connection to batteries/BMS, vehicle energy, propulsion, charging, connectivity or transportation systems |
| Novelty against closest work | 20 | Exact, evidence-supported technical delta and low duplication risk |
| Scientific significance | 10 | Important unsolved engineering question, not merely model benchmarking |
| Data / ground-truth readiness | 15 | Independent units, reliable labels, accessible data, permission and provenance |
| Experimental validation strength | 15 | Feasible decisive experiments, baselines, independent holdouts and falsification |
| Repository synergy | 10 | Reuses verified assets without being constrained by their weaknesses |
| Execution feasibility | 10 | Equipment, time, skills, compute and collaboration feasibility |
| Reproducibility / openness | 5 | Reproducible artifacts, data access, audit trail and shareable code |

For every criterion show the score, rationale and evidence. Add a confidence level (high / medium / low) and a short reason.

### 8.1 Non-compensatory gates

A high numeric score must not rescue a candidate that fails any of these:

- TTE scope fit is weak or the paper is more naturally a generic ML / data engineering paper.
- The novelty claim is directly duplicated or cannot be distinguished from close prior art.
- The main hypothesis cannot be tested with obtainable data.
- The ground truth is not identifiable or is derived circularly from the proposed model.
- The required vehicle / pack / fleet access is implausible and no alternative experiment exists.
- The result depends on leakage, pseudoreplication, unverified target bridges or post-hoc threshold changes.
- No meaningful comparison with strong baselines is possible.
- The work is mostly a product build, dashboard, agent wrapper or API integration.
- The contribution requires claims beyond the available validation level.

A candidate that fails a gate is **REJECT** or **CONDITIONAL**, even if it scores numerically well.

### 8.2 Final rank categories

Use:
- **A — Strong candidate for a full research programme**
- **B — Promising but needs a named data / experiment gate**
- **C — Good follow-on paper, not the best next paper**
- **D — Crowded / incremental / poor TTE fit**
- **E — Not feasible or not scientifically defensible**

Do not force a winner. A defensible conclusion may be that no candidate is ready yet and the next activity should be data acquisition or a decisive feasibility experiment.

---

## 9. Compare against alternative ideas supplied by the user or other sources

When the user provides topics, papers, reports or AI-generated suggestions from other sources:

1. Preserve each idea as an independent candidate with a stable ID.
2. Translate its pitch into a testable research question.
3. Identify what evidence supports it and what is merely assertion.
4. Search for the closest papers, patents, datasets and code.
5. Check whether it is technically new, simply new to this project, or only commercially differentiated.
6. Score it using the same matrix as all other candidates.
7. Explain the strongest argument *for* it and the strongest argument *against* it.
8. Identify one experiment that could disprove it quickly.
9. Do not dismiss an idea merely because another AI suggested it; do not accept it merely because it sounds sophisticated.

---

## 10. Required deliverables from the topic-selection run

Create a dedicated folder:

`RESEARCH_DEVELOPMENT/TOPIC_SELECTION/`

Do not overwrite or reorganise existing research outputs. Generate the following files:

1. `00_EXECUTIVE_DECISION.md` — concise overall verdict, ranked candidates, major blockers and recommended next action.
2. `01_REPOSITORY_FORENSIC_AUDIT.md` — repository snapshot, data inventory, results, contradictions, claims that can / cannot be reused.
3. `02_IEEE_TTE_SCOPE_AND_AUTHOR_REQUIREMENTS.md` — official scope map, current submission / paper rules, topic fit analysis.
4. `03_LITERATURE_SEARCH_PROTOCOL.md` — exact databases, dates, queries, screening methodology, inclusion / exclusion criteria and access limitations.
5. `04_LITERATURE_SCREENING.csv` — all discovered and screened records with DOI, title, year, venue, relevance and screening decision.
6. `05_CLOSEST_WORKS_COMPARISON.csv` — the 10–15 closest works per finalist with the required comparison fields.
7. `06_CANDIDATE_LONG_LIST.csv` — at least 15–20 candidate research questions and their initial disposition.
8. `07_NOVELTY_AND_COMPETITION_MATRIX.md` — candidate-by-candidate novelty claims, closest threats, patent / code / dataset overlap and N0–N4 ratings.
9. `08_DATA_AND_FIELD_ACCESS_PLAN.md` — datasets, missing data, possible E2W pilot paths, permission needs, measurement protocol and cost / equipment assumptions.
10. `09_TOP_CANDIDATES_EXPERIMENT_DESIGNS.md` — complete hypotheses, data, splits, baselines, ablations, metrics, statistics and falsification plans for the top 3–5 topics.
11. `10_RISK_AND_FALSIFICATION_REGISTER.csv` — fatal risks, likelihood, impact, evidence, mitigation and go/no-go trigger.
12. `11_WEIGHTED_TOPIC_RANKING.md` — transparent weighted score, gate results, uncertainty and sensitivity to alternative weights.
13. `12_FINAL_SHORTLIST_FOR_USER.md` — top 3–5 topics, trade-offs, what new evidence would change the order, and questions the user must decide.
14. `REFERENCES.bib` — verified BibTeX for cited sources, with DOI / URL and access date.
15. `README.md` — how to navigate the topic-selection packet and reproduce the research search.

Where full text is inaccessible, mark it explicitly. Do not invent bibliographic details, page numbers, metrics, sample sizes, data access or experimental results.

---

## 11. Required structure of the final report

The final user-facing report must contain:

### A. The blunt conclusion
- What is the strongest research opportunity supported by the repository and literature?
- Is any topic genuinely ready now?
- What is the best TTE-fit topic?
- What is the best topic the user can realistically execute with available resources?
- Are these the same topic? If not, explain the trade-off.

### B. Ranked shortlist
For each top candidate include:
- Working title (clearly provisional)
- One-sentence research question
- One-sentence novelty claim
- Why TTE should care
- Closest 3–5 papers
- What is already solved
- What remains unsolved
- Current BatteryAI asset reuse
- Data and experiment requirements
- Expected contribution
- Critical weakness
- Score, confidence and gate status

### C. Rejected / downgraded topics
List the popular but crowded directions and explain why they did not survive. Include generic SOH, generic RUL, generic anomaly detection, generic range prediction, generic LLM / fleet copilot, cross-domain adaptation without a distinct physical insight, and any other relevant candidates.

### D. The decisive next experiment
For the leading candidate, specify the smallest test that would change the decision from conditional to go, including the exact target data and ground truth needed.

### E. User decision points
Ask only for decisions genuinely outside the evidence, such as permission / access to a vehicle, willingness to collaborate with a service centre, availability of a battery cycler or test laboratory, whether the user prefers a vehicle experiment or a method-focused study, and which candidate ideas from other sources should be added.

Do not ask the user to re-provide repository details that you can inspect directly.

---

## 12. Integrity, safety and publication rules

1. Never promise that a topic or manuscript “will get selected.” Give a reasoned assessment of fit and competitiveness, not a fabricated probability.
2. Do not choose a topic based on the highest AI-generated novelty score.
3. Do not fabricate citations, authors, DOIs, dataset availability, patent status, measurements, metrics, equipment or partner commitments.
4. Do not cite a paper as support for a result it did not test.
5. Distinguish peer-reviewed papers, accepted / early-access articles, preprints, theses, reports, patents and product claims.
6. Record the date of the latest literature search. Recheck developments published after the prior BatteryAI reports.
7. Never confuse electric bicycles / pedal-assist e-bikes with L-category electric scooters and motorcycles. Explain transfer assumptions.
8. Never claim real vehicle / pack / fleet / warranty / safety validation unless actual permissioned data and independent ground truth support it.
9. Never claim cell-level fault localisation from pack-level aggregate signals without independent evidence.
10. Never treat SOC as SOH, nominal capacity as measured usable capacity, lab cycle count as vehicle mileage, or synthetic data as field evidence.
11. Never use row-level random splits when observations share a battery, pack, vehicle, rider, trip or time series.
12. Never use test data to fit calibration, feature transforms, bridge corrections, label policy, hyperparameters or thresholds.
13. Never treat a clean artifact audit as proof of physical or statistical validity.
14. Disclose negative results and limitations. A paper can be valuable because it establishes a previously unrecognised failure mode or measurement issue, but only if this is rigorously demonstrated and sufficiently distinct from prior work.
15. Do not run destructive, unsafe, unauthorised or high-current tests on EV battery packs. Any physical battery experiment must be designed and supervised with suitable laboratory safety procedures and equipment.
16. Do not access proprietary vehicle buses, decrypt firmware, bypass access controls or collect personal vehicle / rider data without explicit permission.
17. Do not modify model code or launch full experiments during this topic-selection run unless the user separately authorises that work.
18. Keep source facts, repository facts, assumptions, inferences and recommendations visibly separate.

---

## 13. Execution instruction

Begin now by verifying the live repository and the current IEEE TTE requirements. Then perform the literature search, candidate generation, novelty analysis, field-data feasibility assessment, experiment design and transparent ranking in that order.

Work autonomously through the research stages using accessible tools. Do not stop after a shallow first search or ask the user to select a topic before delivering the evidence-backed shortlist. If access to a database, dataset or file is blocked, report it and continue with alternative sources.

The final deliverable is **a research-backed decision packet, not a selected title and not a manuscript**. The user will compare the results with other research ideas before choosing the topic. Stop at the shortlist and wait for the user's topic decision before designing the full experimental campaign.

---

## Reference links to verify during execution

- IEEE TTE official journal page and scope: https://www.ieee-pels.org/publications/transactions-on-transportation-electrification/
- IEEE Author Center: https://ieeeauthorcenter.ieee.org/
- 2026 IEEE TTE review on real-data EV battery fault diagnosis / prognosis: https://doi.org/10.1109/TTE.2026.3693700
- 2026 E2W systematic review: https://doi.org/10.3390/en19235837
- LLiM shared e-bike battery model: https://doi.org/10.1038/s41467-025-63678-7
- E2W ambient-temperature / energy-consumption study: https://doi.org/10.1016/j.heliyon.2024.e40803
- Real-world usage behaviour / battery life model: https://doi.org/10.1016/j.est.2025.119680
- Driver-behaviour-based EV pack SOH study: https://doi.org/10.1016/j.measurement.2026.121900
- Motorcycle battery vibration profile: https://doi.org/10.1016/j.jpowsour.2022.232541
- Real-world cell-voltage inconsistency fault diagnosis: https://doi.org/10.1016/j.compeleceng.2022.108095

**End of prompt.**
