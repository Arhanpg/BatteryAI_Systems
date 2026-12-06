# Research-grade experiment protocol

This directory contains the reproducible experiment workflow, data / methods audits and topic-selection resources.

## Research execution

1. `audit_labels.py` tests whether CALCE's apparent failure can be explained by a target-definition mismatch.
2. `run_phase3_multiseed.py` runs the preregistered five-seed LODO LSTM/GRU grid. Architecture selection is validation-only.
3. `run_sensitivity.py` evaluates label harmonisation and availability-mask leakage as controlled ablations.
4. `summarize_phase3_research.py` produces paper tables and flags any condition with fewer than five seeds.

RUL scores are always reported with their observed-EOL sequence count. Public laboratory cells are not OEM packs; none of these scripts license a production or safety claim.

## Topic selection for IEEE TTE

Before freezing a new paper topic, use the deep research protocol below. It audits repository evidence, IEEE TTE fit, recent literature, closest prior work, field-data feasibility, experiment quality and falsification criteria. It deliberately returns a shortlist for human selection rather than assuming a topic.

- [IEEE TTE Topic Selection — Deep Research Master Prompt](prompts/IEEE_TTE_TOPIC_SELECTION_DEEP_RESEARCH_PROMPT.md)
- [Scientific research development master prompt](prompts/BATTERYAI_SCIENTIFIC_RESEARCH_DEVELOPMENT_MASTER_PROMPT.md)
- [EC-SSM implementation and experiments master prompt](prompts/BATTERYAI_ECSSM_CODEX_IMPLEMENTATION_AND_EXPERIMENTS_MASTER_PROMPT.md)
