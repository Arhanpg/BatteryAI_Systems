# Research-grade experiment protocol

This directory corrects the original exploratory workflow for paper use.

1. `audit_labels.py` tests whether CALCE's apparent failure can be explained by a target-definition mismatch.
2. `run_phase3_multiseed.py` runs the preregistered five-seed LODO LSTM/GRU grid. Architecture selection is validation-only.
3. `run_sensitivity.py` evaluates label harmonisation and availability-mask leakage as controlled ablations.
4. `summarize_phase3_research.py` produces paper tables and flags any condition with fewer than five seeds.

RUL scores are always reported with their observed-EOL sequence count. Public laboratory cells are not OEM packs; none of these scripts license a production or safety claim.
