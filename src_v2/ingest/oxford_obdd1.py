"""Oxford Battery Degradation Dataset 1 (OBDD1) availability guard & schema adapter."""
from __future__ import annotations

from pathlib import Path
from .nasa_rw import ExternalCohortAvailability


def check_oxford_obdd1_availability(data_root: Path) -> ExternalCohortAvailability:
    """Verify whether Oxford Battery Degradation Dataset 1 (.mat) exists locally."""
    hits = [
        str(p)
        for p in data_root.rglob("*Oxford*Degradation*.mat")
        if "EV_Battery_Feature_Pipeline_Package" not in str(p)
    ]
    if hits:
        return ExternalCohortAvailability(
            cohort="OXFORD_OBDD1",
            status="AVAILABLE",
            paths_found=sorted(hits),
            reason="Oxford OBDD1 .mat files found locally.",
        )
    return ExternalCohortAvailability(
        cohort="OXFORD_OBDD1",
        status="MISSING_LOCALLY",
        paths_found=[],
        reason="Oxford OBDD1 raw .mat files absent (only analysis notebook Oxford-Lithium-Ion-Battery-SOC-prediction-AI-main.zip exists locally).",
    )
