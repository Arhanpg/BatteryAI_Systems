"""NASA Randomized Battery Usage (RW) availability guard & schema adapter."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExternalCohortAvailability:
    cohort: str
    status: str
    paths_found: list[str]
    reason: str


def check_nasa_rw_availability(data_root: Path) -> ExternalCohortAvailability:
    """Verify whether NASA Randomized Battery Usage archives exist locally."""
    hits = [
        str(p)
        for p in data_root.rglob("RW*.mat")
        if "EV_Battery_Feature_Pipeline_Package" not in str(p)
    ]
    if hits:
        return ExternalCohortAvailability(
            cohort="NASA_RW",
            status="AVAILABLE",
            paths_found=sorted(hits),
            reason="NASA RW .mat files found locally.",
        )
    return ExternalCohortAvailability(
        cohort="NASA_RW",
        status="MISSING_LOCALLY",
        paths_found=[],
        reason="Only NASA PCoE B0005-B0044 (Nasa-Battery-main.zip) found locally; NASA Randomized Battery Usage absent.",
    )
