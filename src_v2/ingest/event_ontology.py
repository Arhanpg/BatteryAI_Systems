"""Standardized EC-SSM v2 measurement event ontology.

Resolves the legacy prompt-document discrepancy (0-5 vs 0-7 and 99) by enforcing
one canonical schema across all parsers, observation models, configs, and tests.
"""
from __future__ import annotations

from enum import IntEnum
from pathlib import Path
from typing import Any

from .common import CONFIGS_V2_ROOT, write_json


class EventCode(IntEnum):
    """Unified EC-SSM v2 event classification codes."""

    DIAG_FULL_CANONICAL = 0
    DIAG_FULL_NONCANONICAL = 1
    OP_PARTIAL_VOLTAGE = 2
    OP_PARTIAL_DURATION = 3
    OP_DYNAMIC_RANDOM = 4
    CHARGE_CC = 5
    CHARGE_CV = 6
    REST_RELAXATION = 7
    UNKNOWN_QUARANTINED = 99


DIAGNOSTIC_CODES = frozenset({EventCode.DIAG_FULL_CANONICAL, EventCode.DIAG_FULL_NONCANONICAL})
OPERATIONAL_CODES = frozenset(
    {EventCode.OP_PARTIAL_VOLTAGE, EventCode.OP_PARTIAL_DURATION, EventCode.OP_DYNAMIC_RANDOM}
)
AUXILIARY_CHARGE_CODES = frozenset({EventCode.CHARGE_CC, EventCode.CHARGE_CV})

EVENT_METADATA: dict[int, dict[str, Any]] = {
    int(EventCode.DIAG_FULL_CANONICAL): {
        "name": "DIAG_FULL_CANONICAL",
        "category": "diagnostic",
        "description": "Complete diagnostic discharge under declared cohort reference protocol P0.",
        "updates_health_likelihood": True,
        "requires_full_cutoff": True,
    },
    int(EventCode.DIAG_FULL_NONCANONICAL): {
        "name": "DIAG_FULL_NONCANONICAL",
        "category": "diagnostic",
        "description": "Complete full-cutoff diagnostic discharge at non-canonical rate or temperature.",
        "updates_health_likelihood": True,
        "requires_full_cutoff": True,
    },
    int(EventCode.OP_PARTIAL_VOLTAGE): {
        "name": "OP_PARTIAL_VOLTAGE",
        "category": "operational",
        "description": "Partial discharge terminated at a raised cutoff voltage.",
        "updates_health_likelihood": True,
        "requires_full_cutoff": False,
    },
    int(EventCode.OP_PARTIAL_DURATION): {
        "name": "OP_PARTIAL_DURATION",
        "category": "operational",
        "description": "Fixed-duration or mission-scheduled incomplete discharge.",
        "updates_health_likelihood": True,
        "requires_full_cutoff": False,
    },
    int(EventCode.OP_DYNAMIC_RANDOM): {
        "name": "OP_DYNAMIC_RANDOM",
        "category": "operational",
        "description": "Dynamic, random-walk, or drive-cycle partial discharge.",
        "updates_health_likelihood": True,
        "requires_full_cutoff": False,
    },
    int(EventCode.CHARGE_CC): {
        "name": "CHARGE_CC",
        "category": "auxiliary",
        "description": "Constant-current charging segment; auxiliary only if admissible.",
        "updates_health_likelihood": False,
        "requires_full_cutoff": False,
    },
    int(EventCode.CHARGE_CV): {
        "name": "CHARGE_CV",
        "category": "auxiliary",
        "description": "Constant-voltage charging segment; auxiliary only if admissible.",
        "updates_health_likelihood": False,
        "requires_full_cutoff": False,
    },
    int(EventCode.REST_RELAXATION): {
        "name": "REST_RELAXATION",
        "category": "state_transition_only",
        "description": "Rest/zero-current interval driving reversible relaxation state eta only.",
        "updates_health_likelihood": False,
        "requires_full_cutoff": False,
    },
    int(EventCode.UNKNOWN_QUARANTINED): {
        "name": "UNKNOWN_QUARANTINED",
        "category": "quarantined",
        "description": "Unknown, corrupted, spike-contaminated, or non-aging event excluded from primary likelihood.",
        "updates_health_likelihood": False,
        "requires_full_cutoff": False,
    },
}


def valid_event_code(code: int) -> bool:
    """Return True if integer event code is in standardized {0..7, 99} ontology."""
    return int(code) in EVENT_METADATA


def event_name(code: int) -> str:
    """Return standardized string label for an integer event code."""
    return EVENT_METADATA[int(code)]["name"]


def export_ontology_config(path: Path | None = None) -> Path:
    """Persist canonical ontology JSON schema into configs_v2/event_ontology.json."""
    target = path or (CONFIGS_V2_ROOT / "event_ontology.json")
    payload = {
        "ontology_version": "2.0.0",
        "legacy_conflict_resolved": "Standardized strictly to {0,1,2,3,4,5,6,7,99}; legacy 0-5 table retired.",
        "events": {str(k): v for k, v in EVENT_METADATA.items()},
    }
    return write_json(target, payload)
