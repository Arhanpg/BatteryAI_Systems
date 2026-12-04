"""Shared filesystem, hashing, timestamp, and config utilities for v2."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_V2_ROOT = PROJECT_ROOT / "data_v2"
CONFIGS_V2_ROOT = PROJECT_ROOT / "configs_v2"
OUTPUTS_V2_ROOT = PROJECT_ROOT / "outputs_v2"
RESEARCH_DEV_ROOT = PROJECT_ROOT / "RESEARCH_DEVELOPMENT"
REPORTS_V2_ROOT = RESEARCH_DEV_ROOT / "reports"
DEFAULT_EXTERNAL_DATA_ROOT = Path(r"D:\Battery datasett")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(payload: bytes) -> str:
    """Return SHA-256 hex digest of an in-memory buffer."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Stream-compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> Path:
    """Deterministically serialize JSON with parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
