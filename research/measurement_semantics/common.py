from __future__ import annotations

import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIRS = {"CALCE": "University of maryland", "MIT": "MIT Standford", "XJTU": "XJTU Dataset"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def source_for(path: Path, root: Path) -> str | None:
    try: relative = path.relative_to(root)
    except ValueError: return None
    return next((source for source, directory in SOURCE_DIRS.items() if relative.parts and relative.parts[0] == directory), None)


def candidate_identity(source: str, archive: str, member: str) -> tuple[str, str, str]:
    """Return only a candidate—not a verified physical-cell identity."""
    stem = Path(archive).stem if archive else Path(member).stem
    parent = str(Path(member).parent).replace("\\", "/")
    if source == "CALCE":
        channel = next(iter(re.findall(r"(?:channel|ch)[ _-]?(\d+)", member, re.I)), "UNKNOWN")
        return stem, channel, f"CALCE:{stem}:{Path(member).stem}"
    if source == "MIT":
        batch = Path(member).stem
        return batch, "MATLAB_INDEX_UNRESOLVED", f"MIT:{batch}:MATLAB_INDEX_UNRESOLVED"
    match = re.search(r"(?:Batch[-_ ]?)(\d+)", parent, re.I)
    batch = f"Batch-{match.group(1)}" if match else "BATCH_UNRESOLVED"
    battery = next(iter(re.findall(r"battery[-_ ]?(\d+)", Path(member).stem, re.I)), "UNKNOWN")
    return batch, battery, f"XJTU:{batch}:battery-{battery}"


def part_provenance() -> pd.DataFrame:
    rows=[]
    for path in (ROOT / "outputs" / "phase1" / "parts").glob("*/*.parquet"):
        try:
            frame = pd.read_parquet(path, columns=["source", "cell_id", "source_file", "source_member", "cycle_index"])
        except Exception as exc:
            rows.append({"part_path": str(path.relative_to(ROOT)), "read_error": f"{type(exc).__name__}: {exc}"}); continue
        if frame.empty: continue
        first=frame.iloc[0]
        rows.append({"part_path":str(path.relative_to(ROOT)), "source":first.source, "source_cell_id":first.cell_id,
                     "source_file":str(first.source_file), "source_member":str(first.source_member),
                     "records":int(len(frame)), "cycle_min":int(frame.cycle_index.min()), "cycle_max":int(frame.cycle_index.max())})
    return pd.DataFrame(rows)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(data, indent=2), encoding="utf-8")
