"""Create a resumable, lossless Markdown forensic export of a filesystem tree.

The canonical copy of every input file is written as chunked Base64 records.  This
is deliberately independent of file type: it preserves bytes for CSV/XLSX/MAT,
model checkpoints, images, archives, executables, and undecodable text alike.
For human review, text files receive a readable rendering, MAT files receive a
metadata record, and ZIP files receive a member manifest (and, optionally,
lossless records for each archive member).

The output is an *export*, not a Git repository.  It may be larger than the
input corpus and should normally be stored on a local/external archival volume.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


TEXT_SUFFIXES = {
    ".bat", ".bib", ".c", ".cc", ".cfg", ".conf", ".cpp", ".csv",
    ".css", ".h", ".hpp", ".html", ".ini", ".ipynb", ".java", ".js",
    ".json", ".md", ".m", ".py", ".r", ".rst", ".sh", ".sql", ".tex",
    ".toml", ".ts", ".txt", ".xml", ".yaml", ".yml",
}
SKIP_DIR_NAMES = {".git", "__pycache__", ".pytest_cache"}
MANIFEST_FIELDS = [
    "source_path", "kind", "size_bytes", "sha256", "status", "markdown_parts",
    "semantic_parts", "error",
]


def posix_relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def sha256_file(path: Path, block: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while data := handle.read(block):
            digest.update(data)
    return digest.hexdigest()


def file_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".mat":
        return "matlab_mat"
    if suffix == ".zip":
        return "zip_archive"
    if suffix in TEXT_SUFFIXES:
        return "text"
    return "binary"


class MarkdownParts:
    """Append records to Markdown files without letting any part exceed the limit."""

    def __init__(self, out_dir: Path, max_bytes: int) -> None:
        self.out_dir = out_dir
        self.max_bytes = max_bytes
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.part = self._next_part_number()
        self.path: Path | None = None
        self.handle = None
        self.bytes_written = 0
        self.used: list[str] = []

    def _next_part_number(self) -> int:
        existing = sorted(self.out_dir.glob("forensic_part_*.md"))
        if not existing:
            return 1
        return max(int(item.stem.rsplit("_", 1)[1]) for item in existing) + 1

    def _open(self) -> None:
        self.path = self.out_dir / f"forensic_part_{self.part:06d}.md"
        self.handle = self.path.open("w", encoding="utf-8", newline="\n")
        header = f"# Forensic Export Part {self.part:06d}\n\n"
        self.handle.write(header)
        self.bytes_written = len(header.encode("utf-8"))
        self.used.append(str(self.path))

    def _rotate(self) -> None:
        if self.handle:
            self.handle.close()
        self.part += 1
        self.path = None
        self.handle = None
        self._open()

    def record(self, heading: str, metadata: dict[str, object], payload: str,
               language: str = "text") -> str:
        if self.handle is None:
            self._open()
        meta = "\n".join(f"- **{key}:** `{value}`" for key, value in metadata.items())
        fence = "````````````````````````````````"
        record = f"## {heading}\n\n{meta}\n\n{fence}{language}\n{payload}\n{fence}\n\n"
        encoded = record.encode("utf-8")
        if len(encoded) > self.max_bytes:
            raise ValueError("A record exceeded max_bytes; reduce --binary-block-bytes.")
        if self.bytes_written + len(encoded) > self.max_bytes and self.bytes_written > 40:
            self._rotate()
        assert self.handle is not None and self.path is not None
        self.handle.write(record)
        self.bytes_written += len(encoded)
        return self.path.name

    def close(self) -> None:
        if self.handle:
            self.handle.close()


def iter_files(root: Path, output: Path, include_git: bool, excluded: tuple[Path, ...] = ()) -> Iterable[Path]:
    output_resolved = output.resolve()
    excluded_resolved = tuple(item.resolve() for item in excluded)
    def omitted(candidate: Path) -> bool:
        resolved = candidate.resolve()
        return resolved.is_relative_to(output_resolved) or any(resolved.is_relative_to(item) for item in excluded_resolved)
    for current, dirs, names in os.walk(root):
        current_path = Path(current)
        dirs[:] = [
            name for name in dirs
            if (include_git or name not in SKIP_DIR_NAMES)
            and not omitted(current_path / name)
        ]
        for name in sorted(names):
            candidate = current_path / name
            if candidate.is_file() and not omitted(candidate):
                yield candidate


def write_lossless_bytes(writer: MarkdownParts, source_name: str, origin: str,
                         data_stream, size: int, digest: str, block_bytes: int,
                         kind: str) -> list[str]:
    """Base64 encode a stream in independently valid records."""
    parts: list[str] = []
    index = 0
    while data := data_stream.read(block_bytes):
        index += 1
        payload = base64.b64encode(data).decode("ascii")
        parts.append(writer.record(
            f"Lossless bytes: {source_name} (segment {index})",
            {"origin": origin, "kind": kind, "sha256": digest,
             "segment": index, "encoding": "base64", "source_size_bytes": size},
            payload, "base64",
        ))
    if index == 0:
        parts.append(writer.record(
            f"Lossless bytes: {source_name} (empty file)",
            {"origin": origin, "kind": kind, "sha256": digest,
             "encoding": "base64", "source_size_bytes": size},
            "", "base64",
        ))
    return parts


def write_text_view(writer: MarkdownParts, path: Path, relative: str,
                    max_chars: int = 2_000_000) -> list[str]:
    """Write a readable view. Canonical losslessness remains Base64 above."""
    try:
        value = path.read_text(encoding="utf-8", errors="surrogateescape")
    except Exception as exc:  # canonical record still exists
        return [writer.record(f"Text rendering failed: {path.name}", {"origin": relative}, repr(exc))]
    result: list[str] = []
    for number, start in enumerate(range(0, len(value) or 1, max_chars), 1):
        result.append(writer.record(
            f"Readable text: {path.name} (segment {number})",
            {"origin": relative, "segment": number, "encoding": "utf-8 with surrogateescape"},
            value[start:start + max_chars], "text",
        ))
    return result


def mat_metadata(path: Path) -> dict[str, object]:
    """Extract MAT structure metadata; raw bytes remain the authoritative values."""
    info: dict[str, object] = {"path": str(path), "reader": None, "variables": []}
    try:
        from scipy.io import whosmat  # type: ignore
        info["reader"] = "scipy.io.whosmat"
        info["variables"] = [
            {"name": name, "shape": list(shape), "class": cls}
            for name, shape, cls in whosmat(path)
        ]
        return info
    except Exception as scipy_error:
        info["scipy_error"] = repr(scipy_error)
    try:
        import h5py  # type: ignore
        entries: list[dict[str, object]] = []
        with h5py.File(path, "r") as handle:
            def visitor(name, item):
                if isinstance(item, h5py.Dataset):
                    entries.append({"name": name, "kind": "dataset", "shape": list(item.shape),
                                    "dtype": str(item.dtype), "nbytes": int(item.nbytes)})
                else:
                    entries.append({"name": name, "kind": "group"})
            handle.visititems(visitor)
        info["reader"] = "h5py"
        info["variables"] = entries
    except Exception as hdf_error:
        info["hdf5_error"] = repr(hdf_error)
    return info


def archive_manifest(path: Path) -> list[dict[str, object]]:
    members: list[dict[str, object]] = []
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            members.append({"member_path": item.filename, "is_directory": item.is_dir(),
                            "compressed_size": item.compress_size, "uncompressed_size": item.file_size,
                            "crc32": f"{item.CRC:08x}"})
    return members


@dataclass
class Config:
    root: Path
    output: Path
    max_part_bytes: int
    binary_block_bytes: int
    include_git: bool
    expand_archives: bool
    resume: bool
    max_files: int | None
    excluded: tuple[Path, ...]


def existing_successes(manifest_path: Path) -> set[tuple[str, str]]:
    if not manifest_path.exists():
        return set()
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        return {(row["source_path"], row["sha256"]) for row in csv.DictReader(handle) if row["status"] == "complete"}


def export_one(path: Path, config: Config, writer: MarkdownParts) -> dict[str, str]:
    relative = posix_relative(path, config.root)
    kind = file_kind(path)
    size = path.stat().st_size
    digest = sha256_file(path)
    with path.open("rb") as handle:
        raw_parts = write_lossless_bytes(writer, path.name, relative, handle, size, digest,
                                         config.binary_block_bytes, kind)
    semantic_parts: list[str] = []
    if kind == "text":
        semantic_parts = write_text_view(writer, path, relative)
    elif kind == "matlab_mat":
        semantic_parts = [writer.record(
            f"MATLAB MAT metadata: {path.name}",
            {"origin": relative, "note": "All original MAT values are retained losslessly in the Base64 records."},
            json.dumps(mat_metadata(path), ensure_ascii=False, indent=2, default=str), "json")]
    elif kind == "zip_archive":
        members = archive_manifest(path)
        semantic_parts.append(writer.record(
            f"ZIP member manifest: {path.name}",
            {"origin": relative, "member_count": len(members),
             "note": "All archive bytes are already retained in the Base64 records."},
            json.dumps(members, ensure_ascii=False, indent=2), "json"))
        if config.expand_archives:
            with zipfile.ZipFile(path) as archive:
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    member_origin = f"{relative}::{member.filename}"
                    member_digest = hashlib.sha256()
                    # Hash first, then reopen the ZIP member for export.  This avoids
                    # loading multi-gigabyte archive members into memory.
                    with archive.open(member) as stream:
                        while data := stream.read(config.binary_block_bytes):
                            member_digest.update(data)
                    with archive.open(member) as stream:
                        semantic_parts.extend(write_lossless_bytes(
                            writer, Path(member.filename).name, member_origin, stream, member.file_size,
                            member_digest.hexdigest(), config.binary_block_bytes, "zip_member"))
    return {"source_path": relative, "kind": kind, "size_bytes": str(size), "sha256": digest,
            "status": "complete", "markdown_parts": ";".join(raw_parts),
            "semantic_parts": ";".join(semantic_parts), "error": ""}


def preflight(config: Config) -> tuple[int, int]:
    source_bytes = sum(item.stat().st_size for item in iter_files(config.root, config.output, config.include_git, config.excluded))
    probe = config.output
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free_bytes = shutil.disk_usage(probe).free
    return source_bytes, free_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Root directory to export.")
    parser.add_argument("--output", type=Path, required=True, help="New/existing export directory; it is excluded from traversal.")
    parser.add_argument("--max-part-mib", type=int, default=32, help="Maximum size per Markdown file (default: 32 MiB).")
    parser.add_argument("--binary-block-mib", type=int, default=18, help="Input bytes per Base64 record (default: 18 MiB).")
    parser.add_argument("--include-git", action="store_true", help="Include .git internals; off by default.")
    parser.add_argument("--expand-archives", action="store_true", help="Also write each ZIP member as Base64. This greatly increases export size.")
    parser.add_argument("--resume", action="store_true", help="Skip files with a completed matching SHA-256 in the manifest.")
    parser.add_argument("--max-files", type=int, help="Process at most this many files; useful for a smoke test.")
    parser.add_argument("--exclude", type=Path, action="append", default=[],
                        help="Directory or file to exclude; may be repeated.")
    parser.add_argument("--dry-run", action="store_true", help="Only report source/free-disk estimates.")
    parser.add_argument("--allow-insufficient-space", action="store_true", help="Proceed even if free space is below the conservative estimate.")
    args = parser.parse_args()
    config = Config(args.root.resolve(), args.output.resolve(), args.max_part_mib * 1024 * 1024,
                    args.binary_block_mib * 1024 * 1024, args.include_git, args.expand_archives,
                    args.resume, args.max_files, tuple(item.resolve() for item in args.exclude))
    if not config.root.is_dir():
        raise SystemExit(f"Root does not exist or is not a directory: {config.root}")
    if config.output == config.root:
        raise SystemExit("Output directory cannot be the same as --root.")
    drive_root = Path(config.output.anchor) if config.output.anchor else config.output.parent
    if not drive_root.exists():
        raise SystemExit(
            f"Output drive is unavailable: {drive_root}. Connect that drive or choose an existing path, "
            "for example D:\\Battery datasett\\FULL_FORENSIC_AUDIT_EXPORT."
        )
    source_bytes, free_bytes = preflight(config)
    # Base64 adds 4/3; readable text and archive expansion can add more.
    multiplier = 3.0 if config.expand_archives else 1.6
    required = int(source_bytes * multiplier)
    preflight_message = {"root": str(config.root), "output": str(config.output), "source_bytes": source_bytes,
                         "estimated_required_bytes": required, "free_bytes": free_bytes,
                         "expand_archives": config.expand_archives, "include_git": config.include_git}
    print(json.dumps(preflight_message, indent=2))
    if args.dry_run:
        return
    if free_bytes < required and not args.allow_insufficient_space:
        raise SystemExit("Insufficient free disk space for the conservative export estimate. "
                         "Free space, choose another volume, reduce scope, or explicitly pass --allow-insufficient-space.")
    config.output.mkdir(parents=True, exist_ok=True)
    manifest_path = config.output / "forensic_manifest.csv"
    completed = existing_successes(manifest_path) if config.resume else set()
    needs_header = not manifest_path.exists() or not config.resume
    if not config.resume and manifest_path.exists():
        raise SystemExit(f"Output already contains a manifest: {manifest_path}. Use --resume or choose a new output directory.")
    writer = MarkdownParts(config.output / "markdown_parts", config.max_part_bytes)
    processed = skipped = failed = 0
    started = time.time()
    with manifest_path.open("a", encoding="utf-8", newline="") as manifest_handle:
        csv_writer = csv.DictWriter(manifest_handle, fieldnames=MANIFEST_FIELDS)
        if needs_header:
            csv_writer.writeheader()
        for path in iter_files(config.root, config.output, config.include_git, config.excluded):
            if config.max_files is not None and processed + skipped >= config.max_files:
                break
            relative = posix_relative(path, config.root)
            try:
                digest = sha256_file(path)
                if (relative, digest) in completed:
                    skipped += 1
                    continue
                row = export_one(path, config, writer)
                processed += 1
            except Exception as exc:
                failed += 1
                row = {"source_path": relative, "kind": file_kind(path), "size_bytes": str(path.stat().st_size if path.exists() else ""),
                       "sha256": "", "status": "failed", "markdown_parts": "", "semantic_parts": "",
                       "error": f"{exc!r}\n{traceback.format_exc(limit=3)}"}
            csv_writer.writerow(row)
            manifest_handle.flush()
            if (processed + failed) % 25 == 0:
                print(json.dumps({"processed": processed, "skipped": skipped, "failed": failed,
                                  "last": relative, "elapsed_seconds": round(time.time() - started, 1)}))
    writer.close()
    summary = {"root": str(config.root), "output": str(config.output), "manifest": str(manifest_path),
               "markdown_directory": str(config.output / "markdown_parts"), "processed": processed,
               "skipped": skipped, "failed": failed, "elapsed_seconds": round(time.time() - started, 1)}
    (config.output / "EXPORT_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("FINAL_MARKDOWN_DIRECTORY=" + summary["markdown_directory"])
    print("FINAL_MANIFEST=" + summary["manifest"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
