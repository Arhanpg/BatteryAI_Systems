"""Unified runner & publication manifest freezer for Version 2 IEEE TTE Stages 0-6."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


TEXT_EXTENSIONS = {".py", ".csv", ".json", ".md", ".tex"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_stage_commands(
    project_root: Path,
    stages: list[int],
    workers: int | None,
) -> list[tuple[int, list[str]]]:
    py = sys.executable
    w_flag = ["--workers", str(int(workers))] if workers is not None else []
    cmds: dict[int, list[str]] = {
        0: [
            py,
            "-m",
            "src_v2.tte_experiments.stage0_equivalence_and_repro",
            "--project-root",
            str(project_root),
        ],
        2: [
            py,
            "-m",
            "src_v2.tte_v2.stage2_matrix_v2",
            "--project-root",
            str(project_root),
            *w_flag,
        ],
        3: [
            py,
            "-m",
            "src_v2.tte_v2.stage3_ablations_robustness_v2",
            "--project-root",
            str(project_root),
            *w_flag,
        ],
        4: [
            py,
            "-m",
            "src_v2.tte_v2.stage4_ev_operational_economics",
            "--project-root",
            str(project_root),
        ],
        5: [
            py,
            "-m",
            "src_v2.tte_v2.stage5_multipack_and_supervisory_sil",
            "--project-root",
            str(project_root),
        ],
        6: [
            py,
            "-m",
            "src_v2.tte_v2.generate_architecture_fig1",
            "--project-root",
            str(project_root),
        ],
    }
    return [(s, cmds[s]) for s in stages if s in cmds]


def get_tracked_v2_roots(project_root: Path) -> list[Path]:
    return [
        project_root / "configs_v2" / "tte_experiments",
        project_root / "src_v2" / "tte_v2",
        project_root / "outputs_v2" / "tte_experiments_v2",
        project_root / "RESEARCH_DEVELOPMENT" / "TTE_OFFLINE_STUDY_V2",
    ]


def build_frozen_v2_manifest(project_root: Path) -> dict[str, Any]:
    out_root = project_root / "outputs_v2" / "tte_experiments_v2"
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "FROZEN_V2_PUBLICATION_MANIFEST.json"
    cfg_path = project_root / "configs_v2" / "tte_experiments" / "TTE_EXPERIMENT_CONFIG.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    files: list[dict[str, Any]] = []
    crlf_files: list[str] = []
    for root in get_tracked_v2_roots(project_root):
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if p.resolve() == manifest_path.resolve():
                continue
            if "__pycache__" in p.parts:
                continue
            if p.suffix.lower() in TEXT_EXTENSIONS:
                raw = p.read_bytes()
                if b"\r\n" in raw:
                    crlf_files.append(p.relative_to(project_root).as_posix())
            rel = p.relative_to(project_root).as_posix()
            files.append(
                {
                    "path": rel,
                    "bytes": int(p.stat().st_size),
                    "sha256": sha256_file(p),
                }
            )

    if crlf_files:
        raise ValueError(
            f"CRLF line endings detected in tracked v2 text files (violates .gitattributes LF parity): {crlf_files}"
        )

    payload = {
        "program": "BatteryAI_Systems_IEEE_TTE_V2",
        "protocol_id": cfg.get("protocol_id"),
        "config_sha256": sha256_file(cfg_path),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_tracked_files": len(files),
        "total_tracked_bytes": int(sum(x["bytes"] for x in files)),
        "files": files,
    }
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=2) + "\n")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run BatteryAI IEEE TTE Version 2 Stages 0-6 pipeline.")
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--stages", type=int, nargs="+", default=[0, 2, 3, 4, 5, 6])
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="Print stage commands without executing them.")
    p.add_argument(
        "--rebuild-manifest",
        action="store_true",
        help="Write outputs_v2/tte_experiments_v2/FROZEN_V2_PUBLICATION_MANIFEST.json.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    cmds = build_stage_commands(
        project_root=project_root,
        stages=list(args.stages),
        workers=args.workers,
    )
    if args.dry_run:
        for stage, cmd in cmds:
            print(f"[DRY-RUN Stage {stage}] {' '.join(cmd)}")
    else:
        for stage, cmd in cmds:
            print(f"[Running Stage {stage}] {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=str(project_root), check=True)
    if args.rebuild_manifest or not args.dry_run:
        manifest = build_frozen_v2_manifest(project_root)
        print(
            f"FROZEN_V2_PUBLICATION_MANIFEST.json updated: "
            f"{manifest['n_tracked_files']} files, {manifest['total_tracked_bytes']} bytes, "
            f"config_sha256={manifest['config_sha256'][:12]}..."
        )


if __name__ == "__main__":
    main()
