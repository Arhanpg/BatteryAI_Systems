"""Single-command reproducible runner & publication manifest freezer for Phases 1-6."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_phase_commands(
    project_root: Path,
    phases: list[int],
    data_root: Path,
    external_pack_root: Path,
    workers: int | None,
    check_mit_remote: bool,
) -> list[tuple[int, list[str]]]:
    py = sys.executable
    w_flag = ["--workers", str(int(workers))] if workers is not None else []
    cmds: dict[int, list[str]] = {
        1: [
            py,
            "-m",
            "src_v2.tte_experiments.phase1_data_audit",
            "--project-root",
            str(project_root),
            "--data-root",
            str(data_root),
            *(["--check-mit-remote"] if check_mit_remote else []),
        ],
        2: [
            py,
            "-m",
            "src_v2.tte_experiments.phase2_estimator_policy",
            "--project-root",
            str(project_root),
        ],
        3: [
            py,
            "-m",
            "src_v2.tte_experiments.phase3_cost_pareto",
            "--project-root",
            str(project_root),
            *w_flag,
        ],
        4: [
            py,
            "-m",
            "src_v2.tte_experiments.phase4_calibration_ablations",
            "--project-root",
            str(project_root),
            *w_flag,
        ],
        5: [
            py,
            "-m",
            "src_v2.pack_validation.capacity_check_analysis",
            "--project-root",
            str(project_root),
            "--external-pack-root",
            str(external_pack_root),
            *(["--workers", str(int(workers))] if workers is not None else ["--workers", "6"]),
        ],
        6: [
            py,
            "-m",
            "src_v2.tte_experiments.phase6_generalization",
            "--project-root",
            str(project_root),
        ],
    }
    return [(p, cmds[p]) for p in phases if p in cmds]


def build_frozen_publication_manifest(project_root: Path) -> dict[str, Any]:
    out_root = project_root / "outputs_v2" / "tte_experiments"
    manifest_path = out_root / "FROZEN_PUBLICATION_MANIFEST.json"
    cfg_path = project_root / "configs_v2" / "tte_experiments" / "TTE_EXPERIMENT_CONFIG.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    tracked_roots = [
        project_root / "configs_v2" / "tte_experiments",
        project_root / "src_v2" / "scheduling_v2",
        project_root / "src_v2" / "tte_experiments",
        project_root / "src_v2" / "pack_validation",
        project_root / "outputs_v2" / "tte_experiments",
        project_root / "RESEARCH_DEVELOPMENT" / "TTE_OFFLINE_STUDY",
    ]
    files: list[dict[str, Any]] = []
    for root in tracked_roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if p.resolve() == manifest_path.resolve():
                continue
            if "__pycache__" in p.parts:
                continue
            rel = p.relative_to(project_root).as_posix()
            files.append(
                {
                    "path": rel,
                    "bytes": int(p.stat().st_size),
                    "sha256": sha256_file(p),
                }
            )

    payload = {
        "protocol_id": cfg.get("protocol_id"),
        "config_sha256": sha256_file(cfg_path),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_tracked_files": len(files),
        "total_tracked_bytes": int(sum(x["bytes"] for x in files)),
        "files": files,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run frozen BatteryAI IEEE TTE Phases 1-6 pipeline.")
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--data-root", type=Path, default=Path(r"D:\Battery datasett"))
    p.add_argument("--external-pack-root", type=Path, default=Path(r"D:\Battery datasett\WLTP_Pack_DATA2395"))
    p.add_argument("--phases", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--check-mit-remote", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Print phase commands without executing them.")
    p.add_argument("--rebuild-manifest", action="store_true", help="Write outputs_v2/tte_experiments/FROZEN_PUBLICATION_MANIFEST.json.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    cmds = build_phase_commands(
        project_root=project_root,
        phases=list(args.phases),
        data_root=args.data_root,
        external_pack_root=args.external_pack_root,
        workers=args.workers,
        check_mit_remote=bool(args.check_mit_remote),
    )
    if args.dry_run:
        for phase, cmd in cmds:
            print(f"[DRY-RUN Phase {phase}] {' '.join(cmd)}")
    else:
        for phase, cmd in cmds:
            print(f"[Running Phase {phase}] {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, cwd=str(project_root), check=True)
    if args.rebuild_manifest or not args.dry_run:
        manifest = build_frozen_publication_manifest(project_root)
        print(
            f"FROZEN_PUBLICATION_MANIFEST.json updated: "
            f"{manifest['n_tracked_files']} files, {manifest['total_tracked_bytes']} bytes, "
            f"config_sha256={manifest['config_sha256'][:12]}..."
        )


if __name__ == "__main__":
    main()
