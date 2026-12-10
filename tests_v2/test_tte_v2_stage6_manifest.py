"""Stage 6 reproducibility tests for the Version 2 runner and frozen manifest."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from src_v2.tte_v2.run_all_v2_stages import (
    TEXT_EXTENSIONS,
    build_stage_commands,
    get_tracked_v2_roots,
    parse_args,
    sha256_file,
)


class Stage6V2ManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.project_root = Path(__file__).resolve().parents[1]

    def test_v2_runner_cli_and_stage_commands(self) -> None:
        args = parse_args(["--stages", "0", "2", "5", "--workers", "4", "--dry-run"])
        self.assertTrue(args.dry_run)
        self.assertEqual(args.workers, 4)
        cmds = build_stage_commands(self.project_root, stages=args.stages, workers=args.workers)
        self.assertEqual([s for s, _ in cmds], [0, 2, 5])
        self.assertIn("src_v2.tte_v2.stage2_matrix_v2", " ".join(cmds[1][1]))
        self.assertIn("--workers 4", " ".join(cmds[1][1]))
        self.assertIn("src_v2.tte_v2.stage5_multipack_and_supervisory_sil", " ".join(cmds[2][1]))

    def test_all_v2_tracked_text_files_use_lf_and_match_frozen_manifest(self) -> None:
        manifest_path = (
            self.project_root / "outputs_v2" / "tte_experiments_v2" / "FROZEN_V2_PUBLICATION_MANIFEST.json"
        )
        self.assertTrue(manifest_path.exists(), f"Missing frozen v2 manifest: {manifest_path}")
        self.assertNotIn(b"\r\n", manifest_path.read_bytes(), "FROZEN_V2_PUBLICATION_MANIFEST.json contains CRLF")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = {entry["path"]: entry for entry in manifest["files"]}
        self.assertGreaterEqual(len(entries), 30)

        for root in get_tracked_v2_roots(self.project_root):
            self.assertTrue(root.exists(), f"Missing tracked v2 root: {root}")
            for p in root.rglob("*"):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                if p.resolve() == manifest_path.resolve():
                    continue
                rel = p.relative_to(self.project_root).as_posix()
                if p.suffix.lower() in TEXT_EXTENSIONS:
                    self.assertNotIn(b"\r\n", p.read_bytes(), f"CRLF detected in tracked v2 text file: {rel}")
                self.assertIn(rel, entries, f"Tracked v2 file missing from frozen manifest: {rel}")
                self.assertEqual(int(p.stat().st_size), int(entries[rel]["bytes"]), f"Size mismatch for {rel}")
                self.assertEqual(sha256_file(p), entries[rel]["sha256"], f"SHA-256 mismatch for {rel}")


if __name__ == "__main__":
    unittest.main()
