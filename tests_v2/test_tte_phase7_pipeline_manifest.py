"""Verification tests for Phase 7 unified pipeline runner & frozen publication manifest."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from src_v2.tte_experiments.run_all_tte_phases import build_phase_commands, sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestPhase7PipelineAndManifest(unittest.TestCase):
    def test_build_phase_commands_order_and_flags(self) -> None:
        cmds = build_phase_commands(
            project_root=PROJECT_ROOT,
            phases=[1, 2, 3, 4, 5, 6],
            data_root=Path(r"D:\Battery datasett"),
            external_pack_root=Path(r"D:\Battery datasett\WLTP_Pack_DATA2395"),
            workers=8,
            check_mit_remote=True,
        )
        self.assertEqual([p for p, _ in cmds], [1, 2, 3, 4, 5, 6])
        self.assertIn("--check-mit-remote", cmds[0][1])
        self.assertIn("src_v2.pack_validation.capacity_check_analysis", cmds[4][1])
        self.assertIn("--workers", cmds[2][1])

    def test_frozen_publication_manifest_sha256_integrity(self) -> None:
        manifest_path = PROJECT_ROOT / "outputs_v2" / "tte_experiments" / "FROZEN_PUBLICATION_MANIFEST.json"
        self.assertTrue(manifest_path.exists(), "FROZEN_PUBLICATION_MANIFEST.json must exist")
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        cfg_path = PROJECT_ROOT / "configs_v2" / "tte_experiments" / "TTE_EXPERIMENT_CONFIG.json"
        self.assertEqual(data["config_sha256"], sha256_file(cfg_path))
        self.assertGreaterEqual(data["n_tracked_files"], 50)
        by_path = {entry["path"]: entry for entry in data["files"]}
        required = [
            "configs_v2/tte_experiments/TTE_EXPERIMENT_CONFIG.json",
            "outputs_v2/tte_experiments/phase_2_estimator_policy/FULL_4_ESTIMATOR_5_POLICY_RESULTS.csv",
            "outputs_v2/tte_experiments/phase_3_pareto_cost/PARETO_FRONTIER_RESULTS.csv",
            "outputs_v2/tte_experiments/phase_4_calibration_ablations/ALGORITHM_ABLATION_RESULTS.csv",
            "outputs_v2/tte_experiments/phase_5_wltp_pack/WLTP_PACK_REPLAY_RESULTS.csv",
            "outputs_v2/tte_experiments/phase_6_generalization/COMPUTATIONAL_BENCHMARK_RESULTS.csv",
            "RESEARCH_DEVELOPMENT/TTE_OFFLINE_STUDY/TTE_MANUSCRIPT_READINESS.md",
        ]
        for rel in required:
            self.assertIn(rel, by_path, f"Missing from frozen manifest: {rel}")
            disk_file = PROJECT_ROOT / rel
            self.assertTrue(disk_file.exists(), f"Missing tracked file on disk: {rel}")
            self.assertEqual(by_path[rel]["sha256"], sha256_file(disk_file), f"SHA-256 mismatch on {rel}")


if __name__ == "__main__":
    unittest.main()
