"""Stage 0 regression tests: passive EC-SSM/Kalman mean equivalence, active update divergence, & CI/manifest integrity."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from src_v2.pack_validation import wltp_pack_loader
from src_v2.scheduling_v2.estimators_v2 import CorrectedECSSMV2, LinearKalmanDriftV2
from src_v2.scheduling_v2.manifest_and_data import CausalCellTrajectoryV2
from src_v2.tte_experiments.run_all_tte_phases import sha256_file
from src_v2.tte_experiments.stage0_equivalence_and_repro import run_shared_action_trace_pair, run_step_trace_pair
from src_v2.scheduling_v2.risk_constrained_scheduler import SequentialRiskConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_cells(n: int = 8, T: int = 16) -> list[CausalCellTrajectoryV2]:
    rng = np.random.default_rng(7)
    out = []
    for i in range(n):
        t_hr = np.full(T, 240.0, dtype=float)
        t_hr[0] = 0.0
        ah = np.full(T, 8.0, dtype=float)
        ah[0] = 0.0
        cum_ah = np.cumsum(ah)
        days = np.cumsum(t_hr) / 24.0
        temp = np.full(T, 25.0, dtype=float)
        dod = np.full(T, 0.5, dtype=float)
        dod[0] = 0.0
        slope = 0.015 + 0.002 * i
        h = np.clip(1.0 - slope * np.arange(T) - 0.0005 * (np.arange(T) ** 1.3) + rng.normal(0.0, 0.003, size=T), 0.55, 1.01)
        h[0] = 1.0
        qf = np.column_stack([1.0 - h + rng.normal(0.0, 0.015, size=T), np.ones(T)])
        out.append(
            CausalCellTrajectoryV2(
                physical_cell_id=f"SYN:C{i:02d}",
                cohort="SYN",
                protocol="SYN_TEST",
                q0_ah=2.0,
                t_steps=np.arange(T, dtype=int),
                elapsed_days=days,
                delta_ah_norm=ah,
                delta_t_hr=t_hr,
                temp_c=temp,
                dod_step=dod,
                cum_ah_norm=cum_ah,
                h_true=h,
                quick_features=qf,
                quick_feature_names=("q_proxy", "ir_available"),
                has_quick_test=True,
                rpt_repeat_sd_rel=0.003,
                quick_available_mask=np.ones(T, dtype=bool),
            )
        )
    return out


class TestStage0EquivalenceAndRepro(unittest.TestCase):
    def test_requests_and_wltp_pack_loader_import(self) -> None:
        import requests

        self.assertTrue(hasattr(requests, "get"))
        self.assertTrue(hasattr(wltp_pack_loader, "CORA_API_DATASET_URL"))

    def test_passive_mean_equivalence_and_variance_divergence(self) -> None:
        trajs = _make_synthetic_cells(8, 16)
        train_tr, test_tr = trajs[:6], trajs[6]
        ec = CorrectedECSSMV2(h_crit=0.80, seed=42).fit(train_tr)
        kal = LinearKalmanDriftV2(h_crit=0.80, seed=42).fit(train_tr)

        rows = run_step_trace_pair(test_tr, ec, kal, h_crit=0.80)
        self.assertEqual(len(rows), 15)
        max_mean_diff = max(r["abs_mean_diff"] for r in rows)
        max_sigma_diff = max(r["abs_sigma_diff"] for r in rows)
        # In pure passive open-loop mode with zero updates after t=0, point means match identically
        self.assertLess(max_mean_diff, 1e-11)
        # Meanwhile covariance propagation MUST differ independently
        self.assertGreater(max_sigma_diff, 1e-4)

    def test_active_diagnostic_updates_diverge_ec_ssm_and_kalman(self) -> None:
        trajs = _make_synthetic_cells(8, 16)
        train_tr, test_tr = trajs[:6], trajs[6]
        # Inject an explicit noisy quick-test perturbation so Huber/recovery state differentiates EC-SSM from Kalman
        test_tr.quick_features[3, 0] += 0.12
        ec = CorrectedECSSMV2(h_crit=0.80, seed=42).fit(train_tr)
        kal = LinearKalmanDriftV2(h_crit=0.80, seed=42).fit(train_tr)
        cfg = SequentialRiskConfig(h_crit=0.80, allow_res_check=False)

        rows = run_shared_action_trace_pair(test_tr, ec, kal, cfg, seed=42)
        max_mean_diff = max(r["abs_mean_diff"] for r in rows)
        self.assertGreater(max_mean_diff, 1e-4)

    def test_v1_frozen_manifest_lf_consistent_across_os(self) -> None:
        m_path = PROJECT_ROOT / "outputs_v2" / "tte_experiments" / "FROZEN_PUBLICATION_MANIFEST.json"
        data = json.loads(m_path.read_text(encoding="utf-8"))
        for entry in data["files"]:
            fp = PROJECT_ROOT / entry["path"]
            self.assertEqual(entry["sha256"], sha256_file(fp), f"SHA-256 mismatch on {entry['path']}")
            if entry["path"].endswith((".csv", ".json", ".md", ".py")):
                self.assertNotIn(b"\r\n", fp.read_bytes(), f"CRLF detected in {entry['path']}; enforce LF")


if __name__ == "__main__":
    unittest.main()
