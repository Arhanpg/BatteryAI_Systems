"""Stage 2 regression test validating the 7-policy inner-selection matrix & Pareto helper."""
from __future__ import annotations

import unittest

import numpy as np

from src_v2.scheduling_v2.estimators_v2 import CorrectedECSSMV2
from src_v2.scheduling_v2.ju325_corrective_and_gate_d import _calibrate_baselines_local
from src_v2.scheduling_v2.risk_constrained_scheduler import SequentialRiskConfig
from src_v2.tte_v2.regime_scheduler import fit_regime_gate_params
from src_v2.tte_v2.stage2_matrix_v2 import V2_POLICIES, _pareto_mask
from tests_v2.test_tte_v2_stage0_equivalence import _make_synthetic_cells


class TestStage2MatrixV2(unittest.TestCase):
    def test_v2_policy_tuple_and_pareto_mask(self) -> None:
        self.assertEqual(len(V2_POLICIES), 7)
        self.assertIn("val_selected_static", V2_POLICIES)
        self.assertIn("mkr_rcs_v2", V2_POLICIES)
        eff = np.array([10.0, 20.0, 25.0, 30.0])
        fs = np.array([0.03, 0.01, 0.02, 0.005])
        mask = _pareto_mask(eff, fs)
        # (25, 0.02) is dominated by (20, 0.01)
        self.assertEqual(mask.tolist(), [True, True, False, True])

    def test_val_selected_static_chosen_without_test_cells(self) -> None:
        trajs = _make_synthetic_cells(10, 14)
        tr_cells = trajs[:8]
        est = CorrectedECSSMV2(h_crit=0.80, seed=42).fit(tr_cells)
        cfg = SequentialRiskConfig(h_crit=0.80, allow_res_check=False)
        bp = _calibrate_baselines_local(tr_cells, est, 0.80, target_full_rate=0.16)
        dummy_probs = {
            "res_quick_p_full": 0.15, "res_quick_p_quick": 0.0, "res_quick_p_res": 0.0,
            "quick_only_p_full": 0.15, "quick_only_p_quick": 0.05, "quick_only_p_res": 0.0,
            "passive_only_p_full": 0.15, "passive_only_p_quick": 0.0, "passive_only_p_res": 0.0,
        }
        gate = fit_regime_gate_params(tr_cells, est, "ec_ssm", cfg, bp, dummy_probs, seed=42)
        self.assertIn(gate.val_selected_static_policy, V2_POLICIES[:5])


if __name__ == "__main__":
    unittest.main()
