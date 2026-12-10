"""Stage 3 unit tests for 8-config v2 ablations and deterministic measurement degradation injector."""
from __future__ import annotations

import unittest

import numpy as np

from src_v2.tte_v2.stage3_ablations_robustness_v2 import ABLATION_SPECS, _apply_degradation_to_traj
from tests_v2.test_tte_v2_stage0_equivalence import _make_synthetic_cells


class TestStage3AblationsAndDegradation(unittest.TestCase):
    def test_eight_ablation_configurations_complete(self) -> None:
        self.assertEqual(len(ABLATION_SPECS), 8)
        names = [a for a, _ in ABLATION_SPECS]
        self.assertEqual(names[0], "A_full_v2")
        self.assertEqual(names[-1], "H_always_v1")

    def test_degradation_injector_deterministic_and_preserves_shape(self) -> None:
        tr = _make_synthetic_cells(2, 16)[0]
        d1, m1 = _apply_degradation_to_traj(tr, dropout_prob=0.25, contiguous_dropout_len=2, delay_steps=1, noise_mult=1.5, seed=42)
        d2, m2 = _apply_degradation_to_traj(tr, dropout_prob=0.25, contiguous_dropout_len=2, delay_steps=1, noise_mult=1.5, seed=42)
        self.assertTrue(np.array_equal(m1, m2))
        self.assertTrue(np.allclose(d1.quick_features, d2.quick_features))
        self.assertLess(int(m1.sum()), len(tr.h_true))
        self.assertAlmostEqual(d1.rpt_repeat_sd_rel, tr.rpt_repeat_sd_rel * 1.5, places=9)


if __name__ == "__main__":
    unittest.main()
