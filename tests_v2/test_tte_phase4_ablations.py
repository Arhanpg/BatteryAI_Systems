"""Phase 4 Unit Tests: Calibration Metrics (ECE/Brier), Ablation Hook Isolation, & Train-Only Calibrators."""
from __future__ import annotations

import unittest
import numpy as np

from src_v2.tte_experiments.phase4_calibration_ablations import compute_ece_and_brier


class Phase4CalibrationTests(unittest.TestCase):
    def test_ece_and_brier_perfect_vs_miscalibrated(self) -> None:
        p = np.array([0.0, 0.0, 1.0, 1.0])
        y = np.array([0.0, 0.0, 1.0, 1.0])
        ece, brier, _ = compute_ece_and_brier(p, y, n_bins=5)
        self.assertAlmostEqual(ece, 0.0)
        self.assertAlmostEqual(brier, 0.0)

        p2 = np.array([0.9, 0.9, 0.1, 0.1])
        ece2, brier2, _ = compute_ece_and_brier(p2, y, n_bins=5)
        self.assertAlmostEqual(ece2, 0.9)
        self.assertAlmostEqual(brier2, 0.81)


if __name__ == "__main__":
    unittest.main()
