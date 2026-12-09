"""Phase 3 Unit Tests: Non-Dominated Pareto Frontier Logic & Multi-Scenario Re-Selection."""
from __future__ import annotations

import unittest
import numpy as np

from src_v2.tte_experiments.phase3_cost_pareto import COST_SCENARIOS, compute_pareto_nondominated


class Phase3CostParetoTests(unittest.TestCase):
    def test_pareto_nondominated_exact(self) -> None:
        effort = np.array([10.0, 12.0, 20.0, 25.0, 20.0])
        fs = np.array([0.030, 0.035, 0.010, 0.012, 0.005])
        flags = compute_pareto_nondominated(effort, fs)
        # idx 0 (10, 0.030): non-dominated
        # idx 1 (12, 0.035): dominated by idx 0
        # idx 2 (20, 0.010): dominated by idx 4 (20, 0.005)
        # idx 3 (25, 0.012): dominated by idx 4 (20, 0.005)
        # idx 4 (20, 0.005): non-dominated
        self.assertEqual(flags, [True, False, False, False, True])

    def test_cost_grid_coverage(self) -> None:
        cfs_set = {s[0] for s in COST_SCENARIOS if s[1] == 1.0 and s[2] == 1.0}
        self.assertEqual(cfs_set, {4.0, 8.0, 12.0, 20.0, 30.0})
        grid_2d = {(s[0], s[1]) for s in COST_SCENARIOS if s[0] in {4.0, 12.0, 30.0} and s[2] == 1.0}
        self.assertEqual(len(grid_2d), 9)


if __name__ == "__main__":
    unittest.main()
