"""Stage 4 unit tests for dwell-overlap math and TUMFTM EV operational scenario calculations."""
from __future__ import annotations

import unittest

import numpy as np

from src_v2.tte_v2.stage4_ev_operational_economics import compute_dwell_overlap_hours


class TestStage4EVOperationalEconomics(unittest.TestCase):
    def test_dwell_overlap_no_unnecessary_parked_penalty(self) -> None:
        # 10 quick tests (0.25h), 20 res checks (0.05h), 4 full RPTs (3.5h)
        # Buffer = 0.35h -> quick and res have ZERO spillover; full RPT overflows (3.5 - 0.35) * p_unplanned
        ov = compute_dwell_overlap_hours(
            n_full=np.array([4.0]),
            n_quick=np.array([10.0]),
            n_res=np.array([20.0]),
            dur_full_hr=3.5,
            dur_quick_hr=0.25,
            dur_res_hr=0.05,
            dwell_buffer_hr=0.35,
            p_unplanned_full=0.90,
        )
        expected = 4.0 * 0.90 * (3.5 - 0.35)
        self.assertAlmostEqual(float(ov[0]), expected, places=9)

    def test_dwell_overlap_zero_when_buffer_exceeds_full_rpt(self) -> None:
        ov = compute_dwell_overlap_hours(
            n_full=np.array([5.0]),
            n_quick=np.array([5.0]),
            n_res=np.array([5.0]),
            dur_full_hr=3.5,
            dur_quick_hr=0.25,
            dur_res_hr=0.05,
            dwell_buffer_hr=8.0,
            p_unplanned_full=1.0,
        )
        self.assertAlmostEqual(float(ov[0]), 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
