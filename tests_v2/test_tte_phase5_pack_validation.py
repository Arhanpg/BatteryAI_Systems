"""Phase 5 Unit Tests: WLTP Pack Gap-Handling, Imbalance Metrics, & Capacity-Check Feasibility Gate."""
from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src_v2.pack_validation.pack_features import audit_capacity_check_events
from src_v2.pack_validation.pack_replay import run_causal_pack_replay
from src_v2.pack_validation.wltp_pack_loader import CELL_VOLTAGE_COLS, CELL_TEMP_COLS, BRANCH_CURRENT_COLS, summarize_cycle_dataframe


class Phase5PackValidationTests(unittest.TestCase):
    def test_gap_isolation_and_imbalance_metrics(self) -> None:
        # Build synthetic 6-row table with a 3600s gap between index 2 and index 3
        ts = pd.to_datetime([
            "2025-05-01 00:00:00",
            "2025-05-01 00:00:01",
            "2025-05-01 00:00:02",
            "2025-05-01 01:00:02",
            "2025-05-01 01:00:03",
            "2025-05-01 01:00:04",
        ])
        data = {
            "Cycle": [1] * 6,
            "Semicycle": ["Capacity check Discharge"] * 6,
            "Timestamp": ts.astype(str),
            "Current_Actual_Battery [A]": [-1.8] * 6,
            "Voltage_Actual_Battery [V]": [50.0, 48.0, 46.0, 40.0, 39.0, 38.2],
            "Resistance_Actual_Battery_IT5101 [Ohm]": [0.06] * 6,
            "Temperature_IN_Chamber [degC]": [25.0] * 6,
            "Current_Actual_P1 [A]": [-0.5] * 6,
            "Current_Actual_P2 [A]": [-0.6] * 6,
            "Current_Actual_P3 [A]": [-0.7] * 6,
        }
        for i, col in enumerate(CELL_VOLTAGE_COLS):
            data[col] = [4.0 + (0.05 if i == 0 else 0.0)] * 6
        for i, col in enumerate(CELL_TEMP_COLS):
            if "P3S11" in col:
                data[col] = [651.0] * 6  # Faulty open thermistor sentinel must be masked
            else:
                data[col] = [25.0 + (2.0 if i == 0 else 0.0)] * 6

        df = pd.DataFrame(data)
        cyc_s, semi_s = summarize_cycle_dataframe(df, "Qtzl_Cycle_001_Capacity_check.parquet", "abc")
        # Only 4 valid 1-second intervals (1.8 A * 4 / 3600 = 0.002 Ah); must NOT integrate across 3600s gap!
        self.assertEqual(cyc_s["n_gaps_gt10s"], 1)
        self.assertAlmostEqual(cyc_s["ah_dis_pack"], 1.8 * 4.0 / 3600.0, places=7)
        self.assertAlmostEqual(cyc_s["dv_cell_mean_v"], 0.05, places=6)
        self.assertAlmostEqual(cyc_s["dt_cell_mean_c"], 2.0, places=6)
        self.assertAlmostEqual(cyc_s["di_branch_mean_a"], 0.2, places=6)
        # Gap splits into 2 contiguous semicycle blocks
        self.assertEqual(len(semi_s), 2)

    def test_capacity_check_gate_rejects_short_partial(self) -> None:
        semi = pd.DataFrame([
            {
                "cycle_num": 1, "block_id": 0, "semicycle": "Capacity check Discharge",
                "v_start_v": 50.2, "v_min_v": 41.0, "v_cell_min_end": 3.40,
                "i_batt_median_a": -1.6, "duration_hr": 1.2,
                "ah_dis_pack": 2.0, "ah_dis_p1": 0.7, "ah_dis_p2": 0.65, "ah_dis_p3": 0.65,
            },
            {
                "cycle_num": 10, "block_id": 0, "semicycle": "Capacity check Discharge",
                "v_start_v": 50.1, "v_min_v": 38.0, "v_cell_min_end": 2.95,
                "i_batt_median_a": -1.7, "duration_hr": 4.5,
                "ah_dis_pack": 7.6, "ah_dis_p1": 2.6, "ah_dis_p2": 2.5, "ah_dis_p3": 2.5,
            },
        ])
        aud = audit_capacity_check_events(semi, pd.DataFrame())
        self.assertEqual(bool(aud.loc[0, "is_valid_full_capacity_check"]), False)
        self.assertEqual(bool(aud.loc[1, "is_valid_full_capacity_check"]), True)


if __name__ == "__main__":
    unittest.main()
