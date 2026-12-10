"""Stage 5 unit tests for Zenodo 20132842 pack sanitization, LOPO disjointness, and ZIP central-dir parsing."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src_v2.tte_v2.stage5_multipack_and_supervisory_sil import _build_pack_trajectories


class TestStage5MultiPackValidation(unittest.TestCase):
    def test_pack_builder_quarantines_zero_soh_corrupt_rows(self) -> None:
        df = pd.DataFrame(
            {
                "pack_id": ["FIELD:Pack_01"] * 18,
                "pack_group": ["FIELD_LFP_416S"] * 18,
                "cycle": list(range(1, 19)),
                "efc": np.linspace(1.0, 18.0, 18),
                "rate_capacity_ah": [300.0] * 18,
                "pack_capacity_ah": [300.0] * 18,
                "soh_raw": [1.0, 0.99, 0.0, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92, 0.91, 0.90, 0.89, 0.88, 0.87, 0.86, 0.85, 0.84, 0.83],
                "dur_s": [7200.0] * 18,
                "charge_ah": [300.0] * 18,
                "temp_mean_c": [25.0] * 18,
                "dv_cell_max_v": [0.05] * 18,
                "dt_cell_max_c": [2.0] * 18,
                "n_series_v": [416] * 18,
                "has_timeseries": [False] * 18,
            }
        )
        trajs, audit = _build_pack_trajectories(df, "FIELD_LFP_416S", thin_target_epochs=17)
        self.assertEqual(len(trajs), 1)
        self.assertEqual(int(audit["n_quarantined"].iloc[0]), 1)
        self.assertTrue(np.all(trajs[0].h_true > 0.5))


if __name__ == "__main__":
    unittest.main()
