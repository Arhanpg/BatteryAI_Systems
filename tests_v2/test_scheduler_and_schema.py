"""Verify R5 causal diagnostic trigger policy, schema framing, and Stage 7 audit helpers."""
from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src_v2.eval.run_stage3_disproof import predictions_to_frame
from src_v2.models.diagnostic_scheduler import simulate_trigger_policy_on_sigma
from src_v2.models.ec_ssm import CellOnlinePrediction
from src_v2.registry import ensure_prediction_schema


class SchedulerAndSchemaTests(unittest.TestCase):
    def test_trigger_policy_and_schema_builder(self) -> None:
        sig = np.array([0.005, 0.010, 0.020, 0.005, 0.022, 0.005])
        err = np.array([0.004, 0.008, 0.025, 0.003, 0.032, 0.004])
        res = simulate_trigger_policy_on_sigma(sig, err, delta_risk=0.03, z_alpha=1.96, cooldown_events=2, max_spacing_events=50)
        self.assertGreaterEqual(res["n_triggers"], 2.0)

        df = pd.DataFrame(
            {
                "physical_cell_id": ["C1", "C1", "C1"],
                "source_family": ["XJTU", "XJTU", "XJTU"],
                "source_batch": ["Batch-4", "Batch-4", "Batch-4"],
                "cycle_index": [1, 2, 3],
                "event_seq_index": [1, 2, 3],
                "event_code": [0, 2, 0],
                "cum_ah_dis_ah": [1.8, 3.0, 4.8],
                "is_diagnostic": [True, False, True],
                "q_ref_p0_ah": [1.98, np.nan, 1.95],
                "q_ref0_ah": [1.98, 1.98, 1.98],
            }
        )
        pred = CellOnlinePrediction(
            physical_cell_id="C1",
            q_hat_ah=np.array([1.97, 1.96, 1.94]),
            q_hat_std_ah=np.array([0.01, 0.015, 0.012]),
            p_filter_var=np.array([1e-4, 2.25e-4, 1.44e-4]),
            epistemic_var=np.zeros(3),
            r_hat=np.full(3, -7.0),
            eta_hat=np.zeros(3),
            log_lik=np.zeros(3),
        )
        out = predictions_to_frame(df, [pred], "EXP", "RUN1", "ec_ssm", "B", "F0")
        checked = ensure_prediction_schema(out)
        self.assertEqual(len(checked), 3)
        self.assertTrue(bool(checked["predicted_before_anchor"].all()))


if __name__ == "__main__":
    unittest.main()
