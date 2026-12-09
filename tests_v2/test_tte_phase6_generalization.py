"""Phase 6 Unit Tests: SIL Benchmark Safety Interlocks & Latency Reporting Contract."""
from __future__ import annotations

import json
from dataclasses import replace
import unittest
from pathlib import Path
import numpy as np

from src_v2.scheduling_v2.estimators_v2 import build_estimators_v2
from src_v2.scheduling_v2.sil_controller_v2 import run_sil_benchmark_v2
from tests_v2.test_tte_phase2_leak_free import _synth_cell


class Phase6GeneralizationTests(unittest.TestCase):
    def test_sil_controller_latency_and_interlock(self) -> None:
        cells = []
        for i in range(12):
            c = _synth_cell(f"S_{i}", seed=40 + i)
            n = len(c.h_true)
            qf6 = np.column_stack([
                np.linspace(0.0, 0.01, n),
                np.ones(n),
                np.full(n, 25.0),
                np.full(n, 15.0),
                np.full(n, 0.6),
                np.full(n, 25.0),
            ])
            c = replace(
                c,
                quick_features=qf6,
                quick_feature_names=("delta_ir_ohm", "ir_available", "charge_duration_min", "cc_duration_min", "cv_ratio", "temp_mean_c"),
            )
            cells.append(c)
        est = build_estimators_v2(h_crit=0.80, seed=42)["ec_ssm"].fit(cells[:8])
        out_json = Path("outputs_v2/tte_experiments/phase_6_generalization/_test_sil_smoke.json")
        res = run_sil_benchmark_v2(est, cells[8:], out_json)
        self.assertTrue(res["safety_interlock_verified"])
        self.assertLess(res["p99_latency_ms"], 10.0)
        self.assertFalse(res["uses_future_traj_proxy"])
        if out_json.exists():
            out_json.unlink()


if __name__ == "__main__":
    unittest.main()
