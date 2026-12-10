"""Stage 1 unit tests for Regime-Aware Modality-Gated MK-RCS v2 (leak-free gate, innovation reject, OOD detection)."""
from __future__ import annotations

import inspect
import unittest

import numpy as np

from src_v2.scheduling_v2.estimators_v2 import CorrectedECSSMV2
from src_v2.scheduling_v2.ju325_corrective_and_gate_d import _calibrate_baselines_local
from src_v2.scheduling_v2.risk_constrained_scheduler import SequentialRiskConfig
from src_v2.tte_v2 import regime_scheduler
from src_v2.tte_v2.regime_scheduler import RegimeGateConfig, eval_regime_v2_on_cell, fit_regime_gate_params
from tests_v2.test_tte_v2_stage0_equivalence import _make_synthetic_cells


class TestStage1RegimeScheduler(unittest.TestCase):
    def test_zero_dataset_name_hardcoding_in_regime_scheduler(self) -> None:
        src = inspect.getsource(regime_scheduler)
        for forbidden in ("JU325", "MIT_CHARGE", "NASA_PCOE", "XJTU_NCM", "CALCE_LCO"):
            self.assertNotIn(forbidden, src, f"Gate must not branch on dataset name {forbidden}")

    def test_innovation_rejection_blocks_corrupt_quick_update(self) -> None:
        trajs = _make_synthetic_cells(10, 16)
        train_tr, test_tr = trajs[:8], trajs[8]
        # Corrupt quick_features at steps >= 4 so predicted quick SOH jumps far away from belief
        test_tr.quick_features[4:, 0] -= 0.60
        est = CorrectedECSSMV2(h_crit=0.80, seed=42).fit(train_tr)
        cfg = SequentialRiskConfig(h_crit=0.80, allow_res_check=False)
        bp = _calibrate_baselines_local(train_tr, est, 0.80, target_full_rate=0.16)
        gate_strict = RegimeGateConfig(
            quick_oof_rmse_max=0.25,  # allow entering multi-step initially so innovation gate handles shock
            quick_gain_min=0.01,
            innov_reject_z=1.5,
            ood_temp_z_max=10.0,
            train_quick_oof_rmse=0.01,
            train_temp_centers=(25.0,),
            train_temp_scale=5.0,
        )
        out = eval_regime_v2_on_cell(test_tr, est, cfg, bp, gate_strict, seed=42, return_step_trace=True)
        # Either innovation rejection or unreliable quick fallback must trigger without corrupting MAE catastrophically
        self.assertGreaterEqual(out["n_innov_rejected"] + out["n_unrel_fallback"], 1)
        self.assertLess(out["soh_mae"], 0.15)

    def test_ood_temperature_shift_triggers_conservative_fallback(self) -> None:
        trajs = _make_synthetic_cells(10, 14)
        for i, tr in enumerate(trajs[:8]):
            tr.temp_c[:] = 4.0 if i < 4 else 43.0
        trajs[8].temp_c[:] = 24.0  # Unseen interior temperature gap
        train_tr, test_tr = trajs[:8], trajs[8]
        est = CorrectedECSSMV2(h_crit=0.80, seed=42).fit(train_tr)
        cfg = SequentialRiskConfig(h_crit=0.80, allow_res_check=False)
        bp = _calibrate_baselines_local(train_tr, est, 0.80, target_full_rate=0.16)
        dummy_probs = {"res_quick_p_full": 0.15, "res_quick_p_quick": 0.0, "res_quick_p_res": 0.0,
                       "quick_only_p_full": 0.15, "quick_only_p_quick": 0.1, "quick_only_p_res": 0.0,
                       "passive_only_p_full": 0.15, "passive_only_p_quick": 0.0, "passive_only_p_res": 0.0}
        gate = fit_regime_gate_params(train_tr, est, "ec_ssm", cfg, bp, dummy_probs, seed=42)
        out = eval_regime_v2_on_cell(test_tr, est, cfg, bp, gate, seed=42)
        self.assertGreater(out["n_ood_fallback"], 0)


if __name__ == "__main__":
    unittest.main()
