"""Phase 2 Unit & Anti-Leakage Verification Tests (Parity with replay_cell_v2 & Zero-Test-Peeking Random Calibration)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np

from src_v2.scheduling_v2.estimators_v2 import build_estimators_v2
from src_v2.scheduling_v2.ju325_corrective_and_gate_d import _calibrate_baselines_local
from src_v2.scheduling_v2.manifest_and_data import CausalCellTrajectoryV2
from src_v2.scheduling_v2.risk_constrained_scheduler import SequentialRiskConfig, replay_cell_v2
from src_v2.tte_experiments.common_eval import (
    calibrate_random_action_probs_train_only,
    eval_policy_on_cell,
    evaluate_passive_estimator_on_cell,
    holm_bonferroni,
)


def _synth_cell(cid: str, n: int = 20, has_quick: bool = True, seed: int = 0) -> CausalCellTrajectoryV2:
    rng = np.random.default_rng(seed)
    steps = np.arange(n, dtype=float)
    days = steps * 8.0
    h = np.clip(1.0 - 0.013 * steps - 0.0005 * np.maximum(steps - 8, 0) ** 2 + rng.normal(0.0, 0.002, n), 0.65, 1.02)
    h[0] = 1.0
    q_mask = np.ones(n, dtype=bool) if has_quick else np.zeros(n, dtype=bool)
    if has_quick and n > 6:
        q_mask[2] = False
        q_mask[4] = False
    return CausalCellTrajectoryV2(
        physical_cell_id=cid,
        cohort="SYNTH",
        protocol="SYNTH_PROTO",
        q0_ah=2.0,
        t_steps=steps,
        elapsed_days=days,
        delta_ah_norm=np.concatenate([[0.0], np.full(n - 1, 2.0)]),
        delta_t_hr=np.concatenate([[0.0], np.diff(days) * 24.0]),
        temp_c=np.full(n, 25.0),
        dod_step=np.full(n, 0.8),
        cum_ah_norm=steps * 2.0,
        h_true=h,
        quick_features=np.column_stack([1.0 - h + rng.normal(0, 0.005, n), np.ones(n)]),
        quick_feature_names=("q_proxy", "ir_avail"),
        has_quick_test=has_quick,
        rpt_repeat_sd_rel=0.003,
        quick_available_mask=q_mask,
    )


class Phase2AntiLeakageTests(unittest.TestCase):
    def test_eval_policy_exact_parity_with_replay_cell_v2(self) -> None:
        tr_cells = [_synth_cell(f"TR_{i}", seed=10 + i) for i in range(12)]
        te_cell = _synth_cell("TE_0", seed=99)
        est = build_estimators_v2(h_crit=0.80, seed=42)["ec_ssm"].fit(tr_cells)
        cfg = SequentialRiskConfig(h_crit=0.80, horizon_H=3, risk_epsilon=0.02, allow_res_check=False)
        bp = _calibrate_baselines_local(tr_cells, est, 0.80, target_full_rate=0.16)

        for pol in ("fixed_time", "uncertainty_threshold", "myopic_1step_voi", "mkr_rcs"):
            r_old = replay_cell_v2(te_cell, est, pol, cfg, bp, param_tag=0.02, seed=42)
            r_new = eval_policy_on_cell(te_cell, est, pol, cfg, bp, seed=42)
            self.assertAlmostEqual(r_new["decision_cost"], r_old.mean_step_combined_cost, places=11)
            self.assertAlmostEqual(r_new["false_safe_rate"], r_old.false_safe_rate, places=11)
            self.assertEqual(r_new["full_rpt_count"], r_old.n_full_rpt)
            self.assertEqual(r_new["quick_test_count"], r_old.n_quick_test)

    def test_random_calibration_uses_only_train_cells_never_test_actions(self) -> None:
        tr_cells = [_synth_cell(f"TR_{i}", seed=20 + i) for i in range(14)]
        cfg = SequentialRiskConfig(h_crit=0.80, horizon_H=3, risk_epsilon=0.02, allow_res_check=False)
        probs = calibrate_random_action_probs_train_only(tr_cells, "ec_ssm", selected_cfg=cfg, seed=42)

        # Invariant probabilities <= 1.0 per stratum and zero res_check when allow_res_check=False
        self.assertEqual(probs["passive_only_p_quick"], 0.0)
        self.assertEqual(probs["passive_only_p_res"], 0.0)
        self.assertEqual(probs["quick_only_p_res"], 0.0)
        self.assertLessEqual(probs["quick_only_p_full"] + probs["quick_only_p_quick"], 1.0 + 1e-12)
        self.assertLessEqual(probs["res_quick_p_full"] + probs["res_quick_p_quick"] + probs["res_quick_p_res"], 1.0 + 1e-12)

        # Re-evaluating on a passive-only test cell must never fire quick_test or res_check
        passive_te = _synth_cell("TE_PASSIVE", has_quick=False, seed=77)
        est = build_estimators_v2(h_crit=0.80, seed=42)["ec_ssm"].fit(tr_cells)
        bp = _calibrate_baselines_local(tr_cells, est, 0.80, target_full_rate=0.16)
        res = eval_policy_on_cell(passive_te, est, "random_train_calibrated", cfg, bp, seed=1001, random_probs=probs)
        self.assertEqual(res["quick_test_count"], 0)
        self.assertEqual(res["res_check_count"], 0)
        pm = evaluate_passive_estimator_on_cell(passive_te, est, h_crit=0.80, horizon_H=3)
        self.assertTrue(np.isfinite(pm["soh_mae"]))
        self.assertTrue(np.isfinite(pm["brier_risk_H3"]))

    def test_holm_bonferroni_monotonicity(self) -> None:
        adj = holm_bonferroni([0.005, 0.04, 0.01, 0.50])
        self.assertAlmostEqual(adj[0], 0.020)
        self.assertAlmostEqual(adj[2], 0.030)
        self.assertAlmostEqual(adj[1], 0.080)
        self.assertAlmostEqual(adj[3], 0.500)


if __name__ == "__main__":
    unittest.main()
