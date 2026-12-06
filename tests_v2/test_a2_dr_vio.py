"""Unit & integration tests for Candidate A2 (DR-VIO): no leakage, Bayes VOI, ACI, depot queue, & HIL."""
from __future__ import annotations

import unittest
import numpy as np

from src_v2.ingest.mit_cleaned_445mb import compute_consecutive_eol_cycle
from src_v2.scheduling.cohort_adapter import CellTrajectory
from src_v2.scheduling.dr_vio import (
    AdaptiveConformalState,
    DiagnosticCostConfig,
    bayes_decision_risk,
    compute_action_voi,
    expected_posterior_risk,
)
from src_v2.scheduling.e2w_hil_interface import E2WBMSPacket, E2WHILController
from src_v2.scheduling.estimators import build_all_estimators
from src_v2.scheduling.policies import ALL_EIGHT_POLICIES, PolicyParams, replay_cell_policy
from src_v2.scheduling.swap_depot_sim import SCENARIOS, simulate_swap_depot_fleet


def _make_synthetic_cell(cid: str = "SYNTH_1", n: int = 30, slope: float = 0.008) -> CellTrajectory:
    rng = np.random.default_rng(abs(hash(cid)) % 10000)
    t = np.arange(n, dtype=float)
    d_ah = np.full(n, 2.0, dtype=float)
    d_ah[0] = 0.0
    d_hr = np.full(n, 24.0, dtype=float)
    d_hr[0] = 0.0
    temp = np.full(n, 28.0, dtype=float)
    dod = np.ones(n, dtype=float)
    dod[0] = 0.0
    h = np.clip(1.0 - slope * t + rng.normal(0.0, 0.002, size=n), 0.55, 1.02)
    h[0] = 1.0
    qfeat = np.column_stack([1.0 - h + rng.normal(0.0, 0.012, size=n), t * 0.01])
    return CellTrajectory(
        physical_cell_id=cid,
        cohort="SYNTH",
        protocol="P1",
        q0_ah=2.0,
        t_steps=t,
        elapsed_days=np.cumsum(d_hr) / 24.0,
        delta_ah_norm=d_ah,
        delta_t_hr=d_hr,
        temp_c=temp,
        dod_step=dod,
        cum_ah_norm=np.cumsum(d_ah),
        h_true=h,
        quick_features=qfeat,
        quick_feature_names=("q_fade_proxy", "q_age"),
        rpt_repeat_sd_rel=0.003,
    )


class A2DRVIOTests(unittest.TestCase):
    def test_mit_consec_eol_helper(self) -> None:
        cyc = np.arange(1, 11, dtype=float)
        soh = np.array([0.90, 0.79, 0.82, 0.79, 0.78, 0.77, 0.76, 0.75, 0.74, 0.73])
        hit, c_hit = compute_consecutive_eol_cycle(cyc, soh, threshold=0.80, consec=5)
        self.assertTrue(hit)
        self.assertEqual(c_hit, 4.0)

    def test_bayes_risk_and_preposterior_monotonicity(self) -> None:
        cfg = DiagnosticCostConfig()
        vo_healthy = compute_action_voi(0.95, 0.015, 0.025, 0.004, cfg)
        self.assertLess(vo_healthy["r_prior"], 0.01)
        self.assertLess(vo_healthy["voi_full"], 0.0)
        self.assertLess(vo_healthy["voi_quick"], 0.0)

        r_prior = bayes_decision_risk(0.81, 0.035, cfg.h_crit, cfg.c_fs, cfg.c_fa)
        r_post_q = expected_posterior_risk(0.81, 0.035, 0.025, cfg.h_crit, cfg.c_fs, cfg.c_fa)
        r_post_f = expected_posterior_risk(0.81, 0.035, 0.004, cfg.h_crit, cfg.c_fs, cfg.c_fa)
        self.assertLessEqual(r_post_f, r_post_q + 1e-12)
        self.assertLessEqual(r_post_q, r_prior + 1e-12)

    def test_adaptive_conformal_update_bounds(self) -> None:
        aci = AdaptiveConformalState(scale_s=1.0, alpha_target=0.05, gamma=0.10)
        for _ in range(10):
            s = aci.update(y_true=0.70, mu_pred=0.90, sigma_raw=0.01)
        self.assertGreater(s, 1.2)
        self.assertLessEqual(s, aci.max_scale)
        for _ in range(250):
            s = aci.update(y_true=0.85, mu_pred=0.85, sigma_raw=0.05)
        self.assertGreaterEqual(s, aci.min_scale)
        self.assertLess(s, 1.0)

    def test_strict_causality_future_corruption_invariance(self) -> None:
        train = [_make_synthetic_cell(f"TR_{i}") for i in range(6)]
        tr_a = _make_synthetic_cell("TE_CAUSAL", n=20)
        h_corrupt = tr_a.h_true.copy()
        h_corrupt[10:] = 0.50
        tr_b = CellTrajectory(**{**tr_a.__dict__, "h_true": h_corrupt})

        for ename, est in build_all_estimators(seed=42).items():
            est.fit(train)
            st_a = est.init_state(tr_a)
            st_b = est.init_state(tr_b)
            for t in range(10):
                pa = est.predict_before_action(st_a, tr_a, t)
                pb = est.predict_before_action(st_b, tr_b, t)
                self.assertAlmostEqual(pa.h_hat, pb.h_hat, places=10, msg=f"{ename} leaked future at {t}")
                self.assertAlmostEqual(pa.sigma, pb.sigma, places=10)
                if t in (0, 4):
                    est.observe_diagnostic(st_a, tr_a, t, "full_rpt")
                    est.observe_diagnostic(st_b, tr_b, t, "full_rpt")

    def test_all_eight_policies_and_depot_and_hil(self) -> None:
        train = [_make_synthetic_cell(f"TR_{i}", slope=0.007 + 0.001 * (i % 3)) for i in range(8)]
        test = [_make_synthetic_cell(f"TE_{i}", slope=0.008 + 0.001 * (i % 2)) for i in range(6)]
        est = build_all_estimators(seed=42)["ec_ssm"].fit(train)
        cfg = DiagnosticCostConfig()
        par = PolicyParams()

        for pol in ALL_EIGHT_POLICIES:
            res = replay_cell_policy(test[0], est, pol, par, cfg, seed=42)
            self.assertEqual(res.n_full_rpt + res.n_quick_test + res.n_defer, res.n_opportunities)
            self.assertTrue(np.isfinite(res.mean_step_combined_cost))

        scen = SCENARIOS["base_balanced"]
        dep_res = simulate_swap_depot_fleet(test, est, par, "queue_aware_dr_vio", scen, seed=42)
        self.assertLessEqual(dep_res["peak_bay_utilization"], 1.0001)
        self.assertTrue(np.isfinite(dep_res["mean_step_total_cost"]))

        ctrl = E2WHILController(est, cfg=cfg)
        pkt_ok = E2WBMSPacket("TE_0", 60.0, 30.0, 0, 2.0, 1.0, 32.0, 15.0, 12.0, 0.3)
        out_ok = ctrl.step_packet(pkt_ok, traj_proxy=test[0], t_idx=0)
        self.assertFalse(out_ok.safety_override_triggered)
        self.assertLess(out_ok.compute_latency_ms, 50.0)

        pkt_hot = E2WBMSPacket("TE_0", 60.0, 30.0, 1, 2.0, 1.0, 62.0, 15.0, 12.0, 0.3)
        out_hot = ctrl.step_packet(pkt_hot, traj_proxy=test[0], t_idx=1)
        self.assertTrue(out_hot.safety_override_triggered)
        self.assertEqual(out_hot.recommended_action, "safety_quarantine")
