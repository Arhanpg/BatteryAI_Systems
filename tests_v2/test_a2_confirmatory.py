"""Confirmatory A2 Gate 1-6 tests: prefix-invariance, OOF conformal split, knee risk guard, & SIL packet flow."""
from __future__ import annotations

import unittest
import numpy as np

from src_v2.scheduling_v2.estimators_v2 import build_estimators_v2
from src_v2.scheduling_v2.manifest_and_data import CausalCellTrajectoryV2
from src_v2.scheduling_v2.risk_constrained_scheduler import (
    DebiasedACIState,
    FairBaselineParams,
    SequentialRiskConfig,
    _select_mkr_rcs_action,
    replay_cell_v2,
)
from src_v2.scheduling_v2.sil_controller_v2 import BMSPacketV2, E2WSILControllerV2


def _make_traj(cid: str, n: int = 30, slope: float = 0.008, extra_tail: int = 0) -> CausalCellTrajectoryV2:
    rng = np.random.default_rng(abs(hash(cid)) % 10000)
    tot = n + extra_tail
    t = np.arange(tot, dtype=float)
    d_ah = np.full(tot, 2.0, dtype=float)
    d_ah[0] = 0.0
    d_hr = np.full(tot, 48.0, dtype=float)
    d_hr[0] = 0.0
    temp = np.full(tot, 26.0, dtype=float)
    dod = np.ones(tot, dtype=float)
    dod[0] = 0.0
    h = np.clip(1.0 - slope * t + rng.normal(0.0, 0.002, size=tot), 0.50, 1.02)
    h[0] = 1.0
    # Quick feature correlates with fade on first n, then corrupted if extra_tail > 0
    qfeat = np.column_stack([1.0 - h + rng.normal(0.0, 0.01, size=tot), np.ones(tot), np.full(tot, 25.0), np.full(tot, 15.0), np.full(tot, 0.3), temp])
    return CausalCellTrajectoryV2(
        physical_cell_id=cid,
        cohort="SYNTH_V2",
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
        quick_feature_names=("delta_ir_ohm", "ir_available", "charge_duration_min", "cc_duration_min", "cv_ratio", "temp_mean_c"),
        has_quick_test=True,
        rpt_repeat_sd_rel=0.003,
    )


class ConfirmatoryA2Tests(unittest.TestCase):
    def test_gate1_full_pipeline_prefix_invariance_different_horizons(self) -> None:
        """Identical prefixes up to t=12 MUST yield bit-identical estimates, quick obs, VOI, and actions even when future length & signals differ completely."""
        train = [_make_traj(f"TR_{i}", n=28, slope=0.007 + 0.001 * (i % 3)) for i in range(10)]
        t_long_base = _make_traj("PREFIX_TEST", n=18, slope=0.009, extra_tail=22)
        t_short = CausalCellTrajectoryV2(
            physical_cell_id="PREFIX_TEST",
            cohort=t_long_base.cohort,
            protocol=t_long_base.protocol,
            q0_ah=t_long_base.q0_ah,
            t_steps=t_long_base.t_steps[:18].copy(),
            elapsed_days=t_long_base.elapsed_days[:18].copy(),
            delta_ah_norm=t_long_base.delta_ah_norm[:18].copy(),
            delta_t_hr=t_long_base.delta_t_hr[:18].copy(),
            temp_c=t_long_base.temp_c[:18].copy(),
            dod_step=t_long_base.dod_step[:18].copy(),
            cum_ah_norm=t_long_base.cum_ah_norm[:18].copy(),
            h_true=t_long_base.h_true[:18].copy(),
            quick_features=t_long_base.quick_features[:18].copy(),
            quick_feature_names=t_long_base.quick_feature_names,
            has_quick_test=True,
            rpt_repeat_sd_rel=t_long_base.rpt_repeat_sd_rel,
        )
        # Create second trajectory with BIT-IDENTICAL prefix [:13], DIFFERENT future length (40 vs 18) & crashed future values!
        h_mod = t_long_base.h_true.copy()
        h_mod[13:] = 0.52
        qf_mod = t_long_base.quick_features.copy()
        qf_mod[13:] = 9.99
        days_mod = t_long_base.elapsed_days.copy()
        days_mod[13:] = days_mod[13:] + 500.0
        t_long = CausalCellTrajectoryV2(**{**t_long_base.__dict__, "h_true": h_mod, "quick_features": qf_mod, "elapsed_days": days_mod})

        cfg = SequentialRiskConfig()
        for ename, est in build_estimators_v2(h_crit=0.80, seed=42).items():
            est.fit(train)
            st_a, st_b = est.init_state(t_short), est.init_state(t_long)
            for t in range(13):
                pa = est.predict_before_action(st_a, t_short, t)
                pb = est.predict_before_action(st_b, t_long, t)
                self.assertAlmostEqual(pa.h_hat, pb.h_hat, places=11, msg=f"{ename} leaked horizon/future at step {t}")
                self.assertAlmostEqual(pa.sigma, pb.sigma, places=11)

                za, sqa = est.quick_model.predict_quick_params(t_short, t, float(st_a["D"][t]))
                zb, sqb = est.quick_model.predict_quick_params(t_long, t, float(st_b["D"][t]))
                self.assertAlmostEqual(za, zb, places=11, msg=f"Quick model leaked future horizon at step {t}")
                self.assertAlmostEqual(sqa, sqb, places=11)

                fd = np.full(3, 0.05)
                act_a, ra, _ = _select_mkr_rcs_action(pa, pa.sigma, sqa, 0.004, fd, t, 0.0, est, True, cfg)
                act_b, rb, _ = _select_mkr_rcs_action(pb, pb.sigma, sqb, 0.004, fd, t, 0.0, est, True, cfg)
                self.assertEqual(act_a, act_b)
                self.assertAlmostEqual(ra, rb, places=11)

                if t in (0, 5):
                    est.observe_diagnostic(st_a, t_short, t, "full_rpt")
                    est.observe_diagnostic(st_b, t_long, t, "full_rpt")
                elif t == 8:
                    est.observe_diagnostic(st_a, t_short, t, "quick_test")
                    est.observe_diagnostic(st_b, t_long, t, "quick_test")

    def test_gate1_gbdt_oof_conformal_uses_all_independent_cells(self) -> None:
        train = [_make_traj(f"TR_{i}", n=24) for i in range(12)]
        est = build_estimators_v2(seed=42)["gbdt_oof_conformal"].fit(train)
        self.assertEqual(est.conformal_n_cal_cells_, 12)
        self.assertTrue(est.small_cohort_warning_)

        train_big = [_make_traj(f"TRB_{i}", n=24) for i in range(18)]
        est_big = build_estimators_v2(seed=42)["gbdt_oof_conformal"].fit(train_big)
        self.assertEqual(est_big.conformal_n_cal_cells_, 18)
        self.assertFalse(est_big.small_cohort_warning_)

    def test_gate3_and_gate4_mkr_rcs_ipw_and_sil_packet_stream(self) -> None:
        train = [_make_traj(f"TR_{i}", n=32, slope=0.010) for i in range(10)]
        test = _make_traj("TE_KNEE", n=32, slope=0.011)
        est = build_estimators_v2(h_crit=0.80, seed=42)["ec_ssm"].fit(train)
        cfg = SequentialRiskConfig(h_crit=0.80, risk_epsilon=0.03, max_blind_steps_base=6.0)
        bp = FairBaselineParams(random_full_prob=0.15, random_quick_prob=0.05)

        out_mkr = replay_cell_v2(test, est, "mkr_rcs", cfg, bp, seed=42)
        out_rand = replay_cell_v2(test, est, "random_matched_budget", cfg, bp, seed=42)
        self.assertEqual(out_mkr.n_full_rpt + out_mkr.n_quick_test + out_mkr.n_defer, out_mkr.n_opportunities)
        self.assertEqual(out_rand.n_full_rpt + out_rand.n_quick_test + out_rand.n_defer, out_rand.n_opportunities)
        self.assertTrue(0.0 <= out_mkr.ipw_debiased_cov95 <= 1.0)

        # True streaming SIL test with real packet fields (no traj_proxy!)
        ctrl = E2WSILControllerV2(est, cfg=cfg)
        for t in range(5):
            pkt = BMSPacketV2("PACK_X", 60.0, 32.0, t, 3.0, 2.0, 28.0, 14.0, 18.0 + t * 0.4, 24.0, 15.0, 0.35, 0.4, 32.0 - 0.1 * t)
            dec = ctrl.process_packet(pkt, has_quick_test=True)
            self.assertFalse(dec.safety_override_triggered)
            self.assertIn(dec.recommended_action, ("defer", "quick_test", "full_rpt"))

        fault = BMSPacketV2("PACK_X", 60.0, 32.0, 6, 3.0, 2.0, 58.0, 140.0, None, 24.0, 15.0, 0.35, 0.4)
        fdec = ctrl.process_packet(fault)
        self.assertTrue(fdec.safety_override_triggered)
        self.assertEqual(fdec.recommended_action, "safety_quarantine")
