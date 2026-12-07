"""Confirmatory A2 Gate 1-6 tests: prefix-invariance, OOF conformal split, knee risk guard, & SIL packet flow."""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
import numpy as np

from src_v2.scheduling_v2.estimators_v2 import KneeHazardPrior, build_estimators_v2
from src_v2.scheduling_v2.manifest_and_data import CausalCellTrajectoryV2, _causal_fill
from src_v2.scheduling_v2.risk_constrained_scheduler import (
    DebiasedACIState,
    FairBaselineParams,
    SequentialRiskConfig,
    _select_mkr_rcs_action,
    replay_cell_v2,
    stable_cell_seed,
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
        self.assertEqual(out_mkr.n_full_rpt + out_mkr.n_quick_test + out_mkr.n_res_check + out_mkr.n_defer, out_mkr.n_opportunities)
        self.assertEqual(out_rand.n_full_rpt + out_rand.n_quick_test + out_rand.n_res_check + out_rand.n_defer, out_rand.n_opportunities)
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

    def test_gate1_nasa_eis_fresh_and_causal_fill_prefix_invariance(self) -> None:
        """Audit 4C: _causal_fill never peeks future values & EIS freshness mask is prefix-invariant."""
        filled = _causal_fill(np.array([np.nan, 2.0, np.nan, 5.0]), default=1.0)
        np.testing.assert_allclose(filled, [1.0, 2.0, 2.0, 5.0])

        train = [_make_traj(f"TRN_{i}", n=24, slope=0.008) for i in range(8)]
        base = _make_traj("NASA_SYNTH", n=24, slope=0.009)
        mask_a = np.array([(i % 2 == 0) for i in range(24)], dtype=bool)
        mask_b = mask_a.copy()
        mask_b[10:] = ~mask_b[10:]  # Flip future EIS availability
        qf_b = base.quick_features.copy()
        qf_b[10:] = qf_b[10:] + 3.5
        h_b = base.h_true.copy()
        h_b[10:] = 0.55

        t_a = CausalCellTrajectoryV2(**{**base.__dict__, "cohort": "NASA_PCOE", "quick_available_mask": mask_a})
        t_b = CausalCellTrajectoryV2(**{**base.__dict__, "cohort": "NASA_PCOE", "quick_features": qf_b, "h_true": h_b, "quick_available_mask": mask_b})

        est = build_estimators_v2(h_crit=0.80, seed=42)["ec_ssm"].fit(train)
        cfg = SequentialRiskConfig(h_crit=0.80, risk_epsilon=0.02)
        bp = FairBaselineParams()
        st_a, st_b = est.init_state(t_a), est.init_state(t_b)
        for t in range(10):
            pa = est.predict_before_action(st_a, t_a, t)
            pb = est.predict_before_action(st_b, t_b, t)
            self.assertAlmostEqual(pa.h_hat, pb.h_hat, places=11)
            self.assertAlmostEqual(pa.sigma, pb.sigma, places=11)
            act_a, ra, _ = _select_mkr_rcs_action(pa, pa.sigma, 0.03, 0.004, np.full(3, 0.05), t, 0.0, est, bool(t_a.quick_available_mask[t]), cfg)
            act_b, rb, _ = _select_mkr_rcs_action(pb, pb.sigma, 0.03, 0.004, np.full(3, 0.05), t, 0.0, est, bool(t_b.quick_available_mask[t]), cfg)
            self.assertEqual(act_a, act_b)
            self.assertAlmostEqual(ra, rb, places=11)
            if t == 4 and t_a.quick_available_mask[t]:
                est.observe_diagnostic(st_a, t_a, t, "quick_test")
                est.observe_diagnostic(st_b, t_b, t, "quick_test")
        # Replay with identical seed produces valid causal outcomes
        r_a = replay_cell_v2(t_a, est, "mkr_rcs", cfg, bp, seed=42)
        self.assertGreater(r_a.n_opportunities, 0)

    def test_gate_b_nasa_quick_available_mask_blocks_stale_quick_test(self) -> None:
        """When quick_available_mask is False (stale carried-forward EIS), quick_test must never be dispatched."""
        train = [_make_traj(f"TRT_{i}", n=24, slope=0.01) for i in range(8)]
        te = _make_traj("STALE_ONLY", n=24, slope=0.012)
        stale_mask = np.zeros(len(te.h_true), dtype=bool)
        te_stale = CausalCellTrajectoryV2(**{**te.__dict__, "cohort": "NASA_PCOE", "has_quick_test": True, "quick_available_mask": stale_mask})
        est = build_estimators_v2(h_crit=0.80, seed=42)["ec_ssm"].fit(train)
        cfg = SequentialRiskConfig(h_crit=0.80, risk_epsilon=0.02)
        out = replay_cell_v2(te_stale, est, "mkr_rcs", cfg, FairBaselineParams(), seed=42)
        self.assertEqual(out.n_quick_test, 0)

    def test_gate_a_joint_path_crossing_all_6_knee_models_and_monotonicity(self) -> None:
        """All 6 knee models return rho_joint >= rho_marginal_max and increase monotonically with horizon & epistemic noise (when mean > h_crit)."""
        kp = KneeHazardPrior(normal_drift_per_d=0.05, knee_accel_per_d=0.09, sigma_normal_per_sqrt_d=0.02, sigma_knee_per_sqrt_d=0.04)
        for km in ("constant_rate", "piecewise_rate", "bayesian_changepoint", "hidden_state", "scenario_mc", "dro_moment"):
            r1, cv1, rm1 = kp.joint_path_crossing_risk(0.84, 0.02, 0.06, np.full(1, 0.15), h_crit=0.80, knee_model=km, rate_std=0.03, cp_prob=0.3)
            r6, cv6, rm6 = kp.joint_path_crossing_risk(0.84, 0.02, 0.06, np.full(6, 0.15), h_crit=0.80, knee_model=km, rate_std=0.03, cp_prob=0.3)
            # When mean future trajectory remains above h_crit (0.86 - 3*0.04*0.15 ~ 0.84 > 0.80), higher epistemic sigma increases crossing probability
            r_hi, _, _ = kp.joint_path_crossing_risk(0.86, 0.06, 0.04, np.full(3, 0.06), h_crit=0.80, knee_model=km, rate_std=0.03, cp_prob=0.3)
            r_lo, _, _ = kp.joint_path_crossing_risk(0.86, 0.01, 0.04, np.full(3, 0.06), h_crit=0.80, knee_model=km, rate_std=0.03, cp_prob=0.3)
            self.assertGreaterEqual(r1, rm1 - 1e-6, msg=km)
            self.assertGreaterEqual(r6, rm6 - 1e-6, msg=km)
            self.assertGreaterEqual(r6, r1 - 1e-6, msg=km)
            self.assertGreaterEqual(r_hi, r_lo - 1e-6, msg=km)
            self.assertGreaterEqual(cv1, 0.0)
            self.assertGreaterEqual(cv6, cv1 - 1e-6)

    def test_gate_a_physical_blind_guard_and_4action_res_check(self) -> None:
        """Audit 4B + 4-action support: upper-fade exposure triggers blind guard earlier under uncertain fast fade, and res_check counts cleanly."""
        train_raw = [_make_traj(f"TRR_{i}", n=24, slope=0.010) for i in range(10)]
        train = []
        for tr in train_raw:
            q_new = np.column_stack([tr.quick_features[:, 0], 0.5 * tr.quick_features[:, 0], tr.quick_features[:, 1:]])
            q_names = ("quick_delta_highc_rel", "quick_delta_res_rel", "ir_available", "charge_duration_min", "cc_duration_min", "cv_ratio")
            train.append(CausalCellTrajectoryV2(**{**tr.__dict__, "quick_features": q_new, "quick_feature_names": q_names}))
        est = build_estimators_v2(h_crit=0.80, seed=42)["ec_ssm"].fit(train)
        te = train[-1]
        cfg4 = SequentialRiskConfig(h_crit=0.80, risk_epsilon=0.02, allow_res_check=True)
        out = replay_cell_v2(te, est, "mkr_rcs", cfg4, FairBaselineParams(), seed=42)
        self.assertEqual(out.n_full_rpt + out.n_quick_test + out.n_res_check + out.n_defer, out.n_opportunities)

        # Physical blind guard: larger exposure or rate_std crosses safe_fade_limit while step=2 stays small
        st = est.init_state(te)
        pred_uncertain = est.predict_before_action(st, te, 2)
        pred_uncertain = type(pred_uncertain)(**{**pred_uncertain.__dict__, "rate_std": 0.45})
        act_exp, _, _ = _select_mkr_rcs_action(
            pred_uncertain, 0.015, 0.025, 0.004, np.full(3, 0.05), 2, 0.0, est, False,
            SequentialRiskConfig(h_crit=0.80, risk_epsilon=0.04),
            exposure_since_anchor=0.25, days_since_anchor=30.0,
        )
        self.assertEqual(act_exp, "full_rpt")

    def test_audit4e_cross_process_sha256_seed_reproducibility(self) -> None:
        """Audit 4E: Seed derivation & random replay are bit-identical under distinct PYTHONHASHSEED processes."""
        self.assertEqual(stable_cell_seed(42, "CELL_ALPHA"), stable_cell_seed(42, "CELL_ALPHA"))
        code = (
            "from src_v2.scheduling_v2.risk_constrained_scheduler import stable_cell_seed; "
            "print(stable_cell_seed(42, 'JU325_C001'), stable_cell_seed(42, 'MIT_B1C2'))"
        )
        env1 = {**os.environ, "PYTHONHASHSEED": "1"}
        env2 = {**os.environ, "PYTHONHASHSEED": "999"}
        out1 = subprocess.check_output([sys.executable, "-c", code], env=env1, text=True).strip()
        out2 = subprocess.check_output([sys.executable, "-c", code], env=env2, text=True).strip()
        self.assertEqual(out1, out2)

    def test_gate_e_sil_missing_ir_and_exposure_tracking(self) -> None:
        """Gate E SIL controller tracks physical exposure & dual multiplier cleanly and handles missing IR packets."""
        train = [_make_traj(f"TRS_{i}", n=24, slope=0.009) for i in range(8)]
        est = build_estimators_v2(h_crit=0.80, seed=42)["ec_ssm"].fit(train)
        ctrl = E2WSILControllerV2(est, cfg=SequentialRiskConfig(h_crit=0.80, risk_epsilon=0.02))
        for t in range(4):
            pkt = BMSPacketV2("PACK_MISSING_IR", 60.0, 30.0, t, 2.5, 4.0, 27.0, 15.0, None, 25.0, 15.0, 0.3, 0.2, 30.0 - 0.1 * t)
            dec = ctrl.process_packet(pkt, has_quick_test=False)
            self.assertNotEqual(dec.recommended_action, "quick_test")
        sess = ctrl._sessions["PACK_MISSING_IR"]
        self.assertIn("lambda_dual", sess)
        self.assertIn("d_anchor_exp", sess)
        self.assertIn("day_anchor", sess)
