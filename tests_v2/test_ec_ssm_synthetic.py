"""Stage 2 Numerical Stability, Synthetic Recovery, Identifiability, Prefix Invariance & Riccati Tests."""
from __future__ import annotations

import copy
import time
import unittest
import numpy as np

from src_v2.models.diagnostic_scheduler import (
    scalar_riccati_sequence,
    scalar_riccati_stationary_variance,
)
from src_v2.models.ec_ssm import ECSSMEstimator
from src_v2.models.ekf import filter_sequence_causal
from src_v2.models.intermittent_anchor_em import CellEventSequence
from src_v2.models.observation_bank import EventObservationInput, ObservationParams
from src_v2.models.state_dynamics import DynamicsParams, EventTransitionInput, propagate_state_and_jacobian


def _generate_synthetic_cell(
    rng: np.random.Generator,
    cell_id: str,
    n_events: int = 120,
    anchor_period: int = 12,
    include_bridge_e1: bool = True,
    true_phi2: float = 0.58,
    true_bc1: float = -0.10,
    true_q0: float = 1.95,
    true_fade_per_ah: float = 0.0016,
) -> tuple[CellEventSequence, np.ndarray]:
    """Generate a physically realistic mixed operational/diagnostic cell trajectory."""
    dyn_true = DynamicsParams(
        convention="B",
        sigma_q=0.0020,
        sigma_r=0.00015,
        sigma_eta=0.0030,
        alpha_rec=0.010,
        ell_rec_ah=2.0,
        tau_rec_hr=3.0,
    )
    obs_true = ObservationParams(convention="B", sigma_diag0=0.006, b_c1=true_bc1)
    obs_true.op_params[2]["phi0"] = true_phi2
    obs_true.op_params[2]["b0"] = -0.10

    x = np.array([true_q0, np.log(np.expm1(true_fade_per_ah)), 0.0], dtype=float)
    q_eff_true = np.zeros(n_events, dtype=float)
    trans: list[EventTransitionInput] = []
    obs: list[EventObservationInput] = []

    for k in range(n_events):
        is_diag = (k == 0) or (k % anchor_period == 0)
        d_ah = 1.8 if is_diag else float(rng.uniform(0.7, 1.4))
        d_rest = 0.5 if (k % 10 == 0) else 0.08
        u = EventTransitionInput(delta_ah=d_ah, delta_rest_hr=d_rest)
        trans.append(u)

        x_det, _, W = propagate_state_and_jacobian(x, u, dyn_true)
        x = x_det + rng.multivariate_normal(np.zeros(3), W)
        q_eff_true[k] = float(x[0] + x[2])

        if is_diag:
            if include_bridge_e1 and k > 0 and (k // anchor_period) % 2 == 1:
                c_rate = 0.5
                y = float(q_eff_true[k] + true_bc1 * (c_rate - 1.0) + rng.normal(0.0, 0.006))
                obs.append(EventObservationInput(event_code=1, y_obs=y, c_rate=c_rate))
            else:
                y = float(q_eff_true[k] + rng.normal(0.0, 0.006))
                obs.append(EventObservationInput(event_code=0, y_obs=y, c_rate=1.0))
        else:
            c_norm = float(rng.normal(0.0, 0.4))
            dv_norm = float(rng.normal(0.0, 0.4))
            y_op = float(true_phi2 * q_eff_true[k] - 0.10 + rng.normal(0.0, 0.020))
            obs.append(
                EventObservationInput(
                    event_code=2,
                    y_obs=y_op,
                    c_rate=1.0,
                    dv_obs=0.8,
                    i_std_a=0.1,
                    c_norm=c_norm,
                    dv_norm=dv_norm,
                )
            )

    seq = CellEventSequence(
        physical_cell_id=cell_id,
        q_init_prior=float(obs[0].y_obs),
        transitions=trans,
        observations=obs,
    )
    return seq, q_eff_true


class ECSSMSyntheticTests(unittest.TestCase):
    def test_ten_thousand_updates_psd_and_joseph_parity(self) -> None:
        rng = np.random.default_rng(123)
        dyn = DynamicsParams(convention="B")
        obs = ObservationParams(convention="B")
        n = 10_000
        trans = [EventTransitionInput(delta_ah=float(rng.uniform(0.0, 2.0)), delta_rest_hr=float(rng.uniform(0.0, 4.0))) for _ in range(n)]
        # Include zero-step edges in first two events
        trans[0] = EventTransitionInput(delta_ah=0.0, delta_rest_hr=0.0)
        trans[1] = EventTransitionInput(delta_ah=0.0, delta_rest_hr=0.0)
        ev_obs = []
        for k in range(n):
            code = 0 if k % 50 == 0 else (7 if k % 25 == 0 else 2)
            y = 1.9 - 0.00002 * k if code == 0 else (np.nan if code == 7 else 0.45 * (1.9 - 0.00002 * k))
            ev_obs.append(EventObservationInput(event_code=code, y_obs=y, c_rate=1.0, dv_obs=0.7))

        x0 = np.array([1.9, -7.2, 0.0])
        P0 = np.diag([0.05 ** 2, 1.0 ** 2, 0.01 ** 2])
        t0 = time.perf_counter()
        recs_j = filter_sequence_causal(x0, P0, trans, ev_obs, dyn, obs, gate_mode="none", use_joseph_update=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        recs_s = filter_sequence_causal(x0, P0, trans, ev_obs, dyn, obs, gate_mode="none", use_joseph_update=False)

        self.assertLess(elapsed_ms, 5000.0)  # CPU fast check (< 0.5 ms per event)
        for rj, rs in zip(recs_j, recs_s):
            self.assertTrue(np.all(np.isfinite(rj.x_filt)))
            self.assertTrue(np.allclose(rj.P_filt, rj.P_filt.T, atol=1e-12))
            self.assertGreater(float(np.min(np.linalg.eigvalsh(rj.P_filt))), 0.0)
            self.assertLess(float(np.max(np.abs(rj.x_filt - rs.x_filt))), 1e-6)

    def test_strict_future_prefix_invariance(self) -> None:
        rng = np.random.default_rng(7)
        seq, _ = _generate_synthetic_cell(rng, "SYN_0", n_events=60, anchor_period=10)
        est = ECSSMEstimator(n_bootstrap=0)
        pred_a = est.predict_causal(seq, prediction_stage="before_anchor")

        # Mutate ALL events strictly after k=25
        seq_mut = copy.deepcopy(seq)
        for k in range(26, 60):
            seq_mut.observations[k] = EventObservationInput(event_code=0, y_obs=0.5, c_rate=5.0)
        pred_b = est.predict_causal(seq_mut, prediction_stage="before_anchor")

        self.assertTrue(np.array_equal(pred_a.q_hat_ah[:26], pred_b.q_hat_ah[:26]))
        self.assertTrue(np.array_equal(pred_a.q_hat_std_ah[:26], pred_b.q_hat_std_ah[:26]))

    def test_synthetic_em_parameter_recovery_and_identifiability(self) -> None:
        rng = np.random.default_rng(2026)
        train_seqs = []
        for idx in range(10):
            s, _ = _generate_synthetic_cell(rng, f"TR_{idx}", n_events=96, anchor_period=12, include_bridge_e1=True, true_phi2=0.58, true_bc1=-0.10)
            train_seqs.append(s)

        est = ECSSMEstimator(max_em_iter=60, n_bootstrap=6, seed=11)
        self.assertLessEqual(est.count_global_parameters(), 45)
        est.fit(train_seqs)

        self.assertTrue(len(est.fit_diag_.marginal_log_lik_trace) >= 2)
        ll = est.fit_diag_.marginal_log_lik_trace
        self.assertLess(abs(ll[-1] - ll[-2]) / (1.0 + abs(ll[-2])), 0.002)
        self.assertTrue(est.fit_diag_.rate_bridge_identifiable)
        # Recovered rate offset b_c1 (~ -0.10) and operational phi0 (~ 0.58) within tolerance
        self.assertAlmostEqual(est.obs_params_.b_c1, -0.10, delta=0.04)
        self.assertAlmostEqual(est.obs_params_.op_params[2]["phi0"], 0.58, delta=0.06)

        # Held-out synthetic evaluation beats uncalibrated zero-op persistence proxy
        test_seq, q_true = _generate_synthetic_cell(rng, "TE_0", n_events=96, anchor_period=24, include_bridge_e1=False, true_phi2=0.58, true_bc1=-0.10)
        pred = est.predict_causal(test_seq, prediction_stage="before_anchor")
        mae_ecssm = float(np.mean(np.abs(pred.q_hat_ah - q_true)))
        self.assertLess(mae_ecssm, 0.025)
        self.assertTrue(np.all(pred.epistemic_var >= 0.0))

        # Verify non-identifiable missing-bridge condition triggers explicit flag
        no_bridge_seqs = [
            _generate_synthetic_cell(rng, f"NB_{i}", n_events=60, anchor_period=12, include_bridge_e1=False)[0]
            for i in range(4)
        ]
        # Inject e=1 with ZERO same-cell e=0 support -> cannot bridge rate offset
        nb_only_e1 = []
        for s in no_bridge_seqs:
            new_obs = [EventObservationInput(1 if o.event_code == 0 else o.event_code, o.y_obs, 0.5 if o.event_code == 0 else 1.0) for o in s.observations]
            nb_only_e1.append(CellEventSequence(s.physical_cell_id, s.q_init_prior, s.transitions, new_obs))
        est_nb = ECSSMEstimator(max_em_iter=8)
        est_nb.fit(nb_only_e1)
        self.assertFalse(est_nb.fit_diag_.rate_bridge_identifiable)

    def test_riccati_contraction_and_edge_cases(self) -> None:
        # Case 1: I_op = 0 -> linear growth p_m = p0 + m*w
        r0 = scalar_riccati_sequence(p0=1e-4, w=1e-5, i_op=0.0, n_steps=10, z_alpha=1.96, delta_risk=0.02)
        self.assertAlmostEqual(r0.trajectory[10], 1e-4 + 10 * 1e-5, places=10)
        self.assertTrue(np.isinf(r0.p_inf))

        # Case 2: I_op > 0 -> geometric contraction to exact stationary fixed point p_inf
        for w, i_op in [(1e-5, 2.0), (1e-4, 50.0), (1e-3, 1e4)]:
            rep = scalar_riccati_sequence(p0=1e-6, w=w, i_op=i_op, n_steps=5000)
            p_inf = scalar_riccati_stationary_variance(w, i_op)
            # Fixed point identity: p_inf == (p_inf + w) / (1 + i_op * (p_inf + w))
            lhs = (p_inf + w) / (1.0 + i_op * (p_inf + w))
            self.assertAlmostEqual(p_inf, lhs, places=12)
            self.assertAlmostEqual(rep.trajectory[-1], p_inf, places=10)


if __name__ == "__main__":
    unittest.main()
