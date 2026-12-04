"""Stage 2 Synthetic Validation Runner: Convention A vs B, Calendar Invariance, EM Recovery & Riccati Bound."""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from ..ingest.common import OUTPUTS_V2_ROOT, write_json
from ..models.diagnostic_scheduler import scalar_riccati_sequence, scalar_riccati_stationary_variance
from ..models.ec_ssm import ECSSMEstimator
from ..models.ekf import filter_sequence_causal
from ..models.intermittent_anchor_em import CellEventSequence
from ..models.observation_bank import EventObservationInput, ObservationParams
from ..models.state_dynamics import DynamicsParams, EventTransitionInput, propagate_state_and_jacobian


def _simulate_cell(
    rng: np.random.Generator,
    cell_id: str,
    n_events: int = 120,
    anchor_period: int = 20,
    true_phi2: float = 0.58,
    true_bc1: float = -0.10,
) -> tuple[CellEventSequence, np.ndarray]:
    dyn = DynamicsParams(convention="B", sigma_q=0.0020, sigma_r=0.00015, sigma_eta=0.0030, alpha_rec=0.010, ell_rec_ah=2.0, tau_rec_hr=3.0)
    obs = ObservationParams(convention="B", sigma_diag0=0.006, b_c1=true_bc1)
    obs.op_params[2]["phi0"] = true_phi2
    obs.op_params[2]["b0"] = -0.10

    x = np.array([1.95, np.log(np.expm1(0.0016)), 0.0], dtype=float)
    q_true = np.zeros(n_events, dtype=float)
    trans, ev_obs = [], []
    for k in range(n_events):
        is_diag = (k == 0) or (k % anchor_period == 0)
        d_ah = 1.8 if is_diag else float(rng.uniform(0.7, 1.4))
        d_rest = 0.5 if (k % 8 == 0) else 0.08
        u = EventTransitionInput(delta_ah=d_ah, delta_rest_hr=d_rest)
        trans.append(u)
        x_det, _, W = propagate_state_and_jacobian(x, u, dyn)
        x = x_det + rng.multivariate_normal(np.zeros(3), W)
        q_true[k] = float(x[0] + x[2])
        if is_diag:
            if k > 0 and (k // anchor_period) % 2 == 1:
                y = float(q_true[k] + true_bc1 * (0.5 - 1.0) + rng.normal(0.0, 0.006))
                ev_obs.append(EventObservationInput(1, y, c_rate=0.5))
            else:
                ev_obs.append(EventObservationInput(0, float(q_true[k] + rng.normal(0.0, 0.006)), c_rate=1.0))
        else:
            y_op = float(true_phi2 * q_true[k] - 0.10 + rng.normal(0.0, 0.02))
            ev_obs.append(EventObservationInput(2, y_op, c_rate=1.0, dv_obs=0.8, i_std_a=0.1))
    return CellEventSequence(cell_id, float(ev_obs[0].y_obs), trans, ev_obs), q_true


def main() -> None:
    out_dir = OUTPUTS_V2_ROOT / "synthetic_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # 1. Convention A vs B exact prediction covariance parity under zero-rest linear evolution
    x0 = np.array([1.90, -7.2, 0.01])
    P0 = np.diag([0.04 ** 2, 0.5 ** 2, 0.005 ** 2])
    trans_p = [EventTransitionInput(delta_ah=1.0, delta_rest_hr=0.25) for _ in range(40)]
    obs_p = [EventObservationInput(0 if k % 10 == 0 else 2, 1.85 - 0.001 * k if k % 10 == 0 else 0.72, c_rate=1.0) for k in range(40)]
    rA = filter_sequence_causal(x0, P0, trans_p, obs_p, DynamicsParams(convention="A"), ObservationParams(convention="A"))
    rB = filter_sequence_causal(x0, P0, trans_p, obs_p, DynamicsParams(convention="B"), ObservationParams(convention="B"))
    qA = np.array([r.x_filt[0] for r in rA])
    qB = np.array([r.x_filt[0] + r.x_filt[2] for r in rB])
    max_conv_diff = float(np.max(np.abs(qA - qB)))

    # 2. Calendar sqrt(tau) sub-partition invariance test
    dyn_cal = DynamicsParams(convention="B", include_calendar_sqrt_tau=True, lambda_cal=0.001)
    # Single step tau: 0 -> 16 hr vs split (0 -> 4 -> 9 -> 16 hr)
    x_single, _, _ = propagate_state_and_jacobian(x0, EventTransitionInput(0.0, 16.0, 0.0, 4.0), dyn_cal)
    xs = x0.copy()
    for t0, t1 in [(0.0, 2.0), (2.0, 3.0), (3.0, 4.0)]:
        xs, _, _ = propagate_state_and_jacobian(xs, EventTransitionInput(0.0, (t1 ** 2 - t0 ** 2), t0, t1), dyn_cal)
    cal_split_err = float(abs(x_single[0] - xs[0]))

    # 3. Synthetic EM recovery & M-sparsification comparison (M in {12, 24, 48})
    train_seqs = [_simulate_cell(rng, f"S_TR_{i}", n_events=96, anchor_period=12)[0] for i in range(12)]
    t0 = time.perf_counter()
    est = ECSSMEstimator(max_em_iter=20, n_bootstrap=10, seed=42)
    est.fit(train_seqs)
    fit_s = time.perf_counter() - t0

    sparsity_rows = []
    for m_cadence in (12, 24, 48):
        maes_ec, maes_uncal = [], []
        for j in range(6):
            seq, q_true = _simulate_cell(rng, f"S_TE_{m_cadence}_{j}", n_events=96, anchor_period=m_cadence)
            pred = est.predict_causal(seq, prediction_stage="before_anchor")
            diag_idx = [k for k, o in enumerate(seq.observations) if o.event_code in (0, 1)]
            # Compare against naive causal step persistence before anchor
            last_q = float(seq.q_init_prior)
            pers_err = []
            for k in range(len(seq.observations)):
                if seq.observations[k].event_code in (0, 1):
                    pers_err.append(abs(last_q - q_true[k]))
                    last_q = float(seq.observations[k].y_obs)
            maes_ec.append(float(np.mean(np.abs(pred.q_hat_ah[diag_idx] - q_true[diag_idx]))))
            maes_uncal.append(float(np.mean(pers_err)))
        sparsity_rows.append(
            {
                "anchor_period_M": m_cadence,
                "ec_ssm_mae_ah": float(np.mean(maes_ec)),
                "persistence_mae_ah": float(np.mean(maes_uncal)),
                "mae_reduction_pct": float(100.0 * (np.mean(maes_uncal) - np.mean(maes_ec)) / np.mean(maes_uncal)),
            }
        )
    pd.DataFrame(sparsity_rows).to_csv(out_dir / "synthetic_recovery_summary.csv", index=False)

    # 4. Riccati stationary curves table
    ric_rows = []
    for i_op in (0.0, 2.0, 20.0, 200.0):
        rep = scalar_riccati_sequence(p0=1e-4, w=2e-5, i_op=i_op, n_steps=300, z_alpha=1.96, delta_risk=0.025)
        ric_rows.append(
            {
                "i_op_fisher": i_op,
                "w_process": 2e-5,
                "p_inf": rep.p_inf if np.isfinite(rep.p_inf) else None,
                "sigma_inf": float(np.sqrt(rep.p_inf)) if np.isfinite(rep.p_inf) else None,
                "m_star_hitting": rep.m_star_hitting,
            }
        )
    pd.DataFrame(ric_rows).to_csv(out_dir / "riccati_bounds.csv", index=False)

    summary = {
        "convention_a_vs_b_max_q_diff_ah": max_conv_diff,
        "calendar_sqrt_tau_partition_invariance_err_ah": cal_split_err,
        "n_global_params": est.count_global_parameters(),
        "em_fit_plus_10_bootstrap_seconds": round(fit_s, 3),
        "rate_bridge_identifiable": est.fit_diag_.rate_bridge_identifiable,
        "recovered_b_c1": est.obs_params_.b_c1,
        "recovered_phi0_e2": est.obs_params_.op_params[2]["phi0"],
        "sparsity_comparison": sparsity_rows,
    }
    write_json(out_dir / "stage2_synthetic_validation.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
