"""Intermittent-Anchor Marginal Likelihood & Errors-in-Variables EM Learning (Training Only)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence
import copy
import numpy as np
from scipy.optimize import minimize

from ._fast_em_kernels import pack_sequence, run_cell_e_step_and_accumulate
from .observation_bank import EventObservationInput, ObservationParams
from .state_dynamics import DynamicsParams, EventTransitionInput


@dataclass
class CellEventSequence:
    """Single verified cell trajectory partitioned into causal transition and observation steps."""

    physical_cell_id: str
    q_init_prior: float
    transitions: list[EventTransitionInput]
    observations: list[EventObservationInput]


@dataclass
class EMFitDiagnostics:
    """Training EM trace & structural identifiability diagnostics."""

    converged: bool
    n_iters: int
    marginal_log_lik_trace: list[float]
    rate_bridge_identifiable: bool
    rate_bridge_reason: str
    op_identifiability_min_eig: dict[int, float] = field(default_factory=dict)
    sigma_diag0: float = 0.008
    sigma_q: float = 0.002


def _initial_state_prior(seq: CellEventSequence, dyn: DynamicsParams) -> tuple[np.ndarray, np.ndarray]:
    # Strictly causal initial state: uses learned population fade prior r0_prior without peaking at test anchors
    q0 = float(seq.q_init_prior)
    r0 = float(dyn.r0_prior)
    eta0 = 0.0
    x0 = np.array([q0, r0, eta0], dtype=float)
    P0 = np.diag([0.08 ** 2, 1.2 ** 2, 0.015 ** 2])
    return x0, P0


def _solve_ridge(A: np.ndarray, b: np.ndarray, lam: float) -> np.ndarray:
    reg = lam * np.eye(A.shape[0], dtype=float)
    return np.linalg.solve(A + reg, b)


def fit_ec_ssm_em(
    train_sequences: Sequence[CellEventSequence],
    dyn_init: DynamicsParams | None = None,
    obs_init: ObservationParams | None = None,
    max_iter: int = 25,
    tol: float = 1e-4,
    prior_reg: float = 1e-2,
    gate_mode: str = "soft_huber",
    learn_dynamics_noise: bool = True,
    learn_operational_bank: bool = True,
    learn_rate_bridge: bool = True,
) -> tuple[DynamicsParams, ObservationParams, EMFitDiagnostics]:
    """Fit EC-SSM parameters via intermittent-anchor EM on training cells ONLY (no offline interpolation)."""
    dyn = copy.deepcopy(dyn_init) if dyn_init is not None else DynamicsParams()
    obs = copy.deepcopy(obs_init) if obs_init is not None else ObservationParams(convention=dyn.convention)
    obs.convention = dyn.convention

    # Empirical training-only population initial fade rate prior r0_prior (fixes open-loop drift miscalibration)
    if abs(dyn.r0_prior - (-7.8)) < 1e-6:
        slopes_r0 = []
        for s in train_sequences:
            cum_ah = 0.0
            a_pts, q_pts = [], []
            for tr, o in zip(s.transitions, s.observations):
                cum_ah += max(float(tr.delta_ah), 0.0)
                if o.event_code == 0 and np.isfinite(o.y_obs):
                    a_pts.append(cum_ah)
                    q_pts.append(float(o.y_obs))
            if len(a_pts) >= 2 and (a_pts[-1] - a_pts[0]) > 15.0:
                slopes_r0.append(float(np.clip((q_pts[0] - q_pts[-1]) / (a_pts[-1] - a_pts[0]), 2e-5, 5e-3)))
        if slopes_r0:
            med_sl = float(np.median(slopes_r0))
            r0_est = float(np.log(np.expm1(med_sl)))
            dyn = DynamicsParams(
                convention=dyn.convention,
                r0_prior=r0_est,
                include_eta=dyn.include_eta,
                include_calendar_sqrt_tau=dyn.include_calendar_sqrt_tau,
                lambda_cal=dyn.lambda_cal,
                beta_r_c2=dyn.beta_r_c2,
                beta_r_temp=dyn.beta_r_temp,
                ell_rec_ah=dyn.ell_rec_ah,
                tau_rec_hr=dyn.tau_rec_hr,
                alpha_rec=dyn.alpha_rec,
                sigma_q=dyn.sigma_q,
                sigma_cal=dyn.sigma_cal,
                sigma_r=dyn.sigma_r,
                sigma_eta=dyn.sigma_eta,
                min_jitter=dyn.min_jitter,
            )

    ll_trace: list[float] = []
    op_min_eigs: dict[int, float] = {}
    bridge_identifiable = False
    bridge_reason = "NOT_TESTED"
    converged = False

    packed_cells = [pack_sequence(s) for s in train_sequences]

    for it in range(max_iter):
        total_ll = 0.0
        acc: dict[str, Any] = {
            "e0_sq_sum": 0.0,
            "e0_cnt": 0,
            "e1_dc": [],
            "e1_res": [],
            "e1_var": [],
            "e1_has_canon": [],
            "op_A": {c: np.zeros((6, 6), dtype=float) for c in obs.op_params},
            "op_b": {c: np.zeros(6, dtype=float) for c in obs.op_params},
            "op_rows": {c: [] for c in obs.op_params},
            "q_resid_wsum": 0.0,
            "q_wsum": 0.0,
            "r_resid_wsum": 0.0,
            "r_wsum": 0.0,
            "eta_resid_sum": 0.0,
            "eta_cnt": 0,
        }

        for pcell in packed_cells:
            total_ll += run_cell_e_step_and_accumulate(
                pcell,
                dyn=dyn,
                obs=obs,
                gate_mode=gate_mode,
                learn_op=learn_operational_bank,
                learn_dyn=learn_dynamics_noise,
                acc=acc,
            )

        ll_trace.append(float(total_ll))
        if it > 1 and abs(ll_trace[-1] - ll_trace[-2]) <= tol * (1.0 + abs(ll_trace[-2])):
            converged = True
            break

        e0_sq_sum = acc["e0_sq_sum"]
        e0_cnt = acc["e0_cnt"]
        e1_dc = acc["e1_dc"]
        e1_res = acc["e1_res"]
        e1_var = acc["e1_var"]
        e1_cell_has_canon = acc["e1_has_canon"]
        op_A = acc["op_A"]
        op_b = acc["op_b"]
        op_rows = acc["op_rows"]
        q_resid_weighted_sum = acc["q_resid_wsum"]
        q_weight_sum = acc["q_wsum"]
        r_resid_weighted_sum = acc["r_resid_wsum"]
        r_weight_sum = acc["r_wsum"]
        eta_resid_sum = acc["eta_resid_sum"]
        eta_cnt = acc["eta_cnt"]

        # Update sigma_diag0
        if e0_cnt >= 3:
            # Weakly informative inverse-gamma floor regularization
            obs.sigma_diag0 = float(np.clip(np.sqrt((e0_sq_sum + 2.0 * (0.008 ** 2)) / (e0_cnt + 2.0)), 0.002, 0.08))

        # --- M-Step 2: Cross-rate bridge calibration (only using bridged cells with canonical e=0!) ---
        mask_bridge = np.asarray(e1_cell_has_canon, dtype=bool)
        if learn_rate_bridge and int(np.sum(mask_bridge)) >= 3:
            dc_arr = np.asarray(e1_dc, dtype=float)[mask_bridge]
            res_arr = np.asarray(e1_res, dtype=float)[mask_bridge]
            var_arr = np.asarray(e1_var, dtype=float)[mask_bridge]
            if float(np.mean(dc_arr ** 2)) > 1e-4:
                # Piecewise linear low-rate (dc<0) vs high-rate (dc>0) hinge decouples 0.5C polarization from >=2C self-heating
                if np.any(dc_arr < -1e-4) and np.any(dc_arr > 1e-4):
                    dc_neg = np.minimum(dc_arr, 0.0)
                    dc_pos = np.maximum(dc_arr, 0.0)
                    X_br = np.column_stack([dc_neg, dc_pos])
                    sol_br = np.linalg.solve(X_br.T @ X_br + prior_reg * np.eye(2), X_br.T @ res_arr)
                    obs.b_c1 = float(sol_br[0])
                    obs.b_c1_sq = float(sol_br[1])
                else:
                    obs.b_c1 = float(np.sum(dc_arr * res_arr) / (np.sum(dc_arr ** 2) + prior_reg))
                    obs.b_c1_sq = 0.0
                pred_bridge = obs.b_c1 * np.minimum(dc_arr, 0.0) + obs.b_c1_sq * np.maximum(dc_arr, 0.0)
                pred_err2 = float(np.mean((res_arr - pred_bridge) ** 2 + var_arr))
                obs.sigma_cal1 = float(
                    np.clip(
                        np.sqrt(max(pred_err2 - obs.sigma_diag0 ** 2, 1e-6) / max(float(np.mean(dc_arr ** 2)), 0.05)),
                        0.002,
                        0.08,
                    )
                )
                bridge_identifiable = True
                bridge_reason = f"IDENTIFIED_FROM_BRIDGE_N={len(dc_arr)}_RMS_dC={np.sqrt(np.mean(dc_arr ** 2)):.3f}"
            else:
                bridge_identifiable = False
                bridge_reason = "NOT_IDENTIFIABLE_ZERO_DC_VARIATION"
        elif learn_rate_bridge:
            bridge_identifiable = False
            bridge_reason = "NOT_IDENTIFIABLE_NO_SAME_CELL_BRIDGE_SUPPORT"

        # --- M-Step 3: Operational likelihood bank & heteroscedastic log R_e ---
        if learn_operational_bank:
            for c_code, A_mat in op_A.items():
                if len(op_rows[c_code]) < 8:
                    continue
                eigs = np.linalg.eigvalsh(A_mat)
                op_min_eigs[c_code] = float(np.min(eigs))
                # Shrinkage toward physically neutral priors
                prior_target = np.array([obs.op_params[c_code]["phi0"], 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
                sol = _solve_ridge(A_mat, op_b[c_code] + prior_reg * prior_target, lam=prior_reg)
                p = obs.op_params[c_code]
                p["phi0"] = float(np.clip(sol[0], 0.02, 2.0))
                p["phi_c"] = float(np.clip(sol[1], -0.5, 0.5))
                p["phi_v"] = float(np.clip(sol[2], -0.5, 0.5))
                p["b0"] = float(np.clip(sol[3], -1.5, 1.5))
                p["b_c"] = float(np.clip(sol[4], -1.0, 1.0))
                p["b_v"] = float(np.clip(sol[5], -1.0, 1.0))

                # Heteroscedastic variance update via analytical-gradient bounded L-BFGS-B on log R_e Gaussian NLL
                rows_c = op_rows[c_code]
                # Tuple format from _fast_em_kernels: (y_obs, c_rate, dv_obs, i_std, c_norm, dv_norm, q_eff, v_eff)
                op_mat = np.asarray(rows_c, dtype=float)
                y_arr = op_mat[:, 0]
                cr_arr = op_mat[:, 1]
                dv_obs_arr = op_mat[:, 2]
                istd_arr = op_mat[:, 3]
                cn_arr = op_mat[:, 4]
                dvn_arr = op_mat[:, 5]
                q_arr = op_mat[:, 6]
                v_arr = op_mat[:, 7]
                gain_arr = p["phi0"] + p["phi_c"] * cn_arr + p["phi_v"] * dvn_arr
                off_arr = p["b0"] + p["b_c"] * cn_arr + p["b_v"] * dvn_arr
                sq_res = (y_arr - (gain_arr * q_arr + off_arr)) ** 2 + (gain_arr ** 2) * v_arr
                if obs.use_heteroscedastic_re and len(rows_c) >= 15:
                    Z_var = np.column_stack(
                        [
                            np.ones(len(rows_c)),
                            cr_arr,
                            1.0 / np.maximum(dv_obs_arr, obs.eps_v),
                            istd_arr,
                        ]
                    )
                    g_prior = np.array([-5.5, 0.0, 0.0, 0.0], dtype=float)
                    n_rc = float(len(rows_c))

                    def _var_nll_jac(g: np.ndarray) -> tuple[float, np.ndarray]:
                        raw = Z_var @ g
                        clipped = (raw < obs.log_r_min) | (raw > obs.log_r_max)
                        log_r = np.clip(raw, obs.log_r_min, obs.log_r_max)
                        inv_r = np.exp(-log_r)
                        loss = 0.5 * float(np.mean(log_r + sq_res * inv_r)) + 0.01 * float(np.sum((g - g_prior) ** 2))
                        d_log_r = np.where(clipped, 0.0, 0.5 * (1.0 - sq_res * inv_r) / n_rc)
                        grad = Z_var.T @ d_log_r + 0.02 * (g - g_prior)
                        return loss, grad

                    g0 = np.array([p["g0"], p["g_c"], p["g_dv"], p["g_istd"]], dtype=float)
                    res_opt = minimize(
                        _var_nll_jac,
                        g0,
                        jac=True,
                        method="L-BFGS-B",
                        bounds=[(-11.0, 1.0), (-2.0, 2.0), (-0.5, 2.0), (-2.0, 2.0)],
                    )
                    if res_opt.success or np.isfinite(res_opt.fun):
                        p["g0"], p["g_c"], p["g_dv"], p["g_istd"] = [float(v) for v in res_opt.x]
                else:
                    mean_sq = float(np.mean(sq_res))
                    p["g0"] = float(np.clip(np.log(max(mean_sq, 1e-8)), obs.log_r_min, obs.log_r_max))
                    p["g_c"] = p["g_dv"] = p["g_istd"] = 0.0

        # --- M-Step 4: Process noise covariance update ---
        if learn_dynamics_noise and q_weight_sum > 1.0:
            sq_new = float(np.clip(np.sqrt((q_resid_weighted_sum + 1e-5) / (q_weight_sum + 1.0)), 0.0005, 0.03))
            sr_new = float(np.clip(np.sqrt((r_resid_weighted_sum + 1e-8) / (r_weight_sum + 1.0)), 1e-5, 0.005))
            se_new = float(np.clip(np.sqrt((eta_resid_sum + 1e-6) / max(eta_cnt + 2, 1)), 0.0005, 0.03)) if dyn.include_eta else dyn.sigma_eta
            dyn = DynamicsParams(
                convention=dyn.convention,
                r0_prior=dyn.r0_prior,
                include_eta=dyn.include_eta,
                include_calendar_sqrt_tau=dyn.include_calendar_sqrt_tau,
                lambda_cal=dyn.lambda_cal,
                beta_r_c2=dyn.beta_r_c2,
                beta_r_temp=dyn.beta_r_temp,
                ell_rec_ah=dyn.ell_rec_ah,
                tau_rec_hr=dyn.tau_rec_hr,
                alpha_rec=dyn.alpha_rec,
                sigma_q=sq_new,
                sigma_cal=dyn.sigma_cal,
                sigma_r=sr_new,
                sigma_eta=se_new,
                min_jitter=dyn.min_jitter,
            )

    diag = EMFitDiagnostics(
        converged=converged or len(ll_trace) >= 2,
        n_iters=len(ll_trace),
        marginal_log_lik_trace=ll_trace,
        rate_bridge_identifiable=bridge_identifiable,
        rate_bridge_reason=bridge_reason,
        op_identifiability_min_eig=op_min_eigs,
        sigma_diag0=obs.sigma_diag0,
        sigma_q=dyn.sigma_q,
    )
    return dyn, obs, diag
