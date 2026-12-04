"""High-level causal EC-SSM estimator, whole-cell bootstrap uncertainty & parameter counter."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

from .ekf import filter_sequence_causal
from .intermittent_anchor_em import CellEventSequence, EMFitDiagnostics, _initial_state_prior, fit_ec_ssm_em
from .observation_bank import ObservationParams
from .state_dynamics import DynamicsParams


@dataclass
class CellOnlinePrediction:
    """Strictly causal online health trajectory & decomposed uncertainty for one held-out cell."""

    physical_cell_id: str
    q_hat_ah: np.ndarray        # predicted canonical reference capacity (Ah)
    q_hat_std_ah: np.ndarray    # total predictive std (Ah) = sqrt(process_meas_var + epistemic_var)
    p_filter_var: np.ndarray    # single-fit state variance P[q_eff, q_eff]
    epistemic_var: np.ndarray   # whole-cell bootstrap variance Var_b(qhat_b)
    r_hat: np.ndarray
    eta_hat: np.ndarray
    log_lik: np.ndarray


class ECSSMEstimator:
    """Event-Conditioned Latent-Health State-Space Estimator (EC-SSM)."""

    def __init__(
        self,
        dyn_params: DynamicsParams | None = None,
        obs_params: ObservationParams | None = None,
        gate_mode: str = "soft_huber",
        max_em_iter: int = 25,
        n_bootstrap: int = 0,
        seed: int = 42,
    ) -> None:
        self.dyn_init = dyn_params or DynamicsParams()
        self.obs_init = obs_params or ObservationParams(convention=self.dyn_init.convention)
        self.gate_mode = gate_mode
        self.max_em_iter = max_em_iter
        self.n_bootstrap = n_bootstrap
        self.seed = seed

        self.dyn_params_: DynamicsParams = self.dyn_init
        self.obs_params_: ObservationParams = self.obs_init
        self.fit_diag_: EMFitDiagnostics | None = None
        self.bootstrap_models_: list[tuple[DynamicsParams, ObservationParams]] = []

    def count_global_parameters(self, active_op_codes: Sequence[int] = (2, 3, 4)) -> int:
        """Exact count of active global scalar parameters for audit transparency."""
        # Dynamics: sigma_q, sigma_cal, sigma_r, sigma_eta, ell_rec, tau_rec, alpha_rec (7)
        # + optional lambda_cal (1) + beta_r (2)
        n_dyn = 7 + (1 if self.dyn_params_.include_calendar_sqrt_tau else 0)
        # Diagnostic obs: sigma_diag0, sigma_cal1, b_c1, b_c1_sq (+ optional phi_c1)
        n_diag = 4 + (1 if self.obs_params_.allow_bilinear_e1 else 0)
        # Per active op event code: 6 mean params (phi0, phi_c, phi_v, b0, b_c, b_v) + 4 var params (or 1)
        per_op = 6 + (4 if self.obs_params_.use_heteroscedastic_re else 1)
        n_op = sum(per_op for c in active_op_codes if c in self.obs_params_.op_params)
        return int(n_dyn + n_diag + n_op)

    def fit(
        self,
        train_sequences: Sequence[CellEventSequence],
        learn_operational_bank: bool = True,
        learn_rate_bridge: bool = True,
    ) -> ECSSMEstimator:
        """Fit primary EM model + optional whole-cell bootstrap ensemble on training cells only."""
        self.dyn_params_, self.obs_params_, self.fit_diag_ = fit_ec_ssm_em(
            train_sequences=train_sequences,
            dyn_init=self.dyn_init,
            obs_init=self.obs_init,
            max_iter=self.max_em_iter,
            gate_mode=self.gate_mode,
            learn_operational_bank=learn_operational_bank,
            learn_rate_bridge=learn_rate_bridge,
        )

        self.bootstrap_models_ = []
        if self.n_bootstrap > 0 and len(train_sequences) >= 2:
            rng = np.random.default_rng(self.seed)
            n_cells = len(train_sequences)
            for _ in range(self.n_bootstrap):
                idx = rng.integers(0, n_cells, size=n_cells)
                boot_seqs = [train_sequences[int(j)] for j in idx]
                d_b, o_b, _ = fit_ec_ssm_em(
                    train_sequences=boot_seqs,
                    dyn_init=self.dyn_params_,
                    obs_init=self.obs_params_,
                    max_iter=max(8, self.max_em_iter // 2),
                    gate_mode=self.gate_mode,
                    learn_operational_bank=learn_operational_bank,
                    learn_rate_bridge=learn_rate_bridge,
                )
                self.bootstrap_models_.append((d_b, o_b))
        return self

    def predict_causal(
        self,
        seq: CellEventSequence,
        prediction_stage: str = "before_anchor",
        allow_diagnostic_updates: bool = True,
    ) -> CellOnlinePrediction:
        """Run strictly causal online forward EKF over one cell sequence.

        Args:
            prediction_stage:
                - 'before_anchor': uses x_{k|k-1} prior to seeing diagnostic anchor y_k
                  (used for scoring true diagnostic target prediction accuracy so y_k never leaks into yhat_k!),
                  or operational update ONLY before diagnostic evaluation!
                - 'filtered': uses x_{k|k} after observing event k.
            allow_diagnostic_updates:
                - True for Regime B (online causal anchoring after prediction);
                - False for Regime A (strict zero-shot: operational events only, no held-out diagnostic updates).
        """
        e_vec = np.array([1.0, 0.0, 1.0 if self.dyn_params_.convention.upper() == "B" else 0.0], dtype=float)
        x0, P0 = _initial_state_prior(seq, self.dyn_params_)
        recs = filter_sequence_causal(
            x0=x0,
            P0=P0,
            transitions=seq.transitions,
            observations=seq.observations,
            dyn_params=self.dyn_params_,
            obs_params=self.obs_params_,
            gate_mode=self.gate_mode,
            allow_diagnostic_updates=allow_diagnostic_updates,
        )

        use_prior = prediction_stage == "before_anchor"
        q_hat = np.array([float(e_vec @ (r.x_pred if (use_prior and r.event_code in (0, 1)) else r.x_filt)) for r in recs])
        p_var = np.array([float(max(e_vec @ (r.P_pred if (use_prior and r.event_code in (0, 1)) else r.P_filt) @ e_vec, 1e-12)) for r in recs])
        r_hat = np.array([float((r.x_pred if (use_prior and r.event_code in (0, 1)) else r.x_filt)[1]) for r in recs])
        eta_hat = np.array([float((r.x_pred if (use_prior and r.event_code in (0, 1)) else r.x_filt)[2]) for r in recs])
        lls = np.array([float(r.log_lik) for r in recs])

        if self.bootstrap_models_:
            boot_qs = []
            boot_pvars = []
            for d_b, o_b in self.bootstrap_models_:
                xb0, Pb0 = _initial_state_prior(seq, d_b)
                b_recs = filter_sequence_causal(
                    xb0,
                    Pb0,
                    seq.transitions,
                    seq.observations,
                    d_b,
                    o_b,
                    gate_mode=self.gate_mode,
                    allow_diagnostic_updates=allow_diagnostic_updates,
                )
                ev_b = np.array([1.0, 0.0, 1.0 if d_b.convention.upper() == "B" else 0.0], dtype=float)
                boot_qs.append([float(ev_b @ (br.x_pred if (use_prior and br.event_code in (0, 1)) else br.x_filt)) for br in b_recs])
                boot_pvars.append([float(max(ev_b @ (br.P_pred if (use_prior and br.event_code in (0, 1)) else br.P_filt) @ ev_b, 1e-12)) for br in b_recs])
            q_mat = np.asarray(boot_qs, dtype=float)
            p_mat = np.asarray(boot_pvars, dtype=float)
            epistemic_var = np.var(q_mat, axis=0)
            mean_pvar = np.mean(p_mat, axis=0)
            q_hat = np.mean(q_mat, axis=0)
            p_var = mean_pvar
            tot_std = np.sqrt(np.maximum(mean_pvar + epistemic_var, 1e-12))
        else:
            epistemic_var = np.zeros_like(p_var)
            tot_std = np.sqrt(np.maximum(p_var, 1e-12))

        return CellOnlinePrediction(
            physical_cell_id=seq.physical_cell_id,
            q_hat_ah=q_hat,
            q_hat_std_ah=tot_std,
            p_filter_var=p_var,
            epistemic_var=epistemic_var,
            r_hat=r_hat,
            eta_hat=eta_hat,
            log_lik=lls,
        )
