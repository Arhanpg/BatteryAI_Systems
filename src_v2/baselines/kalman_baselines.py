"""Single-Regime 2-State GPR-EKF (Group 7) & Multi-Model Fusion KF (Group 8) Baselines."""
from __future__ import annotations

from typing import Sequence
import numpy as np

from ..models.ec_ssm import CellOnlinePrediction
from ..models.ekf import filter_sequence_causal
from ..models.intermittent_anchor_em import CellEventSequence, _initial_state_prior, fit_ec_ssm_em
from ..models.observation_bank import EventObservationInput, ObservationParams
from ..models.state_dynamics import DynamicsParams


class SingleRegimeGPREKF:
    """Group 7 baseline: standard 2-state [q, r] EKF ignoring eta, rate bridge, & heteroscedastic R_e(u)."""

    name = "single_regime_gpr_ekf"

    def __init__(self, max_em_iter: int = 15) -> None:
        self.max_em_iter = max_em_iter
        self.dyn_params_: DynamicsParams = DynamicsParams(
            convention="B",
            include_eta=False,
            include_calendar_sqrt_tau=False,
            sigma_eta=1e-4,
        )
        self.obs_params_: ObservationParams = ObservationParams(
            convention="B",
            b_c1=0.0,
            use_heteroscedastic_re=False,
        )

    @staticmethod
    def _collapse_regime(seq: CellEventSequence) -> CellEventSequence:
        # Collapse all operational event codes {2,3,4} to single regime e=2 with zero covariates
        collapsed_obs = []
        for o in seq.observations:
            if o.event_code in (2, 3, 4):
                collapsed_obs.append(
                    EventObservationInput(
                        event_code=2,
                        y_obs=o.y_obs,
                        c_rate=1.0,
                        dv_obs=0.5,
                        i_std_a=0.0,
                        c_norm=0.0,
                        dv_norm=0.0,
                        has_eta_obs=False,
                    )
                )
            elif o.event_code == 1:
                collapsed_obs.append(EventObservationInput(event_code=0, y_obs=o.y_obs, c_rate=1.0, has_eta_obs=False))
            else:
                collapsed_obs.append(o)
        return CellEventSequence(seq.physical_cell_id, seq.q_init_prior, seq.transitions, collapsed_obs)

    def fit(self, train_sequences: Sequence[CellEventSequence]) -> SingleRegimeGPREKF:
        c_seqs = [self._collapse_regime(s) for s in train_sequences]
        self.dyn_params_, self.obs_params_, _ = fit_ec_ssm_em(
            c_seqs,
            dyn_init=self.dyn_params_,
            obs_init=self.obs_params_,
            max_iter=self.max_em_iter,
            gate_mode="hard_chi2",
            learn_rate_bridge=False,
            learn_operational_bank=True,
        )
        return self

    def predict_causal(self, seq: CellEventSequence, allow_diagnostic_updates: bool = True) -> CellOnlinePrediction:
        c_seq = self._collapse_regime(seq)
        x0, P0 = _initial_state_prior(c_seq, self.dyn_params_)
        recs = filter_sequence_causal(
            x0,
            P0,
            c_seq.transitions,
            c_seq.observations,
            self.dyn_params_,
            self.obs_params_,
            gate_mode="hard_chi2",
            allow_diagnostic_updates=allow_diagnostic_updates,
        )
        q_hat = np.array([float(r.x_pred[0] if r.event_code in (0, 1) else r.x_filt[0]) for r in recs])
        p_var = np.array([float(max(r.P_pred[0, 0] if r.event_code in (0, 1) else r.P_filt[0, 0], 1e-12)) for r in recs])
        return CellOnlinePrediction(
            physical_cell_id=seq.physical_cell_id,
            q_hat_ah=q_hat,
            q_hat_std_ah=np.sqrt(p_var),
            p_filter_var=p_var,
            epistemic_var=np.zeros_like(p_var),
            r_hat=np.array([float(r.x_pred[1] if r.event_code in (0, 1) else r.x_filt[1]) for r in recs]),
            eta_hat=np.zeros_like(q_hat),
            log_lik=np.array([float(r.log_lik) for r in recs]),
        )


class MultiModelFusionKF:
    """Group 8 baseline: linear constant-drift + homoscedastic global operational scalar KF fusion."""

    name = "multi_model_fusion_kf"

    def __init__(self) -> None:
        self.op_scale_: float = 0.5
        self.op_offset_: float = 0.0
        self.op_var_: float = 0.05 ** 2
        self.diag_var_: float = 0.015 ** 2
        self.proc_q_per_ah_: float = 0.004 ** 2
        self.drift_per_ah_: float = 0.0005

    def fit(self, train_sequences: Sequence[CellEventSequence]) -> MultiModelFusionKF:
        # Learn simple global scalar regression y_op ~ a * Q_last + b across training cells
        xs, ys, drifts = [], [], []
        for s in train_sequences:
            q_last = float(s.q_init_prior)
            cum_ah = 0.0
            q_first, ah_first = None, 0.0
            for k, (tr, o) in enumerate(zip(s.transitions, s.observations)):
                cum_ah += max(float(tr.delta_ah), 0.0)
                if o.event_code == 0 and np.isfinite(o.y_obs):
                    q_last = float(o.y_obs)
                    if q_first is None:
                        q_first, ah_first = q_last, cum_ah
                    elif (cum_ah - ah_first) > 10.0:
                        drifts.append((q_first - q_last) / (cum_ah - ah_first))
                elif o.event_code in (2, 3, 4) and np.isfinite(o.y_obs):
                    xs.append(q_last)
                    ys.append(float(o.y_obs))
        if len(xs) >= 10:
            A = np.column_stack([xs, np.ones(len(xs))])
            coef, *_ = np.linalg.lstsq(A, np.asarray(ys), rcond=None)
            self.op_scale_ = float(np.clip(coef[0], 0.05, 2.0))
            self.op_offset_ = float(coef[1])
            res = np.asarray(ys) - (self.op_scale_ * np.asarray(xs) + self.op_offset_)
            self.op_var_ = float(max(np.var(res), 1e-4))
        self.drift_per_ah_ = float(np.clip(np.median(drifts) if drifts else 0.0005, 0.0, 0.01))
        return self

    def predict_causal(self, seq: CellEventSequence, allow_diagnostic_updates: bool = True) -> CellOnlinePrediction:
        n = len(seq.observations)
        q_hat = np.empty(n, dtype=float)
        p_var = np.empty(n, dtype=float)
        q = float(seq.q_init_prior)
        P = 0.08 ** 2

        for k, (tr, o) in enumerate(zip(seq.transitions, seq.observations)):
            d_ah = max(float(tr.delta_ah), 0.0) if k > 0 else 0.0
            q_pred = max(q - self.drift_per_ah_ * d_ah, 0.1)
            P_pred = P + self.proc_q_per_ah_ * d_ah + 1e-8

            if o.event_code in (0, 1):
                q_hat[k] = q_pred
                p_var[k] = P_pred
                if allow_diagnostic_updates and np.isfinite(o.y_obs):
                    K = P_pred / (P_pred + self.diag_var_)
                    q = q_pred + K * (float(o.y_obs) - q_pred)
                    P = (1.0 - K) * P_pred
                else:
                    q, P = q_pred, P_pred
            elif o.event_code in (2, 3, 4) and np.isfinite(o.y_obs):
                yhat = self.op_scale_ * q_pred + self.op_offset_
                S = (self.op_scale_ ** 2) * P_pred + self.op_var_
                K = (P_pred * self.op_scale_) / max(S, 1e-12)
                q = float(max(q_pred + K * (float(o.y_obs) - yhat), 0.1))
                P = float(max((1.0 - K * self.op_scale_) * P_pred, 1e-12))
                q_hat[k] = q
                p_var[k] = P
            else:
                q, P = q_pred, P_pred
                q_hat[k] = q
                p_var[k] = P

        return CellOnlinePrediction(
            physical_cell_id=seq.physical_cell_id,
            q_hat_ah=q_hat,
            q_hat_std_ah=np.sqrt(p_var),
            p_filter_var=p_var,
            epistemic_var=np.zeros(n, dtype=float),
            r_hat=np.zeros(n, dtype=float),
            eta_hat=np.zeros(n, dtype=float),
            log_lik=np.zeros(n, dtype=float),
        )
