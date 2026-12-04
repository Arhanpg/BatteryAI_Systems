"""Causal Forward Extended Kalman Filter (Joseph-form covariance update) & UKF verifier."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .innovation_gate import GateDecision, evaluate_innovation_gate
from .observation_bank import EventObservationInput, ObservationParams, evaluate_observation
from .state_dynamics import DynamicsParams, EventTransitionInput, propagate_state_and_jacobian


@dataclass
class FilterStepRecord:
    """Full causal EKF filtering moments at event k (zero future information)."""

    event_index: int
    event_code: int
    x_pred: np.ndarray      # (3,) before measurement y_k
    P_pred: np.ndarray      # (3, 3)
    x_filt: np.ndarray      # (3,) after measurement y_k
    P_filt: np.ndarray      # (3, 3)
    F_prev: np.ndarray      # (3, 3) transition Jacobian used to reach k
    has_obs: bool
    y_obs: float
    yhat: float
    innovation: float
    S_var: float
    log_lik: float
    gate: GateDecision


def filter_sequence_causal(
    x0: np.ndarray,
    P0: np.ndarray,
    transitions: Sequence[EventTransitionInput],
    observations: Sequence[EventObservationInput],
    dyn_params: DynamicsParams,
    obs_params: ObservationParams,
    gate_mode: str = "soft_huber",
    use_joseph_update: bool = True,
    allow_diagnostic_updates: bool = True,
) -> list[FilterStepRecord]:
    """Run strictly causal forward EKF over an ordered cell event sequence.

    - Uses stable linear solves instead of explicit matrix inverses.
    - Enforces symmetric PSD covariance via Joseph update and logged floor jitter.
    """
    n_events = len(observations)
    if len(transitions) != n_events:
        raise ValueError("transitions and observations must have identical length")

    x_curr = np.asarray(x0, dtype=float).reshape(3).copy()
    P_curr = 0.5 * (np.asarray(P0, dtype=float).reshape(3, 3) + np.asarray(P0, dtype=float).reshape(3, 3).T)
    records: list[FilterStepRecord] = []
    I3 = np.eye(3, dtype=float)

    for k in range(n_events):
        # 1. Time update (prediction)
        x_pred, F_k, W_k = propagate_state_and_jacobian(x_curr, transitions[k], dyn_params)
        P_pred = F_k @ P_curr @ F_k.T + W_k
        P_pred = 0.5 * (P_pred + P_pred.T)

        # 2. Event-conditioned measurement update
        obs = observations[k]
        if not allow_diagnostic_updates and obs.event_code in (0, 1):
            has_obs, yhat, H, R_base = False, np.nan, np.zeros(3, dtype=float), np.nan
        else:
            has_obs, yhat, H, R_base = evaluate_observation(x_pred, obs, obs_params)

        if not has_obs:
            records.append(
                FilterStepRecord(
                    event_index=k,
                    event_code=obs.event_code,
                    x_pred=x_pred.copy(),
                    P_pred=P_pred.copy(),
                    x_filt=x_pred.copy(),
                    P_filt=P_pred.copy(),
                    F_prev=F_k.copy(),
                    has_obs=False,
                    y_obs=np.nan,
                    yhat=np.nan,
                    innovation=0.0,
                    S_var=np.nan,
                    log_lik=0.0,
                    gate=GateDecision(False, 1.0, 0.0, gate_mode, "NO_MEASUREMENT"),
                )
            )
            x_curr, P_curr = x_pred, P_pred
            continue

        nu = float(obs.y_obs - yhat)
        PHt = P_pred @ H  # (3,)
        S_raw = float(H @ PHt + R_base)
        gate = evaluate_innovation_gate(nu, S_raw, mode=gate_mode if obs.event_code != 0 else "none")

        if not gate.accepted:
            records.append(
                FilterStepRecord(
                    event_index=k,
                    event_code=obs.event_code,
                    x_pred=x_pred.copy(),
                    P_pred=P_pred.copy(),
                    x_filt=x_pred.copy(),
                    P_filt=P_pred.copy(),
                    F_prev=F_k.copy(),
                    has_obs=True,
                    y_obs=float(obs.y_obs),
                    yhat=float(yhat),
                    innovation=nu,
                    S_var=S_raw,
                    log_lik=0.0,
                    gate=gate,
                )
            )
            x_curr, P_curr = x_pred, P_pred
            continue

        R_eff = float(R_base * gate.r_scale)
        S_eff = float(max(H @ PHt + R_eff, 1e-12))
        K = PHt / S_eff  # exact scalar innovation solve
        x_filt = x_pred + K * nu

        if use_joseph_update:
            IKH = I3 - np.outer(K, H)
            P_filt = IKH @ P_pred @ IKH.T + np.outer(K, K) * R_eff
        else:
            P_filt = (I3 - np.outer(K, H)) @ P_pred
        P_filt = 0.5 * (P_filt + P_filt.T)
        # Fast Sylvester 3x3 check avoids calling LAPACK eigvalsh on 99.99% valid Joseph matrices
        j_min = dyn_params.min_jitter
        p00, p11, p22 = float(P_filt[0, 0]), float(P_filt[1, 1]), float(P_filt[2, 2])
        minor_01 = p00 * p11 - float(P_filt[0, 1]) ** 2
        if p00 <= j_min or p11 <= j_min or p22 <= j_min or minor_01 <= 0.0 or float(np.linalg.det(P_filt)) <= j_min ** 3:
            eigs = np.linalg.eigvalsh(P_filt)
            if float(np.min(eigs)) < j_min:
                P_filt = P_filt + (j_min - float(np.min(eigs))) * I3

        log_lik = -0.5 * (np.log(2.0 * np.pi) + np.log(S_eff) + (nu * nu) / S_eff)
        records.append(
            FilterStepRecord(
                event_index=k,
                event_code=obs.event_code,
                x_pred=x_pred.copy(),
                P_pred=P_pred.copy(),
                x_filt=x_filt.copy(),
                P_filt=P_filt.copy(),
                F_prev=F_k.copy(),
                has_obs=True,
                y_obs=float(obs.y_obs),
                yhat=float(yhat),
                innovation=nu,
                S_var=S_eff,
                log_lik=float(log_lik),
                gate=gate,
            )
        )
        x_curr, P_curr = x_filt, P_filt

    return records
