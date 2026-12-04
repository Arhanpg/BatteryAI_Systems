"""Event-conditioned observation operators h_e(x, u) and heteroscedastic R_e(u)."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from ..ingest.event_ontology import EventCode


@dataclass
class ObservationParams:
    """Compact global observation bank parameters (~20-35 scalar parameters)."""

    convention: str = "B"
    # Diagnostic canonical (e=0) & noncanonical (e=1)
    sigma_diag0: float = 0.008
    sigma_cal1: float = 0.008
    phi_c1: float = 0.0       # multiplicative C-rate modulation (requires same-cell bridge)
    b_c1: float = 0.0         # additive low-rate slope for dc = min(C - C_ref, 0)
    b_c1_sq: float = 0.0      # additive high-rate slope for dc = max(C - C_ref, 0) (piecewise polarization + self-heating)
    phi_t1: float = 0.0       # optional temperature modulation (set 0 when T unmeasured)
    b_t1: float = 0.0
    c_ref: float = 1.0
    t_ref: float = 25.0
    allow_bilinear_e1: bool = False  # if False, uses lower-collinearity offset-only calibration

    # Operational linear-in-q likelihood parameters keyed by event code e in {2, 3, 4}
    # y_op = (phi0_e + phi_c_e * c_norm + phi_v_e * dv_norm) * q_eff + b0_e + b_c_e * c_norm + b_v_e * dv_norm
    op_params: dict[int, dict[str, float]] = field(
        default_factory=lambda: {
            2: {"phi0": 0.45, "phi_c": 0.0, "phi_v": 0.0, "b0": 0.0, "b_c": 0.0, "b_v": 0.0, "g0": -5.5, "g_c": 0.2, "g_dv": 0.05, "g_istd": 0.1},
            3: {"phi0": 0.35, "phi_c": 0.0, "phi_v": 0.0, "b0": 0.0, "b_c": 0.0, "b_v": 0.0, "g0": -5.5, "g_c": 0.2, "g_dv": 0.05, "g_istd": 0.1},
            4: {"phi0": 0.40, "phi_c": 0.0, "phi_v": 0.0, "b0": 0.0, "b_c": 0.0, "b_v": 0.0, "g0": -5.2, "g_c": 0.2, "g_dv": 0.05, "g_istd": 0.2},
        }
    )
    use_heteroscedastic_re: bool = True
    log_r_min: float = -12.0
    log_r_max: float = 2.0
    eps_v: float = 0.05


@dataclass(frozen=True)
class EventObservationInput:
    """Structured event-level observation covariates."""

    event_code: int
    y_obs: float              # Q_dis for e in {0,1}; causal op indicator for e in {2,3,4}; nan otherwise
    c_rate: float = 1.0
    temp_c: float = 25.0
    dv_obs: float = 0.5       # observed voltage drop (V) during segment
    i_std_a: float = 0.0      # RMS/std current fluctuation
    c_norm: float = 0.0       # standardized operational C-rate covariate
    dv_norm: float = 0.0      # standardized operational voltage/duration covariate
    has_eta_obs: bool = True


def evaluate_observation(
    x_pred: np.ndarray,
    obs: EventObservationInput,
    params: ObservationParams,
) -> tuple[bool, float, np.ndarray, float]:
    """Return (has_measurement, yhat, H_row (3,), R_var) for event obs at predicted state x_pred."""
    x_pred = np.asarray(x_pred, dtype=float).reshape(3)
    q, _, eta = float(x_pred[0]), float(x_pred[1]), float(x_pred[2])
    code = int(obs.event_code)

    if code in (
        int(EventCode.CHARGE_CC),
        int(EventCode.CHARGE_CV),
        int(EventCode.REST_RELAXATION),
        int(EventCode.UNKNOWN_QUARANTINED),
    ) or not np.isfinite(obs.y_obs):
        return False, np.nan, np.zeros(3, dtype=float), np.nan

    eta_coeff = 1.0 if (params.convention.upper() == "B" and obs.has_eta_obs) else 0.0
    q_eff = q + eta_coeff * eta

    if code == int(EventCode.DIAG_FULL_CANONICAL):
        H = np.array([1.0, 0.0, eta_coeff], dtype=float)
        R = max(params.sigma_diag0 ** 2, np.exp(params.log_r_min))
        return True, float(q_eff), H, float(R)

    if code == int(EventCode.DIAG_FULL_NONCANONICAL):
        dc = float(obs.c_rate - params.c_ref)
        dt = float(obs.temp_c - params.t_ref) if np.isfinite(obs.temp_c) else 0.0
        gain = 1.0 + (params.phi_c1 * dc + params.phi_t1 * dt if params.allow_bilinear_e1 else 0.0)
        offset = params.b_c1 * min(dc, 0.0) + params.b_c1_sq * max(dc, 0.0) + params.b_t1 * dt
        yhat = gain * q_eff + offset
        H = np.array([gain, 0.0, gain * eta_coeff], dtype=float)
        R = (params.sigma_diag0 ** 2) + (params.sigma_cal1 ** 2) * (dc ** 2)
        R = float(np.clip(R, np.exp(params.log_r_min), np.exp(params.log_r_max)))
        return True, float(yhat), H, R

    if code in params.op_params:
        p = params.op_params[code]
        gain = p["phi0"] + p["phi_c"] * obs.c_norm + p["phi_v"] * obs.dv_norm
        offset = p["b0"] + p["b_c"] * obs.c_norm + p["b_v"] * obs.dv_norm
        yhat = gain * q_eff + offset
        H = np.array([gain, 0.0, gain * eta_coeff], dtype=float)
        if params.use_heteroscedastic_re:
            inv_dv = 1.0 / max(float(obs.dv_obs), params.eps_v)
            log_r = p["g0"] + p["g_c"] * float(obs.c_rate) + p["g_dv"] * inv_dv + p["g_istd"] * float(obs.i_std_a)
        else:
            log_r = p["g0"]
        R = float(np.exp(np.clip(log_r, params.log_r_min, params.log_r_max)))
        return True, float(yhat), H, R

    return False, np.nan, np.zeros(3, dtype=float), np.nan
