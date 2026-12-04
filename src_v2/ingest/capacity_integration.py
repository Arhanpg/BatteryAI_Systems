"""Raw current/time capacity integration with verified source polarity and QC flags."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import numpy as np


class CurrentPolarity(str, Enum):
    """Verified sign convention for battery cycler current measurements."""

    NEGATIVE_DISCHARGE = "NEGATIVE_DISCHARGE"
    POSITIVE_DISCHARGE = "POSITIVE_DISCHARGE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class IntegrationResult:
    """Detailed physical integration diagnostics for a single continuous event segment."""

    q_discharge_ah: float
    q_charge_ah: float
    q_abs_ah: float
    duration_s: float
    n_samples: int
    n_positive_dt: int
    n_zero_dt: int
    n_negative_dt: int
    max_dt_s: float
    median_dt_s: float
    status: str


def integrate_segment_capacity(
    time_s: np.ndarray,
    current_a: np.ndarray,
    polarity: CurrentPolarity,
    rest_eps_a: float = 0.015,
) -> IntegrationResult:
    """Integrate directional discharge/charge Ah via trapezoidal rule on strictly positive dt.

    Formula: Q_seg(Ah) = (1/3600) * sum_j ((I_dis,j + I_dis,j+1)/2) * (t_{j+1} - t_j)
    over strictly positive finite time increments dt > 0.
    Duplicate timestamps (dt == 0) are ignored in summation and counted; negative time
    reversals (dt < 0) are excluded from summation and trigger timestamp quality flags.
    """
    t = np.asarray(time_s, dtype=float).reshape(-1)
    i = np.asarray(current_a, dtype=float).reshape(-1)
    n = min(len(t), len(i))
    t, i = t[:n], i[:n]
    finite = np.isfinite(t) & np.isfinite(i)
    t, i = t[finite], i[finite]

    if len(t) < 2:
        return IntegrationResult(
            q_discharge_ah=np.nan,
            q_charge_ah=np.nan,
            q_abs_ah=np.nan,
            duration_s=0.0,
            n_samples=len(t),
            n_positive_dt=0,
            n_zero_dt=0,
            n_negative_dt=0,
            max_dt_s=0.0,
            median_dt_s=0.0,
            status="INSUFFICIENT_SAMPLES",
        )

    dt = np.diff(t)
    pos_mask = dt > 0.0
    zero_cnt = int(np.sum(dt == 0.0))
    neg_cnt = int(np.sum(dt < 0.0))

    if not np.any(pos_mask):
        return IntegrationResult(
            q_discharge_ah=np.nan,
            q_charge_ah=np.nan,
            q_abs_ah=np.nan,
            duration_s=0.0,
            n_samples=len(t),
            n_positive_dt=0,
            n_zero_dt=zero_cnt,
            n_negative_dt=neg_cnt,
            max_dt_s=0.0,
            median_dt_s=0.0,
            status="NO_POSITIVE_TIMESTEPS",
        )

    dt_pos = dt[pos_mask]
    i0 = i[:-1][pos_mask]
    i1 = i[1:][pos_mask]
    q_abs_ah = float(np.sum(0.5 * (np.abs(i0) + np.abs(i1)) * dt_pos) / 3600.0)
    duration_s = float(np.sum(dt_pos))
    max_dt_s = float(np.max(dt_pos))
    median_dt_s = float(np.median(dt_pos))

    if polarity == CurrentPolarity.NEGATIVE_DISCHARGE:
        i_dis0 = np.clip(-i0, 0.0, None)
        i_dis1 = np.clip(-i1, 0.0, None)
        i_chg0 = np.clip(i0, 0.0, None)
        i_chg1 = np.clip(i1, 0.0, None)
    elif polarity == CurrentPolarity.POSITIVE_DISCHARGE:
        i_dis0 = np.clip(i0, 0.0, None)
        i_dis1 = np.clip(i1, 0.0, None)
        i_chg0 = np.clip(-i0, 0.0, None)
        i_chg1 = np.clip(-i1, 0.0, None)
    else:
        return IntegrationResult(
            q_discharge_ah=np.nan,
            q_charge_ah=np.nan,
            q_abs_ah=q_abs_ah,
            duration_s=duration_s,
            n_samples=len(t),
            n_positive_dt=int(np.sum(pos_mask)),
            n_zero_dt=zero_cnt,
            n_negative_dt=neg_cnt,
            max_dt_s=max_dt_s,
            median_dt_s=median_dt_s,
            status="UNKNOWN_POLARITY",
        )

    # Zero out noise-floor currents strictly below rest_eps_a if desired, while preserving true tails
    q_dis_ah = float(np.sum(0.5 * (i_dis0 + i_dis1) * dt_pos) / 3600.0)
    q_chg_ah = float(np.sum(0.5 * (i_chg0 + i_chg1) * dt_pos) / 3600.0)
    status = "OK" if neg_cnt == 0 else "OK_WITH_NEGATIVE_DT_DROPPED"
    if zero_cnt > 0 and neg_cnt == 0:
        status = "OK_WITH_ZERO_DT_IGNORED"

    return IntegrationResult(
        q_discharge_ah=q_dis_ah,
        q_charge_ah=q_chg_ah,
        q_abs_ah=q_abs_ah,
        duration_s=duration_s,
        n_samples=len(t),
        n_positive_dt=int(np.sum(pos_mask)),
        n_zero_dt=zero_cnt,
        n_negative_dt=neg_cnt,
        max_dt_s=max_dt_s,
        median_dt_s=median_dt_s,
        status=status,
    )


def compare_counter_discrepancy(
    integrated_ah: float,
    reported_ah: float,
    tol_pct: float = 1.0,
) -> tuple[float, bool]:
    """Return signed relative discrepancy (%) and whether |discrepancy| <= tol_pct."""
    if not (np.isfinite(integrated_ah) and np.isfinite(reported_ah) and reported_ah > 0.0):
        return np.nan, False
    pct = 100.0 * (integrated_ah - reported_ah) / reported_ah
    return float(pct), bool(abs(pct) <= tol_pct)


def check_voltage_cutoffs(
    voltage_v: np.ndarray,
    lower_cutoff_v: float | None = None,
    upper_cutoff_v: float | None = None,
    tol_v: float = 0.05,
) -> tuple[float, float, bool | None, bool | None]:
    """Compute voltage extrema and conservative cutoff attainment flags."""
    v = np.asarray(voltage_v, dtype=float).reshape(-1)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, None, None
    v_min = float(np.min(v))
    v_max = float(np.max(v))
    hit_low = bool(v_min <= lower_cutoff_v + tol_v) if lower_cutoff_v is not None else None
    hit_high = bool(v_max >= upper_cutoff_v - tol_v) if upper_cutoff_v is not None else None
    return v_min, v_max, hit_low, hit_high
