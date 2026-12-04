"""Mahalanobis innovation gating strategies with full rejection/downweighting telemetry."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GateDecision:
    accepted: bool
    r_scale: float       # multiplier applied to R (1.0 = unweighted; >1.0 = downweighted; inf = rejected)
    d2_mahalanobis: float
    mode: str
    reason: str


def evaluate_innovation_gate(
    nu: float,
    s_var: float,
    mode: str = "soft_huber",
    chi2_threshold: float = 10.828,
    huber_k: float = 2.5,
    student_nu: float = 4.0,
) -> GateDecision:
    """Compute innovation test d_M^2 = nu^2 / S and return weighting decision."""
    s_safe = max(float(s_var), 1e-12)
    d2 = float((nu * nu) / s_safe)
    d = float(np.sqrt(d2))

    if mode == "none":
        return GateDecision(True, 1.0, d2, mode, "NO_GATE")

    if mode == "soft_huber":
        if d <= huber_k:
            return GateDecision(True, 1.0, d2, mode, "WITHIN_HUBER")
        # Inflate R so effective Kalman gain scales cleanly by huber_k / d
        scale = float((d / huber_k) ** 2)
        return GateDecision(True, scale, d2, mode, f"HUBER_DOWNWEIGHT_d={d:.2f}")

    if mode == "student_t":
        scale = float((student_nu + d2) / (student_nu + 1.0))
        return GateDecision(True, max(1.0, scale), d2, mode, "STUDENT_T_WEIGHT")

    if mode == "hard_chi2":
        if d2 <= chi2_threshold:
            return GateDecision(True, 1.0, d2, mode, "PASS_CHI2")
        return GateDecision(False, float("inf"), d2, mode, f"REJECTED_CHI2_d2={d2:.2f}")

    raise ValueError(f"Unknown innovation gate mode: {mode}")
