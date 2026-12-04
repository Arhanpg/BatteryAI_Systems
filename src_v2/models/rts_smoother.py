"""Offline Rauch-Tung-Striebel (RTS) Smoother — STRICTLY FOR TRAINING E-STEP OR POST-HOC ANALYSIS ONLY.

Never called during causal validation/test/online inference.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from .ekf import FilterStepRecord


@dataclass
class SmoothStepRecord:
    """Smoothed posterior state mean, covariance, and lag-one cross-covariance P_{k,k-1|K}."""

    event_index: int
    x_smooth: np.ndarray
    P_smooth: np.ndarray
    J_gain: np.ndarray
    P_lag1: np.ndarray  # Cov(x_k, x_{k-1} | y_{1:K}) for k >= 1


def _inv3x3_sym(A: np.ndarray) -> np.ndarray | None:
    """Closed-form cofactor inverse for 3x3 SPD matrix (avoids LAPACK Python dispatch overhead)."""
    a00, a01, a02 = float(A[0, 0]), float(A[0, 1]), float(A[0, 2])
    a11, a12, a22 = float(A[1, 1]), float(A[1, 2]), float(A[2, 2])
    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    det = a00 * c00 + a01 * c01 + a02 * c02
    if det <= 1e-24:
        return None
    c11 = a00 * a22 - a02 * a02
    c12 = a02 * a01 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    inv_det = 1.0 / det
    return np.array(
        [
            [c00 * inv_det, c01 * inv_det, c02 * inv_det],
            [c01 * inv_det, c11 * inv_det, c12 * inv_det],
            [c02 * inv_det, c12 * inv_det, c22 * inv_det],
        ],
        dtype=float,
    )


def rts_smooth_train_only(filter_records: Sequence[FilterStepRecord]) -> list[SmoothStepRecord]:
    """Run backward RTS recursion over training filter records (offline E-step only).

    Uses exact closed-form 3x3 SPD solve with LAPACK fallback.
    """
    K = len(filter_records)
    if K == 0:
        return []

    x_s = [np.zeros(3, dtype=float) for _ in range(K)]
    P_s = [np.eye(3, dtype=float) for _ in range(K)]
    J_list = [np.zeros((3, 3), dtype=float) for _ in range(K)]
    P_lag = [np.zeros((3, 3), dtype=float) for _ in range(K)]

    x_s[-1] = filter_records[-1].x_filt.copy()
    P_s[-1] = filter_records[-1].P_filt.copy()
    I3_jit = 1e-12 * np.eye(3, dtype=float)

    for k in range(K - 2, -1, -1):
        rec_k = filter_records[k]
        rec_next = filter_records[k + 1]
        F_next = rec_next.F_prev
        P_pred_next = 0.5 * (rec_next.P_pred + rec_next.P_pred.T) + I3_jit
        inv_P = _inv3x3_sym(P_pred_next)
        if inv_P is not None:
            J_k = rec_k.P_filt @ F_next.T @ inv_P
        else:
            J_k = np.linalg.solve(P_pred_next, F_next @ rec_k.P_filt).T
        J_list[k] = J_k

        x_s[k] = rec_k.x_filt + J_k @ (x_s[k + 1] - rec_next.x_pred)
        P_k = rec_k.P_filt + J_k @ (P_s[k + 1] - P_pred_next) @ J_k.T
        P_s[k] = 0.5 * (P_k + P_k.T)
        P_lag[k + 1] = P_s[k + 1] @ J_k.T

    return [
        SmoothStepRecord(
            event_index=filter_records[k].event_index,
            x_smooth=x_s[k],
            P_smooth=P_s[k],
            J_gain=J_list[k],
            P_lag1=P_lag[k],
        )
        for k in range(K)
    ]
