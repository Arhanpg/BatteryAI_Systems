"""Causal Last-Anchor Persistence & Persistence+Linear-Drift Baselines (Group 1 & 2)."""
from __future__ import annotations

from typing import Sequence
import numpy as np

from ..models.intermittent_anchor_em import CellEventSequence
from ..models.ec_ssm import CellOnlinePrediction


class PersistenceBaseline:
    """Strictly causal last-observed diagnostic anchor persistence (predicts prior mean before anchor)."""

    name = "persistence"

    def __init__(self, sigma_floor: float = 0.015) -> None:
        self.sigma_floor = sigma_floor
        self.q0_prior_: float = 2.0
        self.obs_sigma_: float = 0.03
        self.rate_offset_b1_: float = 0.0

    def fit(self, train_sequences: Sequence[CellEventSequence]) -> PersistenceBaseline:
        q0s = []
        diffs = []
        canon_errs = []
        e1_dc, e1_res = [], []
        for s in train_sequences:
            has_e0 = any(o.event_code == 0 and np.isfinite(o.y_obs) for o in s.observations)
            last_q = float(s.q_init_prior)
            for k, o in enumerate(s.observations):
                if o.event_code == 0 and np.isfinite(o.y_obs):
                    if k == 0:
                        q0s.append(float(o.y_obs))
                    else:
                        diffs.append(float(o.y_obs) - last_q)
                    last_q = float(o.y_obs)
                elif o.event_code == 1 and np.isfinite(o.y_obs) and has_e0 and abs(o.c_rate - 1.0) > 1e-4:
                    e1_dc.append(float(o.c_rate - 1.0))
                    e1_res.append(float(o.y_obs - last_q))
        self.q0_prior_ = float(np.mean(q0s)) if q0s else (float(train_sequences[0].q_init_prior) if train_sequences else 2.0)
        if len(e1_dc) >= 3 and np.mean(np.square(e1_dc)) > 1e-4:
            self.rate_offset_b1_ = float(np.dot(e1_dc, e1_res) / (np.dot(e1_dc, e1_dc) + 1e-2))
        self.obs_sigma_ = float(max(np.std(diffs) if len(diffs) >= 3 else 0.03, self.sigma_floor))
        return self

    def predict_causal(
        self,
        seq: CellEventSequence,
        allow_diagnostic_updates: bool = True,
    ) -> CellOnlinePrediction:
        n = len(seq.observations)
        q_hat = np.empty(n, dtype=float)
        std_hat = np.empty(n, dtype=float)
        last_q = float(self.q0_prior_)
        steps_since = 0

        for k, (tr, obs) in enumerate(zip(seq.transitions, seq.observations)):
            steps_since += 1
            q_hat[k] = last_q
            std_hat[k] = float(self.obs_sigma_ * np.sqrt(max(steps_since / 10.0, 1.0)))

            if allow_diagnostic_updates and obs.event_code in (0, 1) and np.isfinite(obs.y_obs):
                if obs.event_code == 0:
                    last_q = float(obs.y_obs)
                else:
                    last_q = float(obs.y_obs - self.rate_offset_b1_ * (obs.c_rate - 1.0))
                steps_since = 0

        return CellOnlinePrediction(
            physical_cell_id=seq.physical_cell_id,
            q_hat_ah=q_hat,
            q_hat_std_ah=std_hat,
            p_filter_var=std_hat ** 2,
            epistemic_var=np.zeros(n, dtype=float),
            r_hat=np.zeros(n, dtype=float),
            eta_hat=np.zeros(n, dtype=float),
            log_lik=np.zeros(n, dtype=float),
        )


class PersistenceDriftBaseline(PersistenceBaseline):
    """Causal Persistence + global/online fade-per-Ah drift (Group 2 hard gate baseline)."""

    name = "persistence_drift"

    def __init__(self, sigma_floor: float = 0.012) -> None:
        super().__init__(sigma_floor=sigma_floor)
        self.fade_per_ah_: float = 0.0005

    def fit(self, train_sequences: Sequence[CellEventSequence]) -> PersistenceDriftBaseline:
        super().fit(train_sequences)
        slopes = []
        for s in train_sequences:
            cum_ah = 0.0
            anchors_ah, anchors_q = [], []
            for k, (tr, o) in enumerate(zip(s.transitions, s.observations)):
                cum_ah += max(float(tr.delta_ah), 0.0)
                if o.event_code == 0 and np.isfinite(o.y_obs):
                    anchors_ah.append(cum_ah)
                    anchors_q.append(float(o.y_obs))
            if len(anchors_ah) >= 2 and (anchors_ah[-1] - anchors_ah[0]) > 5.0:
                dq = anchors_q[-1] - anchors_q[0]
                dah = anchors_ah[-1] - anchors_ah[0]
                slopes.append(-dq / dah)
        self.fade_per_ah_ = float(np.clip(np.median(slopes) if slopes else 0.0005, 0.0, 0.01))
        # Calibrate residual sigma on training anchor errors under this causal drift rule
        errs = []
        for s in train_sequences:
            pred = self.predict_causal(s, allow_diagnostic_updates=True)
            for k, o in enumerate(s.observations):
                if o.event_code == 0 and np.isfinite(o.y_obs):
                    errs.append(float(o.y_obs - pred.q_hat_ah[k]))
        self.obs_sigma_ = float(max(np.std(errs) if len(errs) >= 5 else 0.02, self.sigma_floor))
        return self

    def predict_causal(
        self,
        seq: CellEventSequence,
        allow_diagnostic_updates: bool = True,
    ) -> CellOnlinePrediction:
        n = len(seq.observations)
        q_hat = np.empty(n, dtype=float)
        std_hat = np.empty(n, dtype=float)
        last_q = float(self.q0_prior_)
        ah_since = 0.0
        n_anchors = 0
        cum_ah = 0.0
        first_anchor_q = None
        first_anchor_ah = 0.0
        local_fade = self.fade_per_ah_

        for k, (tr, obs) in enumerate(zip(seq.transitions, seq.observations)):
            d_ah = max(float(tr.delta_ah), 0.0) if k > 0 else 0.0
            ah_since += d_ah
            cum_ah += d_ah
            # Predict strictly BEFORE seeing anchor y_k
            q_hat[k] = float(max(last_q - local_fade * ah_since, 0.1))
            std_hat[k] = float(max(self.obs_sigma_ * np.sqrt(1.0 + ah_since / 20.0), self.sigma_floor))

            if allow_diagnostic_updates and obs.event_code in (0, 1) and np.isfinite(obs.y_obs):
                y_canon = float(obs.y_obs) if obs.event_code == 0 else float(obs.y_obs - self.rate_offset_b1_ * (obs.c_rate - 1.0))
                if first_anchor_q is None:
                    first_anchor_q = y_canon
                    first_anchor_ah = cum_ah
                elif (cum_ah - first_anchor_ah) > 10.0 and n_anchors >= 2:
                    # Shrink empirical causal cell drift smoothly toward population fade rate
                    emp_fade = float(np.clip((first_anchor_q - y_canon) / (cum_ah - first_anchor_ah), 0.0, 0.01))
                    w_emp = min(n_anchors / 5.0, 0.6)
                    local_fade = float((1.0 - w_emp) * self.fade_per_ah_ + w_emp * emp_fade)
                last_q = y_canon
                ah_since = 0.0
                n_anchors += 1

        return CellOnlinePrediction(
            physical_cell_id=seq.physical_cell_id,
            q_hat_ah=q_hat,
            q_hat_std_ah=std_hat,
            p_filter_var=std_hat ** 2,
            epistemic_var=np.zeros(n, dtype=float),
            r_hat=np.full(n, np.log(np.expm1(max(self.fade_per_ah_, 1e-6))), dtype=float),
            eta_hat=np.zeros(n, dtype=float),
            log_lik=np.zeros(n, dtype=float),
        )
