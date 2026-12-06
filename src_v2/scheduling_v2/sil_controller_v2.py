"""Gate 6 Software-in-the-Loop (SIL) BMS controller benchmark using genuine incoming BMS packet fields."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
import numpy as np

from .estimators_v2 import BaseEstimatorV2
from .manifest_and_data import CausalCellTrajectoryV2
from .risk_constrained_scheduler import DebiasedACIState, SequentialRiskConfig, _select_mkr_rcs_action


@dataclass(frozen=True)
class BMSPacketV2:
    """Strictly causal runtime CAN/UART summary packet for an EV/E2W pack."""

    pack_id: str
    nominal_voltage_v: float
    q_nom_ah: float
    cycle_count: int
    delta_ah_ah: float
    elapsed_hr: float
    pack_temp_max_c: float
    cell_imbalance_mv: float
    ir_dc_mohm: float | None
    charge_duration_min: float
    cc_duration_min: float
    cv_ratio: float
    bay_queue_load: float
    full_rpt_measured_ah: float | None = None


@dataclass(frozen=True)
class SILDecisionV2:
    pack_id: str
    recommended_action: str
    h_hat: float
    sigma_calibrated: float
    rho_h_step_defer: float
    safety_override_triggered: bool
    compute_latency_ms: float


class E2WSILControllerV2:
    """Streaming online BMS diagnostic scheduler driven solely by incoming BMSPacketV2 messages."""

    def __init__(
        self,
        estimator: BaseEstimatorV2,
        cfg: SequentialRiskConfig = SequentialRiskConfig(),
        max_temp_alarm_c: float = 55.0,
        max_imbalance_mv: float = 120.0,
    ) -> None:
        self.est = estimator
        self.cfg = cfg
        self.max_temp_alarm_c = float(max_temp_alarm_c)
        self.max_imbalance_mv = float(max_imbalance_mv)
        self._sessions: dict[str, dict] = {}

    def process_packet(self, pkt: BMSPacketV2, has_quick_test: bool = True) -> SILDecisionV2:
        t0 = time.perf_counter()

        if pkt.pack_temp_max_c >= self.max_temp_alarm_c or pkt.cell_imbalance_mv >= self.max_imbalance_mv:
            return SILDecisionV2(
                pack_id=pkt.pack_id,
                recommended_action="safety_quarantine",
                h_hat=float("nan"),
                sigma_calibrated=float("nan"),
                rho_h_step_defer=1.0,
                safety_override_triggered=True,
                compute_latency_ms=float((time.perf_counter() - t0) * 1000.0),
            )

        sess = self._sessions.get(pkt.pack_id)
        ir_avail = 1.0 if (pkt.ir_dc_mohm is not None and pkt.ir_dc_mohm > 0.0) else 0.0
        ir_ohm = (pkt.ir_dc_mohm / 1000.0) if ir_avail > 0.5 and pkt.ir_dc_mohm is not None else float("nan")

        if sess is None:
            q0 = float(pkt.full_rpt_measured_ah) if pkt.full_rpt_measured_ah is not None else float(pkt.q_nom_ah)
            ir0 = ir_ohm if np.isfinite(ir_ohm) else 0.016
            tr = CausalCellTrajectoryV2(
                physical_cell_id=pkt.pack_id,
                cohort="SIL_STREAM",
                protocol=f"{int(pkt.nominal_voltage_v)}V_SIL",
                q0_ah=q0,
                t_steps=np.array([float(pkt.cycle_count)], dtype=float),
                elapsed_days=np.array([pkt.elapsed_hr / 24.0], dtype=float),
                delta_ah_norm=np.array([pkt.delta_ah_ah / max(q0, 1e-6)], dtype=float),
                delta_t_hr=np.array([pkt.elapsed_hr], dtype=float),
                temp_c=np.array([pkt.pack_temp_max_c], dtype=float),
                dod_step=np.array([min(max(pkt.delta_ah_ah / max(q0, 1e-6), 0.1), 1.0)], dtype=float),
                cum_ah_norm=np.array([pkt.delta_ah_ah / max(q0, 1e-6)], dtype=float),
                h_true=np.array([float(pkt.full_rpt_measured_ah / max(q0, 1e-6)) if pkt.full_rpt_measured_ah else 1.0], dtype=float),
                quick_features=np.array(
                    [[(ir_ohm - ir0) if np.isfinite(ir_ohm) else 0.0, ir_avail, pkt.charge_duration_min, pkt.cc_duration_min, pkt.cv_ratio, pkt.pack_temp_max_c]],
                    dtype=float,
                ),
                quick_feature_names=("delta_ir_ohm", "ir_available", "charge_duration_min", "cc_duration_min", "cv_ratio", "temp_mean_c"),
                has_quick_test=has_quick_test,
                rpt_repeat_sd_rel=0.004,
            )
            st = self.est.init_state(tr)
            sess = {
                "q0": q0,
                "ir0": ir0,
                "traj": tr,
                "state": st,
                "aci": DebiasedACIState(alpha_target=self.cfg.alpha_target, gamma=self.cfg.aci_step_gamma),
                "t_idx": 0,
                "last_full_t": 0,
                "cum_risk_excess": 0.0,
            }
            self._sessions[pkt.pack_id] = sess
        else:
            q0, ir0 = sess["q0"], sess["ir0"]
            tr_old: CausalCellTrajectoryV2 = sess["traj"]
            da_norm = pkt.delta_ah_ah / max(q0, 1e-6)
            h_meas = float(pkt.full_rpt_measured_ah / max(q0, 1e-6)) if pkt.full_rpt_measured_ah is not None else tr_old.h_true[-1]
            dD_inc = self.est.exp_params.alpha_ah * da_norm + self.est.exp_params.beta_cal * np.exp(
                np.clip(self.est.exp_params.kappa_temp * (pkt.pack_temp_max_c - 25.0), -2.5, 2.5)
            ) * (pkt.elapsed_hr / 24.0)
            sess["state"]["D"] = np.append(sess["state"]["D"], sess["state"]["D"][-1] + max(dD_inc, 1e-5))
            qrow = np.array(
                [[(ir_ohm - ir0) if np.isfinite(ir_ohm) else 0.0, ir_avail, pkt.charge_duration_min, pkt.cc_duration_min, pkt.cv_ratio, pkt.pack_temp_max_c]],
                dtype=float,
            )
            tr_new = CausalCellTrajectoryV2(
                physical_cell_id=tr_old.physical_cell_id,
                cohort=tr_old.cohort,
                protocol=tr_old.protocol,
                q0_ah=q0,
                t_steps=np.append(tr_old.t_steps, float(pkt.cycle_count)),
                elapsed_days=np.append(tr_old.elapsed_days, tr_old.elapsed_days[-1] + pkt.elapsed_hr / 24.0),
                delta_ah_norm=np.append(tr_old.delta_ah_norm, da_norm),
                delta_t_hr=np.append(tr_old.delta_t_hr, pkt.elapsed_hr),
                temp_c=np.append(tr_old.temp_c, pkt.pack_temp_max_c),
                dod_step=np.append(tr_old.dod_step, min(max(da_norm, 0.1), 1.0)),
                cum_ah_norm=np.append(tr_old.cum_ah_norm, tr_old.cum_ah_norm[-1] + da_norm),
                h_true=np.append(tr_old.h_true, h_meas),
                quick_features=np.vstack([tr_old.quick_features, qrow]),
                quick_feature_names=tr_old.quick_feature_names,
                has_quick_test=has_quick_test,
                rpt_repeat_sd_rel=0.004,
            )
            sess["traj"] = tr_new
            sess["t_idx"] += 1

        t_i = sess["t_idx"]
        tr_now = sess["traj"]
        st = sess["state"]
        aci: DebiasedACIState = sess["aci"]
        pred = self.est.predict_before_action(st, tr_now, t_i)
        sig_eff = pred.sigma * aci.scale_s

        D = st["D"]
        mean_d = float(np.mean(np.diff(D[-4:]))) if len(D) >= 2 else self.est.knee_prior.median_step_d
        future_d = np.full(self.cfg.horizon_H, max(mean_d, 1e-4), dtype=float)
        _, sig_q = self.est.quick_model.predict_quick_params(tr_now, t_i, float(D[t_i]))

        act, rho_def, _ = _select_mkr_rcs_action(
            pred=pred,
            sigma_eff=sig_eff,
            sigma_quick=sig_q,
            sigma_full=0.004,
            future_d_causal=future_d,
            steps_since_full=(t_i - sess["last_full_t"]),
            cum_risk_excess=sess["cum_risk_excess"],
            est=self.est,
            has_quick=has_quick_test,
            cfg=self.cfg,
            queue_load=pkt.bay_queue_load,
            include_queue_cost=True,
        )

        if act == "quick_test":
            self.est.observe_diagnostic(st, tr_now, t_i, "quick_test")
        elif act == "full_rpt" and pkt.full_rpt_measured_ah is not None:
            self.est.observe_diagnostic(st, tr_now, t_i, "full_rpt")
            aci.update(tr_now.h_true[t_i], pred.h_hat, pred.sigma)
            sess["last_full_t"] = t_i

        return SILDecisionV2(
            pack_id=pkt.pack_id,
            recommended_action=act,
            h_hat=pred.h_hat,
            sigma_calibrated=sig_eff,
            rho_h_step_defer=rho_def,
            safety_override_triggered=False,
            compute_latency_ms=float((time.perf_counter() - t0) * 1000.0),
        )


def run_sil_benchmark_v2(est: BaseEstimatorV2, sample_trajs: list[CausalCellTrajectoryV2], out_json: str | Path) -> dict:
    """Benchmark true streaming packet ingestion without supplying prebuilt future traj_proxy objects."""
    ctrl = E2WSILControllerV2(est)
    lats = []
    acts = {"defer": 0, "quick_test": 0, "full_rpt": 0, "safety_quarantine": 0}

    for tr in sample_trajs[:20]:
        for t in range(min(len(tr.h_true), 25)):
            qf = tr.quick_features[t]
            ir_mohm = (16.0 + float(qf[0]) * 1000.0) if float(qf[1]) > 0.5 else None
            pkt = BMSPacketV2(
                pack_id=tr.physical_cell_id,
                nominal_voltage_v=60.0,
                q_nom_ah=30.0,
                cycle_count=int(tr.t_steps[t]),
                delta_ah_ah=float(tr.delta_ah_norm[t] * 30.0),
                elapsed_hr=float(max(tr.delta_t_hr[t], 0.5)),
                pack_temp_max_c=float(tr.temp_c[t]),
                cell_imbalance_mv=18.0,
                ir_dc_mohm=ir_mohm,
                charge_duration_min=float(qf[2]),
                cc_duration_min=float(qf[3]),
                cv_ratio=float(qf[4]),
                bay_queue_load=0.35,
                full_rpt_measured_ah=float(tr.h_true[t] * 30.0),
            )
            dec = ctrl.process_packet(pkt, has_quick_test=True)
            lats.append(dec.compute_latency_ms)
            acts[dec.recommended_action] = acts.get(dec.recommended_action, 0) + 1

    fault = BMSPacketV2("FAULT_PACK", 60.0, 30.0, 10, 15.0, 1.0, 62.0, 150.0, 22.0, 25.0, 15.0, 0.3, 0.5)
    fout = ctrl.process_packet(fault)

    res = {
        "benchmark_classification": "Software-in-the-Loop (SIL) streaming controller timing & packet validation (NO physical 48-72V hardware bench attached).",
        "estimator": est.name,
        "uses_all_packet_fields": True,
        "uses_future_traj_proxy": False,
        "n_packets_timed": len(lats),
        "mean_latency_ms": float(np.mean(lats)),
        "p95_latency_ms": float(np.quantile(lats, 0.95)),
        "p99_latency_ms": float(np.quantile(lats, 0.99)),
        "max_latency_ms": float(np.max(lats)),
        "passes_5ms_budget": bool(np.quantile(lats, 0.99) < 5.0),
        "safety_interlock_verified": bool(fout.safety_override_triggered and fout.recommended_action == "safety_quarantine"),
        "action_counts": acts,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res
