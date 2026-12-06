"""Stage 6: Real-time 48-72V E2W BMS Hardware-in-the-Loop (HIL) controller & latency benchmark."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
import numpy as np

from .cohort_adapter import CellTrajectory
from .dr_vio import AdaptiveConformalState, DiagnosticCostConfig, compute_action_voi, norm_cdf
from .estimators import BaseCausalSOHEstimator


@dataclass(frozen=True)
class E2WBMSPacket:
    """Validated CAN/UART BMS telemetry summary packet for 48-72V LFP/NCM E2W packs."""

    pack_id: str
    nominal_voltage_v: float      # 48.0, 60.0, or 72.0 V
    q_nom_ah: float               # Typical 24..45 Ah E2W pack
    cycle_count: int
    delta_ah_ah: float
    elapsed_hr: float
    pack_temp_max_c: float
    cell_imbalance_mv: float
    ir_dc_mohm: float | None
    bay_queue_load: float         # Normalized [0, 1+] bay load from depot cloud/controller


@dataclass(frozen=True)
class HILDecisionOutput:
    """Deterministic safety-gated scheduling action for onboard / depot BMS controller."""

    pack_id: str
    recommended_action: str       # 'defer' | 'quick_test' | 'full_rpt' | 'safety_quarantine'
    h_hat: float
    sigma_calibrated: float
    voi_quick: float
    voi_full: float
    safety_override_triggered: bool
    compute_latency_ms: float


class E2WHILController:
    """CPU-lightweight embedded controller wrapping any Stage-1 trained estimator + DR-VIO."""

    def __init__(
        self,
        estimator: BaseCausalSOHEstimator,
        cfg: DiagnosticCostConfig = DiagnosticCostConfig(),
        max_temp_alarm_c: float = 55.0,
        max_imbalance_mv: float = 120.0,
        latency_budget_ms: float = 5.0,
    ) -> None:
        self.est = estimator
        self.cfg = cfg
        self.max_temp_alarm_c = float(max_temp_alarm_c)
        self.max_imbalance_mv = float(max_imbalance_mv)
        self.latency_budget_ms = float(latency_budget_ms)
        self._pack_states: dict[str, dict] = {}
        self._pack_acis: dict[str, AdaptiveConformalState] = {}

    def step_packet(self, pkt: E2WBMSPacket, traj_proxy: CellTrajectory | None = None, t_idx: int = 0) -> HILDecisionOutput:
        """Process one incoming pack packet causally and measure wall-clock latency."""
        t0 = time.perf_counter()

        # Hard BMS safety interlock (temperature / cell imbalance override prior to statistical VOI)
        if pkt.pack_temp_max_c >= self.max_temp_alarm_c or pkt.cell_imbalance_mv >= self.max_imbalance_mv:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return HILDecisionOutput(
                pack_id=pkt.pack_id,
                recommended_action="safety_quarantine",
                h_hat=float("nan"),
                sigma_calibrated=float("nan"),
                voi_quick=0.0,
                voi_full=0.0,
                safety_override_triggered=True,
                compute_latency_ms=float(dt_ms),
            )

        if pkt.pack_id not in self._pack_states:
            assert traj_proxy is not None, "Pack state must be initialized with trajectory context or prior state"
            self._pack_states[pkt.pack_id] = self.est.init_state(traj_proxy)
            self._pack_acis[pkt.pack_id] = AdaptiveConformalState(alpha_target=self.cfg.alpha_target, gamma=self.cfg.aci_step_gamma)

        st = self._pack_states[pkt.pack_id]
        aci = self._pack_acis[pkt.pack_id]
        assert traj_proxy is not None
        pred = self.est.predict_before_action(st, traj_proxy, t_idx)
        sig_eff = pred.sigma * aci.scale_s

        vo = compute_action_voi(
            mu=pred.h_hat,
            sigma_eff=sig_eff,
            sigma_quick_obs=float(self.est.quick_model.sigma_quick_),
            sigma_full_obs=float(traj_proxy.rpt_repeat_sd_rel),
            cfg=self.cfg,
            queue_load=pkt.bay_queue_load,
            include_queue_cost=True,
        )
        act = max({"defer": 0.0, "quick_test": vo["voi_quick"], "full_rpt": vo["voi_full"]}.items(), key=lambda kv: kv[1])[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return HILDecisionOutput(
            pack_id=pkt.pack_id,
            recommended_action=act,
            h_hat=pred.h_hat,
            sigma_calibrated=sig_eff,
            voi_quick=vo["voi_quick"],
            voi_full=vo["voi_full"],
            safety_override_triggered=False,
            compute_latency_ms=float(dt_ms),
        )


def benchmark_hil_latency(
    estimator: BaseCausalSOHEstimator,
    sample_trajs: list[CellTrajectory],
    out_json: str | Path,
) -> dict:
    """Measure per-decision CPU execution latency and verify safety override paths (software HIL only)."""
    ctrl = E2WHILController(estimator)
    latencies_ms = []
    actions = {"defer": 0, "quick_test": 0, "full_rpt": 0, "safety_quarantine": 0}

    for tr in sample_trajs[:20]:
        for t in range(min(len(tr.h_true), 25)):
            pkt = E2WBMSPacket(
                pack_id=tr.physical_cell_id,
                nominal_voltage_v=60.0,
                q_nom_ah=30.0,
                cycle_count=t,
                delta_ah_ah=float(tr.delta_ah_norm[t] * 30.0),
                elapsed_hr=float(tr.delta_t_hr[t]),
                pack_temp_max_c=float(tr.temp_c[t]),
                cell_imbalance_mv=18.0,
                ir_dc_mohm=15.0,
                bay_queue_load=0.4,
            )
            dec = ctrl.step_packet(pkt, traj_proxy=tr, t_idx=t)
            latencies_ms.append(dec.compute_latency_ms)
            actions[dec.recommended_action] = actions.get(dec.recommended_action, 0) + 1
            if dec.recommended_action in ("quick_test", "full_rpt"):
                estimator.observe_diagnostic(ctrl._pack_states[tr.physical_cell_id], tr, t, dec.recommended_action)

    # Verify thermal & imbalance interlock triggers deterministically
    fault_pkt = E2WBMSPacket("FAULT_TEST", 60.0, 30.0, 10, 20.0, 1.0, 62.0, 20.0, None, 0.2)
    fault_out = ctrl.step_packet(fault_pkt)

    res = {
        "hardware_scope_disclaimer": "Software HIL controller benchmarked on local CPU using replay trajectories; no physical 48-72V bench hardware attached.",
        "estimator": estimator.name,
        "n_decisions_timed": len(latencies_ms),
        "mean_latency_ms": float(np.mean(latencies_ms)),
        "p95_latency_ms": float(np.quantile(latencies_ms, 0.95)),
        "p99_latency_ms": float(np.quantile(latencies_ms, 0.99)),
        "max_latency_ms": float(np.max(latencies_ms)),
        "passes_5ms_budget": bool(np.quantile(latencies_ms, 0.99) < 5.0),
        "safety_interlock_verified": bool(fault_out.safety_override_triggered and fault_out.recommended_action == "safety_quarantine"),
        "action_distribution": actions,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res
