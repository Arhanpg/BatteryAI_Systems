"""Stage 5: Discrete-event E2W battery-swapping depot simulator with bay queues (Eq 4) & sensitivity scenarios."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd

from .cohort_adapter import CellTrajectory, load_ju325_trajectories, load_mit_trajectories
from .dr_vio import AdaptiveConformalState, DiagnosticCostConfig, bayes_decision_risk, compute_action_voi, norm_cdf
from .estimators import BaseCausalSOHEstimator, build_all_estimators
from .policies import PolicyParams, calibrate_policy_thresholds_on_train


@dataclass(frozen=True)
class DepotScenarioConfig:
    """Explicitly labeled station scenario (not claimed as field-measured fleet trial data)."""

    name: str
    n_packs: int = 80
    n_bays: int = 4                  # Simultaneous diagnostic / RPT test bays (Q_max)
    max_bay_hours_per_slot: float = 12.0  # Bay-hour capacity per operational interval (~3-4 full RPTs/slot)
    dispatch_demand_frac: float = 0.65
    energy_full_kwh: float = 3.2     # 48V 30Ah (~1.44 kWh) full charge+discharge cycle ~3.2 kWh grid draw
    energy_quick_kwh: float = 0.25   # Quick impedance/pulse check ~0.25 kWh
    cost_cfg: DiagnosticCostConfig = DiagnosticCostConfig()


SCENARIOS: dict[str, DepotScenarioConfig] = {
    "conservative_low_penalty": DepotScenarioConfig(
        name="conservative_low_penalty",
        n_packs=60,
        n_bays=4,
        max_bay_hours_per_slot=10.0,
        cost_cfg=DiagnosticCostConfig(c_fs=6.0, c_fa=1.5, c_full_rpt=0.40, c_quick_test=0.10, queue_shadow_lambda=0.15),
    ),
    "base_balanced": DepotScenarioConfig(
        name="base_balanced",
        n_packs=80,
        n_bays=4,
        max_bay_hours_per_slot=10.0,
        cost_cfg=DiagnosticCostConfig(c_fs=12.0, c_fa=2.0, c_full_rpt=0.35, c_quick_test=0.08, queue_shadow_lambda=0.18),
    ),
    "severe_congested_peak": DepotScenarioConfig(
        name="severe_congested_peak",
        n_packs=100,
        n_bays=3,
        max_bay_hours_per_slot=7.5,
        cost_cfg=DiagnosticCostConfig(c_fs=18.0, c_fa=2.5, c_full_rpt=0.35, c_quick_test=0.08, queue_shadow_lambda=0.28),
    ),
}


def simulate_swap_depot_fleet(
    pack_trajs: Sequence[CellTrajectory],
    est: BaseCausalSOHEstimator,
    base_params: PolicyParams,
    policy_name: str,
    scen: DepotScenarioConfig,
    seed: int = 42,
) -> dict:
    """Simulate synchronous coupled fleet of N swapping packs competing for limited diagnostic bays."""
    rng = np.random.default_rng(seed)
    n_packs = min(scen.n_packs, len(pack_trajs))
    trajs = list(pack_trajs[:n_packs])
    horizon = min(max(len(tr.h_true) for tr in trajs), 50)

    states = [est.init_state(tr) for tr in trajs]
    acis = [AdaptiveConformalState(alpha_target=scen.cost_cfg.alpha_target, gamma=scen.cost_cfg.aci_step_gamma) for _ in range(n_packs)]
    last_full_day = [float(tr.elapsed_days[0]) for tr in trajs]
    last_full_ah = [float(tr.cum_ah_norm[0]) for tr in trajs]

    cfg = scen.cost_cfg
    sigma_quick_obs = float(est.quick_model.sigma_quick_)

    total_full = 0
    total_quick = 0
    total_deferred_by_queue = 0
    total_energy_kwh = 0.0
    total_bay_hours = 0.0
    total_test_cost = 0.0
    total_dec_loss = 0.0
    false_safe = 0
    false_alarm = 0
    peak_queue_util = 0.0
    slot_utilizations = []
    stockout_slots = 0
    active_pack_steps = 0

    for t in range(horizon):
        if t == 0:
            for i in range(n_packs):
                est.observe_diagnostic(states[i], trajs[i], 0, "full_rpt")
            continue

        active_ids = [i for i in range(n_packs) if t < len(trajs[i].h_true)]
        if not active_ids:
            break
        active_pack_steps += len(active_ids)

        preds: dict[int, object] = {}
        priorities = []
        desired_actions: dict[int, str] = {}
        curr_bay_used = 0.0
        for i in active_ids:
            pred = est.predict_before_action(states[i], trajs[i], t)
            preds[i] = pred
            sig_eff = pred.sigma * (acis[i].scale_s if policy_name in ("risk_budgeted_dr_vio", "queue_aware_dr_vio") else 1.0)
            q_load = curr_bay_used / max(scen.max_bay_hours_per_slot, 0.5)

            if policy_name == "fixed_time":
                act = "full_rpt" if (trajs[i].elapsed_days[t] - last_full_day[i]) >= base_params.fixed_time_days else "defer"
                prio = float(trajs[i].elapsed_days[t] - last_full_day[i])
            elif policy_name == "fixed_ah_throughput":
                act = "full_rpt" if (trajs[i].cum_ah_norm[t] - last_full_ah[i]) >= base_params.fixed_ah_norm else "defer"
                prio = float(trajs[i].cum_ah_norm[t] - last_full_ah[i])
            elif policy_name == "uncertainty_threshold":
                act = "full_rpt" if sig_eff >= base_params.sigma_threshold else "defer"
                prio = float(sig_eff)
            elif policy_name == "optimised_maintenance":
                rk = bayes_decision_risk(pred.h_hat, sig_eff, cfg.h_crit, cfg.c_fs, cfg.c_fa)
                act = "full_rpt" if rk >= base_params.optimised_risk_threshold else "defer"
                prio = float(rk)
            elif policy_name == "random_matched_budget":
                act = "full_rpt" if rng.random() < base_params.random_full_prob else "defer"
                prio = float(rng.random())
            else:
                vo = compute_action_voi(
                    mu=pred.h_hat,
                    sigma_eff=sig_eff,
                    sigma_quick_obs=sigma_quick_obs,
                    sigma_full_obs=float(trajs[i].rpt_repeat_sd_rel),
                    cfg=cfg,
                    queue_load=q_load,
                    include_queue_cost=(policy_name == "queue_aware_dr_vio"),
                )
                cand = {"defer": vo["voi_defer"], "quick_test": vo["voi_quick"], "full_rpt": vo["voi_full"]}
                act = max(cand.items(), key=lambda kv: kv[1])[0]
                prio = float(max(vo["voi_full"], vo["voi_quick"]))
                if policy_name in ("risk_budgeted_dr_vio", "queue_aware_dr_vio") and act == "defer":
                    if rng.random() < cfg.p_audit_quota:
                        act = "full_rpt"
                        prio = 0.05

            desired_actions[i] = act
            priorities.append((prio, i))

        order = (
            [i for _, i in sorted(priorities, key=lambda x: x[0], reverse=True)]
            if "voi" in policy_name or "dr_vio" in policy_name or policy_name == "uncertainty_threshold" or policy_name == "optimised_maintenance"
            else list(active_ids)
        )

        assigned = {i: "defer" for i in active_ids}
        bay_used = 0.0
        for i in order:
            act = desired_actions[i]
            if act == "defer":
                continue
            if policy_name == "queue_aware_dr_vio":
                live_q = bay_used / max(scen.max_bay_hours_per_slot, 0.5)
                sig_eff = preds[i].sigma * acis[i].scale_s
                vo = compute_action_voi(
                    preds[i].h_hat,
                    sig_eff,
                    sigma_quick_obs,
                    float(trajs[i].rpt_repeat_sd_rel),
                    cfg,
                    queue_load=live_q,
                    include_queue_cost=True,
                )
                act = max({"defer": 0.0, "quick_test": vo["voi_quick"], "full_rpt": vo["voi_full"]}.items(), key=lambda kv: kv[1])[0]
                if act == "defer":
                    continue

            dur = cfg.dur_full_hr if act == "full_rpt" else cfg.dur_quick_hr
            if bay_used + dur <= scen.max_bay_hours_per_slot:
                assigned[i] = act
                bay_used += dur
            elif act == "full_rpt" and policy_name == "queue_aware_dr_vio" and (bay_used + cfg.dur_quick_hr <= scen.max_bay_hours_per_slot):
                assigned[i] = "quick_test"
                bay_used += cfg.dur_quick_hr
            else:
                total_deferred_by_queue += 1

        util = bay_used / max(scen.max_bay_hours_per_slot, 1e-4)
        slot_utilizations.append(util)
        peak_queue_util = max(peak_queue_util, util)

        unavailable_packs = sum(1 for a in assigned.values() if a == "full_rpt")
        avail_frac = (len(active_ids) - unavailable_packs) / max(len(active_ids), 1)
        if avail_frac < scen.dispatch_demand_frac + 0.15:
            stockout_slots += 1

        for i in active_ids:
            act = assigned[i]
            if act in ("quick_test", "full_rpt"):
                est.observe_diagnostic(states[i], trajs[i], t, act)
                post_pred = est.predict_before_action(states[i], trajs[i], t)
                post_sig = post_pred.sigma * (acis[i].scale_s if policy_name in ("risk_budgeted_dr_vio", "queue_aware_dr_vio") else 1.0)
            else:
                post_pred = preds[i]
                post_sig = preds[i].sigma * (acis[i].scale_s if policy_name in ("risk_budgeted_dr_vio", "queue_aware_dr_vio") else 1.0)

            if act == "full_rpt":
                total_full += 1
                total_test_cost += cfg.c_full_rpt
                total_energy_kwh += scen.energy_full_kwh
                total_bay_hours += cfg.dur_full_hr
                last_full_day[i] = float(trajs[i].elapsed_days[t])
                last_full_ah[i] = float(trajs[i].cum_ah_norm[t])
                if policy_name in ("risk_budgeted_dr_vio", "queue_aware_dr_vio"):
                    acis[i].update(float(trajs[i].h_true[t]), preds[i].h_hat, preds[i].sigma)
            elif act == "quick_test":
                total_quick += 1
                total_test_cost += cfg.c_quick_test
                total_energy_kwh += scen.energy_quick_kwh
                total_bay_hours += cfg.dur_quick_hr

            p_fail = float(norm_cdf((cfg.h_crit - post_pred.h_hat) / max(post_sig, 1e-5)))
            d_field = 1 if (act == "full_rpt" and trajs[i].h_true[t] <= cfg.h_crit) else (1 if cfg.c_fs * p_fail >= cfg.c_fa * (1.0 - p_fail) else 0)
            is_fail = float(trajs[i].h_true[t]) <= cfg.h_crit
            if is_fail and d_field == 0:
                false_safe += 1
                total_dec_loss += cfg.c_fs
            elif (not is_fail) and d_field == 1:
                false_alarm += 1
                total_dec_loss += cfg.c_fa

    n_pack_steps = max(active_pack_steps, 1)
    return {
        "scenario": scen.name,
        "policy": policy_name,
        "n_packs": n_packs,
        "horizon_slots": horizon - 1,
        "full_rpt_count": total_full,
        "quick_test_count": total_quick,
        "full_rpt_rate": float(total_full / n_pack_steps),
        "queue_deferrals": total_deferred_by_queue,
        "mean_bay_utilization": float(np.mean(slot_utilizations)),
        "peak_bay_utilization": float(peak_queue_util),
        "total_bay_hours": float(total_bay_hours),
        "total_energy_kwh": float(total_energy_kwh),
        "mean_step_total_cost": float((total_test_cost + total_dec_loss) / n_pack_steps),
        "false_safe_rate": float(false_safe / n_pack_steps),
        "false_alarm_rate": float(false_alarm / n_pack_steps),
        "high_unavailability_slots": stockout_slots,
    }


def run_stage5_depot_experiments(project_root: str | Path = ".") -> pd.DataFrame:
    root = Path(project_root).resolve()
    data_dir = root / "data_v2"
    out_dir = root / "outputs_v2" / "a2_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use MIT (141 packs -> take 100 test after fitting on 41) & JU325 (180 packs -> take 100 test after fitting on 80)
    mit = load_mit_trajectories(data_dir, min_len=20, stride=15)
    ju = load_ju325_trajectories(data_dir, min_len=8)

    rows = []
    for fleet_name, trajs, split_k in [("MIT_Fleet", mit, 41), ("JU325_Fleet", ju, 80)]:
        train_sub, fleet_pool = trajs[:split_k], trajs[split_k:]
        est = build_all_estimators(h_crit=0.80, seed=42)["ec_ssm"].fit(train_sub)
        bpar = calibrate_policy_thresholds_on_train(train_sub, est, target_full_rate=0.25)

        for scen_name, scen in SCENARIOS.items():
            for pol in ("fixed_time", "uncertainty_threshold", "optimised_maintenance", "myopic_expected_voi", "risk_budgeted_dr_vio", "queue_aware_dr_vio"):
                r = simulate_swap_depot_fleet(fleet_pool, est, bpar, pol, scen, seed=42)
                r["fleet_source"] = fleet_name
                rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage5_swap_depot_simulation.csv", index=False)
    return df


if __name__ == "__main__":
    df_out = run_stage5_depot_experiments(Path(__file__).resolve().parents[2])
    print(df_out.groupby(["fleet_source", "scenario", "policy"])[["mean_step_total_cost", "total_bay_hours", "total_energy_kwh", "false_safe_rate", "queue_deferrals"]].mean().to_string())
