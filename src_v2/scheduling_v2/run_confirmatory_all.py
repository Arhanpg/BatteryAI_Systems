"""Confirmatory Experiment Programme Runner (Gates 1-7 + Pareto Frontiers + Debiased Audits + SIL)."""
from __future__ import annotations

import json
from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .estimators_v2 import build_estimators_v2
from .manifest_and_data import (
    CausalCellTrajectoryV2,
    build_xjtu_calce_trajectories_for_split,
    generate_authoritative_manifest,
    load_ju325_honest,
    load_mit_charge_quick,
    load_nasa_clean,
    load_raw_xjtu_or_calce_base_df,
)
from .risk_constrained_scheduler import FairBaselineParams, SequentialRiskConfig, replay_cell_v2
from .sil_controller_v2 import run_sil_benchmark_v2
from .measurement_validation import run_gate_b_measurement_validation
from .ju325_corrective_and_gate_d import (
    plot_ju325_and_gate_d_figure,
    run_gate_d_generalization_and_sensitivities,
    run_ju325_corrective_sweep,
    select_nested_config,
)
from ..scheduling.dr_vio import bayes_decision_risk


def _holm_bonferroni(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(float(p_vals[idx]) * (m - rank), 1.0)
        prev = max(prev, val)
        adj[idx] = prev
    return adj.tolist()


def _bootstrap_ci(arr: np.ndarray, n_boot: int = 3000, seed: int = 42) -> tuple[float, float, float]:
    vals = np.asarray(arr, dtype=float)
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boots = np.mean(vals[idx], axis=1)
    return float(np.mean(vals)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _calibrate_fair_baselines(
    train_trajs: list[CausalCellTrajectoryV2],
    est,
    h_crit: float,
    target_full_rate: float = 0.16,
) -> FairBaselineParams:
    sigs, risks = [], []
    steps_per_cell = []
    ah_per_cell = []
    for tr in train_trajs[:25]:
        steps_per_cell.append(max(len(tr.h_true) - 1, 1))
        ah_per_cell.append(max(float(tr.cum_ah_norm[-1]), 1.0))
        st = est.init_state(tr)
        for t in range(len(tr.h_true)):
            p = est.predict_before_action(st, tr, t)
            if t >= 1:
                sigs.append(p.sigma)
                risks.append(bayes_decision_risk(p.h_hat, p.sigma, h_crit, 12.0, 2.0))
            if t % 5 == 0:
                est.observe_diagnostic(st, tr, t, "full_rpt")

    med_T = float(np.median(steps_per_cell)) if steps_per_cell else 20.0
    fixed_step = max(int(round(1.0 / max(target_full_rate, 0.05))), 2)
    fixed_ah = max(float(np.median(ah_per_cell)) / max(target_full_rate * med_T, 1.0), 1.0)
    sig_thr = float(np.quantile(sigs, max(1.0 - target_full_rate, 0.10))) if sigs else 0.022
    risk_thr = float(np.quantile(risks, max(1.0 - target_full_rate, 0.10))) if risks else 0.25
    return FairBaselineParams(
        fixed_step_period=fixed_step,
        fixed_ah_period=fixed_ah,
        delta_q_threshold=0.03,
        sigma_threshold=sig_thr,
        optimised_risk_threshold=risk_thr,
        random_full_prob=target_full_rate,
        random_quick_prob=0.0,
    )


def _load_split_cohorts(data_dir: Path) -> dict[str, dict]:
    return {
        "JU325_JOULE_RPT": {"h_crit": 0.80, "trajs": load_ju325_honest(data_dir), "raw": None},
        "MIT_CHARGE_QUICK": {"h_crit": 0.80, "trajs": load_mit_charge_quick(data_dir), "raw": None},
        "NASA_PCOE": {"h_crit": 0.80, "trajs": load_nasa_clean(data_dir), "raw": None},
        "XJTU_NCM": {"h_crit": 0.85, "trajs": None, "raw": load_raw_xjtu_or_calce_base_df("XJTU", data_dir)},
        "CALCE_LCO": {"h_crit": 0.80, "trajs": None, "raw": load_raw_xjtu_or_calce_base_df("CALCE", data_dir)},
    }


def _iter_folds(cname: str, info: dict, n_splits: int = 5, seed: int = 42):
    rng = np.random.default_rng(seed)
    if info["trajs"] is not None:
        trajs = info["trajs"]
        perm = rng.permutation(len(trajs))
        for fid, f_idx in enumerate(np.array_split(perm, min(n_splits, len(trajs)))):
            te_set = set(int(i) for i in f_idx)
            yield fid, [trajs[i] for i in range(len(trajs)) if i not in te_set], [trajs[i] for i in range(len(trajs)) if i in te_set]
    else:
        src = "XJTU" if cname == "XJTU_NCM" else "CALCE"
        all_trajs = build_xjtu_calce_trajectories_for_split(info["raw"], src, train_cell_ids=None)
        cids = [tr.physical_cell_id for tr in all_trajs]
        perm = rng.permutation(len(cids))
        for fid, f_idx in enumerate(np.array_split(perm, min(n_splits, len(cids)))):
            te_ids = set(cids[int(i)] for i in f_idx)
            tr_ids = set(cids) - te_ids
            fold_trajs = build_xjtu_calce_trajectories_for_split(info["raw"], src, train_cell_ids=tr_ids)
            yield fid, [tr for tr in fold_trajs if tr.physical_cell_id in tr_ids], [tr for tr in fold_trajs if tr.physical_cell_id in te_ids]


def run_confirmatory_suite(project_root: str | Path = ".") -> dict:
    root = Path(project_root).resolve()
    data_dir = root / "data_v2"
    m_dir = root / "outputs_v2" / "a2_confirmatory_metrics"
    f_dir = root / "outputs_v2" / "a2_confirmatory_figures"
    m_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)

    manifest = generate_authoritative_manifest(root)
    cohorts = _load_split_cohorts(data_dir)
    run_gate_b_measurement_validation(root)

    q_audit_rows = []
    s2_cell_rows = []
    nested_rows = []

    for cname, info in cohorts.items():
        h_crit = float(info["h_crit"])
        allow_res = cname == "JU325_JOULE_RPT"
        print(f"[Confirmatory Gate 1-5] Cohort {cname} (h_crit={h_crit})", flush=True)

        fold_quick_stats = []
        fold_conf_stats = []
        for fid, tr_sub, te_sub in _iter_folds(cname, info, n_splits=5, seed=42):
            if len(tr_sub) < 3 or not te_sub:
                continue
            ests = build_estimators_v2(h_crit=h_crit, seed=42 + fid)
            for ename, est in ests.items():
                est.fit(tr_sub)
                if ename == "ec_ssm":
                    fold_quick_stats.append(est.quick_model.oof_metrics_)
                if ename == "gbdt_oof_conformal":
                    fold_conf_stats.append((est.conformal_n_cal_cells_, est.oof_conformal_q_mult_, est.small_cohort_warning_))

                cfg, nest_meta = select_nested_config(
                    tr_sub,
                    ename,
                    h_crit=h_crit,
                    allow_res_check=allow_res,
                    primary_fs_budget=0.015,
                    seed=42 + fid,
                )
                nested_rows.append({"cohort": cname, "fold": fid, "estimator": ename, **nest_meta})

                base_p = _calibrate_fair_baselines(tr_sub, est, h_crit, target_full_rate=0.16)
                mkr_res = [replay_cell_v2(tr, est, "mkr_rcs", cfg, base_p, param_tag=cfg.risk_epsilon, seed=42 + fid) for tr in te_sub]
                mean_full = float(np.mean([r.full_rpt_rate for r in mkr_res]))
                mean_quick = float(np.mean([r.quick_test_rate for r in mkr_res]))

                matched_p = FairBaselineParams(**{**base_p.__dict__, "random_full_prob": mean_full, "random_quick_prob": mean_quick})
                other_pols = [
                    ("fixed_time", base_p),
                    ("fixed_ah_throughput", base_p),
                    ("capacity_change_trigger", base_p),
                    ("uncertainty_threshold", base_p),
                    ("optimised_maintenance", base_p),
                    ("myopic_1step_voi", base_p),
                    ("mkr_rcs_queue", base_p),
                ]

                for r in mkr_res:
                    s2_cell_rows.append(r.__dict__)
                for pol, pp in other_pols:
                    use_q = pol == "mkr_rcs_queue"
                    for tr in te_sub:
                        r = replay_cell_v2(tr, est, pol, cfg, pp, param_tag=cfg.risk_epsilon, seed=42 + fid, include_queue_cost=use_q)
                        s2_cell_rows.append(r.__dict__)

                # Gate C: 20-seed matched-budget random evaluation aggregated per cell
                for tr in te_sub:
                    r_seeds = [
                        replay_cell_v2(tr, est, "random_matched_budget", cfg, matched_p, param_tag=cfg.risk_epsilon, seed=42 + fid * 100 + rs_i)
                        for rs_i in range(20)
                    ]
                    r0 = r_seeds[0]
                    s2_cell_rows.append(
                        {
                            **r0.__dict__,
                            "n_full_rpt": int(round(float(np.mean([x.n_full_rpt for x in r_seeds])))),
                            "n_quick_test": int(round(float(np.mean([x.n_quick_test for x in r_seeds])))),
                            "n_res_check": int(round(float(np.mean([x.n_res_check for x in r_seeds])))),
                            "n_defer": int(round(float(np.mean([x.n_defer for x in r_seeds])))),
                            "full_rpt_rate": float(np.mean([x.full_rpt_rate for x in r_seeds])),
                            "quick_test_rate": float(np.mean([x.quick_test_rate for x in r_seeds])),
                            "res_check_rate": float(np.mean([x.res_check_rate for x in r_seeds])),
                            "mean_step_test_cost": float(np.mean([x.mean_step_test_cost for x in r_seeds])),
                            "mean_step_decision_loss": float(np.mean([x.mean_step_decision_loss for x in r_seeds])),
                            "mean_step_combined_cost": float(np.mean([x.mean_step_combined_cost for x in r_seeds])),
                            "false_safe_rate": float(np.mean([x.false_safe_rate for x in r_seeds])),
                            "false_alarm_rate": float(np.mean([x.false_alarm_rate for x in r_seeds])),
                            "bay_hours_per_cell": float(np.mean([x.bay_hours_per_cell for x in r_seeds])),
                            "mae_soh": float(np.mean([x.mae_soh for x in r_seeds])),
                            "cov95_calibrated": float(np.mean([x.cov95_calibrated for x in r_seeds])),
                            "ipw_debiased_cov95": float(np.nanmean([x.ipw_debiased_cov95 for x in r_seeds])),
                        }
                    )

        if fold_quick_stats:
            enabled = bool(fold_quick_stats[0].get("enabled", 0.0) > 0.5)
            q_audit_rows.append(
                {
                    "cohort": cname,
                    "has_independent_quick_test": enabled,
                    "oof_quick_rmse": float(np.nanmean([x.get("oof_rmse", np.nan) for x in fold_quick_stats])) if enabled else float("nan"),
                    "oof_quick_bias": float(np.nanmean([x.get("oof_bias", np.nan) for x in fold_quick_stats])) if enabled else float("nan"),
                    "oof_quick_base_sigma": float(np.nanmean([x.get("base_sigma", np.nan) for x in fold_quick_stats])) if enabled else float("nan"),
                    "heteroscedastic_resid_corr": float(np.nanmean([x.get("heteroscedastic_corr", np.nan) for x in fold_quick_stats])) if enabled else float("nan"),
                    "gbdt_conformal_cal_cells_per_fold": float(np.mean([x[0] for x in fold_conf_stats])) if fold_conf_stats else np.nan,
                    "gbdt_oof_q_mult_mean": float(np.mean([x[1] for x in fold_conf_stats])) if fold_conf_stats else np.nan,
                    "small_cohort_warning": bool(any(x[2] for x in fold_conf_stats)),
                }
            )

    pd.DataFrame(q_audit_rows).to_csv(m_dir / "confirmatory_gate1_2_quick_and_conformal_audit.csv", index=False)
    pd.DataFrame(nested_rows).to_csv(m_dir / "confirmatory_gate_c_nested_selection.csv", index=False)

    s2_cells = pd.DataFrame(s2_cell_rows)
    s2_cells.to_csv(m_dir / "confirmatory_stage2_per_cell.csv", index=False)

    sum_rows = []
    for (cname, ename, pol), g in s2_cells.groupby(["cohort", "estimator", "policy"], sort=False):
        cm, clo, chi = _bootstrap_ci(g["mean_step_combined_cost"].to_numpy())
        fm, flo, fhi = _bootstrap_ci(g["false_safe_rate"].to_numpy())
        sum_rows.append(
            {
                "cohort": cname,
                "estimator": ename,
                "policy": pol,
                "n_cells": int(len(g)),
                "full_rpt_rate": float(g["full_rpt_rate"].mean()),
                "quick_test_rate": float(g["quick_test_rate"].mean()),
                "res_check_rate": float(g["res_check_rate"].mean()),
                "mean_step_combined_cost": cm,
                "cost_ci_lo": clo,
                "cost_ci_hi": chi,
                "mean_step_test_cost": float(g["mean_step_test_cost"].mean()),
                "mean_step_decision_loss": float(g["mean_step_decision_loss"].mean()),
                "false_safe_rate": fm,
                "false_safe_ci_lo": flo,
                "false_safe_ci_hi": fhi,
                "false_alarm_rate": float(g["false_alarm_rate"].mean()),
                "mae_soh": float(g["mae_soh"].mean()),
                "cov95_calibrated": float(g["cov95_calibrated"].mean()),
                "ipw_debiased_cov95": float(g["ipw_debiased_cov95"].mean()),
            }
        )
    s2_sum = pd.DataFrame(sum_rows)
    s2_sum.to_csv(m_dir / "confirmatory_stage2_summary.csv", index=False)

    sig_rows = []
    for (cname, ename), g in s2_cells.groupby(["cohort", "estimator"], sort=False):
        piv_c = g.pivot(index="physical_cell_id", columns="policy", values="mean_step_combined_cost").dropna()
        piv_r = g.pivot(index="physical_cell_id", columns="policy", values="full_rpt_rate").dropna()
        piv_fs = g.pivot(index="physical_cell_id", columns="policy", values="false_safe_rate").dropna()
        if "mkr_rcs" not in piv_c.columns:
            continue
        p_raw, tmp = [], []
        rc, rr, rfs = piv_c["mkr_rcs"].to_numpy(), piv_r["mkr_rcs"].to_numpy(), piv_fs["mkr_rcs"].to_numpy()
        for comp in [c for c in piv_c.columns if c not in ("mkr_rcs", "mkr_rcs_queue")]:
            bc, br, bfs = piv_c[comp].to_numpy(), piv_r[comp].to_numpy(), piv_fs[comp].to_numpy()
            try:
                _, pw = wilcoxon(rc, bc, zero_method="zsplit")
            except Exception:
                pw = 1.0
            p_raw.append(float(pw))
            tmp.append(
                {
                    "cohort": cname,
                    "estimator": ename,
                    "comparator": comp,
                    "n_cells": int(len(rc)),
                    "mkr_rcs_cost": float(np.mean(rc)),
                    "comp_cost": float(np.mean(bc)),
                    "cost_reduction_pct": float(100.0 * (np.mean(bc) - np.mean(rc)) / max(np.mean(bc), 1e-8)),
                    "mkr_rcs_rpt_rate": float(np.mean(rr)),
                    "comp_rpt_rate": float(np.mean(br)),
                    "rpt_reduction_pct": float(100.0 * (np.mean(br) - np.mean(rr)) / max(np.mean(br), 1e-8)),
                    "mkr_rcs_fs_rate": float(np.mean(rfs)),
                    "comp_fs_rate": float(np.mean(bfs)),
                    "win_rate_cost": float(np.mean(rc < bc)),
                    "p_wilcoxon_cost": float(pw),
                }
            )
        for rw, ph in zip(tmp, _holm_bonferroni(p_raw)):
            rw["p_holm_cost"] = ph
            sig_rows.append(rw)
    pd.DataFrame(sig_rows).to_csv(m_dir / "confirmatory_stage2_paired_stats.csv", index=False)

    # Gate 5 Complete Pareto Frontier Curves
    pareto_rows = []
    for cname in ("JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "XJTU_NCM"):
        info = cohorts[cname]
        h_crit = float(info["h_crit"])
        print(f"[Confirmatory Gate 5 Pareto] {cname}", flush=True)
        for fid, tr_sub, te_sub in _iter_folds(cname, info, n_splits=5, seed=42):
            if fid > 1:
                continue
            for ename in ("ec_ssm", "matern_gpr", "gbdt_oof_conformal"):
                est = build_estimators_v2(h_crit=h_crit, seed=42)[ename].fit(tr_sub)
                base_p = _calibrate_fair_baselines(tr_sub, est, h_crit, target_full_rate=0.16)

                for eps in (0.005, 0.01, 0.02, 0.04, 0.08, 0.16):
                    cfg_e = SequentialRiskConfig(
                        h_crit=h_crit,
                        horizon_H=3,
                        risk_epsilon=eps,
                        allow_res_check=(cname == "JU325_JOULE_RPT"),
                    )
                    res_e = [replay_cell_v2(tr, est, "mkr_rcs", cfg_e, base_p, param_tag=eps, seed=42) for tr in te_sub]
                    pareto_rows.append(
                        {
                            "cohort": cname,
                            "fold": fid,
                            "estimator": ename,
                            "policy": "mkr_rcs",
                            "param": eps,
                            "full_rpt_rate": float(np.mean([r.full_rpt_rate for r in res_e])),
                            "quick_test_rate": float(np.mean([r.quick_test_rate for r in res_e])),
                            "mean_step_test_cost": float(np.mean([r.mean_step_test_cost for r in res_e])),
                            "mean_step_combined_cost": float(np.mean([r.mean_step_combined_cost for r in res_e])),
                            "false_safe_rate": float(np.mean([r.false_safe_rate for r in res_e])),
                        }
                    )

                for k_step in (2, 3, 5, 8, 12):
                    pp = FairBaselineParams(**{**base_p.__dict__, "fixed_step_period": k_step})
                    cfg_b = SequentialRiskConfig(h_crit=h_crit)
                    res_f = [replay_cell_v2(tr, est, "fixed_time", cfg_b, pp, param_tag=float(k_step), seed=42) for tr in te_sub]
                    pareto_rows.append(
                        {
                            "cohort": cname,
                            "fold": fid,
                            "estimator": ename,
                            "policy": "fixed_time",
                            "param": float(k_step),
                            "full_rpt_rate": float(np.mean([r.full_rpt_rate for r in res_f])),
                            "quick_test_rate": 0.0,
                            "mean_step_test_cost": float(np.mean([r.mean_step_test_cost for r in res_f])),
                            "mean_step_combined_cost": float(np.mean([r.mean_step_combined_cost for r in res_f])),
                            "false_safe_rate": float(np.mean([r.false_safe_rate for r in res_f])),
                        }
                    )

                for r_prob in (0.05, 0.10, 0.18, 0.28, 0.45):
                    pp = FairBaselineParams(**{**base_p.__dict__, "random_full_prob": r_prob, "random_quick_prob": 0.0})
                    cfg_b = SequentialRiskConfig(h_crit=h_crit)
                    res_r = [replay_cell_v2(tr, est, "random_matched_budget", cfg_b, pp, param_tag=r_prob, seed=42) for tr in te_sub]
                    pareto_rows.append(
                        {
                            "cohort": cname,
                            "fold": fid,
                            "estimator": ename,
                            "policy": "random_sweep",
                            "param": r_prob,
                            "full_rpt_rate": float(np.mean([r.full_rpt_rate for r in res_r])),
                            "quick_test_rate": 0.0,
                            "mean_step_test_cost": float(np.mean([r.mean_step_test_cost for r in res_r])),
                            "mean_step_combined_cost": float(np.mean([r.mean_step_combined_cost for r in res_r])),
                            "false_safe_rate": float(np.mean([r.false_safe_rate for r in res_r])),
                        }
                    )

                for sig_m in (0.5, 0.8, 1.1, 1.5, 2.0):
                    pp = FairBaselineParams(**{**base_p.__dict__, "sigma_threshold": base_p.sigma_threshold * sig_m})
                    cfg_b = SequentialRiskConfig(h_crit=h_crit)
                    res_u = [replay_cell_v2(tr, est, "uncertainty_threshold", cfg_b, pp, param_tag=sig_m, seed=42) for tr in te_sub]
                    pareto_rows.append(
                        {
                            "cohort": cname,
                            "fold": fid,
                            "estimator": ename,
                            "policy": "uncertainty_threshold",
                            "param": sig_m,
                            "full_rpt_rate": float(np.mean([r.full_rpt_rate for r in res_u])),
                            "quick_test_rate": 0.0,
                            "mean_step_test_cost": float(np.mean([r.mean_step_test_cost for r in res_u])),
                            "mean_step_combined_cost": float(np.mean([r.mean_step_combined_cost for r in res_u])),
                            "false_safe_rate": float(np.mean([r.false_safe_rate for r in res_u])),
                        }
                    )

    par_df = pd.DataFrame(pareto_rows).groupby(["cohort", "estimator", "policy", "param"], as_index=False).mean()
    par_df.to_csv(m_dir / "confirmatory_stage3_pareto_frontiers.csv", index=False)

    # Gate 4 Selection-Bias Audit
    sel_rows = []
    for cname in ("JU325_JOULE_RPT", "MIT_CHARGE_QUICK"):
        info = cohorts[cname]
        h_crit = float(info["h_crit"])
        trajs = info["trajs"]
        tr_sub, te_sub = trajs[: int(0.65 * len(trajs))], trajs[int(0.65 * len(trajs)) :]
        est = build_estimators_v2(h_crit=h_crit, seed=42)["ec_ssm"].fit(tr_sub)
        bp = _calibrate_fair_baselines(tr_sub, est, h_crit)
        allow_r = cname == "JU325_JOULE_RPT"
        variants = [
            ("mkr_rcs_ipw_audit_5pct", "mkr_rcs", SequentialRiskConfig(h_crit=h_crit, horizon_H=3, risk_epsilon=0.02, p_audit_quota=0.05, allow_res_check=allow_r), bp),
            ("mkr_rcs_triggered_only_no_audit", "mkr_rcs", SequentialRiskConfig(h_crit=h_crit, horizon_H=3, risk_epsilon=0.02, p_audit_quota=0.0, allow_res_check=allow_r), FairBaselineParams(**{**bp.__dict__, "use_audit_quota": False, "use_ipw_aci": False})),
            ("mkr_rcs_unweighted_aci_with_audit", "mkr_rcs", SequentialRiskConfig(h_crit=h_crit, horizon_H=3, risk_epsilon=0.02, p_audit_quota=0.05, allow_res_check=allow_r), FairBaselineParams(**{**bp.__dict__, "use_ipw_aci": False})),
            ("mkr_rcs_no_blind_guard", "mkr_rcs", SequentialRiskConfig(h_crit=h_crit, horizon_H=3, risk_epsilon=0.02, use_physical_blind_guard=False, max_blind_steps_base=9999.0, p_audit_quota=0.05, allow_res_check=allow_r), bp),
            ("myopic_1step_voi", "myopic_1step_voi", SequentialRiskConfig(h_crit=h_crit), bp),
        ]
        for vname, pol, vc, vp in variants:
            res_l = [replay_cell_v2(tr, est, pol, vc, vp, seed=42) for tr in te_sub]
            sel_rows.append(
                {
                    "cohort": cname,
                    "variant": vname,
                    "n_cells": len(res_l),
                    "full_rpt_rate": float(np.mean([r.full_rpt_rate for r in res_l])),
                    "quick_test_rate": float(np.mean([r.quick_test_rate for r in res_l])),
                    "mean_step_combined_cost": float(np.mean([r.mean_step_combined_cost for r in res_l])),
                    "false_safe_rate": float(np.mean([r.false_safe_rate for r in res_l])),
                    "cov95_calibrated": float(np.mean([r.cov95_calibrated for r in res_l])),
                    "ipw_debiased_cov95": float(np.mean([r.ipw_debiased_cov95 for r in res_l])),
                }
            )
    pd.DataFrame(sel_rows).to_csv(m_dir / "confirmatory_gate4_selection_bias_audit.csv", index=False)

    # Gate E/F SIL Controller Timing & Missing-IR Benchmark
    mit_trajs = cohorts["MIT_CHARGE_QUICK"]["trajs"]
    est_sil = build_estimators_v2(h_crit=0.80, seed=42)["ec_ssm"].fit(mit_trajs[:45])
    sil_res = run_sil_benchmark_v2(est_sil, mit_trajs[45:85], m_dir / "confirmatory_sil_benchmark.json")

    # Section 7 JU325 Corrective Sweep & Gate D Generalization/Sensitivities
    ju_df = run_ju325_corrective_sweep(cohorts["JU325_JOULE_RPT"]["trajs"], m_dir / "ju325_corrective_sweep.csv", seed=42)
    gen_df, _ = run_gate_d_generalization_and_sensitivities(cohorts, m_dir, seed=42)

    _plot_confirmatory_figures(s2_sum, par_df, pd.DataFrame(sel_rows), f_dir)
    plot_ju325_and_gate_d_figure(ju_df, gen_df, f_dir / "confirmatory_fig4_ju325_corrective_and_gate_d.png")
    return {"manifest": manifest, "sil": sil_res}


def _plot_confirmatory_figures(s2_sum: pd.DataFrame, par_df: pd.DataFrame, sel_df: pd.DataFrame, f_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=240)
    for ax, cname in zip(axes, ("JU325_JOULE_RPT", "MIT_CHARGE_QUICK", "XJTU_NCM")):
        sub = par_df[(par_df["cohort"] == cname) & (par_df["estimator"] == "ec_ssm")]
        for pol, lbl, mk in [
            ("mkr_rcs", "MK-RCS (DR-VIO v2)", "o-"),
            ("fixed_time", "Fixed Time Sweep", "s--"),
            ("uncertainty_threshold", "Uncertainty Sweep", "^:"),
            ("random_sweep", "Matched Random Sweep", "x-."),
        ]:
            p_sub = sub[sub["policy"] == pol].sort_values("mean_step_test_cost")
            ax.plot(p_sub["mean_step_test_cost"], p_sub["false_safe_rate"] * 100.0, mk, label=lbl, linewidth=1.8, markersize=5)
        ax.set_xlabel("Mean Step Diagnostic Test Cost")
        ax.set_ylabel("Realized False-Safe Miss Rate (%)")
        ax.set_title(f"{cname.split('_')[0]} Pareto Frontier (ec_ssm)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(f_dir / "confirmatory_fig1_pareto_frontiers.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.0), dpi=240)
    for ax, ename in zip(axes, ("ec_ssm", "gbdt_oof_conformal")):
        sub = s2_sum[s2_sum["estimator"] == ename]
        piv = sub.pivot(index="cohort", columns="policy", values="mean_step_combined_cost")
        cols = [c for c in ("mkr_rcs", "fixed_time", "fixed_ah_throughput", "capacity_change_trigger", "uncertainty_threshold", "optimised_maintenance", "myopic_1step_voi", "random_matched_budget") if c in piv.columns]
        piv[cols].plot(kind="bar", ax=ax, width=0.8)
        ax.set_ylabel("Mean Step Combined Risk+Test Cost")
        ax.set_title(f"Confirmatory Stage 2 ({ename})")
        ax.tick_params(axis="x", rotation=18, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    fig.savefig(f_dir / "confirmatory_fig2_fair_baselines_and_matched_random.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=240)
    piv_c = sel_df.pivot(index="variant", columns="cohort", values="mean_step_combined_cost")
    piv_fs = sel_df.pivot(index="variant", columns="cohort", values="false_safe_rate") * 100.0
    piv_c.plot(kind="barh", ax=axes[0])
    axes[0].set_xlabel("Mean Step Combined Cost")
    axes[0].set_title("Gate 4: Selection-Bias & Knee-Guard Cost")
    axes[0].grid(axis="x", alpha=0.3)

    piv_fs.plot(kind="barh", ax=axes[1])
    axes[1].set_xlabel("False-Safe Miss Rate (%)")
    axes[1].set_title("Gate 4: False-Safe Risk Under Ablations")
    axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(f_dir / "confirmatory_fig3_selection_bias_and_knee_guard.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.perf_counter()
    res = run_confirmatory_suite(Path(__file__).resolve().parents[2])
    print(f"Finished confirmatory suite in {time.perf_counter() - t0:.1f}s")
    print(json.dumps(res["sil"], indent=2))
