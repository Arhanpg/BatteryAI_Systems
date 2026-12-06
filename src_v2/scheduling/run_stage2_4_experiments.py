"""Stages 2, 3, & 4 runner: paired 8-policy replay, ablations/negative controls, & distribution shifts."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .cohort_adapter import (
    CellTrajectory,
    load_event_segment_trajectories,
    load_ju325_trajectories,
    load_mit_trajectories,
    load_nasa_trajectories,
)
from .dr_vio import DiagnosticCostConfig
from .estimators import BaseCausalSOHEstimator, build_all_estimators
from .policies import (
    ALL_EIGHT_POLICIES,
    CellReplayResult,
    PolicyParams,
    calibrate_policy_thresholds_on_train,
    replay_cell_policy,
)


def _bootstrap_mean_ci(arr: np.ndarray, n_boot: int = 4000, seed: int = 42) -> tuple[float, float, float]:
    vals = np.asarray(arr, dtype=float)
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boots = np.mean(vals[idx], axis=1)
    return float(np.mean(vals)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _holm_bonferroni(p_vals: Sequence[float]) -> list[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=float)
    prev_max = 0.0
    for rank, idx in enumerate(order):
        val = min(float(p_vals[idx]) * (m - rank), 1.0)
        prev_max = max(prev_max, val)
        adj[idx] = prev_max
    return adj.tolist()


def run_stage2_replay(
    cohorts: dict[str, list[CellTrajectory]],
    cfg: DiagnosticCostConfig,
    out_dir: Path,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run paired 8-policy x 4-estimator CV replay on every cohort separately."""
    all_rows: list[dict] = []

    for cname, trajs in cohorts.items():
        n = len(trajs)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        folds = np.array_split(perm, min(n_splits, max(n, 1)))
        print(f"[Stage 2] {cname}: N={n} independent cells")

        for fold_id, f_idx in enumerate(folds):
            test_set = set(int(i) for i in f_idx)
            train_sub = [trajs[i] for i in range(n) if i not in test_set]
            test_sub = [trajs[i] for i in range(n) if i in test_set]
            if len(train_sub) < 3 or not test_sub:
                continue

            ests = build_all_estimators(h_crit=cfg.h_crit, seed=seed + fold_id)
            for ename, est in ests.items():
                est.fit(train_sub)
                base_params = calibrate_policy_thresholds_on_train(train_sub, est, target_full_rate=0.25)

                for pol in ALL_EIGHT_POLICIES:
                    for tr in test_sub:
                        res = replay_cell_policy(tr, est, pol, base_params, cfg, seed=seed + fold_id)
                        all_rows.append(
                            {
                                "cohort": res.cohort,
                                "fold": fold_id,
                                "physical_cell_id": res.physical_cell_id,
                                "estimator": res.estimator,
                                "policy": res.policy,
                                "n_opportunities": res.n_opportunities,
                                "n_full_rpt": res.n_full_rpt,
                                "n_quick_test": res.n_quick_test,
                                "n_defer": res.n_defer,
                                "full_rpt_rate": res.full_rpt_rate,
                                "quick_test_rate": res.quick_test_rate,
                                "total_test_cost": res.total_test_cost,
                                "total_decision_loss": res.total_decision_loss,
                                "total_combined_cost": res.total_combined_cost,
                                "mean_step_combined_cost": res.mean_step_combined_cost,
                                "false_safe_events": res.false_safe_events,
                                "false_alarm_events": res.false_alarm_events,
                                "correct_eol_events": res.correct_eol_events,
                                "mae_soh": res.mae_soh,
                                "cov95_calibrated": res.cov95_calibrated,
                                "n_audit_triggered": res.n_audit_triggered,
                                "bay_hours_used": res.bay_hours_used,
                            }
                        )

    cell_df = pd.DataFrame(all_rows)
    cell_df.to_csv(out_dir / "stage2_per_cell_replay.csv", index=False)

    # Cohort x Estimator x Policy aggregate table with cell-level bootstrap CIs
    sum_rows = []
    for (cname, ename, pol), g in cell_df.groupby(["cohort", "estimator", "policy"], sort=False):
        c_mean, c_lo, c_hi = _bootstrap_mean_ci(g["mean_step_combined_cost"].to_numpy(), seed=seed)
        r_mean, r_lo, r_hi = _bootstrap_mean_ci(g["full_rpt_rate"].to_numpy(), seed=seed)
        sum_rows.append(
            {
                "cohort": cname,
                "estimator": ename,
                "policy": pol,
                "n_cells": int(len(g)),
                "full_rpt_rate": r_mean,
                "full_rpt_rate_ci_lo": r_lo,
                "full_rpt_rate_ci_hi": r_hi,
                "quick_test_rate": float(g["quick_test_rate"].mean()),
                "mean_step_combined_cost": c_mean,
                "cost_ci_lo": c_lo,
                "cost_ci_hi": c_hi,
                "mean_step_test_cost": float((g["total_test_cost"] / g["n_opportunities"]).mean()),
                "mean_step_decision_loss": float((g["total_decision_loss"] / g["n_opportunities"]).mean()),
                "false_safe_rate": float((g["false_safe_events"] / g["n_opportunities"]).mean()),
                "false_alarm_rate": float((g["false_alarm_events"] / g["n_opportunities"]).mean()),
                "mae_soh": float(g["mae_soh"].mean()),
                "cov95_calibrated": float(g["cov95_calibrated"].mean()),
                "mean_bay_hours_per_cell": float(g["bay_hours_used"].mean()),
            }
        )
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(out_dir / "stage2_policy_summary.csv", index=False)

    # Paired Wilcoxon vs risk_budgeted_dr_vio inside each Cohort x Estimator
    comp_rows = []
    for (cname, ename), g in cell_df.groupby(["cohort", "estimator"], sort=False):
        piv_cost = g.pivot(index="physical_cell_id", columns="policy", values="mean_step_combined_cost").dropna()
        piv_rpt = g.pivot(index="physical_cell_id", columns="policy", values="full_rpt_rate").dropna()
        if "risk_budgeted_dr_vio" not in piv_cost.columns:
            continue
        p_raw_list = []
        tmp_rows = []
        ref_cost = piv_cost["risk_budgeted_dr_vio"].to_numpy()
        ref_rpt = piv_rpt["risk_budgeted_dr_vio"].to_numpy()
        for base_pol in [p for p in ALL_EIGHT_POLICIES if p != "risk_budgeted_dr_vio"]:
            if base_pol not in piv_cost.columns:
                continue
            b_cost = piv_cost[base_pol].to_numpy()
            b_rpt = piv_rpt[base_pol].to_numpy()
            cost_red_pct = float(100.0 * (np.mean(b_cost) - np.mean(ref_cost)) / max(np.mean(b_cost), 1e-8))
            rpt_red_pct = float(100.0 * (np.mean(b_rpt) - np.mean(ref_rpt)) / max(np.mean(b_rpt), 1e-8))
            try:
                _, p_w = wilcoxon(ref_cost, b_cost, zero_method="zsplit")
            except Exception:
                p_w = 1.0
            p_raw_list.append(float(p_w))
            tmp_rows.append(
                {
                    "cohort": cname,
                    "estimator": ename,
                    "comparator": base_pol,
                    "n_cells": int(len(ref_cost)),
                    "dr_vio_cost": float(np.mean(ref_cost)),
                    "comp_cost": float(np.mean(b_cost)),
                    "cost_reduction_pct": cost_red_pct,
                    "dr_vio_rpt_rate": float(np.mean(ref_rpt)),
                    "comp_rpt_rate": float(np.mean(b_rpt)),
                    "rpt_reduction_pct": rpt_red_pct,
                    "win_rate_cost": float(np.mean(ref_cost < b_cost)),
                    "p_wilcoxon_cost": float(p_w),
                }
            )
        p_holm = _holm_bonferroni(p_raw_list)
        for rw, ph in zip(tmp_rows, p_holm):
            rw["p_holm_cost"] = ph
            comp_rows.append(rw)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "stage2_paired_significance.csv", index=False)
    return cell_df, sum_df, comp_df


class _PersistenceConstantSigma(BaseCausalSOHEstimator):
    """Negative control estimator: flat persistence + constant fixed uncertainty."""

    name = "persistence_const_sigma"

    def fit(self, train_trajs: Sequence[CellTrajectory]) -> _PersistenceConstantSigma:
        self.quick_model.fit(train_trajs, self.exp_params)
        return self

    def init_state(self, traj: CellTrajectory) -> dict:
        return {"h_last": float(traj.h_true[0])}

    def predict_before_action(self, state: dict, traj: CellTrajectory, t: int):
        from .estimators import CausalBeliefPrediction, _normal_cdf

        mu = state["h_last"]
        sig = 0.015
        return CausalBeliefPrediction(mu, sig, mu - 1.96 * sig, mu + 1.96 * sig, float(_normal_cdf((self.h_crit - mu) / sig)))

    def observe_diagnostic(self, state: dict, traj: CellTrajectory, t: int, action: str) -> None:
        if action == "full_rpt":
            state["h_last"] = float(traj.h_true[t])
        elif action == "quick_test":
            z, _ = self.quick_model.observe_quick(traj, t, float(traj.cum_ah_norm[t]))
            state["h_last"] = 0.5 * state["h_last"] + 0.5 * z


def run_stage3_ablations_and_controls(
    cohorts: dict[str, list[CellTrajectory]],
    cfg: DiagnosticCostConfig,
    out_dir: Path,
    seed: int = 42,
) -> pd.DataFrame:
    """Stage 3: Systematic ablation matrix + negative controls (using Corrected EC-SSM & GBDT)."""
    rows = []
    target_cohorts = {k: v for k, v in cohorts.items() if k in ("MIT_CLEANED_445MB", "JU325_JOULE_RPT", "XJTU_NCM")}
    for cname, trajs in target_cohorts.items():
        n = len(trajs)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        cut = int(0.70 * n)
        train_sub = [trajs[i] for i in perm[:cut]]
        test_sub = [trajs[i] for i in perm[cut:]]

        est = build_all_estimators(h_crit=cfg.h_crit, seed=seed)["ec_ssm"].fit(train_sub)
        base_p = calibrate_policy_thresholds_on_train(train_sub, est, target_full_rate=0.25)

        variants = [
            ("full_dr_vio", est, "risk_budgeted_dr_vio", base_p, cfg, test_sub),
            ("queue_aware_dr_vio", est, "queue_aware_dr_vio", base_p, cfg, test_sub),
            ("ablation_no_quick_test", est, "risk_budgeted_dr_vio", PolicyParams(**{**base_p.__dict__, "allow_quick_test": False}), cfg, test_sub),
            ("ablation_sigma_threshold_only", est, "uncertainty_threshold", base_p, cfg, test_sub),
            ("ablation_no_aci", est, "risk_budgeted_dr_vio", PolicyParams(**{**base_p.__dict__, "use_aci": False}), cfg, test_sub),
            ("ablation_no_audit_quota", est, "risk_budgeted_dr_vio", PolicyParams(**{**base_p.__dict__, "use_audit_quota": False}), cfg, test_sub),
            ("ablation_symmetric_cost", est, "risk_budgeted_dr_vio", base_p, DiagnosticCostConfig(**{**cfg.__dict__, "c_fs": 2.0, "c_fa": 2.0}), test_sub),
            (
                "negctrl_shuffled_outcomes",
                est,
                "risk_budgeted_dr_vio",
                base_p,
                cfg,
                [
                    CellTrajectory(**{**tr.__dict__, "h_true": rng.permutation(tr.h_true)})
                    for tr in test_sub
                ],
            ),
            (
                "negctrl_reversed_chronology",
                est,
                "risk_budgeted_dr_vio",
                base_p,
                cfg,
                [
                    CellTrajectory(**{**tr.__dict__, "h_true": tr.h_true[::-1].copy()})
                    for tr in test_sub
                ],
            ),
            (
                "negctrl_persistence_const_sigma",
                _PersistenceConstantSigma(h_crit=cfg.h_crit, seed=seed).fit(train_sub),
                "risk_budgeted_dr_vio",
                base_p,
                cfg,
                test_sub,
            ),
        ]

        # Ablation: no Exposure D (zero temperature/DoD weighting -> naive step counter)
        no_d_trajs = [
            CellTrajectory(**{**tr.__dict__, "temp_c": np.full_like(tr.temp_c, 25.0), "dod_step": np.ones_like(tr.dod_step)})
            for tr in train_sub
        ]
        est_no_d = build_all_estimators(h_crit=cfg.h_crit, seed=seed)["ec_ssm"].fit(no_d_trajs)
        variants.append(("ablation_no_exposure_d", est_no_d, "risk_budgeted_dr_vio", base_p, cfg, test_sub))

        for vname, vest, vpol, vpar, vcfg, vtest in variants:
            res_l = [replay_cell_policy(tr, vest, vpol, vpar, vcfg, seed=seed) for tr in vtest]
            rows.append(
                {
                    "cohort": cname,
                    "variant": vname,
                    "n_cells": len(res_l),
                    "full_rpt_rate": float(np.mean([r.full_rpt_rate for r in res_l])),
                    "quick_test_rate": float(np.mean([r.quick_test_rate for r in res_l])),
                    "mean_step_combined_cost": float(np.mean([r.mean_step_combined_cost for r in res_l])),
                    "false_safe_rate": float(np.mean([r.false_safe_events / r.n_opportunities for r in res_l])),
                    "mae_soh": float(np.mean([r.mae_soh for r in res_l])),
                    "cov95_calibrated": float(np.mean([r.cov95_calibrated for r in res_l])),
                    "n_audit_per_cell": float(np.mean([r.n_audit_triggered for r in res_l])),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage3_ablations_and_controls.csv", index=False)
    return df


def run_stage4_distribution_shifts(
    cohorts: dict[str, list[CellTrajectory]],
    cfg: DiagnosticCostConfig,
    out_dir: Path,
    seed: int = 42,
) -> pd.DataFrame:
    """Stage 4: Real cross-chemistry, thermal (NASA 4C/43C), protocol (XJTU), & sensor bias/dropout shifts."""
    mit = cohorts["MIT_CLEANED_445MB"]
    xjtu = cohorts["XJTU_NCM"]
    nasa = cohorts["NASA_PCOE"]

    shifts: list[tuple[str, list[CellTrajectory], list[CellTrajectory]]] = []
    # 1. Cross-chemistry MIT (LFP) <-> XJTU (NCM)
    shifts.append(("cross_chem_MIT_to_XJTU", mit[:70], xjtu))
    shifts.append(("cross_chem_XJTU_to_MIT", xjtu, mit[:70]))
    # 2. NASA real temperature shifts (24C -> 4C, 24C -> 43C)
    nasa_24 = [t for t in nasa if t.protocol == "amb_24C"]
    nasa_4 = [t for t in nasa if t.protocol == "amb_4C"]
    nasa_43 = [t for t in nasa if t.protocol == "amb_43C"]
    if len(nasa_24) >= 4 and nasa_4:
        shifts.append(("nasa_temp_24C_to_4C", nasa_24, nasa_4))
    if len(nasa_24) >= 4 and nasa_43:
        shifts.append(("nasa_temp_24C_to_43C", nasa_24, nasa_43))
    # 3. XJTU Protocol shift B1-B3 (const/multirate) -> B4-B6 (RW/GEO dynamic)
    xj_const = [t for t in xjtu if any(b in t.protocol for b in ("Batch-1", "Batch-2", "Batch-3"))]
    xj_mixed = [t for t in xjtu if any(b in t.protocol for b in ("Batch-4", "Batch-5", "Batch-6"))]
    if len(xj_const) >= 5 and xj_mixed:
        shifts.append(("xjtu_proto_B1_3_to_B4_6", xj_const, xj_mixed))
    # 4. Telemetry sensor faults on MIT holdout (+5% current bias, 30% quick-feature corruption, early vs aged)
    rng = np.random.default_rng(seed)
    mit_tr, mit_te = mit[:95], mit[95:]
    shifts.append(
        (
            "sensor_plus5pct_ah_bias_MIT",
            mit_tr,
            [CellTrajectory(**{**t.__dict__, "delta_ah_norm": t.delta_ah_norm * 1.05, "cum_ah_norm": t.cum_ah_norm * 1.05}) for t in mit_te],
        )
    )
    shifts.append(
        (
            "sensor_quick_noise_dropout_MIT",
            mit_tr,
            [
                CellTrajectory(
                    **{
                        **t.__dict__,
                        "quick_features": t.quick_features + rng.normal(0.0, 0.35 * np.std(t.quick_features, axis=0, keepdims=True) + 1e-4, size=t.quick_features.shape),
                    }
                )
                for t in mit_te
            ],
        )
    )
    # 5. Early vs Aged cell regimes on MIT
    mit_early = [t for t in mit_te if np.min(t.h_true) > 0.85]
    mit_eol = [t for t in mit_te if np.min(t.h_true) <= 0.82]
    if mit_early:
        shifts.append(("lifecycle_early_gt85_MIT", mit_tr, mit_early))
    if mit_eol:
        shifts.append(("lifecycle_eol_le82_MIT", mit_tr, mit_eol))

    rows = []
    for sname, tr_set, te_set in shifts:
        # Align quick_features dimension when transferring across distinct lab schemas (e.g. MIT 6 vs XJTU 5)
        if tr_set and te_set and tr_set[0].quick_features.shape[1] != te_set[0].quick_features.shape[1]:
            def _align_common(lst: list[CellTrajectory]) -> list[CellTrajectory]:
                return [
                    CellTrajectory(
                        **{
                            **t.__dict__,
                            "quick_features": np.column_stack([t.delta_ah_norm, t.delta_t_hr, t.temp_c]),
                            "quick_feature_names": ("delta_ah_norm", "delta_t_hr", "temp_c"),
                        }
                    )
                    for t in lst
                ]
            tr_set = _align_common(tr_set)
            te_set = _align_common(te_set)

        for ename in ("ec_ssm", "matern_gpr", "gbdt_conformal"):
            est = build_all_estimators(h_crit=cfg.h_crit, seed=seed)[ename].fit(tr_set)
            bpar = calibrate_policy_thresholds_on_train(tr_set, est, target_full_rate=0.25)
            for pol in ("fixed_time", "uncertainty_threshold", "optimised_maintenance", "risk_budgeted_dr_vio"):
                res_l = [replay_cell_policy(tr, est, pol, bpar, cfg, seed=seed) for tr in te_set]
                rows.append(
                    {
                        "shift_scenario": sname,
                        "estimator": ename,
                        "policy": pol,
                        "n_test_cells": len(res_l),
                        "full_rpt_rate": float(np.mean([r.full_rpt_rate for r in res_l])),
                        "quick_test_rate": float(np.mean([r.quick_test_rate for r in res_l])),
                        "mean_step_combined_cost": float(np.mean([r.mean_step_combined_cost for r in res_l])),
                        "false_safe_rate": float(np.mean([r.false_safe_events / r.n_opportunities for r in res_l])),
                        "mae_soh": float(np.mean([r.mae_soh for r in res_l])),
                        "cov95_calibrated": float(np.mean([r.cov95_calibrated for r in res_l])),
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "stage4_distribution_shifts.csv", index=False)
    return df


def main() -> None:
    import sys

    root = Path(__file__).resolve().parents[2]
    data_dir = root / "data_v2"
    out_dir = root / "outputs_v2" / "a2_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    cohorts = {
        "MIT_CLEANED_445MB": load_mit_trajectories(data_dir, min_len=20, stride=15),
        "JU325_JOULE_RPT": load_ju325_trajectories(data_dir, min_len=8),
        "XJTU_NCM": load_event_segment_trajectories("XJTU", data_dir, min_diags=10),
        "CALCE_LCO": load_event_segment_trajectories("CALCE", data_dir, min_diags=10),
        "NASA_PCOE": load_nasa_trajectories(data_dir, min_len=12),
    }
    cfg = DiagnosticCostConfig()
    only_s4 = "--stage4-only" in sys.argv
    if not only_s4:
        run_stage2_replay(cohorts, cfg, out_dir, n_splits=5, seed=42)
        run_stage3_ablations_and_controls(cohorts, cfg, out_dir, seed=42)
    run_stage4_distribution_shifts(cohorts, cfg, out_dir, seed=42)
    print("Stage 2-4 complete.")


if __name__ == "__main__":
    main()
