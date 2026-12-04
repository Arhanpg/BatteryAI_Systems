"""Stage 4-6 Master Runner: R1-R5 Benchmarks, All 9 Baselines, Stress Tests, Ablations & Figures."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..baselines import CellGroupedConformal
from ..ingest.common import DATA_V2_ROOT, OUTPUTS_V2_ROOT, RESEARCH_DEV_ROOT
from ..models.diagnostic_scheduler import scalar_riccati_sequence, simulate_trigger_policy_on_sigma
from ..models.ec_ssm import CellOnlinePrediction, ECSSMEstimator
from ..models.intermittent_anchor_em import CellEventSequence
from ..models.observation_bank import EventObservationInput, ObservationParams
from ..models.state_dynamics import DynamicsParams
from ..registry import ExperimentRegistry
from .bootstrap import whole_cell_bootstrap_ci
from .data_adapter import FoldStandardizer, build_cell_sequences
from .metrics import summarize_diagnostic_predictions
from .run_stage3_disproof import _df_to_md, predictions_to_frame, run_cv_suite


ALL_BASELINE_MODELS: list[str] = [
    "ec_ssm",
    "persistence",
    "persistence_drift",
    "age_throughput_linear",
    "lagged_tabular_ridge",
    "lagged_tabular_hgb",
    "local_ref_rf",
    "tabular_gru",
    "tabular_tcn",
    "single_regime_gpr_ekf",
    "multi_model_fusion_kf",
    "offline_interp_comparator",
]


def _append_conformal_baseline(
    preds_map: dict[str, pd.DataFrame],
    sum_df: pd.DataFrame,
    experiment_id: str,
    regime: str,
    thin: int,
    seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Derive Group 9 Cell-Grouped Split Conformal intervals strictly cross-validated by fold."""
    base_df = preds_map.get("lagged_tabular_ridge")
    if base_df is None or base_df.empty:
        return preds_map, sum_df
    folds = sorted(base_df["fold_id"].unique())
    conf_parts = []
    for fid in folds:
        # Calibrate on remaining folds (or OOF proxy) and apply strictly to held-out fold
        cal_df = base_df[base_df["fold_id"] != fid] if len(folds) > 1 else base_df
        te_df = base_df[base_df["fold_id"] == fid]
        conf = CellGroupedConformal(alpha=0.05).fit_residuals(cal_df)
        conf_parts.append(conf.apply_to_predictions(te_df))
    conf_df = pd.concat(conf_parts, ignore_index=True)
    preds_map["cell_grouped_conformal"] = conf_df
    s_dict, per_cell = summarize_diagnostic_predictions(conf_df)
    ci_mae = whole_cell_bootstrap_ci(per_cell["mae_ah"].to_numpy(), n_resamples=10_000, seed=seed)
    ci_nll = whole_cell_bootstrap_ci(per_cell["nll"].to_numpy(), n_resamples=10_000, seed=seed)
    ci_crps = whole_cell_bootstrap_ci(per_cell["crps_ah"].to_numpy(), n_resamples=10_000, seed=seed)
    row = pd.DataFrame(
        [
            {
                "experiment_id": experiment_id,
                "model_name": "cell_grouped_conformal",
                "regime": regime,
                "thin_anchor_every_n": thin,
                **s_dict,
                "mae_ci_lo": ci_mae["ci_lo"],
                "mae_ci_hi": ci_mae["ci_hi"],
                "nll_ci_lo": ci_nll["ci_lo"],
                "nll_ci_hi": ci_nll["ci_hi"],
                "crps_ci_lo": ci_crps["ci_lo"],
                "crps_ci_hi": ci_crps["ci_hi"],
            }
        ]
    )
    return preds_map, pd.concat([sum_df, row], ignore_index=True)


def run_r3_censoring_xjtu(events_df: pd.DataFrame, reg: ExperimentRegistry, seed: int = 42) -> pd.DataFrame:
    """R3 (XJTU B1-B3 partial local benchmark): train causal EC-SSM on early-censored prefixes & predict beyond cutoff."""
    with (DATA_V2_ROOT / "splits" / "r3_xjtu_b123_censoring_folds.json").open("r", encoding="utf-8") as f:
        p_r3 = json.load(f)
        r3_folds = p_r3["folds"] if isinstance(p_r3, dict) else p_r3
    rows = []
    for n_cut in (50, 100, 150):
        all_preds = []
        for fold in r3_folds:
            tr_ids = list(fold["train_cells"])
            te_ids = list(fold["test_cells"])
            stdz = FoldStandardizer.fit(events_df[events_df["physical_cell_id"].isin(tr_ids)])
            tr_seqs, _ = build_cell_sequences(events_df, tr_ids, stdz, truncate_after_event={c: n_cut for c in tr_ids})
            te_full, te_df = build_cell_sequences(events_df, te_ids, stdz)
            est = ECSSMEstimator(max_em_iter=20, n_bootstrap=8, seed=seed).fit(tr_seqs)
            # Predict with causal updates strictly stopped after n_cut events (forecasting horizon beyond censoring!)
            te_cens_obs = []
            for s in te_full:
                s_c = copy.deepcopy(s)
                for k in range(len(s_c.observations)):
                    if k >= n_cut and s_c.observations[k].event_code in (0, 1):
                        s_c.observations[k] = EventObservationInput(7, np.nan)
                te_cens_obs.append(s_c)
            preds = [est.predict_causal(s, prediction_stage="before_anchor", allow_diagnostic_updates=True) for s in te_cens_obs]
            p_df = predictions_to_frame(te_df, preds, f"R3_CUT_{n_cut}", f"R3_EC_CUT{n_cut}_{fold['fold_id']}", "ec_ssm", "CENSORED_FORECAST", fold["fold_id"])
            all_preds.append(p_df[p_df["event_seq_index"] > n_cut])
        post_df = pd.concat(all_preds, ignore_index=True)
        s_dict, per_cell = summarize_diagnostic_predictions(post_df)
        reg.log_run(f"R3_EC_CUT{n_cut}_AGG", f"R3_CUT_{n_cut}", "ec_ssm", "CENSORED_FORECAST", "ALL", seed, {"n_cut": n_cut}, "OK", s_dict, post_df)
        rows.append({"experiment_id": "R3_XJTU_CENSORING", "censor_horizon_events": n_cut, "model_name": "ec_ssm", **s_dict})
    return pd.DataFrame(rows)


def run_r4_cross_lab_soh(events_df: pd.DataFrame, reg: ExperimentRegistry, seed: int = 42) -> pd.DataFrame:
    """R4 (Cross-Lab & Cross-Chemistry): Normalized SOH transfer between XJTU (NCM 2.0Ah) and CALCE CS2/CX2 (LCO 1.1/1.35Ah)."""
    # Normalize all Q observations by Q_nom inside a normalized copy of events_df so chemistry scale shifts align on SOH in [0, 1.1]
    norm_df = events_df.copy()
    qn = np.where(norm_df["source_family"] == "XJTU", 2.0, np.where(norm_df["source_batch"] == "CX2", 1.35, 1.10))
    for col in ("q_integrated_dis_ah", "q_ref_p0_ah", "q_ref0_ah", "delta_ah_dis_ah", "cum_ah_dis_ah", "op_q_partial_ah"):
        if col in norm_df.columns:
            norm_df[col] = pd.to_numeric(norm_df[col], errors="coerce") / qn

    xjtu_cells = sorted(norm_df[(norm_df.source_family == "XJTU") & (norm_df.source_batch.isin(["Batch-1", "Batch-2", "Batch-3"]))].physical_cell_id.unique())
    calce_cells = sorted(norm_df[(norm_df.source_family == "CALCE") & (~norm_df.is_quarantined) & norm_df.source_batch.isin(["CS2", "CX2"])].physical_cell_id.unique())

    res_rows = []
    if not xjtu_cells or not calce_cells:
        return pd.DataFrame()

    for direction, tr_cells, te_cells in [
        ("XJTU_to_CALCE", xjtu_cells[:20], calce_cells),
        ("CALCE_to_XJTU", calce_cells, xjtu_cells[:20]),
    ]:
        stdz = FoldStandardizer.fit(norm_df[norm_df.physical_cell_id.isin(tr_cells)])
        tr_seqs, _ = build_cell_sequences(norm_df, tr_cells, stdz, op_observable="protocol_matched")
        te_seqs, te_df = build_cell_sequences(norm_df, te_cells, stdz, op_observable="protocol_matched")
        est = ECSSMEstimator(
            dyn_params=DynamicsParams(sigma_q=0.002, alpha_rec=0.005),
            obs_params=ObservationParams(c_ref=1.0 if "XJTU_to" in direction else 0.5),
            max_em_iter=15,
            n_bootstrap=0,
            seed=seed,
        ).fit(tr_seqs)
        for regime, allow_diag in [("Regime_A_ZeroShot", False), ("Regime_B_FewAnchor", True)]:
            preds = [est.predict_causal(s, prediction_stage="before_anchor", allow_diagnostic_updates=allow_diag) for s in te_seqs]
            p_df = predictions_to_frame(te_df, preds, f"R4_{direction}", f"R4_{direction}_{regime}", "ec_ssm_soh_norm", regime, direction)
            s_dict, _ = summarize_diagnostic_predictions(p_df)
            res_rows.append({"experiment_id": "R4_CROSS_LAB", "direction": direction, "regime": regime, "soh_mae_pct": float(s_dict.get("cell_mean_mae_ah", np.nan) * 100.0), **s_dict})
    return pd.DataFrame(res_rows)


def run_r5_scheduling_and_stress(events_df: pd.DataFrame, folds: list[dict[str, Any]], reg: ExperimentRegistry, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 5: R5 active scheduling Pareto sweep + S1..S5 physical stress-test robustness matrix."""
    pareto_rows = []
    # Collect trained fold EC-SSM & held-out clean trajectories
    fold_models_data = []
    for fold in folds:
        stdz = FoldStandardizer.fit(events_df[events_df["physical_cell_id"].isin(fold["train_cells"])])
        tr_seqs, _ = build_cell_sequences(events_df, fold["train_cells"], stdz)
        te_seqs, te_df = build_cell_sequences(events_df, fold["test_cells"], stdz)
        est = ECSSMEstimator(max_em_iter=20, n_bootstrap=0, seed=seed).fit(tr_seqs)
        fold_models_data.append((fold["fold_id"], est, te_seqs, te_df))

    # 1. R5 Closed-Loop Active Scheduling Pareto (adaptive z*sigma > delta vs matched uniform & random)
    from ..models.ekf import propagate_state_and_jacobian
    from ..models.observation_bank import evaluate_observation
    from ..models.intermittent_anchor_em import _initial_state_prior

    rng_r5 = np.random.default_rng(seed)
    for delta in (0.015, 0.025, 0.035, 0.050, 0.080):
        all_trig, all_ev, errs_adapt, errs_unif, errs_rand = [], [], [], [], []
        for _, est, te_seqs, te_df in fold_models_data:
            e_vec = np.array([1.0, 0.0, 1.0 if est.dyn_params_.convention.upper() == "B" else 0.0])
            for seq in te_seqs:
                q_true = te_df.loc[te_df.physical_cell_id == seq.physical_cell_id, "q_true_ah"].to_numpy(dtype=float)
                diag_indices = [k for k, o in enumerate(seq.observations) if o.event_code in (0, 1) and np.isfinite(o.y_obs)]
                if not diag_indices:
                    continue
                # Closed-loop adaptive filter: only unmask diagnostic update at k==0 or when predictive uncertainty exceeds threshold
                x_curr, P_curr = _initial_state_prior(seq, est.dyn_params_)
                last_trig = -10_000
                fired = 0
                errs_cell_adapt = []
                for k in range(len(seq.observations)):
                    x_pred, F_k, W_k = propagate_state_and_jacobian(x_curr, seq.transitions[k], est.dyn_params_)
                    P_pred = 0.5 * (F_k @ P_curr @ F_k.T + W_k + (F_k @ P_curr @ F_k.T + W_k).T)
                    sig_k = float(np.sqrt(max(e_vec @ P_pred @ e_vec, 1e-12)))
                    if np.isfinite(q_true[k]):
                        errs_cell_adapt.append(abs(float(e_vec @ x_pred) - float(q_true[k])))
                    obs_k = seq.observations[k]
                    use_obs = obs_k
                    if obs_k.event_code in (0, 1):
                        need_trig = (k == diag_indices[0]) or ((k - last_trig) >= 3 and (1.96 * sig_k > delta or (k - last_trig) >= 120))
                        if need_trig:
                            fired += 1
                            last_trig = k
                        else:
                            use_obs = EventObservationInput(7, np.nan)
                    has_o, yhat, H, R_b = evaluate_observation(x_pred, use_obs, est.obs_params_)
                    if has_o:
                        PHt = P_pred @ H
                        S = max(float(H @ PHt + R_b), 1e-12)
                        K = PHt / S
                        x_curr = x_pred + K * float(use_obs.y_obs - yhat)
                        IKH = np.eye(3) - np.outer(K, H)
                        P_curr = 0.5 * (IKH @ P_pred @ IKH.T + np.outer(K, K) * R_b + (IKH @ P_pred @ IKH.T + np.outer(K, K) * R_b).T)
                    else:
                        x_curr, P_curr = x_pred, P_pred

                # Matched-budget uniform & random anchor unmasking baselines on the exact same cell & budget `fired`
                budget = max(1, min(fired, len(diag_indices)))
                unif_pick = set(diag_indices[int(idx)] for idx in np.linspace(0, len(diag_indices) - 1, budget, dtype=int))
                rand_pick = {diag_indices[0]} | set(int(j) for j in rng_r5.choice(diag_indices, size=max(0, budget - 1), replace=False)) if budget > 1 else {diag_indices[0]}

                for pick_set, bucket in [(unif_pick, errs_unif), (rand_pick, errs_rand)]:
                    s_masked = copy.deepcopy(seq)
                    for idx in diag_indices:
                        if idx not in pick_set:
                            s_masked.observations[idx] = EventObservationInput(7, np.nan)
                    pr_m = est.predict_causal(s_masked, prediction_stage="before_anchor", allow_diagnostic_updates=True)
                    bucket.append(float(np.nanpercentile(np.abs(pr_m.q_hat_ah[diag_indices] - q_true[diag_indices]), 95)))

                all_trig.append(float(fired))
                all_ev.append(float(len(diag_indices)))
                errs_adapt.append(float(np.nanpercentile(errs_cell_adapt, 95)))

        mean_trig = float(np.mean(all_trig))
        mean_base = float(np.mean(all_ev))
        savings = float(100.0 * (1.0 - mean_trig / max(mean_base, 1.0)))
        for pol, eb in [("ec_ssm_active_trigger", errs_adapt), ("matched_uniform", errs_unif), ("matched_random", errs_rand)]:
            pareto_rows.append(
                {
                    "policy": pol,
                    "delta_risk_ah": delta,
                    "mean_triggers_per_cell": mean_trig,
                    "baseline_anchors_per_cell": mean_base,
                    "checkup_savings_pct": savings,
                    "mean_p95_abs_err_ah": float(np.nanmean(eb)),
                }
            )

    # 2. Physical Stress-Test Matrix S1..S5 on held-out R1 folds
    stress_rows = []
    rng = np.random.default_rng(seed)
    for stress_id in ("S0_clean", "S1_current_bias_5pct", "S2_voltage_noise_spikes", "S3_missing_op_burst", "S4_wrong_init_prior", "S5_unseen_rate_shift"):
        pred_parts = []
        for fid, est, te_seqs, te_df in fold_models_data:
            pert_seqs = []
            for s in te_seqs:
                s_p = copy.deepcopy(s)
                if stress_id == "S4_wrong_init_prior":
                    s_p.q_init_prior = float(s_p.q_init_prior - 0.15)
                n = len(s_p.observations)
                for k, o in enumerate(s_p.observations):
                    if stress_id == "S1_current_bias_5pct" and o.event_code in (2, 3, 4) and np.isfinite(o.y_obs):
                        s_p.observations[k] = EventObservationInput(o.event_code, float(o.y_obs * 1.05), o.c_rate * 1.05, o.temp_c, o.dv_obs, o.i_std_a, o.c_norm, o.dv_norm)
                    elif stress_id == "S2_voltage_noise_spikes" and o.event_code in (2, 3, 4) and np.isfinite(o.y_obs):
                        spike = float(rng.choice([-0.25, 0.25])) if rng.random() < 0.12 else float(rng.normal(0.0, 0.03))
                        s_p.observations[k] = EventObservationInput(o.event_code, float(o.y_obs + spike), o.c_rate, o.temp_c, max(0.05, o.dv_obs + abs(spike)), o.i_std_a + 0.2, o.c_norm, o.dv_norm)
                    elif stress_id == "S3_missing_op_burst" and (0.30 * n <= k <= 0.70 * n) and o.event_code in (2, 3, 4):
                        s_p.observations[k] = EventObservationInput(7, np.nan)
                    elif stress_id == "S5_unseen_rate_shift" and o.event_code == 1 and np.isfinite(o.y_obs):
                        s_p.observations[k] = EventObservationInput(1, o.y_obs, o.c_rate + 1.5, o.temp_c, o.dv_obs, o.i_std_a, o.c_norm, o.dv_norm)
                pert_seqs.append(s_p)
            preds = [est.predict_causal(s, prediction_stage="before_anchor", allow_diagnostic_updates=True) for s in pert_seqs]
            pred_parts.append(predictions_to_frame(te_df, preds, "STRESS_MATRIX", f"{stress_id}_{fid}", "ec_ssm", "B", fid))
        st_df = pd.concat(pred_parts, ignore_index=True)
        s_dict, _ = summarize_diagnostic_predictions(st_df)
        stress_rows.append({"stress_id": stress_id, **s_dict})

    return pd.DataFrame(pareto_rows), pd.DataFrame(stress_rows)


def generate_figures(
    r1_sum: pd.DataFrame,
    r1_preds: dict[str, pd.DataFrame],
    r2_sum: pd.DataFrame,
    ab_sum: pd.DataFrame,
    pareto_df: pd.DataFrame,
    stress_df: pd.DataFrame,
) -> None:
    fig_dir = OUTPUTS_V2_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 160})

    # Fig 1: R1 Benchmark Comparison Bar Chart with 95% Cell Bootstrap CIs (Regime B)
    b1 = r1_sum[(r1_sum.regime == "B") & (r1_sum.thin_anchor_every_n == 1) & (r1_sum.model_name != "offline_interp_comparator")].sort_values("cell_mean_mae_ah")
    if not b1.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        y_pos = np.arange(len(b1))
        means = b1["cell_mean_mae_ah"].to_numpy()
        yerr = np.vstack([np.maximum(0.0, means - b1["mae_ci_lo"].to_numpy()), np.maximum(0.0, b1["mae_ci_hi"].to_numpy() - means)])
        colors = ["#1f77b4" if m == "ec_ssm" else "#7f8c8d" for m in b1["model_name"]]
        ax.barh(y_pos, means, xerr=yerr, color=colors, capsize=3, alpha=0.9)
        ax.set_yticks(y_pos, b1["model_name"])
        ax.invert_yaxis()
        ax.set_xlabel("Held-Out Cell-Equal-Weighted MAE (Ah) [95% Cell Bootstrap CI]")
        ax.set_title("R1 Mixed Protocol Benchmark (XJTU B4–B6, N=24, Regime B)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_r1_benchmark_mae_ci.png")
        plt.close(fig)

    # Fig 2: Sparse Cadence Degradation Curve (thin_anchor_every_n in {1, 2, 4})
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for m, col in [("ec_ssm", "#1f77b4"), ("persistence_drift", "#d62728"), ("single_regime_gpr_ekf", "#ff7f0e"), ("age_throughput_linear", "#2ca02c")]:
        sub = r1_sum[(r1_sum.regime == "B") & (r1_sum.model_name == m)].sort_values("thin_anchor_every_n")
        if not sub.empty:
            ax.plot(sub["thin_anchor_every_n"], sub["cell_mean_mae_ah"], marker="o", label=m, color=col, linewidth=2)
    ax.set_xticks([1, 2, 4])
    ax.set_xlabel("Diagnostic Anchor Thinning Factor (Every N-th Anchor Observed)")
    ax.set_ylabel("Held-Out Cell-Mean MAE (Ah)")
    ax.set_title("Sparse Anchor Resilience Across Thinning Cadence")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_sparsification_curve.png")
    plt.close(fig)

    # Fig 3: Example Held-Out Trajectory with 95% Decomposed Uncertainty Band
    if "ec_ssm" in r1_preds:
        df_ec = r1_preds["ec_ssm"]
        sample_cells = [c for c in ["XJTU:Batch-4:battery-1", "XJTU:Batch-5:battery-1", "XJTU:Batch-6:battery-1"] if c in set(df_ec.physical_cell_id)]
        if sample_cells:
            fig, axes = plt.subplots(1, len(sample_cells), figsize=(11.5, 3.6), sharey=True)
            if len(sample_cells) == 1:
                axes = [axes]
            for ax, cid in zip(axes, sample_cells):
                sub = df_ec[df_ec.physical_cell_id == cid].sort_values("cum_ah_dis_ah")
                ax.plot(sub["cum_ah_dis_ah"], sub["q_hat_ah"], label="EC-SSM causal mean", color="#1f77b4", lw=1.6)
                ax.fill_between(sub["cum_ah_dis_ah"], sub["q_hat_ah"] - 1.96 * sub["q_hat_std_ah"], sub["q_hat_ah"] + 1.96 * sub["q_hat_std_ah"], alpha=0.25, color="#1f77b4", label="95% Predictive CI")
                diag = sub[sub["q_true_ah"].notna()]
                ax.scatter(diag["cum_ah_dis_ah"], diag["q_true_ah"], color="black", s=16, zorder=4, label="Verified P0 anchor")
                ax.set_title(cid.replace("XJTU:", ""))
                ax.set_xlabel("Cumulative Discharged Ah")
                ax.grid(alpha=0.3)
            axes[0].set_ylabel("Reference Capacity Q_ref (Ah)")
            axes[-1].legend(fontsize=8)
            fig.suptitle("Causal EC-SSM Online Health Tracking & Uncertainty Across Mixed Protocols")
            fig.tight_layout()
            fig.savefig(fig_dir / "fig3_trajectory_examples.png")
            plt.close(fig)

    # Fig 4: R2 Leave-One-Protocol-Out Generalization
    if not r2_sum.empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        r2_b = r2_sum[r2_sum.regime == "B"].sort_values("cell_mean_mae_ah")
        ax.bar(r2_b["model_name"], r2_b["cell_mean_mae_ah"], color=["#1f77b4" if m == "ec_ssm" else "#95a5a6" for m in r2_b["model_name"]])
        ax.set_ylabel("R2 LOPO Cell-Mean MAE (Ah)")
        ax.set_title("R2 Leave-One-Protocol-Out Generalization (XJTU B1–B6, N=55)")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_r2_lopo_comparison.png")
        plt.close(fig)

    # Fig 5: Ablation Impact Delta Plot
    if not ab_sum.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        ab_b = ab_sum.sort_values("cell_mean_mae_ah")
        ax.barh(ab_b["model_name"], ab_b["cell_mean_mae_ah"], color="#34495e")
        ax.invert_yaxis()
        ax.set_xlabel("Cell-Mean MAE (Ah)")
        ax.set_title("Ablations & Negative Controls (R1 B4–B6, Regime B)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig5_ablations_and_controls.png")
        plt.close(fig)

    # Fig 6: R5 Active Scheduling Pareto + Stress Matrix
    if not pareto_df.empty and not stress_df.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
        for pol, mk, col in [("ec_ssm_active_trigger", "s", "#16a085"), ("matched_uniform", "o", "#2980b9"), ("matched_random", "^", "#7f8c8d")]:
            sub_p = pareto_df[pareto_df.policy == pol]
            if not sub_p.empty:
                ax1.plot(sub_p["checkup_savings_pct"], sub_p["mean_p95_abs_err_ah"], marker=mk, color=col, lw=1.8, label=pol)
        ax1.set_xlabel("Diagnostic Check-Up Savings (%)")
        ax1.set_ylabel("Mean P95 Abs Error (Ah)")
        ax1.set_title("R5 Active Scheduling Pareto Trade-off")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)

        ax2.barh(stress_df["stress_id"], stress_df["cell_mean_mae_ah"], color="#c0392b")
        ax2.invert_yaxis()
        ax2.set_xlabel("Cell-Mean MAE (Ah)")
        ax2.set_title("Physical Stress-Test Robustness Matrix")
        ax2.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig6_r5_pareto_and_stress.png")
        plt.close(fig)


def run_extra_negative_controls(events_df: pd.DataFrame, folds: list[dict[str, Any]], reg: ExperimentRegistry, seed: int = 42) -> pd.DataFrame:
    """Negative Controls N2 (cross-cell anchor shuffle), N3 (chronological reversal), N4 (missing bridge check)."""
    rng = np.random.default_rng(seed + 101)
    rows = []

    # N2 & N3 across R1 folds
    n2_preds, n3_preds = [], []
    for fd in folds:
        fid = str(fd["fold_id"])
        stdz = FoldStandardizer.fit(events_df[events_df["physical_cell_id"].isin(fd["train_cells"])])
        tr_seqs, _ = build_cell_sequences(events_df, fd["train_cells"], stdz)
        te_seqs, te_df = build_cell_sequences(events_df, fd["test_cells"], stdz)

        # N2: permute training diagnostic observations randomly across cells/steps
        tr_shuf = copy.deepcopy(tr_seqs)
        diag_vals = [float(o.y_obs) for s in tr_shuf for o in s.observations if o.event_code in (0, 1) and np.isfinite(o.y_obs)]
        rng.shuffle(diag_vals)
        ptr = 0
        for s in tr_shuf:
            for k, o in enumerate(s.observations):
                if o.event_code in (0, 1) and np.isfinite(o.y_obs):
                    s.observations[k] = EventObservationInput(o.event_code, diag_vals[ptr], o.c_rate, o.temp_c, o.dv_obs, o.i_std_a, o.c_norm, o.dv_norm)
                    ptr += 1
        est_n2 = ECSSMEstimator(max_em_iter=12, n_bootstrap=0, seed=seed).fit(tr_shuf)
        pr_n2 = [est_n2.predict_causal(s, prediction_stage="before_anchor", allow_diagnostic_updates=True) for s in te_seqs]
        n2_preds.append(predictions_to_frame(te_df, pr_n2, "STAGE6_CONTROLS", f"N2_SHUFFLE_{fid}", "N2_cross_cell_label_shuffle", "B", fid))

        # N3: clean train fit, reverse held-out chronological sequence order
        est_clean = ECSSMEstimator(max_em_iter=12, n_bootstrap=0, seed=seed).fit(tr_seqs)
        pr_n3 = []
        for s in te_seqs:
            s_rev = CellEventSequence(s.physical_cell_id, s.q_init_prior, list(reversed(s.transitions)), list(reversed(s.observations)))
            p_rev = est_clean.predict_causal(s_rev, prediction_stage="before_anchor", allow_diagnostic_updates=True)
            # Align back in index order against original dataframe rows
            p_rev.q_hat_ah = p_rev.q_hat_ah[::-1].copy()
            p_rev.q_hat_std_ah = p_rev.q_hat_std_ah[::-1].copy()
            p_rev.p_filter_var = p_rev.p_filter_var[::-1].copy()
            pr_n3.append(p_rev)
        n3_preds.append(predictions_to_frame(te_df, pr_n3, "STAGE6_CONTROLS", f"N3_REV_{fid}", "N3_chronological_reversal", "B", fid))

    for cname, plist in [("N2_cross_cell_label_shuffle", n2_preds), ("N3_chronological_reversal", n3_preds)]:
        df_c = pd.concat(plist, ignore_index=True)
        sd, _ = summarize_diagnostic_predictions(df_c)
        rows.append({"control_id": cname, **sd, "extra_note": "PASS_DEGRADED" if sd.get("cell_mean_mae_ah", 0.0) > 0.015 else "CHECK"})

    # N4: Unbridged Batch-6 only EM check (must report rate_bridge_identifiable == False)
    b6_cells = sorted(events_df.loc[(events_df.source_family == "XJTU") & (events_df.source_batch == "Batch-6"), "physical_cell_id"].unique())
    std_b6 = FoldStandardizer.fit(events_df[events_df["physical_cell_id"].isin(b6_cells)])
    b6_seqs, _ = build_cell_sequences(events_df, b6_cells, std_b6)
    est_b6 = ECSSMEstimator(max_em_iter=8, n_bootstrap=0, seed=seed).fit(b6_seqs)
    rows.append(
        {
            "control_id": "N4_missing_bridge_b6",
            "n_cells": float(len(b6_seqs)),
            "cell_mean_mae_ah": np.nan,
            "cell_mean_nll": np.nan,
            "pooled_cov95": np.nan,
            "extra_note": f"rate_bridge_identifiable={est_b6.fit_diag_.rate_bridge_identifiable}; reason={est_b6.fit_diag_.rate_bridge_reason}",
        }
    )
    return pd.DataFrame(rows)


def main() -> None:
    events_df = pd.read_parquet(DATA_V2_ROOT / "event_segments.parquet")
    with (DATA_V2_ROOT / "splits" / "r1_xjtu_b456_folds.json").open("r", encoding="utf-8") as f:
        p_r1 = json.load(f)
        r1_folds = p_r1["folds"] if isinstance(p_r1, dict) else p_r1
    with (DATA_V2_ROOT / "splits" / "r2_xjtu_lopo_folds.json").open("r", encoding="utf-8") as f:
        p_r2 = json.load(f)
        r2_folds = p_r2["folds"] if isinstance(p_r2, dict) else p_r2
    b3_bridge = sorted(events_df.loc[(events_df.source_family == "XJTU") & (events_df.source_batch == "Batch-3"), "physical_cell_id"].unique())
    for fd in r1_folds:
        fd["train_cells"] = sorted(set(fd["train_cells"]) | set(b3_bridge))

    reg = ExperimentRegistry()
    met_dir = OUTPUTS_V2_ROOT / "metrics"
    met_dir.mkdir(parents=True, exist_ok=True)

    print("[Stage 4] Running R1 Full 9-Baseline Confirmatory Suite (Regime B thin={1,2,4} & Regime A)...", flush=True)
    p_map, r1_sum_df, r1_test_df = run_cv_suite(
        events_df,
        r1_folds,
        ALL_BASELINE_MODELS,
        experiment_id="R1_CONFIRMATORY",
        regime_thins_override=[("B", 1), ("B", 2), ("B", 4), ("A", 1)],
        n_bootstrap=6,
        seed=42,
        registry=reg,
        workers=4,
    )
    r1_b1_preds = {m: df for (rg, th, m), df in p_map.items() if rg == "B" and th == 1}
    r1_b1_preds, r1_sum_df = _append_conformal_baseline(r1_b1_preds, r1_sum_df, "R1_CONFIRMATORY", "B", 1, seed=42)
    r1_sum_df.to_csv(met_dir / "r1_summary.csv", index=False)
    r1_test_df.to_csv(met_dir / "r1_paired_tests.csv", index=False)

    print("[Stage 4] Running R2 Leave-One-Protocol-Out (XJTU B1-B6 N=55)...", flush=True)
    r2_models = ["ec_ssm", "persistence_drift", "age_throughput_linear", "lagged_tabular_ridge", "single_regime_gpr_ekf"]
    _, r2_sum_df, r2_test_df = run_cv_suite(
        events_df,
        r2_folds,
        r2_models,
        experiment_id="R2_LOPO",
        regime_thins_override=[("B", 1), ("A", 1)],
        n_bootstrap=6,
        seed=42,
        registry=reg,
        workers=2,
    )
    r2_sum_df.to_csv(met_dir / "r2_lopo_summary.csv", index=False)
    r2_test_df.to_csv(met_dir / "r2_lopo_paired_tests.csv", index=False)

    print("[Stage 4] Running Partial R3 (XJTU B1-B3 Censoring) & R4 (XJTU <-> CALCE Cross-Chemistry)...", flush=True)
    r3_df = run_r3_censoring_xjtu(events_df, reg, seed=42)
    r3_df.to_csv(met_dir / "r3_censoring_xjtu.csv", index=False)
    r4_df = run_r4_cross_lab_soh(events_df, reg, seed=42)
    r4_df.to_csv(met_dir / "r4_cross_lab_soh.csv", index=False)

    print("[Stage 5] Running R5 Scheduling Pareto & Physical Stress-Test Matrix...", flush=True)
    pareto_df, stress_df = run_r5_scheduling_and_stress(events_df, r1_folds, reg, seed=42)
    pareto_df.to_csv(met_dir / "r5_scheduling_pareto.csv", index=False)
    stress_df.to_csv(met_dir / "stress_test_matrix.csv", index=False)

    print("[Stage 6] Running All 7 Ablations & Negative Controls...", flush=True)
    ab_models = [
        "ec_ssm",
        "ec_ssm_no_op",
        "ec_ssm_no_eta",
        "ec_ssm_homoscedastic",
        "ec_ssm_bilinear_bridge",
        "ec_ssm_gate_hard_chi2",
        "ec_ssm_convention_a",
        "ec_ssm_neural_residual",
        "ec_ssm_op_shuffle",
    ]
    _, ab_sum_df, ab_test_df = run_cv_suite(events_df, r1_folds, ab_models, experiment_id="STAGE6_ABLATIONS", regime="B", thin_anchor_every_n=1, n_bootstrap=0, seed=42, registry=reg, workers=4)
    neg_ctrl_df = run_extra_negative_controls(events_df, r1_folds, reg, seed=42)
    ab_sum_df.to_csv(met_dir / "ablations_and_controls.csv", index=False)
    ab_test_df.to_csv(met_dir / "ablations_paired_tests.csv", index=False)
    neg_ctrl_df.to_csv(met_dir / "negative_controls_n2_n3_n4.csv", index=False)

    print("[Stage 6] Generating Publication Figures...", flush=True)
    generate_figures(r1_sum_df, r1_b1_preds, r2_sum_df, ab_sum_df, pareto_df, stress_df)

    # Write Stage 4-6 markdown reports cleanly from exact observed DataFrames
    (RESEARCH_DEV_ROOT / "16_RESULTS_R1_R4.md").write_text(
        "\n".join([
            "# Stage 4 Benchmark Results (`R1`, `R2`, Partial `R3`, Cross-Chemistry `R4`)",
            "",
            "## R1 Confirmatory Results (XJTU B4–B6 Mixed Protocol, N = 24)",
            _df_to_md(r1_sum_df[["regime", "thin_anchor_every_n", "model_name", "n_cells", "cell_mean_mae_ah", "mae_ci_lo", "mae_ci_hi", "cell_mean_nll", "cell_mean_crps_ah", "pooled_cov95", "pit_ece"]]),
            "",
            "## R1 Paired Tests vs `ec_ssm` (Holm-Bonferroni Adjusted)",
            _df_to_md(r1_test_df[["regime", "thin_anchor_every_n", "comparator", "mae_diff_ec_minus_comp", "win_rate_mae", "p_wilcoxon_mae", "p_holm_mae", "p_holm_nll"]]),
            "",
            "## R2 Leave-One-Protocol-Out (`Batch-1..Batch-6`, N = 55)",
            _df_to_md(r2_sum_df[["regime", "model_name", "n_cells", "cell_mean_mae_ah", "cell_mean_nll", "pooled_cov95"]]),
            "",
            "## R3 Early-Horizon Censoring (`XJTU B1–B3` only; `MIT archive.zip BLOCKED`)",
            _df_to_md(r3_df[["censor_horizon_events", "n_cells", "cell_mean_mae_ah", "cell_mean_nll", "pooled_cov95"]]),
            "",
            "## R4 Cross-Lab Normalized SOH Transfer (`XJTU NCM 2.0 Ah <-> CALCE LCO 1.10/1.35 Ah`; `NASA/Oxford MISSING`)",
            _df_to_md(r4_df[["direction", "regime", "n_cells", "soh_mae_pct", "cell_mean_nll", "pooled_cov95"]]),
        ]) + "\n",
        encoding="utf-8",
    )
    (RESEARCH_DEV_ROOT / "17_ACTIVE_SCHEDULING_AND_ROBUSTNESS.md").write_text(
        "\n".join([
            "# Stage 5 Active Scheduling (`R5`) & Stress-Test Robustness Matrix",
            "",
            "## R5 Active Diagnostic Check-Up Scheduling Pareto",
            _df_to_md(pareto_df),
            "",
            "## Physical Stress-Test Matrix (`S0..S5` on XJTU B4–B6 Regime B)",
            _df_to_md(stress_df[["stress_id", "n_cells", "cell_mean_mae_ah", "cell_mean_nll", "pooled_cov95"]]),
        ]) + "\n",
        encoding="utf-8",
    )
    (RESEARCH_DEV_ROOT / "18_ABLATIONS_AND_NEGATIVE_CONTROLS.md").write_text(
        "\n".join([
            "# Stage 6 Ablation Study & Negative Controls (R1 XJTU B4–B6, Regime B)",
            "",
            "## Ablations A1–A7 & Negative Control N1",
            _df_to_md(ab_sum_df[["model_name", "n_cells", "cell_mean_mae_ah", "cell_mean_nll", "cell_mean_crps_ah", "pooled_cov95"]]),
            "",
            "## Paired Comparisons vs `ec_ssm`",
            _df_to_md(ab_test_df[["comparator", "mae_diff_ec_minus_comp", "p_wilcoxon_mae", "p_holm_mae", "nll_diff_ec_minus_comp", "p_holm_nll"]]),
            "",
            "## Additional Negative Controls N2–N4",
            _df_to_md(neg_ctrl_df[["control_id", "n_cells", "cell_mean_mae_ah", "cell_mean_nll", "pooled_cov95", "extra_note"]]),
        ]) + "\n",
        encoding="utf-8",
    )
    print("[Stage 4-6] Master experiment programme complete!")


if __name__ == "__main__":
    main()
