"""Stage 6 runner: HIL controller benchmark & publication-quality figures for Candidate A2."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .cohort_adapter import load_mit_trajectories
from .e2w_hil_interface import benchmark_hil_latency
from .estimators import build_all_estimators


def generate_figures_and_hil(project_root: str | Path = ".") -> dict:
    root = Path(project_root).resolve()
    data_dir = root / "data_v2"
    m_dir = root / "outputs_v2" / "a2_metrics"
    fig_dir = root / "outputs_v2" / "a2_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage 6 Software HIL Latency Benchmark (EC-SSM + Kalman)
    mit = load_mit_trajectories(data_dir, min_len=20, stride=15)
    est = build_all_estimators(h_crit=0.80, seed=42)["ec_ssm"].fit(mit[:40])
    hil_res = benchmark_hil_latency(est, mit[40:60], m_dir / "stage6_hil_benchmark.json")

    # 2. Figure 1: Stage 1 4-Estimator MAE & NLL + Eq 1 Exposure Ablation
    s1_est = pd.read_csv(m_dir / "stage1_estimator_benchmark.csv")
    s1_exp = pd.read_csv(m_dir / "stage1_exposure_ablation.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=240)
    cohorts = list(s1_est["cohort"].unique())
    x = np.arange(len(cohorts))
    ests = ["gbdt_conformal", "matern_gpr", "kalman_drift", "ec_ssm"]
    w = 0.19
    for idx, en in enumerate(ests):
        sub = s1_est[s1_est["estimator"] == en].set_index("cohort").reindex(cohorts)
        axes[0].bar(x + (idx - 1.5) * w, sub["cell_mae_soh"], width=w, label=en)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.replace("_CLEANED_445MB", "\n(MIT)").replace("_JOULE_RPT", "\n(JU325)") for c in cohorts], fontsize=8)
    axes[0].set_ylabel("Cell Mean MAE (Normalized SOH)")
    axes[0].set_title("Stage 1: 4 Independent Estimators Across Cohorts")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    x2 = np.arange(len(s1_exp))
    axes[1].bar(x2 - 0.18, s1_exp["mae_eq1_full"], width=0.35, label="Eq 1 Full (Ah + T*dt + DoD)")
    axes[1].bar(x2 + 0.18, s1_exp["mae_time_ah_only"], width=0.35, label="Time + Ah Only")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([c.split("_")[0] for c in s1_exp["cohort"]], fontsize=9)
    axes[1].set_ylabel("5-Fold Fade Prediction MAE (SOH)")
    axes[1].set_title("Eq 1 Operational Exposure D_{i,t} Ablation")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_stage1_estimator_comparison.png", dpi=240)
    plt.close(fig)

    # 3. Figure 2: Stage 2 All 8 Policies Cost & RPT Rate (averaged across 4 estimators per cohort)
    s2 = pd.read_csv(m_dir / "stage2_policy_summary.csv")
    piv_c = s2.groupby(["cohort", "policy"])["mean_step_combined_cost"].mean().unstack("policy")
    piv_r = s2.groupby(["cohort", "policy"])["full_rpt_rate"].mean().unstack("policy")
    pol_order = [
        "fixed_time",
        "fixed_ah_throughput",
        "uncertainty_threshold",
        "random_matched_budget",
        "optimised_maintenance",
        "myopic_expected_voi",
        "risk_budgeted_dr_vio",
        "queue_aware_dr_vio",
    ]
    pol_order = [p for p in pol_order if p in piv_c.columns]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=240)
    xc = np.arange(len(piv_c.index))
    pw = 0.10
    for idx, pol in enumerate(pol_order):
        axes[0].bar(xc + (idx - 3.5) * pw, piv_c[pol], width=pw, label=pol)
        axes[1].bar(xc + (idx - 3.5) * pw, piv_r[pol] * 100.0, width=pw, label=pol)
    labels = [c.split("_")[0] for c in piv_c.index]
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylabel("Mean Step Combined Decision + Test Cost")
    axes[0].set_title("Stage 2: 8 Scheduling Policies Total Risk+Test Cost")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylabel("Full RPT Trigger Rate (%)")
    axes[1].set_title("Stage 2: Full RPT Scheduling Rate (%)")
    axes[1].legend(fontsize=7, ncol=2)
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_stage2_policy_cost_and_rpt_reduction.png", dpi=240)
    plt.close(fig)

    # 4. Figure 3: Stage 3 Ablations & Negative Controls + Stage 4 Shifts
    s3 = pd.read_csv(m_dir / "stage3_ablations_and_controls.csv")
    s4 = pd.read_csv(m_dir / "stage4_distribution_shifts.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=240)
    s3_piv = s3.pivot(index="variant", columns="cohort", values="mean_step_combined_cost")
    s3_piv.plot(kind="barh", ax=axes[0], width=0.75)
    axes[0].set_xlabel("Mean Step Combined Cost (Lower is Better)")
    axes[0].set_title("Stage 3: Component Ablations & Negative Controls")
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].tick_params(axis="y", labelsize=8)

    s4_piv = s4.groupby(["shift_scenario", "policy"])["mean_step_combined_cost"].mean().unstack("policy")
    s4_piv.plot(kind="barh", ax=axes[1], width=0.75)
    axes[1].set_xlabel("Mean Step Combined Cost (Avg Across Estimators)")
    axes[1].set_title("Stage 4: Real Distribution Shifts (Chem / Thermal / Proto / Sensor)")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_stage3_4_ablations_and_shifts.png", dpi=240)
    plt.close(fig)

    # 5. Figure 4: Stage 5 Swapping Depot Queue Simulator
    s5 = pd.read_csv(m_dir / "stage5_swap_depot_simulation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=240)
    p5_cost = s5.groupby(["scenario", "policy"])["mean_step_total_cost"].mean().unstack("policy")
    p5_bay = s5.groupby(["scenario", "policy"])["total_bay_hours"].mean().unstack("policy")
    p5_cost.plot(kind="bar", ax=axes[0])
    axes[0].set_ylabel("Fleet Mean Step Total Cost")
    axes[0].set_title("Stage 5: Swap Depot Total Cost by Congestion Scenario")
    axes[0].tick_params(axis="x", rotation=15, labelsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    p5_bay.plot(kind="bar", ax=axes[1])
    axes[1].set_ylabel("Total Diagnostic Bay-Hours Occupied")
    axes[1].set_title("Stage 5: Diagnostic Bay Occupancy Across Scenarios")
    axes[1].tick_params(axis="x", rotation=15, labelsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_stage5_depot_queue_and_hil.png", dpi=240)
    plt.close(fig)

    return hil_res


if __name__ == "__main__":
    print(generate_figures_and_hil(Path(__file__).resolve().parents[2]))
