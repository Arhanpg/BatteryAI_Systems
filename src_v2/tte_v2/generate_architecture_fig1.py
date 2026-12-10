"""Generate Fig. 1 System Architecture Diagram for Version 2 IEEE TTE manuscript."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#0F172A",
    fontsize_title: float = 9.5,
    fontsize_body: float = 8.0,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h - 0.018,
        title,
        ha="center",
        va="top",
        fontsize=fontsize_title,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    ax.text(
        x + w / 2.0,
        y + h / 2.0 - 0.014,
        body,
        ha="center",
        va="center",
        fontsize=fontsize_body,
        color="#1E293B",
        linespacing=1.26,
        zorder=3,
    )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    label: str = "",
    color: str = "#334155",
    rad: float = 0.0,
    lx_off: float = 0.0,
    ly_off: float = 0.018,
    fontsize: float = 7.6,
    style: str = "-|>",
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=12,
        linewidth=1.4,
        linestyle=ls,
        color=color,
        zorder=4,
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (x0 + x1) + lx_off
        my = 0.5 * (y0 + y1) + ly_off
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=5,
        )


def generate_architecture_fig1(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.5, 7.2), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Title band
    ax.text(
        0.5,
        0.968,
        "Regime-Aware Modality-Gated Diagnostic Scheduling Architecture (MK-RCS v2)",
        ha="center",
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        0.5,
        0.935,
        "Strictly causal prefix-invariant pipeline: physical exposure scaling, uncertainty calibration, online gating, action dispatch, and EV dwell-overlap execution",
        ha="center",
        va="top",
        fontsize=8.6,
        color="#475569",
    )

    # Outer container for Inner-Fold Tuning Boundary
    tune_zone = FancyBboxPatch(
        (0.245, 0.17),
        0.515,
        0.725,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor="#F8FAFC",
        edgecolor="#94A3B8",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(tune_zone)
    ax.text(
        0.502,
        0.882,
        "Zero-Leakage Inner Cell-Disjoint Calibration & Policy-Gate Tuning Boundary (Outer Test Held Untouched)",
        ha="center",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color="#334155",
    )

    # Column 1: Causal Physical Input & Exposure Scaling
    _draw_box(
        ax,
        0.025,
        0.57,
        0.19,
        0.27,
        "1. Causal Telemetry Input",
        "Operational Prefix <= t\n"
        "- Passive charge / thermal / dV\n"
        "- Physical exposure d_t:\n"
        "  calendar days, EFC, Ah\n"
        "- Temperature histogram bin\n"
        "- Stale / missingness age\n"
        "(No future-horizon leakage)",
        facecolor="#EFF6FF",
        edgecolor="#2563EB",
    )

    _draw_box(
        ax,
        0.025,
        0.22,
        0.19,
        0.27,
        "2. Health & Innovation State",
        "Prefix-Invariant Estimators (x4)\n"
        "- EC-SSM / Kalman Drift\n"
        "- GBDT OOF Conformal / GPR\n"
        "Outputs at decision epoch t:\n"
        "- Predicted mean h_hat_t & sigma_t\n"
        "- 90% / 95% conformal intervals\n"
        "- Signed innovation z_t",
        facecolor="#EEF2FF",
        edgecolor="#4F46E5",
    )

    # Column 2: Online Regime & Modality Reliability Gate
    _draw_box(
        ax,
        0.265,
        0.53,
        0.22,
        0.31,
        "3. Online Regime & Modality Gate",
        "Observable Features (Zero Dataset IDs)\n"
        "- Modality flags: can_quick, can_res\n"
        "- Telemetry density (passive cadence)\n"
        "- Diagnostic freshness (age_t)\n"
        "- OOD gap: empty 1 C histogram bin\n"
        "- Unilateral innovation check z_t\n"
        "  reject noisy proxy spikes,\n"
        "  keep true negative fade drops",
        facecolor="#FEF3C7",
        edgecolor="#D97706",
    )

    _draw_box(
        ax,
        0.265,
        0.20,
        0.22,
        0.26,
        "4. Multi-Step Risk & Guard",
        "Path Crossing & Blind-Time State\n"
        "- Horizon rho_t(H) = max_k P(h<=h_crit)\n"
        "- Risk-budget accumulator B_t\n"
        "- Exposure-scaled blind guard\n"
        "  (calendar days & EFC limits)\n"
        "- Safety trigger fallback when\n"
        "  OOD or approaching h_crit",
        facecolor="#FFF7ED",
        edgecolor="#EA580C",
    )

    # Column 3: Interpretable Policy Router
    _draw_box(
        ax,
        0.525,
        0.65,
        0.215,
        0.18,
        "Branch A: Sparse / Reliable",
        "Multi-Step MK-RCS Core\n"
        "Select least-cost action satisfying\n"
        "path-risk & blind-interval limits\n"
        "(e.g., JU325, 21-Pack External)",
        facecolor="#ECFDF5",
        edgecolor="#059669",
    )

    _draw_box(
        ax,
        0.525,
        0.43,
        0.215,
        0.18,
        "Branch B: Dense Passive",
        "One-Step VOI Fallback\n"
        "No independent quick test;\n"
        "dense telemetry makes multi-step\n"
        "risk loops costly (e.g., XJTU)",
        facecolor="#F0FDF4",
        edgecolor="#16A34A",
    )

    _draw_box(
        ax,
        0.525,
        0.21,
        0.215,
        0.18,
        "Branch C: Unreliable / OOD",
        "Conservative Uncertainty / Floor\n"
        "Downweight stale/noisy quick checks;\n"
        "escalate to Full RPT on OOD shifts\n"
        "(e.g., MIT Batch, NASA 24 C)",
        facecolor="#FEF2F2",
        edgecolor="#DC2626",
    )

    # Column 4: Action Ontology & EV Operational Execution / SIL
    _draw_box(
        ax,
        0.785,
        0.55,
        0.19,
        0.29,
        "5. Action Ontology Dispatch",
        "Selectable Physical Actions\n"
        "- DEFER (passive monitoring)\n"
        "- RES CHECK (~3 min pulse/DCIR)\n"
        "- QUICK CHECK (~15 min partial)\n"
        "- FULL RPT (~3.5 h reference)\n"
        "Cohort-faithful availability mask\n"
        "& empirical measurement noise",
        facecolor="#F0F9FF",
        edgecolor="#0284C7",
    )

    _draw_box(
        ax,
        0.785,
        0.20,
        0.19,
        0.28,
        "6. EV Dwell & Supervisory SIL",
        "Operational Grounding & Loop\n"
        "- TUMFTM 7-BEV stop histograms:\n"
        "  overlap duration D_act - W_dwell\n"
        "- Private / Depot / High-Util EV\n"
        "- Supervisory SIL check at >=15 min\n"
        "  cadence (<=19.1 ms P99 runtime)\n"
        "- Closed-loop posterior update",
        facecolor="#F5F3FF",
        edgecolor="#7C3AED",
    )

    # Arrows connecting components (flush with box edges accounting for pad=0.006)
    _arrow(ax, 0.12, 0.564, 0.12, 0.496, "prefix x_<=t", lx_off=0.052, ly_off=0.0)
    _arrow(ax, 0.221, 0.34, 0.259, 0.34, "h_hat, sigma")
    _arrow(ax, 0.221, 0.70, 0.259, 0.70, "cadence, age")
    _arrow(ax, 0.375, 0.524, 0.375, 0.466, "gating", lx_off=0.042, ly_off=0.0)

    # Router arrows from Gate to 3 Branches
    _arrow(ax, 0.491, 0.74, 0.519, 0.74, "", color="#059669")
    _arrow(ax, 0.491, 0.65, 0.519, 0.52, "", color="#16A34A")
    _arrow(ax, 0.491, 0.56, 0.519, 0.30, "", color="#DC2626")

    # Branches to Action Dispatch
    _arrow(ax, 0.746, 0.74, 0.779, 0.72, "", color="#059669")
    _arrow(ax, 0.746, 0.52, 0.779, 0.68, "", color="#16A34A")
    _arrow(ax, 0.746, 0.30, 0.779, 0.62, "", color="#DC2626")

    # Dispatch to EV/SIL and feedback loop back to Causal Telemetry / State
    _arrow(ax, 0.88, 0.544, 0.88, 0.486, "a_t", lx_off=0.024, ly_off=0.0, color="#0284C7")
    _arrow(
        ax,
        0.779,
        0.22,
        0.12,
        0.214,
        "diagnostic outcome y_t -> Bayesian posterior update for epoch t+1",
        color="#475569",
        rad=-0.11,
        ly_off=-0.044,
        ls="--",
    )

    # Footer caption bar
    ax.text(
        0.5,
        0.042,
        "Notation: h_crit = 0.80 (JU325, MIT, NASA, CALCE), 0.85 (XJTU, 6-Pack ESS), 0.90 (15-Pack Field LFP); OOD check uses training 1 C histogram support; SIL benchmark executed at diagnostic dispatch boundary.",
        ha="center",
        va="bottom",
        fontsize=7.7,
        color="#475569",
        style="italic",
    )

    fig.tight_layout(pad=0.35)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Fig. 1 System Architecture Diagram")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to EV_ACCELERATOR_PROJECT root",
    )
    args = parser.parse_args()
    out = args.project_root / "outputs_v2" / "tte_experiments_v2" / "stage_6_manuscript" / "FIG_1_SYSTEM_ARCHITECTURE_V2.png"
    generated = generate_architecture_fig1(out)
    print(f"Generated: {generated}")


if __name__ == "__main__":
    main()
