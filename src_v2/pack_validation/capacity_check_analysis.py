"""Phase 5 Runner: Audit All 410 Cycles of CORA WLTP Pack (doi:10.34810/DATA2395), Schema, Capacity Checks & Conditional Replay."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from .pack_features import audit_capacity_check_events, build_pack_decision_epochs
from .pack_replay import run_causal_pack_replay
from .wltp_pack_loader import (
    download_or_stream_parquet,
    fetch_cora_file_catalog,
    parse_cycle_num_from_filename,
    summarize_cycle_dataframe,
)


def run_phase5_pack_audit(
    project_root: Path,
    external_pack_root: Path = Path(r"D:\Battery datasett\WLTP_Pack_DATA2395"),
    max_workers: int = 6,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = project_root / "outputs_v2" / "tte_experiments" / "phase_5_wltp_pack"
    fig_dir = out_dir / "WLTP_PACK_CASE_STUDY_FIGURES"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    catalog = fetch_cora_file_catalog(external_pack_root)
    pq_entries = sorted(
        [f for f in catalog if f["dataFile"]["filename"].endswith(".parquet")],
        key=lambda f: parse_cycle_num_from_filename(f["dataFile"]["filename"]),
    )
    print(f"[Phase 5] Auditing {len(pq_entries)} CORA WLTP/Capacity_check Parquet files...", flush=True)

    cache_dir = external_pack_root / "parquets"
    schema_ref: list[dict[str, str]] = []

    def _process_one(entry: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], list[tuple[str, str]]]:
        sess = requests.Session()
        df, sha = download_or_stream_parquet(entry, cache_dir=cache_dir, session=sess)
        cyc_s, semi_s = summarize_cycle_dataframe(df, entry["dataFile"]["filename"], sha)
        cols_info = [(str(c), str(dt)) for c, dt in zip(df.columns, df.dtypes)]
        return cyc_s, semi_s, cols_info

    cyc_rows: list[dict[str, Any]] = []
    semi_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_process_one, e) for e in pq_entries]
        for idx, fut in enumerate(as_completed(futs), 1):
            c_s, s_s, cols = fut.result()
            cyc_rows.append(c_s)
            semi_rows.extend(s_s)
            if not schema_ref and c_s["cycle_num"] == 1:
                schema_ref = [{"column_name": k, "dtype": v} for k, v in cols]
            if idx % 50 == 0 or idx == len(pq_entries):
                print(f"  [Phase 5] Processed {idx}/{len(pq_entries)} cycles ({time.perf_counter()-t0:.1f}s)", flush=True)

    if not schema_ref:
        # Take schema from cached first capacity file
        first_p = sorted(cache_dir.glob("*.parquet"))[0]
        df0 = pd.read_parquet(first_p)
        schema_ref = [{"column_name": str(c), "dtype": str(dt)} for c, dt in zip(df0.columns, df0.dtypes)]

    df_schema = pd.DataFrame(schema_ref)
    df_cyc = pd.DataFrame(cyc_rows).sort_values("cycle_num").reset_index(drop=True)
    df_semi = pd.DataFrame(semi_rows).sort_values(["cycle_num", "block_id"]).reset_index(drop=True)

    df_schema.to_csv(out_dir / "WLTP_PACK_SCHEMA.csv", index=False, lineterminator="\n")
    df_cyc.to_csv(out_dir / "WLTP_PACK_PROCESSED_SUMMARY.csv", index=False, lineterminator="\n")
    df_semi.to_csv(out_dir / "WLTP_PACK_SEMICYCLE_EVENTS.csv", index=False, lineterminator="\n")

    df_cap_audit = audit_capacity_check_events(df_semi, df_cyc)
    df_cap_audit.to_csv(out_dir / "WLTP_PACK_CAPACITY_AUDIT_TABLE.csv", index=False, lineterminator="\n")

    df_feats = build_pack_decision_epochs(df_cyc, df_cap_audit)
    df_feats.to_csv(out_dir / "WLTP_PACK_FEATURES.csv", index=False, lineterminator="\n")

    valid_caps = df_cap_audit[df_cap_audit["is_valid_full_capacity_check"]].copy()
    gate_pass = bool(len(valid_caps) >= 10)
    replay_meta: dict[str, Any] = {"replay_executed": False}
    if gate_pass:
        df_rep_trace, replay_meta = run_causal_pack_replay(df_feats, h_crit_branch=0.85)
        if len(df_rep_trace):
            df_rep_trace.to_csv(out_dir / "WLTP_PACK_REPLAY_TRACE.csv", index=False, lineterminator="\n")
            pd.DataFrame(replay_meta["summary"]).to_csv(out_dir / "WLTP_PACK_REPLAY_RESULTS.csv", index=False, lineterminator="\n")

    # Render diagnostic pack figure (Imbalance, Resistance, Branch Capacity Evolution)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.8), dpi=220)
    # Panel A: Branch & pack SOH evolution on validated full capacity checks
    ax = axes[0, 0]
    if len(valid_caps):
        ax.plot(valid_caps["cycle_num"], valid_caps["soh_branch_sum"], "k-o", markersize=3, linewidth=1.5, label="Pack (P1+P2+P3 sum)")
        ax.plot(valid_caps["cycle_num"], valid_caps["soh_p1"], "--", alpha=0.8, label="Branch P1")
        ax.plot(valid_caps["cycle_num"], valid_caps["soh_p2"], "--", alpha=0.8, label="Branch P2")
        ax.plot(valid_caps["cycle_num"], valid_caps["soh_p3"], "--", alpha=0.8, label="Branch P3")
        ax.plot(valid_caps["cycle_num"], valid_caps["soh_pack_hall"], ":", alpha=0.75, label="Pack Hall Sensor")
        ax.axhline(0.80, color="#d62728", linestyle="--", linewidth=1.0, label="0.80 ref")
    ax.set_title(f"Validated Capacity-Check Trajectories ({len(valid_caps)}/{len(df_cap_audit)} events valid)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("Relative Capacity vs Early Valid Baseline")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(alpha=0.25)

    # Panel B: Voltage spread Delta V_cell (WLTP vs Cap Check)
    ax = axes[0, 1]
    for fk, col in [("WLTP", "#1f77b4"), ("Capacity_check", "#ff7f0e")]:
        sub = df_cyc[df_cyc["file_kind"] == fk]
        ax.scatter(sub["cycle_num"], sub["dv_cell_max_v"], s=14, alpha=0.65, c=col, label=f"{fk} max ΔV_cell")
    ax.set_title("36-Cell Voltage Imbalance ΔV_cell across Cycles 1–410", fontsize=10, fontweight="bold")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("Max Cell Voltage Spread ΔV_cell (V)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)

    # Panel C: Temperature spread Delta T_cell & Chamber Temp
    ax = axes[1, 0]
    ax.plot(df_cyc["cycle_num"], df_cyc["dt_cell_max_c"], color="#d62728", linewidth=1.1, label="Max ΔT_cell (72 sensors)")
    ax.plot(df_cyc["cycle_num"], df_cyc["t_chamber_mean_c"], color="#2ca02c", linewidth=1.1, alpha=0.8, label="Mean Chamber Temp (°C)")
    ax.set_title("72-Sensor Thermal Spread & Chamber Temperature", fontsize=10, fontweight="bold")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("Temperature / Spread (°C)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)

    # Panel D: Branch Current Imbalance & IT5101 Resistance
    ax = axes[1, 1]
    ax2 = ax.twinx()
    l1 = ax.plot(df_cyc["cycle_num"], df_cyc["di_branch_max_a"], color="#9467bd", alpha=0.75, linewidth=1.0, label="Max Branch Imbalance ΔI (A)")
    l2 = ax2.plot(df_cyc["cycle_num"], df_cyc["r_it5101_median_ohm"] * 1000.0, color="#8c564b", linewidth=1.2, label="Pack R_IT5101 (mΩ)")
    ax.set_title("Parallel Branch Imbalance ΔI & Pack IT5101 Resistance", fontsize=10, fontweight="bold")
    ax.set_xlabel("Cycle Number")
    ax.set_ylabel("Max ΔI_branch (A)", color="#9467bd")
    ax2.set_ylabel("Median Pack Resistance (mΩ)", color="#8c564b")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8, frameon=False, loc="upper left")
    ax.grid(alpha=0.25)

    fig.suptitle("Phase 5 Public WLTP 36-Cell Pack Dataset Audit (doi:10.34810/DATA2395, Cycles 1–410)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "PHASE_5_WLTP_PACK_CASE_STUDY.png", bbox_inches="tight")
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_seconds": round(elapsed, 2),
        "n_cycles_audited": int(len(df_cyc)),
        "n_semicycle_blocks": int(len(df_semi)),
        "n_capacity_discharge_blocks": int(len(df_cap_audit)),
        "n_valid_full_capacity_checks": int(len(valid_caps)),
        "capacity_check_gate_pass": gate_pass,
        "valid_soh_min_branch_sum": float(valid_caps["soh_branch_sum"].min()) if len(valid_caps) else np.nan,
        "valid_soh_max_branch_sum": float(valid_caps["soh_branch_sum"].max()) if len(valid_caps) else np.nan,
        "replay_summary": replay_meta.get("summary", []),
        "out_dir": str(out_dir),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="TTE Phase 5 CORA WLTP Pack Dataset Audit")
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--external-pack-root", type=Path, default=Path(r"D:\Battery datasett\WLTP_Pack_DATA2395"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    res = run_phase5_pack_audit(args.project_root.resolve(), external_pack_root=args.external_pack_root, max_workers=args.workers)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
