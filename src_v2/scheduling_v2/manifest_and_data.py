"""Gate 7 Authoritative SHA256-verified dataset loader, provenance reconciliation, and Gate 2 action definitions."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from ..ingest.mit_cleaned_445mb import compute_consecutive_eol_cycle
from ..ingest.target_policy import fit_same_cell_rate_bridge


@dataclass(frozen=True)
class ActionSemantics:
    """Gate 2 physical action definition per cohort."""

    cohort: str
    provenance_tier: str
    has_independent_quick_test: bool
    quick_test_description: str
    full_rpt_description: str
    throughput_basis: str
    eol_rule_native: str


COHORT_ACTION_SPECS: dict[str, ActionSemantics] = {
    "JU325_JOULE_RPT": ActionSemantics(
        cohort="JU325_JOULE_RPT",
        provenance_tier="VERIFIED_LOCAL_ARCHIVE_SUMMARY",
        has_independent_quick_test=True,
        quick_test_description="Real Res_SS steady-state resistance + RPT_HighC fast checkup",
        full_rpt_description="Mean of 3 repeated 0.2C full capacity tests (RPT0.2C_0/1/2, repeat SD=0.00239 Ah)",
        throughput_basis="calendar_days_and_rpt_count_only (no passive Ah counter recorded in summary JSONs)",
        eol_rule_native="2_consecutive_below_0.80 (multi-month sparse RPT cadence)",
    ),
    "MIT_CHARGE_QUICK": ActionSemantics(
        cohort="MIT_CHARGE_QUICK",
        provenance_tier="DERIVED_CLEANED_V1_AUDITED (raw 8.37 GB archive.zip externally deleted; 13 >1.08 spikes & 5,976 IR=0 masked)",
        has_independent_quick_test=True,
        quick_test_description="Charge-phase & DCIR quick proxy ONLY (delta_ir_ohm, ir_available, charge_duration_min, cc_duration_min, cv_ratio, temp_mean_c); zero discharge features",
        full_rpt_description="Withheld full cycle discharge capacity Q_dis(t) / Q0",
        throughput_basis="measured_cycle_and_charge_duration_proxy",
        eol_rule_native="5_consecutive_below_0.80",
    ),
    "NASA_PCOE": ActionSemantics(
        cohort="NASA_PCOE",
        provenance_tier="VERIFIED_LOCAL_ARCHIVE_RAW_MAT (23 single-temp aging cells of 34 raw; 11 mixed-rate/temp/short excluded)",
        has_independent_quick_test=True,
        quick_test_description="Fresh EIS impedance test ONLY when eis_fresh_at_step=True (Re, Rct, delta_Re, delta_Rct, eis_age_cycles, eis_age_hours, discharge/temp context); 797/1965 steps have fresh EIS",
        full_rpt_description="Full constant-current discharge Capacity",
        throughput_basis="measured_discharge_Ah_and_time",
        eol_rule_native="3_consecutive_below_0.80",
    ),
    "XJTU_NCM": ActionSemantics(
        cohort="XJTU_NCM",
        provenance_tier="VERIFIED_RAW_MAT (fold-local Batch-3 rate bridge computed strictly on training folds)",
        has_independent_quick_test=False,
        quick_test_description="None — passive operational segment telemetry is FREE (no paid quick diagnostic action)",
        full_rpt_description="Scheduled periodic [test capacity] full discharge (e=0 canonical / e=1 non-canonical bridged in train fold)",
        throughput_basis="measured_integrated_Ah_and_rest_hours",
        eol_rule_native="5_consecutive_below_0.80",
    ),
    "CALCE_LCO": ActionSemantics(
        cohort="CALCE_LCO",
        provenance_tier="VERIFIED_RAW_ARBIN (18 valid cells >=10 checkpoints of 19 aging + 4 rate-sweep/format quarantined; CX2_32 excluded with only 9 valid >0.1Ah checks)",
        has_independent_quick_test=False,
        quick_test_description="None — passive restricted-window telemetry is FREE (no paid quick diagnostic action)",
        full_rpt_description="Periodic full 4.2->2.7V 0.2C/0.5C Step discharge checkup",
        throughput_basis="measured_step_integrated_Ah_and_elapsed_hours",
        eol_rule_native="5_consecutive_below_0.80",
    ),
}


@dataclass
class CausalCellTrajectoryV2:
    """Strictly causal decision-epoch trajectory with explicit cohort metadata & zero future normalization."""

    physical_cell_id: str
    cohort: str
    protocol: str
    q0_ah: float
    t_steps: np.ndarray
    elapsed_days: np.ndarray
    delta_ah_norm: np.ndarray
    delta_t_hr: np.ndarray
    temp_c: np.ndarray
    dod_step: np.ndarray
    cum_ah_norm: np.ndarray
    h_true: np.ndarray
    quick_features: np.ndarray
    quick_feature_names: tuple[str, ...]
    has_quick_test: bool
    rpt_repeat_sd_rel: float
    quick_available_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.quick_available_mask is None:
            self.quick_available_mask = np.full(len(self.h_true), bool(self.has_quick_test), dtype=bool)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _causal_fill(arr: np.ndarray, default: float = 0.0) -> np.ndarray:
    """Strictly causal fill: forward-fill from past observations, constant default before first valid."""
    out = np.asarray(arr, dtype=float).copy()
    last = float(default)
    for i in range(len(out)):
        if np.isfinite(out[i]):
            last = float(out[i])
        else:
            out[i] = last
    return out


def load_mit_charge_quick(data_dir: Path, min_len: int = 20, stride: int = 15) -> list[CausalCellTrajectoryV2]:
    """Load audited 445MB MIT trajectories using ONLY charge-phase & DCIR proxies for quick_test."""
    df = pd.read_parquet(data_dir / "a2_mit_cleaned.parquet")
    out: list[CausalCellTrajectoryV2] = []
    q_names = ("delta_ir_ohm", "ir_available", "charge_duration_min", "cc_duration_min", "cv_ratio", "temp_mean_c")

    for cid, g in df.groupby("physical_cell_id", sort=False):
        g = g.sort_values("cycle_index").reset_index(drop=True)
        if len(g) < min_len:
            continue
        q0 = float(g["q0_ah"].iloc[0])
        h_all = g["h_true"].to_numpy(dtype=float)
        days_all = g["elapsed_days"].to_numpy(dtype=float)
        dt_hr_all = np.maximum(g["charge_duration_min"].to_numpy(dtype=float) / 60.0, 0.25)
        temp_all = _causal_fill(g["temp_mean_c"].to_numpy(dtype=float), 30.0)
        cycles_all = g["cycle_index"].to_numpy(dtype=float)

        idx = list(range(0, len(g), stride))
        if idx[-1] != len(g) - 1:
            idx.append(len(g) - 1)
        idx_arr = np.asarray(idx, dtype=int)

        d_ah = np.zeros(len(idx_arr), dtype=float)
        d_hr = np.zeros(len(idx_arr), dtype=float)
        t_block = np.zeros(len(idx_arr), dtype=float)
        dod_block = np.zeros(len(idx_arr), dtype=float)
        for j in range(1, len(idx_arr)):
            i0, i1 = idx_arr[j - 1], idx_arr[j]
            d_ah[j] = max(float(cycles_all[i1] - cycles_all[i0]), float(i1 - i0))
            d_hr[j] = float(np.sum(dt_hr_all[i0 + 1 : i1 + 1]))
            t_block[j] = float(np.mean(temp_all[i0 + 1 : i1 + 1]))
            dod_block[j] = 1.0
        t_block[0] = float(temp_all[0])

        # STRICT GATE 2 SEPARATION: ONLY charge duration / IR / temperature features (NO qdlin / dqdv discharge features)
        qfeat = np.column_stack(
            [
                np.where(g["ir_available"].to_numpy(dtype=bool)[idx_arr], _causal_fill(g["delta_ir_ohm"].to_numpy(dtype=float))[idx_arr], 0.0),
                g["ir_available"].to_numpy(dtype=float)[idx_arr],
                _causal_fill(g["charge_duration_min"].to_numpy(dtype=float), 30.0)[idx_arr],
                _causal_fill(g["cc_duration_min"].to_numpy(dtype=float), 18.0)[idx_arr],
                _causal_fill(g["cv_ratio"].to_numpy(dtype=float), 0.35)[idx_arr],
                t_block,
            ]
        )

        out.append(
            CausalCellTrajectoryV2(
                physical_cell_id=str(cid),
                cohort="MIT_CHARGE_QUICK",
                protocol=str(g["protocol"].iloc[0]),
                q0_ah=q0,
                t_steps=cycles_all[idx_arr],
                elapsed_days=days_all[idx_arr],
                delta_ah_norm=d_ah,
                delta_t_hr=d_hr,
                temp_c=t_block,
                dod_step=dod_block,
                cum_ah_norm=np.cumsum(d_ah),
                h_true=h_all[idx_arr],
                quick_features=qfeat,
                quick_feature_names=q_names,
                has_quick_test=True,
                rpt_repeat_sd_rel=0.004,
                quick_available_mask=np.ones(len(idx_arr), dtype=bool),
            )
        )
    return out


def load_ju325_honest(data_dir: Path, min_len: int = 8) -> list[CausalCellTrajectoryV2]:
    """Load JU325 cells WITHOUT fake 4 Ah/cyc throughput; relies strictly on calendar_days & RPT checks."""
    df = pd.read_parquet(data_dir / "a2_ju325_rpt.parquet")
    out: list[CausalCellTrajectoryV2] = []
    q_names = ("quick_delta_res_rel", "quick_highc_soh")

    for cid, g in df.groupby("physical_cell_id", sort=False):
        g = g.sort_values("t_step").reset_index(drop=True)
        if len(g) < min_len:
            continue
        q0 = float(g["q0_ah"].iloc[0])
        days = _causal_fill(g["elapsed_days"].to_numpy(dtype=float), 0.0)
        dt_days = np.maximum(np.diff(days, prepend=days[0]), 0.0)
        dt_hr = np.maximum(dt_days * 24.0, 24.0)
        dt_hr[0] = 0.0
        # Honest calendar-based exposure proxy (NO fabricated operational Ah!)
        d_ah = np.zeros(len(g), dtype=float)
        d_ah[1:] = np.maximum(dt_days[1:] / 30.0, 0.5)

        rep0 = float(g["rpt_repeat_sd_ah"].iloc[0]) if np.isfinite(g["rpt_repeat_sd_ah"].iloc[0]) else 0.002 * q0
        sd_rel = float(rep0 / max(q0, 1e-6))
        qfeat = np.column_stack(
            [
                _causal_fill(g["quick_delta_res_rel"].to_numpy(dtype=float), 0.0),
                _causal_fill(g["quick_highc_soh"].to_numpy(dtype=float), 1.0),
            ]
        )
        if "has_highc_check" in g.columns and "has_res_ss_check" in g.columns:
            q_avail = (g["has_highc_check"].to_numpy(dtype=bool) | g["has_res_ss_check"].to_numpy(dtype=bool))
        else:
            q_avail = np.ones(len(g), dtype=bool)
        out.append(
            CausalCellTrajectoryV2(
                physical_cell_id=str(cid),
                cohort="JU325_JOULE_RPT",
                protocol=str(g["protocol"].iloc[0]),
                q0_ah=q0,
                t_steps=g["t_step"].to_numpy(dtype=float),
                elapsed_days=days,
                delta_ah_norm=d_ah,
                delta_t_hr=dt_hr,
                temp_c=np.full(len(g), 25.0, dtype=float),
                dod_step=np.full(len(g), 1.0, dtype=float),
                cum_ah_norm=np.cumsum(d_ah),
                h_true=g["h_true"].to_numpy(dtype=float),
                quick_features=qfeat,
                quick_feature_names=q_names,
                has_quick_test=True,
                rpt_repeat_sd_rel=max(sd_rel, 0.0015),
                quick_available_mask=q_avail,
            )
        )
    return out


def load_nasa_clean(data_dir: Path, min_len: int = 12) -> list[CausalCellTrajectoryV2]:
    """Load clean 23 single-temperature NASA PCoE cells with causal EIS freshness/age & availability mask."""
    df = pd.read_parquet(data_dir / "a2_nasa_cycles.parquet")
    out: list[CausalCellTrajectoryV2] = []
    q_names = (
        "eis_re_ohm",
        "eis_rct_ohm",
        "eis_delta_re",
        "eis_delta_rct",
        "eis_fresh_at_step",
        "eis_age_cycles",
        "eis_age_hours",
        "duration_s",
        "temp_max_c",
    )

    for cid, g in df.groupby("physical_cell_id", sort=False):
        g = g.sort_values("t_step").reset_index(drop=True)
        if len(g) < min_len:
            continue
        q0 = float(g["q0_ah"].iloc[0])
        d_ah = _causal_fill(g["delta_ah_est"].to_numpy(dtype=float), 0.0) / max(q0, 1e-6)
        d_hr = _causal_fill(g["duration_s"].to_numpy(dtype=float), 1800.0) / 3600.0 + 1.0
        d_hr[0] = 0.0
        t_c = _causal_fill(g["ambient_temp_c"].to_numpy(dtype=float), 24.0)
        dod = np.ones(len(g), dtype=float)
        dod[0] = 0.0
        fresh_arr = g["eis_fresh_at_step"].to_numpy(dtype=bool) if "eis_fresh_at_step" in g.columns else np.ones(len(g), dtype=bool)
        age_cyc = np.where(g["eis_age_cycles"].to_numpy(dtype=float) >= 0, g["eis_age_cycles"].to_numpy(dtype=float), 50.0) if "eis_age_cycles" in g.columns else np.zeros(len(g))
        age_hr = _causal_fill(g["eis_age_hours"].to_numpy(dtype=float), 48.0) if "eis_age_hours" in g.columns else np.zeros(len(g))
        qfeat = np.column_stack(
            [
                _causal_fill(g["eis_re_ohm"].to_numpy(dtype=float), 0.05),
                _causal_fill(g["eis_rct_ohm"].to_numpy(dtype=float), 0.08),
                _causal_fill(g["eis_delta_re"].to_numpy(dtype=float), 0.0),
                _causal_fill(g["eis_delta_rct"].to_numpy(dtype=float), 0.0),
                fresh_arr.astype(float),
                age_cyc,
                age_hr,
                _causal_fill(g["duration_s"].to_numpy(dtype=float), 2500.0),
                _causal_fill(g["temp_max_c"].to_numpy(dtype=float), 30.0),
            ]
        )
        out.append(
            CausalCellTrajectoryV2(
                physical_cell_id=str(cid),
                cohort="NASA_PCOE",
                protocol=str(g["protocol"].iloc[0]),
                q0_ah=q0,
                t_steps=g["t_step"].to_numpy(dtype=float),
                elapsed_days=np.cumsum(d_hr) / 24.0,
                delta_ah_norm=d_ah,
                delta_t_hr=d_hr,
                temp_c=t_c,
                dod_step=dod,
                cum_ah_norm=np.cumsum(d_ah),
                h_true=g["h_true"].to_numpy(dtype=float),
                quick_features=qfeat,
                quick_feature_names=q_names,
                has_quick_test=True,
                rpt_repeat_sd_rel=0.005,
                quick_available_mask=fresh_arr,
            )
        )
    return out


def load_raw_xjtu_or_calce_base_df(source_family: str, data_dir: Path) -> pd.DataFrame:
    """Return un-bridged raw diagnostic + operational event table for fold-local rate bridging."""
    es = pd.read_parquet(data_dir / "event_segments.parquet")
    sub = es[(es["source_family"] == source_family) & (~es["is_quarantined"])].copy()
    return sub.sort_values(["physical_cell_id", "event_seq_index"]).reset_index(drop=True)


def build_xjtu_calce_trajectories_for_split(
    raw_df: pd.DataFrame,
    source_family: str,
    train_cell_ids: set[str] | None = None,
    min_diags: int = 10,
) -> list[CausalCellTrajectoryV2]:
    """Construct XJTU / CALCE trajectories using ONLY fold-local Batch-3 rate bridge (zero test-fold bridge leak).

    Also obeys Gate 2: marks has_quick_test=False so passive operational telemetry is NEVER billed as a paid quick test.
    """
    bridge: dict[float, float] = {1.0: 0.0}
    if source_family == "XJTU":
        bridge_src = raw_df[raw_df["physical_cell_id"].isin(train_cell_ids)] if train_cell_ids is not None else raw_df
        bridge = fit_same_cell_rate_bridge(bridge_src, source_family="XJTU", bridge_batch="Batch-3", canonical_c=1.0)

    out: list[CausalCellTrajectoryV2] = []
    q_names = ("passive_c_rate", "passive_dv180", "passive_dq180", "passive_temp_c")
    cohort_name = "XJTU_NCM" if source_family == "XJTU" else "CALCE_LCO"

    for cid, g in raw_df.groupby("physical_cell_id", sort=False):
        g = g.sort_values("event_seq_index").reset_index(drop=True)
        diag_mask = g["event_code"].isin([0, 1]) & g["q_integrated_dis_ah"].notna() & (g["q_integrated_dis_ah"] > 0.1)
        diag_idx = np.where(diag_mask.to_numpy())[0]
        if len(diag_idx) < min_diags:
            continue

        if len(diag_idx) > 120:
            step = max(len(diag_idx) // 60, 2)
            sampled = list(range(0, len(diag_idx), step))
            if sampled[-1] != len(diag_idx) - 1:
                sampled.append(len(diag_idx) - 1)
            diag_idx = diag_idx[np.asarray(sampled, dtype=int)]

        # Reconstruct canonical-equivalent Q_diag causally using fold-local bridge only
        q_raw_diag = g.loc[diag_idx, "q_integrated_dis_ah"].to_numpy(dtype=float)
        c_rates_diag = g.loc[diag_idx, "discharge_c_rate"].fillna(1.0).to_numpy(dtype=float)
        q_bridged = np.empty_like(q_raw_diag)
        for j, (qv, cr) in enumerate(zip(q_raw_diag, c_rates_diag)):
            rb = float(np.round(cr, 2))
            if bridge:
                nearest_r = min(bridge.keys(), key=lambda r: abs(r - rb))
                off = bridge[nearest_r] if abs(nearest_r - rb) <= 0.15 else 0.0
            else:
                off = 0.0
            q_bridged[j] = max(qv - off, 0.1)

        q0 = float(q_bridged[0])
        h_arr = q_bridged / max(q0, 1e-6)

        t_steps, days, d_ah, d_hr, t_c, dod, qfeat = [], [], [], [], [], [], []
        prev_i = -1
        for k, di in enumerate(diag_idx):
            block = g.iloc[prev_i + 1 : di + 1]
            op_block = block[block["event_code"].isin([2, 3, 4])]
            if k == 0:
                da_val = 0.0
                dh_val = 0.0
            else:
                da_val = float(np.nansum(np.maximum(block["delta_ah_dis_ah"].to_numpy(dtype=float), 0.0))) / max(q0, 1e-6)
                dh_val = float(np.nansum(np.maximum(block["duration_s"].to_numpy(dtype=float), 0.0))) / 3600.0
                dh_val += float(np.nansum(np.maximum(block["rest_before_hr"].to_numpy(dtype=float), 0.0)))
            temp_vals = block["op_temp_mean_c"].dropna()
            tm = float(temp_vals.mean()) if len(temp_vals) else 25.0
            if len(op_block) > 0:
                dod_v = float(np.mean(np.clip(op_block["op_q_partial_ah"].fillna(0.0).to_numpy(dtype=float) / max(q0, 1e-6), 0.05, 1.0)))
                cr_m = float(op_block["op_c_rate_local"].fillna(1.0).mean())
                dv180 = float(op_block["op_dv_180s_v"].fillna(0.0).mean())
                dq180 = float(op_block["op_dq_180s_ah"].fillna(0.0).mean()) / max(q0, 1e-6)
            else:
                dod_v = 1.0 if k > 0 else 0.0
                cr_m = float(c_rates_diag[k])
                dv180 = float(g.loc[di, "op_dv_180s_v"]) if np.isfinite(g.loc[di, "op_dv_180s_v"]) else 0.0
                dq180 = float(g.loc[di, "op_dq_180s_ah"]) / max(q0, 1e-6) if np.isfinite(g.loc[di, "op_dq_180s_ah"]) else 0.0

            t_steps.append(float(k))
            el_hr = float(g.loc[di, "cum_elapsed_hr"]) if np.isfinite(g.loc[di, "cum_elapsed_hr"]) else float(k * 2.0)
            days.append(el_hr / 24.0)
            d_ah.append(da_val)
            d_hr.append(dh_val)
            t_c.append(tm)
            dod.append(dod_v)
            qfeat.append([cr_m, dv180, dq180, tm])
            prev_i = di

        out.append(
            CausalCellTrajectoryV2(
                physical_cell_id=str(cid),
                cohort=cohort_name,
                protocol=str(g["source_batch"].iloc[0]),
                q0_ah=q0,
                t_steps=np.asarray(t_steps, dtype=float),
                elapsed_days=np.asarray(days, dtype=float),
                delta_ah_norm=np.asarray(d_ah, dtype=float),
                delta_t_hr=np.asarray(d_hr, dtype=float),
                temp_c=np.asarray(t_c, dtype=float),
                dod_step=np.asarray(dod, dtype=float),
                cum_ah_norm=np.cumsum(d_ah),
                h_true=h_arr,
                quick_features=np.asarray(qfeat, dtype=float),
                quick_feature_names=q_names,
                has_quick_test=False,
                rpt_repeat_sd_rel=0.004,
            )
        )
    return out


def generate_authoritative_manifest(project_root: str | Path = ".") -> dict[str, Any]:
    """Reconcile ONE authoritative hashed manifest covering every included/excluded cell and EOL rule."""
    root = Path(project_root).resolve()
    data_dir = root / "data_v2"
    out_dir = root / "outputs_v2" / "a2_confirmatory_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    source_files = {
        "a2_mit_cleaned.parquet": data_dir / "a2_mit_cleaned.parquet",
        "a2_ju325_rpt.parquet": data_dir / "a2_ju325_rpt.parquet",
        "a2_nasa_cycles.parquet": data_dir / "a2_nasa_cycles.parquet",
        "event_segments.parquet": data_dir / "event_segments.parquet",
    }
    hashes = {k: sha256_file(p) for k, p in source_files.items() if p.exists()}

    mit = load_mit_charge_quick(data_dir)
    ju = load_ju325_honest(data_dir)
    nasa = load_nasa_clean(data_dir)
    xjtu = build_xjtu_calce_trajectories_for_split(load_raw_xjtu_or_calce_base_df("XJTU", data_dir), "XJTU")
    calce = build_xjtu_calce_trajectories_for_split(load_raw_xjtu_or_calce_base_df("CALCE", data_dir), "CALCE")

    datasets = {
        "JU325_JOULE_RPT": ju,
        "MIT_CHARGE_QUICK": mit,
        "NASA_PCOE": nasa,
        "XJTU_NCM": xjtu,
        "CALCE_LCO": calce,
    }

    rows = []
    target_thr_map = {"JU325_JOULE_RPT": 0.80, "MIT_CHARGE_QUICK": 0.80, "NASA_PCOE": 0.80, "XJTU_NCM": 0.85, "CALCE_LCO": 0.80}
    for name, lst in datasets.items():
        spec = COHORT_ACTION_SPECS[name]
        consec_map = {"JU325_JOULE_RPT": 2, "NASA_PCOE": 3, "MIT_CHARGE_QUICK": 5, "XJTU_NCM": 5, "CALCE_LCO": 5}
        k_nat = consec_map[name]
        h_thr = target_thr_map[name]
        eol_native = sum(1 for tr in lst if compute_consecutive_eol_cycle(tr.t_steps, tr.h_true, h_thr, k_nat)[0])
        eol_common_2 = sum(1 for tr in lst if compute_consecutive_eol_cycle(tr.t_steps, tr.h_true, h_thr, 2)[0])
        min_reach_80 = sum(1 for tr in lst if float(np.min(tr.h_true)) <= 0.80)
        rows.append(
            {
                "cohort": name,
                "included_cells": len(lst),
                "total_decision_steps": int(sum(len(tr.h_true) for tr in lst)),
                "primary_h_crit_threshold": h_thr,
                "eol_cells_at_hcrit_native_k": eol_native,
                "eol_rule_native": spec.eol_rule_native.replace("0.80", f"{h_thr:.2f}"),
                "eol_cells_at_hcrit_2consec": eol_common_2,
                "cells_ever_le_0p80": min_reach_80,
                "has_independent_quick_test": spec.has_independent_quick_test,
                "quick_test_definition": spec.quick_test_description,
                "full_rpt_definition": spec.full_rpt_description,
                "throughput_basis": spec.throughput_basis,
                "provenance_tier": spec.provenance_tier,
                "exclusion_reconciliation": (
                    "232 raw -> 189 (>=6 RPT) -> 180 (>=8 RPT)" if name == "JU325_JOULE_RPT"
                    else "141 raw MIT -> 141 clean (13 >1.08 spikes dropped, 5976 IR=0 masked)" if name == "MIT_CHARGE_QUICK"
                    else "34 raw -> 23 single-temp clean (11 mixed-rate/temp/short excluded)" if name == "NASA_PCOE"
                    else "55 raw -> 55 valid" if name == "XJTU_NCM"
                    else "23 raw -> 4 quarantined (CS2_3/9,CX2_3/8) -> 19 aging -> 1 excluded (CX2_32: only 9 >0.1Ah checks) -> 18 valid"
                ),
            }
        )

    man_df = pd.DataFrame(rows)
    man_df.to_csv(data_dir / "a2_confirmatory_manifest.csv", index=False)
    audit_pkg = {"sha256_sources": hashes, "cohorts": rows}
    with open(out_dir / "confirmatory_manifest_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_pkg, f, indent=2)
    return audit_pkg


if __name__ == "__main__":
    print(json.dumps(generate_authoritative_manifest(Path(__file__).resolve().parents[2]), indent=2))
