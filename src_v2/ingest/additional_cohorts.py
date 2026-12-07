"""Ingest additional verified local cohorts: JU325 (232-cell RPT/HighC/Res_SS) & NASA PCoE (34-cell EIS)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import io
import json
from pathlib import Path
from typing import Any
import zipfile
import numpy as np
import pandas as pd
import scipy.io

from .mit_cleaned_445mb import compute_consecutive_eol_cycle


@dataclass(frozen=True)
class AdditionalCohortStats:
    """Summary audit stats for a secondary ingested local dataset."""

    cohort_name: str
    raw_cells: int
    retained_cells: int
    retained_rows: int
    quarantined_rows: int
    eol80_cells: int
    notes: str


def _capacity_tier(q0: float) -> str:
    if q0 < 0.5:
        return "tier_0p2Ah"
    if q0 < 1.65:
        return "tier_1p3Ah"
    if q0 < 2.4:
        return "tier_1p8Ah"
    return "tier_3p2Ah"


def load_ju325_rpt_cohort(
    zip_path: str | Path,
    min_rpts: int = 6,
    spike_jump_tol: float = 0.04,
) -> tuple[pd.DataFrame, AdditionalCohortStats]:
    """Load JU325 Joule Declassified 232-cell RPT/HighC/Res_SS dataset from ZIP.

    Every diagnostic checkpoint carries:
      - 3 repeat 0.2C full RPT capacities (RPT0.2C_{0,1,2}_D_capacity) -> true health + repeat SD
      - Fast high-rate diagnostic capacity (RPT_HighC_0_D_capacity)
      - Ultra-fast steady-state resistance check (Res_SS_{0,1,2}_D)
      - Exact calendar elapsed days (Calendar_DateTime(days))
    """
    rows: list[dict[str, Any]] = []
    raw_cells = 0
    quarantined_rows = 0

    with zipfile.ZipFile(zip_path, "r") as z:
        sums = sorted(n for n in z.namelist() if n.endswith("_sum.json"))
        raw_cells = len(sums)
        for member in sums:
            cid = member.split("/")[-1].replace("_sum.json", "")
            d = json.loads(z.read(member).decode("utf-8"))
            sd = json.loads(d["summary_data"])

            q0_d = sd.get("RPT0.2C_0_D_capacity", {})
            q1_d = sd.get("RPT0.2C_1_D_capacity", {})
            q2_d = sd.get("RPT0.2C_2_D_capacity", {})
            hc0_d = sd.get("RPT_HighC_0_D_capacity", {})
            hc1_d = sd.get("RPT_HighC_1_D_capacity", {})
            hc2_d = sd.get("RPT_HighC_2_D_capacity", {})
            res0_d = sd.get("Res_SS_0_D", {})
            res1_d = sd.get("Res_SS_1_D", {})
            res2_d = sd.get("Res_SS_2_D", {})
            cal_d = sd.get("Calendar_DateTime(days)", {})
            dnum_d = sd.get("diag_num", {})

            keys = sorted(q0_d.keys(), key=lambda x: int(x) if str(x).isdigit() else 999999)
            cell_pts = []
            for k in keys:
                vals = [q0_d.get(k), q1_d.get(k), q2_d.get(k)]
                valid_vals = [float(v) for v in vals if v is not None and np.isfinite(float(v)) and float(v) > 0.01]
                if not valid_vals:
                    continue
                q_mean = float(np.mean(valid_vals))
                q_sd = float(np.std(valid_vals, ddof=1)) if len(valid_vals) >= 2 else float("nan")
                day_val = float(cal_d.get(k, np.nan)) if cal_d.get(k) is not None else float("nan")
                hc_vals = [hc0_d.get(k), hc1_d.get(k), hc2_d.get(k)]
                hc_valid = [float(v) for v in hc_vals if v is not None and np.isfinite(float(v)) and float(v) > 0.01]
                hc_val = float(np.mean(hc_valid)) if hc_valid else float("nan")
                hc_sd = float(np.std(hc_valid, ddof=1)) if len(hc_valid) >= 2 else float("nan")
                res_vals = [res0_d.get(k), res1_d.get(k), res2_d.get(k)]
                res_valid = [float(r) for r in res_vals if r is not None and np.isfinite(float(r)) and float(r) > 0]
                res_val = float(np.mean(res_valid)) if res_valid else float("nan")
                res_sd = float(np.std(res_valid, ddof=1)) if len(res_valid) >= 2 else float("nan")
                diag_idx = int(dnum_d.get(k, k)) if str(dnum_d.get(k, k)).isdigit() else len(cell_pts)
                cell_pts.append(
                    {
                        "diag_idx": diag_idx,
                        "day": day_val,
                        "q_mean": q_mean,
                        "q_sd": q_sd,
                        "hc": hc_val,
                        "hc_sd": hc_sd,
                        "res": res_val,
                        "res_sd": res_sd,
                    }
                )

            if len(cell_pts) < min_rpts:
                continue

            q_init = float(cell_pts[0]["q_mean"])
            tier = _capacity_tier(q_init)

            # Quarantine single-point positive capacity jumps > spike_jump_tol unless irreversible
            filtered_pts = []
            prev_q = q_init
            for i, pt in enumerate(cell_pts):
                if i > 0 and (pt["q_mean"] - prev_q) / q_init > spike_jump_tol:
                    quarantined_rows += 1
                    continue
                prev_q = pt["q_mean"]
                filtered_pts.append(pt)

            if len(filtered_pts) < min_rpts:
                continue

            q_arr = np.array([p["q_mean"] for p in filtered_pts], dtype=float)
            h_arr = q_arr / q_init
            idx_arr = np.arange(len(filtered_pts), dtype=float)
            eol_hit, eol_cyc = compute_consecutive_eol_cycle(idx_arr, h_arr, threshold=0.80, consec=2)

            res_init = float("nan")
            hc_init = float("nan")
            prev_day = 0.0
            for t, pt in enumerate(filtered_pts):
                day_now = float(pt["day"]) if np.isfinite(pt["day"]) else float(t * 30.0)
                dt_days = max(day_now - prev_day, 0.0) if t > 0 else 0.0
                prev_day = day_now
                res_now = pt["res"]
                hc_now = pt["hc"]
                if not np.isfinite(res_init) and np.isfinite(res_now) and res_now > 0:
                    res_init = float(res_now)
                if not np.isfinite(hc_init) and np.isfinite(hc_now) and hc_now > 0:
                    hc_init = float(hc_now)
                rows.append(
                    {
                        "cohort": "JU325_JOULE_RPT",
                        "physical_cell_id": f"JU325:{cid}",
                        "protocol": tier,
                        "cycle_index": float(pt["diag_idx"]),
                        "t_step": int(t),
                        "elapsed_days": day_now,
                        "delta_days": dt_days,
                        "q_rpt_ah": pt["q_mean"],
                        "rpt_repeat_sd_ah": pt["q_sd"],
                        "q0_ah": q_init,
                        "h_true": float(pt["q_mean"] / q_init),
                        "quick_highc_soh": float(hc_now / hc_init) if (np.isfinite(hc_now) and np.isfinite(hc_init) and hc_init > 0) else float("nan"),
                        "quick_highc_sd_rel": float(pt["hc_sd"] / hc_init) if (np.isfinite(pt["hc_sd"]) and np.isfinite(hc_init) and hc_init > 0) else float("nan"),
                        "quick_res_ohm": res_now,
                        "quick_res_sd_rel": float(pt["res_sd"] / max(res_init, 1e-6)) if (np.isfinite(pt["res_sd"]) and np.isfinite(res_init)) else float("nan"),
                        "quick_delta_res_rel": float((res_now - res_init) / max(res_init, 1e-6))
                        if (np.isfinite(res_now) and np.isfinite(res_init))
                        else float("nan"),
                        "has_highc_check": bool(np.isfinite(hc_now) and np.isfinite(hc_init) and hc_init > 0),
                        "has_res_ss_check": bool(np.isfinite(res_now) and np.isfinite(res_init)),
                        "eol80_cell_observed": eol_hit,
                        "eol80_step_audit_only": eol_cyc,
                    }
                )

    df = pd.DataFrame(rows)
    eol_cells = int(df.groupby("physical_cell_id")["eol80_cell_observed"].first().sum()) if len(df) else 0
    stats = AdditionalCohortStats(
        cohort_name="JU325_JOULE_RPT",
        raw_cells=raw_cells,
        retained_cells=int(df["physical_cell_id"].nunique()) if len(df) else 0,
        retained_rows=int(len(df)),
        quarantined_rows=quarantined_rows,
        eol80_cells=eol_cells,
        notes=f"Min RPT filter >= {min_rpts}; repeat 0.2C triples give exact empirical RPT precision floor.",
    )
    return df, stats


def _parse_nasa_time(t_arr: Any) -> datetime | None:
    arr = np.asarray(t_arr, dtype=float).ravel()
    if len(arr) < 6 or not np.all(np.isfinite(arr[:6])):
        return None
    try:
        sec = float(arr[5])
        sec_i = int(min(max(sec, 0.0), 59.999999))
        usec = int(round((sec - int(sec)) * 1e6)) if 0.0 <= sec < 60.0 else 0
        usec = min(max(usec, 0), 999999)
        return datetime(int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3]), int(arr[4]), sec_i, usec)
    except Exception:
        return None


def load_nasa_pcoe_cohort(
    zip_path: str | Path,
    min_cycles: int = 10,
) -> tuple[pd.DataFrame, AdditionalCohortStats]:
    """Load NASA PCoE B0005..B0056 cells with discharge Capacity + causal EIS Re/Rct freshness/age + ambient temp."""
    rows: list[dict[str, Any]] = []
    raw_cells = 0
    quarantined_rows = 0

    with zipfile.ZipFile(zip_path, "r") as z:
        mats = sorted(n for n in z.namelist() if n.endswith(".mat"))
        raw_cells = len(mats)
        for nm in mats:
            m = scipy.io.loadmat(io.BytesIO(z.read(nm)), simplify_cells=True)
            k = [kk for kk in m.keys() if not kk.startswith("__")][0]
            cyc = m[k]["cycle"]
            last_re = float("nan")
            last_rct = float("nan")
            last_eis_time: datetime | None = None
            last_eis_dis_idx: int = -1
            has_fresh_eis = False
            cell_recs = []
            dis_idx = 0
            currs_seen = set()
            temps_seen = set()
            for c in cyc:
                t = str(c.get("type", ""))
                d = c.get("data", {})
                if not isinstance(d, dict):
                    continue
                ev_time = _parse_nasa_time(c.get("time", []))
                if t == "impedance":
                    re_v = d.get("Re", np.nan)
                    rct_v = d.get("Rct", np.nan)
                    got_valid = False
                    if np.size(re_v) == 1:
                        rv = float(np.real(np.asarray(re_v).item()))
                        if np.isfinite(rv):
                            last_re = rv
                            got_valid = True
                    if np.size(rct_v) == 1:
                        tv = float(np.real(np.asarray(rct_v).item()))
                        if np.isfinite(tv):
                            last_rct = tv
                            got_valid = True
                    if got_valid:
                        has_fresh_eis = True
                        last_eis_time = ev_time
                        last_eis_dis_idx = dis_idx
                elif t == "discharge" and "Capacity" in d:
                    cap_v = d["Capacity"]
                    if np.size(cap_v) != 1:
                        quarantined_rows += 1
                        continue
                    cap = float(np.real(np.asarray(cap_v).item()))
                    if not np.isfinite(cap) or cap <= 0.10:
                        quarantined_rows += 1
                        continue
                    curr_arr = np.asarray(d.get("Current_measured", [2.0]), dtype=float)
                    curr_med = round(float(np.nanmedian(np.abs(curr_arr))), 1) if len(curr_arr) else 2.0
                    currs_seen.add(curr_med)
                    amb_t = int(c.get("ambient_temperature", 24))
                    temps_seen.add(amb_t)
                    t_arr = np.asarray(d.get("Time", []), dtype=float)
                    dur_s = float(t_arr[-1] - t_arr[0]) if len(t_arr) >= 2 else float("nan")
                    temp_arr = np.asarray(d.get("Temperature_measured", []), dtype=float)
                    temp_mean = float(np.nanmean(temp_arr)) if len(temp_arr) else float(amb_t)
                    temp_max = float(np.nanmax(temp_arr)) if len(temp_arr) else temp_mean
                    age_cyc = int(dis_idx - last_eis_dis_idx) if last_eis_dis_idx >= 0 else -1
                    age_hr = (
                        max(float((ev_time - last_eis_time).total_seconds() / 3600.0), 0.0)
                        if (ev_time is not None and last_eis_time is not None)
                        else float("nan")
                    )
                    cell_recs.append(
                        {
                            "dis_idx": dis_idx,
                            "amb_temp": amb_t,
                            "cap_ah": cap,
                            "dur_s": dur_s,
                            "temp_mean_c": temp_mean,
                            "temp_max_c": temp_max,
                            "re_ohm": last_re,
                            "rct_ohm": last_rct,
                            "eis_fresh_at_step": bool(has_fresh_eis),
                            "eis_age_cycles": age_cyc,
                            "eis_age_hours": age_hr,
                        }
                    )
                    has_fresh_eis = False
                    dis_idx += 1

            # Exclude mixed-temperature / mixed-current characterization cells (B0033..40, B0042..44, B0049..52)
            if len(cell_recs) < min_cycles or len(temps_seen) > 1 or len(currs_seen) > 1:
                quarantined_rows += len(cell_recs)
                continue

            # Causal manufacturer 18650 nominal capacity reference (2.0 Ah) avoids cold-start inflation on 4C cells
            q0 = float(cell_recs[0]["cap_ah"]) if (len(cell_recs) and cell_recs[0]["amb_temp"] >= 24 and cell_recs[0]["cap_ah"] >= 1.5) else 2.0
            caps_arr = np.array([r["cap_ah"] for r in cell_recs], dtype=float)
            h_arr = caps_arr / q0
            steps = np.arange(len(cell_recs), dtype=float)
            eol_hit, eol_cyc = compute_consecutive_eol_cycle(steps, h_arr, threshold=0.80, consec=3)
            amb0 = int(cell_recs[0]["amb_temp"])
            re0 = float("nan")
            rct0 = float("nan")

            cum_ah = 0.0
            for t, r in enumerate(cell_recs):
                da = r["cap_ah"] if t > 0 else 0.0
                cum_ah += da
                if not np.isfinite(re0) and np.isfinite(r["re_ohm"]):
                    re0 = float(r["re_ohm"])
                if not np.isfinite(rct0) and np.isfinite(r["rct_ohm"]):
                    rct0 = float(r["rct_ohm"])
                rows.append(
                    {
                        "cohort": "NASA_PCOE",
                        "physical_cell_id": f"NASA:{k}",
                        "protocol": f"amb_{amb0}C",
                        "ambient_temp_c": r["amb_temp"],
                        "cycle_index": float(r["dis_idx"]),
                        "t_step": int(t),
                        "q_rpt_ah": r["cap_ah"],
                        "q0_ah": q0,
                        "h_true": float(r["cap_ah"] / q0),
                        "delta_ah_est": da,
                        "cum_ah_est": cum_ah,
                        "duration_s": r["dur_s"],
                        "temp_mean_c": r["temp_mean_c"],
                        "temp_max_c": r["temp_max_c"],
                        "eis_re_ohm": r["re_ohm"],
                        "eis_rct_ohm": r["rct_ohm"],
                        "eis_delta_re": r["re_ohm"] - re0 if (np.isfinite(r["re_ohm"]) and np.isfinite(re0)) else float("nan"),
                        "eis_delta_rct": r["rct_ohm"] - rct0 if (np.isfinite(r["rct_ohm"]) and np.isfinite(rct0)) else float("nan"),
                        "eis_fresh_at_step": bool(r["eis_fresh_at_step"]),
                        "eis_age_cycles": int(r["eis_age_cycles"]),
                        "eis_age_hours": float(r["eis_age_hours"]),
                        "eol80_cell_observed": eol_hit,
                        "eol80_step_audit_only": eol_cyc,
                    }
                )

    df = pd.DataFrame(rows)
    eol_cells = int(df.groupby("physical_cell_id")["eol80_cell_observed"].first().sum()) if len(df) else 0
    stats = AdditionalCohortStats(
        cohort_name="NASA_PCOE",
        raw_cells=raw_cells,
        retained_cells=int(df["physical_cell_id"].nunique()) if len(df) else 0,
        retained_rows=int(len(df)),
        quarantined_rows=quarantined_rows,
        eol80_cells=eol_cells,
        notes="Extracted discharge capacity + preceding EIS Re/Rct + ambient temperature (4C/24C/43-44C); <=0.10 Ah aborted discharges excluded.",
    )
    return df, stats
