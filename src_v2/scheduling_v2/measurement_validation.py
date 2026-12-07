"""Gate B: Physical diagnostic measurement validation (availability, repeatability, bias, variance by SOH/temp/tier)."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def _soh_bin(h: float) -> str:
    if h > 0.90:
        return "healthy_gt_0.90"
    if h > 0.85:
        return "mid_0.85_to_0.90"
    return "aged_le_0.85"


def _cell_grouped_oof_eval(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "h_true",
    cell_col: str = "physical_cell_id",
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Strictly cell-grouped OOF linear quick-diagnostic predictions without future leakage."""
    work = df.dropna(subset=[target_col]).copy()
    X = work[feature_cols].fillna(0.0).to_numpy(dtype=float)
    y = work[target_col].to_numpy(dtype=float)
    cids = work[cell_col].to_numpy()
    uniq = np.array(sorted(work[cell_col].unique().tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)

    oof = np.full(len(work), np.nan, dtype=float)
    k = min(n_folds, len(uniq))
    if k >= 2:
        for fold_cells in np.array_split(uniq, k):
            va = np.isin(cids, fold_cells)
            tr = ~va
            sc = StandardScaler().fit(X[tr])
            md = Ridge(alpha=5.0).fit(sc.transform(X[tr]), y[tr])
            oof[va] = np.clip(md.predict(sc.transform(X[va])), 0.20, 1.08)
    work["oof_pred"] = oof
    work["resid"] = work[target_col] - work["oof_pred"]
    work["abs_resid"] = work["resid"].abs()
    work["soh_bin"] = work[target_col].map(_soh_bin)
    return work


def run_gate_b_measurement_validation(project_root: str | Path = ".") -> dict[str, Any]:
    root = Path(project_root).resolve()
    data_dir = root / "data_v2"
    out_dir = root / "outputs_v2" / "a2_confirmatory_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    strat_rows: list[dict[str, Any]] = []

    # 1. JU325_JOULE_RPT: Res_SS (3-repeat), RPT_HighC (3-repeat), RPT0.2C (3-repeat)
    ju = pd.read_parquet(data_dir / "a2_ju325_rpt.parquet")
    ju["soh_bin"] = ju["h_true"].map(_soh_bin)

    for action_name, cols, dur_hr, cost_val in [
        ("JU325_Res_SS_only", ["quick_delta_res_rel"], 0.05, 0.03),
        ("JU325_RPT_HighC_only", ["quick_highc_soh"], 0.35, 0.08),
        ("JU325_Res_plus_HighC", ["quick_delta_res_rel", "quick_highc_soh"], 0.40, 0.09),
    ]:
        ev = _cell_grouped_oof_eval(ju, cols)
        r = ev["resid"].dropna()
        rep_col = "quick_res_sd_rel" if "Res_SS" in action_name else "quick_highc_sd_rel"
        rep_med = float(ev[rep_col].median()) if rep_col in ev.columns else float("nan")
        summary_rows.append(
            {
                "cohort": "JU325_JOULE_RPT",
                "action_ontology": action_name,
                "measurement_type": "active_quick_diagnostic",
                "n_cells": int(ev["physical_cell_id"].nunique()),
                "n_rows": int(len(ev)),
                "availability_rate": float(len(ev) / max(len(ju), 1)),
                "repeatability_sd_rel_median": rep_med,
                "oof_rmse": float(np.sqrt(np.mean(r ** 2))),
                "oof_mae": float(np.mean(np.abs(r))),
                "oof_bias": float(np.mean(r)),
                "duration_hr": dur_hr,
                "unit_cost": cost_val,
            }
        )
        for sb, g in ev.groupby("soh_bin"):
            rg = g["resid"].dropna()
            strat_rows.append(
                {
                    "cohort": "JU325_JOULE_RPT",
                    "action_ontology": action_name,
                    "stratum_type": "soh_bin",
                    "stratum_value": sb,
                    "n_rows": int(len(g)),
                    "repeat_sd_rel_med": float(g[rep_col].median()) if rep_col in g.columns else float("nan"),
                    "oof_rmse": float(np.sqrt(np.mean(rg ** 2))),
                    "oof_bias": float(np.mean(rg)),
                }
            )
        for tier, g in ev.groupby("protocol"):
            rg = g["resid"].dropna()
            strat_rows.append(
                {
                    "cohort": "JU325_JOULE_RPT",
                    "action_ontology": action_name,
                    "stratum_type": "capacity_tier",
                    "stratum_value": str(tier),
                    "n_rows": int(len(g)),
                    "repeat_sd_rel_med": float(g[rep_col].median()) if rep_col in g.columns else float("nan"),
                    "oof_rmse": float(np.sqrt(np.mean(rg ** 2))),
                    "oof_bias": float(np.mean(rg)),
                }
            )

    # Full RPT repeatability on JU325 + paired repeatability test (healthy vs aged)
    ju["rpt_sd_rel"] = ju["rpt_repeat_sd_ah"] / ju["q0_ah"].clip(lower=1e-6)
    cell_rep = ju.groupby(["physical_cell_id", "soh_bin"])["rpt_sd_rel"].median().unstack()
    if "healthy_gt_0.90" in cell_rep.columns and "aged_le_0.85" in cell_rep.columns:
        both = cell_rep[["healthy_gt_0.90", "aged_le_0.85"]].dropna()
        _, p_rep = wilcoxon(both["healthy_gt_0.90"], both["aged_le_0.85"]) if len(both) >= 5 else (0.0, 1.0)
    else:
        p_rep = 1.0
    summary_rows.append(
        {
            "cohort": "JU325_JOULE_RPT",
            "action_ontology": "JU325_RPT0.2C_full",
            "measurement_type": "full_reference_rpt",
            "n_cells": int(ju["physical_cell_id"].nunique()),
            "n_rows": int(len(ju)),
            "availability_rate": 1.0,
            "repeatability_sd_rel_median": float(ju["rpt_sd_rel"].median()),
            "oof_rmse": float(ju["rpt_sd_rel"].median()),
            "oof_mae": float(ju["rpt_sd_rel"].mean()),
            "oof_bias": 0.0,
            "duration_hr": 3.5,
            "unit_cost": 0.35,
        }
    )

    # 2. MIT_CHARGE_QUICK: Passive charge-phase vs Active DCIR+charge
    mit = pd.read_parquet(data_dir / "a2_mit_cleaned.parquet")
    mit["temp_bin"] = np.where(mit["temp_mean_c"] >= 32.0, "temp_ge_32C", "temp_lt_32C")
    for action_name, cols, mtype, avail, dur_hr, cost_val in [
        ("MIT_charge_passive_only", ["charge_duration_min", "cc_duration_min", "cv_ratio", "temp_mean_c"], "passive_charge_telemetry", 1.0, 0.0, 0.0),
        ("MIT_dcir_plus_charge", ["delta_ir_ohm", "ir_available", "charge_duration_min", "cc_duration_min", "cv_ratio", "temp_mean_c"], "active_dcir_plus_charge", float(mit["ir_available"].mean()), 0.25, 0.08),
    ]:
        ev = _cell_grouped_oof_eval(mit, cols)
        r = ev["resid"].dropna()
        summary_rows.append(
            {
                "cohort": "MIT_CHARGE_QUICK",
                "action_ontology": action_name,
                "measurement_type": mtype,
                "n_cells": int(ev["physical_cell_id"].nunique()),
                "n_rows": int(len(ev)),
                "availability_rate": avail,
                "repeatability_sd_rel_median": float("nan"),
                "oof_rmse": float(np.sqrt(np.mean(r ** 2))),
                "oof_mae": float(np.mean(np.abs(r))),
                "oof_bias": float(np.mean(r)),
                "duration_hr": dur_hr,
                "unit_cost": cost_val,
            }
        )
        for sb, g in ev.groupby("soh_bin"):
            rg = g["resid"].dropna()
            strat_rows.append(
                {
                    "cohort": "MIT_CHARGE_QUICK",
                    "action_ontology": action_name,
                    "stratum_type": "soh_bin",
                    "stratum_value": sb,
                    "n_rows": int(len(g)),
                    "repeat_sd_rel_med": float("nan"),
                    "oof_rmse": float(np.sqrt(np.mean(rg ** 2))),
                    "oof_bias": float(np.mean(rg)),
                }
            )
        for tb, g in ev.groupby("temp_bin"):
            rg = g["resid"].dropna()
            strat_rows.append(
                {
                    "cohort": "MIT_CHARGE_QUICK",
                    "action_ontology": action_name,
                    "stratum_type": "temp_bin",
                    "stratum_value": str(tb),
                    "n_rows": int(len(g)),
                    "repeat_sd_rel_med": float("nan"),
                    "oof_rmse": float(np.sqrt(np.mean(rg ** 2))),
                    "oof_bias": float(np.mean(rg)),
                }
            )

    # 3. NASA_PCOE: Fresh EIS vs Stale carried-forward EIS, and by Temperature (4C / 24C / 43C)
    nasa = pd.read_parquet(data_dir / "a2_nasa_cycles.parquet")
    nasa["eis_fresh_num"] = nasa["eis_fresh_at_step"].astype(float)
    nasa["eis_age_cycles_clean"] = np.where(nasa["eis_age_cycles"] >= 0, nasa["eis_age_cycles"], 50.0)
    nasa["eis_age_hours_clean"] = nasa["eis_age_hours"].fillna(48.0)

    ev_nasa_all = _cell_grouped_oof_eval(
        nasa,
        ["eis_re_ohm", "eis_rct_ohm", "eis_delta_re", "eis_delta_rct", "eis_fresh_num", "eis_age_cycles_clean", "ambient_temp_c", "duration_s"],
    )
    ev_nasa_fresh = _cell_grouped_oof_eval(
        nasa[nasa["eis_fresh_at_step"]].copy(),
        ["eis_re_ohm", "eis_rct_ohm", "eis_delta_re", "eis_delta_rct", "ambient_temp_c", "duration_s"],
    )
    ev_nasa_24 = _cell_grouped_oof_eval(
        nasa[(nasa["eis_fresh_at_step"]) & (nasa["ambient_temp_c"] == 24)].copy(),
        ["eis_re_ohm", "eis_rct_ohm", "eis_delta_re", "eis_delta_rct", "duration_s"],
    )

    for action_name, ev, avail in [
        ("NASA_EIS_fresh_only", ev_nasa_fresh, float(nasa["eis_fresh_at_step"].mean())),
        ("NASA_EIS_fresh_24C_only", ev_nasa_24, float(((nasa["eis_fresh_at_step"]) & (nasa["ambient_temp_c"] == 24)).mean())),
        ("NASA_EIS_all_with_age", ev_nasa_all, 1.0),
    ]:
        r = ev["resid"].dropna()
        summary_rows.append(
            {
                "cohort": "NASA_PCOE",
                "action_ontology": action_name,
                "measurement_type": "eis_impedance_quick",
                "n_cells": int(ev["physical_cell_id"].nunique()),
                "n_rows": int(len(ev)),
                "availability_rate": avail,
                "repeatability_sd_rel_median": float("nan"),
                "oof_rmse": float(np.sqrt(np.mean(r ** 2))),
                "oof_mae": float(np.mean(np.abs(r))),
                "oof_bias": float(np.mean(r)),
                "duration_hr": 0.25,
                "unit_cost": 0.08,
            }
        )
    for prot, g in ev_nasa_all.groupby("protocol"):
        rg = g["resid"].dropna()
        strat_rows.append(
            {
                "cohort": "NASA_PCOE",
                "action_ontology": "NASA_EIS_all_with_age",
                "stratum_type": "ambient_temp",
                "stratum_value": str(prot),
                "n_rows": int(len(g)),
                "repeat_sd_rel_med": float("nan"),
                "oof_rmse": float(np.sqrt(np.mean(rg ** 2))),
                "oof_bias": float(np.mean(rg)),
            }
        )
    for fr_flag, g in ev_nasa_all.groupby("eis_fresh_at_step"):
        rg = g["resid"].dropna()
        strat_rows.append(
            {
                "cohort": "NASA_PCOE",
                "action_ontology": "NASA_EIS_all_with_age",
                "stratum_type": "eis_freshness",
                "stratum_value": "fresh_eis" if fr_flag else "stale_carried_forward",
                "n_rows": int(len(g)),
                "repeat_sd_rel_med": float("nan"),
                "oof_rmse": float(np.sqrt(np.mean(rg ** 2))),
                "oof_bias": float(np.mean(rg)),
            }
        )

    # Paired test on fresh vs stale abs residual on NASA
    fr_res = ev_nasa_all.loc[ev_nasa_all["eis_fresh_at_step"], "abs_resid"].dropna()
    st_res = ev_nasa_all.loc[~ev_nasa_all["eis_fresh_at_step"], "abs_resid"].dropna()
    _, p_eis_fresh = mannwhitneyu(fr_res, st_res) if (len(fr_res) > 5 and len(st_res) > 5) else (0.0, 1.0)

    # 4. XJTU_NCM & CALCE_LCO: Confirm zero paid quick tests (passive telemetry only)
    for cname, n_c in [("XJTU_NCM", 55), ("CALCE_LCO", 18)]:
        summary_rows.append(
            {
                "cohort": cname,
                "action_ontology": f"{cname}_passive_telemetry_only",
                "measurement_type": "passive_operational_free",
                "n_cells": n_c,
                "n_rows": 0,
                "availability_rate": 0.0,
                "repeatability_sd_rel_median": float("nan"),
                "oof_rmse": float("nan"),
                "oof_mae": float("nan"),
                "oof_bias": float("nan"),
                "duration_hr": 0.0,
                "unit_cost": 0.0,
            }
        )

    sum_df = pd.DataFrame(summary_rows)
    strat_df = pd.DataFrame(strat_rows)
    sum_df.to_csv(out_dir / "gate_b_measurement_validation.csv", index=False)
    strat_df.to_csv(out_dir / "gate_b_repeatability_and_stratification.csv", index=False)
    return {
        "summary": summary_rows,
        "ju325_repeatability_healthy_vs_aged_p": float(p_rep),
        "nasa_fresh_vs_stale_eis_p": float(p_eis_fresh),
    }


if __name__ == "__main__":
    import json
    res = run_gate_b_measurement_validation(Path(__file__).resolve().parents[2])
    print(json.dumps({"ju325_rep_p": res["ju325_repeatability_healthy_vs_aged_p"], "nasa_fresh_p": res["nasa_fresh_vs_stale_eis_p"]}, indent=2))
    print(pd.DataFrame(res["summary"]).to_string(index=False))
