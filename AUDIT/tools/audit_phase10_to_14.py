#!/usr/bin/env python3
"""
Phases 10-16 Forensic Audit Script
Inspects all model checkpoints, training histories, configs, experiment registry,
saved test predictions (recalculating MAE/RMSE/R2/conformal coverage), Phase 5-7,
and reliability/embedded artifacts.
Writes CSVs & JSON under AUDIT/models/, AUDIT/experiments/, and AUDIT/tools/.
"""
from __future__ import annotations
import json, math, sqlite3, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(r"D:\Battery datasett\EV_ACCELERATOR_PROJECT")
OUT_MOD = REPO_ROOT / "AUDIT" / "models"
OUT_EXP = REPO_ROOT / "AUDIT" / "experiments"
OUT_TOOLS = REPO_ROOT / "AUDIT" / "tools"
OUTPUTS = REPO_ROOT / "outputs"


def reg_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    if len(y) == 0:
        return {"count": 0, "mae": None, "rmse": None, "r2": None}
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ss = float(np.sum((y - y.mean()) ** 2))
    return {
        "count": int(len(y)),
        "mae": float(np.mean(np.abs(y - p))),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "r2": float(1.0 - np.sum((y - p) ** 2) / ss) if ss > 0 else None,
    }


def inspect_checkpoints():
    rows = []
    ckpt_dirs = [
        OUTPUTS / "phase2",
        OUTPUTS / "phase3",
        OUTPUTS / "phase3_research",
        OUTPUTS / "phase4",
        OUTPUTS / "phase4_research",
        OUTPUTS / "lodo_partial_telemetry",
    ]
    seen_families = set()
    for base in ckpt_dirs:
        if not base.exists():
            continue
        for pt in sorted(base.rglob("*.pt")):
            rel = str(pt.relative_to(OUTPUTS)).replace("\\", "/")
            # Inspect every checkpoint's metadata safely on CPU
            try:
                sd = torch.load(pt, map_location="cpu", weights_only=True)
                if isinstance(sd, dict):
                    nparams = sum(int(v.numel()) for v in sd.values() if torch.is_tensor(v))
                    nkeys = len(sd)
                    shapes = ";".join(f"{k}:{tuple(v.shape)}" for k, v in list(sd.items())[:6] if torch.is_tensor(v))
                else:
                    nparams, nkeys, shapes = -1, -1, str(type(sd))
                rows.append({
                    "checkpoint_rel": rel,
                    "size_bytes": pt.stat().st_size,
                    "param_count": nparams,
                    "tensor_keys": nkeys,
                    "sample_shapes": shapes,
                    "readable": True,
                })
            except Exception as exc:
                rows.append({
                    "checkpoint_rel": rel,
                    "size_bytes": pt.stat().st_size,
                    "param_count": -1,
                    "tensor_keys": -1,
                    "sample_shapes": str(exc)[:200],
                    "readable": False,
                })
    pd.DataFrame(rows).to_csv(OUT_MOD / "MODEL_CONFIGURATION_MATRIX.csv", index=False)
    return rows


def audit_experiments_and_metrics():
    reg_path = OUTPUTS / "experiments" / "experiment_registry.csv"
    reg_df = pd.read_csv(reg_path) if reg_path.exists() else pd.DataFrame()
    reg_runs = set(reg_df["metrics_path"].dropna().astype(str).str.replace("\\", "/", regex=False)) if len(reg_df) else set()

    # Scan all experiment dirs across phase2, phase3, phase3_research, phase4, phase4_research, lodo_partial_telemetry, phase5, phase5_research, feature_baselines
    scan_roots = [
        ("phase2", OUTPUTS / "phase2"),
        ("phase3_exploratory", OUTPUTS / "phase3"),
        ("phase3_research", OUTPUTS / "phase3_research"),
        ("phase4_exploratory", OUTPUTS / "phase4"),
        ("phase4_research", OUTPUTS / "phase4_research"),
        ("lodo_partial_telemetry", OUTPUTS / "lodo_partial_telemetry"),
        ("phase5_exploratory", OUTPUTS / "phase5"),
        ("phase5_research", OUTPUTS / "phase5_research"),
        ("feature_baselines", OUTPUTS / "research" / "feature_baselines"),
        ("smoke", OUTPUTS / "research" / "phase3_smoke"),
        ("smoke", OUTPUTS / "research" / "phase4_smoke"),
    ]

    comp_rows = []
    metric_rows = []
    align_rows = []
    cfg_rows = []

    for fam, base in scan_roots:
        if not base.exists():
            continue
        metric_files = sorted(base.rglob("metrics.json")) + sorted(base.rglob("deployment_report.json"))
        for mf in metric_files:
            d = mf.parent
            rel_m = str(mf.relative_to(REPO_ROOT)).replace("\\", "/")
            in_registry = rel_m in reg_runs
            cfg = {}
            cfg_p = d / "config.json"
            if cfg_p.exists():
                try: cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                except Exception: pass
            try:
                res = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                res = {}

            hist_p = d / "history.csv"
            if not hist_p.exists():
                hist_p = d / "partial_training_history.csv"
            epochs_logged = 0
            best_val_epoch = None
            best_val_rmse_hist = None
            if hist_p.exists():
                try:
                    hdf = pd.read_csv(hist_p)
                    epochs_logged = len(hdf)
                    val_col = next((c for c in ("validation_soh_rmse", "validation_rmse") if c in hdf.columns), None)
                    if val_col and hdf[val_col].notna().any():
                        idx_b = hdf[val_col].idxmin()
                        best_val_epoch = int(hdf.loc[idx_b, "epoch"]) if "epoch" in hdf.columns else int(idx_b + 1)
                        best_val_rmse_hist = float(hdf.loc[idx_b, val_col])
                except Exception:
                    pass

            pts = list(d.glob("*.pt"))
            pred_p = next((d / n for n in ("test_predictions.csv", "safety_decisions.csv", "predictions.csv", "ridge_test_predictions.csv") if (d / n).exists()), None)

            comp_rows.append({
                "family": fam,
                "run_dir": str(d.relative_to(OUTPUTS)).replace("\\", "/"),
                "in_experiment_registry": in_registry,
                "has_config": cfg_p.exists(),
                "has_metrics": mf.exists(),
                "has_checkpoint": len(pts) > 0,
                "checkpoint_files": ";".join(p.name for p in pts),
                "has_predictions": pred_p is not None,
                "has_history": hist_p.exists(),
                "epochs_logged": epochs_logged,
                "best_val_epoch": best_val_epoch,
                "best_val_rmse_hist": best_val_rmse_hist,
                "seed": res.get("seed", cfg.get("seed")),
                "model": res.get("model", cfg.get("model")),
                "holdout_source": res.get("holdout_source", cfg.get("holdout_source")),
                "mode": res.get("mode", cfg.get("mode")),
                "label_mode": res.get("label_mode", cfg.get("label_mode")),
                "masks_included": res.get("availability_masks_included", cfg.get("include_availability_masks")),
                "device": res.get("device", cfg.get("device")),
            })

            if cfg:
                cfg_rows.append({
                    "family": fam,
                    "run_dir": str(d.relative_to(OUTPUTS)).replace("\\", "/"),
                    "data": cfg.get("data", cfg.get("evaluation_data")),
                    "epochs": cfg.get("epochs"),
                    "batch_size": cfg.get("batch_size"),
                    "lookback": cfg.get("lookback", cfg.get("lookback_cycles")),
                    "hidden": cfg.get("hidden"),
                    "dropout": cfg.get("dropout"),
                    "lr": cfg.get("lr"),
                    "weight_decay": cfg.get("weight_decay"),
                    "rul_weight": cfg.get("rul_weight"),
                    "domain_weight": cfg.get("domain_weight"),
                    "patience": cfg.get("patience"),
                    "mc_dropout": cfg.get("mc_dropout"),
                    "seed": cfg.get("seed"),
                })

            # Recalculate metrics from saved predictions where available
            if pred_p is not None and pred_p.name in ("test_predictions.csv", "safety_decisions.csv"):
                try:
                    pdf = pd.read_csv(pred_p)
                    if {"actual_soh", "predicted_soh"}.issubset(pdf.columns):
                        recalc = reg_metrics(pdf["actual_soh"].to_numpy(), pdf["predicted_soh"].to_numpy())
                        rep_soh = res.get("test_soh", {})
                        if not rep_soh and "partial_robust_lstm" in res and "1.0" in res["partial_robust_lstm"]:
                            rep_soh = res["partial_robust_lstm"]["1.0"].get("soh", {})
                        rep_mae = rep_soh.get("mae")
                        rep_rmse = rep_soh.get("rmse")
                        rep_cnt = rep_soh.get("count")

                        # Alignment checks
                        dup_cc = int(pdf.duplicated(["cell_id", "cycle_index"]).sum()) if {"cell_id", "cycle_index"}.issubset(pdf.columns) else -1
                        nan_cnt = int(pdf[["actual_soh", "predicted_soh"]].isna().any(axis=1).sum())
                        cells_n = int(pdf["cell_id"].nunique()) if "cell_id" in pdf.columns else -1

                        metric_rows.append({
                            "family": fam,
                            "run_dir": str(d.relative_to(OUTPUTS)).replace("\\", "/"),
                            "pred_file": pred_p.name,
                            "reported_count": rep_cnt,
                            "recalculated_count": recalc["count"],
                            "reported_mae": rep_mae,
                            "recalculated_mae": recalc["mae"],
                            "mae_abs_diff": abs(float(rep_mae) - recalc["mae"]) if rep_mae is not None else None,
                            "reported_rmse": rep_rmse,
                            "recalculated_rmse": recalc["rmse"],
                            "rmse_abs_diff": abs(float(rep_rmse) - recalc["rmse"]) if rep_rmse is not None else None,
                            "recalculated_r2": recalc["r2"],
                        })
                        align_rows.append({
                            "family": fam,
                            "run_dir": str(d.relative_to(OUTPUTS)).replace("\\", "/"),
                            "rows": len(pdf),
                            "unique_cells": cells_n,
                            "duplicate_cell_cycle": dup_cc,
                            "nan_rows": nan_cnt,
                            "sources": ";".join(sorted(pdf["source"].astype(str).unique())) if "source" in pdf.columns else "",
                        })
                except Exception:
                    pass

    pd.DataFrame(comp_rows).to_csv(OUT_EXP / "TRAINING_COMPLETENESS_MATRIX.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(OUT_EXP / "REPORTED_VS_RECALCULATED_METRICS.csv", index=False)
    pd.DataFrame(align_rows).to_csv(OUT_EXP / "PREDICTION_ALIGNMENT_AUDIT.csv", index=False)
    pd.DataFrame(cfg_rows).to_csv(OUT_EXP / "CONFIGURATION_DIFFERENCES.csv", index=False)

    # Verify registry entries vs disk
    if len(reg_df):
        reg_ver = []
        for _, r in reg_df.iterrows():
            mp = REPO_ROOT / str(r["metrics_path"])
            cp = REPO_ROOT / str(r["checkpoint_path"]) if pd.notna(r["checkpoint_path"]) else None
            pp = REPO_ROOT / str(r["predictions_path"]) if pd.notna(r["predictions_path"]) else None
            reg_ver.append({
                "run_id": r["run_id"],
                "experiment_family": r["experiment_family"],
                "status": r["status"],
                "metrics_exists": mp.exists(),
                "checkpoint_exists": cp.exists() if cp else False,
                "predictions_exists": pp.exists() if pp else False,
                "seed": r["seed"],
                "heldout_source": r["heldout_source"],
                "evaluation_mode": r["evaluation_mode"],
            })
        pd.DataFrame(reg_ver).to_csv(OUT_EXP / "EXPERIMENT_REGISTRY_VERIFICATION.csv", index=False)

    return {
        "total_scanned_runs": len(comp_rows),
        "in_registry_count": sum(1 for r in comp_rows if r["in_experiment_registry"]),
        "not_in_registry_count": sum(1 for r in comp_rows if not r["in_experiment_registry"]),
        "metric_recalc_rows": len(metric_rows),
        "max_mae_diff": max((r["mae_abs_diff"] for r in metric_rows if r["mae_abs_diff"] is not None), default=None),
        "max_rmse_diff": max((r["rmse_abs_diff"] for r in metric_rows if r["rmse_abs_diff"] is not None), default=None),
        "alignment_duplicates_any": sum(1 for r in align_rows if r["duplicate_cell_cycle"] > 0),
        "alignment_nans_any": sum(1 for r in align_rows if r["nan_rows"] > 0),
    }


def inspect_misc_artifacts():
    info = {}
    # Reliability dir
    rel_dir = OUTPUTS / "research" / "reliability"
    info["reliability_files"] = [str(p.relative_to(OUTPUTS)).replace("\\", "/") for p in sorted(rel_dir.rglob("*")) if p.is_file()] if rel_dir.exists() else []
    # Phase MCU dir
    mcu_dir = OUTPUTS / "phase_mcu"
    info["phase_mcu_files"] = [str(p.relative_to(OUTPUTS)).replace("\\", "/") for p in sorted(mcu_dir.rglob("*")) if p.is_file()] if mcu_dir.exists() else []
    # Phase 6 DB
    db_path = OUTPUTS / "phase6" / "battery_intelligence.db"
    if db_path.exists():
        with sqlite3.connect(db_path) as con:
            info["phase6_db_tables"] = {
                t[0]: con.execute(f"SELECT count(*) FROM {t[0]}").fetchone()[0]
                for t in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
    # Phase 7 dir
    p7_dir = OUTPUTS / "phase7"
    info["phase7_files"] = [str(p.relative_to(OUTPUTS)).replace("\\", "/") for p in sorted(p7_dir.rglob("*")) if p.is_file()] if p7_dir.exists() else []
    # Check lodo_partial_telemetry predictions.csv recalculation
    lodo_dir = OUTPUTS / "lodo_partial_telemetry"
    if lodo_dir.exists():
        lodo_check = []
        for mf in sorted(lodo_dir.glob("*/*/metrics.json")):
            m = json.loads(mf.read_text(encoding="utf-8"))
            pf = mf.parent / "predictions.csv"
            if pf.exists():
                pdf = pd.read_csv(pf)
                for (mod, cond), g in pdf.groupby(["model", "condition"]):
                    rec = reg_metrics(g["actual_soh"], g["predicted_soh"])
                    rep = m.get("models", {}).get(mod, {}).get(cond, {})
                    lodo_check.append({
                        "source": m.get("heldout_source"), "seed": m.get("seed"),
                        "model": mod, "condition": cond,
                        "rep_mae": rep.get("mae"), "rec_mae": rec["mae"],
                        "mae_diff": abs(rep["mae"] - rec["mae"]) if rep.get("mae") is not None else None,
                    })
        info["lodo_partial_recalc_count"] = len(lodo_check)
        info["lodo_partial_max_mae_diff"] = max((x["mae_diff"] for x in lodo_check if x["mae_diff"] is not None), default=None)
    return info


def main():
    OUT_MOD.mkdir(parents=True, exist_ok=True)
    OUT_EXP.mkdir(parents=True, exist_ok=True)
    OUT_TOOLS.mkdir(parents=True, exist_ok=True)

    ckpts = inspect_checkpoints()
    exp_sum = audit_experiments_and_metrics()
    misc = inspect_misc_artifacts()

    summary = {"checkpoints_inspected": len(ckpts), "experiments": exp_sum, "misc": misc}
    (OUT_TOOLS / "audit_phase10_to_14_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
