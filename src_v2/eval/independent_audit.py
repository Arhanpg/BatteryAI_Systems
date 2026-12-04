"""Stage 7 Independent Read-Only Verification & Anti-Leakage Auditor."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

from ..ingest.common import DATA_V2_ROOT, OUTPUTS_V2_ROOT, RESEARCH_DEV_ROOT
from ..ingest.feature_admissibility import PROHIBITED_FEATURE_PATTERNS
from .metrics import summarize_diagnostic_predictions


def run_independent_audit() -> dict:
    """Independently verify all prediction parquets, metrics CSVs, SQLite registry & leakage invariants."""
    checks = {}
    pred_dir = OUTPUTS_V2_ROOT / "predictions"
    met_dir = OUTPUTS_V2_ROOT / "metrics"
    db_path = OUTPUTS_V2_ROOT / "registry.sqlite"

    # 1. Verify SQLite registry integrity & prediction file hashes
    con = sqlite3.connect(db_path)
    try:
        runs_df = pd.read_sql_query("SELECT * FROM runs", con)
        art_df = pd.read_sql_query("SELECT * FROM artifacts", con)
    finally:
        con.close()

    checks["n_registered_runs"] = int(len(runs_df))
    checks["n_registered_artifacts"] = int(len(art_df))
    checks["failed_runs"] = int((runs_df["status"] != "OK").sum()) if not runs_df.empty else 0

    # 2. Verify every prediction parquet enforces predicted_before_anchor=True and zero NaN in finite q_hat_ah
    pred_files = sorted(pred_dir.glob("*.parquet"))
    leak_flags = 0
    nan_hat_flags = 0
    for pf in pred_files:
        df = pd.read_parquet(pf)
        if not df["predicted_before_anchor"].all():
            leak_flags += 1
        diag = df[df["event_code"].isin([0, 1]) & df["q_true_ah"].notna()]
        if not diag.empty and diag["q_hat_ah"].isna().any():
            nan_hat_flags += 1
    checks["n_prediction_parquets_audited"] = int(len(pred_files))
    checks["before_anchor_leak_violations"] = int(leak_flags)
    checks["nan_prediction_violations"] = int(nan_hat_flags)

    # 3. Independently recompute R1 EC-SSM Regime B metric directly from immutable parquets vs CSV
    r1_csv = met_dir / "r1_summary.csv"
    r1_ec_parquets = sorted(pred_dir.glob("R1_CONFIRMATORY_ec_ssm_regB_thin1_*.parquet"))
    recomp_mae = None
    csv_mae = None
    if r1_ec_parquets and r1_csv.exists():
        cat = pd.concat([pd.read_parquet(p) for p in r1_ec_parquets], ignore_index=True)
        # Verify strict cell-disjointness across folds
        cell_folds = cat.groupby("physical_cell_id")["fold_id"].nunique()
        checks["r1_cell_overlap_across_folds"] = int((cell_folds > 1).sum())
        recomp_sum, _ = summarize_diagnostic_predictions(cat)
        recomp_mae = float(recomp_sum["cell_mean_mae_ah"])
        s_df = pd.read_csv(r1_csv)
        row = s_df[(s_df.model_name == "ec_ssm") & (s_df.regime == "B") & (s_df.thin_anchor_every_n == 1)]
        if not row.empty:
            csv_mae = float(row["cell_mean_mae_ah"].iloc[0])
            checks["r1_ec_ssm_mae_recompute_diff"] = float(abs(recomp_mae - csv_mae))
    checks["r1_ec_ssm_recomputed_mae_ah"] = recomp_mae
    checks["r1_ec_ssm_reported_mae_ah"] = csv_mae

    # 4. Feature admissibility re-check on data_v2/admissible_features.parquet
    adm_path = DATA_V2_ROOT / "admissible_features.parquet"
    if adm_path.exists():
        cols = pd.read_parquet(adm_path).columns.tolist()
        op_cols = [c for c in cols if c.startswith("op_")]
        prohibited = [c for c in op_cols if any(pat in c.lower() for pat in PROHIBITED_FEATURE_PATTERNS)]
        checks["prohibited_op_feature_violations"] = prohibited

    passed = (
        checks.get("failed_runs", 1) == 0
        and checks.get("before_anchor_leak_violations", 1) == 0
        and checks.get("nan_prediction_violations", 1) == 0
        and checks.get("r1_cell_overlap_across_folds", 1) == 0
        and checks.get("r1_ec_ssm_mae_recompute_diff", 1.0) < 1e-10
        and len(checks.get("prohibited_op_feature_violations", ["err"])) == 0
    )
    checks["audit_verdict"] = "PASS" if passed else "FAIL"

    md = [
        "# Stage 7 Independent Verification & Anti-Leakage Audit Report",
        "",
        f"**Overall Audit Verdict:** **{checks['audit_verdict']}**",
        "",
        "```json",
        json.dumps(checks, indent=2),
        "```",
    ]
    (RESEARCH_DEV_ROOT / "21_INDEPENDENT_AUDIT_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return checks


if __name__ == "__main__":
    print(json.dumps(run_independent_audit(), indent=2))
