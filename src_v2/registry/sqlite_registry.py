"""SQLite experiment registry & immutable prediction parquet persistence for Stage 3-7."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
from typing import Any

import pandas as pd

from ..ingest.common import PROJECT_ROOT, OUTPUTS_V2_ROOT, utc_now_iso


PREDICTION_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "run_id",
    "model_name",
    "regime",
    "fold_id",
    "physical_cell_id",
    "source_family",
    "source_batch",
    "cycle_index",
    "event_seq_index",
    "event_code",
    "cum_ah_dis_ah",
    "q_true_ah",
    "q_hat_ah",
    "q_hat_std_ah",
    "p_filter_var",
    "epistemic_var",
    "q_ref0_ah",
    "soh_true",
    "soh_hat",
    "r_hat",
    "eta_hat",
    "predicted_before_anchor",
)


def get_git_head() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "UNKNOWN"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_prediction_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    missing = [c for c in PREDICTION_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required prediction parquet columns: {missing}")
    return out[list(PREDICTION_COLUMNS)]


class ExperimentRegistry:
    """Thread/process-safe SQLite registry for preregistered v2 runs & immutable artifacts."""

    def __init__(self, root: Path = OUTPUTS_V2_ROOT) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "predictions").mkdir(parents=True, exist_ok=True)
        (self.root / "metrics").mkdir(parents=True, exist_ok=True)
        (self.root / "figures").mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "registry.sqlite"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=30.0)

    def _init_db(self) -> None:
        con = self._connect()
        try:
            with con:
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS runs (
                        run_id TEXT PRIMARY KEY,
                        created_at_utc TEXT NOT NULL,
                        experiment_id TEXT NOT NULL,
                        model_name TEXT NOT NULL,
                        regime TEXT NOT NULL,
                        fold_id TEXT NOT NULL,
                        seed INTEGER NOT NULL,
                        config_hash TEXT NOT NULL,
                        git_commit TEXT NOT NULL,
                        status TEXT NOT NULL,
                        n_params INTEGER,
                        train_time_s REAL,
                        notes TEXT
                    )
                    """
                )
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS metrics (
                        run_id TEXT NOT NULL,
                        metric_name TEXT NOT NULL,
                        metric_value REAL,
                        PRIMARY KEY (run_id, metric_name)
                    )
                    """
                )
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS artifacts (
                        run_id TEXT NOT NULL,
                        artifact_type TEXT NOT NULL,
                        artifact_path TEXT NOT NULL,
                        sha256 TEXT NOT NULL,
                        PRIMARY KEY (run_id, artifact_type, artifact_path)
                    )
                    """
                )
        finally:
            con.close()

    def log_run(
        self,
        run_id: str,
        experiment_id: str,
        model_name: str,
        regime: str,
        fold_id: str,
        seed: int,
        config: dict[str, Any],
        status: str,
        metrics: dict[str, float],
        predictions_df: pd.DataFrame | None = None,
        n_params: int | None = None,
        train_time_s: float | None = None,
        notes: str = "",
    ) -> Path | None:
        cfg_json = json.dumps(config, sort_keys=True, default=str)
        cfg_hash = hashlib.sha256(cfg_json.encode("utf-8")).hexdigest()[:16]
        git_commit = get_git_head()
        now = utc_now_iso()

        pred_path: Path | None = None
        if predictions_df is not None:
            clean_df = ensure_prediction_schema(predictions_df)
            pred_path = self.root / "predictions" / f"{run_id}.parquet"
            clean_df.to_parquet(pred_path, index=False)

        con = self._connect()
        try:
            with con:
                con.execute(
                    """
                    INSERT OR REPLACE INTO runs
                    (run_id, created_at_utc, experiment_id, model_name, regime, fold_id, seed, config_hash, git_commit, status, n_params, train_time_s, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (run_id, now, experiment_id, model_name, regime, fold_id, int(seed), cfg_hash, git_commit, status, n_params, train_time_s, notes),
                )
                for k, v in metrics.items():
                    val = None if (v is None or not pd.notna(v)) else float(v)
                    con.execute(
                        "INSERT OR REPLACE INTO metrics (run_id, metric_name, metric_value) VALUES (?, ?, ?)",
                        (run_id, str(k), val),
                    )
                if pred_path is not None and pred_path.exists():
                    try:
                        rel_p = str(pred_path.relative_to(PROJECT_ROOT))
                    except ValueError:
                        rel_p = str(pred_path)
                    con.execute(
                        "INSERT OR REPLACE INTO artifacts (run_id, artifact_type, artifact_path, sha256) VALUES (?, ?, ?, ?)",
                        (run_id, "predictions_parquet", rel_p, sha256_file(pred_path)),
                    )
        finally:
            con.close()
        return pred_path
