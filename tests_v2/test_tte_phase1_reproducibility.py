"""Phase 0/1 Automated Reproducibility, Provenance, Unit, Causality, and Split Disjointness Tests."""
from __future__ import annotations

import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

from src_v2.ingest.mit_cleaned_445mb import MIT_PROHIBITED_LEAK_COLS, compute_consecutive_eol_cycle
from src_v2.ingest.mit_hdf5 import check_mit_availability
from src_v2.scheduling_v2.manifest_and_data import (
    _causal_fill,
    build_xjtu_calce_trajectories_for_split,
    load_ju325_honest,
    load_mit_charge_quick,
    load_nasa_clean,
    load_raw_xjtu_or_calce_base_df,
)
from src_v2.tte_experiments.phase1_data_audit import (
    MIT_MATR_OFFICIAL_FILES,
    _cell_disjoint_folds,
    download_mit_from_matr,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TTEPhase1ReproducibilityTests(unittest.TestCase):
    def test_phase0_frozen_config_integrity(self) -> None:
        cfg_path = PROJECT_ROOT / "configs_v2" / "tte_experiments" / "TTE_EXPERIMENT_CONFIG.json"
        self.assertTrue(cfg_path.exists(), f"Missing frozen Phase 0 config: {cfg_path}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        self.assertEqual(len(cfg["estimators"]), 4)
        self.assertEqual(len(cfg["primary_policies"]), 5)
        self.assertIn("random_train_calibrated", cfg["primary_policies"])
        self.assertGreaterEqual(cfg["n_random_seeds_phase2"], 30)
        self.assertGreaterEqual(cfg["n_bootstrap_resamples"], 3000)

        cohorts = cfg["cohorts_unpooled"]
        self.assertEqual(cohorts["JU325_JOULE_RPT"]["h_crit"], 0.80)
        self.assertEqual(cohorts["MIT_CHARGE_QUICK"]["h_crit"], 0.80)
        self.assertEqual(cohorts["NASA_PCOE"]["h_crit"], 0.80)
        self.assertEqual(cohorts["CALCE_LCO"]["h_crit"], 0.80)
        self.assertEqual(cohorts["XJTU_NCM"]["h_crit"], 0.85)

        for k, v in cfg["anti_leakage_rules"].items():
            self.assertTrue(v, msg=f"Anti-leakage rule {k} must be True")

    def test_step13_causal_fill_eol_units_and_fold_disjointness(self) -> None:
        # Causal fill future perturbation invariance
        a = np.array([np.nan, 0.015, np.nan, 0.03, 0.05])
        b = np.array([np.nan, 0.015, np.nan, 0.99, 9.99])
        np.testing.assert_allclose(_causal_fill(a, 0.0)[:3], _causal_fill(b, 0.0)[:3])

        # Threshold separation 0.80 vs 0.85 consecutive EOL
        cycs = np.arange(1, 11, dtype=float)
        soh = np.array([1.0, 0.96, 0.91, 0.85, 0.84, 0.84, 0.83, 0.82, 0.79, 0.81])
        hit85, c85 = compute_consecutive_eol_cycle(cycs, soh, threshold=0.85, consec=5)
        hit80, _ = compute_consecutive_eol_cycle(cycs, soh, threshold=0.80, consec=2)
        self.assertTrue(hit85)
        self.assertEqual(c85, 4.0)
        self.assertFalse(hit80)

        # Deterministic cell-disjoint folds
        cids = [f"CELL_{i:03d}" for i in range(55)]
        f1 = _cell_disjoint_folds(cids, n_splits=5, seed=42)
        f2 = _cell_disjoint_folds(cids, n_splits=5, seed=42)
        self.assertEqual(f1, f2)
        self.assertEqual(sum(x["n_test"] for x in f1), 55)
        for fold in f1:
            self.assertEqual(fold["overlap_count"], 0)

    def test_mit_provenance_endpoints_and_downloader_dry_run(self) -> None:
        self.assertEqual(len(MIT_MATR_OFFICIAL_FILES), 4)
        for url, fn in MIT_MATR_OFFICIAL_FILES:
            self.assertTrue(url.startswith("https://data.matr.io/1/"))
            self.assertTrue(fn.endswith(".mat"))
        dry = download_mit_from_matr(PROJECT_ROOT / "tmp" / "mit_dry_test", dry_run=True)
        self.assertEqual(len(dry), 4)
        self.assertTrue(all(d["status"] == "DRY_RUN_READY" for d in dry))

        # Verify availability guard on synthetic empty root never claims AVAILABLE
        av = check_mit_availability(PROJECT_ROOT / "nonexistent_data_root", PROJECT_ROOT)
        self.assertEqual(av.status, "BLOCKED_MISSING_CANONICAL_ARCHIVE")
        self.assertFalse(av.canonical_archive_present)

    def test_materialized_data_v2_reproducibility_invariants(self) -> None:
        data_dir = PROJECT_ROOT / "data_v2"
        req = ["a2_mit_cleaned.parquet", "a2_ju325_rpt.parquet", "a2_nasa_cycles.parquet", "event_segments.parquet"]
        if not all((data_dir / f).exists() and (data_dir / f).stat().st_size > 1000 for f in req):
            self.skipTest("data_v2 parquet files not materialized in CI environment")

        mit_df = pd.read_parquet(data_dir / "a2_mit_cleaned.parquet")
        for leak_col in MIT_PROHIBITED_LEAK_COLS:
            self.assertNotIn(leak_col, mit_df.columns)
        self.assertEqual(int(mit_df.duplicated(["physical_cell_id", "cycle_index"]).sum()), 0)

        nasa_df = pd.read_parquet(data_dir / "a2_nasa_cycles.parquet")
        pre_eis = nasa_df["eis_age_cycles"] == -1
        self.assertTrue((~nasa_df.loc[pre_eis, "eis_fresh_at_step"]).all())
        self.assertTrue(nasa_df.loc[pre_eis, "eis_age_hours"].isna().all())
        self.assertTrue((nasa_df.loc[~pre_eis, "eis_age_hours"] >= 0.0).all())

        cohorts = {
            "JU325_JOULE_RPT": load_ju325_honest(data_dir),
            "MIT_CHARGE_QUICK": load_mit_charge_quick(data_dir),
            "NASA_PCOE": load_nasa_clean(data_dir),
            "XJTU_NCM": build_xjtu_calce_trajectories_for_split(load_raw_xjtu_or_calce_base_df("XJTU", data_dir), "XJTU"),
            "CALCE_LCO": build_xjtu_calce_trajectories_for_split(load_raw_xjtu_or_calce_base_df("CALCE", data_dir), "CALCE"),
        }
        for cname, trs in cohorts.items():
            cids = [tr.physical_cell_id for tr in trs]
            self.assertEqual(len(cids), len(set(cids)), msg=f"Duplicate cell ID in {cname}")
            for tr in trs:
                self.assertTrue(np.all(np.diff(tr.t_steps) > 0), msg=f"Non-monotonic steps in {cname}:{tr.physical_cell_id}")
                self.assertTrue(np.all(np.diff(tr.elapsed_days) >= -1e-9), msg=f"Non-monotonic days in {cname}:{tr.physical_cell_id}")
                self.assertTrue(np.all(np.isfinite(tr.h_true)), msg=f"Non-finite SOH in {cname}:{tr.physical_cell_id}")
            folds = _cell_disjoint_folds(cids, n_splits=5, seed=42)
            self.assertTrue(all(f["overlap_count"] == 0 for f in folds))


if __name__ == "__main__":
    unittest.main()
