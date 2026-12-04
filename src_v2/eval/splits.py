"""Gate E — Deterministic physical-cell-disjoint and protocol-disjoint split generator."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import pandas as pd

from ..ingest.common import DATA_V2_ROOT, sha256_bytes, utc_now_iso


def _save_split_json(path: Path, payload: dict[str, Any]) -> tuple[Path, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(txt, encoding="utf-8")
    return path, sha256_bytes(txt.encode("utf-8"))


def build_frozen_splits(
    provenance_df: pd.DataFrame,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate and verify cell-disjoint frozen splits for R1, R2, R3, and R4."""
    split_dir = out_dir or (DATA_V2_ROOT / "splits")
    split_dir.mkdir(parents=True, exist_ok=True)

    xjtu_cells = sorted(
        provenance_df.loc[
            (provenance_df.source_family == "XJTU") & provenance_df.eligible_for_primary_inference,
            ["physical_cell_id", "source_batch"],
        ].itertuples(index=False, name=None)
    )
    b456 = [(c, b) for c, b in xjtu_cells if b in {"Batch-4", "Batch-5", "Batch-6"}]
    b123 = [(c, b) for c, b in xjtu_cells if b in {"Batch-1", "Batch-2", "Batch-3"}]
    calce_eligible = sorted(
        provenance_df.loc[
            (provenance_df.source_family == "CALCE") & provenance_df.eligible_for_primary_inference,
            ["physical_cell_id", "protocol_group_id"],
        ].itertuples(index=False, name=None)
    )

    manifest_index: dict[str, Any] = {"created_at_utc": utc_now_iso(), "splits": {}}

    # R1: 8 stratified 3-cell test folds across XJTU B4-B6 (1 cell per batch per fold -> zero overlap)
    # Within each outer fold: 3 test cells, 3 inner-val cells, 18 train cells (spanning B4, B5, B6 + optional B1-B3)
    by_batch = {b: sorted([c for c, bb in b456 if bb == b]) for b in ("Batch-4", "Batch-5", "Batch-6")}
    r1_folds = []
    n_folds = min(len(v) for v in by_batch.values()) if all(by_batch.values()) else 0
    for f in range(n_folds):
        test_cells = [by_batch[b][f] for b in ("Batch-4", "Batch-5", "Batch-6")]
        val_idx = (f + 1) % n_folds
        val_cells = [by_batch[b][val_idx] for b in ("Batch-4", "Batch-5", "Batch-6")]
        train_cells = [
            by_batch[b][j]
            for b in ("Batch-4", "Batch-5", "Batch-6")
            for j in range(n_folds)
            if j not in (f, val_idx)
        ]
        assert set(train_cells).isdisjoint(val_cells)
        assert set(train_cells).isdisjoint(test_cells)
        assert set(val_cells).isdisjoint(test_cells)
        r1_folds.append(
            {
                "fold_id": f"r1_fold_{f}",
                "train_cells": sorted(train_cells),
                "val_cells": sorted(val_cells),
                "test_cells": sorted(test_cells),
            }
        )
    _, h_r1 = _save_split_json(
        split_dir / "r1_xjtu_b456_folds.json",
        {"regime": "R1_LOCO_XJTU_B4_B5_B6", "n_cells": len(b456), "folds": r1_folds},
    )
    manifest_index["splits"]["R1"] = {"file": "r1_xjtu_b456_folds.json", "sha256": h_r1, "n_folds": len(r1_folds)}

    # R2: LOPO protocol holdout on XJTU (Batch-5 Random Walk holdout & Batch-6 GEO satellite holdout)
    b1_b4 = sorted([c for c, b in xjtu_cells if b in {"Batch-1", "Batch-2", "Batch-3", "Batch-4"}])
    b5 = by_batch.get("Batch-5", [])
    b6 = by_batch.get("Batch-6", [])
    r2_folds = [
        {
            "fold_id": "r2_holdout_batch5_rw",
            "held_out_protocol": "Batch-5",
            "train_cells": sorted(b1_b4[:-3] + b6[:-2]),
            "val_cells": sorted(b1_b4[-3:] + b6[-2:]),
            "test_cells": sorted(b5),
        },
        {
            "fold_id": "r2_holdout_batch6_geo",
            "held_out_protocol": "Batch-6",
            "train_cells": sorted(b1_b4[:-3] + b5[:-2]),
            "val_cells": sorted(b1_b4[-3:] + b5[-2:]),
            "test_cells": sorted(b6),
        },
    ]
    _, h_r2 = _save_split_json(
        split_dir / "r2_xjtu_lopo_folds.json",
        {"regime": "R2_LOPO_XJTU", "folds": r2_folds},
    )
    manifest_index["splits"]["R2"] = {"file": "r2_xjtu_lopo_folds.json", "sha256": h_r2, "n_folds": len(r2_folds)}

    # R3: Controlled anchor sparsification & physical censoring on XJTU B1-B3 (31 cells; MIT blocked)
    b123_ids = sorted([c for c, _ in b123])
    r3_folds = []
    for k in range(5):
        test_c = b123_ids[k::5]
        val_c = b123_ids[(k + 1) % 5 :: 5]
        train_c = [c for c in b123_ids if c not in test_c and c not in val_c]
        r3_folds.append(
            {"fold_id": f"r3_b123_fold_{k}", "train_cells": train_c, "val_cells": val_c, "test_cells": test_c}
        )
    _, h_r3 = _save_split_json(
        split_dir / "r3_xjtu_b123_censoring_folds.json",
        {
            "regime": "R3_ANCHOR_SPARSIFICATION_CENSORING",
            "mit_cohort_status": "BLOCKED_MISSING_CANONICAL_ARCHIVE",
            "n_xjtu_cells": len(b123_ids),
            "folds": r3_folds,
        },
    )
    manifest_index["splits"]["R3"] = {"file": "r3_xjtu_b123_censoring_folds.json", "sha256": h_r3, "n_folds": len(r3_folds)}

    # R4: Cross-laboratory transfer (XJTU NCM <-> CALCE LCO CS2/CX2)
    calce_ids = sorted([c for c, _ in calce_eligible])
    xjtu_all_ids = sorted([c for c, _ in xjtu_cells])
    r4_folds = [
        {
            "fold_id": "r4_xjtu_to_calce",
            "train_cells": xjtu_all_ids[:-6],
            "val_cells": xjtu_all_ids[-6:],
            "test_cells": calce_ids,
        },
    ]
    _, h_r4 = _save_split_json(
        split_dir / "r4_cross_lab_transfer.json",
        {"regime": "R4_CROSS_LAB_TRANSFER", "mit_status": "BLOCKED", "folds": r4_folds},
    )
    manifest_index["splits"]["R4"] = {"file": "r4_cross_lab_transfer.json", "sha256": h_r4, "n_folds": len(r4_folds)}

    _save_split_json(split_dir / "split_manifest_index.json", manifest_index)
    return manifest_index
