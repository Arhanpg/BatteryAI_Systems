"""Validation-tuned feature baselines on the exact Phase 3 LODO partitions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phase2.train import NumpyPCR, NumpyRidge
from phase3.data import prepare, sequences
from phase3.train import DATA, metrics
from research.statistics import cell_bootstrap


def xy(store):
    # The deep models see the same previous-cycle temporal window. A static
    # baseline receives its final available cycle feature vector, never target-
    # cycle features, so the comparison preserves the no-future-leakage rule.
    features = np.stack([store[i][0][-1] for i in range(len(store))])
    targets = np.asarray([store[i][2] for i in range(len(store))], np.float32)
    return features, targets


def main():
    p = argparse.ArgumentParser(description="Ridge/PCR research baselines on exact Phase 3 LODO cell partitions")
    p.add_argument("--holdout-source", choices=["CALCE", "MIT", "XJTU"], required=True)
    p.add_argument("--data", type=Path, default=DATA); p.add_argument("--lookback", type=int, default=32)
    p.add_argument("--ridge-alphas", default="0.1,1,10"); p.add_argument("--pca-components", default="8,16,24,32")
    p.add_argument("--label-mode", choices=["native", "relative_early"], default="native")
    p.add_argument("--include-availability-masks", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--bootstrap-repeats", type=int, default=1000); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "research" / "feature_baselines")
    args = p.parse_args()
    data = prepare(args.data, args.holdout_source, include_availability_masks=args.include_availability_masks, label_mode=args.label_mode)
    train, val, test = (sequences(data, mask, args.lookback) for mask in (data.train, data.validation, data.test))
    xtr, ytr = xy(train); xva, yva = xy(val); xte, yte = xy(test)
    output = args.output_root / f"lodo_{args.holdout_source}_{args.label_mode}_{'masks' if args.include_availability_masks else 'no_masks'}"
    output.mkdir(parents=True, exist_ok=True)
    rows, all_predictions = [], []
    candidates = []
    for alpha in map(float, args.ridge_alphas.split(",")):
        candidates.append(("ridge", {"alpha": alpha}, NumpyRidge(alpha)))
    for components in map(int, args.pca_components.split(",")):
        for alpha in map(float, args.ridge_alphas.split(",")):
            candidates.append(("pcr", {"alpha": alpha, "components": components}, NumpyPCR(min(components, xtr.shape[1], len(xtr) - 1), alpha)))
    for family, params, model in candidates:
        model.fit(xtr, ytr)
        validation = metrics(yva, np.clip(model.predict(xva), 0, 1.30))
        rows.append({"family": family, **params, "validation_soh_mae": validation["mae"], "validation_soh_rmse": validation["rmse"], "model": model})
    selected = []
    for family in ("ridge", "pcr"):
        best = min((r for r in rows if r["family"] == family), key=lambda r: r["validation_soh_rmse"])
        pred = np.clip(best["model"].predict(xte), 0, 1.30)
        table = pd.DataFrame(test.info, columns=["cell_id", "source", "cycle_index", "actual_rul_cycles", "rul_observed"])
        table["actual_soh"], table["predicted_soh"] = yte, pred
        table.to_csv(output / f"{family}_test_predictions.csv", index=False)
        selected.append({"family": family, **{k: v for k, v in best.items() if k != "model"}, "test_soh": metrics(yte, pred),
                         "test_soh_cell_bootstrap": cell_bootstrap(table, "actual_soh", "predicted_soh", repeats=args.bootstrap_repeats, seed=args.seed),
                         "selection_rule": "hyperparameters selected on validation SOH RMSE only"})
    pd.DataFrame([{k: v for k, v in row.items() if k != "model"} for row in rows]).to_csv(output / "validation_grid.csv", index=False)
    result = {"protocol": "Phase 3 cell-disjoint LODO partitions; previous-cycle engineered features only", "holdout_source": args.holdout_source,
              "label_mode": args.label_mode, "availability_masks_included": args.include_availability_masks, "selected": selected}
    (output / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
