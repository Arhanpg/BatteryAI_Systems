"""Phase 3.5: all-source LSTM foundation model."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import prepare_mixed, sequences
from .train import DATA, ROOT, device, evaluate, loader, set_seed, train_base
from research.statistics import cell_bootstrap


def _source_counts(frame, mask):
    return {str(k): int(v) for k, v in frame.loc[mask].source.value_counts().sort_index().items()}


def main():
    p = argparse.ArgumentParser(description="Phase 3.5 all-source LSTM battery foundation model")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lookback", type=int, default=32)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=.20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--rul-weight", type=float, default=.15)
    p.add_argument("--domain-weight", type=float, default=.03)
    p.add_argument("--mc-dropout", type=int, default=20)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bootstrap-repeats", type=int, default=1000)
    p.add_argument("--output", type=Path, default=None, help="Explicit experiment directory; avoids overwriting prior runs.")
    p.add_argument("--include-availability-masks", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--label-mode", choices=["native", "relative_early"], default="native")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    set_seed(args.seed)
    args.model = "lstm"
    args.output = args.output or (ROOT / "outputs" / "phase3_research" / f"foundation_mixed_lstm_{args.label_mode}_seed{args.seed}_{'masks' if args.include_availability_masks else 'no_masks'}")
    args.output.mkdir(parents=True, exist_ok=True)

    data = prepare_mixed(args.data, args.include_availability_masks, args.label_mode)
    tr = sequences(data, data.train, args.lookback)
    va = sequences(data, data.validation, args.lookback)
    te = sequences(data, data.test, args.lookback)
    contract = {
        "phase": "3.5", "purpose": "all-source public-data LSTM foundation model", "model": "lstm",
        "rows_after_validity_filter": int(len(data.frame)), "features": data.features, "feature_count": len(data.features), "seed": args.seed,
        "availability_masks_included": args.include_availability_masks, "label_mode": args.label_mode,
        "raw_curve_input": "raw_voltage_curve_128", "lookback_cycles": args.lookback, "split_unit": "battery cell",
        "source_rows": _source_counts(data.frame, np.ones(len(data.frame), dtype=bool)),
        "train_source_rows": _source_counts(data.frame, data.train),
        "validation_source_rows": _source_counts(data.frame, data.validation),
        "test_source_rows": _source_counts(data.frame, data.test),
        "train_sequences": len(tr), "validation_sequences": len(va), "test_sequences": len(te),
        "device": str(device()), "cuda_available": torch.cuda.is_available(), "torch": torch.__version__, "cuda_build": torch.version.cuda,
    }
    if args.dry_run:
        print(json.dumps(contract, indent=2)); return
    (args.output / "config.json").write_text(json.dumps({**vars(args), **contract, "data": str(args.data)}, indent=2, default=str))
    # Train only on train cells; validation selects the checkpoint and calibrates
    # uncertainty, while test cells remain untouched for one final assessment.
    model, history = train_base(args, data, tr, va)
    torch.save(model.state_dict(), args.output / "foundation_lstm_selected.pt")
    dev = device()
    vm, vr, vy, vp, vs = evaluate(model, loader(va, args.batch_size), data, dev, args.mc_dropout)
    tm, trul, y, pred, std = evaluate(model, loader(te, args.batch_size), data, dev, args.mc_dropout)
    q = float(np.quantile(np.abs(vy - vp) / np.maximum(vs, 1e-6), .95))
    coverage = float((np.abs(y - pred) <= q * std).mean())
    records = pd.DataFrame(te.info, columns=["cell_id", "source", "cycle_index", "actual_rul_cycles", "rul_observed"]).assign(
        actual_soh=y, predicted_soh=pred, predictive_std=std,
        interval_95_lower=np.clip(pred - q * std, 0, 1.30), interval_95_upper=np.clip(pred + q * std, 0, 1.30),
    )
    result = {**contract, "selection_metric": "validation SOH RMSE only; held-out test metrics are not used for checkpoint selection", "validation_soh": vm, "validation_rul": vr,
              "test_soh": tm, "test_soh_cell_bootstrap": cell_bootstrap(records, "actual_soh", "predicted_soh", repeats=args.bootstrap_repeats, seed=args.seed),
              "test_rul": {**trul, "selection_note": "RUL is evaluated only on sequences with observed EOL."},
              "conformal": {"calibration_multiplier": q, "test_95_coverage": coverage, "mean_interval_width": float(np.mean(2 * q * std))},
              "epochs_completed": len(history),
              "deployment_limit": "Public lab-cell foundation only; OEM pack telemetry calibration and field validation are required before operational use."}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(history).to_csv(args.output / "history.csv", index=False)
    records.to_csv(args.output / "test_predictions.csv", index=False)
    with (args.output / "preprocessor.pkl").open("wb") as f:
        pickle.dump({"imputer": data.imputer, "scaler": data.scaler, "rul_log_mean": data.rul_mean, "rul_log_std": data.rul_std}, f)
    (args.output / "feature_contract.json").write_text(json.dumps({
        "features": data.features, "raw_curve": "raw_voltage_curve_128", "curve_length": 128,
        "lookback_cycles": args.lookback, "targets": ["soh", "rul_cycles"],
        "excluded_reason": "Labels, IDs, split fields and target-derived columns are excluded to prevent leakage."}, indent=2))
    (args.output / "MODEL_CARD.md").write_text(
        "# Mixed-source LSTM foundation model\n\nTrained with CALCE, MIT and XJTU public laboratory cell data using battery-cell-disjoint Phase 1 partitions. "
        "This is a research foundation checkpoint, not a universal OEM battery-pack model. It must be recalibrated and field-validated using customer BMS/CAN telemetry before safety, warranty, or service decisions.\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
