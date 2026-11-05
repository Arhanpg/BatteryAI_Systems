"""Run Phase 4 partial-telemetry robustness and decision-safety evaluation."""
from __future__ import annotations

import argparse
import json
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from phase3.data import prepare_mixed, sequences
from phase3.models import CrossDomainRNN
from phase3.train import DATA, ROOT, device, evaluate, metrics, nll, set_seed
from .data import CURVE_DEPENDENT, PartialContract, PartialTelemetryDataset
from research.statistics import auroc, cell_bootstrap


FOUNDATION = ROOT / "outputs" / "phase3" / "foundation_mixed_lstm"


def loader(dataset, batch, shuffle=False):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=0, pin_memory=torch.cuda.is_available())


def evaluate_dataset(model, dataset, data, dev, mc):
    return evaluate(model, loader(dataset, 128), data, dev, mc)


def load_model(path, nfeatures, hidden, dropout, dev):
    model = CrossDomainRNN(nfeatures, "lstm", hidden, 64, dropout).to(dev)
    model.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    return model


def fit_partial(model, train_set, val_set, data, args, output):
    dev = device(); model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, stalled, history = np.inf, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train(); losses = []
        for x, c, y, r, rm, dom, _ in loader(train_set, args.batch_size, True):
            x, c, y, r, rm, dom = x.to(dev), c.to(dev), y.to(dev), r.to(dev), rm.to(dev), dom.to(dev)
            opt.zero_grad(); soh, rul, domain = model(x, c, 0.0)
            loss = nll(soh[:, 0], soh[:, 1], y) + args.rul_weight * nll(rul[:, 0], rul[:, 1], r, rm) + args.domain_weight * nn.functional.cross_entropy(domain, dom)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); losses.append(float(loss.item()))
        validation = evaluate_dataset(model, val_set, data, dev, args.mc_dropout)[0]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_soh_rmse": validation["rmse"]})
        if validation["rmse"] < best:
            best, stalled = validation["rmse"], 0; torch.save(model.state_dict(), output / "partial_robust_lstm.pt")
        else:
            stalled += 1
            if stalled >= args.patience: break
    model.load_state_dict(torch.load(output / "partial_robust_lstm.pt", map_location=dev, weights_only=True))
    return model, history


def ood_reference(train_store):
    vectors = np.stack([train_store[i][0][-1] for i in range(len(train_store))]).astype(np.float32)
    center = np.median(vectors, axis=0); scale = np.median(np.abs(vectors - center), axis=0) * 1.4826
    # Constant dimensions contain no distance information. Using 1e-4 turns
    # numerical noise into huge, arbitrary OOD scores.
    scale = np.where(scale > 1e-6, scale, 1.0)
    scores = np.sqrt(np.mean(((vectors - center) / scale) ** 2, axis=1))
    return center, scale, float(np.quantile(scores, .99))


def ood_scores(store, center, scale):
    vectors = np.stack([store[i][0][-1] for i in range(len(store))]).astype(np.float32)
    return np.sqrt(np.mean(((vectors - center) / scale) ** 2, axis=1))


def source_ood_evaluation(train_store, test_store):
    """Evaluate source-shift screening, not a claim of deployment OOD safety.

    For each public source, the reference uses training sequences from the two
    other sources; test sequences from that held-out source are positives. This
    creates a reproducible held-out-source AUROC and threshold operating point.
    """
    train_vectors = np.stack([train_store[i][0][-1] for i in range(len(train_store))]).astype(np.float32)
    train_sources = np.asarray([item[1] for item in train_store.info])
    test_vectors = np.stack([test_store[i][0][-1] for i in range(len(test_store))]).astype(np.float32)
    test_sources = np.asarray([item[1] for item in test_store.info])
    rows = {}
    for heldout in sorted(set(test_sources)):
        ref = train_vectors[train_sources != heldout]
        if not len(ref):
            continue
        center = np.median(ref, axis=0)
        scale = np.median(np.abs(ref - center), axis=0) * 1.4826
        scale = np.where(scale > 1e-6, scale, 1.0)
        calibration = np.sqrt(np.mean(((ref - center) / scale) ** 2, axis=1))
        scores = np.sqrt(np.mean(((test_vectors - center) / scale) ** 2, axis=1))
        labels = test_sources == heldout
        threshold = float(np.quantile(calibration, .99))
        rows[str(heldout)] = {
            "positive_test_sequences": int(labels.sum()), "negative_test_sequences": int((~labels).sum()),
            "auroc": auroc(labels, scores), "threshold_at_train_99pct": threshold,
            "tpr_at_threshold": float((scores[labels] > threshold).mean()),
            "fpr_at_threshold": float((scores[~labels] > threshold).mean()),
        }
    return rows


def action(soh, low, high, ood):
    width = high - low
    if ood: return "ABSTAIN__CALIBRATION_REQUIRED"
    if width > .15: return "MANUAL_REVIEW__UNCERTAINTY_HIGH"
    if high < .70: return "URGENT_INSPECTION"
    if high < .80: return "SERVICE_INSPECTION"
    if high < .90: return "MONITOR_DEGRADATION"
    return "HEALTHY__CONTINUE_MONITORING"


def fault_hypotheses(reference_frame, train_mask, evaluation_frame):
    """Return explainable signatures, never ungrounded component diagnoses."""
    columns = ["temperature_max", "internal_resistance_change_ohm", "voltage_std", "dqdv_peak_height"]
    thresholds = {}
    for source, g in reference_frame.loc[train_mask].groupby("source"):
        thresholds[source] = {c: float(g[c].dropna().quantile(.99)) if c in g else np.nan for c in columns}
    rows = []
    for _, row in evaluation_frame.iterrows():
        t = thresholds.get(row.source, {})
        flags = []
        if pd.notna(row.get("temperature_max")) and row.temperature_max > t.get("temperature_max", np.inf): flags.append("thermal_signature")
        if pd.notna(row.get("internal_resistance_change_ohm")) and row.internal_resistance_change_ohm > t.get("internal_resistance_change_ohm", np.inf): flags.append("resistance_rise_signature")
        if pd.notna(row.get("voltage_std")) and row.voltage_std > t.get("voltage_std", np.inf): flags.append("voltage_instability_signature")
        if pd.notna(row.get("dqdv_peak_height")) and row.dqdv_peak_height > t.get("dqdv_peak_height", np.inf): flags.append("electrochemical_shift_signature")
        rows.append(";".join(flags) if flags else "no_signature")
    return rows


def main():
    p = argparse.ArgumentParser(description="Phase 4 battery partial-telemetry and safety layer")
    p.add_argument("--foundation", type=Path, default=FOUNDATION / "foundation_lstm_selected.pt")
    p.add_argument("--data", type=Path, default=DATA); p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128); p.add_argument("--lookback", type=int, default=32)
    p.add_argument("--hidden", type=int, default=128); p.add_argument("--dropout", type=float, default=.20)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--rul-weight", type=float, default=.15); p.add_argument("--domain-weight", type=float, default=.03)
    p.add_argument("--mc-dropout", type=int, default=20); p.add_argument("--patience", type=int, default=6)
    p.add_argument("--fractions", default="1.0,0.75,0.50,0.25"); p.add_argument("--seed", type=int, default=42); p.add_argument("--bootstrap-repeats", type=int, default=1000); p.add_argument("--output", type=Path, default=ROOT / "outputs" / "phase4_research"); p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(); set_seed(args.seed)
    fractions = tuple(float(x) for x in args.fractions.split(","))
    if not args.foundation.exists(): raise FileNotFoundError(f"Phase 3 checkpoint not found: {args.foundation}")
    output = args.output / f"seed{args.seed}"; output.mkdir(parents=True, exist_ok=True)
    data = prepare_mixed(args.data); train_store = sequences(data, data.train, args.lookback); val_store = sequences(data, data.validation, args.lookback); test_store = sequences(data, data.test, args.lookback)
    contract = {"phase": 4, "foundation_checkpoint": str(args.foundation), "rows": len(data.frame), "features": data.features,
                "partial_contract": PartialContract(fractions, tuple(sorted(CURVE_DEPENDENT)), "Voltage-only partial-cycle surrogate: voltage-derived features are recomputed from each observed prefix; current/time/full-cycle features are masked. Not an OEM partial-charge validation.").__dict__,
                "train_sequences": len(train_store), "validation_sequences": len(val_store), "test_sequences": len(test_store),
                "device": str(device()), "cuda_available": torch.cuda.is_available(), "torch": torch.__version__}
    if args.dry_run: print(json.dumps(contract, indent=2)); return
    (output / "config.json").write_text(json.dumps({**contract, **vars(args)}, indent=2, default=str))
    base = load_model(args.foundation, train_store.nfeatures, args.hidden, args.dropout, device())
    baseline = {}
    for frac in fractions:
        ds = PartialTelemetryDataset(test_store, data.features, data.imputer, data.scaler, frac)
        soh, rul, _, _, _ = evaluate_dataset(base, ds, data, device(), args.mc_dropout)
        baseline[str(frac)] = {"soh": soh, "rul": rul}
    partial_train = PartialTelemetryDataset(train_store, data.features, data.imputer, data.scaler, 1.0, augment=True, seed=args.seed)
    partial_val = PartialTelemetryDataset(val_store, data.features, data.imputer, data.scaler, .50)
    robust, history = fit_partial(base, partial_train, partial_val, data, args, output)
    robust_metrics = {}
    for frac in fractions:
        ds = PartialTelemetryDataset(test_store, data.features, data.imputer, data.scaler, frac)
        soh, rul, y, pred, std = evaluate_dataset(robust, ds, data, device(), args.mc_dropout)
        robust_metrics[str(frac)] = {"soh": soh, "rul": rul}
    full = PartialTelemetryDataset(test_store, data.features, data.imputer, data.scaler, 1.0)
    _, _, y, pred, std = evaluate_dataset(robust, full, data, device(), args.mc_dropout)
    _, _, vy, vp, vs = evaluate_dataset(robust, PartialTelemetryDataset(val_store, data.features, data.imputer, data.scaler, 1.0), data, device(), args.mc_dropout)
    multiplier = float(np.quantile(np.abs(vy - vp) / np.maximum(vs, 1e-6), .95)); low=np.clip(pred-multiplier*std,0,1.3); high=np.clip(pred+multiplier*std,0,1.3)
    center, scale, threshold = ood_reference(train_store); scores = ood_scores(test_store, center, scale); ood = scores > threshold
    source_ood = source_ood_evaluation(train_store, test_store)
    index = pd.DataFrame(test_store.info, columns=["cell_id", "source", "cycle_index", "actual_rul_cycles", "rul_observed"])
    raw = data.frame.merge(index[["cell_id", "source", "cycle_index"]], on=["cell_id", "source", "cycle_index"], how="inner")
    raw = raw.set_index(["cell_id", "source", "cycle_index"]).reindex(pd.MultiIndex.from_frame(index[["cell_id", "source", "cycle_index"]])).reset_index()
    out = index.assign(actual_soh=y, predicted_soh=pred, predictive_std=std, interval_95_lower=low, interval_95_upper=high, ood_score=scores, ood_flag=ood)
    out["recommended_action"] = [action(a,b,c,d) for a,b,c,d in zip(pred,low,high,ood)]
    out["fault_hypothesis"] = fault_hypotheses(data.frame, data.train, raw)
    out.to_csv(output / "safety_decisions.csv", index=False)
    pd.DataFrame(history).to_csv(output / "partial_training_history.csv", index=False)
    with (output / "ood_reference.pkl").open("wb") as f: pickle.dump({"center":center,"scale":scale,"threshold":threshold},f)
    result = {**contract, "baseline_foundation": baseline, "partial_robust_lstm": robust_metrics,
              "full_telemetry_soh_cell_bootstrap": cell_bootstrap(out, "actual_soh", "predicted_soh", repeats=args.bootstrap_repeats, seed=args.seed),
              "full_telemetry_conformal": {"multiplier": multiplier, "test_95_coverage": float((np.abs(y-pred)<=multiplier*std).mean()), "mean_interval_width": float(np.mean(2*multiplier*std))},
              "ood": {"method":"median/MAD feature-distance with constant dimensions excluded", "threshold":threshold, "test_abstention_rate":float(ood.mean()), "held_out_source_screening":source_ood, "claim_limit":"AUROC measures public-source shift screening only; it is not evidence of real-world/OEM OOD detection."},
              "action_policy":"Decision support only: abstain for OOD, then uncertainty/risk tiers. Not an automated safety controller.",
              "fault_policy":"Signature hypotheses only; no component-level diagnosis claim without labelled pack-fault data.", "epochs_completed":len(history)}
    (output / "metrics.json").write_text(json.dumps(result, indent=2))
    (output / "PHASE4_MODEL_CARD.md").write_text("# Phase 4 decision-support layer\n\nPartial-cycle results are a voltage-only surrogate: voltage-derived features are recomputed from observed curve prefixes, while unavailable current/time/full-cycle features are masked. This is not an OEM partial-charge validation. OOD includes held-out-public-source AUROC screening only; action and fault-signature outputs are decision support, not safety-certified or component-level diagnoses.\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
