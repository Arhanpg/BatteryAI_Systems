"""Benchmark and package Phase 3/4 battery models for deployment."""
from __future__ import annotations

import argparse
import copy
import io
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from phase3.data import prepare_mixed, sequences
from phase3.models import CrossDomainRNN
from phase3.train import DATA, ROOT, device, set_seed


PHASE3 = ROOT / "outputs" / "phase3" / "foundation_mixed_lstm" / "foundation_lstm_selected.pt"
PHASE4 = ROOT / "outputs" / "phase4" / "partial_robust_lstm.pt"
PHASE5_CSV = ROOT / "phase5" / "Document from Arhan Ghosarwade.csv"


class InferenceWrapper(nn.Module):
    """Deployment interface: return means only, rather than training heads."""
    def __init__(self, model):
        super().__init__(); self.model = model
    def forward(self, features, curves):
        soh, rul, _ = self.model(features, curves, 0.0)
        return soh[:, 0], rul[:, 0]


def load_checkpoint(path, nfeatures, hidden, dropout, dev):
    model = CrossDomainRNN(nfeatures, "lstm", hidden, 64, dropout).to(dev)
    model.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    model.eval()
    return model


def state_bytes(model):
    buffer = io.BytesIO(); torch.save(model.state_dict(), buffer); return len(buffer.getvalue())


def benchmark(model, x, curve, dev, iterations, warmup, precision):
    model = copy.deepcopy(model).to(dev).eval()
    x, curve = x.to(dev), curve.to(dev)
    if precision == "fp16":
        model, x, curve = model.half(), x.half(), curve.half()
    with torch.inference_mode():
        for _ in range(warmup): model(x, curve)
        if dev.type == "cuda": torch.cuda.synchronize(dev)
        start = time.perf_counter()
        for _ in range(iterations): model(x, curve)
        if dev.type == "cuda": torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - start
    return {"device": str(dev), "precision": precision, "batch_size": int(x.shape[0]), "iterations": iterations,
            "mean_latency_ms": 1000 * elapsed / iterations, "throughput_samples_per_s": float(x.shape[0] * iterations / elapsed),
            "serialized_state_bytes": state_bytes(model)}


def regression_metrics(y, pred):
    """Metrics computed on the held-out test sequences, never a calibration batch."""
    if not len(y): return {"count": 0, "mae": None, "rmse": None, "r2": None}
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    ss = float(np.sum((y - y.mean()) ** 2))
    return {"count": int(len(y)), "mae": float(np.mean(np.abs(y - pred))),
            "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
            "r2": float(1 - np.sum((y - pred) ** 2) / ss) if ss else None}


def evaluate_accuracy(model, store, data, dev, precision, batch_size):
    """Evaluate every inference variant against the complete untouched test set."""
    model = copy.deepcopy(model).to(dev).eval()
    use_fp16 = precision == "fp16"
    if use_fp16: model = model.half()
    ys=[]; ps=[]; rys=[]; rps=[]
    with torch.inference_mode():
        for start in range(0, len(store), batch_size):
            samples = [store[i] for i in range(start, min(start + batch_size, len(store)))]
            x = torch.from_numpy(np.stack([s[0] for s in samples]).astype(np.float32)).to(dev)
            curves = torch.from_numpy(np.stack([s[1] for s in samples]).astype(np.float32)).to(dev)
            if use_fp16: x, curves = x.half(), curves.half()
            soh, rul = model(x, curves)
            ys.extend(np.asarray([s[2] for s in samples], dtype=np.float32))
            ps.extend(soh.float().cpu().numpy())
            observed = np.asarray([s[4] for s in samples], dtype=bool)
            if observed.any():
                raw_rul = np.asarray([s[3] for s in samples], dtype=np.float32)
                rys.extend(np.expm1(raw_rul[observed] * data.rul_std + data.rul_mean))
                rps.extend(np.expm1(rul.float().cpu().numpy()[observed] * data.rul_std + data.rul_mean))
    return {"soh": regression_metrics(ys, ps), "rul": regression_metrics(rys, rps)}


def dynamic_int8(model):
    """CPU-only dynamic quantization; GPU INT8 requires an engine such as TensorRT."""
    engine = "fbgemm" if "fbgemm" in torch.backends.quantized.supported_engines else torch.backends.quantized.engine
    torch.backends.quantized.engine = engine
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).cpu().eval(), {nn.LSTM, nn.Linear}, dtype=torch.qint8)


def prune_copy(model, amount):
    """Magnitude masks are a sparsity ablation, not claimed to accelerate dense hardware."""
    import torch.nn.utils.prune as prune
    pruned = copy.deepcopy(model).cpu().eval()
    for module in pruned.modules():
        if isinstance(module, (nn.Conv1d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return pruned


def output_delta(reference, candidate, x, curve):
    reference, candidate = reference.cpu().eval(), candidate.cpu().eval()
    with torch.inference_mode():
        a, ar = reference(x.float(), curve.float()); b, br = candidate(x.float(), curve.float())
    return {"soh_mean_abs_delta": float((a-b).abs().mean()), "rul_normalized_mean_abs_delta": float((ar-br).abs().mean())}


def export_onnx(model, x, curve, destination):
    try:
        import onnx  # noqa: F401
        wrapper = InferenceWrapper(copy.deepcopy(model).cpu().eval()).eval()
        torch.onnx.export(wrapper, (x.cpu(), curve.cpu()), destination, input_names=["features", "voltage_curve"],
                          output_names=["soh", "rul_normalized"], dynamic_axes={"features": {0: "batch"}, "voltage_curve": {0: "batch"}, "soh": {0: "batch"}, "rul_normalized": {0: "batch"}}, opset_version=18)
        return {"exported": True, "path": str(destination), "bytes": destination.stat().st_size}
    except Exception as exc:
        return {"exported": False, "error": f"{type(exc).__name__}: {exc}"}


def zero_fraction(model):
    values = []
    for p in model.parameters(): values.append((p.detach().cpu() == 0).float().reshape(-1))
    return float(torch.cat(values).mean()) if values else 0.0


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))


def comparison_row(candidate, variant, accuracy, perf, base_bytes, notes=""):
    return {"candidate": candidate, "variant": variant, "device": perf["device"], "precision": perf["precision"],
            "parameters": perf.get("parameters"), "model_size_bytes": perf["serialized_state_bytes"],
            "model_size_kib": perf["serialized_state_bytes"] / 1024, "size_reduction_pct": 100 * (1 - perf["serialized_state_bytes"] / base_bytes),
            "online_latency_ms": perf.get("mean_latency_ms"), "online_throughput_samples_per_s": perf.get("throughput_samples_per_s"),
            "test_soh_mae": accuracy["soh"]["mae"], "test_soh_rmse": accuracy["soh"]["rmse"], "test_soh_r2": accuracy["soh"]["r2"],
            "test_rul_mae_cycles": accuracy["rul"]["mae"], "test_rul_rmse_cycles": accuracy["rul"]["rmse"], "test_rul_r2": accuracy["rul"]["r2"],
            "notes": notes}


def main():
    p = argparse.ArgumentParser(description="Phase 5 accelerator-aware battery model deployment benchmark")
    p.add_argument("--foundation", type=Path, default=PHASE3); p.add_argument("--partial-robust", type=Path, default=PHASE4)
    p.add_argument("--data", type=Path, default=PHASE5_CSV if PHASE5_CSV.exists() else DATA); p.add_argument("--lookback", type=int, default=32); p.add_argument("--hidden", type=int, default=128); p.add_argument("--dropout", type=float, default=.20)
    p.add_argument("--online-iterations", type=int, default=250); p.add_argument("--fleet-iterations", type=int, default=100); p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--calibration-samples", type=int, default=256); p.add_argument("--eval-batch-size", type=int, default=256); p.add_argument("--prune-amount", type=float, default=.30); p.add_argument("--seed", type=int, default=42); p.add_argument("--output", type=Path, default=ROOT / "outputs" / "phase5_research"); p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(); set_seed(args.seed)
    for path in (args.foundation, args.partial_robust):
        if not path.exists(): raise FileNotFoundError(f"Required model checkpoint is missing: {path}")
    output = args.output / f"seed{args.seed}"; output.mkdir(parents=True, exist_ok=True)
    data = prepare_mixed(args.data); test = sequences(data, data.test, args.lookback)
    batch = [test[i] for i in range(min(args.calibration_samples, len(test)))]
    x = torch.from_numpy(np.stack([a[0] for a in batch]).astype(np.float32)); curve = torch.from_numpy(np.stack([a[1] for a in batch]).astype(np.float32))
    contract = {"phase": 5, "models": {"foundation_lstm": str(args.foundation), "partial_robust_lstm": str(args.partial_robust)}, "evaluation_data": str(args.data),
                "test_sequences": len(test), "features": data.features, "lookback": args.lookback, "calibration_samples": len(batch),
                "hardware": {"os": platform.platform(), "cpu": platform.processor(), "cuda_available": torch.cuda.is_available(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "torch": torch.__version__, "cuda_build": torch.version.cuda},
                "limits": ["CPU INT8 uses PyTorch dynamic quantization.", "GPU INT8/TensorRT, NPU, power, and real MCU deployment are not claimed without target hardware/runtime measurements.", "The pruning result is explicitly a negative unstructured-sparsity result: dense serialization and dense CPU kernels do not become smaller/faster merely because weights are zero.", "Structured pruning requires architecture recompilation plus retraining and is intentionally not claimed by this script.", "Binary neural networks are excluded from the deployment candidate because no safety/accuracy validation exists.", "Every reported accuracy is measured across the complete Phase 1 test sequences; RUL is restricted to observed-EOL sequences."]}
    if args.dry_run: print(json.dumps(contract, indent=2)); return
    (output / "config.json").write_text(json.dumps({**contract, **vars(args)}, indent=2, default=str))
    models = {"foundation_lstm": load_checkpoint(args.foundation, test.nfeatures, args.hidden, args.dropout, torch.device("cpu")),
              "partial_robust_lstm": load_checkpoint(args.partial_robust, test.nfeatures, args.hidden, args.dropout, torch.device("cpu"))}
    report = {**contract, "candidates": {}}
    rows = []
    for name, model in models.items():
        candidate = {"fp32_state_bytes": state_bytes(model), "parameters": count_parameters(model), "onnx": export_onnx(model, x[:1], curve[:1], output / f"{name}.onnx")}
        fp32 = InferenceWrapper(model)
        candidate["cpu_fp32_online"] = benchmark(fp32, x[:1], curve[:1], torch.device("cpu"), args.online_iterations, args.warmup, "fp32")
        candidate["cpu_fp32_fleet"] = benchmark(fp32, x, curve, torch.device("cpu"), args.fleet_iterations, args.warmup, "fp32")
        candidate["cpu_fp32_online"]["parameters"] = candidate["parameters"]
        candidate["cpu_fp32_accuracy"] = evaluate_accuracy(fp32, test, data, torch.device("cpu"), "fp32", args.eval_batch_size)
        rows.append(comparison_row(name, "cpu_fp32", candidate["cpu_fp32_accuracy"], candidate["cpu_fp32_online"], candidate["fp32_state_bytes"], "Reference FP32 deployment"))
        try:
            quantized = dynamic_int8(fp32)
            candidate["cpu_int8_online"] = benchmark(quantized, x[:1], curve[:1], torch.device("cpu"), args.online_iterations, args.warmup, "int8_dynamic")
            candidate["cpu_int8_fleet"] = benchmark(quantized, x, curve, torch.device("cpu"), args.fleet_iterations, args.warmup, "int8_dynamic")
            candidate["cpu_int8_accuracy"] = evaluate_accuracy(quantized, test, data, torch.device("cpu"), "int8_dynamic", args.eval_batch_size)
            candidate["int8_output_delta_calibration_batch"] = output_delta(fp32, quantized, x, curve)
            torch.save(quantized.state_dict(), output / f"{name}_dynamic_int8_state.pt")
            candidate["cpu_int8_online"]["parameters"] = candidate["parameters"]
            rows.append(comparison_row(name, "cpu_dynamic_int8", candidate["cpu_int8_accuracy"], candidate["cpu_int8_online"], candidate["fp32_state_bytes"], "CPU-only dynamic quantization"))
        except Exception as exc:
            candidate["cpu_int8_error"] = f"{type(exc).__name__}: {exc}"
        pruned = prune_copy(fp32, args.prune_amount)
        candidate["pruned_30pct"] = {"target_prune_amount": args.prune_amount, "actual_zero_fraction": zero_fraction(pruned), "interpretation": "Negative systems result: unstructured zero weights retain the same dense topology and therefore do not promise state-size or dense-runtime savings.",
                                      "output_delta_calibration_batch": output_delta(fp32, pruned, x, curve),
                                      "cpu_online": benchmark(pruned, x[:1], curve[:1], torch.device("cpu"), args.online_iterations, args.warmup, "fp32_pruned")}
        candidate["pruned_30pct"]["accuracy"] = evaluate_accuracy(pruned, test, data, torch.device("cpu"), "fp32", args.eval_batch_size)
        torch.save(pruned.state_dict(), output / f"{name}_pruned_state.pt")
        candidate["pruned_30pct"]["cpu_online"]["parameters"] = candidate["parameters"]
        rows.append(comparison_row(name, "cpu_fp32_pruned", candidate["pruned_30pct"]["accuracy"], candidate["pruned_30pct"]["cpu_online"], candidate["fp32_state_bytes"], "Negative result: unstructured sparsity has no guaranteed dense-runtime or serialized-size benefit"))
        if torch.cuda.is_available():
            candidate["gpu_fp32_online"] = benchmark(fp32, x[:1], curve[:1], torch.device("cuda"), args.online_iterations, args.warmup, "fp32")
            candidate["gpu_fp32_fleet"] = benchmark(fp32, x, curve, torch.device("cuda"), args.fleet_iterations, args.warmup, "fp32")
            candidate["gpu_fp16_online"] = benchmark(fp32, x[:1], curve[:1], torch.device("cuda"), args.online_iterations, args.warmup, "fp16")
            candidate["gpu_fp16_fleet"] = benchmark(fp32, x, curve, torch.device("cuda"), args.fleet_iterations, args.warmup, "fp16")
            candidate["gpu_fp32_online"]["parameters"] = candidate["parameters"]
            candidate["gpu_fp16_online"]["parameters"] = candidate["parameters"]
            candidate["gpu_fp32_accuracy"] = evaluate_accuracy(fp32, test, data, torch.device("cuda"), "fp32", args.eval_batch_size)
            candidate["gpu_fp16_accuracy"] = evaluate_accuracy(fp32, test, data, torch.device("cuda"), "fp16", args.eval_batch_size)
            rows.append(comparison_row(name, "gpu_fp32", candidate["gpu_fp32_accuracy"], candidate["gpu_fp32_online"], candidate["fp32_state_bytes"], "RTX 3050 measurement"))
            rows.append(comparison_row(name, "gpu_fp16", candidate["gpu_fp16_accuracy"], candidate["gpu_fp16_online"], candidate["fp32_state_bytes"], "RTX 3050 FP16 measurement"))
        report["candidates"][name] = candidate
    # Phase 4 showed the partial-robust LSTM is better with both complete and
    # incomplete telemetry, so it is the default candidate pending benchmark.
    report["recommendation"] = {"selected_candidate": "partial_robust_lstm", "default_format": "CPU dynamic INT8 only if its complete-held-out-test output drift is acceptable; otherwise FP32/FP16.",
                                "reason": "Partial-cycle model selection must be based on Phase 4 validation metrics, followed by this deployment measurement; it is not selected by its test score.",
                                "required_before_production": "Benchmark on the actual gateway/NPU/MCU target and validate against OEM pack telemetry."}
    comparison = pd.DataFrame(rows).sort_values(["test_soh_mae", "online_latency_ms"], na_position="last")
    comparison.to_csv(output / "comparison.csv", index=False)
    # Retain the old filename as a latency-only compatibility view.
    comparison.to_csv(output / "benchmark.csv", index=False)
    best = comparison.iloc[0].to_dict()
    report["lowest_observed_test_mae_variant_not_a_selection_rule"] = best
    (output / "deployment_report.json").write_text(json.dumps(report, indent=2))
    (output / "comparison.md").write_text(
        "# Phase 5 model comparison\n\n"
        "`comparison.csv` is the authoritative side-by-side result. Every row includes complete held-out-test SOH/RUL accuracy, serialized model size, online latency and throughput. "
        "The CPU dynamic-INT8 rows quantify size reduction and full-test accuracy drift. GPU FP16 rows quantify RTX 3050 performance. "
        "Unstructured pruning is reported as a negative result: it does not guarantee latency or size gains with a dense runtime.\n")
    (output / "PHASE5_MODEL_CARD.md").write_text("# Phase 5 deployment benchmark\n\nThis report measures the host laptop only. CPU INT8 is PyTorch dynamic quantization; GPU FP16 is CUDA execution. ONNX export is provided for a later hardware runtime. Unstructured magnitude pruning is a negative sparsity ablation, not a deployment compression claim. Do not claim NPU, MCU, TensorRT INT8, power, structured-pruning speedup, or safety performance until those exact targets are measured.\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
