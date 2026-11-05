# Phase 5 deployment benchmark

This report measures the host laptop only. CPU INT8 is PyTorch dynamic quantization; GPU FP16 is CUDA execution. ONNX export is provided for a later hardware runtime. Unstructured magnitude pruning is a negative sparsity ablation, not a deployment compression claim. Do not claim NPU, MCU, TensorRT INT8, power, structured-pruning speedup, or safety performance until those exact targets are measured.
