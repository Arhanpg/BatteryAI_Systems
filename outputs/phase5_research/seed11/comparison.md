# Phase 5 model comparison

`comparison.csv` is the authoritative side-by-side result. Every row includes complete held-out-test SOH/RUL accuracy, serialized model size, online latency and throughput. The CPU dynamic-INT8 rows quantify size reduction and full-test accuracy drift. GPU FP16 rows quantify RTX 3050 performance. Unstructured pruning is reported as a negative result: it does not guarantee latency or size gains with a dense runtime.
