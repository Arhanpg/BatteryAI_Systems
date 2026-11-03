# Phase 5 model comparison

`comparison.csv` is the authoritative side-by-side result. Every row includes complete held-out-test SOH/RUL accuracy, serialized model size, online latency and throughput. The CPU dynamic-INT8 rows quantify size reduction and full-test accuracy drift. GPU FP16 rows quantify RTX 3050 performance. Do not treat unstructured pruning as a guaranteed latency improvement on a dense runtime.
