# Phase 6 — Battery Intelligence API

Phase 6 packages the Phase 4 partial-robust model behind a local FastAPI service.
It requires exactly 32 ordered Phase-1-compatible cycles per prediction. It stores
telemetry and prediction hashes in a local SQLite audit chain. This is a
tamper-evident local log, not a government battery passport or a safety-certified
system.

Use `run_phase6_phase7.py` first, then start the service:

```powershell
& $py -B -m uvicorn phase6.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to use the interactive API documentation.
