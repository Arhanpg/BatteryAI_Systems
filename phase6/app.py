from __future__ import annotations

import hashlib
import json
import pickle
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from phase3.models import CrossDomainRNN
from phase3.train import ROOT
from phase4.data import CURVE_DEPENDENT


OUT = ROOT / "outputs" / "phase6"
REGISTRY_PATH = OUT / "model_registry.json"


class CycleTelemetry(BaseModel):
    features: dict[str, float | None] = Field(description="Phase-1-compatible physical features for one cycle")
    voltage_curve_128: list[float] = Field(min_length=128, max_length=128)
    telemetry_completeness: float = Field(default=1.0, ge=0.10, le=1.0)


class TelemetryRequest(BaseModel):
    battery_id: str = Field(min_length=1, max_length=128)
    source_name: str = Field(default="OEM_UNCALIBRATED", max_length=64)
    cycles: list[CycleTelemetry] = Field(min_length=32, description="Most recent 32 or more ordered cycles")


def utcnow(): return datetime.now(timezone.utc).isoformat()
def canonical_hash(value: Any): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Engine:
    def __init__(self):
        if not REGISTRY_PATH.exists(): raise RuntimeError("Run run_phase6_phase7.py or phase6.bootstrap before starting the API")
        self.registry = json.loads(REGISTRY_PATH.read_text())
        self.features = self.registry["required_features"]
        with open(self.registry["preprocessor"], "rb") as f: self.preprocessor = pickle.load(f)
        with open(self.registry["ood_reference"], "rb") as f: self.ood = pickle.load(f)
        self.phase3 = json.loads(Path(self.registry["foundation_metrics"]).read_text())
        self.phase4 = json.loads(Path(self.registry["phase4_metrics"]).read_text())
        self.thresholds = json.loads((OUT / "fault_signature_thresholds.json").read_text())
        self.foundation = CrossDomainRNN(len(self.features), "lstm", 128, 64, .20)
        self.foundation.load_state_dict(torch.load(self.registry["models"]["foundation_lstm_full_telemetry_v1"], map_location="cpu", weights_only=True)); self.foundation.eval()
        self.partial = CrossDomainRNN(len(self.features), "lstm", 128, 64, .20)
        self.partial.load_state_dict(torch.load(self.registry["models"]["partial_robust_lstm_v1"], map_location="cpu", weights_only=True)); self.partial.eval()
        self.curve_feature_indexes = [i for i, f in enumerate(self.features) if f in CURVE_DEPENDENT]

    def _vectorize(self, request: TelemetryRequest):
        rows=[]; curves=[]
        for cycle in request.cycles[-32:]:
            row={f: cycle.features.get(f, np.nan) for f in self.features}
            curve=np.asarray(cycle.voltage_curve_128, dtype=np.float32)
            if not np.isfinite(curve).all(): raise HTTPException(422, "voltage_curve_128 must be finite")
            if cycle.telemetry_completeness < .999:
                observed=max(2, round(128 * cycle.telemetry_completeness)); curve[observed:]=curve[observed-1]
            rows.append(row); curves.append(curve)
        raw=pd.DataFrame(rows, columns=self.features)
        values=self.preprocessor["scaler"].transform(self.preprocessor["imputer"].transform(raw)).astype(np.float32)
        for i, cycle in enumerate(request.cycles[-32:]):
            if cycle.telemetry_completeness < .999: values[i, self.curve_feature_indexes] = 0.0
        return values, np.stack(curves)

    def _signature(self, source, raw):
        t=self.thresholds.get(source, self.thresholds.get("MIT", {})); flags=[]
        mapping={"temperature_max":"thermal_signature", "internal_resistance_change_ohm":"resistance_rise_signature", "voltage_std":"voltage_instability_signature", "dqdv_peak_height":"electrochemical_shift_signature"}
        for key, label in mapping.items():
            value=raw.get(key); threshold=t.get(key)
            if value is not None and threshold is not None and np.isfinite(value) and value > threshold: flags.append(label)
        return ";".join(flags) if flags else "no_signature"

    def predict(self, request: TelemetryRequest):
        values, curves=self._vectorize(request); x=torch.from_numpy(values[None]); c=torch.from_numpy(curves[None])
        # MC dropout supports a confidence signal. The saved Phase 4 conformal multiplier calibrates the interval.
        partial = any(cycle.telemetry_completeness < .999 for cycle in request.cycles[-32:])
        model = self.partial if partial else self.foundation
        model_version = "partial_robust_lstm_v1" if partial else "foundation_lstm_full_telemetry_v1"
        draws=[]; variances=[]; ruls=[]; model.train()
        with torch.no_grad():
            for _ in range(20):
                soh, rul, _=model(x,c,0.0); draws.append(float(soh[0,0])); variances.append(float(torch.exp(soh[0,1]))); ruls.append(float(rul[0,0]))
        model.eval(); mean=float(np.mean(draws)); std=float(np.sqrt(np.mean(variances)+np.var(draws)))
        q=float(self.phase4["full_telemetry_conformal"]["multiplier"] if partial else self.phase3["conformal"]["calibration_multiplier"]); low=float(np.clip(mean-q*std,0,1.3)); high=float(np.clip(mean+q*std,0,1.3))
        ood_score=float(np.sqrt(np.mean(((values[-1]-self.ood["center"])/self.ood["scale"])**2))); ood=ood_score > float(self.ood["threshold"])
        if ood: action="ABSTAIN__CALIBRATION_REQUIRED"
        elif high-low > .15: action="MANUAL_REVIEW__UNCERTAINTY_HIGH"
        elif high < .70: action="URGENT_INSPECTION"
        elif high < .80: action="SERVICE_INSPECTION"
        elif high < .90: action="MONITOR_DEGRADATION"
        else: action="HEALTHY__CONTINUE_MONITORING"
        rul=float(np.expm1(np.mean(ruls)*self.preprocessor["rul_log_std"]+self.preprocessor["rul_log_mean"]))
        return {"model_version":model_version, "routing_policy":self.registry["routing_policy"], "soh":mean, "rul_cycles":max(0.0,rul), "interval_95":{"lower":low,"upper":high}, "predictive_std":std,
                "ood":{"score":ood_score,"flag":bool(ood)}, "recommended_action":action, "fault_signature_hypothesis":self._signature(request.source_name, request.cycles[-1].features),
                "limitations":self.registry["limits"]}


def db(): return sqlite3.connect(OUT / "battery_intelligence.db")
def record(request: TelemetryRequest, result):
    payload=request.model_dump(); event_id=str(uuid.uuid4()); prediction_id=str(uuid.uuid4()); received=utcnow(); payload_hash=canonical_hash(payload)
    with db() as con:
        last=con.execute("SELECT event_hash FROM telemetry_events ORDER BY received_at DESC LIMIT 1").fetchone(); previous=last[0] if last else "GENESIS"
        event_hash=canonical_hash({"previous":previous,"payload":payload_hash,"at":received})
        con.execute("INSERT INTO telemetry_events VALUES(?,?,?,?,?,?,?,?)",(event_id,received,request.battery_id,request.source_name,payload_hash,previous,event_hash,json.dumps(payload)))
        con.execute("INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",(prediction_id,event_id,received,result["model_version"],result["soh"],result["rul_cycles"],result["interval_95"]["lower"],result["interval_95"]["upper"],result["predictive_std"],result["ood"]["score"],int(result["ood"]["flag"]),result["recommended_action"],result["fault_signature_hypothesis"]))
    return event_id, prediction_id


app=FastAPI(title="Battery Intelligence API", version="0.1.0", description="Research decision-support service. Not a safety controller.")
engine: Engine | None = None
@app.on_event("startup")
def startup():
    global engine; engine=Engine()
@app.get("/health")
def health(): return {"status":"ok", "model_version":engine.registry["model_version"] if engine else None}
@app.get("/v1/models")
def models(): return engine.registry
@app.post("/v1/predict")
def predict(request: TelemetryRequest): return engine.predict(request)
@app.post("/v1/telemetry")
def ingest_and_predict(request: TelemetryRequest):
    result=engine.predict(request); event_id,prediction_id=record(request,result); return {"event_id":event_id,"prediction_id":prediction_id,**result}
@app.get("/v1/fleet/summary")
def fleet_summary():
    with db() as con:
        total=con.execute("SELECT count(*) FROM predictions").fetchone()[0]
        actions=dict(con.execute("SELECT action,count(*) FROM predictions GROUP BY action").fetchall())
        ood=con.execute("SELECT count(*) FROM predictions WHERE ood_flag=1").fetchone()[0]
    return {"prediction_count":total,"ood_abstentions":ood,"actions":actions}
@app.get("/v1/batteries/{battery_id}/history")
def battery_history(battery_id: str):
    with db() as con:
        rows=con.execute("SELECT e.received_at,p.soh,p.rul_cycles,p.interval_low,p.interval_high,p.ood_flag,p.action,p.fault_signature FROM predictions p JOIN telemetry_events e ON p.event_id=e.event_id WHERE e.battery_id=? ORDER BY e.received_at DESC LIMIT 100",(battery_id,)).fetchall()
    return {"battery_id":battery_id,"records":[dict(zip(["received_at","soh","rul_cycles","interval_low","interval_high","ood_flag","action","fault_signature"],r)) for r in rows]}
