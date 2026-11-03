"""Phase 1 feature engineering for CALCE, MIT/Stanford, and XJTU.

The implementation is intentionally source-aware.  A shared final table is useful only
after each source has been parsed with its instrument-specific semantics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import time
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import pandas as pd
import scipy.io
from scipy import signal, stats

SOURCES = {"CALCE": "University of maryland", "MIT": "MIT Standford", "XJTU": "XJTU Dataset"}
NOMINAL_AH = {"CS2": 1.10, "CX2": 1.35}  # Verified family values; A123 intentionally absent.
CURVE_BINS = 128
# The supplied audit independently identifies these CALCE cycling cells as severely
# corrupted by file-boundary/counter semantics. They remain in raw per-cell parts for
# traceability but must not enter a model-ready table until a dedicated repair is verified.
CALCE_MANUAL_HOLDOUT = {"CALCE:CX2_3", "CALCE:CS2_3", "CALCE:CX2_8", "CALCE:CS2_9"}


@dataclass(frozen=True)
class Config:
    root: Path
    output: Path
    work_dir: Path
    seed: int = 42
    resume: bool = False
    raw_curves: bool = False
    max_cells: int | None = None  # smoke-test only; full run leaves unset


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def numeric(x: Any) -> np.ndarray:
    a = np.asarray(x, dtype=float).reshape(-1)
    return a[np.isfinite(a)]


def entropy(x: np.ndarray, bins: int = 32) -> float:
    x = numeric(x)
    if x.size < 4 or np.nanmax(x) == np.nanmin(x): return np.nan
    p, _ = np.histogram(x, bins=bins, density=False)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def curve_statistics(prefix: str, values: np.ndarray) -> dict[str, float]:
    x = numeric(values)
    out = {f"{prefix}_{k}": np.nan for k in ("mean", "std", "min", "max", "skew", "kurtosis", "slope", "entropy")}
    if x.size < 3: return out
    out.update({f"{prefix}_mean": float(np.mean(x)), f"{prefix}_std": float(np.std(x)),
                f"{prefix}_min": float(np.min(x)), f"{prefix}_max": float(np.max(x)),
                f"{prefix}_entropy": entropy(x)})
    if x.size >= 4 and np.std(x) > 0:
        out[f"{prefix}_skew"] = float(stats.skew(x, bias=False))
        out[f"{prefix}_kurtosis"] = float(stats.kurtosis(x, bias=False))
    out[f"{prefix}_slope"] = float(np.polyfit(np.arange(x.size), x, 1)[0])
    return out


def resample_curve(v: np.ndarray, q: np.ndarray | None) -> list[float] | None:
    v, = (numeric(v),)
    if v.size < 4: return None
    if q is not None:
        q = numeric(q)
        if q.size == v.size and np.ptp(q) > 1e-9:
            order = np.argsort(q); grid = np.linspace(q[order][0], q[order][-1], CURVE_BINS)
            return np.interp(grid, q[order], v[order]).astype(np.float32).tolist()
    return np.interp(np.linspace(0, v.size - 1, CURVE_BINS), np.arange(v.size), v).astype(np.float32).tolist()


def dq_features(q: np.ndarray | None, v: np.ndarray | None) -> dict[str, float]:
    out = {"dqdv_peak_height": np.nan, "dqdv_peak_voltage": np.nan,
           "qdlin_min": np.nan, "qdlin_variance": np.nan, "qdlin_skew": np.nan, "qdlin_kurtosis": np.nan,
           "qdlin_log_abs_min": np.nan}
    if q is None: return out
    q = numeric(q)
    out["qdlin_min"] = float(np.min(q)) if q.size else np.nan
    out["qdlin_variance"] = float(np.var(q)) if q.size else np.nan
    if q.size >= 4 and np.std(q) > 0:
        out["qdlin_skew"] = float(stats.skew(q, bias=False)); out["qdlin_kurtosis"] = float(stats.kurtosis(q, bias=False))
    if q.size: out["qdlin_log_abs_min"] = float(np.log10(max(abs(np.min(q)), 1e-12)))
    if v is None or q.size < 7: return out
    v = numeric(v)
    n = min(q.size, v.size); q, v = q[:n], v[:n]
    # Numerical gradients require a strictly increasing independent variable.
    # Instrument logs repeat voltage values, so collapse duplicates before dQ/dV.
    order=np.argsort(v); v, q=v[order], q[order]
    v_unique, inverse=np.unique(v, return_inverse=True)
    q_unique=np.array([q[inverse == k].mean() for k in range(len(v_unique))])
    v, q=v_unique, q_unique; n=len(v)
    if n < 7 or np.ptp(v) < 1e-9: return out
    # Smoothed numerical derivative; avoids raw gradient noise becoming a feature.
    window = min(n if n % 2 else n - 1, 11)
    qs = signal.savgol_filter(q, window, 2) if window >= 5 else q
    dqdv = np.gradient(qs, v)
    finite = np.isfinite(dqdv)
    if finite.any():
        idx = int(np.nanargmax(np.abs(dqdv[finite]))); ids = np.flatnonzero(finite)
        idx = int(ids[idx]); out["dqdv_peak_height"] = float(abs(dqdv[idx])); out["dqdv_peak_voltage"] = float(v[idx])
    return out


def event_features(v: Any, i: Any, t: Any = None, qd: Any = None, qc: Any = None,
                   temperature: Any = None, resistance: float = np.nan) -> dict[str, Any]:
    v, i = numeric(v), numeric(i)
    n = min(v.size, i.size)
    v, i = v[:n], i[:n]
    temp = numeric(temperature) if temperature is not None else np.array([])
    qd_arr = numeric(qd) if qd is not None else np.array([])
    qc_arr = numeric(qc) if qc is not None else np.array([])
    out: dict[str, Any] = {**curve_statistics("voltage", v), **curve_statistics("current", i),
                           **curve_statistics("temperature", temp), **dq_features(qd_arr, v),
                           "internal_resistance_ohm": resistance, "temperature_available": bool(temp.size > 0)}
    charge = i > 0; discharge = i < 0
    vmax = float(np.max(v)) if v.size else np.nan
    cv = charge & (v >= vmax - 0.01) if np.isfinite(vmax) else np.zeros(n, dtype=bool)
    cc = charge & ~cv
    out["charge_samples"] = int(charge.sum()); out["discharge_samples"] = int(discharge.sum())
    out["cc_samples"] = int(cc.sum()); out["cv_samples"] = int(cv.sum())
    if t is not None:
        tt = numeric(t)
        if tt.size >= n and n > 1:
            dt = np.diff(tt[:n], prepend=tt[0]); dt[dt < 0] = 0
            out["charge_duration_s"] = float(dt[charge].sum()); out["cc_duration_s"] = float(dt[cc].sum()); out["cv_duration_s"] = float(dt[cv].sum())
        else: out.update({"charge_duration_s": np.nan, "cc_duration_s": np.nan, "cv_duration_s": np.nan})
    else: out.update({"charge_duration_s": np.nan, "cc_duration_s": np.nan, "cv_duration_s": np.nan})
    out["discharge_capacity_ah"] = float(np.ptp(qd_arr)) if qd_arr.size else np.nan
    out["charge_capacity_ah"] = float(np.ptp(qc_arr)) if qc_arr.size else np.nan
    out["raw_voltage_curve_128"] = resample_curve(v, qd_arr if qd_arr.size else qc_arr)
    return out


class Parts:
    def __init__(self, cfg: Config): self.cfg = cfg; (cfg.output / "parts").mkdir(parents=True, exist_ok=True)
    def path(self, source: str, cell: str) -> Path:
        p = self.cfg.output / "parts" / source; p.mkdir(exist_ok=True); return p / f"{safe_name(cell)}.parquet"
    def exists(self, source: str, cell: str) -> bool: return self.path(source, cell).exists()
    def save(self, source: str, cell: str, rows: list[dict[str, Any]]):
        if rows: pd.DataFrame(rows).to_parquet(self.path(source, cell), index=False)
    def load_all(self) -> pd.DataFrame:
        files = sorted((self.cfg.output / "parts").glob("*/*.parquet"))
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def inventory(root: Path) -> pd.DataFrame:
    rows=[]
    for source, folder in SOURCES.items():
        base=root / folder
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() == ".zip":
                try:
                    with zipfile.ZipFile(p) as z:
                        rows.extend({"source":source,"archive":str(p.relative_to(root)),"member":m.filename,
                                     "member_bytes":m.file_size,"extension":Path(m.filename).suffix.lower()} for m in z.infolist() if not m.is_dir())
                except zipfile.BadZipFile:
                    rows.append({"source":source,"archive":str(p.relative_to(root)),"member":None,"member_bytes":None,"extension":None,"issue":"bad_zip"})
            elif p.is_file() and p.suffix.lower() in {".mat", ".xlsx", ".xls", ".csv"}:
                rows.append({"source":source,"archive":None,"member":str(p.relative_to(root)),"member_bytes":p.stat().st_size,"extension":p.suffix.lower()})
    return pd.DataFrame(rows)


def extract_member(z: zipfile.ZipFile, member: str, work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    # A unique name prevents collisions with an interrupted prior run.  This matters
    # especially for the 3-GB+ MIT archive members on Windows.
    dst = work / f"{hashlib.sha1((member + str(time.time_ns())).encode()).hexdigest()[:16]}_{Path(member).name}"
    with z.open(member) as src, open(dst, "xb") as out: shutil.copyfileobj(src, out, length=4 * 1024 * 1024)
    return dst


def writable_workdir(requested: Path) -> Path:
    """Use requested disk when writable; otherwise fall back to the OS temp volume.

    Windows ransomware/antivirus policies can allow Parquet output but deny arbitrary
    large MAT extraction in a project folder.  Failing early is worse than safely
    streaming via the system temp directory, which is also cleaned after each member.
    """
    try:
        requested.mkdir(parents=True, exist_ok=True)
        probe=requested / f".phase1_write_probe_{time.time_ns()}"
        with open(probe, "xb") as f: f.write(b"ok")
        probe.unlink()
        return requested
    except OSError:
        fallback=Path(tempfile.mkdtemp(prefix="batterytrust_phase1_"))
        print(f"WARNING: work directory {requested} is not writable; using {fallback}")
        return fallback


def calce(cfg: Config, parts: Parts) -> list[dict[str, Any]]:
    """Chronological per-workbook extraction with counter-reset-safe per-cycle capacity."""
    metadata=[]; root=cfg.root / SOURCES["CALCE"]
    archives=sorted(list(root.glob("CS2_*.zip")) + list(root.glob("CX2_*.zip")) + list(root.glob("A123_*.zip")))
    for archive in archives[:cfg.max_cells]:
        cell=archive.stem
        if cfg.resume and parts.exists("CALCE", cell): continue
        books=[]
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                if member.lower().endswith((".xlsx", ".xls")):
                    local=extract_member(z, member, cfg.work_dir)
                    try:
                        # ExcelFile retains a Windows file handle until explicitly closed;
                        # use a context manager so temporary archive members are removable.
                        with pd.ExcelFile(local) as xls:
                            channel=next((s for s in xls.sheet_names if str(s).lower().startswith("channel")), None)
                            if channel is None: continue
                            df=pd.read_excel(xls, sheet_name=channel)
                        cols={str(c).strip().lower():c for c in df.columns}
                        need={"cycle_index","voltage(v)","current(a)","discharge_capacity(ah)"}
                        if not need.issubset(cols): continue
                        dt=pd.to_datetime(df.get(cols.get("date_time")), errors="coerce")
                        books.append((dt.dropna().min() if dt.notna().any() else pd.NaT, member, df, cols))
                    except (ValueError, OSError, zipfile.BadZipFile) as exc:
                        # CALCE archives include a small number of legacy/non-workbook
                        # members with spreadsheet-looking names. Record via stdout and
                        # continue; valid Channel_* workbook members remain authoritative.
                        print(f"CALCE skipped unreadable member {archive.name}::{member}: {exc}")
                    finally: local.unlink(missing_ok=True)
        books.sort(key=lambda x: (x[0] if pd.notna(x[0]) else pd.Timestamp.max, x[1]))
        rows=[]; offset=0
        for _, member, df, cols in books:
            cycle=pd.to_numeric(df[cols["cycle_index"]], errors="coerce"); qd=pd.to_numeric(df[cols["discharge_capacity(ah)"]], errors="coerce")
            local_cycles=sorted(cycle.dropna().unique())
            for local_cycle in local_cycles:
                g=df.loc[cycle.eq(local_cycle)]; q=pd.to_numeric(g[cols["discharge_capacity(ah)"]],errors="coerce").to_numpy(float)
                # Counter may reset each cycle or be cumulative across the file: max-min is invariant to the file boundary.
                cap=float(np.nanmax(q)-np.nanmin(q)) if np.isfinite(q).any() else np.nan
                if not np.isfinite(cap) or cap < 0.02: continue
                get=lambda key: g[cols[key]].to_numpy() if key in cols else None
                feat=event_features(get("voltage(v)"),get("current(a)"),get("test_time(s)"), qd=q,
                    qc=get("charge_capacity(ah)"), temperature=get("temperature (c)_1"),
                    resistance=float(np.nanmedian(numeric(get("internal_resistance(ohm)")))) if "internal_resistance(ohm)" in cols and numeric(get("internal_resistance(ohm)")).size else np.nan)
                feat.update({"source":"CALCE","cell_id":f"CALCE:{cell}","protocol":cell.split("_")[0],"cycle_index":offset+int(local_cycle),
                             "source_file":archive.name,"source_member":member,"capacity_counter_method":"per_cycle_max_minus_min"})
                rows.append(feat)
            offset += len(local_cycles)
        parts.save("CALCE",cell,rows)
        metadata.append({"source":"CALCE","cell_id":f"CALCE:{cell}","protocol":cell.split("_")[0],"nominal_capacity_ah":NOMINAL_AH.get(cell.split("_")[0]),"cycles_extracted":len(rows)})
    return metadata


def is_ref_dtype(dtype: np.dtype) -> bool: return h5py.check_dtype(ref=dtype) is not None

def deref(f: h5py.File, obj: Any) -> np.ndarray:
    a=np.asarray(obj[()] if isinstance(obj,h5py.Dataset) else obj)
    if is_ref_dtype(a.dtype):
        vals=[deref(f, f[r]) for r in a.reshape(-1) if r]
        if len(vals)==1: return vals[0]
        return np.asarray(vals, dtype=object)
    return np.asarray(a).squeeze()


def h5_cycle(f: h5py.File, group: h5py.Group, field: str, idx: int) -> np.ndarray | None:
    if field not in group: return None
    refs=np.asarray(group[field]).reshape(-1)
    if idx >= refs.size: return None
    try: return numeric(deref(f, f[refs[idx]]) if is_ref_dtype(refs.dtype) else refs[idx])
    except Exception: return None


def mit(cfg: Config, parts: Parts) -> list[dict[str, Any]]:
    metadata=[]; archive=cfg.root / SOURCES["MIT"] / "archive.zip"; processed=0
    with zipfile.ZipFile(archive) as z:
        members=[m for m in z.namelist() if m.lower().endswith(".mat")]
        for member in members:
            # A completed prior run has one part per MATLAB struct/cell. Avoid
            # re-extracting a 2-3 GB archive member merely to discover that every
            # cell is already resumable. A deliberately fresh output directory
            # still processes every member normally.
            existing=list((cfg.output / "parts" / "MIT").glob(f"{safe_name(Path(member).stem)}_*.parquet"))
            if cfg.resume and existing:
                print(f"MIT resume: skipping completed archive member {member} ({len(existing)} cell parts)")
                continue
            local=extract_member(z, member, cfg.work_dir)
            try:
                with h5py.File(local,"r") as f:
                    batch=f["batch"]; summary_refs=np.asarray(batch["summary"]).reshape(-1); cycle_refs=np.asarray(batch["cycles"]).reshape(-1)
                    for idx, ref in enumerate(summary_refs):
                        cell=f"{Path(member).stem}_{idx}"
                        if cfg.max_cells and processed >= cfg.max_cells: break
                        processed += 1
                        if cfg.resume and parts.exists("MIT",cell): continue
                        s=f[ref]; c=f[cycle_refs[idx]]
                        q=numeric(deref(f,s["QDischarge"])); cycles=numeric(deref(f,s["cycle"])); ir=numeric(deref(f,s["IR"]))
                        rows=[]
                        for j, capacity in enumerate(q):
                            if not np.isfinite(capacity) or capacity <= 0: continue
                            v=h5_cycle(f,c,"V",j); i=h5_cycle(f,c,"I",j); t=h5_cycle(f,c,"t",j); temp=h5_cycle(f,c,"T",j); qdlin=h5_cycle(f,c,"Qdlin",j)
                            feat=event_features(v,i,t,qd=qdlin,temperature=temp,resistance=float(ir[j]) if j < ir.size else np.nan)
                            feat.update({"source":"MIT","cell_id":f"MIT:{cell}","protocol":Path(member).stem,"cycle_index":int(cycles[j]) if j < cycles.size else j+1,
                                         "discharge_capacity_ah":float(capacity),"source_file":archive.name,"source_member":member,"capacity_counter_method":"MIT_summary_QDischarge"})
                            rows.append(feat)
                        parts.save("MIT",cell,rows); metadata.append({"source":"MIT","cell_id":f"MIT:{cell}","protocol":Path(member).stem,"nominal_capacity_ah":np.nan,"cycles_extracted":len(rows)})
            finally: local.unlink(missing_ok=True)
            if cfg.max_cells and processed >= cfg.max_cells: break
    return metadata


def xjtu(cfg: Config, parts: Parts) -> list[dict[str, Any]]:
    metadata=[]; processed=0; root=cfg.root / SOURCES["XJTU"]
    for archive in sorted(root.glob("drive-download*.zip")):
        with zipfile.ZipFile(archive) as z:
            for member in sorted(m for m in z.namelist() if m.lower().endswith(".mat") and "battery-" in m.lower()):
                cell=f"{archive.stem}:{member}"
                if cfg.max_cells and processed >= cfg.max_cells: return metadata
                processed += 1
                if cfg.resume and parts.exists("XJTU",cell): continue
                local=extract_member(z, member, cfg.work_dir)
                try:
                    mat=scipy.io.loadmat(local,squeeze_me=True,struct_as_record=False); summary=mat["summary"]; data=np.atleast_1d(mat["data"])
                    caps=numeric(summary.discharge_capacity_Ah); rows=[]
                    for j, capacity in enumerate(caps):
                        if not np.isfinite(capacity) or capacity <= 0 or j >= len(data): continue
                        cyc=data[j]
                        feat=event_features(cyc.voltage_V,cyc.current_A,cyc.relative_time_min*60,qd=cyc.capacity_Ah,temperature=cyc.temperature_C)
                        feat.update({"source":"XJTU","cell_id":f"XJTU:{cell}","protocol":str(Path(member).parent),"cycle_index":j+1,
                                     "discharge_capacity_ah":float(capacity),"source_file":archive.name,"source_member":member,"capacity_counter_method":"XJTU_summary_discharge_capacity_Ah"})
                        rows.append(feat)
                    parts.save("XJTU",cell,rows); metadata.append({"source":"XJTU","cell_id":f"XJTU:{cell}","protocol":str(Path(member).parent),"nominal_capacity_ah":np.nan,"cycles_extracted":len(rows)})
                finally: local.unlink(missing_ok=True)
    return metadata


def add_labels_splits(frame: pd.DataFrame, meta: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame,pd.DataFrame]:
    frame=frame.sort_values(["cell_id","cycle_index"]).copy()
    # Scientific QC gate: retain all raw parts, but exclude only evidence-backed
    # corrupted cells and physically implausible CALCE capacity rows from training.
    frame["qc_included_model_ready"] = True
    frame.loc[frame.cell_id.isin(CALCE_MANUAL_HOLDOUT), "qc_included_model_ready"] = False
    family=frame.cell_id.str.extract(r"CALCE:(CS2|CX2)_", expand=False)
    family_nominal=family.map(NOMINAL_AH)
    implausible=(family_nominal.notna() & ((frame.discharge_capacity_ah < 0.02) | (frame.discharge_capacity_ah > family_nominal * 1.50)))
    frame.loc[implausible, "qc_included_model_ready"] = False
    frame["qc_exclusion_reason"] = np.where(frame.cell_id.isin(CALCE_MANUAL_HOLDOUT), "known_CALCE_counter_corruption", np.where(implausible, "implausible_CALCE_capacity", ""))
    frame=frame.loc[frame.qc_included_model_ready].copy()
    baseline=frame.groupby("cell_id")["discharge_capacity_ah"].transform(lambda x: x.iloc[:min(10,len(x))].median())
    frame["baseline_capacity_ah"]=baseline; frame["soh_relative_baseline"]=frame["discharge_capacity_ah"]/baseline
    nominal=meta.set_index("cell_id")["nominal_capacity_ah"]
    frame["nominal_capacity_ah"]=frame.cell_id.map(nominal); frame["soh_nominal"]=frame.discharge_capacity_ah/frame.nominal_capacity_ah
    frame["soh"] = frame["soh_nominal"].fillna(frame["soh_relative_baseline"])
    frame["soh_label_basis"]=np.where(frame.nominal_capacity_ah.notna(),"nominal_capacity", "relative_baseline")
    eol=frame.groupby("cell_id").apply(lambda g: g.loc[g.soh <= .80,"cycle_index"].min(),include_groups=False).rename("eol_cycle")
    frame["eol_cycle"]=frame.cell_id.map(eol); frame["eol_observed"]=frame.eol_cycle.notna(); frame["rul_cycles"]=frame.eol_cycle-frame.cycle_index
    # Deterministic cell-wise, source-stratified split; no row can leak across partitions.
    assignments=[]
    # Split only cells that passed the model-ready QC gate. Keeping excluded cells
    # in this file would make downstream experiment manifests inconsistent.
    eligible_meta=meta.loc[meta.cell_id.isin(frame.cell_id.unique())]
    for source,cells in eligible_meta.groupby("source")["cell_id"]:
        ids=sorted(cells.unique(),key=lambda x: hashlib.sha256(f"{cfg.seed}:{x}".encode()).hexdigest()); n=len(ids)
        for k,cell in enumerate(ids):
            split="train" if k < round(.70*n) else ("validation" if k < round(.85*n) else "test")
            assignments.append({"cell_id":cell,"source":source,"split":split})
    split=pd.DataFrame(assignments); frame=frame.merge(split,on=["cell_id","source"],how="left")
    # Explicit masks make cross-source missingness a model input, never an imputation fiction.
    feature_cols=[c for c in frame.columns if c.startswith(("voltage_","current_","temperature_","cc_","cv_","qdlin_","dqdv_","internal_","charge_","discharge_"))]
    for c in feature_cols: frame[f"{c}_available"]=frame[c].notna().astype("int8")
    frame["internal_resistance_change_ohm"]=frame.internal_resistance_ohm-frame.groupby("cell_id").internal_resistance_ohm.transform(lambda x:x.iloc[:min(10,len(x))].median())
    frame["capacity_slope_20_cycle"]=frame.groupby("cell_id").discharge_capacity_ah.transform(lambda x:x.rolling(20,min_periods=5).apply(lambda z:np.polyfit(np.arange(len(z)),z,1)[0],raw=False))
    return frame,split


def main():
    p=argparse.ArgumentParser(description="BatteryTrust Phase 1 all-source feature pipeline")
    p.add_argument("--root",type=Path,required=True); p.add_argument("--output",type=Path,required=True); p.add_argument("--work-dir",type=Path,required=True)
    p.add_argument("--all-sources",action="store_true",required=True); p.add_argument("--resume",action="store_true"); p.add_argument("--seed",type=int,default=42); p.add_argument("--max-cells",type=int)
    args=p.parse_args(); cfg=Config(args.root,args.output,args.work_dir,args.seed,args.resume,max_cells=args.max_cells)
    missing=[s for s,d in SOURCES.items() if not (cfg.root/d).is_dir()]
    if missing: raise FileNotFoundError(f"Required source folders missing: {missing}")
    cfg.output.mkdir(parents=True,exist_ok=True); cfg=replace(cfg,work_dir=writable_workdir(cfg.work_dir))
    inv=inventory(cfg.root); inv.to_csv(cfg.output/"inventory.csv",index=False)
    parts=Parts(cfg); start=time.time(); meta=calce(cfg,parts)+mit(cfg,parts)+xjtu(cfg,parts)
    frame=parts.load_all(); source_found=set(frame.source.unique()) if not frame.empty else set()
    if source_found != set(SOURCES): raise RuntimeError(f"No final dataset: required {sorted(SOURCES)}, parsed {sorted(source_found)}")
    metadata=pd.DataFrame(meta).drop_duplicates("cell_id",keep="last")
    # Resumed cell metadata can be rebuilt directly from features if prior metadata was not retained.
    fallback=frame.groupby(["source","cell_id","protocol"],as_index=False).agg(cycles_extracted=("cycle_index","count")); fallback["nominal_capacity_ah"]=fallback.cell_id.map(lambda c:NOMINAL_AH.get(c.split(":")[-1].split("_")[0]))
    metadata=pd.concat([metadata,fallback]).drop_duplicates("cell_id",keep="first")
    final,splits=add_labels_splits(frame,metadata,cfg)
    final.to_parquet(cfg.output/"model_ready_all_sources.parquet",index=False); final.to_csv(cfg.output/"model_ready_all_sources.csv",index=False)
    metadata.to_csv(cfg.output/"cell_metadata.csv",index=False); splits.to_csv(cfg.output/"split_assignment.csv",index=False)
    dictionary=pd.DataFrame({"column":final.columns,"dtype":[str(final[c].dtype) for c in final.columns],"description":["native feature / label / provenance; fit transformations on training cells only"]*len(final.columns)})
    dictionary.to_csv(cfg.output/"feature_dictionary.csv",index=False)
    quality={"rows":len(final),"cells":int(final.cell_id.nunique()),"sources":final.source.value_counts().to_dict(),"splits":final.split.value_counts().to_dict(),"eol_observed_rows":int(final.eol_observed.sum()),"excluded_known_corrupt_CALCE_cells":sorted(CALCE_MANUAL_HOLDOUT),"elapsed_seconds":round(time.time()-start,1)}
    (cfg.output/"quality_report.json").write_text(json.dumps(quality,indent=2),encoding="utf-8")
    manifest={"created_at_utc":datetime.now(timezone.utc).isoformat(),"config":{**asdict(cfg),"root":str(cfg.root),"output":str(cfg.output),"work_dir":str(cfg.work_dir)},"schemas":{"CALCE":["Channel_*: V/I/Q/cycle/time/resistance; temp only A123"],"MIT":["batch.summary: QDischarge/IR/Tavg/Tmax/Tmin; batch.cycles: V/I/T/t/Qdlin"],"XJTU":["summary.discharge_capacity_Ah; data: voltage/current/capacity/temperature/time"]}}
    (cfg.output/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(quality,indent=2))
