from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from phase2.data import FEATURES, MedianImputer, RobustScalerNumpy, SequenceStore, _curve, load_frame


# Availability columns encode acquisition-schema information.  They are useful
# operationally, but can also let a model identify a public source rather than
# learn degradation.  Every paper experiment must therefore report both the
# full feature set and this source-leakage ablation.
AVAILABILITY_MASK_FEATURES = {f for f in FEATURES if f.endswith("_available")}


@dataclass
class Phase3Data:
    frame: object
    features: list[str]
    train: np.ndarray
    validation: np.ndarray
    adaptation: np.ndarray
    test: np.ndarray
    imputer: object
    scaler: object
    rul_mean: float
    rul_std: float


def _cell_mask(frame, source, fraction, choose_adaptation):
    cells = sorted(frame.loc[frame.source.eq(source), "cell_id"].unique())
    # Hash partition is deterministic and is by cell, never by row/cycle.
    adapt = {c for c in cells if int(hashlib.sha256(str(c).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < fraction}
    if not adapt or len(adapt) == len(cells):
        cutoff = max(1, min(len(cells) - 1, round(len(cells) * fraction)))
        adapt = set(cells[:cutoff])
    selected = frame.cell_id.isin(adapt)
    return selected if choose_adaptation else ~selected


def _features(frame, include_availability_masks: bool) -> list[str]:
    selected = [f for f in FEATURES if f in frame.columns]
    if not include_availability_masks:
        selected = [f for f in selected if f not in AVAILABILITY_MASK_FEATURES]
    if not selected:
        raise RuntimeError("No inference-time features remain after feature selection")
    return selected


def _apply_label_mode(frame, label_mode: str):
    """Create an explicit SOH target before any split-specific preprocessing.

    `relative_early` is a label-harmonisation sensitivity analysis, not an
    assertion that it is universally superior. The per-cell baseline uses only
    the first ten recorded cycles of that cell and never future/test cells.
    """
    if label_mode == "native":
        frame["_soh_target"] = frame.soh.astype(float)
        return frame
    if label_mode != "relative_early":
        raise ValueError("label_mode must be native or relative_early")
    if "discharge_capacity_ah" not in frame.columns:
        raise ValueError("relative_early label mode requires discharge_capacity_ah")
    pieces = []
    for _, group in frame.groupby(["source", "cell_id"], sort=False):
        g = group.sort_values("cycle_index").copy()
        early = g.discharge_capacity_ah.replace([np.inf, -np.inf], np.nan).dropna().iloc[:10]
        baseline = float(np.median(early)) if len(early) else np.nan
        g["_soh_target"] = g.discharge_capacity_ah.astype(float) / baseline if np.isfinite(baseline) and baseline > 0 else np.nan
        pieces.append(g)
    out = pd.concat(pieces).sort_index()
    return out.loc[out._soh_target.between(0.0, 1.30)].copy()


def prepare(path: Path, holdout: str, adapt_fraction: float = 0.20,
            include_availability_masks: bool = True, label_mode: str = "native") -> Phase3Data:
    frame = load_frame(path)
    if holdout not in {"CALCE", "MIT", "XJTU"}:
        raise ValueError("holdout must be CALCE, MIT, or XJTU")
    frame = _apply_label_mode(frame, label_mode)
    train = frame.source.ne(holdout) & frame.split.eq("train")
    validation = frame.source.ne(holdout) & frame.split.eq("validation")
    adaptation = frame.source.eq(holdout) & _cell_mask(frame, holdout, adapt_fraction, True)
    test = frame.source.eq(holdout) & _cell_mask(frame, holdout, adapt_fraction, False)
    if not all(x.any() for x in (train, validation, adaptation, test)):
        raise RuntimeError("A Phase 3 partition is empty; choose another adapt fraction")
    features = _features(frame, include_availability_masks)
    imputer, scaler = MedianImputer(), RobustScalerNumpy()
    xtrain = imputer.fit_transform(frame.loc[train, features])
    scaler.fit(xtrain)
    frame["_feature_vector"] = list(scaler.transform(imputer.transform(frame[features])).astype(np.float32))
    frame["_curve_vector"] = frame.raw_voltage_curve_128.map(_curve).tolist()
    frame["_domain"] = frame.source.map({"CALCE": 0, "MIT": 1, "XJTU": 2}).astype("int64")
    # RUL is physically non-negative.  Retain SOH rows regardless, but exclude
    # malformed negative RUL labels from the optional RUL objective.
    observed = train & frame.eol_observed.astype(bool) & np.isfinite(frame.rul_cycles) & frame.rul_cycles.ge(0)
    log_rul = np.log1p(frame.loc[observed, "rul_cycles"].to_numpy(float))
    rul_mean, rul_std = float(np.mean(log_rul)), max(float(np.std(log_rul)), 1e-6)
    return Phase3Data(frame, features, train.to_numpy(), validation.to_numpy(), adaptation.to_numpy(), test.to_numpy(), imputer, scaler, rul_mean, rul_std)


def prepare_mixed(path: Path, include_availability_masks: bool = True,
                  label_mode: str = "native") -> Phase3Data:
    """Prepare the all-source foundation experiment.

    Phase 1 assigns train, validation and test at battery-cell level. Every
    source is represented in every partition, with no cell spanning partitions.
    """
    frame = load_frame(path)
    frame = _apply_label_mode(frame, label_mode)
    train = frame.split.eq("train")
    validation = frame.split.eq("validation")
    test = frame.split.eq("test")
    if not all(x.any() for x in (train, validation, test)):
        raise RuntimeError("Phase 1 mixed split is incomplete")
    features = _features(frame, include_availability_masks)
    imputer, scaler = MedianImputer(), RobustScalerNumpy()
    xtrain = imputer.fit_transform(frame.loc[train, features])
    scaler.fit(xtrain)
    frame["_feature_vector"] = list(scaler.transform(imputer.transform(frame[features])).astype(np.float32))
    frame["_curve_vector"] = frame.raw_voltage_curve_128.map(_curve).tolist()
    frame["_domain"] = frame.source.map({"CALCE": 0, "MIT": 1, "XJTU": 2}).astype("int64")
    observed = train & frame.eol_observed.astype(bool) & np.isfinite(frame.rul_cycles) & frame.rul_cycles.ge(0)
    log_rul = np.log1p(frame.loc[observed, "rul_cycles"].to_numpy(float))
    rul_mean, rul_std = float(np.mean(log_rul)), max(float(np.std(log_rul)), 1e-6)
    empty = np.zeros(len(frame), dtype=bool)
    return Phase3Data(frame, features, train.to_numpy(), validation.to_numpy(), empty, test.to_numpy(), imputer, scaler, rul_mean, rul_std)


def sequences(data: Phase3Data, mask, lookback):
    frame = data.frame
    # Keys include source defensively: external/OEM data need not preserve the
    # public-data convention that prefixes cell_id with its source.
    cells = set(map(tuple, frame.loc[mask, ["source", "cell_id"]].to_numpy()))
    xcells=[]; ccells=[]; y=[]; r=[]; rm=[]; dom=[]; idx=[]; info=[]
    selected = pd.MultiIndex.from_frame(frame[["source", "cell_id"]]).isin(pd.MultiIndex.from_tuples(cells, names=["source", "cell_id"]))
    for (_, cell), g in frame.loc[selected].groupby(["source", "cell_id"], sort=False):
        g = g.sort_values("cycle_index").reset_index(drop=True)
        if len(g) <= lookback: continue
        number=len(xcells); xcells.append(np.stack(g._feature_vector.to_numpy())); ccells.append(np.stack(g._curve_vector.to_numpy()))
        targets=np.arange(lookback, len(g), dtype=np.int32)
        cycle_rul = g.rul_cycles.to_numpy(float)
        observed = g.eol_observed.to_numpy(bool) & np.isfinite(cycle_rul) & (cycle_rul >= 0)
        raw_rul=np.where(observed, g.rul_cycles.to_numpy(float), 0.0)
        y.extend(g._soh_target.to_numpy(np.float32)[targets]); r.extend(((np.log1p(raw_rul)-data.rul_mean)/data.rul_std)[targets].astype(np.float32)); rm.extend(observed[targets])
        dom.extend(g._domain.to_numpy(np.int64)[targets]); idx.extend((number, int(i)) for i in targets)
        info.extend(zip(g.cell_id.iloc[targets], g.source.iloc[targets], g.cycle_index.iloc[targets].astype(int), raw_rul[targets], observed[targets]))
    if not idx: raise RuntimeError("No sequences; reduce lookback")
    # regime is unused in Phase 3 but retained for compatible lazy-store layout.
    return SequenceStore(xcells, ccells, np.asarray(y,np.float32), np.asarray(r,np.float32), np.asarray(rm,bool), np.asarray(dom,np.int64), np.zeros(len(idx),np.int64), np.asarray(idx,np.int32), info, lookback)
