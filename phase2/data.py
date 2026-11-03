from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE_TO_ID = {"CALCE": 0, "MIT": 1, "XJTU": 2}

# Deliberately excludes capacity, SOH/RUL labels, baseline-derived columns, and any
# target-derived availability field. These are inference-time physical features only.
FEATURES = [
    "voltage_mean", "voltage_std", "voltage_min", "voltage_max", "voltage_skew", "voltage_kurtosis", "voltage_slope", "voltage_entropy",
    "current_mean", "current_std", "current_min", "current_max", "current_skew", "current_kurtosis", "current_slope", "current_entropy",
    "temperature_mean", "temperature_std", "temperature_max", "temperature_slope", "temperature_entropy",
    "internal_resistance_ohm", "internal_resistance_change_ohm", "charge_duration_s", "cc_duration_s", "cv_duration_s",
    "charge_samples", "discharge_samples", "cc_samples", "cv_samples", "dqdv_peak_height", "dqdv_peak_voltage",
    "qdlin_min", "qdlin_variance", "qdlin_skew", "qdlin_kurtosis", "qdlin_log_abs_min",
    "temperature_available", "internal_resistance_ohm_available", "temperature_mean_available",
]


@dataclass
class Prepared:
    frame: pd.DataFrame
    features: list[str]
    imputer: "MedianImputer"
    scaler: "RobustScalerNumpy"
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    experiment: str
    holdout_source: str | None


@dataclass
class SequenceStore:
    """Lazy sequence index.

    Keeping every 32-cycle window as a dense array would require multiple GB of
    RAM for this dataset.  This object stores each cell once and materializes a
    window only when a DataLoader asks for it.
    """
    features_by_cell: list[np.ndarray]
    curves_by_cell: list[np.ndarray]
    targets: np.ndarray
    rul: np.ndarray
    rul_mask: np.ndarray
    domains: np.ndarray
    regimes: np.ndarray
    index: np.ndarray
    info: list[tuple[str, str, int]]
    lookback: int

    @property
    def nfeatures(self) -> int: return int(self.features_by_cell[0].shape[1])
    @property
    def shape(self) -> tuple[int, int, int]: return (len(self), self.lookback, self.nfeatures)
    def __len__(self) -> int: return int(len(self.index))
    def __getitem__(self, sample: int):
        cell, target = self.index[sample]
        return (self.features_by_cell[cell][target-self.lookback:target],
                self.curves_by_cell[cell][target-self.lookback:target],
                self.targets[sample], self.rul[sample], self.rul_mask[sample],
                self.domains[sample], self.regimes[sample])


def load_frame(path: Path) -> pd.DataFrame:
    path = Path(path)
    # Some managed Windows installations block PyArrow's compiled parquet DLL.
    # Phase 1 deliberately writes an equivalent CSV artifact, so use it only as
    # a transparent fallback rather than forcing the user to change the model.
    if path.suffix.lower() == ".csv":
        d = pd.read_csv(path, low_memory=False)
    else:
        try:
            d = pd.read_parquet(path)
        except (ImportError, OSError) as exc:
            csv_path = path.with_suffix(".csv")
            if not csv_path.exists():
                raise RuntimeError(f"Could not read {path} and no CSV fallback exists") from exc
            print(f"Parquet unavailable ({type(exc).__name__}); using Phase 1 CSV fallback: {csv_path}")
            d = pd.read_csv(csv_path, low_memory=False)
    required = {"cell_id", "source", "protocol", "cycle_index", "split", "soh", "rul_cycles", "eol_observed", "raw_voltage_curve_128"}
    missing = required - set(d.columns)
    if missing: raise ValueError(f"Phase 1 contract missing columns: {sorted(missing)}")
    d = d.sort_values(["cell_id", "cycle_index"]).reset_index(drop=True)
    # Model target should be physically bounded and finite. SOH can exceed 1 in
    # early formation cycles, so retain a broad but defensible engineering range.
    return d.loc[d.soh.between(0.0, 1.30)].copy()


def prepare(path: Path, experiment: str, holdout_source: str | None) -> Prepared:
    d = load_frame(path)
    if experiment == "mixed":
        train = d.split.eq("train"); val = d.split.eq("validation"); test = d.split.eq("test")
    elif experiment == "leave-one-source-out":
        if holdout_source not in SOURCE_TO_ID: raise ValueError("--holdout-source must be CALCE, MIT, or XJTU")
        train = d.source.ne(holdout_source) & d.split.eq("train")
        val = d.source.ne(holdout_source) & d.split.eq("validation")
        test = d.source.eq(holdout_source)
    else: raise ValueError(f"Unknown experiment {experiment}")
    if not train.any() or not val.any() or not test.any(): raise RuntimeError("One experiment partition is empty")
    features = [c for c in FEATURES if c in d.columns]
    if len(features) < 20: raise RuntimeError(f"Too few available feature columns: {len(features)}")
    imputer = MedianImputer()
    scaler = RobustScalerNumpy()
    x_train = imputer.fit_transform(d.loc[train, features]); scaler.fit(x_train)
    d["_feature_vector"] = list(scaler.transform(imputer.transform(d[features])).astype(np.float32))
    d["_curve_vector"] = d.raw_voltage_curve_128.map(_curve).tolist()
    d["_domain"] = d.source.map(SOURCE_TO_ID).astype("int64")
    # Regime is a train-only thresholding problem based on trailing capacity slope.
    slope = d.loc[train, "capacity_slope_20_cycle"].replace([np.inf, -np.inf], np.nan).dropna()
    q = slope.quantile([.33, .67]).to_numpy() if len(slope) else np.array([-.001, .001])
    s = d.capacity_slope_20_cycle.fillna(0.0).to_numpy()
    d["_regime"] = np.where(s <= q[0], 2, np.where(s <= q[1], 1, 0)).astype("int64") # 2=fast fade
    return Prepared(d, features, imputer, scaler, train.to_numpy(), val.to_numpy(), test.to_numpy(), experiment, holdout_source)


def _curve(x) -> np.ndarray:
    if isinstance(x, (list, tuple, np.ndarray)):
        a = np.asarray(x, dtype=np.float32).reshape(-1)
        if len(a) == 128 and np.isfinite(a).all(): return a
    if isinstance(x, str):
        # NumPy's CSV representation is whitespace-separated and may span lines.
        a=np.fromstring(x.strip().strip("[]"),sep=" ",dtype=np.float32)
        if len(a) == 128 and np.isfinite(a).all(): return a
    return np.zeros(128, dtype=np.float32)


def make_static(prep: Prepared, mask: np.ndarray):
    d = prep.frame.loc[mask]
    return np.stack(d._feature_vector.to_numpy()), d.soh.to_numpy(np.float32), d.rul_cycles.to_numpy(np.float32), d.eol_observed.to_numpy(bool), d


def make_sequences(prep: Prepared, mask: np.ndarray, lookback: int = 32):
    """History cycles [i-lookback, i) predict target cycle i; no target-row leakage."""
    allowed = set(prep.frame.loc[mask, "cell_id"])
    features_by_cell=[]; curves_by_cell=[]; targets=[]; ruls=[]; rulmask=[]; domains=[]; regimes=[]; index=[]; info=[]
    for cell, g in prep.frame.loc[prep.frame.cell_id.isin(allowed)].groupby("cell_id", sort=False):
        g = g.sort_values("cycle_index").reset_index(drop=True)
        if len(g) <= lookback: continue
        fv=np.stack(g._feature_vector.to_numpy()); cv=np.stack(g._curve_vector.to_numpy())
        cell_number=len(features_by_cell); features_by_cell.append(fv); curves_by_cell.append(cv)
        target_rows=np.arange(lookback,len(g),dtype=np.int32)
        valid=g.eol_observed.to_numpy(bool) & np.isfinite(g.rul_cycles.to_numpy(float))
        targets.extend(g.soh.to_numpy(np.float32)[target_rows]); ruls.extend(np.where(valid,g.rul_cycles,0.0)[target_rows].astype(np.float32))
        rulmask.extend(valid[target_rows]); domains.extend(g._domain.to_numpy(np.int64)[target_rows]); regimes.extend(g._regime.to_numpy(np.int64)[target_rows])
        index.extend((cell_number,int(i)) for i in target_rows)
        info.extend(zip(g.cell_id.iloc[target_rows],g.source.iloc[target_rows],g.cycle_index.iloc[target_rows].astype(int)))
    if not index: raise RuntimeError("No sequence samples: reduce --lookback or inspect cell histories")
    return SequenceStore(features_by_cell,curves_by_cell,np.asarray(targets,np.float32),np.asarray(ruls,np.float32),np.asarray(rulmask,bool),np.asarray(domains,np.int64),np.asarray(regimes,np.int64),np.asarray(index,np.int32),info,lookback)


def save_preprocessor(prep: Prepared, path: Path):
    import pickle
    with open(path,"wb") as f: pickle.dump({"features":prep.features,"imputer":prep.imputer,"scaler":prep.scaler},f)
    (path.with_suffix(".json")).write_text(json.dumps({"features":prep.features,"experiment":prep.experiment,"holdout_source":prep.holdout_source},indent=2))
class MedianImputer:
    def fit(self, x): self.median_=np.nanmedian(x,axis=0); self.median_[~np.isfinite(self.median_)]=0.; return self
    def transform(self,x):
        x=np.asarray(x,dtype=np.float32).copy(); bad=~np.isfinite(x); x[bad]=np.take(self.median_,np.where(bad)[1]); return x
    def fit_transform(self,x): return self.fit(x).transform(x)

class RobustScalerNumpy:
    def fit(self,x):
        self.center_=np.median(x,axis=0); q=np.percentile(x,[10,90],axis=0); self.scale_=q[1]-q[0]; self.scale_[self.scale_<1e-8]=1.; return self
    def transform(self,x): return ((np.asarray(x)-self.center_)/self.scale_).astype(np.float32)
