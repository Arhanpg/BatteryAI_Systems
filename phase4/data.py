from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from torch.utils.data import Dataset


# Features requiring unavailable current/time/full-cycle measurements are masked
# for a partial cycle. Voltage-only features below are recomputed from the
# observed curve prefix instead of being copied from a completed cycle.
CURVE_DEPENDENT = {
    "voltage_mean", "voltage_std", "voltage_min", "voltage_max", "voltage_skew", "voltage_kurtosis", "voltage_slope", "voltage_entropy",
    "current_mean", "current_std", "current_min", "current_max", "current_skew", "current_kurtosis", "current_slope", "current_entropy",
    "charge_duration_s", "cc_duration_s", "cv_duration_s", "charge_samples", "discharge_samples", "cc_samples", "cv_samples",
    "dqdv_peak_height", "dqdv_peak_voltage", "qdlin_min", "qdlin_variance", "qdlin_skew", "qdlin_kurtosis", "qdlin_log_abs_min",
}
VOLTAGE_RECOMPUTABLE = {
    "voltage_mean", "voltage_std", "voltage_min", "voltage_max", "voltage_skew", "voltage_kurtosis", "voltage_slope", "voltage_entropy",
    "dqdv_peak_height", "dqdv_peak_voltage", "qdlin_min", "qdlin_variance", "qdlin_skew", "qdlin_kurtosis", "qdlin_log_abs_min",
}


@dataclass(frozen=True)
class PartialContract:
    fractions: tuple[float, ...]
    curve_dependent_features: tuple[str, ...]
    method: str


def _moments(a: np.ndarray):
    mean, std = float(a.mean()), float(a.std())
    if std < 1e-8:
        return mean, std, 0.0, 0.0
    z = (a - mean) / std
    return mean, std, float(np.mean(z ** 3)), float(np.mean(z ** 4) - 3.0)


def _entropy(a: np.ndarray):
    counts, _ = np.histogram(a, bins=min(16, max(2, len(a) // 2)))
    p = counts[counts > 0] / max(1, counts.sum())
    return float(-(p * np.log(p)).sum())


def voltage_prefix_features(prefix: np.ndarray) -> dict[str, float]:
    """Recompute quantities identifiable from an observed voltage prefix only."""
    v = np.asarray(prefix, dtype=float)
    mean, std, skew, kurt = _moments(v)
    slope = float(np.polyfit(np.arange(len(v)), v, 1)[0]) if len(v) > 1 else 0.0
    dv = np.gradient(v)
    dq_dv = 1.0 / np.maximum(np.abs(dv), 1e-5)
    peak = int(np.argmax(dq_dv))
    _, _, qskew, qkurt = _moments(dv)
    return {
        "voltage_mean": mean, "voltage_std": std, "voltage_min": float(v.min()), "voltage_max": float(v.max()),
        "voltage_skew": skew, "voltage_kurtosis": kurt, "voltage_slope": slope, "voltage_entropy": _entropy(v),
        "dqdv_peak_height": float(dq_dv[peak]), "dqdv_peak_voltage": float(v[peak]),
        "qdlin_min": float(dv.min()), "qdlin_variance": float(dv.var()), "qdlin_skew": qskew,
        "qdlin_kurtosis": qkurt, "qdlin_log_abs_min": float(np.log(np.maximum(np.abs(dv).min(), 1e-12))),
    }


class PartialTelemetryDataset(Dataset):
    """Voltage-only partial-cycle surrogate with recomputed prefix features.

    This is not an OEM partial-charge claim: Phase 1 retained voltage curves,
    not raw current/temperature traces. Current/time/full-cycle features are
    masked, while voltage-derived features are re-extracted from each prefix.
    """
    def __init__(self, store, features, imputer, scaler, fraction=1.0, augment=False, seed=42, mask_temperature=False):
        self.store, self.features, self.fraction, self.augment = store, list(features), float(fraction), bool(augment)
        if not .10 <= self.fraction <= 1.0:
            raise ValueError("fraction must be within [0.10, 1.0]")
        self.mask_columns = np.array([i for i, f in enumerate(self.features) if f in CURVE_DEPENDENT], dtype=np.int64)
        self.recompute_columns = {f: i for i, f in enumerate(self.features) if f in VOLTAGE_RECOMPUTABLE}
        self.imputer, self.scaler, self.mask_temperature = imputer, scaler, bool(mask_temperature)
        self.temperature_columns = np.array([i for i, f in enumerate(self.features) if f.startswith("temperature_") and not f.endswith("_available")], dtype=np.int64)
        self.rng = np.random.default_rng(seed)
        # A sample is a sliding window; recomputing the same cycle prefix for
        # every overlapping window would be both slow and error-prone. Cache at
        # the independent cell/fraction level instead. At most four float32
        # feature matrices per cell are retained.
        self._cell_cache: dict[tuple[int, float], np.ndarray] = {}

    def __len__(self): return len(self.store)

    def _replace_features(self, x, curve, fraction):
        """Return a complete cell feature matrix for one prefix fraction."""
        result = x.copy()
        result[..., self.mask_columns] = 0.0  # robust-scaled training median
        observed = max(4, int(round(curve.shape[-1] * fraction)))
        for timestep in range(curve.shape[0]):
            values = voltage_prefix_features(curve[timestep, :observed])
            raw = self.imputer.median_.copy()
            for name, value in values.items():
                if name in self.recompute_columns:
                    raw[self.recompute_columns[name]] = value
            transformed = self.scaler.transform(raw.reshape(1, -1))[0]
            for name, col in self.recompute_columns.items():
                result[timestep, col] = transformed[col]
        return result, observed

    def __getitem__(self, index):
        x, curve, y, rul, rul_mask, domain, regime = self.store[index]
        frac = float(self.rng.choice([.25, .50, .75, 1.0])) if self.augment else self.fraction
        if frac >= .999:
            x = x.copy()
            if self.mask_temperature:
                # Values are robust-scaled around the training-only median (0).
                # Availability flags, if present, are intentionally retained.
                x[..., self.temperature_columns] = 0.0
            return x, curve, y, rul, rul_mask, domain, regime
        cell, target = self.store.index[index]
        key = (int(cell), frac)
        if key not in self._cell_cache:
            all_x = self.store.features_by_cell[int(cell)]
            all_curve = self.store.curves_by_cell[int(cell)]
            self._cell_cache[key], _ = self._replace_features(all_x, all_curve, frac)
        x = self._cell_cache[key][target - self.store.lookback:target].copy()
        if self.mask_temperature:
            x[..., self.temperature_columns] = 0.0
        curve = curve.copy()
        observed = max(4, int(round(curve.shape[-1] * frac)))
        curve[..., observed:] = curve[..., observed - 1:observed]
        return x, curve, y, rul, rul_mask, domain, regime
