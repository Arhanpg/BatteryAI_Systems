from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from torch.utils.data import Dataset


# These features in Phase 1 require a completed or substantially complete curve.
# Setting them to the training median (zero after robust scaling) is conservative:
# it never gives the model measurements that would be unavailable at partial charge.
CURVE_DEPENDENT = {
    "voltage_mean", "voltage_std", "voltage_min", "voltage_max", "voltage_skew", "voltage_kurtosis", "voltage_slope", "voltage_entropy",
    "current_mean", "current_std", "current_min", "current_max", "current_skew", "current_kurtosis", "current_slope", "current_entropy",
    "charge_duration_s", "cc_duration_s", "cv_duration_s", "charge_samples", "discharge_samples", "cc_samples", "cv_samples",
    "dqdv_peak_height", "dqdv_peak_voltage", "qdlin_min", "qdlin_variance", "qdlin_skew", "qdlin_kurtosis", "qdlin_log_abs_min",
}


@dataclass(frozen=True)
class PartialContract:
    fractions: tuple[float, ...]
    curve_dependent_features: tuple[str, ...]
    method: str


class PartialTelemetryDataset(Dataset):
    """Expose only a prefix of each voltage curve and mask full-curve features.

    This is a reproducible *proxy* experiment.  Phase 1 does not retain raw
    current/temperature traces, so it cannot recompute every engineered feature
    from a true partial cycle.  The output must therefore be interpreted as a
    conservative laboratory proxy, not as OEM partial-charge validation.
    """
    def __init__(self, store, features, fraction=1.0, augment=False, seed=42):
        self.store, self.features, self.fraction, self.augment = store, list(features), float(fraction), bool(augment)
        if not .10 <= self.fraction <= 1.0: raise ValueError("fraction must be within [0.10, 1.0]")
        self.mask_columns = np.array([i for i, f in enumerate(self.features) if f in CURVE_DEPENDENT], dtype=np.int64)
        self.rng = np.random.default_rng(seed)

    def __len__(self): return len(self.store)

    def __getitem__(self, index):
        x, curve, y, rul, rul_mask, domain, regime = self.store[index]
        frac = float(self.rng.choice([.25, .50, .75, 1.0])) if self.augment else self.fraction
        if frac >= .999: return x, curve, y, rul, rul_mask, domain, regime
        x, curve = x.copy(), curve.copy()
        observed = max(2, int(round(curve.shape[-1] * frac)))
        # Keep only the observed prefix; repeat its final observation rather than
        # inserting a numerical artefact such as zeros or NaNs.
        curve[..., observed:] = curve[..., observed - 1:observed]
        x[..., self.mask_columns] = 0.0
        return x, curve, y, rul, rul_mask, domain, regime
