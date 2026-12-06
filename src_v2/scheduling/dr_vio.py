"""Core DR-VIO mathematical engine: Bayes risk (Eq 2), preposterior VOI (Eq 3), & Adaptive Conformal (Eq 5)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import erf

# Precompute 21-point Gauss-Hermite nodes/weights for standard Normal N(0, 1) expectation
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(21)
_STD_NORM_Z = np.sqrt(2.0) * _GH_X
_STD_NORM_W = _GH_W / np.sqrt(np.pi)


def norm_cdf(x: np.ndarray | float) -> np.ndarray | float:
    return 0.5 * (1.0 + erf(np.asarray(x, dtype=float) / np.sqrt(2.0)))


@dataclass(frozen=True)
class DiagnosticCostConfig:
    """Unified physical cost and safety-risk parameters (explicitly parameterized for sensitivity analysis)."""

    h_crit: float = 0.80
    c_fs: float = 12.0            # False-safe penalty (dispatching battery actually <= h_crit)
    c_fa: float = 2.0             # False-alarm penalty (retiring battery actually > h_crit)
    c_full_rpt: float = 0.35      # Base cost of full RPT (energy + labor + downtime)
    c_quick_test: float = 0.08    # Base cost of quick diagnostic (EIS / Res_SS / HighC / fast pulse)
    dur_full_hr: float = 3.5      # Typical full RPT bay occupancy (hours)
    dur_quick_hr: float = 0.25    # Typical quick diagnostic occupancy (hours)
    alpha_target: float = 0.05    # ACI target miscoverage rate (95% coverage)
    aci_step_gamma: float = 0.08  # ACI multiplicative adaptation step
    p_audit_quota: float = 0.05   # Random full-RPT audit probability to prevent selection bias
    queue_shadow_lambda: float = 0.12  # Additional cost per normalized queue load [0, 1+]


def bayes_decision_risk(mu: float, sigma: float, h_crit: float, c_fs: float, c_fa: float) -> float:
    """Eq 2: Expected misclassification Bayes risk R(b) = min(c_fs * P(h <= h_crit), c_fa * P(h > h_crit))."""
    sig = max(float(sigma), 1e-5)
    p_fail = float(norm_cdf((h_crit - mu) / sig))
    return float(min(c_fs * p_fail, c_fa * (1.0 - p_fail)))


def expected_posterior_risk(
    mu: float,
    sigma: float,
    sigma_obs: float,
    h_crit: float,
    c_fs: float,
    c_fa: float,
) -> float:
    """Exact E_z[R(b^{a,z})] under Gaussian preposterior update with observation SD sigma_obs."""
    s2 = max(float(sigma) ** 2, 1e-10)
    r2 = max(float(sigma_obs) ** 2, 1e-10)
    w = s2 / (s2 + r2)
    post_sd = float(np.sqrt(max((1.0 - w) * s2, 1e-10)))
    mu_shift_sd = float(np.sqrt(max(w * s2, 0.0)))

    # Posterior means over standard normal quadrature z ~ N(0, 1)
    mu_posts = mu + mu_shift_sd * _STD_NORM_Z
    p_fails = 0.5 * (1.0 + erf((h_crit - mu_posts) / (np.sqrt(2.0) * post_sd)))
    risks = np.minimum(c_fs * p_fails, c_fa * (1.0 - p_fails))
    return float(np.sum(_STD_NORM_W * risks))


def compute_action_voi(
    mu: float,
    sigma_eff: float,
    sigma_quick_obs: float,
    sigma_full_obs: float,
    cfg: DiagnosticCostConfig,
    queue_load: float = 0.0,
    include_queue_cost: bool = False,
) -> dict[str, float]:
    """Eq 3 + Eq 4: Evaluate VOI_{i,t}(a) across {defer, quick_test, full_rpt}."""
    r_prior = bayes_decision_risk(mu, sigma_eff, cfg.h_crit, cfg.c_fs, cfg.c_fa)

    r_post_quick = expected_posterior_risk(mu, sigma_eff, sigma_quick_obs, cfg.h_crit, cfg.c_fs, cfg.c_fa)
    r_post_full = expected_posterior_risk(mu, sigma_eff, sigma_full_obs, cfg.h_crit, cfg.c_fs, cfg.c_fa)

    q_pen_quick = cfg.queue_shadow_lambda * queue_load * (cfg.dur_quick_hr / max(cfg.dur_full_hr, 0.1)) if include_queue_cost else 0.0
    q_pen_full = cfg.queue_shadow_lambda * queue_load if include_queue_cost else 0.0

    cost_quick = cfg.c_quick_test + q_pen_quick
    cost_full = cfg.c_full_rpt + q_pen_full

    voi_quick = (r_prior - r_post_quick) - cost_quick
    voi_full = (r_prior - r_post_full) - cost_full
    return {
        "r_prior": float(r_prior),
        "r_post_quick": float(r_post_quick),
        "r_post_full": float(r_post_full),
        "voi_defer": 0.0,
        "voi_quick": float(voi_quick),
        "voi_full": float(voi_full),
    }


@dataclass
class AdaptiveConformalState:
    """Eq 5: Online multiplicative Adaptive Conformal Inference (ACI) state."""

    scale_s: float = 1.0
    alpha_target: float = 0.05
    gamma: float = 0.08
    min_scale: float = 0.55
    max_scale: float = 3.00
    n_updates: int = 0
    n_misses: int = 0

    def update(self, y_true: float, mu_pred: float, sigma_raw: float) -> float:
        """Update calibration multiplier s_t from revealed full_rpt residual."""
        sig = max(float(sigma_raw), 1e-4)
        half_width = 1.96 * self.scale_s * sig
        err = 1.0 if abs(float(y_true) - float(mu_pred)) > half_width else 0.0
        self.n_updates += 1
        self.n_misses += int(err > 0.5)
        log_step = self.gamma * (err - self.alpha_target)
        self.scale_s = float(np.clip(self.scale_s * np.exp(log_step), self.min_scale, self.max_scale))
        return self.scale_s
