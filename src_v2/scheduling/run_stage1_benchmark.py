"""Stage 1 runner: Eq 1 exposure ablation & 4-estimator probabilistic benchmark across 5 cohorts."""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from .cohort_adapter import (
    CellTrajectory,
    load_event_segment_trajectories,
    load_ju325_trajectories,
    load_mit_trajectories,
    load_nasa_trajectories,
)
from .estimators import build_all_estimators
from .exposure import evaluate_exposure_ablation_cv


def _crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    from scipy.special import erf

    z = (y - mu) / np.maximum(sigma, 1e-6)
    phi = np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * np.pi)
    Phi = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    return sigma * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))


def _evaluate_estimator_cv(
    trajs: list[CellTrajectory],
    est_name: str,
    anchor_stride: int = 4,
    n_splits: int = 5,
    seed: int = 42,
) -> dict:
    n = len(trajs)
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, min(n_splits, max(n, 1)))

    cell_maes, cell_nlls, cell_crps, cell_covs, quick_sigmas = [], [], [], [], []
    t0 = time.perf_counter()

    for f_idx in folds:
        test_set = set(int(i) for i in f_idx)
        train_sub = [trajs[i] for i in range(n) if i not in test_set]
        test_sub = [trajs[i] for i in range(n) if i in test_set]
        if len(train_sub) < 3 or not test_sub:
            continue

        est = build_all_estimators(seed=seed)[est_name]
        est.fit(train_sub)
        quick_sigmas.append(float(est.quick_model.sigma_quick_))

        for tr in test_sub:
            st = est.init_state(tr)
            y_true_l, mu_l, sig_l, lo_l, hi_l = [], [], [], [], []
            for t in range(len(tr.h_true)):
                pred = est.predict_before_action(st, tr, t)
                if t >= 1:
                    y_true_l.append(float(tr.h_true[t]))
                    mu_l.append(pred.h_hat)
                    sig_l.append(pred.sigma)
                    lo_l.append(pred.lower_95)
                    hi_l.append(pred.upper_95)
                if t % anchor_stride == 0:
                    est.observe_diagnostic(st, tr, t, "full_rpt")
                elif t % 2 == 0:
                    est.observe_diagnostic(st, tr, t, "quick_test")
            if y_true_l:
                yt = np.asarray(y_true_l)
                mu = np.asarray(mu_l)
                sg = np.asarray(sig_l)
                lo = np.asarray(lo_l)
                hi = np.asarray(hi_l)
                cell_maes.append(float(np.mean(np.abs(yt - mu))))
                nll = 0.5 * np.log(2.0 * np.pi * sg ** 2) + 0.5 * ((yt - mu) / sg) ** 2
                cell_nlls.append(float(np.mean(nll)))
                cell_crps.append(float(np.mean(_crps_gaussian(yt, mu, sg))))
                cell_covs.append(float(np.mean((yt >= lo) & (yt <= hi))))

    elapsed_s = time.perf_counter() - t0
    return {
        "estimator": est_name,
        "n_cells": int(len(cell_maes)),
        "cell_mae_soh": float(np.mean(cell_maes)) if cell_maes else float("nan"),
        "cell_nll": float(np.mean(cell_nlls)) if cell_nlls else float("nan"),
        "cell_crps_soh": float(np.mean(cell_crps)) if cell_crps else float("nan"),
        "cell_cov95": float(np.mean(cell_covs)) if cell_covs else float("nan"),
        "mean_quick_sigma": float(np.mean(quick_sigmas)) if quick_sigmas else float("nan"),
        "runtime_s": float(elapsed_s),
    }


def run_stage1(project_root: str | Path = ".") -> dict:
    root = Path(project_root).resolve()
    data_dir = root / "data_v2"
    out_dir = root / "outputs_v2" / "a2_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    cohorts = {
        "MIT_CLEANED_445MB": load_mit_trajectories(data_dir, min_len=20, stride=15),
        "JU325_JOULE_RPT": load_ju325_trajectories(data_dir, min_len=8),
        "XJTU_NCM": load_event_segment_trajectories("XJTU", data_dir, min_diags=10),
        "CALCE_LCO": load_event_segment_trajectories("CALCE", data_dir, min_diags=10),
        "NASA_PCOE": load_nasa_trajectories(data_dir, min_len=12),
    }

    exp_rows = []
    est_rows = []
    for cname, trajs in cohorts.items():
        print(f"=== Cohort {cname}: N={len(trajs)} cells ===")
        exp_res = evaluate_exposure_ablation_cv(trajs, n_splits=5, seed=42)
        exp_res["cohort"] = cname
        exp_rows.append(exp_res)

        for ename in ("gbdt_conformal", "matern_gpr", "kalman_drift", "ec_ssm"):
            r = _evaluate_estimator_cv(trajs, ename, anchor_stride=4, n_splits=5, seed=42)
            r["cohort"] = cname
            est_rows.append(r)
            print(f"  {ename}: MAE={r['cell_mae_soh']:.4f}, NLL={r['cell_nll']:.3f}, Cov95={r['cell_cov95']:.3f}, q_sig={r['mean_quick_sigma']:.4f}, t={r['runtime_s']:.2f}s")

    exp_df = pd.DataFrame(exp_rows)
    est_df = pd.DataFrame(est_rows)
    exp_df.to_csv(out_dir / "stage1_exposure_ablation.csv", index=False)
    est_df.to_csv(out_dir / "stage1_estimator_benchmark.csv", index=False)
    summary = {"exposure_ablation": exp_rows, "estimator_benchmark": est_rows}
    with open(out_dir / "stage1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    run_stage1(Path(__file__).resolve().parents[2])
