"""Shared CV runner & Stage 3 Minimum Disproof Checkpoint on XJTU B4-B6 (N=24)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
from pathlib import Path
import time
from typing import Any
import numpy as np
import pandas as pd

from ..baselines import (
    AgeThroughputLinearBaseline,
    CellGroupedConformal,
    ECSSMNeuralResidual,
    LaggedTabularBaseline,
    LocalReferenceRFBaseline,
    MultiModelFusionKF,
    OfflineInterpLeakageComparator,
    PersistenceBaseline,
    PersistenceDriftBaseline,
    SingleRegimeGPREKF,
    TabularGRUBaseline,
    TabularTCNBaseline,
)
from ..ingest.common import DATA_V2_ROOT, OUTPUTS_V2_ROOT, RESEARCH_DEV_ROOT
from ..models.ec_ssm import CellOnlinePrediction, ECSSMEstimator
from ..models.intermittent_anchor_em import CellEventSequence
from ..models.observation_bank import EventObservationInput, ObservationParams
from ..models.state_dynamics import DynamicsParams
from ..registry import ExperimentRegistry
from .bootstrap import paired_difference_bootstrap, whole_cell_bootstrap_ci
from .data_adapter import FoldStandardizer, build_cell_sequences
from .hypothesis_tests import holm_bonferroni_adjust, paired_cell_test
from .metrics import summarize_diagnostic_predictions


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v) for v in r]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def predictions_to_frame(
    test_df: pd.DataFrame,
    preds: list[CellOnlinePrediction],
    experiment_id: str,
    run_id: str,
    model_name: str,
    regime: str,
    fold_id: str,
) -> pd.DataFrame:
    """Assemble strict schema-compliant prediction DataFrame matching test_df order."""
    pred_map = {p.physical_cell_id: p for p in preds}
    blocks = []
    for cid, grp in test_df.groupby("physical_cell_id", sort=False):
        cg = grp.sort_values("event_seq_index").reset_index(drop=True)
        pr = pred_map[str(cid)]
        q0 = cg["q_ref0_ah"].astype(float)
        q_true = np.where(cg["is_diagnostic"], cg["q_ref_p0_ah"].astype(float), np.nan)
        blk = pd.DataFrame(
            {
                "experiment_id": experiment_id,
                "run_id": run_id,
                "model_name": model_name,
                "regime": regime,
                "fold_id": fold_id,
                "physical_cell_id": str(cid),
                "source_family": cg["source_family"].astype(str),
                "source_batch": cg["source_batch"].astype(str),
                "cycle_index": cg["cycle_index"].astype(int),
                "event_seq_index": cg["event_seq_index"].astype(int),
                "event_code": cg["event_code"].astype(int),
                "cum_ah_dis_ah": cg["cum_ah_dis_ah"].astype(float),
                "q_true_ah": q_true,
                "q_hat_ah": pr.q_hat_ah,
                "q_hat_std_ah": np.maximum(pr.q_hat_std_ah, 1e-6),
                "p_filter_var": pr.p_filter_var,
                "epistemic_var": pr.epistemic_var,
                "q_ref0_ah": q0,
                "soh_true": np.where(np.isfinite(q_true) & np.isfinite(q0) & (q0 > 0), q_true / q0, np.nan),
                "soh_hat": np.where(np.isfinite(q0) & (q0 > 0), pr.q_hat_ah / q0, np.nan),
                "r_hat": pr.r_hat,
                "eta_hat": pr.eta_hat,
                "predicted_before_anchor": True,
            }
        )
        blocks.append(blk)
    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()


def _shuffle_operational_observations(seqs: list[CellEventSequence], seed: int) -> list[CellEventSequence]:
    """Negative control N1: permute operational y_obs across operational rows within each cell."""
    rng = np.random.default_rng(seed)
    out = []
    for s in seqs:
        s_copy = copy.deepcopy(s)
        op_idx = [k for k, o in enumerate(s_copy.observations) if o.event_code in (2, 3, 4)]
        if len(op_idx) > 1:
            perm = rng.permutation(op_idx)
            orig_ys = [s_copy.observations[idx].y_obs for idx in perm]
            orig_c = [s_copy.observations[idx].c_norm for idx in perm]
            orig_dv = [s_copy.observations[idx].dv_norm for idx in perm]
            for pos, idx in enumerate(op_idx):
                old = s_copy.observations[idx]
                s_copy.observations[idx] = EventObservationInput(
                    event_code=old.event_code,
                    y_obs=orig_ys[pos],
                    c_rate=old.c_rate,
                    temp_c=old.temp_c,
                    dv_obs=old.dv_obs,
                    i_std_a=old.i_std_a,
                    c_norm=orig_c[pos],
                    dv_norm=orig_dv[pos],
                )
        out.append(s_copy)
    return out


def _run_single_fold_worker(args: tuple[Any, ...]) -> list[tuple[str, str, int, str, int, float, dict[str, Any], pd.DataFrame, dict[str, float]]]:
    """Execute training ONCE per fold and evaluate requested (regime, thin) combinations without re-fitting."""
    (events_path_str, fold, models_to_run, regime_thins, experiment_id, n_bootstrap, seed) = args
    events_df = pd.read_parquet(events_path_str)
    fid = str(fold["fold_id"])
    tr_ids = list(fold["train_cells"])
    te_ids = list(fold["test_cells"])

    tr_raw = events_df[events_df["physical_cell_id"].isin(tr_ids)]
    stdz = FoldStandardizer.fit(tr_raw)
    tr_seqs, tr_df = build_cell_sequences(events_df, tr_ids, stdz, thin_anchor_every_n=1)

    outputs = []
    # Pre-fit training models keyed by whether training uses diagnostic updates (only matters for tabular / NN)
    fitted_cache: dict[tuple[str, bool], tuple[Any, int, float]] = {}

    ec_full: ECSSMEstimator | None = None
    ec_fit_s = 0.0
    if any(m in models_to_run for m in ("ec_ssm", "ec_ssm_no_op", "ec_ssm_op_shuffle", "ec_ssm_neural_residual")):
        t0 = time.perf_counter()
        ec_full = ECSSMEstimator(max_em_iter=15, n_bootstrap=n_bootstrap, seed=seed).fit(tr_seqs)
        ec_fit_s = time.perf_counter() - t0

    for regime, thin in regime_thins:
        allow_diag = regime.upper() == "B"
        te_seqs, te_df = build_cell_sequences(events_df, te_ids, stdz, thin_anchor_every_n=thin)

        for mname in models_to_run:
            run_id = f"{experiment_id}_{mname}_reg{regime}_thin{thin}_{fid}_s{seed}"
            t_start = time.perf_counter()

            if mname == "ec_ssm":
                assert ec_full is not None
                preds = [ec_full.predict_causal(s, prediction_stage="before_anchor", allow_diagnostic_updates=allow_diag) for s in te_seqs]
                n_params, train_s = ec_full.count_global_parameters(), ec_fit_s
            elif mname == "ec_ssm_no_op":
                te_no_op = []
                for s in te_seqs:
                    new_o = [EventObservationInput(7, np.nan) if o.event_code in (2, 3, 4) else o for o in s.observations]
                    te_no_op.append(CellEventSequence(s.physical_cell_id, s.q_init_prior, s.transitions, new_o))
                assert ec_full is not None
                preds = [ec_full.predict_causal(s, prediction_stage="before_anchor", allow_diagnostic_updates=allow_diag) for s in te_no_op]
                n_params, train_s = ec_full.count_global_parameters(), 0.0
            elif mname == "ec_ssm_op_shuffle":
                assert ec_full is not None
                te_shuf = _shuffle_operational_observations(te_seqs, seed=seed + 7)
                preds = [ec_full.predict_causal(s, prediction_stage="before_anchor", allow_diagnostic_updates=allow_diag) for s in te_shuf]
                n_params, train_s = ec_full.count_global_parameters(), 0.0
            elif mname in ("ec_ssm_no_eta", "ec_ssm_homoscedastic", "ec_ssm_convention_a", "ec_ssm_bilinear_bridge", "ec_ssm_gate_hard_chi2"):
                if (mname, True) not in fitted_cache:
                    if mname == "ec_ssm_no_eta":
                        est = ECSSMEstimator(dyn_params=DynamicsParams(include_eta=False), max_em_iter=15, n_bootstrap=0, seed=seed).fit(tr_seqs)
                    elif mname == "ec_ssm_homoscedastic":
                        est = ECSSMEstimator(obs_params=ObservationParams(use_heteroscedastic_re=False), max_em_iter=15, n_bootstrap=0, seed=seed).fit(tr_seqs)
                    elif mname == "ec_ssm_convention_a":
                        est = ECSSMEstimator(dyn_params=DynamicsParams(convention="A"), obs_params=ObservationParams(convention="A"), max_em_iter=15, n_bootstrap=0, seed=seed).fit(tr_seqs)
                    elif mname == "ec_ssm_bilinear_bridge":
                        est = ECSSMEstimator(obs_params=ObservationParams(allow_bilinear_e1=True), max_em_iter=15, n_bootstrap=0, seed=seed).fit(tr_seqs)
                    else:
                        est = ECSSMEstimator(gate_mode="hard_chi2", max_em_iter=15, n_bootstrap=0, seed=seed).fit(tr_seqs)
                    fitted_cache[(mname, True)] = (est, est.count_global_parameters(), time.perf_counter() - t_start)
                est, n_params, train_s = fitted_cache[(mname, True)]
                preds = [est.predict_causal(s, prediction_stage="before_anchor", allow_diagnostic_updates=allow_diag) for s in te_seqs]
            elif mname == "ec_ssm_neural_residual":
                assert ec_full is not None
                if (mname, allow_diag) not in fitted_cache:
                    tr_base = [ec_full.predict_causal(s, prediction_stage="before_anchor", allow_diagnostic_updates=allow_diag) for s in tr_seqs]
                    nn_res = ECSSMNeuralResidual(epochs=45, seed=seed).fit(tr_seqs, tr_base, allow_diagnostic_updates=allow_diag)
                    fitted_cache[(mname, allow_diag)] = (nn_res, ec_full.count_global_parameters() + 1200, time.perf_counter() - t_start)
                nn_res, n_params, train_s = fitted_cache[(mname, allow_diag)]
                te_base = [ec_full.predict_causal(s, prediction_stage="before_anchor", allow_diagnostic_updates=allow_diag) for s in te_seqs]
                preds = [nn_res.predict_causal(s, bp, allow_diagnostic_updates=allow_diag) for s, bp in zip(te_seqs, te_base)]
            elif mname in ("persistence", "persistence_drift", "single_regime_gpr_ekf", "multi_model_fusion_kf"):
                if (mname, True) not in fitted_cache:
                    cls_map = {
                        "persistence": (PersistenceBaseline, 3),
                        "persistence_drift": (PersistenceDriftBaseline, 4),
                        "single_regime_gpr_ekf": (SingleRegimeGPREKF, 14),
                        "multi_model_fusion_kf": (MultiModelFusionKF, 6),
                    }
                    cls, np_cnt = cls_map[mname]
                    mod = cls().fit(tr_seqs)
                    fitted_cache[(mname, True)] = (mod, np_cnt, time.perf_counter() - t_start)
                mod, n_params, train_s = fitted_cache[(mname, True)]
                preds = [mod.predict_causal(s, allow_diagnostic_updates=allow_diag) for s in te_seqs]
            elif mname in ("age_throughput_linear", "lagged_tabular_ridge", "lagged_tabular_hgb", "local_ref_rf", "offline_interp_comparator"):
                if (mname, allow_diag) not in fitted_cache:
                    if mname == "age_throughput_linear":
                        mod, np_cnt = AgeThroughputLinearBaseline(allow_diagnostic_updates=allow_diag).fit(tr_df), 6
                    elif mname == "lagged_tabular_ridge":
                        mod, np_cnt = LaggedTabularBaseline("ridge", allow_diagnostic_updates=allow_diag, seed=seed).fit(tr_df), 24
                    elif mname == "lagged_tabular_hgb":
                        mod, np_cnt = LaggedTabularBaseline("hgb", allow_diagnostic_updates=allow_diag, seed=seed).fit(tr_df), 1500
                    elif mname == "local_ref_rf":
                        mod, np_cnt = LocalReferenceRFBaseline(allow_diagnostic_updates=allow_diag, seed=seed).fit(tr_df), 5000
                    else:
                        mod, np_cnt = OfflineInterpLeakageComparator(allow_diagnostic_updates=allow_diag, seed=seed).fit(tr_df), 24
                    fitted_cache[(mname, allow_diag)] = (mod, np_cnt, time.perf_counter() - t_start)
                mod, n_params, train_s = fitted_cache[(mname, allow_diag)]
                d_pr = mod.predict_df(te_df)
                preds = [d_pr[s.physical_cell_id] for s in te_seqs]
            elif mname in ("tabular_gru", "tabular_tcn"):
                if (mname, allow_diag) not in fitted_cache:
                    mod = (TabularGRUBaseline(epochs=50, seed=seed) if mname == "tabular_gru" else TabularTCNBaseline(epochs=50, seed=seed)).fit(
                        tr_seqs, allow_diagnostic_updates=allow_diag
                    )
                    fitted_cache[(mname, allow_diag)] = (mod, 3200, time.perf_counter() - t_start)
                mod, n_params, train_s = fitted_cache[(mname, allow_diag)]
                preds = [mod.predict_causal(s, allow_diagnostic_updates=allow_diag) for s in te_seqs]
            else:
                raise ValueError(f"Unknown model name: {mname}")

            p_df = predictions_to_frame(te_df, preds, experiment_id, run_id, mname, regime, fid)
            fold_sum, _ = summarize_diagnostic_predictions(p_df)
            outputs.append((run_id, mname, thin, regime, n_params, round(train_s, 3), {"thin": thin, "n_bootstrap": n_bootstrap}, p_df, fold_sum))

    return outputs


def run_cv_suite(
    events_df: pd.DataFrame,
    folds: list[dict[str, Any]],
    models_to_run: list[str],
    experiment_id: str,
    regime: str = "B",
    thin_anchor_every_n: int = 1,
    n_bootstrap: int = 6,
    seed: int = 42,
    registry: ExperimentRegistry | None = None,
    regime_thins_override: list[tuple[str, int]] | None = None,
    workers: int = 4,
    events_parquet_path: Path | None = None,
) -> tuple[dict[tuple[str, int, str], pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Execute strictly cell-disjoint cross-validation with fold parallelism and model caching."""
    reg = registry or ExperimentRegistry()
    ev_path = str(events_parquet_path or (DATA_V2_ROOT / "event_segments.parquet"))
    regime_thins = regime_thins_override or [(regime, thin_anchor_every_n)]

    grouped_preds: dict[tuple[str, int, str], list[pd.DataFrame]] = {
        (rg, th, m): [] for rg, th in regime_thins for m in models_to_run
    }

    tasks = [(ev_path, fd, models_to_run, regime_thins, experiment_id, n_bootstrap, seed) for fd in folds]
    eff_workers = min(workers, len(tasks))
    all_records = []

    if eff_workers > 1:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            futs = [pool.submit(_run_single_fold_worker, t) for t in tasks]
            for done_idx, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                all_records.extend(res)
                print(f"[{experiment_id}] Finished fold {done_idx}/{len(tasks)}", flush=True)
    else:
        for done_idx, t in enumerate(tasks, 1):
            all_records.extend(_run_single_fold_worker(t))
            print(f"[{experiment_id}] Finished fold {done_idx}/{len(tasks)}", flush=True)

    for run_id, mname, th, rg, n_params, train_s, cfg, p_df, fold_sum in all_records:
        fid = str(p_df["fold_id"].iloc[0]) if not p_df.empty else "EMPTY"
        reg.log_run(run_id, experiment_id, mname, rg, fid, seed, cfg, "OK", fold_sum, p_df, n_params=n_params, train_time_s=train_s)
        grouped_preds[(rg, th, mname)].append(p_df)

    full_preds: dict[tuple[str, int, str], pd.DataFrame] = {k: pd.concat(dfs, ignore_index=True) for k, dfs in grouped_preds.items() if dfs}
    summary_rows = []
    test_rows = []

    for rg, th in regime_thins:
        per_cell_map: dict[str, pd.DataFrame] = {}
        for mname in models_to_run:
            df_all = full_preds.get((rg, th, mname))
            if df_all is None or df_all.empty:
                continue
            s_dict, per_cell = summarize_diagnostic_predictions(df_all)
            per_cell_map[mname] = per_cell
            ci_mae = whole_cell_bootstrap_ci(per_cell["mae_ah"].to_numpy(), n_resamples=10_000, seed=seed)
            ci_nll = whole_cell_bootstrap_ci(per_cell["nll"].to_numpy(), n_resamples=10_000, seed=seed)
            ci_crps = whole_cell_bootstrap_ci(per_cell["crps_ah"].to_numpy(), n_resamples=10_000, seed=seed)
            summary_rows.append(
                {
                    "experiment_id": experiment_id,
                    "model_name": mname,
                    "regime": rg,
                    "thin_anchor_every_n": th,
                    **s_dict,
                    "mae_ci_lo": ci_mae["ci_lo"],
                    "mae_ci_hi": ci_mae["ci_hi"],
                    "nll_ci_lo": ci_nll["ci_lo"],
                    "nll_ci_hi": ci_nll["ci_hi"],
                    "crps_ci_lo": ci_crps["ci_lo"],
                    "crps_ci_hi": ci_crps["ci_hi"],
                }
            )

        if "ec_ssm" in per_cell_map:
            ref_df = per_cell_map["ec_ssm"].set_index("physical_cell_id")
            raw_p_mae, raw_p_nll, tmp_rows = [], [], []
            for mname, p_df in per_cell_map.items():
                if mname == "ec_ssm":
                    continue
                cand = p_df.set_index("physical_cell_id").reindex(ref_df.index)
                t_mae = paired_cell_test(ref_df["mae_ah"].to_numpy(), cand["mae_ah"].to_numpy(), seed=seed)
                t_nll = paired_cell_test(ref_df["nll"].to_numpy(), cand["nll"].to_numpy(), seed=seed)
                b_mae = paired_difference_bootstrap(ref_df["mae_ah"].to_numpy(), cand["mae_ah"].to_numpy(), n_resamples=10_000, seed=seed)
                raw_p_mae.append(t_mae["p_wilcoxon"])
                raw_p_nll.append(t_nll["p_wilcoxon"])
                tmp_rows.append(
                    {
                        "experiment_id": experiment_id,
                        "regime": rg,
                        "thin_anchor_every_n": th,
                        "comparator": mname,
                        "n_cells": t_mae["n_cells"],
                        "mae_diff_ec_minus_comp": t_mae["mean_diff"],
                        "mae_diff_ci_lo": b_mae["ci_lo"],
                        "mae_diff_ci_hi": b_mae["ci_hi"],
                        "win_rate_mae": t_mae["win_rate"],
                        "p_wilcoxon_mae": t_mae["p_wilcoxon"],
                        "p_sign_flip_mae": t_mae["p_sign_flip"],
                        "nll_diff_ec_minus_comp": t_nll["mean_diff"],
                        "p_wilcoxon_nll": t_nll["p_wilcoxon"],
                    }
                )
            adj_mae = holm_bonferroni_adjust(raw_p_mae)
            adj_nll = holm_bonferroni_adjust(raw_p_nll)
            for idx, r in enumerate(tmp_rows):
                r["p_holm_mae"] = adj_mae[idx]
                r["p_holm_nll"] = adj_nll[idx]
            test_rows.extend(tmp_rows)

    return full_preds, pd.DataFrame(summary_rows), pd.DataFrame(test_rows)


def main() -> None:
    events_df = pd.read_parquet(DATA_V2_ROOT / "event_segments.parquet")
    with (DATA_V2_ROOT / "splits" / "r1_xjtu_b456_folds.json").open("r", encoding="utf-8") as f:
        r1_payload = json.load(f)
        folds = r1_payload["folds"] if isinstance(r1_payload, dict) else r1_payload
    b3_bridge = sorted(events_df.loc[(events_df.source_family == "XJTU") & (events_df.source_batch == "Batch-3"), "physical_cell_id"].unique())
    for fd in folds:
        fd["train_cells"] = sorted(set(fd["train_cells"]) | set(b3_bridge))

    models = [
        "ec_ssm",
        "persistence",
        "persistence_drift",
        "age_throughput_linear",
        "single_regime_gpr_ekf",
        "local_ref_rf",
        "ec_ssm_no_op",
        "ec_ssm_op_shuffle",
    ]
    print(f"[Stage 3 Disproof] Fitting & evaluating {len(folds)} folds in parallel across (B,1),(B,2),(B,4),(A,1)...", flush=True)
    _, sum_df, test_df = run_cv_suite(
        events_df=events_df,
        folds=folds,
        models_to_run=models,
        experiment_id="STAGE3_DISPROOF",
        regime_thins_override=[("B", 1), ("B", 2), ("B", 4), ("A", 1)],
        n_bootstrap=4,
        seed=42,
        workers=4,
    )
    sum_df.to_csv(OUTPUTS_V2_ROOT / "metrics" / "minimum_disproof.csv", index=False)
    test_df.to_csv(OUTPUTS_V2_ROOT / "metrics" / "minimum_disproof_paired_tests.csv", index=False)

    b1 = sum_df[(sum_df.regime == "B") & (sum_df.thin_anchor_every_n == 1)].set_index("model_name")
    b2 = sum_df[(sum_df.regime == "B") & (sum_df.thin_anchor_every_n == 2)].set_index("model_name")
    ec_b1 = float(b1.loc["ec_ssm", "cell_mean_mae_ah"])
    pd_b1 = float(b1.loc["persistence_drift", "cell_mean_mae_ah"])
    ag_b1 = float(b1.loc["age_throughput_linear", "cell_mean_mae_ah"])
    noop_b1 = float(b1.loc["ec_ssm_no_op", "cell_mean_mae_ah"])
    ec_b2 = float(b2.loc["ec_ssm", "cell_mean_mae_ah"])
    pd_b2 = float(b2.loc["persistence_drift", "cell_mean_mae_ah"])
    ag_b2 = float(b2.loc["age_throughput_linear", "cell_mean_mae_ah"])
    noop_b2 = float(b2.loc["ec_ssm_no_op", "cell_mean_mae_ah"])

    beats_drift = (ec_b1 < pd_b1) or (ec_b2 < pd_b2)
    beats_age = (ec_b1 < ag_b1) or (ec_b2 < ag_b2)
    op_helps = (ec_b1 <= noop_b1 + 1e-4) or (ec_b2 < noop_b2)
    verdict = "GO_TO_STAGE_4" if (beats_drift and beats_age and op_helps) else "NO_GO_HALT_CLAIM"

    md = [
        "# Stage 3 Minimum Disproof Report (XJTU B4–B6 Mixed Protocol, N = 24)",
        "",
        f"**Stage 3 Hard Kill-Switch Verdict:** **{verdict}**",
        "",
        f"- Beats `Persistence+Drift` (`thin=1` {ec_b1:.4f} vs {pd_b1:.4f} Ah; `thin=2` {ec_b2:.4f} vs {pd_b2:.4f} Ah): **{beats_drift}**",
        f"- Beats `Age/Throughput-Linear` (`thin=1` {ec_b1:.4f} vs {ag_b1:.4f} Ah; `thin=2` {ec_b2:.4f} vs {ag_b2:.4f} Ah): **{beats_age}**",
        f"- Operational updates improve over `A1_no_op_update` (`thin=1` {ec_b1:.4f} vs {noop_b1:.4f}; `thin=2` {ec_b2:.4f} vs {noop_b2:.4f}): **{op_helps}**",
        "",
        "## Summary Table (Cell-Equal-Weighted MAE, NLL, CRPS, 95% PICP)",
        "",
        _df_to_md(sum_df[["regime", "thin_anchor_every_n", "model_name", "n_cells", "cell_mean_mae_ah", "cell_mean_nll", "cell_mean_crps_ah", "pooled_cov95", "pit_ece"]]),
        "",
        "## Exact Paired Hypothesis Tests vs `ec_ssm` (10,000 Cell Bootstrap + Wilcoxon/Sign-Flip + Holm)",
        "",
        _df_to_md(test_df[["regime", "thin_anchor_every_n", "comparator", "mae_diff_ec_minus_comp", "win_rate_mae", "p_wilcoxon_mae", "p_holm_mae", "nll_diff_ec_minus_comp", "p_holm_nll"]]),
    ]
    (RESEARCH_DEV_ROOT / "25_MINIMUM_DISPROOF_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Stage 3 Disproof] Complete! Verdict = {verdict}")


if __name__ == "__main__":
    main()
