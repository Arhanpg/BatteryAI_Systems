"""Stage 3 Verification: Registry, Evaluation Metrics, Bootstrap, Hypothesis Tests & All 9 Baselines."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src_v2.baselines import (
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
from src_v2.eval.bootstrap import paired_difference_bootstrap, whole_cell_bootstrap_ci
from src_v2.eval.hypothesis_tests import holm_bonferroni_adjust, paired_cell_test
from src_v2.eval.metrics import summarize_diagnostic_predictions
from src_v2.ingest.feature_admissibility import CAUSAL_OPERATIONAL_FEATURES
from src_v2.models.ec_ssm import ECSSMEstimator
from src_v2.models.intermittent_anchor_em import CellEventSequence
from src_v2.models.observation_bank import EventObservationInput
from src_v2.models.state_dynamics import EventTransitionInput
from src_v2.registry import ExperimentRegistry


def _mock_df_and_seqs(n_cells: int = 4, n_events: int = 30) -> tuple[list[CellEventSequence], pd.DataFrame]:
    rng = np.random.default_rng(99)
    seqs = []
    rows = []
    for i in range(n_cells):
        cid = f"MOCK:C{i}"
        q0 = 1.98 - 0.02 * i
        trans, obs = [], []
        cum_ah = 0.0
        for k in range(n_events):
            d_ah = 1.5 if k > 0 else 0.0
            cum_ah += d_ah
            q_true = q0 - 0.0015 * cum_ah
            is_diag = (k % 6 == 0)
            code = 0 if is_diag else 2
            y_val = q_true + float(rng.normal(0.0, 0.004)) if is_diag else float(0.55 * q_true - 0.08 + rng.normal(0.0, 0.015))
            trans.append(EventTransitionInput(delta_ah=d_ah, delta_rest_hr=0.1))
            obs.append(EventObservationInput(event_code=code, y_obs=y_val, c_rate=1.0, dv_obs=0.8))
            r = {
                "physical_cell_id": cid,
                "source_family": "XJTU",
                "source_batch": "Batch-4",
                "cycle_index": k + 1,
                "event_seq_index": k + 1,
                "event_code": code,
                "delta_ah_dis_ah": d_ah,
                "cum_ah_dis_ah": cum_ah,
                "cum_elapsed_hr": cum_ah * 0.6,
                "cum_rest_hr": 0.1 * k,
                "discharge_c_rate": 1.0,
                "q_integrated_dis_ah": y_val if is_diag else np.nan,
                "q_true_ah": q_true if is_diag else np.nan,
                "q_ref0_ah": q0,
                "anchor_update_enabled": is_diag,
            }
            for f in CAUSAL_OPERATIONAL_FEATURES:
                r[f] = 0.0
            r["op_q_partial_ah"] = float(y_val if is_diag else (y_val * 0.8))
            r["op_dv_total_v"] = 0.8
            r["op_duration_s"] = 1200.0
            r["op_c_rate_local"] = 1.0
            rows.append(r)
        seqs.append(CellEventSequence(cid, q0, trans, obs))
    return seqs, pd.DataFrame(rows)


class RegistryAndBaselineTests(unittest.TestCase):
    def test_all_nine_baselines_fit_predict_and_registry(self) -> None:
        seqs, df = _mock_df_and_seqs(4, 24)
        tr_seqs, te_seqs = seqs[:2], seqs[2:]
        tr_df = df[df["physical_cell_id"].isin([s.physical_cell_id for s in tr_seqs])].copy()
        te_df = df[df["physical_cell_id"].isin([s.physical_cell_id for s in te_seqs])].copy()

        # Fit & predict Sequence / State-space baselines + EC-SSM
        ec = ECSSMEstimator(max_em_iter=5).fit(tr_seqs)
        p_ec = [ec.predict_causal(s) for s in te_seqs]
        for cls in (PersistenceBaseline, PersistenceDriftBaseline, SingleRegimeGPREKF, MultiModelFusionKF):
            m = cls().fit(tr_seqs)
            pr = m.predict_causal(te_seqs[0])
            self.assertEqual(len(pr.q_hat_ah), len(te_seqs[0].observations))
            self.assertTrue(np.all(np.isfinite(pr.q_hat_ah)))

        # Fit & predict Tabular baselines
        for m in (
            AgeThroughputLinearBaseline(),
            LaggedTabularBaseline("ridge"),
            LaggedTabularBaseline("hgb"),
            LocalReferenceRFBaseline(),
            OfflineInterpLeakageComparator(),
        ):
            m.fit(tr_df)
            d_pr = m.predict_df(te_df)
            self.assertIn(te_seqs[0].physical_cell_id, d_pr)

        # Fit & predict PyTorch GRU, TCN, and ECSSMNeuralResidual
        gru = TabularGRUBaseline(epochs=5).fit(tr_seqs)
        tcn = TabularTCNBaseline(epochs=5).fit(tr_seqs)
        res_nn = ECSSMNeuralResidual(epochs=5).fit(tr_seqs, [ec.predict_causal(s) for s in tr_seqs])
        self.assertEqual(len(gru.predict_causal(te_seqs[0]).q_hat_ah), 24)
        self.assertEqual(len(tcn.predict_causal(te_seqs[0]).q_hat_ah), 24)
        self.assertEqual(len(res_nn.predict_causal(te_seqs[0], p_ec[0]).q_hat_ah), 24)

        # Conformal + metrics + bootstrap + hypothesis tests + SQLite registry
        rows = te_df.copy()
        rows["experiment_id"] = "TEST"
        rows["run_id"] = "R_EC_0"
        rows["model_name"] = "ec_ssm"
        rows["regime"] = "B"
        rows["fold_id"] = "F0"
        rows["q_hat_ah"] = np.concatenate([x.q_hat_ah for x in p_ec])
        rows["q_hat_std_ah"] = np.concatenate([x.q_hat_std_ah for x in p_ec])
        rows["p_filter_var"] = np.concatenate([x.p_filter_var for x in p_ec])
        rows["epistemic_var"] = np.concatenate([x.epistemic_var for x in p_ec])
        rows["soh_true"] = rows["q_true_ah"] / rows["q_ref0_ah"]
        rows["soh_hat"] = rows["q_hat_ah"] / rows["q_ref0_ah"]
        rows["r_hat"] = 0.0
        rows["eta_hat"] = 0.0
        rows["predicted_before_anchor"] = True

        conf = CellGroupedConformal().fit_residuals(rows)
        rows_conf = conf.apply_to_predictions(rows)
        self.assertTrue(np.all(rows_conf["q_hat_std_ah"] > 0))

        summary, per_cell = summarize_diagnostic_predictions(rows)
        self.assertEqual(summary["n_cells"], 2.0)
        self.assertEqual(len(per_cell), 2)

        ci = whole_cell_bootstrap_ci(np.array([0.01, 0.02, 0.015, 0.025]), n_resamples=500)
        self.assertLess(ci["ci_lo"], ci["ci_hi"])
        pdiff = paired_difference_bootstrap(np.array([0.01, 0.02, 0.015]), np.array([0.03, 0.04, 0.035]), n_resamples=500)
        self.assertLess(pdiff["mean"], 0.0)

        ht = paired_cell_test(np.array([0.01, 0.02, 0.015, 0.012]), np.array([0.03, 0.04, 0.035, 0.028]))
        self.assertLess(ht["mean_diff"], 0.0)
        adj = holm_bonferroni_adjust([0.01, 0.04, 0.20])
        self.assertEqual(adj, [0.03, 0.08, 0.20])

        with tempfile.TemporaryDirectory() as tmp:
            reg = ExperimentRegistry(Path(tmp))
            p_out = reg.log_run(
                run_id="R_EC_0",
                experiment_id="TEST",
                model_name="ec_ssm",
                regime="B",
                fold_id="F0",
                seed=42,
                config={"max_iter": 5},
                status="OK",
                metrics=summary,
                predictions_df=rows,
            )
            self.assertTrue(p_out is not None and p_out.exists())


if __name__ == "__main__":
    unittest.main()
