"""Stage 1 Unit & Golden Fixture Tests (Gates A-E, polarity, integration, causality, splits)."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io

from src_v2.eval.splits import build_frozen_splits
from src_v2.ingest.calce_arbin_cadex import _filename_date_key, parse_calce_arbin_dataframe
from src_v2.ingest.capacity_integration import (
    CurrentPolarity,
    check_voltage_cutoffs,
    compare_counter_discrepancy,
    integrate_segment_capacity,
)
from src_v2.ingest.event_ontology import EventCode, valid_event_code
from src_v2.ingest.feature_admissibility import (
    CAUSAL_OPERATIONAL_FEATURES,
    extract_causal_segment_features,
    validate_feature_admissibility,
)
from src_v2.ingest.mit_hdf5 import parse_mit_cycle_hdf5
from src_v2.ingest.target_policy import build_reference_targets, compute_eol_and_censoring
from src_v2.ingest.xjtu_mat import parse_xjtu_mat_bytes


class GateIngestionTests(unittest.TestCase):
    def test_standardized_event_ontology(self) -> None:
        for code in (0, 1, 2, 3, 4, 5, 6, 7, 99):
            self.assertTrue(valid_event_code(code))
        for invalid in (-1, 8, 9, 10, 100):
            self.assertFalse(valid_event_code(invalid))

    def test_capacity_integration_polarity_and_timestamps(self) -> None:
        t = np.array([0.0, 1800.0, 1800.0, 1790.0, 3600.0])  # contains dt=0 and dt<0
        i_neg = np.array([-2.0, -2.0, -2.0, -2.0, -2.0])
        res = integrate_segment_capacity(t, i_neg, CurrentPolarity.NEGATIVE_DISCHARGE)
        # Positive dt segments are (0->1800 = 1800s) + (1790->3600 = 1810s) -> total 3610s * 2A / 3600
        self.assertAlmostEqual(res.q_discharge_ah, 2.0 * 3610.0 / 3600.0, places=5)
        self.assertEqual(res.q_charge_ah, 0.0)
        self.assertEqual(res.n_zero_dt, 1)
        self.assertEqual(res.n_negative_dt, 1)

        res_unk = integrate_segment_capacity(t, i_neg, CurrentPolarity.UNKNOWN)
        self.assertTrue(np.isnan(res_unk.q_discharge_ah))
        self.assertEqual(res_unk.status, "UNKNOWN_POLARITY")

        pct, ok = compare_counter_discrepancy(1.985, 2.000, tol_pct=1.0)
        self.assertTrue(ok)
        self.assertAlmostEqual(pct, -0.75, places=4)

    def test_xjtu_fixture_phase_resets_and_spike_quarantine(self) -> None:
        # Construct minimal XJTU MATLAB struct with 2 cycles:
        # Cycle 1: 0.5C charge (relative_time_min resets!) -> 0.2C test capacity discharge (1.9 Ah)
        # Cycle 2: 2C charge -> 1C discharge with 4.64V sensor spike -> quarantined e=99
        dtype = [
            ("relative_time_min", object),
            ("voltage_V", object),
            ("current_A", object),
            ("temperature_C", object),
            ("description", object),
        ]
        # Charge 60 min @ +1A, then reset t=0 for 285 min @ -0.4A = 1.9 Ah
        t1 = np.concatenate([np.linspace(0, 60, 61), np.linspace(0, 285, 286)])
        i1 = np.concatenate([np.full(61, 1.0), np.full(286, -0.4)])
        v1 = np.concatenate([np.linspace(3.0, 4.2, 61), np.linspace(4.2, 2.5, 286)])
        T1 = np.full_like(t1, 25.0)

        t2 = np.concatenate([np.linspace(0, 30, 31), np.linspace(0, 57, 58)])
        i2 = np.concatenate([np.full(31, 4.0), np.full(58, -2.0)])
        v2 = np.concatenate([np.linspace(3.0, 4.2, 31), np.linspace(4.2, 2.5, 58)])
        v2[-2] = 4.6397  # spike!
        T2 = np.full_like(t2, 25.0)

        data = np.empty((1, 2), dtype=dtype)
        data[0, 0] = (t1, v1, i1, T1, np.array(["0.5C charge and 0.2C discharge [test capacity]"]))
        data[0, 1] = (t2, v2, i2, T2, np.array(["2C charge and 1C discharge"]))
        summary = np.empty((1, 1), dtype=[("discharge_capacity_Ah", object)])
        summary[0, 0] = (np.array([1.90, 1.90]),)

        bio = io.BytesIO()
        scipy.io.savemat(bio, {"data": data, "summary": summary})
        evs, _ = parse_xjtu_mat_bytes(bio.getvalue(), "Batch-1", "Batch-1/2C_battery-1.mat", "zip1", "XJTU:Batch-1:battery-1")
        self.assertEqual(len(evs), 2)
        self.assertEqual(evs[0]["event_code"], int(EventCode.DIAG_FULL_NONCANONICAL))
        self.assertAlmostEqual(evs[0]["q_integrated_dis_ah"], 1.90, places=3)
        self.assertEqual(evs[1]["event_code"], int(EventCode.UNKNOWN_QUARANTINED))

    def test_calce_date_sort_and_cumulative_counter_reset(self) -> None:
        # Ensure non-zero-padded M_DD_YY sorts chronologically after MM_DD_YY
        names = ["CS2_33/CS2_33_10_4_10.xlsx", "CS2_33/CS2_33_8_17_10.xlsx", "CS2_33/CS2_33_1_10_11.xlsx"]
        ordered = sorted(names, key=_filename_date_key)
        self.assertEqual(
            ordered,
            ["CS2_33/CS2_33_8_17_10.xlsx", "CS2_33/CS2_33_10_4_10.xlsx", "CS2_33/CS2_33_1_10_11.xlsx"],
        )

        # Cumulative Arbin counter starts at 24.0 Ah, Step 5 (-0.22A, 4.2->2.7V) spans +1.1 Ah, Step 9 (-0.55A, 4.2->3.78V) partial +0.4 Ah
        t5 = np.linspace(0, 18000, 181)  # 5h * 0.22A = 1.1 Ah
        t9 = np.linspace(18100, 20718, 100)  # ~2618s * 0.55A ~= 0.4 Ah
        df = pd.DataFrame(
            {
                "Test_Time(s)": np.concatenate([t5, t9]),
                "Current(A)": np.concatenate([np.full(181, -0.22), np.full(100, -0.55)]),
                "Voltage(V)": np.concatenate([np.linspace(4.2, 2.7, 181), np.linspace(4.2, 3.78, 100)]),
                "Step_Index": np.concatenate([np.full(181, 5), np.full(100, 9)]),
                "Cycle_Index": np.ones(281),
                "Discharge_Capacity(Ah)": np.concatenate([np.linspace(24.0, 25.1, 181), np.linspace(25.1, 25.5, 100)]),
            }
        )
        evs, _ = parse_calce_arbin_dataframe(
            df, "CS2_24.zip", "m.xlsx", "Channel_1-009", "CALCE:CS2_24", "CS2", 1.10
        )
        self.assertEqual(len(evs), 2)
        self.assertEqual(evs[0]["event_code"], int(EventCode.DIAG_FULL_NONCANONICAL))
        self.assertAlmostEqual(evs[0]["q_integrated_dis_ah"], 1.10, places=2)
        self.assertEqual(evs[1]["event_code"], int(EventCode.OP_PARTIAL_VOLTAGE))
        self.assertLess(evs[1]["q_integrated_dis_ah"], 0.6)

    def test_mit_hdf5_fixture_minutes_to_seconds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mit_fixture.mat"
            with h5py.File(p, "w") as f:
                grp_b = f.create_group("batch")
                dt = h5py.ref_dtype
                cyc_refs = grp_b.create_dataset("cycles", (1, 1), dtype=dt)
                c0 = f.create_group("c0")
                t_refs = c0.create_dataset("t", (1, 1), dtype=dt)
                i_refs = c0.create_dataset("I", (1, 1), dtype=dt)
                v_refs = c0.create_dataset("V", (1, 1), dtype=dt)
                # 15 minutes at -4.4 A = 1.1 Ah (4C for 1.1Ah LFP cell)
                d_t = c0.create_dataset("t0", data=np.linspace(0.0, 15.0, 91).reshape(-1, 1))
                d_i = c0.create_dataset("i0", data=np.full((91, 1), -4.4))
                d_v = c0.create_dataset("v0", data=np.linspace(3.5, 2.0, 91).reshape(-1, 1))
                t_refs[0, 0] = d_t.ref
                i_refs[0, 0] = d_i.ref
                v_refs[0, 0] = d_v.ref
                cyc_refs[0, 0] = c0.ref

            with h5py.File(p, "r") as f:
                out = parse_mit_cycle_hdf5(f, 0, 0)
            self.assertAlmostEqual(out["duration_s"], 900.0, places=3)
            self.assertAlmostEqual(out["q_discharge_ah"], 1.10, places=3)
            self.assertEqual(out["event_code"], int(EventCode.DIAG_FULL_CANONICAL))

    def test_feature_causality_and_eol_five_consecutive(self) -> None:
        self.assertEqual(validate_feature_admissibility(CAUSAL_OPERATIONAL_FEATURES), [])
        t = np.linspace(0, 600, 601)
        i = np.full_like(t, -2.0)
        v = np.linspace(4.1, 3.0, 601)
        f1 = extract_causal_segment_features(t, i, v, None, q_nom_ah=2.0)
        # Check prefix invariance at 180s window when samples > 180s are mutated
        v_mut = v.copy()
        v_mut[185:] = 2.6
        f2 = extract_causal_segment_features(t, i, v_mut, None, q_nom_ah=2.0)
        self.assertAlmostEqual(f1["op_dv_180s_v"], f2["op_dv_180s_v"], places=8)
        self.assertAlmostEqual(f1["op_dq_180s_ah"], f2["op_dq_180s_ah"], places=8)

        # EOL persistence: single dip <= 0.80 must NOT trigger EOL; 5 consecutive MUST trigger
        df = pd.DataFrame(
            {
                "physical_cell_id": ["X1"] * 8,
                "source_family": ["XJTU"] * 8,
                "source_batch": ["Batch-1"] * 8,
                "event_seq_index": list(range(1, 9)),
                "cycle_index": list(range(1, 9)),
                "event_code": [0] * 8,
                "q_ref0_ah": [2.0] * 8,
                "q_ref_p0_ah": [2.0, 1.5, 1.7, 1.58, 1.56, 1.55, 1.54, 1.53],
                "soh_ref": [1.0, 0.75, 0.85, 0.79, 0.78, 0.775, 0.77, 0.765],
                "cum_ah_dis_ah": [2.0 * k for k in range(1, 9)],
            }
        )
        cens = compute_eol_and_censoring(df, soh_threshold=0.80, consecutive_k=5)
        self.assertTrue(bool(cens.iloc[0]["observed_eol"]))
        self.assertEqual(int(cens.iloc[0]["eol_cycle_index"]), 4)  # starts at 4th (0.79, 0.78, 0.775, 0.77, 0.765)

    def test_gate_e_splits_disjoint(self) -> None:
        rows = []
        for b in ("Batch-1", "Batch-2", "Batch-3", "Batch-4", "Batch-5", "Batch-6"):
            for i in range(1, 9):
                rows.append({"physical_cell_id": f"XJTU:{b}:battery-{i}", "source_family": "XJTU", "source_batch": b, "protocol_group_id": b, "eligible_for_primary_inference": True})
        rows.append({"physical_cell_id": "CALCE:CS2_33", "source_family": "CALCE", "source_batch": "CS2", "protocol_group_id": "CALCE_CS2", "eligible_for_primary_inference": True})
        prov = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp:
            idx = build_frozen_splits(prov, out_dir=Path(tmp))
            for key, info in idx["splits"].items():
                data = json.loads((Path(tmp) / info["file"]).read_text(encoding="utf-8"))
                for fold in data["folds"]:
                    tr, va, te = set(fold["train_cells"]), set(fold["val_cells"]), set(fold["test_cells"])
                    self.assertTrue(tr.isdisjoint(va))
                    self.assertTrue(tr.isdisjoint(te))
                    self.assertTrue(va.isdisjoint(te))
                    if key == "R2":
                        held = fold["held_out_protocol"]
                        self.assertFalse(any(held in c for c in tr | va))


if __name__ == "__main__":
    unittest.main()
