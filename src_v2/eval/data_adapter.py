"""Strictly causal CV fold data preparation from Stage 1 Gate A-E parquets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
import pandas as pd

from ..models.intermittent_anchor_em import CellEventSequence
from ..models.observation_bank import EventObservationInput
from ..models.state_dynamics import EventTransitionInput


@dataclass(frozen=True)
class FoldStandardizer:
    """Training-fold-only covariate & prior statistics (never touches validation/test cells)."""

    c_mean: float
    c_std: float
    dv_mean: float
    dv_std: float
    q0_mean_by_family: dict[str, float]

    @classmethod
    def fit(cls, train_events: pd.DataFrame) -> FoldStandardizer:
        q0_map: dict[str, float] = {"XJTU": 2.0, "CALCE": 1.1}
        diag = train_events[train_events["is_diagnostic"] & train_events["q_ref_p0_ah"].notna()]
        if not diag.empty:
            first_anchors = diag.sort_values("event_seq_index").groupby("physical_cell_id", as_index=False).first()
            for fam, fg in first_anchors.groupby("source_family"):
                q0_map[str(fam)] = float(fg["q_ref_p0_ah"].mean())

        op = train_events[train_events["is_operational"] & (~train_events["is_quarantined"])]
        if op.empty:
            return cls(1.0, 1.0, 0.5, 0.3, q0_map)
        c = pd.to_numeric(op["discharge_c_rate"], errors="coerce").dropna()
        dv = pd.to_numeric(op["op_dv_total_v"], errors="coerce").dropna()
        c_std = float(c.std(ddof=0)) if len(c) > 1 and c.std(ddof=0) > 1e-4 else 1.0
        dv_std = float(dv.std(ddof=0)) if len(dv) > 1 and dv.std(ddof=0) > 1e-4 else 0.3
        return cls(
            c_mean=float(c.mean()) if len(c) else 1.0,
            c_std=c_std,
            dv_mean=float(dv.mean()) if len(dv) else 0.5,
            dv_std=dv_std,
            q0_mean_by_family=q0_map,
        )


def build_cell_sequences(
    events_df: pd.DataFrame,
    cell_ids: Sequence[str],
    standardizer: FoldStandardizer,
    op_observable: str = "protocol_matched",
    c_ref_by_family: dict[str, float] | None = None,
    truncate_after_event: dict[str, int] | None = None,
    thin_anchor_every_n: int = 1,
) -> tuple[list[CellEventSequence], pd.DataFrame]:
    """Convert raw event rows into causal CellEventSequence objects + aligned metadata frame.

    Args:
        op_observable:
            - 'protocol_matched' (default): e=2 (raised V cutoff) -> op_q_partial_ah;
              e in {3, 4} (fixed-duration / dynamic) -> op_dq_vwin_ah (fixed 3.90->3.70V capacity, NaN if not crossed).
            - 'q_partial': uses op_q_partial_ah
            - 'q_partial_over_dv': uses op_q_partial_ah / max(op_dv_total_v, 0.15)
        truncate_after_event: optional censoring for R3 horizon-censoring runs (only events <= N_cut).
        thin_anchor_every_n: optional anchor thinning (only every N-th diagnostic anchor acts as observable
            measurement update in sparser R1/R2 sparsification while ALL true anchors remain scored in `q_true_ah`).
    """
    c_ref_map = c_ref_by_family or {"XJTU": 1.0, "CALCE": 0.5}
    sub = events_df[events_df["physical_cell_id"].isin(cell_ids) & (~events_df["is_quarantined"])].copy()
    sub = sub.sort_values(["physical_cell_id", "event_seq_index"]).reset_index(drop=True)

    seqs: list[CellEventSequence] = []
    aligned_rows: list[pd.DataFrame] = []

    for cid, cg in sub.groupby("physical_cell_id", sort=True):
        cg = cg.sort_values("event_seq_index").reset_index(drop=True)
        if truncate_after_event and cid in truncate_after_event:
            cg = cg[cg["event_seq_index"] <= truncate_after_event[cid]].reset_index(drop=True)
        if cg.empty:
            continue

        fam = str(cg["source_family"].iloc[0])
        q_nom_default = 2.0 if fam == "XJTU" else (1.35 if str(cg["source_batch"].iloc[0]).startswith("CX2") else 1.10)
        # Strict causal initial prior: NEVER peeks at held-out cell diagnostic anchors before k=0 prediction!
        q_init = float(standardizer.q0_mean_by_family.get(fam, q_nom_default))

        trans: list[EventTransitionInput] = []
        obs_list: list[EventObservationInput] = []

        sqrt_prev = 0.0
        diag_seen = 0
        # Add boolean column flagging which diagnostic anchors can update causal state (vs kept only as ground truth for sparsification M)
        cg = cg.copy()
        cg["anchor_update_enabled"] = False
        cg["q_true_ah"] = np.where(cg["is_diagnostic"], cg["q_ref_p0_ah"], np.nan)

        for idx, row in enumerate(cg.itertuples(index=False)):
            code = int(row.event_code)
            d_ah = float(getattr(row, "delta_ah_dis_ah", 0.0) or 0.0)
            d_rest = float(getattr(row, "rest_before_hr", 0.0) or 0.0)
            cum_hr = float(getattr(row, "cum_elapsed_hr", 0.0) or 0.0)
            sqrt_curr = float(np.sqrt(max(cum_hr, 0.0)))
            c_rate = float(getattr(row, "discharge_c_rate", 1.0) or 1.0)
            if not np.isfinite(c_rate):
                c_rate = c_ref_map.get(fam, 1.0)
            temp_val = float(getattr(row, "op_temp_mean_c", np.nan))
            t_dev = (temp_val - 25.0) if np.isfinite(temp_val) else 0.0

            trans.append(
                EventTransitionInput(
                    delta_ah=d_ah if idx > 0 else 0.0,
                    delta_rest_hr=d_rest if idx > 0 else 0.0,
                    sqrt_tau_prev_hr=sqrt_prev,
                    sqrt_tau_curr_hr=sqrt_curr,
                    c_rate_sq=c_rate ** 2,
                    temp_dev_c=t_dev,
                )
            )
            sqrt_prev = sqrt_curr

            dv_val = float(getattr(row, "op_dv_total_v", 0.5))
            if not np.isfinite(dv_val) or dv_val <= 0.02:
                dv_val = 0.5
            istd_val = float(getattr(row, "op_i_std_a", 0.0))
            if not np.isfinite(istd_val):
                istd_val = 0.0
            c_norm = (c_rate - standardizer.c_mean) / standardizer.c_std
            dv_norm = (dv_val - standardizer.dv_mean) / standardizer.dv_std

            if code in (0, 1):
                allow_this_anchor = (diag_seen % max(thin_anchor_every_n, 1)) == 0
                diag_seen += 1
                if allow_this_anchor:
                    cg.iloc[idx, cg.columns.get_loc("anchor_update_enabled")] = True
                    y_val = float(getattr(row, "q_integrated_dis_ah", np.nan))
                else:
                    # Masked out during sparse diagnostic cadence ablations; filter still runs operational update or skips
                    y_val = np.nan
                    code_eff = 7  # treat suppressed checkup purely as missing measurement for filter propagation
                    obs_list.append(
                        EventObservationInput(
                            event_code=code_eff,
                            y_obs=np.nan,
                            c_rate=c_rate,
                            temp_c=temp_val,
                            dv_obs=dv_val,
                            i_std_a=istd_val,
                            c_norm=c_norm,
                            dv_norm=dv_norm,
                        )
                    )
                    continue
                obs_list.append(
                    EventObservationInput(
                        event_code=code,
                        y_obs=y_val,
                        c_rate=c_rate,
                        temp_c=temp_val,
                        dv_obs=dv_val,
                        i_std_a=istd_val,
                        c_norm=c_norm,
                        dv_norm=dv_norm,
                    )
                )
            elif code in (2, 3, 4):
                qp = float(getattr(row, "op_q_partial_ah", np.nan))
                dq_vw = float(getattr(row, "op_dq_vwin_ah", np.nan))
                if op_observable == "protocol_matched":
                    if code == 2:
                        y_op = qp if np.isfinite(qp) else np.nan
                    else:
                        y_op = dq_vw if np.isfinite(dq_vw) else np.nan
                elif op_observable == "q_partial_over_dv":
                    y_op = float(qp / max(dv_val, 0.15)) if np.isfinite(qp) else np.nan
                else:
                    y_op = qp if np.isfinite(qp) else np.nan
                obs_list.append(
                    EventObservationInput(
                        event_code=code,
                        y_obs=y_op,
                        c_rate=c_rate,
                        temp_c=temp_val,
                        dv_obs=dv_val,
                        i_std_a=istd_val,
                        c_norm=c_norm,
                        dv_norm=dv_norm,
                    )
                )
            else:
                obs_list.append(
                    EventObservationInput(
                        event_code=code,
                        y_obs=np.nan,
                        c_rate=c_rate,
                        temp_c=temp_val,
                        dv_obs=dv_val,
                        i_std_a=istd_val,
                        c_norm=c_norm,
                        dv_norm=dv_norm,
                    )
                )

        seqs.append(CellEventSequence(physical_cell_id=str(cid), q_init_prior=q_init, transitions=trans, observations=obs_list))
        aligned_rows.append(cg)

    aligned_df = pd.concat(aligned_rows, ignore_index=True) if aligned_rows else pd.DataFrame()
    return seqs, aligned_df
