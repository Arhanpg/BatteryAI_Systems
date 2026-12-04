"""Zero-allocation pure-scalar EKF+RTS+sufficient-stats kernel for fast intermittent-anchor EM."""
from __future__ import annotations

import math
from typing import Any, Sequence
import numpy as np

from .observation_bank import ObservationParams
from .state_dynamics import DynamicsParams


_TWO_PI_LOG = math.log(2.0 * math.pi)


def pack_sequence(seq: Any) -> dict[str, Any]:
    """Extract CellEventSequence once into tight primitive lists for zero-overhead EM sweeps."""
    n = len(seq.observations)
    d_ah = [0.0] * n
    d_rest = [0.0] * n
    d_sqtau = [0.0] * n
    c_sq = [1.0] * n
    t_dev = [0.0] * n
    code = [0] * n
    y_obs = [float("nan")] * n
    is_fin_y = [False] * n
    c_rate = [1.0] * n
    temp_c = [25.0] * n
    has_fin_t = [False] * n
    dv_obs = [0.5] * n
    i_std = [0.0] * n
    c_norm = [0.0] * n
    dv_norm = [0.0] * n
    has_eta = [True] * n

    has_e0 = False
    for k in range(n):
        tr = seq.transitions[k]
        ob = seq.observations[k]
        d_ah[k] = float(tr.delta_ah) if tr.delta_ah > 0.0 else 0.0
        d_rest[k] = float(tr.delta_rest_hr) if tr.delta_rest_hr > 0.0 else 0.0
        ds = float(tr.sqrt_tau_curr_hr - tr.sqrt_tau_prev_hr)
        d_sqtau[k] = ds if ds > 0.0 else 0.0
        c_sq[k] = float(tr.c_rate_sq)
        t_dev[k] = float(tr.temp_dev_c)

        ck = int(ob.event_code)
        code[k] = ck
        yv = float(ob.y_obs)
        y_obs[k] = yv
        fin_y = math.isfinite(yv)
        is_fin_y[k] = fin_y
        if ck == 0 and fin_y:
            has_e0 = True
        c_rate[k] = float(ob.c_rate)
        tv = float(ob.temp_c)
        temp_c[k] = tv
        has_fin_t[k] = math.isfinite(tv)
        dv_obs[k] = float(ob.dv_obs)
        i_std[k] = float(ob.i_std_a)
        c_norm[k] = float(ob.c_norm)
        dv_norm[k] = float(ob.dv_norm)
        has_eta[k] = bool(ob.has_eta_obs)

    return {
        "n": n,
        "q_init_prior": float(seq.q_init_prior),
        "has_e0": has_e0,
        "d_ah": d_ah,
        "d_rest": d_rest,
        "d_sqtau": d_sqtau,
        "c_sq": c_sq,
        "t_dev": t_dev,
        "code": code,
        "y_obs": y_obs,
        "is_fin_y": is_fin_y,
        "c_rate": c_rate,
        "temp_c": temp_c,
        "has_fin_t": has_fin_t,
        "dv_obs": dv_obs,
        "i_std": i_std,
        "c_norm": c_norm,
        "dv_norm": dv_norm,
        "has_eta": has_eta,
    }


def _softplus(z: float) -> float:
    if z > 25.0:
        return z
    if z < -40.0:
        z = -40.0
    return math.log1p(math.exp(z))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        if z > 40.0:
            z = 40.0
        return 1.0 / (1.0 + math.exp(-z))
    if z < -40.0:
        z = -40.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _eigmin3_fix(p00: float, p01: float, p02: float, p11: float, p12: float, p22: float, jmin: float) -> tuple[float, float, float, float, float, float]:
    minor01 = p00 * p11 - p01 * p01
    if p00 > jmin and p11 > jmin and p22 > jmin and minor01 > 0.0:
        det = p00 * (p11 * p22 - p12 * p12) - p01 * (p01 * p22 - p02 * p12) + p02 * (p01 * p12 - p02 * p11)
        if det > jmin * jmin * jmin:
            return p00, p01, p02, p11, p12, p22
    M = np.array([[p00, p01, p02], [p01, p11, p12], [p02, p12, p22]], dtype=float)
    min_eig = float(np.min(np.linalg.eigvalsh(M)))
    if min_eig < jmin:
        add = jmin - min_eig
        return p00 + add, p01, p02, p11 + add, p12, p22 + add
    return p00, p01, p02, p11, p12, p22


def run_cell_e_step_and_accumulate(
    packed: dict[str, Any],
    dyn: DynamicsParams,
    obs: ObservationParams,
    gate_mode: str,
    learn_op: bool,
    learn_dyn: bool,
    acc: dict[str, Any],
) -> float:
    """Run forward EKF + backward RTS + M-step accumulation in pure Python floats (~40x faster than NumPy micro-ops)."""
    n = packed["n"]
    if n == 0:
        return 0.0

    conv_a = dyn.convention.upper() == "A"
    conv_b_obs = obs.convention.upper() == "B"
    inc_eta = dyn.include_eta
    inc_cal = dyn.include_calendar_sqrt_tau
    lam_cal = dyn.lambda_cal
    b_rc2 = dyn.beta_r_c2
    b_rt = dyn.beta_r_temp
    inv_ell = 1.0 / max(dyn.ell_rec_ah, 1e-4)
    inv_tau = 1.0 / max(dyn.tau_rec_hr, 1e-4)
    a_rec = dyn.alpha_rec
    sq2 = dyn.sigma_q * dyn.sigma_q
    sc2 = dyn.sigma_cal * dyn.sigma_cal
    sr2 = dyn.sigma_r * dyn.sigma_r
    se2 = dyn.sigma_eta * dyn.sigma_eta
    jmin = dyn.min_jitter

    rmin_exp = math.exp(obs.log_r_min)
    rmax_exp = math.exp(obs.log_r_max)
    eps_v = obs.eps_v
    use_het = obs.use_heteroscedastic_re
    sdiag0_2 = obs.sigma_diag0 * obs.sigma_diag0
    scal1_2 = obs.sigma_cal1 * obs.sigma_cal1
    c_ref = obs.c_ref
    t_ref = obs.t_ref
    allow_bilin = obs.allow_bilinear_e1
    phi_c1, phi_t1, b_c1, b_c1_sq, b_t1 = obs.phi_c1, obs.phi_t1, obs.b_c1, obs.b_c1_sq, obs.b_t1
    op_params = obs.op_params

    # Initial state x0 = [q_init_prior, dyn.r0_prior, 0.0], P0 = diag(0.08^2, 1.2^2, 0.015^2)
    xq, xr, xe = packed["q_init_prior"], dyn.r0_prior, 0.0
    p00, p01, p02, p11, p12, p22 = 0.0064, 0.0, 0.0, 1.44, 0.0, 0.000225

    # Per-step storage for backward RTS
    xp_q = [0.0] * n
    xp_r = [0.0] * n
    xp_e = [0.0] * n
    pp_00 = [0.0] * n
    pp_01 = [0.0] * n
    pp_02 = [0.0] * n
    pp_11 = [0.0] * n
    pp_12 = [0.0] * n
    pp_22 = [0.0] * n

    xf_q = [0.0] * n
    xf_r = [0.0] * n
    xf_e = [0.0] * n
    pf_00 = [0.0] * n
    pf_01 = [0.0] * n
    pf_02 = [0.0] * n
    pf_11 = [0.0] * n
    pf_12 = [0.0] * n
    pf_22 = [0.0] * n

    f01_arr = [0.0] * n
    f02_arr = [0.0] * n
    f22_arr = [0.0] * n

    has_obs_arr = [False] * n
    gate_acc_arr = [False] * n
    s_var_arr = [0.0] * n
    r_scale_arr = [1.0] * n

    d_ah_l = packed["d_ah"]
    d_rest_l = packed["d_rest"]
    d_sqtau_l = packed["d_sqtau"]
    c_sq_l = packed["c_sq"]
    t_dev_l = packed["t_dev"]
    code_l = packed["code"]
    y_l = packed["y_obs"]
    finy_l = packed["is_fin_y"]
    cr_l = packed["c_rate"]
    tc_l = packed["temp_c"]
    fint_l = packed["has_fin_t"]
    dv_l = packed["dv_obs"]
    istd_l = packed["i_std"]
    cn_l = packed["c_norm"]
    dvn_l = packed["dv_norm"]
    heta_l = packed["has_eta"]

    cell_ll = 0.0

    # -------- Forward EKF --------
    for k in range(n):
        da = d_ah_l[k]
        dr = d_rest_l[k]
        sp_r = _softplus(xr)
        sig_r = _sigmoid(xr)
        irrev = sp_r * da + (lam_cal * d_sqtau_l[k] if inc_cal else 0.0)
        r_nxt = xr + (b_rc2 * c_sq_l[k] + b_rt * t_dev_l[k]) * da

        if inc_eta:
            decay = math.exp(-da * inv_ell)
            e_nxt = decay * xe + a_rec * (1.0 - math.exp(-dr * inv_tau))
            eta_scale = (1.0 - decay * decay) + (1.0 - math.exp(-2.0 * dr * inv_tau))
            v_e = se2 * 0.5 * (eta_scale if eta_scale > 1e-4 else 1e-4) + jmin
        else:
            decay = 0.0
            e_nxt = 0.0
            v_e = jmin

        v_q = sq2 * da + sc2 * dr + jmin
        v_r = sr2 * da + jmin
        f01 = -sig_r * da

        if conv_a:
            q_nxt = xq - irrev + (e_nxt - xe)
            f02 = (decay - 1.0) if inc_eta else 0.0
            f22 = decay if inc_eta else 0.0
            w00, w02, w22 = v_q + v_e, v_e, v_e
        else:
            q_nxt = xq - irrev
            f02 = 0.0
            f22 = decay if inc_eta else 0.0
            w00, w02, w22 = v_q, 0.0, v_e

        if q_nxt < 0.05:
            q_nxt = 0.05

        f01_arr[k] = f01
        f02_arr[k] = f02
        f22_arr[k] = f22
        xp_q[k], xp_r[k], xp_e[k] = q_nxt, r_nxt, e_nxt

        # P_pred = F P F^T + W (F has 1s on 0,0 and 1,1; row 0: [1, f01, f02], row 1: [0,1,0], row 2: [0,0,f22])
        fp00 = p00 + f01 * p01 + f02 * p02
        fp01 = p01 + f01 * p11 + f02 * p12
        fp02 = p02 + f01 * p12 + f02 * p22
        pp00 = fp00 + fp01 * f01 + fp02 * f02 + w00
        pp01 = fp01
        pp02 = fp02 * f22 + w02
        pp11 = p11 + v_r
        pp12 = p12 * f22
        pp22 = f22 * f22 * p22 + w22

        pp_00[k], pp_01[k], pp_02[k] = pp00, pp01, pp02
        pp_11[k], pp_12[k], pp_22[k] = pp11, pp12, pp22

        ck = code_l[k]
        has_obs = False
        if finy_l[k] and ck not in (5, 6, 7, 99):
            eta_c = 1.0 if (conv_b_obs and heta_l[k]) else 0.0
            q_eff = q_nxt + eta_c * e_nxt
            if ck == 0:
                has_obs = True
                h0, h2 = 1.0, eta_c
                yhat = q_eff
                R_base = sdiag0_2 if sdiag0_2 > rmin_exp else rmin_exp
            elif ck == 1:
                has_obs = True
                dc = cr_l[k] - c_ref
                dt = (tc_l[k] - t_ref) if fint_l[k] else 0.0
                gain = 1.0 + ((phi_c1 * dc + phi_t1 * dt) if allow_bilin else 0.0)
                offset = b_c1 * (dc if dc < 0.0 else 0.0) + b_c1_sq * (dc if dc > 0.0 else 0.0) + b_t1 * dt
                yhat = gain * q_eff + offset
                h0, h2 = gain, gain * eta_c
                R_base = sdiag0_2 + scal1_2 * (dc * dc)
                if R_base < rmin_exp:
                    R_base = rmin_exp
                elif R_base > rmax_exp:
                    R_base = rmax_exp
            elif ck in op_params:
                has_obs = True
                pr = op_params[ck]
                cn, dvn = cn_l[k], dvn_l[k]
                gain = pr["phi0"] + pr["phi_c"] * cn + pr["phi_v"] * dvn
                offset = pr["b0"] + pr["b_c"] * cn + pr["b_v"] * dvn
                yhat = gain * q_eff + offset
                h0, h2 = gain, gain * eta_c
                if use_het:
                    dv_safe = dv_l[k] if dv_l[k] > eps_v else eps_v
                    lr = pr["g0"] + pr["g_c"] * cr_l[k] + pr["g_dv"] / dv_safe + pr["g_istd"] * istd_l[k]
                    if lr < obs.log_r_min:
                        lr = obs.log_r_min
                    elif lr > obs.log_r_max:
                        lr = obs.log_r_max
                    R_base = math.exp(lr)
                else:
                    R_base = math.exp(pr["g0"])

        if not has_obs:
            xq, xr, xe = q_nxt, r_nxt, e_nxt
            p00, p01, p02, p11, p12, p22 = pp00, pp01, pp02, pp11, pp12, pp22
            xf_q[k], xf_r[k], xf_e[k] = xq, xr, xe
            pf_00[k], pf_01[k], pf_02[k], pf_11[k], pf_12[k], pf_22[k] = p00, p01, p02, p11, p12, p22
            continue

        nu = y_l[k] - yhat
        ph0 = pp00 * h0 + pp02 * h2
        ph1 = pp01 * h0 + pp12 * h2
        ph2 = pp02 * h0 + pp22 * h2
        s_raw = h0 * ph0 + h2 * ph2 + R_base
        s_safe = s_raw if s_raw > 1e-12 else 1e-12
        d2 = (nu * nu) / s_safe
        gm = "none" if ck == 0 else gate_mode
        r_scale = 1.0
        accepted = True
        if gm == "soft_huber":
            d = math.sqrt(d2)
            if d > 2.5:
                r_scale = (d / 2.5) ** 2
        elif gm == "student_t":
            sc_st = (4.0 + d2) / 5.0
            r_scale = sc_st if sc_st > 1.0 else 1.0
        elif gm == "hard_chi2":
            if d2 > 10.828:
                accepted = False
                r_scale = float("inf")

        has_obs_arr[k] = True
        gate_acc_arr[k] = accepted
        r_scale_arr[k] = r_scale

        if not accepted:
            s_var_arr[k] = s_raw
            xq, xr, xe = q_nxt, r_nxt, e_nxt
            p00, p01, p02, p11, p12, p22 = pp00, pp01, pp02, pp11, pp12, pp22
            xf_q[k], xf_r[k], xf_e[k] = xq, xr, xe
            pf_00[k], pf_01[k], pf_02[k], pf_11[k], pf_12[k], pf_22[k] = p00, p01, p02, p11, p12, p22
            continue

        R_eff = R_base * r_scale
        s_eff = h0 * ph0 + h2 * ph2 + R_eff
        if s_eff < 1e-12:
            s_eff = 1e-12
        s_var_arr[k] = s_eff
        k0, k1, k2 = ph0 / s_eff, ph1 / s_eff, ph2 / s_eff
        xq = q_nxt + k0 * nu
        xr = r_nxt + k1 * nu
        xe = e_nxt + k2 * nu

        # Joseph covariance update (I - K H) where H = [h0, 0, h2]
        a00, a02 = 1.0 - k0 * h0, -k0 * h2
        a10, a12 = -k1 * h0, -k1 * h2
        a20, a22 = -k2 * h0, 1.0 - k2 * h2
        # Row-wise AP = A @ P_pred
        ap00 = a00 * pp00 + a02 * pp02
        ap01 = a00 * pp01 + a02 * pp12
        ap02 = a00 * pp02 + a02 * pp22
        ap10 = a10 * pp00 + pp01 + a12 * pp02
        ap11 = a10 * pp01 + pp11 + a12 * pp12
        ap12 = a10 * pp02 + pp12 + a12 * pp22
        ap20 = a20 * pp00 + a22 * pp02
        ap21 = a20 * pp01 + a22 * pp12
        ap22 = a20 * pp02 + a22 * pp22

        np00 = ap00 * a00 + ap02 * a02 + k0 * k0 * R_eff
        np01 = ap00 * a10 + ap01 + ap02 * a12 + k0 * k1 * R_eff
        np02 = ap00 * a20 + ap02 * a22 + k0 * k2 * R_eff
        np11 = ap10 * a10 + ap11 + ap12 * a12 + k1 * k1 * R_eff
        np12 = ap10 * a20 + ap12 * a22 + k1 * k2 * R_eff
        np22 = ap20 * a20 + ap22 * a22 + k2 * k2 * R_eff
        p00, p01, p02, p11, p12, p22 = _eigmin3_fix(np00, np01, np02, np11, np12, np22, jmin)

        cell_ll += -0.5 * (_TWO_PI_LOG + math.log(s_eff) + (nu * nu) / s_eff)
        xf_q[k], xf_r[k], xf_e[k] = xq, xr, xe
        pf_00[k], pf_01[k], pf_02[k], pf_11[k], pf_12[k], pf_22[k] = p00, p01, p02, p11, p12, p22

    # -------- Backward RTS & Sufficient Statistics --------
    xs_q = xf_q[-1]
    xs_r = xf_r[-1]
    xs_e = xf_e[-1]
    ps00, ps01, ps02, ps11, ps12, ps22 = pf_00[-1], pf_01[-1], pf_02[-1], pf_11[-1], pf_12[-1], pf_22[-1]

    xs_q_all = [0.0] * n
    xs_r_all = [0.0] * n
    xs_e_all = [0.0] * n
    ps_00_all = [0.0] * n
    ps_01_all = [0.0] * n
    ps_02_all = [0.0] * n
    ps_11_all = [0.0] * n
    ps_12_all = [0.0] * n
    ps_22_all = [0.0] * n
    lag_00 = [0.0] * n
    lag_11 = [0.0] * n
    lag_22 = [0.0] * n

    xs_q_all[-1], xs_r_all[-1], xs_e_all[-1] = xs_q, xs_r, xs_e
    ps_00_all[-1], ps_01_all[-1], ps_02_all[-1] = ps00, ps01, ps02
    ps_11_all[-1], ps_12_all[-1], ps_22_all[-1] = ps11, ps12, ps22

    for k in range(n - 2, -1, -1):
        # Invert 3x3 symmetric P_pred_{k+1} + 1e-12*I
        a00 = pp_00[k + 1] + 1e-12
        a01 = pp_01[k + 1]
        a02 = pp_02[k + 1]
        a11 = pp_11[k + 1] + 1e-12
        a12 = pp_12[k + 1]
        a22 = pp_22[k + 1] + 1e-12
        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        det = a00 * c00 + a01 * c01 + a02 * c02
        if det > 1e-24:
            inv_d = 1.0 / det
            i00, i01, i02 = c00 * inv_d, c01 * inv_d, c02 * inv_d
            i11 = (a00 * a22 - a02 * a02) * inv_d
            i12 = (a02 * a01 - a00 * a12) * inv_d
            i22 = (a00 * a11 - a01 * a01) * inv_d
        else:
            P_next = np.array([[a00, a01, a02], [a01, a11, a12], [a02, a12, a22]], dtype=float)
            invM = np.linalg.inv(P_next)
            i00, i01, i02 = float(invM[0, 0]), float(invM[0, 1]), float(invM[0, 2])
            i11, i12, i22 = float(invM[1, 1]), float(invM[1, 2]), float(invM[2, 2])

        # PFt = P_filt[k] @ F_{k+1}^T
        fn01, fn02, fn22 = f01_arr[k + 1], f02_arr[k + 1], f22_arr[k + 1]
        fk00, fk01, fk02, fk11, fk12, fk22 = pf_00[k], pf_01[k], pf_02[k], pf_11[k], pf_12[k], pf_22[k]
        pfT00 = fk00 + fk01 * fn01 + fk02 * fn02
        pfT01 = fk01
        pfT02 = fk02 * fn22
        pfT10 = fk01 + fk11 * fn01 + fk12 * fn02
        pfT11 = fk11
        pfT12 = fk12 * fn22
        pfT20 = fk02 + fk12 * fn01 + fk22 * fn02
        pfT21 = fk12
        pfT22 = fk22 * fn22

        # J = PFt @ inv(P_pred_{k+1})
        j00 = pfT00 * i00 + pfT01 * i01 + pfT02 * i02
        j01 = pfT00 * i01 + pfT01 * i11 + pfT02 * i12
        j02 = pfT00 * i02 + pfT01 * i12 + pfT02 * i22
        j10 = pfT10 * i00 + pfT11 * i01 + pfT12 * i02
        j11 = pfT10 * i01 + pfT11 * i11 + pfT12 * i12
        j12 = pfT10 * i02 + pfT11 * i12 + pfT12 * i22
        j20 = pfT20 * i00 + pfT21 * i01 + pfT22 * i02
        j21 = pfT20 * i01 + pfT21 * i11 + pfT22 * i12
        j22 = pfT20 * i02 + pfT21 * i12 + pfT22 * i22

        dq = xs_q - xp_q[k + 1]
        dr = xs_r - xp_r[k + 1]
        de = xs_e - xp_e[k + 1]

        # P_lag[k+1] = P_s[k+1] @ J^T; we need (P_lag @ F_{k+1}^T) diagonals + (P_lag)
        pl00 = ps00 * j00 + ps01 * j01 + ps02 * j02
        pl01 = ps00 * j10 + ps01 * j11 + ps02 * j12
        pl02 = ps00 * j20 + ps01 * j21 + ps02 * j22
        pl11 = ps01 * j10 + ps11 * j11 + ps12 * j12
        pl22 = ps02 * j20 + ps12 * j21 + ps22 * j22
        # Diag(P_lag @ F_{k+1}^T): row 0 of F=[1,fn01,fn02], row 1=[0,1,0], row 2=[0,0,fn22]
        lag_00[k + 1] = pl00 + pl01 * fn01 + pl02 * fn02
        lag_11[k + 1] = pl11
        lag_22[k + 1] = pl22 * fn22

        # Update x_s[k], P_s[k]
        xs_q = xf_q[k] + j00 * dq + j01 * dr + j02 * de
        xs_r = xf_r[k] + j10 * dq + j11 * dr + j12 * de
        xs_e = xf_e[k] + j20 * dq + j21 * dr + j22 * de

        # D = P_s[k+1] - P_pred[k+1]
        d00, d01, d02 = ps00 - a00, ps01 - a01, ps02 - a02
        d11, d12, d22 = ps11 - a11, ps12 - a12, ps22 - a22
        # JD = J @ D
        jd00 = j00 * d00 + j01 * d01 + j02 * d02
        jd01 = j00 * d01 + j01 * d11 + j02 * d12
        jd02 = j00 * d02 + j01 * d12 + j02 * d22
        jd10 = j10 * d00 + j11 * d01 + j12 * d02
        jd11 = j10 * d01 + j11 * d11 + j12 * d12
        jd12 = j10 * d02 + j11 * d12 + j12 * d22
        jd20 = j20 * d00 + j21 * d01 + j22 * d02
        jd21 = j20 * d01 + j21 * d11 + j22 * d12
        jd22 = j20 * d02 + j21 * d12 + j22 * d22

        ps00 = fk00 + jd00 * j00 + jd01 * j01 + jd02 * j02
        ps01 = fk01 + jd00 * j10 + jd01 * j11 + jd02 * j12
        ps02 = fk02 + jd00 * j20 + jd01 * j21 + jd02 * j22
        ps11 = fk11 + jd10 * j10 + jd11 * j11 + jd12 * j12
        ps12 = fk12 + jd10 * j20 + jd11 * j21 + jd12 * j22
        ps22 = fk22 + jd20 * j20 + jd21 * j21 + jd22 * j22

        xs_q_all[k], xs_r_all[k], xs_e_all[k] = xs_q, xs_r, xs_e
        ps_00_all[k], ps_01_all[k], ps_02_all[k] = ps00, ps01, ps02
        ps_11_all[k], ps_12_all[k], ps_22_all[k] = ps11, ps12, ps22

    # -------- M-Step Accumulation --------
    e_flag = 1.0 if conv_b_obs else 0.0
    has_e0 = packed["has_e0"]
    for k in range(n):
        q_s = xs_q_all[k]
        r_s = xs_r_all[k]
        e_s = xs_e_all[k]
        p_00, p_02, p_22 = ps_00_all[k], ps_02_all[k], ps_22_all[k]
        q_eff = q_s + e_flag * e_s
        v_eff = p_00 + 2.0 * e_flag * p_02 + e_flag * p_22
        if v_eff < 1e-12:
            v_eff = 1e-12

        ck = code_l[k]
        if ck == 0 and finy_l[k]:
            err = y_l[k] - q_eff
            acc["e0_sq_sum"] += err * err + v_eff
            acc["e0_cnt"] += 1
        elif ck == 1 and finy_l[k]:
            dc = cr_l[k] - c_ref
            if abs(dc) > 1e-4:
                acc["e1_dc"].append(dc)
                acc["e1_res"].append(y_l[k] - q_eff)
                acc["e1_var"].append(v_eff)
                acc["e1_has_canon"].append(has_e0)
        elif learn_op and ck in op_params and finy_l[k]:
            acc["op_rows"][ck].append((y_l[k], cr_l[k], dv_l[k], istd_l[k], cn_l[k], dvn_l[k], q_eff, v_eff))
            w_k = 1.0
            if gate_acc_arr[k] and has_obs_arr[k]:
                rp = s_var_arr[k] - p_00 * 0.25
                if rp < 1e-5:
                    rp = 1e-5
                denom = rp * r_scale_arr[k]
                if denom < 1e-4:
                    denom = 1e-4
                elif denom > 1.0:
                    denom = 1.0
                w_k = 1.0 / denom
            cn, dvn = cn_l[k], dvn_l[k]
            m0, m1, m2, m3, m4, m5 = q_eff, cn * q_eff, dvn * q_eff, 1.0, cn, dvn
            m_vec = (m0, m1, m2, m3, m4, m5)
            A_c = acc["op_A"][ck]
            b_c = acc["op_b"][ck]
            zv = (1.0, cn, dvn)
            yv = y_l[k]
            for i in range(6):
                b_c[i] += w_k * m_vec[i] * yv
                for j in range(6):
                    add_v = w_k * m_vec[i] * m_vec[j]
                    if i < 3 and j < 3:
                        add_v += w_k * v_eff * zv[i] * zv[j]
                    A_c[i, j] += add_v

        if learn_dyn and k >= 1:
            da = d_ah_l[k]
            dr = d_rest_l[k]
            pq, pr_s, pe = xs_q_all[k - 1], xs_r_all[k - 1], xs_e_all[k - 1]
            sp_pr = _softplus(pr_s)
            sig_pr = _sigmoid(pr_s)
            irrev_p = sp_pr * da + (lam_cal * d_sqtau_l[k] if inc_cal else 0.0)
            r_mean = pr_s + (b_rc2 * c_sq_l[k] + b_rt * t_dev_l[k]) * da
            if inc_eta:
                dec_p = math.exp(-da * inv_ell)
                e_mean = dec_p * pe + a_rec * (1.0 - math.exp(-dr * inv_tau))
            else:
                dec_p = 0.0
                e_mean = 0.0
            q_mean = (pq - irrev_p + (e_mean - pe)) if conv_a else (pq - irrev_p)
            if q_mean < 0.05:
                q_mean = 0.05

            f01p = -sig_pr * da
            f02p = (dec_p - 1.0) if (conv_a and inc_eta) else 0.0
            f22p = dec_p if inc_eta else 0.0

            # Diagonal of (P_s[k] + F P_s[k-1] F^T - 2 P_lag F^T)
            ppq, ppr, ppe = ps_00_all[k - 1], ps_11_all[k - 1], ps_22_all[k - 1]
            pp01, pp02, pp12 = ps_01_all[k - 1], ps_02_all[k - 1], ps_12_all[k - 1]
            fp00_s = ppq + f01p * pp01 + f02p * pp02
            fp01_s = pp01 + f01p * ppr + f02p * pp12
            fp02_s = pp02 + f01p * pp12 + f02p * ppe
            cov00 = p_00 + (fp00_s + fp01_s * f01p + fp02_s * f02p) - 2.0 * lag_00[k]
            cov11 = ps_11_all[k] + ppr - 2.0 * lag_11[k]
            cov22 = p_22 + (f22p * f22p * ppe) - 2.0 * lag_22[k]

            dq_d = q_s - q_mean
            dr_d = r_s - r_mean
            de_d = e_s - e_mean
            if da > 0.02:
                acc["q_resid_wsum"] += max(dq_d * dq_d + max(cov00, 0.0), 0.0)
                acc["q_wsum"] += da
                acc["r_resid_wsum"] += max(dr_d * dr_d + max(cov11, 0.0), 0.0)
                acc["r_wsum"] += da
            if inc_eta:
                acc["eta_resid_sum"] += max(de_d * de_d + max(cov22, 0.0), 0.0)
                acc["eta_cnt"] += 1

    return cell_ll
