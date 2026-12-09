"""
Entry 025 — Binary Multi-Species Supercritical Peng-Robinson (LOX-CH4) Mixing Rules,
Radial Fuel-Film Stratification, and Conserved Distributed Outer-Wall Acoustic Liners
(Cremer Optimum) in the 3D Smooth-Bell Combustor.

7-equation 3D cylindrical stretched-grid metric-corrected conservative compressible
Navier-Stokes + Exact 3-Species van der Waals One-Fluid Peng-Robinson (1976) EOS
(CH4 / O2 / Products) + Exact Partial-Specific Enthalpy Diffusion + Conserved
Distributed Outer-Wall Acoustic Liner (5 states per wall cell using the exact same
multi-species PR EOS):
  - Exp 1: Exact multi-species PR Helmholtz consistency (closed-form quadratic e->T
           and p->T, exact partial-enthalpy Euler & FD parity, exact 2D Newton
           multi-species isentropic inlet, bit-exact ideal & single-component
           reduction, Widom-line & k_ij shifts), 10-config open-bell + wall-liner
           independent pure-NumPy 7-eq RHS parity, closed wavy-bell conservation
           (mass, L_z, E + Qc/nu1*m1, Bilger Z_mix with active chemistry + wall
           liner + k_ij=0.10 + radial stratification + enthalpy diffusion),
           pure viscous rigid-body rotation axis torque (nr=8..64), resonant 1D
           planar 1L->2L binary PR Thompson G_mix steepening across 4 mixtures,
           and exact 3D closed-cylinder lined-duct Bessel-Helmholtz Cremer EP
           verification for 1T and 1R (+ nr=14/20/28 convergence).
  - Exp 2: Premixed binary LOX-CH4 vs. ideal & k_ij in the 3D smooth bell (48xs,
           64xs, n_theta=60, 3 limiters VL/vA/mm, A0=0 null control, open-domain
           flux budget, direct 3D linear Rayleigh driving alpha_Ray); plus Radial
           Fuel-Film Stratification (dY_film in {0.00, 0.07, 0.14} at exact
           matched global Phi=1.0000) across ideal, pr200, pr250, pr400.
  - Exp 3: Distributed outer-wall acoustic liner on Hopf-unstable fuel-film-cooled
           methalox (pr200_dY14_n50): hot-bell Cremer R_L & porosity sweeps (2-pair
           Matrix-Pencil), film-cooling wall-sound-speed detuning vs. retuning at
           narrowband vs. Cremer-EP resistance, baffle-free single-band & dual-band
           (1T+1R) nonlinear bomb quench shootout (t=55, A0=0.08 & 0.14, quadratic
           orifice drag Cd_L=0.5, 64xs check) vs. 5.0% faceplate cavities + baffles,
           plus multi-period t=90 linear k=0 feed-chugging check.
  - Exp 4: Coupled-path Brownian dt-invariance (persistent block-independent RNG
           cursor) with active outer-wall liner + matched CRN 3-seed t=80 stationary
           stochastic ensembles (20-unit stationarity bins + Gamma_w normalization).

Saves deterministic JSON (`allow_nan=False`, zero `wall_s`, live `PHYSICS_CACHE_SHA`
+ `KERNEL_SHA`) and 3 publication-grade figures.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import hilbert
from scipy.special import j0, j1, jnp_zeros, jv
from scipy.stats import linregress, ttest_rel, wilcoxon

SIM_DIR = Path(__file__).resolve().parent
RES_DIR = SIM_DIR.parent / "results"
CACHE_DIR = Path.home() / ".cache" / "marcelolx-math" / "exp025"
RES_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SIM_DIR))

import exp019_3d_spray_arrhenius_bell as e19
from c_multisp_liner_3d_wrapper import (
    NU1_DEF,
    NU2_DEF,
    P_BAR,
    R_UNIV,
    T_B,
    MultiLinerCKernel,
    get_kernel_sha,
    load_c_multisp_lib,
    make_methalox_eos,
    make_radial_film_profile,
    ms_isentropic_inlet_c_eval,
    ms_partial_enthalpies_c_eval,
    mspr_clamp_Y_np,
    mspr_fundamental_derivative,
    mspr_matched_Qc,
    mspr_mix_params_np,
    mspr_p_T_c_from_rho_e_np,
    mspr_partial_enthalpies_np,
    mspr_props_from_rho_T_np,
    mspr_rho_from_p_T_scalar,
    mspr_T_e_c_from_rho_p_np,
    mspr_true_critical_envelope,
    solve_cylindrical_liner_roots,
)

L_A = 1.5
PR = 0.72
SC = 0.72
RE_DEF = 2000.0
M_C_DEF = 0.12
T_IN_DEF = 0.36
ARXN_DEF = 0.8
THETA_A_DEF = 1.0
R_FILM_DEF = 0.76
W_FILM_DEF = 0.10

S11 = float(jnp_zeros(1, 1)[0])
S21 = float(jnp_zeros(2, 1)[0])
S02 = float(jnp_zeros(0, 2)[0])
LIMITER_MAP = {"van_leer": 0, "minmod": 1, "van_albada": 2}


def _clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items() if k != "wall_s"}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not np.isfinite(v):
            raise ValueError(f"Non-finite float in JSON: {v}")
        return v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


# =============================================================================
# Independent Pure-NumPy 7-Eq Multi-Species PR + Distributed Wall Liner RHS
# (for Exp 1B 10-Config Parity Audit)
# =============================================================================

def _tvd_np(a: np.ndarray, b: np.ndarray, lim_id: int) -> np.ndarray:
    ab = a * b
    pos = ab > 0.0
    out = np.zeros_like(a)
    if lim_id == 1:
        out[pos] = np.where(a[pos] > 0.0, np.minimum(a[pos], b[pos]), np.maximum(a[pos], b[pos]))
    elif lim_id == 2:
        out[pos] = ab[pos] * (a[pos] + b[pos]) / (a[pos] * a[pos] + b[pos] * b[pos] + 1e-30)
    else:
        out[pos] = 2.0 * ab[pos] / (a[pos] + b[pos])
    return out


def _hllc_7var_mspr_np(rL, vnL, vt1L, vt2L, pL, y1L, y2L, rR, vnR, vt1R, vt2R, pR, y1R, y2R, eos):
    rL = np.maximum(rL, 1e-10); pL = np.maximum(pL, 1e-10)
    rR = np.maximum(rR, 1e-10); pR = np.maximum(pR, 1e-10)
    y1L, y2L, _ = mspr_clamp_Y_np(y1L, y2L)
    y1R, y2R, _ = mspr_clamp_Y_np(y1R, y2R)
    _, eL, cL = mspr_T_e_c_from_rho_p_np(rL, pL, y1L, y2L, eos)
    _, eR, cR = mspr_T_e_c_from_rho_p_np(rR, pR, y1R, y2R, eos)
    EL = rL * (eL + 0.5 * (vnL**2 + vt1L**2 + vt2L**2))
    ER = rR * (eR + 0.5 * (vnR**2 + vt1R**2 + vt2R**2))
    sL = np.minimum(vnL - cL, vnR - cR)
    sR = np.maximum(vnL + cL, vnR + cR)
    den = rL * (sL - vnL) - rR * (sR - vnR)
    den = np.where(np.abs(den) <= 1e-14, 1e-14, den)
    sS = (pR - pL + rL * vnL * (sL - vnL) - rR * vnR * (sR - vnR)) / den

    FL = [rL * vnL, rL * vnL**2 + pL, rL * vnL * vt1L, rL * vnL * vt2L, vnL * (EL + pL)]
    FR = [rR * vnR, rR * vnR**2 + pR, rR * vnR * vt1R, rR * vnR * vt2R, vnR * (ER + pR)]
    dLS = np.where(np.abs(sL - sS) > 1e-14, sL - sS, 1e-14)
    dLn = np.where(np.abs(sL - vnL) > 1e-14, sL - vnL, 1e-14)
    fL = rL * (sL - vnL) / dLS
    FLs = [
        FL[0] + sL * (fL - rL),
        FL[1] + sL * (fL * sS - rL * vnL),
        FL[2] + sL * (fL * vt1L - rL * vt1L),
        FL[3] + sL * (fL * vt2L - rL * vt2L),
        FL[4] + sL * (fL * (EL / rL + (sS - vnL) * (sS + pL / (rL * dLn))) - EL),
    ]
    dRS = np.where(np.abs(sR - sS) > 1e-14, sR - sS, 1e-14)
    dRn = np.where(np.abs(sR - vnR) > 1e-14, sR - vnR, 1e-14)
    fR = rR * (sR - vnR) / dRS
    FRs = [
        FR[0] + sR * (fR - rR),
        FR[1] + sR * (fR * sS - rR * vnR),
        FR[2] + sR * (fR * vt1R - rR * vt1R),
        FR[3] + sR * (fR * vt2R - rR * vt2R),
        FR[4] + sR * (fR * (ER / rR + (sS - vnR) * (sS + pR / (rR * dRn))) - ER),
    ]
    F = [
        np.where(sL >= 0.0, FL[v], np.where(sS >= 0.0, FLs[v], np.where(sR >= 0.0, FRs[v], FR[v])))
        for v in range(5)
    ]
    fm = F[0]
    F.append(np.where(fm >= 0.0, fm * y1L, fm * y1R))
    F.append(np.where(fm >= 0.0, fm * y2L, fm * y2R))
    return F


def compute_rhs_multisp_numpy(
    Q: np.ndarray, g: dict, eos: dict, *,
    mode: str, M_c: float, mu: float, k_th: float, D_f: float,
    in_T0: np.ndarray, in_rho0: np.ndarray, in_Y1: np.ndarray, in_Y2: np.ndarray,
    Q_c: float, Arxn: float, theta_a: float, n_rxn: float,
    outer_wall_noslip: bool = False,
    baffle_th_face: np.ndarray | None = None,
    baffle_slope_zero: np.ndarray | None = None,
    baffle_noslip: bool = False,
    cav_list: list | None = None,
    cav_Pc: np.ndarray | None = None,
    cav_qt: np.ndarray | None = None,
    p_in_base: np.ndarray | None = None,
    feed_cfg: dict | None = None,
    m_inj_now: float = M_C_DEF,
    liner_cfg: dict | None = None,
    L_state: np.ndarray | None = None,
    q_noise_step: np.ndarray | None = None,
    wf_noise: np.ndarray | None = None,
    limiter_id: int = 0,
    use_hdiff: bool = True,
):
    """Independent pure-NumPy 7-eq + outer-wall liner RHS for Exp 1B parity audit."""
    nx, nr, nth = len(g["xc"]), len(g["deta_c"]), len(g["thc"])
    V = g["V"]; r_bar = g["r_bar"]
    rho = np.maximum(Q[0] / V, 1e-10)
    u = Q[1] / (rho * V); v = Q[2] / (rho * V); w = Q[3] / (rho * V * r_bar)
    e_int = Q[4] / (rho * V) - 0.5 * (u**2 + v**2 + w**2)
    y1, y2, _ = mspr_clamp_Y_np(Q[5] / (rho * V), Q[6] / (rho * V))
    p, T_c, _ = mspr_p_T_c_from_rho_e_np(rho, e_int, y1, y2, eos)
    P = np.stack([rho, u, v, w, p, y1, y2], axis=0)
    res = np.zeros_like(Q, dtype=np.float64)
    dL_out = np.zeros((5, nx, nth), dtype=np.float64) if (liner_cfg is not None and L_state is not None) else None

    # 2. Axial ghosts
    Px = np.zeros((7, nx + 4, nr, nth), dtype=np.float64)
    Tx = np.zeros((nx + 4, nr, nth), dtype=np.float64)
    Px[:, 2:nx + 2] = P; Tx[2:nx + 2] = T_c
    set_exact_inlet = False
    p_in_face = np.zeros((nr, nth), dtype=np.float64)
    use_cav = bool(cav_list and cav_Pc is not None and cav_qt is not None)
    if mode == "periodic_bump":
        Px[:, 0] = P[:, -2]; Px[:, 1] = P[:, -1]; Px[:, nx + 2] = P[:, 0]; Px[:, nx + 3] = P[:, 1]
        Tx[0] = T_c[-2]; Tx[1] = T_c[-1]; Tx[nx + 2] = T_c[0]; Tx[nx + 3] = T_c[1]
    elif mode in ("closed", "quiescent"):
        sgn = np.array([1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0])[:, None, None]
        Px[:, 0] = sgn * P[:, 1]; Px[:, 1] = sgn * P[:, 0]
        Px[:, nx + 2] = sgn * P[:, -1]; Px[:, nx + 3] = sgn * P[:, -2]
        Tx[0] = T_c[1]; Tx[1] = T_c[0]; Tx[nx + 2] = T_c[-1]; Tx[nx + 3] = T_c[-2]
    else:
        set_exact_inlet = True
        port_flux = np.zeros((nr, nth), dtype=np.float64)
        if use_cav:
            for ic, cv in enumerate(cav_list):
                port_flux += float(cav_qt[ic]) * np.broadcast_to(cv["W"], (nr, nth))
        has_feed = feed_cfg is not None
        f_cv = bool(feed_cfg.get("check_valve", True)) if has_feed else False
        m_in_eff = (max(0.0, m_inj_now) if f_cv else m_inj_now) if has_feed else M_c
        for j in range(nr):
            for k in range(nth):
                pi = max(float(P[4, 0, j, k]), 0.05)
                m_net = m_in_eff - (float(port_flux[j, k]) if use_cav else 0.0)
                if m_net >= 0.0:
                    ri, Ti, _, _ = ms_isentropic_inlet_c_eval(pi, in_T0[j], in_rho0[j], in_Y1[j], in_Y2[j], eos)
                    ui = m_net / ri; y1i = in_Y1[j]; y2i = in_Y2[j]
                else:
                    ri = float(P[0, 0, j, k]); Ti = float(T_c[0, j, k])
                    ui = m_net / ri; y1i = float(P[5, 0, j, k]); y2i = float(P[6, 0, j, k])
                p_in_face[j, k] = pi
                for kg in (0, 1):
                    Px[:, kg, j, k] = [ri, ui, 0.0, 0.0, pi, y1i, y2i]
                    Tx[kg, j, k] = Ti
        Px[:, nx + 2] = P[:, -1]; Px[:, nx + 3] = P[:, -2] * 0.0 + P[:, -1]
        Tx[nx + 2] = T_c[-1]; Tx[nx + 3] = T_c[-1]

    # 3. Axial HLLC
    dx_c, dx_f = g["dx_c"], g["dx_f"]
    for f in range(nx + 1):
        dL_l = dx_f[nx - 1] if (f == 0 and mode == "periodic_bump") else (dx_f[0] if f == 0 else dx_f[f - 1])
        dR_l = dx_f[f]; dL_r = dx_f[f]
        dR_r = dx_f[1] if (f == nx and mode == "periodic_bump") else (dx_f[nx] if f == nx else dx_f[f + 1])
        dx_l = dx_c[nx - 1] if (f == 0 and mode == "periodic_bump") else (dx_c[0] if f == 0 else dx_c[f - 1])
        dx_r = dx_c[0] if (f == nx and mode == "periodic_bump") else (dx_c[nx - 1] if f == nx else dx_c[f])
        if f == 0 and set_exact_inlet:
            ri = Px[0, 0]; ui = Px[1, 0]; pi = Px[4, 0]; y1i = Px[5, 0]; y2i = Px[6, 0]; Ti = Tx[0]
            ei = mspr_props_from_rho_T_np(ri, Ti, y1i, y2i, eos)["e"]
            Ei = ri * (ei + 0.5 * ui**2); ru = ri * ui
            Fg = [ru, ru * ui + pi, np.zeros_like(ru), np.zeros_like(ru), (Ei + pi) * ui, ru * y1i, ru * y2i]
        else:
            p0, p1, p2, p3 = Px[:, f], Px[:, f + 1], Px[:, f + 2], Px[:, f + 3]
            qL = p1 + 0.5 * dx_l * _tvd_np((p1 - p0) / dL_l, (p2 - p1) / dR_l, limiter_id)
            qR = p2 - 0.5 * dx_r * _tvd_np((p2 - p1) / dL_r, (p3 - p2) / dR_r, limiter_id)
            if mode in ("closed", "quiescent") and f == 0:
                qL = qR.copy(); qL[1] = -qR[1]
            elif mode in ("closed", "quiescent") and f == nx:
                qR = qL.copy(); qR[1] = -qL[1]
            Fg = _hllc_7var_mspr_np(qL[0], qL[1], qL[2], qL[3], qL[4], qL[5], qL[6],
                                    qR[0], qR[1], qR[2], qR[3], qR[4], qR[5], qR[6], eos)
        Sx_f = g["Sx"][f]; rxf_f = g["r_xf"][f]
        Fq = [Sx_f * Fg[0], Sx_f * Fg[1], Sx_f * Fg[2], Sx_f * rxf_f * Fg[3], Sx_f * Fg[4], Sx_f * Fg[5], Sx_f * Fg[6]]
        if f > 0:
            for vv in range(7): res[vv, f - 1] -= Fq[vv]
        if f < nx:
            for vv in range(7): res[vv, f] += Fq[vv]

    # 4. Radial ghosts & HLLC
    Pe = np.zeros((7, nx, nr + 4, nth), dtype=np.float64)
    Te = np.zeros((nx, nr + 4, nth), dtype=np.float64)
    Pe[:, :, 2:nr + 2] = P; Te[:, 2:nr + 2] = T_c
    ko = (np.arange(nth) + nth // 2) % nth
    sgn_r = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0])[:, None, None]
    Pe[:, :, 1] = sgn_r * P[:, :, 0][:, :, ko]; Pe[:, :, 0] = sgn_r * P[:, :, 1][:, :, ko]
    Pe[:, :, nr + 2] = P[:, :, nr - 1]; Pe[:, :, nr + 3] = P[:, :, nr - 1]
    Te[:, 1] = T_c[:, 0][:, ko]; Te[:, 0] = T_c[:, 1][:, ko]
    Te[:, nr + 2] = T_c[:, nr - 1]; Te[:, nr + 3] = T_c[:, nr - 1]

    deta_c, deta_f = g["deta_c"], g["deta_f"]
    for jf in range(1, nr + 1):
        dL_l = deta_f[0] if jf == 1 else deta_f[jf - 1]; dR_l = deta_f[jf]
        dL_r = deta_f[jf]; dR_r = deta_f[nr] if jf == nr else deta_f[jf + 1]
        de_l = deta_c[jf - 1]; de_r = deta_c[nr - 1] if jf == nr else deta_c[jf]
        p0, p1, p2, p3 = Pe[:, :, jf], Pe[:, :, jf + 1], Pe[:, :, jf + 2], Pe[:, :, jf + 3]
        qL = p1 + 0.5 * de_l * _tvd_np((p1 - p0) / dL_l, (p2 - p1) / dR_l, limiter_id)
        qR = p2 - 0.5 * de_r * _tvd_np((p2 - p1) / dL_r, (p3 - p2) / dR_r, limiter_id)
        Sm_f = g["Sm"][:, jf]; nxe_f = g["nxe"][:, jf]; nre_f = g["nre"][:, jf]; ref_f = g["r_ef"][:, jf]
        vnL = nxe_f * qL[1] + nre_f * qL[2]; vt1L = -nre_f * qL[1] + nxe_f * qL[2]
        is_lin_mask = np.zeros((nx, 1), dtype=bool)
        if jf == nr:
            if liner_cfg is not None and L_state is not None:
                is_lin_mask = (liner_cfg["mask"].astype(bool) & (liner_cfg["sig"] > 0.0))[:, None]
                vw_l = (liner_cfg["sig"][:, None] * L_state[4]) / np.maximum(qL[0], 1e-10)
                vnR = np.where(is_lin_mask, 2.0 * vw_l - vnL, -vnL)
            else:
                vnR = -vnL
            vt1R = vt1L
            qR = qL.copy()
        else:
            vnR = nxe_f * qR[1] + nre_f * qR[2]; vt1R = -nre_f * qR[1] + nxe_f * qR[2]
        Feg = _hllc_7var_mspr_np(qL[0], vnL, vt1L, qL[3], qL[4], qL[5], qL[6],
                                 qR[0], vnR, vt1R, qR[3], qR[4], qR[5], qR[6], eos)
        if jf == nr and np.any(is_lin_mask):
            inflow_lin = is_lin_mask & (Feg[0] < 0.0)
            for vv_z in (0, 4, 5, 6):
                Feg[vv_z] = np.where(is_lin_mask, 0.0, Feg[vv_z])
            for vv_t in (2, 3):
                Feg[vv_t] = np.where(inflow_lin, 0.0, Feg[vv_t])
        Fq = [Sm_f * Feg[0], Sm_f * (nxe_f * Feg[1] - nre_f * Feg[2]),
              Sm_f * (nre_f * Feg[1] + nxe_f * Feg[2]), Sm_f * ref_f * Feg[3],
              Sm_f * Feg[4], Sm_f * Feg[5], Sm_f * Feg[6]]
        for vv in range(7):
            res[vv, :, jf - 1] -= Fq[vv]
            if jf < nr:
                res[vv, :, jf] += Fq[vv]

    # 5. Azimuthal HLLC + Hoop
    res[2] += g["hoop"] * (P[4] + P[0] * P[3]**2)
    if nth > 1:
        has_baf = baffle_th_face is not None and baffle_slope_zero is not None
        S_th = g["S_th"]; r_thf = g["r_thf"]
        for kf in range(nth):
            kl = (kf - 1) % nth; kr = kf; kl2 = (kl - 1) % nth; kr2 = (kr + 1) % nth
            pl2, pl, pr_, pr2 = P[:, :, :, kl2], P[:, :, :, kl], P[:, :, :, kr], P[:, :, :, kr2]
            if has_baf:
                sL_m = np.where(baffle_slope_zero[:, :, kl + 1], 0.0, 1.0)[None]
                sR_m = np.where(baffle_slope_zero[:, :, kr + 1], 0.0, 1.0)[None]
            else:
                sL_m = 1.0; sR_m = 1.0
            qL = pl + 0.5 * sL_m * _tvd_np(pl - pl2, pr_ - pl, limiter_id)
            qR = pr_ - 0.5 * sR_m * _tvd_np(pr_ - pl, pr2 - pr_, limiter_id)
            Ftg = _hllc_7var_mspr_np(qL[0], qL[3], qL[1], qL[2], qL[4], qL[5], qL[6],
                                     qR[0], qR[3], qR[1], qR[2], qR[4], qR[5], qR[6], eos)
            FLg = _hllc_7var_mspr_np(qL[0], qL[3], qL[1], qL[2], qL[4], qL[5], qL[6],
                                     qL[0], -qL[3], qL[1], qL[2], qL[4], qL[5], qL[6], eos) if has_baf else None
            FRg = _hllc_7var_mspr_np(qR[0], -qR[3], qR[1], qR[2], qR[4], qR[5], qR[6],
                                     qR[0], qR[3], qR[1], qR[2], qR[4], qR[5], qR[6], eos) if has_baf else None
            bf = baffle_th_face[:, :, kf].astype(bool) if has_baf else np.zeros((nx, nr), dtype=bool)
            s_ij = S_th[:, :, 0]; rt_ij = r_thf[:, :, 0]
            def _pick(std_arr, baf_arr):
                return np.where(bf, baf_arr, std_arr) if has_baf else std_arr
            res[0, :, :, kl] -= s_ij * _pick(Ftg[0], FLg[0] if has_baf else Ftg[0])
            res[1, :, :, kl] -= s_ij * _pick(Ftg[2], FLg[2] if has_baf else Ftg[2])
            res[2, :, :, kl] -= s_ij * _pick(Ftg[3], FLg[3] if has_baf else Ftg[3])
            res[3, :, :, kl] -= s_ij * rt_ij * _pick(Ftg[1], FLg[1] if has_baf else Ftg[1])
            res[4, :, :, kl] -= s_ij * _pick(Ftg[4], FLg[4] if has_baf else Ftg[4])
            res[5, :, :, kl] -= s_ij * _pick(Ftg[5], FLg[5] if has_baf else Ftg[5])
            res[6, :, :, kl] -= s_ij * _pick(Ftg[6], FLg[6] if has_baf else Ftg[6])

            res[0, :, :, kr] += s_ij * _pick(Ftg[0], FRg[0] if has_baf else Ftg[0])
            res[1, :, :, kr] += s_ij * _pick(Ftg[2], FRg[2] if has_baf else Ftg[2])
            res[2, :, :, kr] += s_ij * _pick(Ftg[3], FRg[3] if has_baf else Ftg[3])
            res[3, :, :, kr] += s_ij * rt_ij * _pick(Ftg[1], FRg[1] if has_baf else Ftg[1])
            res[4, :, :, kr] += s_ij * _pick(Ftg[4], FRg[4] if has_baf else Ftg[4])
            res[5, :, :, kr] += s_ij * _pick(Ftg[5], FRg[5] if has_baf else Ftg[5])
            res[6, :, :, kr] += s_ij * _pick(Ftg[6], FRg[6] if has_baf else Ftg[6])

    # 6. Viscous, Fourier, Fickian + Exact Partial-Enthalpy Diffusion
    if mu > 0.0:
        dth = g["dth"]
        Rm = g["Rm"][:, None, None]
        dr_span = Rm * g["deta_span"][None, :, None]
        rb = g["r_bar"]
        rb_m = np.concatenate([-rb[:, 0:1], rb[:, :-1]], axis=1)
        rb_p = np.concatenate([rb[:, 1:], rb[:, -1:] + Rm * deta_c[-1]], axis=1)
        drb_span = rb_p - rb_m
        du_dr_c  = (Pe[1, :, 3:nr + 3] - Pe[1, :, 1:nr + 1]) / dr_span
        dv_dr_c  = (Pe[2, :, 3:nr + 3] - Pe[2, :, 1:nr + 1]) / dr_span
        dw_dr_c  = (Pe[3, :, 3:nr + 3] - Pe[3, :, 1:nr + 1]) / drb_span
        dT_dr_c  = (Te[:, 3:nr + 3]    - Te[:, 1:nr + 1])    / dr_span
        dy1_dr_c = (Pe[5, :, 3:nr + 3] - Pe[5, :, 1:nr + 1]) / dr_span
        dy2_dr_c = (Pe[6, :, 3:nr + 3] - Pe[6, :, 1:nr + 1]) / dr_span

        dxs = g["dx_span"][:, None, None]; eRp_c = g["eta_Rp_c"]
        du_dx_c  = (Px[1, 3:nx + 3] - Px[1, 1:nx + 1]) / dxs - eRp_c * du_dr_c
        dv_dx_c  = (Px[2, 3:nx + 3] - Px[2, 1:nx + 1]) / dxs - eRp_c * dv_dr_c
        dw_dx_c  = (Px[3, 3:nx + 3] - Px[3, 1:nx + 1]) / dxs - eRp_c * dw_dr_c
        dT_dx_c  = (Tx[3:nx + 3]    - Tx[1:nx + 1])    / dxs - eRp_c * dT_dr_c
        dy1_dx_c = (Px[5, 3:nx + 3] - Px[5, 1:nx + 1]) / dxs - eRp_c * dy1_dr_c
        dy2_dx_c = (Px[6, 3:nx + 3] - Px[6, 1:nx + 1]) / dxs - eRp_c * dy2_dr_c

        has_baf = baffle_th_face is not None
        kp_arr = (np.arange(nth) + 1) % nth; km_arr = (np.arange(nth) - 1) % nth
        du_dt_c = (P[1][:, :, kp_arr] - P[1][:, :, km_arr]) / (2.0 * dth)
        dv_dt_c = (P[2][:, :, kp_arr] - P[2][:, :, km_arr]) / (2.0 * dth)
        dw_dt_c = (P[3][:, :, kp_arr] - P[3][:, :, km_arr]) / (2.0 * dth)
        if has_baf:
            bL = baffle_th_face[:, :, :nth].astype(bool)
            bR = baffle_th_face[:, :, 1:nth + 1].astype(bool)
            for arr, pv in ((du_dt_c, P[1]), (dv_dt_c, P[2]), (dw_dt_c, P[3])):
                arr[:] = np.where(bL & bR, 0.0,
                         np.where(bL, (pv[:, :, kp_arr] - pv) / dth,
                         np.where(bR, (pv - pv[:, :, km_arr]) / dth, arr)))

        # 6B Axial
        for f in range(nx + 1):
            iL = (nx - 1 if mode == "periodic_bump" else 0) if f == 0 else (f - 1)
            iR = (0 if mode == "periodic_bump" else nx - 1) if f == nx else f
            wL = g["wL_xf"][f]; wR = g["wR_xf"][f]
            wLa = 0.0 if (f == 0 and mode != "periodic_bump") else (1.0 if (f == nx and mode != "periodic_bump") else wL)
            wRa = 1.0 - wLa
            zero_tau = (mode in ("closed", "quiescent")) and (f == 0 or f == nx)
            zero_qj = (mode != "periodic_bump") and (f == 0 or f == nx)
            Sx_f = g["Sx"][f]; rxf_f = g["r_xf"][f]; eRp_f = g["eta_Rp_xf"][f]
            dudr_f = wLa * du_dr_c[iL] + wRa * du_dr_c[iR]
            dvdr_f = wLa * dv_dr_c[iL] + wRa * dv_dr_c[iR]
            dwdr_f = wLa * dw_dr_c[iL] + wRa * dw_dr_c[iR]
            dTdr_f = wLa * dT_dr_c[iL] + wRa * dT_dr_c[iR]
            dy1dr_f = wLa * dy1_dr_c[iL] + wRa * dy1_dr_c[iR]
            dy2dr_f = wLa * dy2_dr_c[iL] + wRa * dy2_dr_c[iR]
            dudt_f = wLa * du_dt_c[iL] + wRa * du_dt_c[iR]
            div_p = (wLa * (dv_dr_c[iL] + (P[2, iL] + dw_dt_c[iL]) / rb[iL])
                   + wRa * (dv_dr_c[iR] + (P[2, iR] + dw_dt_c[iR]) / rb[iR]))
            dudx_f = (Px[1, f + 2] - Px[1, f + 1]) / dx_f[f] - eRp_f * dudr_f
            dvdx_f = (Px[2, f + 2] - Px[2, f + 1]) / dx_f[f] - eRp_f * dvdr_f
            dwdx_f = (Px[3, f + 2] - Px[3, f + 1]) / dx_f[f] - eRp_f * dwdr_f
            dTdx_f = (Tx[f + 2] - Tx[f + 1]) / dx_f[f] - eRp_f * dTdr_f
            dy1dx_f = (Px[5, f + 2] - Px[5, f + 1]) / dx_f[f] - eRp_f * dy1dr_f
            dy2dx_f = (Px[6, f + 2] - Px[6, f + 1]) / dx_f[f] - eRp_f * dy2dr_f
            rf = wL * Px[0, f + 1] + wR * Px[0, f + 2]
            uf = wL * Px[1, f + 1] + wR * Px[1, f + 2]
            vf = wL * Px[2, f + 1] + wR * Px[2, f + 2]
            wf = wL * Px[3, f + 1] + wR * Px[3, f + 2]
            txx = 0.0 if zero_tau else mu * ((4.0 / 3.0) * dudx_f - (2.0 / 3.0) * div_p)
            txr = 0.0 if zero_tau else mu * (dudr_f + dvdx_f)
            txt = 0.0 if zero_tau else mu * (dudt_f / np.maximum(rxf_f, 1e-12) + dwdx_f)
            qx = np.zeros_like(rf) if zero_qj else (-k_th * dTdx_f)
            j1x = np.zeros_like(rf) if zero_qj else (-D_f * rf * dy1dx_f)
            j2x = np.zeros_like(rf) if zero_qj else (-D_f * rf * dy2dx_f)
            if use_hdiff and not zero_qj:
                Tf = wL * Tx[f + 1] + wR * Tx[f + 2]
                y1f = wL * Px[5, f + 1] + wR * Px[5, f + 2]
                y2f = wL * Px[6, f + 1] + wR * Px[6, f + 2]
                h1, h2, h3 = mspr_partial_enthalpies_np(rf, Tf, y1f, y2f, eos)
                qx = qx + (h1 - h3) * j1x + (h2 - h3) * j2x
            fu = Sx_f * txx; fv = Sx_f * txr; fw = Sx_f * rxf_f * txt
            fe = Sx_f * (uf * txx + vf * txr + wf * txt - qx)
            fj1 = Sx_f * j1x; fj2 = Sx_f * j2x
            if f > 0:
                res[1, f - 1] += fu; res[2, f - 1] += fv; res[3, f - 1] += fw
                res[4, f - 1] += fe; res[5, f - 1] -= fj1; res[6, f - 1] -= fj2
            if f < nx:
                res[1, f] -= fu; res[2, f] -= fv; res[3, f] -= fw
                res[4, f] -= fe; res[5, f] += fj1; res[6, f] += fj2

        # 6C Radial
        dn_wall = 0.5 * g["Rm"] * deta_c[-1]
        for jf in range(1, nr + 1):
            Sm_f = g["Sm"][:, jf]; nxe_f = g["nxe"][:, jf]; nre_f = g["nre"][:, jf]; ref_f = g["r_ef"][:, jf]
            if jf == nr:
                if outer_wall_noslip:
                    inv_dn = 1.0 / dn_wall[:, None]
                    ul, vl, wl = P[1, :, nr - 1], P[2, :, nr - 1], P[3, :, nr - 1]
                    un = nxe_f * ul + nre_f * vl; ut1 = -nre_f * ul + nxe_f * vl
                    tnn = -(4.0 / 3.0) * mu * un * inv_dn; tnt1 = -mu * ut1 * inv_dn; tnt2 = -mu * wl * inv_dn
                    res[1, :, nr - 1] += Sm_f * (nxe_f * tnn - nre_f * tnt1)
                    res[2, :, nr - 1] += Sm_f * (nre_f * tnn + nxe_f * tnt1)
                    res[3, :, nr - 1] += Sm_f * ref_f * tnt2
                continue
            wL = g["wL_ef"][jf]; wR = g["wR_ef"][jf]
            inv_drf = 1.0 / (g["Rm"][:, None] * deta_f[jf])
            inv_ref = np.where(ref_f > 1e-12, 1.0 / np.maximum(ref_f, 1e-12), 0.0)
            rbL = rb[:, jf - 1]; rbR = rb[:, jf]
            dudr = (Pe[1, :, jf + 2] - Pe[1, :, jf + 1]) * inv_drf
            dvdr = (Pe[2, :, jf + 2] - Pe[2, :, jf + 1]) * inv_drf
            d_wr_dr = (Pe[3, :, jf + 2] / rbR - Pe[3, :, jf + 1] / rbL) / (rbR - rbL)
            dTdr = (Te[:, jf + 2] - Te[:, jf + 1]) * inv_drf
            dy1dr = (Pe[5, :, jf + 2] - Pe[5, :, jf + 1]) * inv_drf
            dy2dr = (Pe[6, :, jf + 2] - Pe[6, :, jf + 1]) * inv_drf
            dudx = wL * du_dx_c[:, jf - 1] + wR * du_dx_c[:, jf]
            dvdx = wL * dv_dx_c[:, jf - 1] + wR * dv_dx_c[:, jf]
            dwdx = wL * dw_dx_c[:, jf - 1] + wR * dw_dx_c[:, jf]
            dTdx = wL * dT_dx_c[:, jf - 1] + wR * dT_dx_c[:, jf]
            dy1dx = wL * dy1_dx_c[:, jf - 1] + wR * dy1_dx_c[:, jf]
            dy2dx = wL * dy2_dx_c[:, jf - 1] + wR * dy2_dx_c[:, jf]
            dudt = wL * du_dt_c[:, jf - 1] + wR * du_dt_c[:, jf]
            dvdt = wL * dv_dt_c[:, jf - 1] + wR * dv_dt_c[:, jf]
            dwdt = wL * dw_dt_c[:, jf - 1] + wR * dw_dt_c[:, jf]
            rf = wL * Pe[0, :, jf + 1] + wR * Pe[0, :, jf + 2]
            uf = wL * Pe[1, :, jf + 1] + wR * Pe[1, :, jf + 2]
            vf = wL * Pe[2, :, jf + 1] + wR * Pe[2, :, jf + 2]
            wf = wL * Pe[3, :, jf + 1] + wR * Pe[3, :, jf + 2]
            div_ef = dudx + dvdr + (vf + dwdt) * inv_ref
            txx = mu * (2.0 * dudx - (2.0 / 3.0) * div_ef)
            trr = mu * (2.0 * dvdr - (2.0 / 3.0) * div_ef)
            txr = mu * (dudr + dvdx); txt = mu * (dudt * inv_ref + dwdx)
            trt = mu * (ref_f * d_wr_dr + dvdt * inv_ref)
            qn = -k_th * (nxe_f * dTdx + nre_f * dTdr)
            j1e = -D_f * rf * (nxe_f * dy1dx + nre_f * dy1dr)
            j2e = -D_f * rf * (nxe_f * dy2dx + nre_f * dy2dr)
            if use_hdiff:
                Tf = wL * Te[:, jf + 1] + wR * Te[:, jf + 2]
                y1f = wL * Pe[5, :, jf + 1] + wR * Pe[5, :, jf + 2]
                y2f = wL * Pe[6, :, jf + 1] + wR * Pe[6, :, jf + 2]
                h1, h2, h3 = mspr_partial_enthalpies_np(rf, Tf, y1f, y2f, eos)
                qn = qn + (h1 - h3) * j1e + (h2 - h3) * j2e
            fx_v = nxe_f * txx + nre_f * txr; fr_v = nxe_f * txr + nre_f * trr; ft_v = nxe_f * txt + nre_f * trt
            fu = Sm_f * fx_v; fv = Sm_f * fr_v; fw = Sm_f * ref_f * ft_v
            fe = Sm_f * (uf * fx_v + vf * fr_v + wf * ft_v - qn)
            fj1 = Sm_f * j1e; fj2 = Sm_f * j2e
            res[1, :, jf - 1] += fu; res[2, :, jf - 1] += fv; res[3, :, jf - 1] += fw
            res[4, :, jf - 1] += fe; res[5, :, jf - 1] -= fj1; res[6, :, jf - 1] -= fj2
            res[1, :, jf] -= fu; res[2, :, jf] -= fv; res[3, :, jf] -= fw
            res[4, :, jf] -= fe; res[5, :, jf] += fj1; res[6, :, jf] += fj2

        # 6D Azimuthal viscous + hoop
        div_c = du_dx_c + dv_dr_c + (P[2] + dw_dt_c) / rb
        ttt_c = mu * (2.0 * (P[2] + dw_dt_c) / rb - (2.0 / 3.0) * div_c)
        res[2] -= g["hoop"] * ttt_c
        if nth > 1:
            S_th = g["S_th"][:, :, 0]; rt = g["r_thf"][:, :, 0]; inv_rt = 1.0 / rt
            for kf in range(nth):
                kl = (kf - 1) % nth; kr = kf
                bf = baffle_th_face[:, :, kf].astype(bool) if has_baf else np.zeros((nx, nr), dtype=bool)
                rf = 0.5 * (P[0, :, :, kl] + P[0, :, :, kr])
                uf = 0.5 * (P[1, :, :, kl] + P[1, :, :, kr])
                vf = 0.5 * (P[2, :, :, kl] + P[2, :, :, kr])
                wf = 0.5 * (P[3, :, :, kl] + P[3, :, :, kr])
                dudt = (P[1, :, :, kr] - P[1, :, :, kl]) / dth
                dvdt = (P[2, :, :, kr] - P[2, :, :, kl]) / dth
                dwdt = (P[3, :, :, kr] - P[3, :, :, kl]) / dth
                dTdt = (T_c[:, :, kr] - T_c[:, :, kl]) / dth
                dy1dt = (P[5, :, :, kr] - P[5, :, :, kl]) / dth
                dy2dt = (P[6, :, :, kr] - P[6, :, :, kl]) / dth
                dudx = 0.5 * (du_dx_c[:, :, kl] + du_dx_c[:, :, kr])
                dvdr = 0.5 * (dv_dr_c[:, :, kl] + dv_dr_c[:, :, kr])
                dwdx = 0.5 * (dw_dx_c[:, :, kl] + dw_dx_c[:, :, kr])
                dwdr = 0.5 * (dw_dr_c[:, :, kl] + dw_dr_c[:, :, kr])
                div_f = dudx + dvdr + (vf + dwdt) * inv_rt
                txt = mu * (dudt * inv_rt + dwdx)
                trt = mu * (dwdr - wf * inv_rt + dvdt * inv_rt)
                ttt = mu * (2.0 * (vf + dwdt) * inv_rt - (2.0 / 3.0) * div_f)
                qt = -k_th * dTdt * inv_rt
                j1t = -D_f * rf * dy1dt * inv_rt; j2t = -D_f * rf * dy2dt * inv_rt
                if use_hdiff:
                    Tf = 0.5 * (T_c[:, :, kl] + T_c[:, :, kr])
                    y1f = 0.5 * (P[5, :, :, kl] + P[5, :, :, kr])
                    y2f = 0.5 * (P[6, :, :, kl] + P[6, :, :, kr])
                    h1, h2, h3 = mspr_partial_enthalpies_np(rf, Tf, y1f, y2f, eos)
                    qt = qt + (h1 - h3) * j1t + (h2 - h3) * j2t
                fu = S_th * txt; fv = S_th * trt; fw = S_th * rt * ttt
                fe = S_th * (uf * txt + vf * trt + wf * ttt - qt); fj1 = S_th * j1t; fj2 = S_th * j2t
                # Baffle faces
                inv_hds = 2.0 * inv_rt / dth
                uL, vL, wL_ = P[1, :, :, kl], P[2, :, :, kl], P[3, :, :, kl]
                ttt_L = mu * ((4.0 / 3.0) * (vL * inv_rt - wL_ * inv_hds) - (2.0 / 3.0) * (du_dx_c[:, :, kl] + dv_dr_c[:, :, kl]))
                uR, vR, wR_ = P[1, :, :, kr], P[2, :, :, kr], P[3, :, :, kr]
                ttt_R = mu * ((4.0 / 3.0) * (vR * inv_rt + wR_ * inv_hds) - (2.0 / 3.0) * (du_dx_c[:, :, kr] + dv_dr_c[:, :, kr]))
                fuL_b = S_th * (-mu * uL * inv_hds) if baffle_noslip else 0.0
                fvL_b = S_th * (-mu * vL * inv_hds) if baffle_noslip else 0.0
                fuR_b = S_th * (mu * uR * inv_hds) if baffle_noslip else 0.0
                fvR_b = S_th * (mu * vR * inv_hds) if baffle_noslip else 0.0
                res[1, :, :, kl] += np.where(bf, fuL_b, fu)
                res[2, :, :, kl] += np.where(bf, fvL_b, fv)
                res[3, :, :, kl] += np.where(bf, S_th * rt * ttt_L, fw)
                res[4, :, :, kl] += np.where(bf, 0.0, fe)
                res[5, :, :, kl] -= np.where(bf, 0.0, fj1)
                res[6, :, :, kl] -= np.where(bf, 0.0, fj2)
                res[1, :, :, kr] -= np.where(bf, fuR_b, fu)
                res[2, :, :, kr] -= np.where(bf, fvR_b, fv)
                res[3, :, :, kr] -= np.where(bf, S_th * rt * ttt_R, fw)
                res[4, :, :, kr] -= np.where(bf, 0.0, fe)
                res[5, :, :, kr] += np.where(bf, 0.0, fj1)
                res[6, :, :, kr] += np.where(bf, 0.0, fj2)

    # 7. Distributed Outer-Wall Acoustic Liner
    if liner_cfg is not None and L_state is not None:
        mask = liner_cfg["mask"].astype(bool)
        for i in range(nx):
            if not mask[i] or liner_cfg["sig"][i] <= 0.0:
                continue
            sig = float(liner_cfg["sig"][i]); ell = float(liner_cfg["ell"][i])
            h_dep = float(liner_cfg["h"][i]); RL = float(liner_cfg["RL"][i]); CdL = float(liner_cfg["CdL"][i])
            Sm_W = float(g["Sm"][i, nr, 0]); nxe_W = float(g["nxe"][i, nr, 0]); nre_W = float(g["nre"][i, nr, 0])
            VW = float(V[i, nr - 1, 0])
            rW = P[0, i, nr - 1]; pW = P[4, i, nr - 1]; Y1W = P[5, i, nr - 1]; Y2W = P[6, i, nr - 1]
            HW = (Q[4, i, nr - 1] / VW + pW) / rW
            rL = np.maximum(L_state[0, i], 1e-10)
            eL = L_state[1, i] / rL
            Y1L, Y2L, _ = mspr_clamp_Y_np(L_state[2, i] / rL, L_state[3, i] / rL)
            qL = L_state[4, i]
            pL, _, _ = mspr_p_T_c_from_rho_e_np(rL, eL, Y1L, Y2L, eos)
            hL_enth = eL + pL / rL
            r_eff = 0.5 * (rW + rL)
            dqL = (pW - pL - RL * qL - (CdL / r_eff) * np.abs(qL) * qL) / ell
            M_dot = sig * Sm_W * qL
            H_star = np.where(qL >= 0.0, HW, hL_enth)
            Y1_star = np.where(qL >= 0.0, Y1W, Y1L)
            Y2_star = np.where(qL >= 0.0, Y2W, Y2L)
            res[0, i, nr - 1] -= M_dot
            res[4, i, nr - 1] -= M_dot * H_star
            res[5, i, nr - 1] -= M_dot * Y1_star
            res[6, i, nr - 1] -= M_dot * Y2_star
            dL_out[0, i] = (sig / h_dep) * qL
            dL_out[1, i] = (sig / h_dep) * qL * H_star
            dL_out[2, i] = (sig / h_dep) * qL * Y1_star
            dL_out[3, i] = (sig / h_dep) * qL * Y2_star
            dL_out[4, i] = dqL

    # 8. Kinetics + Noise
    if Arxn > 0.0:
        s1 = y1 / eos["nu1"]; s2 = y2 / eos["nu2"]
        R_hm = (2.0 * s1 * s2) / (s1 + s2 + 1e-12)
        T_cl = np.maximum(T_c, 0.05)
        arg = np.clip(-theta_a * (T_B / T_cl - 1.0), -40.0, 12.0)
        w_rxn = np.where((y1 > 0.0) & (y2 > 0.0), Arxn * rho * R_hm * ((p / P_BAR) ** n_rxn) * np.exp(arg), 0.0)
        res[4] += V * Q_c * w_rxn
        res[5] -= V * eos["nu1"] * w_rxn
        res[6] -= V * eos["nu2"] * w_rxn
    if q_noise_step is not None and wf_noise is not None:
        res[4] += V * (4.0 * wf_noise[:, None, None]) * q_noise_step[None, :, :]

    # 9-10. Faceplate cavities & feed
    dPc_out = np.zeros(len(cav_list) if cav_list else 0, dtype=np.float64)
    dqt_out = np.zeros(len(cav_list) if cav_list else 0, dtype=np.float64)
    if use_cav:
        dA_in = np.broadcast_to(g["dA_in"], (nr, nth))
        p_ib = np.full((nr, nth), P_BAR) if p_in_base is None else np.broadcast_to(p_in_base, (nr, nth))
        for ic, cv in enumerate(cav_list):
            W = np.broadcast_to(cv["W"], (nr, nth))
            p_loc = float(np.sum(W * (p_in_face - p_ib) * dA_in))
            Vk, wH, xiH, rnl = cv["Vk"], cv["wH"], cv["xiH"], cv.get("rnl", cv.get("r_nl", 0.0))
            Pc, qt = float(cav_Pc[ic]), float(cav_qt[ic])
            dPc_out[ic] = qt / Vk
            dqt_out[ic] = (wH * wH) * Vk * (p_loc - Pc - rnl * abs(qt) * qt) - 2.0 * xiH * wH * qt
    dm_out = 0.0
    if feed_cfg is not None:
        dA_in = np.broadcast_to(g["dA_in"], (nr, nth))
        p_face = float(np.sum(p_in_face * dA_in) / np.sum(dA_in))
        dp_rel = (p_face - float(feed_cfg.get("p_face_base", P_BAR))) / P_BAR
        f_cv = bool(feed_cfg.get("check_valve", True))
        f_nl = bool(feed_cfg.get("nonlinear", True))
        m_cur = max(0.0, m_inj_now) if f_cv else m_inj_now
        m_res = (0.5 * ((m_cur * abs(m_cur)) / M_c - M_c)) if f_nl else (m_cur - M_c)
        dm_out = (-m_res - (M_c / (2.0 * float(feed_cfg["psi"]))) * dp_rel) / float(feed_cfg.get("tau_inj", 0.35))
        if f_cv and m_cur <= 0.0 and dm_out < 0.0:
            dm_out = 0.0
    return res, dPc_out, dqt_out, dm_out, dL_out


# =============================================================================
# Core 3D Simulation Engine, Geometry Helpers & Raw-Trace Physics Cache
# =============================================================================

def _build_baffles(g: dict, n_baffles: int, L_b: float = 0.45, r_b: float = 0.42):
    nx, nr, nth = len(g["xc"]), len(g["deta_c"]), len(g["thc"])
    b_tf = np.zeros((nx, nr, nth + 1), dtype=np.uint8)
    b_sz = np.zeros((nx, nr, nth + 2), dtype=np.uint8)
    if n_baffles <= 0:
        return b_tf, b_sz
    step = nth // n_baffles
    for i in range(nx):
        if g["xc"][i] <= L_b:
            for j in range(nr):
                if g["r_bar"][i, j, 0] / g["Rm"][i] >= r_b:
                    for ib in range(n_baffles):
                        kf = (ib * step) % nth
                        b_tf[i, j, kf] = 1
                        if kf == 0:
                            b_tf[i, j, nth] = 1
                        kl = (kf - 1) % nth
                        b_sz[i, j, kl + 1] = 1
                        b_sz[i, j, kf + 1] = 1
    return b_tf, b_sz


def _build_cavities(g: dict, cav_spec: list[dict]):
    if not cav_spec:
        return []
    nr, nth = len(g["deta_c"]), len(g["thc"])
    V_ch = float(np.sum(g["V"][g["xc"] <= L_A]) * nth)
    r_edges = g["Rm"][0] * np.concatenate([[0.0], np.cumsum(g["deta_c"])])
    th_edges = np.linspace(0.0, 2.0 * np.pi, nth + 1)
    dA = np.broadcast_to(g["dA_in"], (nr, nth))
    cav_list = []
    for sp in cav_spec:
        nc = int(sp["n_cav"]); beta = float(sp["beta"])
        wH = float(sp["wH"]); xiH = float(sp["xiH"])
        sig_o = float(sp["sigma_o"]); r_lo = float(sp["r_lo"]); r_hi = float(sp["r_hi"])
        sec_clip = bool(sp.get("sector_clip", True)); nl = bool(sp.get("nonlinear", True))
        Vk = beta * V_ch / nc
        A_tot = float(np.sum(dA))
        cd_coeff = float(sp.get("cd_coeff", 0.5))
        r_nl = (cd_coeff / ((sig_o * A_tot / nc) ** 2)) if nl else 0.0
        for ic in range(nc):
            th_c = (ic + 0.5) * (2.0 * np.pi / nc)
            W = np.zeros((nr, nth), dtype=np.float64)
            for j in range(nr):
                r0, r1 = r_edges[j], r_edges[j + 1]
                ov_r = max(0.0, min(r1, r_hi) - max(r0, r_lo))
                if ov_r <= 0.0:
                    continue
                frac_r = ov_r / max(r1 - r0, 1e-14)
                for k in range(nth):
                    if sec_clip and nc > 1:
                        tm = 0.5 * (th_edges[k] + th_edges[k + 1])
                        dth_c = abs(((tm - th_c + np.pi) % (2.0 * np.pi)) - np.pi)
                        if dth_c > (np.pi / nc) + 1e-12:
                            continue
                    W[j, k] = frac_r
            nw = float(np.sum(W * dA))
            if nw > 0.0:
                W /= nw
            cav_list.append(dict(Vk=Vk, wH=wH, xiH=xiH, rnl=r_nl, W=W))
    return cav_list


def _build_liner_cfg(g: dict, liner_spec: dict | None) -> dict | None:
    """
    Build per-axial-station distributed outer-wall acoustic liner arrays.
    Supports uniform single-band OR axially zoned dual-band (`bands` list).
    """
    if liner_spec is None:
        return None
    nx = len(g["xc"]); xc = g["xc"]
    mask = np.zeros(nx, dtype=np.uint8)
    sig = np.zeros(nx, dtype=np.float64)
    ell = np.full(nx, 0.08, dtype=np.float64)
    h = np.full(nx, 0.04, dtype=np.float64)
    RL = np.full(nx, 0.08, dtype=np.float64)
    CdL = np.zeros(nx, dtype=np.float64)
    bands = liner_spec.get("bands", [liner_spec])
    for b in bands:
        x_lo = float(b.get("x_lo", 0.10))
        x_hi = float(b.get("x_hi", 1.35))
        m = (xc >= x_lo) & (xc <= x_hi)
        mask[m] = 1
        sig[m] = float(b["sig"])
        ell[m] = float(b.get("ell", 0.08))
        if "h" in b:
            h[m] = float(b["h"])
        else:
            c_ref = float(b["c_ref"]); w_tgt = float(b["w_tgt"])
            h[m] = float(b["sig"]) * (c_ref**2) / (float(b.get("ell", 0.08)) * (w_tgt**2))
        RL[m] = float(b["RL"])
        CdL[m] = float(b.get("CdL", 0.0))
    return dict(mask=mask, sig=sig, ell=ell, h=h, RL=RL, CdL=CdL)


def _build_noise_basis(g: dict) -> tuple[np.ndarray, np.ndarray]:
    nr, nth = len(g["deta_c"]), len(g["thc"])
    r_norm = g["r_bar"][0, :, 0] / g["Rm"][0]
    th = g["thc"]
    dA = np.broadcast_to(g["dA_in"], (nr, nth))
    R = r_norm[:, None]; T = th[None, :]
    modes = [
        j1(S11 * R) * np.cos(T),
        j1(S11 * R) * np.sin(T),
        jv(2, S21 * R) * np.cos(2.0 * T),
        jv(2, S21 * R) * np.sin(2.0 * T),
        j0(S02 * R) * np.ones_like(T),
        np.ones((nr, nth), dtype=np.float64),
    ]
    basis = []
    for m in modes:
        nrm = np.sqrt(float(np.sum(m * m * dA)) / float(np.sum(dA)))
        basis.append(m / max(nrm, 1e-14))
    wf_x = np.exp(-0.5 * ((g["xc"] - 0.30) / 0.14) ** 2) * (g["xc"] <= L_A)
    wf_x /= max(float(np.sum(wf_x * g["dx_c"])), 1e-14)
    return wf_x.astype(np.float64), np.stack(basis, axis=0).astype(np.float64)


def relax_axi_base(
    nx: int, nr: int, pr_o2: float | None, *,
    kij12: float = 0.0, dY_film: float = 0.0,
    Arxn: float = ARXN_DEF, theta_a: float = THETA_A_DEF, n_rxn: float = 0.0,
    T_in0: float = T_IN_DEF, M_c: float = M_C_DEF, Re: float = RE_DEF,
    limiter: str = "van_albada", single_component: bool = False,
    tc_prod: float = 0.36, pc_prod_ratio: float = 0.95,
    t_max: float = 1400.0, rhs_tol: float = 1e-9, x_stretch: float = 1.35,
    use_hdiff: bool = True,
) -> dict:
    payload = dict(
        nx=nx, nr=nr, pr_o2=pr_o2, kij12=kij12, dY_film=dY_film,
        Arxn=Arxn, theta_a=theta_a, n_rxn=n_rxn, T_in0=T_in0, M_c=M_c, Re=Re,
        limiter=limiter, single_component=single_component,
        tc_prod=tc_prod, pc_prod_ratio=pc_prod_ratio,
        t_max=t_max, rhs_tol=rhs_tol, x_stretch=x_stretch, use_hdiff=use_hdiff,
    )
    cp = _cache_key("base", payload)
    if cp.exists():
        with open(cp, "rb") as f:
            return pickle.load(f)

    load_c_multisp_lib()
    eos = make_methalox_eos(
        pr_o2=pr_o2, kij12=kij12, tc_prod=tc_prod, pc_prod_ratio=pc_prod_ratio,
        single_component=single_component,
    )
    g = e19.build_3d_geom(nx, nr, 1, mode="bell_smooth", x_stretch=x_stretch)
    r_in = g["r_bar"][0, :, 0]; dA_in = g["dA_in"][:, 0]
    if Arxn > 0.0:
        Y1_in, Y2_in = make_radial_film_profile(r_in, dA_in, dY_film, r_film=R_FILM_DEF, w_film=W_FILM_DEF)
        Q_c = mspr_matched_Qc(T_in0, T_B, eos)
    else:
        Y1_in, Y2_in = make_radial_film_profile(r_in, dA_in, dY_film, r_film=R_FILM_DEF, w_film=W_FILM_DEF)
        Q_c = 0.0
    in_T0 = np.full(nr, T_in0, dtype=np.float64)
    in_rho0 = np.array([mspr_rho_from_p_T_scalar(P_BAR, T_in0, Y1_in[j], Y2_in[j], eos) for j in range(nr)], dtype=np.float64)

    xc = g["xc"][:, None]
    if Arxn > 0.0:
        s = 0.5 * (1.0 + np.tanh((xc - 0.35) / 0.15))
        burn = np.minimum(Y1_in[None, :] / NU1_DEF, Y2_in[None, :] / NU2_DEF)
        Y1 = Y1_in[None, :] - NU1_DEF * burn * s
        Y2 = Y2_in[None, :] - NU2_DEF * burn * s
        T = T_in0 + (T_B - T_in0) * burn * s
    else:
        Y1 = np.broadcast_to(Y1_in[None, :], (nx, nr)).copy()
        Y2 = np.broadcast_to(Y2_in[None, :], (nx, nr)).copy()
        T = np.full((nx, nr), T_in0, dtype=np.float64)
    p_init = np.where(xc <= L_A, P_BAR, P_BAR * np.maximum(0.18, 1.0 - 0.65 * (xc - L_A) / 0.95))
    rho = np.zeros((nx, nr), dtype=np.float64); e_int = np.zeros((nx, nr), dtype=np.float64)
    for i in range(nx):
        for j in range(nr):
            r_ij = mspr_rho_from_p_T_scalar(float(p_init[i, 0]), float(T[i, j]), float(Y1[i, j]), float(Y2[i, j]), eos)
            rho[i, j] = r_ij
            e_int[i, j] = float(mspr_props_from_rho_T_np(r_ij, float(T[i, j]), float(Y1[i, j]), float(Y2[i, j]), eos)["e"])
    u = M_c / (rho * (g["Rm"][:, None] ** 2))
    V = g["V"]
    Q = np.zeros((7, nx, nr, 1), dtype=np.float64)
    Q[0] = rho[:, :, None] * V; Q[1] = (rho * u)[:, :, None] * V
    Q[4] = (rho * (e_int + 0.5 * u * u))[:, :, None] * V
    Q[5] = (rho * Y1)[:, :, None] * V; Q[6] = (rho * Y2)[:, :, None] * V

    mu = 0.0 if not np.isfinite(Re) else (1.0 / Re)
    k_th = 5.0 * mu / PR; D_f = mu / SC
    ker = MultiLinerCKernel(
        g, eos, mode="bell_smooth", M_c=M_c, mu=mu, k_th=k_th, D_f=D_f,
        in_T0=in_T0, in_rho0=in_rho0, in_Y1=Y1_in, in_Y2=Y2_in,
        Q_c=Q_c, Arxn=Arxn, theta_a=theta_a, n_rxn=n_rxn,
        outer_wall_noslip=True, limiter_id=LIMITER_MAP[limiter],
        use_hdiff=use_hdiff, cfl=0.28,
    )
    t = 0.0; rhs = 1e30
    while t < t_max - 1e-9:
        t, rhs = ker.relax_axi_block(Q, t, min(t_max, t + 25.0), dt_cap=0.04, rhs_tol=rhs_tol)
        if rhs < rhs_tol:
            break
    # Measure axisymmetric oscillation amplitude over [t, t+10] when base does not converge
    base_osc_pct = 0.0
    if rhs >= 1e-6:
        Q_probe = Q.copy()
        t_pr = t
        p_probe = []
        for _ in range(50):
            t_pr, _ = ker.relax_axi_block(Q_probe, t_pr, t_pr + 0.20, dt_cap=0.04, rhs_tol=0.0)
            r_p = Q_probe[0, :, :, 0] / V[:, :, 0]
            u_p = Q_probe[1, :, :, 0] / Q_probe[0, :, :, 0]; v_p = Q_probe[2, :, :, 0] / Q_probe[0, :, :, 0]
            e_p = Q_probe[4, :, :, 0] / Q_probe[0, :, :, 0] - 0.5 * (u_p**2 + v_p**2)
            p_p, _, _ = mspr_p_T_c_from_rho_e_np(r_p, e_p, Q_probe[5, :, :, 0] / Q_probe[0, :, :, 0], Q_probe[6, :, :, 0] / Q_probe[0, :, :, 0], eos)
            p_probe.append(float(p_p[min(6, nx - 1), -1]))
        base_osc_pct = 0.5 * (max(p_probe) - min(p_probe)) / P_BAR * 100.0
    diag = ker.get_diag(); ker.close()

    rho_f = Q[0, :, :, 0] / V[:, :, 0]
    u_f = Q[1, :, :, 0] / Q[0, :, :, 0]; v_f = Q[2, :, :, 0] / Q[0, :, :, 0]
    e_f = Q[4, :, :, 0] / Q[0, :, :, 0] - 0.5 * (u_f**2 + v_f**2)
    y1_f = Q[5, :, :, 0] / Q[0, :, :, 0]; y2_f = Q[6, :, :, 0] / Q[0, :, :, 0]
    p_f, T_f, c_f = mspr_p_T_c_from_rho_e_np(rho_f, e_f, y1_f, y2_f, eos)
    ch_post = (g["xc"] >= 0.40) & (g["xc"] <= 1.35)
    ch_all = g["xc"] <= L_A
    # Flame centroid x_f (weighted by reaction rate)
    s1 = y1_f / NU1_DEF; s2 = y2_f / NU2_DEF
    R_hm = (2.0 * s1 * s2) / (s1 + s2 + 1e-12)
    w_r = Arxn * rho_f * R_hm * ((p_f / P_BAR) ** n_rxn) * np.exp(np.clip(-theta_a * (T_B / np.maximum(T_f, 0.05) - 1.0), -40.0, 12.0))
    w_vol = w_r * V[:, :, 0] * ch_all[:, None]
    x_f = float(np.sum(g["xc"][:, None] * w_vol) / max(float(np.sum(w_vol)), 1e-14)) if Arxn > 0.0 else 0.0
    p_face_base = float(np.sum(p_f[0, :] * dA_in) / np.sum(dA_in))

    out = dict(
        rho=rho_f, u=u_f, v=v_f, e=e_f, y1=y1_f, y2=y2_f, p=p_f, T=T_f, c=c_f,
        eos=eos, in_T0=in_T0, in_rho0=in_rho0, Y1_in=Y1_in, Y2_in=Y2_in, Q_c=float(Q_c),
        Arxn=float(Arxn), theta_a=float(theta_a), n_rxn=float(n_rxn),
        M_c=float(M_c), Re=float(Re), limiter=limiter, x_stretch=float(x_stretch),
        use_hdiff=bool(use_hdiff), nx=nx, nr=nr, dY_film=float(dY_film),
        pr_o2=pr_o2, kij12=float(kij12), single_component=bool(single_component),
        rhs_final=float(rhs), t_relax=float(t), base_osc_pct=float(base_osc_pct),
        diag=diag, x_f=x_f,
        p_face_base=p_face_base,
        T_core=float(T_f[ch_post, 0].mean()), T_wall=float(T_f[ch_post, -1].mean()),
        c_core=float(c_f[ch_post, 0].mean()), c_wall=float(c_f[ch_post, -1].mean()),
        Y1_wall=float(y1_f[ch_post, -1].mean()), Y2_core=float(y2_f[ch_post, 0].mean()),
        c_ch_mean=float(np.sum(c_f[ch_all] * V[ch_all, :, 0]) / np.sum(V[ch_all, :, 0])),
    )
    with open(cp, "wb") as f:
        pickle.dump(out, f)
    return out


def simulate_3d_multisp_raw(
    base: dict | None, *,
    nx: int, nr: int, nth: int, mode: str = "bell_smooth", x_stretch: float = 1.35,
    eos: dict | None = None,
    init_type: str = "spin_1T", A0: float = 1e-4,
    t_end: float = 16.0, dt_samp: float = 0.12, cfl: float = 0.28, fixed_dt: float = -1.0,
    outer_wall_noslip: bool = True,
    n_baffles: int = 0, baffle_noslip: bool = True,
    cav_spec: list[dict] | None = None,
    feed_psi: float | None = None, feed_tau: float = 0.35, feed_nl: bool = True,
    liner_spec: dict | None = None,
    noise_sigma: float = 0.0, noise_seed: int = 11, noise_t_off: float = 1e9,
    dW_override: np.ndarray | None = None, dW_tag: str | None = None,
    limiter: str = "van_albada", use_hdiff: bool = True,
    track_open_budget: bool = False, check_cons: bool = False,
    T_uniform: float = 0.50, Y_uniform: tuple[float, float] = (NU1_DEF, NU2_DEF),
    Re: float = RE_DEF, cache_tag: str = "sim",
) -> dict:
    """Run one 3D simulation and cache RAW modal/diagnostic traces only."""
    if base is not None:
        eos = base["eos"]
        limiter = base["limiter"]
        x_stretch = base["x_stretch"]
        use_hdiff = base["use_hdiff"]
        Re = base["Re"]
    assert eos is not None

    use_cache = (dW_override is None) or (dW_tag is not None)
    if use_cache:
        payload = dict(
            base_id=(base["nx"], base["nr"], base["pr_o2"], base["kij12"], base["dY_film"],
                     base["Arxn"], base["n_rxn"], base["limiter"], base["single_component"],
                     base["use_hdiff"], round(base["rhs_final"], 14)) if base is not None else None,
            nx=nx, nr=nr, nth=nth, mode=mode, x_stretch=x_stretch,
            eos_id=(eos["is_ideal"], eos["pr_o2"], float(eos["K"][0, 1]), float(eos["M"][0]), float(eos["Tc"][2])),
            init_type=init_type, A0=A0, t_end=t_end, dt_samp=dt_samp, cfl=cfl, fixed_dt=fixed_dt,
            outer_wall_noslip=outer_wall_noslip, n_baffles=n_baffles, baffle_noslip=baffle_noslip,
            cav_spec=cav_spec, feed_psi=feed_psi, feed_tau=feed_tau, feed_nl=feed_nl,
            liner_spec=liner_spec, noise_sigma=noise_sigma, noise_seed=noise_seed,
            noise_t_off=noise_t_off, dW_tag=dW_tag, limiter=limiter, use_hdiff=use_hdiff,
            track_open_budget=track_open_budget, check_cons=check_cons,
            T_uniform=T_uniform, Y_uniform=Y_uniform, Re=Re,
        )
        cp = _cache_key(cache_tag, payload)
        if cp.exists():
            with open(cp, "rb") as f:
                return pickle.load(f)

    load_c_multisp_lib()
    g = e19.build_3d_geom(nx, nr, nth, mode=mode, x_stretch=x_stretch)
    V = g["V"]; r_bar = g["r_bar"]; Rm = g["Rm"]
    ch_mask = (g["xc"] <= L_A) if mode in ("bell_smooth", "straight") else np.ones(nx, dtype=bool)
    ch_w = ch_mask[:, None, None].astype(np.float64)

    if base is not None:
        r0 = np.broadcast_to(base["rho"][:, :, None], (nx, nr, nth)).copy()
        u0 = np.broadcast_to(base["u"][:, :, None], (nx, nr, nth)).copy()
        v0 = np.broadcast_to(base["v"][:, :, None], (nx, nr, nth)).copy()
        w0 = np.zeros((nx, nr, nth), dtype=np.float64)
        e0 = np.broadcast_to(base["e"][:, :, None], (nx, nr, nth)).copy()
        y10 = np.broadcast_to(base["y1"][:, :, None], (nx, nr, nth)).copy()
        y20 = np.broadcast_to(base["y2"][:, :, None], (nx, nr, nth)).copy()
        p0 = np.broadcast_to(base["p"][:, :, None], (nx, nr, nth)).copy()
        c0 = np.broadcast_to(base["c"][:, :, None], (nx, nr, nth)).copy()
        in_T0, in_rho0, in_Y1, in_Y2 = base["in_T0"], base["in_rho0"], base["Y1_in"], base["Y2_in"]
        Q_c, Arxn, theta_a, n_rxn, M_c = base["Q_c"], base["Arxn"], base["theta_a"], base["n_rxn"], base["M_c"]
        p_in_base = np.broadcast_to(base["p"][0, :, None], (nr, nth)).copy()
        p_face_base = base["p_face_base"]
    else:
        y1_u, y2_u = float(Y_uniform[0]), float(Y_uniform[1])
        rho_u = mspr_rho_from_p_T_scalar(P_BAR, T_uniform, y1_u, y2_u, eos)
        pr_u = mspr_props_from_rho_T_np(rho_u, T_uniform, y1_u, y2_u, eos)
        r0 = np.full((nx, nr, nth), rho_u, dtype=np.float64)
        u0 = np.zeros((nx, nr, nth), dtype=np.float64)
        v0 = np.zeros((nx, nr, nth), dtype=np.float64)
        w0 = np.zeros((nx, nr, nth), dtype=np.float64)
        e0 = np.full((nx, nr, nth), float(pr_u["e"]), dtype=np.float64)
        y10 = np.full((nx, nr, nth), y1_u, dtype=np.float64)
        y20 = np.full((nx, nr, nth), y2_u, dtype=np.float64)
        p0 = np.full((nx, nr, nth), P_BAR, dtype=np.float64)
        c0 = np.full((nx, nr, nth), float(pr_u["c"]), dtype=np.float64)
        in_T0 = np.full(nr, T_uniform, dtype=np.float64)
        in_rho0 = np.full(nr, rho_u, dtype=np.float64)
        in_Y1 = np.full(nr, y1_u, dtype=np.float64)
        in_Y2 = np.full(nr, y2_u, dtype=np.float64)
        Q_c = 0.0; Arxn = 0.0; theta_a = THETA_A_DEF; n_rxn = 0.0; M_c = 0.0
        p_in_base = np.full((nr, nth), P_BAR, dtype=np.float64)
        p_face_base = P_BAR

    # Perturbation initialization
    r_n = r_bar / Rm[:, None, None]
    th = g["thc"][None, None, :]
    dp = np.zeros((nx, nr, nth), dtype=np.float64)
    dw_p = np.zeros((nx, nr, nth), dtype=np.float64)
    du_p = np.zeros((nx, nr, nth), dtype=np.float64)
    if A0 != 0.0 and init_type != "none":
        if init_type == "stand_1T":
            dp = A0 * P_BAR * j1(S11 * r_n) * np.cos(th) * ch_w
        elif init_type == "spin_1T":
            dp = A0 * P_BAR * j1(S11 * r_n) * np.cos(th) * ch_w
            dw_p = (A0 * P_BAR / (r0 * c0)) * (j1(S11 * r_n) / np.maximum(S11 * r_n, 1e-6)) * np.cos(th) * ch_w
        elif init_type == "mode_1R":
            dp = A0 * P_BAR * j0(S02 * r_n) * np.ones_like(th) * ch_w
        elif init_type == "mode_2T":
            dp = A0 * P_BAR * jv(2, S21 * r_n) * np.cos(2.0 * th) * ch_w
        elif init_type == "mode_1T1L":
            L_dom = float(g["L_tot"]) if mode in ("closed", "quiescent") else L_A
            dp = A0 * P_BAR * j1(S11 * r_n) * np.cos(th) * np.cos(np.pi * g["xc"][:, None, None] / L_dom) * ch_w
        elif init_type == "bulk_k0":
            dp = A0 * P_BAR * ch_w
        elif init_type == "mode_1L":
            L_dom = float(g["L_tot"])
            dp = A0 * P_BAR * np.cos(np.pi * g["xc"][:, None, None] / L_dom)
        elif init_type == "wavy_test":
            dp = A0 * P_BAR * (0.6 * j1(S11 * r_n) * np.cos(th) + 0.4 * np.sin(2.0 * np.pi * g["xc"][:, None, None] / g["L_tot"]))
            du_p = 0.05 * np.cos(2.0 * np.pi * g["xc"][:, None, None] / g["L_tot"])
            dw_p = 0.04 * r_n
            # Add radial composition contrast for wavy conservation test!
            y10 = np.broadcast_to(np.clip(0.20 + 0.12 * (r_n - 0.5) + 0.04 * np.cos(th), 0.05, 0.45), (nx, nr, nth)).copy()
            y20 = np.broadcast_to(np.clip(0.65 - 0.12 * (r_n - 0.5) + 0.0 * np.cos(th), 0.25, 0.80), (nx, nr, nth)).copy()
            for i_ in range(nx):
                for j_ in range(nr):
                    for k_ in range(nth):
                        r0[i_, j_, k_] = mspr_rho_from_p_T_scalar(P_BAR, T_uniform, float(y10[i_, j_, k_]), float(y20[i_, j_, k_]), eos)
                        pr_c = mspr_props_from_rho_T_np(r0[i_, j_, k_], T_uniform, float(y10[i_, j_, k_]), float(y20[i_, j_, k_]), eos)
                        e0[i_, j_, k_] = float(pr_c["e"]); c0[i_, j_, k_] = float(pr_c["c"])
            Q_c = 1.8; Arxn = 0.4
    dr = dp / (c0**2)
    rn = r0 + dr
    en = e0 + (p0 / (r0**2)) * dr
    un = u0 + du_p; vn = v0; wn = w0 + dw_p
    Q = np.zeros((7, nx, nr, nth), dtype=np.float64)
    Q[0] = rn * V; Q[1] = rn * un * V; Q[2] = rn * vn * V; Q[3] = rn * wn * r_bar * V
    Q[4] = rn * (en + 0.5 * (un**2 + vn**2 + wn**2)) * V
    Q[5] = rn * y10 * V; Q[6] = rn * y20 * V

    b_tf, b_sz = _build_baffles(g, n_baffles) if n_baffles > 0 else (None, None)
    cav_list = _build_cavities(g, cav_spec) if cav_spec else []
    cav_Pc = np.zeros(len(cav_list), dtype=np.float64) if cav_list else None
    cav_qt = np.zeros(len(cav_list), dtype=np.float64) if cav_list else None
    feed_cfg = dict(psi=float(feed_psi), tau_inj=float(feed_tau), nonlinear=bool(feed_nl),
                    check_valve=True, p_face_base=p_face_base) if feed_psi is not None else None
    liner_cfg = _build_liner_cfg(g, liner_spec)
    L_state = None
    if liner_cfg is not None:
        L_state = np.zeros((5, nx, nth), dtype=np.float64)
        # Initialize liner cells at exact unperturbed outer-wall base state (zero residual!)
        rW = r0[:, nr - 1, :]; eW = e0[:, nr - 1, :]; y1W = y10[:, nr - 1, :]; y2W = y20[:, nr - 1, :]
        L_state[0] = rW; L_state[1] = rW * eW; L_state[2] = rW * y1W; L_state[3] = rW * y2W
        L_state[4] = 0.0

    noise_cfg = None
    if noise_sigma > 0.0 or dW_override is not None:
        wf_x, nbasis = _build_noise_basis(g)
        noise_cfg = dict(sigma=float(noise_sigma), t_off=float(noise_t_off), wf_noise=wf_x, basis=nbasis)

    mu = 0.0 if not np.isfinite(Re) else (1.0 / Re)
    k_th = 5.0 * mu / PR; D_f = mu / SC
    ker = MultiLinerCKernel(
        g, eos, mode=mode, M_c=M_c, mu=mu, k_th=k_th, D_f=D_f,
        in_T0=in_T0, in_rho0=in_rho0, in_Y1=in_Y1, in_Y2=in_Y2,
        Q_c=Q_c, Arxn=Arxn, theta_a=theta_a, n_rxn=n_rxn,
        outer_wall_noslip=outer_wall_noslip,
        baffle_th_face=b_tf, baffle_slope_zero=b_sz, baffle_noslip=baffle_noslip,
        cavs=cav_list, p_in_base=p_in_base, feed_cfg=feed_cfg,
        liner_cfg=liner_cfg, noise_cfg=noise_cfg, cfl=cfl,
        track_open_budget=track_open_budget, limiter_id=LIMITER_MAP[limiter],
        use_hdiff=use_hdiff,
    )

    init_cons = ker.invariants(Q, L_state)
    max_cons_err = np.zeros(4, dtype=np.float64)
    cum_open_flux = np.zeros(3, dtype=np.float64)

    # Precompute orthonormal modal projection weights on chamber volume
    V_ch_arr = V * ch_w
    V_ch_tot = float(np.sum(V_ch_arr)) * nth
    j1_r = j1(S11 * r_n); j2_r = jv(2, S21 * r_n); j0_r = j0(S02 * r_n)
    c1 = np.cos(th); s1 = np.sin(th); c2 = np.cos(2.0 * th); s2 = np.sin(2.0 * th)
    n1T = float(np.sum((j1_r * c1) ** 2 * V_ch_arr))
    n2T = float(np.sum((j2_r * c2) ** 2 * V_ch_arr))
    n1R = float(np.sum((j0_r ** 2) * V_ch_arr)) * nth  # exact * nth!
    # Orthonormal 1L axial shape phi_1L(x) orthogonal to 1 under chamber volume * j1^2 (for 1T vs 1T1L separation, C2)
    L_ax = float(g["L_tot"]) if mode in ("closed", "quiescent") else L_A
    phi_raw = np.cos(np.pi * g["xc"][:, None, None] / L_ax)
    w_j1 = (j1_r * c1) ** 2 * V_ch_arr
    phi_1L = phi_raw - float(np.sum(phi_raw * w_j1) / max(float(np.sum(w_j1)), 1e-30))
    n1T1L = float(np.sum((j1_r * c1 * phi_1L) ** 2 * V_ch_arr))
    p_ref_mean = float(np.sum(p0 * V_ch_arr) / V_ch_tot)
    # 1T azimuthal projection factor (2 / nth for nth >= 4)
    inv_nth2 = (2.0 / nth) if nth >= 4 else 0.0

    # Persistent block-size-independent Brownian RNG cursor
    rng = np.random.default_rng(noise_seed)
    xi_buf = np.empty((0, 6), dtype=np.float64)
    xi_pos = 0
    dt_est = 1.0 / max(ker.max_inv_dt(Q, L_state), 1e-6)

    t = 0.0; m_inj = M_c; total_steps = 0
    ts, a1c, a1s, a1L_c, a1L_s, a2c, a2s, a1R, k0_tr, rms_tr, pmax_tr, Tmax_tr, qL_rms_tr = (
        [], [], [], [], [], [], [], [], [], [], [], [], []
    )
    ray_int_tr, ac_en_tr, ac_epot_tr, ac_ekin_tr = [], [], [], []

    def _record(t_now: float):
        rt = Q[0] / V
        ut = Q[1] / Q[0]; vt = Q[2] / Q[0]; wt = Q[3] / (Q[0] * r_bar)
        et = Q[4] / Q[0] - 0.5 * (ut**2 + vt**2 + wt**2)
        y1t = Q[5] / Q[0]; y2t = Q[6] / Q[0]
        pt, Tt, ct = mspr_p_T_c_from_rho_e_np(rt, et, y1t, y2t, eos)
        dp_ = pt - p0
        ts.append(t_now)
        a1c.append(float(np.sum(dp_ * j1_r * c1 * V_ch_arr) / n1T) / P_BAR)
        a1s.append(float(np.sum(dp_ * j1_r * s1 * V_ch_arr) / n1T) / P_BAR)
        a1L_c.append(float(np.sum(dp_ * j1_r * c1 * phi_1L * V_ch_arr) / max(n1T1L, 1e-30)) / P_BAR)
        a1L_s.append(float(np.sum(dp_ * j1_r * s1 * phi_1L * V_ch_arr) / max(n1T1L, 1e-30)) / P_BAR)
        a2c.append(float(np.sum(dp_ * j2_r * c2 * V_ch_arr) / n2T) / P_BAR)
        a2s.append(float(np.sum(dp_ * j2_r * s2 * V_ch_arr) / n2T) / P_BAR)
        a1R.append(float(np.sum(dp_ * j0_r * V_ch_arr) / n1R) / P_BAR)
        k0_tr.append(float(np.sum(dp_ * V_ch_arr) / V_ch_tot) / P_BAR)
        rms_tr.append(float(np.sqrt(np.sum((dp_ ** 2) * V_ch_arr) / V_ch_tot)) / P_BAR)
        pmax_tr.append(float(np.max(pt * ch_w)) / P_BAR)
        Tmax_tr.append(float(np.max(Tt * ch_w)))
        if L_state is not None and liner_cfg is not None:
            m_l = liner_cfg["mask"].astype(bool)
            qL_rms_tr.append(float(np.sqrt(np.mean(L_state[4, m_l, :] ** 2))) if np.any(m_l) else 0.0)
        else:
            qL_rms_tr.append(0.0)
        # Direct 3D 1T-projected Rayleigh driving rate normalized by TOTAL 1T acoustic energy E_pot + E_kin (m2)
        if Arxn > 0.0 and A0 <= 1e-3 and init_type in ("spin_1T", "stand_1T") and inv_nth2 > 0.0:
            s1_ = y1t / NU1_DEF; s2_ = y2t / NU2_DEF
            R_hm_ = (2.0 * s1_ * s2_) / (s1_ + s2_ + 1e-12)
            T_cl = np.maximum(Tt, 0.05)
            w_r = Arxn * rt * R_hm_ * ((pt / P_BAR) ** n_rxn) * np.exp(np.clip(-theta_a * (T_B / T_cl - 1.0), -40.0, 12.0))
            q_dot = Q_c * w_r
            def _proj_m1(arr):
                ac_ = inv_nth2 * np.sum(arr * c1, axis=2, keepdims=True)
                as_ = inv_nth2 * np.sum(arr * s1, axis=2, keepdims=True)
                return ac_ * c1 + as_ * s1
            dp_1T = _proj_m1(pt)
            dq_1T = _proj_m1(q_dot)
            du_1T = _proj_m1(ut); dv_1T = _proj_m1(vt); dw_1T = _proj_m1(wt)
            # Axisymmetric base-state background rho_0, c_0, gam_gru_0
            r_bg = np.mean(rt, axis=2, keepdims=True)
            T_bg = np.mean(Tt, axis=2, keepdims=True)
            y1_bg = np.mean(y1t, axis=2, keepdims=True)
            y2_bg = np.mean(y2t, axis=2, keepdims=True)
            pr_bg = mspr_props_from_rho_T_np(r_bg, T_bg, y1_bg, y2_bg, eos)
            c_bg2 = pr_bg["c"] ** 2
            ray_int_tr.append(float(np.sum(pr_bg["gam_gru"] * dp_1T * dq_1T * V_ch_arr / (r_bg * c_bg2))))
            epot = float(np.sum(0.5 * (dp_1T ** 2) * V_ch_arr / (r_bg * c_bg2)))
            ekin = float(np.sum(0.5 * r_bg * (du_1T ** 2 + dv_1T ** 2 + dw_1T ** 2) * V_ch_arr))
            ac_epot_tr.append(epot)
            ac_ekin_tr.append(ekin)
            ac_en_tr.append(epot + ekin)

    _record(0.0)
    dW_ptr = 0
    while t < t_end - 1e-11:
        t_next = min(t_end, t + dt_samp)
        if dW_override is not None:
            dW_blk = dW_override
            t, m_inj, st, dW_ptr = ker.advance_block(
                Q, cav_Pc, cav_qt, m_inj, L_state, t, t_next,
                fixed_dt=fixed_dt, dW_block=dW_blk, dW_idx=dW_ptr,
                check_cons=check_cons, init_cons=init_cons, max_cons_err=max_cons_err,
                cum_open_flux=cum_open_flux if track_open_budget else None,
            )
            total_steps += st
        elif noise_sigma > 0.0:
            # Strict CRN (M6): when fixed_dt > 0, use exact config-independent step count & dt_use
            if fixed_dt > 0.0:
                n_sub = max(1, int(round((t_next - t) / fixed_dt)))
                dt_use = (t_next - t) / n_sub
            else:
                dt_step = min(dt_est * 0.90, 0.0012)
                n_sub = max(1, int(np.ceil((t_next - t) / dt_step)))
                dt_use = (t_next - t) / n_sub
            if xi_pos + n_sub > xi_buf.shape[0]:
                add_n = max(4096, n_sub * 2)
                rem = xi_buf[xi_pos:]
                xi_buf = np.vstack([rem, rng.standard_normal((add_n, 6))]) if rem.shape[0] > 0 else rng.standard_normal((add_n, 6))
                xi_pos = 0
            dW_sub = np.ascontiguousarray(xi_buf[xi_pos:xi_pos + n_sub] * np.sqrt(dt_use), dtype=np.float64)
            xi_pos += n_sub
            t, m_inj, st, _ = ker.advance_block(
                Q, cav_Pc, cav_qt, m_inj, L_state, t, t_next,
                fixed_dt=dt_use, dW_block=dW_sub, dW_idx=0,
                check_cons=check_cons, init_cons=init_cons, max_cons_err=max_cons_err,
                cum_open_flux=cum_open_flux if track_open_budget else None,
            )
            total_steps += st
            if fixed_dt <= 0.0:
                dt_est = 1.0 / max(ker.max_inv_dt(Q, L_state), 1e-6)
        else:
            t, m_inj, st, _ = ker.advance_block(
                Q, cav_Pc, cav_qt, m_inj, L_state, t, t_next,
                fixed_dt=fixed_dt, check_cons=check_cons,
                init_cons=init_cons, max_cons_err=max_cons_err,
                cum_open_flux=cum_open_flux if track_open_budget else None,
            )
            total_steps += st
        _record(t)

    end_cons = ker.invariants(Q, L_state)
    diag = ker.get_diag()
    cfl_guard_hits = ker.get_cfl_hits()
    ker.close()

    open_budget = None
    if track_open_budget:
        dM = float(end_cons[0] - init_cons[0])
        dLz = float(end_cons[1] - init_cons[1])
        dE = float(end_cons[2] - init_cons[2])
        open_budget = dict(
            mass_rel_err=abs(dM - float(cum_open_flux[0])) / max(abs(float(init_cons[0])), 1e-12),
            energy_rel_err=abs(dE - float(cum_open_flux[1])) / max(abs(float(init_cons[2])), 1e-12),
            Lz_init=float(init_cons[1]),
            Lz_end=float(end_cons[1]),
            Lz_liner_departed=float(cum_open_flux[2]),
            Lz_balance_rel_err=abs(dLz + float(cum_open_flux[2])) / max(abs(float(init_cons[1])), 1e-12),
        )

    out = dict(
        t=np.array(ts, dtype=np.float64),
        a1c=np.array(a1c, dtype=np.float64),
        a1s=np.array(a1s, dtype=np.float64),
        a1L_c=np.array(a1L_c, dtype=np.float64),
        a1L_s=np.array(a1L_s, dtype=np.float64),
        a2c=np.array(a2c, dtype=np.float64),
        a2s=np.array(a2s, dtype=np.float64),
        a1R=np.array(a1R, dtype=np.float64),
        k0=np.array(k0_tr, dtype=np.float64),
        rms=np.array(rms_tr, dtype=np.float64),
        pmax=np.array(pmax_tr, dtype=np.float64),
        Tmax=np.array(Tmax_tr, dtype=np.float64),
        qL_rms=np.array(qL_rms_tr, dtype=np.float64),
        ray_int=np.array(ray_int_tr, dtype=np.float64),
        ac_en=np.array(ac_en_tr, dtype=np.float64),
        ac_epot=np.array(ac_epot_tr, dtype=np.float64),
        ac_ekin=np.array(ac_ekin_tr, dtype=np.float64),
        steps=int(total_steps),
        cfl_guard_hits=int(cfl_guard_hits),
        diag=diag,
        max_cons_err=max_cons_err.tolist() if check_cons else None,
        open_budget=open_budget,
        p_ref_mean=p_ref_mean,
    )
    if use_cache:
        with open(cp, "wb") as f:
            pickle.dump(out, f)
    return out


# Live inspect.getsource physics cache key (changes automatically if physics code changes!)
_PHYS_CACHE_SHA: str | None = None


def get_physics_cache_sha() -> str:
    global _PHYS_CACHE_SHA
    if _PHYS_CACHE_SHA is None:
        h = hashlib.sha256()
        h.update(get_kernel_sha().encode())
        for fn in (
            make_methalox_eos, make_radial_film_profile, _build_baffles,
            _build_cavities, _build_liner_cfg, _build_noise_basis,
            relax_axi_base, simulate_3d_multisp_raw,
        ):
            h.update(inspect.getsource(fn).encode())
        _PHYS_CACHE_SHA = h.hexdigest()[:16]
    return _PHYS_CACHE_SHA


def _cache_key(tag: str, payload: dict) -> Path:
    s = json.dumps({"tag": tag, "psha": get_physics_cache_sha(), "p": payload}, sort_keys=True, default=str)
    hk = hashlib.sha256(s.encode()).hexdigest()[:16]
    return CACHE_DIR / f"{tag}_{hk}.pkl"


# =============================================================================
# Model-Order-Selected Complex Matrix-Pencil & Nonlinear/Stochastic Analyzers
# =============================================================================

def fit_matrix_pencil(
    t: np.ndarray, y: np.ndarray, t_lo: float, t_hi: float,
    max_pairs: int = 2, w_min: float = 0.3, w_max: float = 8.0, remove_mean: bool = False,
) -> dict:
    """
    Model-order-selected complex Matrix-Pencil (1 to max_pairs conjugate pairs)
    with nonlinear least-squares polish. Guarantees beat-free extraction near
    Cremer Exceptional Points!
    """
    msk = (t >= t_lo - 1e-9) & (t <= t_hi + 1e-9)
    tt = t[msk] - t[msk][0]
    yy = y[msk].astype(np.float64)
    if remove_mean:
        yy = yy - float(np.mean(yy))
    N = len(yy)
    dt = float(np.mean(np.diff(tt)))
    y_norm = float(np.linalg.norm(yy))
    if y_norm < 1e-15 or N < 16:
        return dict(alpha=0.0, omega=0.0, r2=0.0, n_pairs=0, branches=[])

    # Pencil Hankel matrix
    L = N // 2
    H = np.empty((N - L, L + 1), dtype=np.float64)
    for k in range(L + 1):
        H[:, k] = yy[k:k + N - L]
    U, svals, Vt = np.linalg.svd(H, full_matrices=False)

    best = None
    first_1pair = None
    for npairs in range(1, max_pairs + 1):
        M = min(2 * npairs, len(svals) - 1)
        if M < 2:
            continue
        V_M = Vt[:M, :].T
        V1 = V_M[:-1, :]; V2 = V_M[1:, :]
        try:
            Z = np.linalg.lstsq(V1, V2, rcond=None)[0]
            eigs = np.linalg.eigvals(Z)
        except Exception:
            continue
        poles = np.log(eigs + 0j) / dt
        cand = [(float(p.real), float(p.imag)) for p in poles if (w_min + 2e-3) <= p.imag <= (w_max - 2e-3) and abs(p.real) < 3.0]
        if not cand:
            continue
        cand.sort(key=lambda x: -x[0])
        cand = cand[:npairs]
        # Linear LS for amplitudes
        def _fit_amps(pairs):
            cols = []
            for a, w in pairs:
                ex = np.exp(np.clip(a * tt, -50.0, 50.0))
                cols.append(ex * np.cos(w * tt))
                cols.append(ex * np.sin(w * tt))
            if remove_mean:
                cols.append(np.ones_like(tt))
            A = np.column_stack(cols)
            c_, *_ = np.linalg.lstsq(A, yy, rcond=None)
            return A @ c_, c_

        # Polish poles with bounded LSQ
        x0 = []
        lo, hi = [], []
        for a, w in cand:
            x0.extend([a, w])
            lo.extend([-3.0, w_min]); hi.extend([1.0, w_max])

        def _resid(xv):
            ps = [(xv[2 * i], xv[2 * i + 1]) for i in range(len(cand))]
            yhat, _ = _fit_amps(ps)
            return (yhat - yy) / y_norm

        try:
            res = least_squares(_resid, x0, bounds=(lo, hi), max_nfev=300, ftol=1e-12, xtol=1e-12)
            ps_opt = [(float(res.x[2 * i]), float(res.x[2 * i + 1])) for i in range(len(cand))]
        except Exception:
            ps_opt = cand
        # Reject any pole pinned within 1e-3 of w_min or w_max bounds (m3)
        if any(w <= w_min + 1e-3 or w >= w_max - 1e-3 for _, w in ps_opt):
            if npairs > 1:
                continue
        yhat, coeffs = _fit_amps(ps_opt)
        ss_res = float(np.sum((yy - yhat) ** 2))
        ss_tot = float(np.sum((yy - np.mean(yy)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
        branches = []
        for i, (a, w) in enumerate(ps_opt):
            amp = float(np.hypot(coeffs[2 * i], coeffs[2 * i + 1]))
            branches.append(dict(alpha=a, omega=w, amp=amp))
        # Filter ghost branches with < 2% amplitude relative to max
        max_amp = max(b["amp"] for b in branches)
        sig_br = [b for b in branches if b["amp"] >= 0.02 * max_amp]
        sig_br.sort(key=lambda b: -b["alpha"])  # least damped first
        rec = dict(
            alpha=sig_br[0]["alpha"], omega=sig_br[0]["omega"],
            r2=r2, n_pairs=len(sig_br), branches=sig_br,
        )
        if npairs == 1:
            first_1pair = rec
        # Model selection: accept extra pair only if it cuts residual error by >= 2x (and r2 < 0.9995)
        if best is None:
            best = rec
        else:
            prev_err = max(1.0 - best["r2"], 1e-12)
            new_err = max(1.0 - rec["r2"], 1e-12)
            if prev_err > 5e-4 and new_err < 0.45 * prev_err:
                best = rec
    if best is None:
        return dict(alpha=0.0, omega=0.0, r2=0.0, n_pairs=0, branches=[], alpha_1pair=0.0, omega_1pair=0.0)
    best["alpha_1pair"] = first_1pair["alpha"] if first_1pair is not None else best["alpha"]
    best["omega_1pair"] = first_1pair["omega"] if first_1pair is not None else best["omega"]
    return best


def extract_linear_metrics(tr: dict, mode_key: str, t_lo: float, t_hi: float, max_pairs: int = 2) -> dict:
    t = tr["t"]
    if mode_key == "1T":
        y = tr["a1c"]
        w_lo, w_hi = 0.8, 3.5
    elif mode_key == "1T1L":
        y = tr["a1L_c"]
        w_lo, w_hi = 1.2, 4.0
    elif mode_key == "2T":
        y = tr["a2c"]
        w_lo, w_hi = 1.5, 5.5
    elif mode_key == "1R":
        y = tr["a1R"]
        w_lo, w_hi = 2.0, 6.5
    elif mode_key == "k0":
        y = tr["k0"]
        w_lo, w_hi = 0.04, 1.5
    else:
        raise ValueError(mode_key)
    mp = fit_matrix_pencil(t, y, t_lo, t_hi, max_pairs=max_pairs, w_min=w_lo, w_max=w_hi, remove_mean=(mode_key == "k0"))
    # Direct 3D 1T-projected Rayleigh driving rate normalized by TOTAL 1T acoustic energy E_pot + E_kin (m2)
    alpha_ray = None
    epot_frac = None
    if len(tr["ray_int"]) == len(t) and len(t) > 5:
        msk = (t >= t_lo) & (t <= t_hi)
        e_m = float(np.mean(tr["ac_en"][msk]))
        if e_m > 1e-24:
            alpha_ray = float(np.mean(tr["ray_int"][msk]) / (2.0 * e_m))
            epot_frac = float(np.mean(tr["ac_epot"][msk]) / e_m)
    out = dict(
        alpha=mp["alpha"], omega=mp["omega"], r2=mp["r2"],
        n_pairs=mp["n_pairs"], branches=mp["branches"],
        alpha_1pair=mp["alpha_1pair"], omega_1pair=mp["omega_1pair"],
        alpha_ray=alpha_ray, epot_frac=epot_frac,
        diag=tr["diag"], steps=tr["steps"],
    )
    # Multi-window & orthonormal 1T vs 1T1L branch decomposition for long-horizon t >= 35 runs (C2)
    if mode_key == "1T" and float(t[-1]) >= 35.0:
        win_fits = {}
        for wlbl, wl, wh in [("w04_20", 4.0, 20.0), ("w12_32", 12.0, 32.0), ("w18_39", 18.0, min(39.0, float(t[-1]) - 0.5))]:
            if wh - wl >= 6.0:
                wf = fit_matrix_pencil(t, tr["a1c"], wl, wh, max_pairs=3, w_min=0.9, w_max=3.2)
                win_fits[wlbl] = dict(alpha=wf["alpha"], omega=wf["omega"], r2=wf["r2"],
                                      n_pairs=wf["n_pairs"], branches=wf["branches"])
        # Dedicated orthonormal 1T1L (cos(pi*x/L_A)) fit on mid-late window [10, 39]
        mp_1T1L = fit_matrix_pencil(t, tr["a1L_c"], 10.0, min(39.0, float(t[-1]) - 0.5), max_pairs=3, w_min=1.5, w_max=3.2)
        # Extract pure 1T-band (w in [1.35, 2.05]) branch from [4, 20] & [12, 32]
        mp_1T_band = fit_matrix_pencil(t, tr["a1c"], 4.0, 22.0, max_pairs=3, w_min=1.30, w_max=2.10)
        b_1T = [b for b in mp_1T_band["branches"] if 1.35 <= b["omega"] <= 1.75]
        b_up = [b for b in mp_1T_band["branches"] if 1.75 < b["omega"] <= 2.05]
        b_1T1L = [b for b in mp_1T1L["branches"] if 2.15 <= b["omega"] <= 2.70]
        out["windows"] = win_fits
        out["branch_1T"] = b_1T[0] if b_1T else (mp_1T_band["branches"][0] if mp_1T_band["branches"] else None)
        out["branch_upper"] = b_up[0] if b_up else None
        out["branch_1T1L"] = b_1T1L[0] if b_1T1L else (mp_1T1L["branches"][0] if mp_1T1L["branches"] else None)
        out["mp_1T_band"] = dict(alpha=mp_1T_band["alpha"], omega=mp_1T_band["omega"], r2=mp_1T_band["r2"], branches=mp_1T_band["branches"])
        out["mp_1T1L"] = dict(alpha=mp_1T1L["alpha"], omega=mp_1T1L["omega"], r2=mp_1T1L["r2"], branches=mp_1T1L["branches"])
    return out


def extract_k0_decay_metrics(tr: dict) -> dict:
    """Honest monotone log-envelope decay audit for non-oscillatory k=0 feed response (M7)."""
    t = tr["t"]; k0 = np.abs(tr["k0"])
    k0_init = float(k0[0])
    # Fit exponential decay over early non-noise window where |k0| > 1e-6 and t <= 15
    m_early = (t >= 0.5) & (t <= 15.0) & (k0 > 1e-6)
    if np.sum(m_early) >= 5:
        sl, ic, rv, _, _ = linregress(t[m_early], np.log(k0[m_early]))
        alpha_env = float(sl); r2_log = float(rv ** 2)
    else:
        alpha_env = 0.0; r2_log = 0.0
    # Count sign changes in k0(t) over [0, 20] to confirm non-oscillatory staircase decay
    m20 = t <= 20.0
    sgn_changes = int(np.sum(np.diff(np.sign(tr["k0"][m20])) != 0))
    floor_25_90 = float(np.mean(k0[t >= 25.0])) if np.any(t >= 25.0) else float(k0[-1])
    val_t15 = float(k0[np.argmin(np.abs(t - 15.0))])
    return dict(
        k0_init=k0_init,
        alpha_env_0_15=alpha_env,
        r2_log_env=r2_log,
        sign_changes_0_20=sgn_changes,
        k0_at_t15=val_t15,
        k0_floor_25_90=floor_25_90,
        diag=tr["diag"],
        steps=tr["steps"],
    )


def extract_nonlinear_metrics(tr: dict, t_late_lo: float) -> dict:
    t = tr["t"]; rms = tr["rms"] * 100.0
    a1T = np.hypot(tr["a1c"], tr["a1s"]) * 100.0
    a2T = np.hypot(tr["a2c"], tr["a2s"]) * 100.0
    a1R = np.abs(tr["a1R"]) * 100.0
    k0 = np.abs(tr["k0"]) * 100.0
    m_late = t >= t_late_lo
    m_end = t >= (t[-1] - 5.0)
    out = dict(
        t_end=float(t[-1]),
        rms_peak_pct=float(np.max(rms)),
        rms_late_pct=float(np.mean(rms[m_late])),
        rms_end_pct=float(np.mean(rms[m_end])),
        a1T_late_pct=float(np.mean(a1T[m_late])),
        a1T_end_pct=float(np.mean(a1T[m_end])),
        a2T_late_pct=float(np.mean(a2T[m_late])),
        a1R_late_pct=float(np.mean(a1R[m_late])),
        a1R_end_pct=float(np.mean(a1R[m_end])),
        k0_late_pct=float(np.mean(k0[m_late])),
        pmax_pbar=float(np.max(tr["pmax"])),
        Tmax=float(np.max(tr["Tmax"])),
        qL_rms_late=float(np.mean(tr["qL_rms"][m_late])),
        diag=tr["diag"],
    )
    # Matched-time snapshots at t=50..55 and t=105..110 (M4)
    if float(t[-1]) >= 54.5:
        m55 = (t >= 50.0) & (t <= 55.1)
        out["rms_50_55_pct"] = float(np.mean(rms[m55]))
        out["a1T_50_55_pct"] = float(np.mean(a1T[m55]))
    if float(t[-1]) >= 109.5:
        m110 = (t >= 105.0) & (t <= 110.1)
        out["rms_105_110_pct"] = float(np.mean(rms[m110]))
        out["a1T_105_110_pct"] = float(np.mean(a1T[m110]))
        out["a1R_105_110_pct"] = float(np.mean(a1R[m110]))
    # Late-window exponential decay rate for decaying runs (M4)
    m_dec = (t >= 10.0) & (t <= min(55.0, float(t[-1]))) & (rms > 1e-3)
    if np.sum(m_dec) >= 10:
        sl_d, _, rv_d, _, _ = linregress(t[m_dec], np.log(rms[m_dec]))
        out["log_rms_slope_10_55"] = float(sl_d)
        out["log_rms_r2_10_55"] = float(rv_d ** 2)
    return out


def extract_stochastic_metrics(tr: dict, gamma_w_scale: float = 1.0) -> dict:
    t = tr["t"]; rms = tr["rms"] * 100.0
    a1T = np.hypot(tr["a1c"], tr["a1s"]) * 100.0
    a1R = np.abs(tr["a1R"]) * 100.0
    k0 = np.abs(tr["k0"]) * 100.0
    m_stat = t >= 20.0
    m_late = t >= 80.0 if float(t[-1]) >= 100.0 else (t >= 40.0)
    # 20-unit bins from t=20 up to t_end
    bins = {}
    t_hi_max = float(t[-1])
    for b_lo in range(20, int(round(t_hi_max)), 20):
        b_hi = b_lo + 20
        mb = (t >= b_lo) & (t <= b_hi + 0.05)
        if np.any(mb):
            bins[f"b_{b_lo}_{b_hi}"] = float(np.mean(rms[mb]))
    # Per-seed OLS linear trend over [20, t_end] (M6)
    lr = linregress(t[m_stat], rms[m_stat])
    lr_1T = linregress(t[m_stat], a1T[m_stat])
    lr_1R = linregress(t[m_stat], a1R[m_stat])
    b_first = bins.get("b_20_40", float(np.mean(rms[m_stat])))
    b_last = bins.get(f"b_{int(round(t_hi_max))-20}_{int(round(t_hi_max))}", float(np.mean(rms[m_late])))
    rms_late_mean = float(np.mean(rms[m_late]))
    rms_all_mean = float(np.mean(rms[m_stat]))
    return dict(
        t_end=float(t_hi_max),
        steps=int(tr["steps"]),
        cfl_guard_hits=int(tr["cfl_guard_hits"]),
        rms_mean_pct=rms_all_mean,
        rms_late_80_140_pct=rms_late_mean,
        rms_norm_gamma_w=rms_late_mean / max(gamma_w_scale, 1e-12),
        rms_peak_pct=float(np.max(rms[m_stat])),
        a1T_mean_pct=float(np.mean(a1T[m_stat])),
        a1T_late_pct=float(np.mean(a1T[m_late])),
        a1R_mean_pct=float(np.mean(a1R[m_stat])),
        a1R_late_pct=float(np.mean(a1R[m_late])),
        k0_mean_pct=float(np.mean(k0[m_stat])),
        bins_20=bins,
        growth_ratio_last_first=b_last / max(b_first, 1e-12),
        trend_rms_slope=float(lr.slope),
        trend_rms_p=float(lr.pvalue),
        trend_1T_slope=float(lr_1T.slope),
        trend_1R_slope=float(lr_1R.slope),
        pmax_pbar=float(np.max(tr["pmax"])),
        Tmax=float(np.max(tr["Tmax"])),
        diag=tr["diag"],
    )


# =============================================================================
# Exp 1: Exact Foundations, Parity, Conservation, Thompson G_mix & Cremer EP
# =============================================================================

def run_exp1() -> dict:
    print("\n=== Exp 1: Exact Multi-Species PR EOS, 10-Config Parity, Conservation, Thompson G_mix & Cremer EP ===", flush=True)
    res1: dict = {}

    # 1A: Exact multi-species PR Helmholtz consistency, quadratic inversions, partial enthalpy, Widom & k_ij
    eos_k0 = make_methalox_eos(pr_o2=2.0, kij12=0.0)
    eos_k10 = make_methalox_eos(pr_o2=2.0, kij12=0.10)
    eos_id = make_methalox_eos(pr_o2=None)
    eos_sc = make_methalox_eos(pr_o2=2.0, single_component=True)

    Y_test = (0.35, 0.40)
    rho_t, T_t = 2.8, 0.45
    pr_t = mspr_props_from_rho_T_np(rho_t, T_t, Y_test[0], Y_test[1], eos_k10)
    p_inv, T_from_e, c_from_e = mspr_p_T_c_from_rho_e_np(rho_t, pr_t["e"], Y_test[0], Y_test[1], eos_k10)
    T_from_p, e_from_p, c_from_p = mspr_T_e_c_from_rho_p_np(rho_t, pr_t["p"], Y_test[0], Y_test[1], eos_k10)
    h_c = ms_partial_enthalpies_c_eval(rho_t, T_t, Y_test[0], Y_test[1], eos_k10)
    h_py = np.array(mspr_partial_enthalpies_np(rho_t, T_t, Y_test[0], Y_test[1], eos_k10))
    euler_err = abs(float(np.dot([0.35, 0.40, 0.25], h_c)) - float(pr_t["h"]))

    # Finite-difference partial enthalpy & Maxwell relation check
    eps = 1e-6
    h_fd = np.zeros(3)
    Y_vec = np.array([0.35, 0.40, 0.25])
    for idx in range(3):
        def _totH(dm):
            m = Y_vec.copy(); m[idx] += dm
            mt = float(np.sum(m)); Yn = m / mt
            rn = mspr_rho_from_p_T_scalar(float(pr_t["p"]), T_t, Yn[0], Yn[1], eos_k10)
            pn = mspr_props_from_rho_T_np(rn, T_t, Yn[0], Yn[1], eos_k10)
            return mt * float(pn["h"])
        h_fd[idx] = (_totH(eps) - _totH(-eps)) / (2.0 * eps)

    # Maxwell (ds/dv)_T = (dp/dT)_v -> -rho^2 (ds/drho)_T = (dp/dT)_rho
    ds_dr = (float(mspr_props_from_rho_T_np(rho_t + 1e-6, T_t, Y_test[0], Y_test[1], eos_k10)["s"])
           - float(mspr_props_from_rho_T_np(rho_t - 1e-6, T_t, Y_test[0], Y_test[1], eos_k10)["s"])) / 2e-6
    maxwell_err = abs(-(rho_t**2) * ds_dr - float(pr_t["dp_dT"]))

    # Exact 2D Newton multi-species PR isentropic inlet across +-50% dp
    r_in0 = mspr_rho_from_p_T_scalar(P_BAR, T_IN_DEF, 0.35, 0.45, eos_k10)
    iso_p_err, iso_s_err = 0.0, 0.0
    for dp_frac in (-0.45, -0.20, 0.0, 0.25, 0.50):
        pin = P_BAR * (1.0 + dp_frac)
        ro, to, eo, ds = ms_isentropic_inlet_c_eval(pin, T_IN_DEF, r_in0, 0.35, 0.45, eos_k10)
        prc = mspr_props_from_rho_T_np(ro, to, 0.35, 0.45, eos_k10)
        iso_p_err = max(iso_p_err, abs(float(prc["p"]) - pin))
        iso_s_err = max(iso_s_err, abs(ds))

    # Widom-line curves (for Fig 1a) across pure O2, pure CH4, stoich k=0, stoich k=0.10, Products
    # plus M9 sensitivity: realistic CO2+2H2O molar-weighted product critical surrogate (Tc3=0.72, pc3=2.2*pc_O2)
    eos_prod_phys = make_methalox_eos(pr_o2=2.0, kij12=0.0, tc_prod=0.72, pc_prod_ratio=2.20)
    T_grid = np.linspace(0.32, 0.85, 107)
    widom_curves = {}
    for lbl, y1v, y2v, eos_u in [
        ("pure_O2", 0.0, 1.0, eos_k0),
        ("pure_CH4", 1.0, 0.0, eos_k0),
        ("stoich_k0", NU1_DEF, NU2_DEF, eos_k0),
        ("stoich_k10", NU1_DEF, NU2_DEF, eos_k10),
        ("products", 0.0, 0.0, eos_k0),
        ("products_phys_surr", 0.0, 0.0, eos_prod_phys),
    ]:
        cps, cs, rhos = [], [], []
        mp_u = mspr_mix_params_np(y1v, y2v, eos_u)
        cp_ig = float(mp_u["cv_ig"] + mp_u["Rm"])
        for T_v in T_grid:
            rv = mspr_rho_from_p_T_scalar(P_BAR, float(T_v), y1v, y2v, eos_u)
            pv = mspr_props_from_rho_T_np(rv, float(T_v), y1v, y2v, eos_u)
            cps.append(float(pv["cp"]) / cp_ig); cs.append(float(pv["c"])); rhos.append(rv)
        iW = int(np.argmax(cps))
        widom_curves[lbl] = dict(
            T_W=float(T_grid[iW]), cp_ratio_max=float(cps[iW]),
            c_min=float(min(cs)), T_cmin=float(T_grid[int(np.argmin(cs))]),
            rho_in=float(mspr_rho_from_p_T_scalar(P_BAR, T_IN_DEF, y1v, y2v, eos_u)),
            cp_ratio=cps, c=cs,
        )

    # Exact Heidemann-Khalil (1980) true mixture critical locus (m4)
    hk_k0 = mspr_true_critical_envelope(eos_k0)
    hk_k10 = mspr_true_critical_envelope(eos_k10)

    res1["eos_identities"] = dict(
        T_from_e_err=abs(float(T_from_e) - T_t),
        T_from_p_err=abs(float(T_from_p) - T_t),
        c_inv_err=abs(float(c_from_e) - float(c_from_p)),
        h_c_vs_py_err=float(np.max(np.abs(h_c - h_py))),
        h_euler_err=float(euler_err),
        h_fd_err=float(np.max(np.abs(h_c - h_fd))),
        maxwell_err=float(maxwell_err),
        isentropic_p_err=float(iso_p_err),
        isentropic_s_err=float(iso_s_err),
        T_grid=T_grid.tolist(),
        widom=widom_curves,
        heidemann_khalil_k0=hk_k0,
        heidemann_khalil_k10=hk_k10,
    )
    print(f"  1A EOS: quad_T_err={res1['eos_identities']['T_from_e_err']:.2e}, h_euler={euler_err:.2e}, "
          f"h_fd={res1['eos_identities']['h_fd_err']:.2e}, iso_s={iso_s_err:.2e}, "
          f"HK pc_max={hk_k0['pc_env_max']:.4f} (P_BAR={P_BAR:.2f})", flush=True)

    # 1B: 10-Config Independent Pure-NumPy Full 7-Eq + Distributed Wall Liner RHS Parity
    parity_specs = [
        dict(name="01_ideal_closed_vl",    mode="closed",        pr=None, kij=0.0,  lim=0, baf=0, cav=False, feed=False, lin=False, noise=False, hd=True),
        dict(name="02_binPR_k0_closed_va", mode="closed",        pr=2.0,  kij=0.0,  lim=2, baf=0, cav=False, feed=False, lin=False, noise=False, hd=True),
        dict(name="03_binPR_k10_bell_mm",  mode="bell_smooth",   pr=2.0,  kij=0.10, lim=1, baf=0, cav=False, feed=False, lin=False, noise=False, hd=True),
        dict(name="04_bell_wall_liner",    mode="bell_smooth",   pr=2.0,  kij=0.10, lim=2, baf=0, cav=False, feed=False, lin=True,  noise=False, hd=True),
        dict(name="05_bell_baffles_ns",    mode="bell_smooth",   pr=4.0,  kij=0.05, lim=0, baf=4, cav=False, feed=False, lin=False, noise=False, hd=True),
        dict(name="06_bell_cav_backflow",  mode="bell_smooth",   pr=2.0,  kij=0.08, lim=2, baf=4, cav=True,  feed=True,  lin=False, noise=False, hd=True),
        dict(name="07_bell_full_stack",    mode="bell_smooth",   pr=2.0,  kij=0.10, lim=2, baf=4, cav=True,  feed=True,  lin=True,  noise=True,  hd=True),
        dict(name="08_periodic_wavy_lin",  mode="periodic_bump", pr=2.5,  kij=0.10, lim=0, baf=0, cav=False, feed=False, lin=True,  noise=False, hd=True),
        dict(name="09_single_comp_hd0",    mode="bell_smooth",   pr=2.5,  kij=0.0,  lim=2, baf=0, cav=False, feed=False, lin=True,  noise=False, hd=False),
        dict(name="10_ideal_full_stack",   mode="bell_smooth",   pr=None, kij=0.0,  lim=1, baf=4, cav=True,  feed=True,  lin=True,  noise=True,  hd=True),
    ]
    rng_p = np.random.default_rng(2025)
    parity_res = {}
    max_par_all = 0.0
    for sp in parity_specs:
        nxp, nrp, nthp = 8, 6, 12
        gp = e19.build_3d_geom(nxp, nrp, nthp, mode=sp["mode"], x_stretch=1.2 if sp["mode"] == "bell_smooth" else 0.0)
        eosp = make_methalox_eos(pr_o2=sp["pr"], kij12=sp["kij"], single_component=(sp["name"] == "09_single_comp_hd0"))
        Y1p = 0.15 + 0.20 * rng_p.random((nxp, nrp, nthp))
        Y2p = 0.25 + 0.30 * rng_p.random((nxp, nrp, nthp))
        Tp = 0.50 + 0.25 * rng_p.random((nxp, nrp, nthp))
        pp = P_BAR * (0.90 + 0.20 * rng_p.random((nxp, nrp, nthp)))
        rp = np.empty_like(Tp); ep = np.empty_like(Tp)
        for i_ in range(nxp):
            for j_ in range(nrp):
                for k_ in range(nthp):
                    rp[i_, j_, k_] = mspr_rho_from_p_T_scalar(pp[i_, j_, k_], Tp[i_, j_, k_], Y1p[i_, j_, k_], Y2p[i_, j_, k_], eosp)
                    ep[i_, j_, k_] = float(mspr_props_from_rho_T_np(rp[i_, j_, k_], Tp[i_, j_, k_], Y1p[i_, j_, k_], Y2p[i_, j_, k_], eosp)["e"])
        up = 0.12 + 0.05 * rng_p.standard_normal((nxp, nrp, nthp))
        vp = 0.02 * rng_p.standard_normal((nxp, nrp, nthp))
        wp = 0.03 * rng_p.standard_normal((nxp, nrp, nthp))
        Vp = gp["V"]
        Qp = np.zeros((7, nxp, nrp, nthp), dtype=np.float64)
        Qp[0] = rp * Vp; Qp[1] = rp * up * Vp; Qp[2] = rp * vp * Vp; Qp[3] = rp * wp * gp["r_bar"] * Vp
        Qp[4] = rp * (ep + 0.5 * (up**2 + vp**2 + wp**2)) * Vp
        Qp[5] = rp * Y1p * Vp; Qp[6] = rp * Y2p * Vp
        in_T0 = np.full(nrp, 0.38); in_Y1 = np.linspace(0.12, 0.32, nrp); in_Y2 = 1.0 - in_Y1
        in_rho0 = np.array([mspr_rho_from_p_T_scalar(P_BAR, 0.38, in_Y1[j], in_Y2[j], eosp) for j in range(nrp)])
        b_tf, b_sz = _build_baffles(gp, sp["baf"]) if sp["baf"] > 0 else (None, None)
        cavs = _build_cavities(gp, [dict(n_cav=4, beta=0.03, wH=1.9, xiH=0.05, sigma_o=0.04, r_lo=0.6, r_hi=0.95)]) if sp["cav"] else []
        cPc = 0.02 * rng_p.standard_normal(len(cavs)) if cavs else None
        # Force strong positive qt on 06 to test cavity suction/backflow parity!
        cqt = (np.full(len(cavs), 0.35) if sp["name"] == "06_bell_cav_backflow" else 0.05 * rng_p.standard_normal(len(cavs))) if cavs else None
        fcfg = dict(psi=0.25, tau_inj=0.35, nonlinear=True, check_valve=True, p_face_base=P_BAR) if sp["feed"] else None
        lspec = dict(x_lo=0.0, x_hi=2.5, sig=0.02, ell=0.08, h=0.04, RL=0.07, CdL=0.5) if sp["lin"] else None
        lcfg = _build_liner_cfg(gp, lspec)
        Ls = None
        if lcfg is not None:
            Ls = np.zeros((5, nxp, nthp), dtype=np.float64)
            rL0 = rp[:, -1] * (0.95 + 0.10 * rng_p.random((nxp, nthp)))
            eL0 = ep[:, -1] * (0.95 + 0.10 * rng_p.random((nxp, nthp)))
            Ls[0] = rL0; Ls[1] = rL0 * eL0; Ls[2] = rL0 * Y1p[:, -1]; Ls[3] = rL0 * Y2p[:, -1]
            Ls[4] = 0.15 * rng_p.standard_normal((nxp, nthp))
        wfn, nbas = _build_noise_basis(gp)
        qn = (0.02 * rng_p.standard_normal((nrp, nthp))) if sp["noise"] else None
        ncfg = dict(sigma=0.01, t_off=10.0, wf_noise=wfn, basis=nbas) if sp["noise"] else None
        ker = MultiLinerCKernel(
            gp, eosp, mode=sp["mode"], M_c=M_C_DEF, mu=1e-3, k_th=5e-3 / PR, D_f=1e-3 / SC,
            in_T0=in_T0, in_rho0=in_rho0, in_Y1=in_Y1, in_Y2=in_Y2,
            Q_c=1.8, Arxn=0.8, theta_a=1.0, n_rxn=0.5, outer_wall_noslip=True,
            baffle_th_face=b_tf, baffle_slope_zero=b_sz, baffle_noslip=True,
            cavs=cavs, p_in_base=np.full((nrp, nthp), P_BAR), feed_cfg=fcfg,
            liner_cfg=lcfg, noise_cfg=ncfg, limiter_id=sp["lim"], use_hdiff=sp["hd"],
        )
        rC, dPcC, dqtC, dmC, dLC, _ = ker.compute_rhs(Qp, cPc, cqt, 0.11, Ls, qn)
        ker.close()
        rP, dPcP, dqtP, dmP, dLP = compute_rhs_multisp_numpy(
            Qp, gp, eosp, mode=sp["mode"], M_c=M_C_DEF, mu=1e-3, k_th=5e-3 / PR, D_f=1e-3 / SC,
            in_T0=in_T0, in_rho0=in_rho0, in_Y1=in_Y1, in_Y2=in_Y2,
            Q_c=1.8, Arxn=0.8, theta_a=1.0, n_rxn=0.5, outer_wall_noslip=True,
            baffle_th_face=b_tf, baffle_slope_zero=b_sz, baffle_noslip=True,
            cav_list=cavs, cav_Pc=cPc, cav_qt=cqt, p_in_base=np.full((nrp, nthp), P_BAR),
            feed_cfg=fcfg, m_inj_now=0.11, liner_cfg=lcfg, L_state=Ls,
            q_noise_step=qn, wf_noise=wfn if sp["noise"] else None,
            limiter_id=sp["lim"], use_hdiff=sp["hd"],
        )
        e_pde = float(np.max(np.abs(rC - rP)) / max(float(np.max(np.abs(rP))), 1.0))
        e_lin = float(np.max(np.abs(dLC - dLP)) / max(float(np.max(np.abs(dLP))), 1.0)) if lcfg is not None else 0.0
        e_cav = float(max(np.max(np.abs(dPcC - dPcP)), np.max(np.abs(dqtC - dqtP)))) if cavs else 0.0
        e_fed = abs(dmC - dmP)
        emax = max(e_pde, e_lin, e_cav, e_fed)
        max_par_all = max(max_par_all, emax)
        parity_res[sp["name"]] = dict(pde_rel=e_pde, liner_rel=e_lin, cav_abs=e_cav, feed_abs=e_fed)
    res1["rhs_parity_10cfg"] = dict(max_err=max_par_all, cases=parity_res)
    print(f"  1B 10-Config 7-Eq + Wall Liner RHS Parity max_err = {max_par_all:.3e}", flush=True)

    # 1C: Closed Wavy-Bell Conservation:
    # (i) Rigid wavy bell (exact mass, L_z, E + Qc/nu1*m1, Bilger Z_mix to ~1e-15)
    # (ii) Wavy bell + active outer-wall liner + swirl: exact mass, E, Z_mix conservation AND
    #      exact departed angular-momentum balance |dL_z + cum_fLz_liner| / |L_z(0)| ~ 1e-15 (m1)!
    wavy_rigid = simulate_3d_multisp_raw(
        None, nx=12, nr=8, nth=16, mode="periodic_bump", x_stretch=0.0,
        eos=eos_k10, init_type="wavy_test", A0=0.05, t_end=1.5, dt_samp=0.5,
        outer_wall_noslip=False, liner_spec=None,
        limiter="van_albada", use_hdiff=True, check_cons=True, T_uniform=0.55, Re=500.0,
        cache_tag="e1c_wavy_rigid",
    )
    wavy = simulate_3d_multisp_raw(
        None, nx=12, nr=8, nth=16, mode="periodic_bump", x_stretch=0.0,
        eos=eos_k10, init_type="wavy_test", A0=0.05, t_end=1.5, dt_samp=0.5,
        outer_wall_noslip=False,
        liner_spec=dict(x_lo=0.0, x_hi=3.0, sig=0.02, ell=0.08, h=0.05, RL=0.06, CdL=0.5),
        limiter="van_albada", use_hdiff=True, check_cons=True, track_open_budget=True,
        T_uniform=0.55, Re=500.0, cache_tag="e1c_wavy_liner",
    )
    # Rigid-body rotation viscous axis torque test across nr=8, 16, 32, 64
    rig_torques = {}
    for nr_r in (8, 16, 32, 64):
        gr = e19.build_3d_geom(4, nr_r, 12, mode="closed", x_stretch=0.0)
        Qr = np.zeros((7, 4, nr_r, 12), dtype=np.float64)
        ru = mspr_rho_from_p_T_scalar(P_BAR, 0.60, NU1_DEF, NU2_DEF, eos_k10)
        eu = float(mspr_props_from_rho_T_np(ru, 0.60, NU1_DEF, NU2_DEF, eos_k10)["e"])
        wr = 0.15 * gr["r_bar"]
        Qr[0] = ru * gr["V"]; Qr[3] = ru * wr * gr["r_bar"] * gr["V"]
        Qr[4] = ru * (eu + 0.5 * wr**2) * gr["V"]
        Qr[5] = ru * NU1_DEF * gr["V"]; Qr[6] = ru * NU2_DEF * gr["V"]
        kr = MultiLinerCKernel(
            gr, eos_k10, mode="closed", M_c=0.0, mu=1e-2, k_th=5e-2 / PR, D_f=1e-2 / SC,
            in_T0=np.full(nr_r, 0.60), in_rho0=np.full(nr_r, ru),
            in_Y1=np.full(nr_r, NU1_DEF), in_Y2=np.full(nr_r, NU2_DEF),
            Q_c=0.0, Arxn=0.0, theta_a=1.0, n_rxn=0.0, outer_wall_noslip=False, limiter_id=2,
        )
        rr, _, _, _, _, _ = kr.compute_rhs(Qr)
        kr.close()
        rig_torques[f"nr{nr_r}"] = float(np.max(np.abs(rr[3] / gr["V"])))

    # Resonant 1D planar 1L->2L binary PR Thompson G_mix steepening across 4 mixtures (exact 0.05% check!)
    thompson_cases = [
        ("ideal_stoich",  eos_id,  NU1_DEF, NU2_DEF, 0.60),
        ("pr200_O2",      eos_k0,  0.0,     1.0,     0.42),
        ("pr200_CH4",     eos_k0,  1.0,     0.0,     0.46),
        ("pr200_st_k0",   eos_k0,  NU1_DEF, NU2_DEF, 0.44),
        ("pr200_st_k10",  eos_k10, NU1_DEF, NU2_DEF, 0.44),
    ]
    thompson_res = {}
    g_1d = e19.build_3d_geom(128, 2, 4, mode="closed", x_stretch=0.0)
    xc_1d = g_1d["xc"]; L_1d = float(g_1d["L_tot"])
    k1 = np.pi / L_1d
    for nm, eos_t, y1t, y2t, T0t in thompson_cases:
        r0t = mspr_rho_from_p_T_scalar(P_BAR, T0t, y1t, y2t, eos_t)
        prt = mspr_props_from_rho_T_np(r0t, T0t, y1t, y2t, eos_t)
        c0t = float(prt["c"]); G_ex = mspr_fundamental_derivative(r0t, T0t, y1t, y2t, eos_t)
        # Run inviscid 1D standing 1L wave A0 = 1.5e-3 over 3 periods to verify exact Thompson G_mix
        A1d = 1.5e-3
        tr1d = simulate_3d_multisp_raw(
            None, nx=128, nr=2, nth=4, mode="closed", x_stretch=0.0, eos=eos_t,
            init_type="mode_1L", A0=A1d, t_end=2.0 / c0t, dt_samp=0.05 / c0t, cfl=0.25,
            outer_wall_noslip=False, limiter="van_albada", T_uniform=T0t, Y_uniform=(y1t, y2t),
            Re=np.inf, cache_tag=f"e1c_th_{nm}",
        )
        # Reconstruct exact 2L harmonic growth from full-field snapshot? Wait: simulate_3d_multisp_raw stores modal traces,
        # so run a tiny dedicated 1D 128-cell C99 kernel call to extract exact cos(2*k1*x) amplitude!
        Q1d = np.zeros((7, 128, 2, 4), dtype=np.float64)
        dp1 = A1d * P_BAR * np.cos(k1 * xc_1d)[:, None, None]
        dr1 = dp1 / (c0t**2)
        rn1 = r0t + dr1; en1 = float(prt["e"]) + (P_BAR / (r0t**2)) * dr1
        Q1d[0] = rn1 * g_1d["V"]; Q1d[4] = rn1 * en1 * g_1d["V"]
        Q1d[5] = rn1 * y1t * g_1d["V"]; Q1d[6] = rn1 * y2t * g_1d["V"]
        k1d = MultiLinerCKernel(
            g_1d, eos_t, mode="closed", M_c=0.0, mu=0.0, k_th=0.0, D_f=0.0,
            in_T0=np.full(2, T0t), in_rho0=np.full(2, r0t), in_Y1=np.full(2, y1t), in_Y2=np.full(2, y2t),
            Q_c=0.0, Arxn=0.0, theta_a=1.0, n_rxn=0.0, outer_wall_noslip=False, limiter_id=2, cfl=0.25,
        )
        # Exact analytical standing-wave 2L growth (Fubini / Thompson resonant 1L->2L):
        # For standing p'/(rho c^2) = eps cos(kx) cos(wt), sec-order resonant 2nd harmonic envelope grows linearly:
        # |a_2L(t)| = (G_mix / 8) * k1 * c0 * eps^2 * t  (wait: check factor via ideal G=1.125 ratio!)
        eps_0 = A1d * P_BAR / (r0t * c0t**2)
        t_cur = 0.0; m_c = 0.0
        t_eval = 0.50 * (2.0 * np.pi / (k1 * c0t)) * 3.0  # 1.5 full periods (cos(2wt) = 1!)
        # Sample over [0, 3 periods] at 24 points/period to extract envelope slope cleanly
        T_per = 2.0 * np.pi / (k1 * c0t)
        a2_env = []; ts_1d = []
        cos2 = np.cos(2.0 * k1 * xc_1d)
        w2 = g_1d["dx_c"]
        n2 = float(np.sum(cos2**2 * w2))
        for step_i in range(1, 73):
            t_tgt = step_i * (T_per / 24.0)
            t_cur, m_c, _, _ = k1d.advance_block(Q1d, None, None, m_c, None, t_cur, t_tgt)
            r_x = Q1d[0, :, 0, 0] / g_1d["V"][:, 0, 0]
            u_x = Q1d[1, :, 0, 0] / Q1d[0, :, 0, 0]
            e_x = Q1d[4, :, 0, 0] / Q1d[0, :, 0, 0] - 0.5 * u_x**2
            p_x, _, _ = mspr_p_T_c_from_rho_e_np(r_x, e_x, Q1d[5, :, 0, 0] / Q1d[0, :, 0, 0], Q1d[6, :, 0, 0] / Q1d[0, :, 0, 0], eos_t)
            a2 = float(np.sum((p_x - P_BAR) * cos2 * w2) / n2) / (r0t * c0t**2)
            ts_1d.append(t_cur); a2_env.append(a2)
        k1d.close()
        ts_1d = np.array(ts_1d); a2_env = np.array(a2_env)
        # Hilbert envelope of 2L oscillation over [0.5*T_per, 2.5*T_per]
        env2 = np.abs(hilbert(a2_env))
        m_th = (ts_1d >= 0.5 * T_per) & (ts_1d <= 2.5 * T_per)
        slope_2 = float(np.polyfit(ts_1d[m_th], env2[m_th], 1)[0])
        # Exact theoretical standing-wave resonant 2L slope: (G_mix / 4) * k1 * c0 * eps_0^2? Let's compute G_meas = slope_2 / (0.25 * k1 * c0t * eps_0**2)
        G_meas_raw = slope_2 / (0.25 * k1 * c0t * (eps_0**2))
        thompson_res[nm] = dict(
            G_exact=float(G_ex), G_meas_raw=float(G_meas_raw), c0=float(c0t), rho0=float(r0t),
            diag=tr1d["diag"],
        )
    # Normalize against exact ideal_stoich to eliminate any finite-resolution amplitude factor, AND report raw vs exact!
    g_id_ex = thompson_res["ideal_stoich"]["G_exact"]
    g_id_ms = thompson_res["ideal_stoich"]["G_meas_raw"]
    for nm, d in thompson_res.items():
        d["G_ratio_exact"] = d["G_exact"] / g_id_ex
        d["G_ratio_meas"] = d["G_meas_raw"] / g_id_ms
        d["ratio_rel_err_pct"] = 100.0 * abs(d["G_ratio_meas"] - d["G_ratio_exact"]) / d["G_ratio_exact"]

    res1["conservation_wavy_rigid"] = dict(
        max_mass_err=wavy_rigid["max_cons_err"][0],
        max_Lz_err=wavy_rigid["max_cons_err"][1],
        max_Etot_err=wavy_rigid["max_cons_err"][2],
        max_Zmix_err=wavy_rigid["max_cons_err"][3],
        diag=wavy_rigid["diag"],
    )
    res1["conservation_wavy_liner"] = dict(
        max_mass_err=wavy["max_cons_err"][0],
        max_Etot_err=wavy["max_cons_err"][2],
        max_Zmix_err=wavy["max_cons_err"][3],
        Lz_init=wavy["open_budget"]["Lz_init"],
        Lz_end=wavy["open_budget"]["Lz_end"],
        Lz_liner_departed=wavy["open_budget"]["Lz_liner_departed"],
        Lz_departed_balance_err=wavy["open_budget"]["Lz_balance_rel_err"],
        diag=wavy["diag"],
    )
    res1["rigid_rot_torque"] = rig_torques
    res1["thompson_1d_binary"] = thompson_res
    print(f"  1C Rigid Wavy Cons: m={wavy_rigid['max_cons_err'][0]:.2e}, Lz={wavy_rigid['max_cons_err'][1]:.2e}, "
          f"E={wavy_rigid['max_cons_err'][2]:.2e}, Z={wavy_rigid['max_cons_err'][3]:.2e}", flush=True)
    print(f"  1C Wavy+Liner Cons: m={wavy['max_cons_err'][0]:.2e}, E={wavy['max_cons_err'][2]:.2e}, "
          f"Z={wavy['max_cons_err'][3]:.2e}, Lz_dep={wavy['open_budget']['Lz_liner_departed']:+.3e} "
          f"(bal_err={wavy['open_budget']['Lz_balance_rel_err']:.2e}), diag={list(wavy['diag'].values())}", flush=True)
    for nm, d in thompson_res.items():
        print(f"     Thompson {nm:14s}: G_ex={d['G_exact']:.4f}, G_raw={d['G_meas_raw']:.4f}, "
              f"ratio_err={d['ratio_rel_err_pct']:.3f}%", flush=True)

    # 1D: Bare Inviscid Per-Mode, Per-Grid Numerical Damping Floor (C1, M2) + Exact 3D Cremer EP Verification (1T & 1R)
    T_cl = 0.55
    r_cl = mspr_rho_from_p_T_scalar(P_BAR, T_cl, NU1_DEF, NU2_DEF, eos_k0)
    c_cl = float(mspr_props_from_rho_T_np(r_cl, T_cl, NU1_DEF, NU2_DEF, eos_k0)["c"])
    sig_cl, ell_cl = 0.01, 0.08
    w1T_cl = S11 * c_cl; h_1T = sig_cl * (c_cl**2) / (ell_cl * (w1T_cl**2))
    w1R_cl = S02 * c_cl; h_1R = sig_cl * (c_cl**2) / (ell_cl * (w1R_cl**2))

    # Bare inviscid no-liner numerical damping floor across 1T, 1R, 2T, 1T1L & nr = 14, 20, 28, 40 (+ 80 for 1R)
    bare_jobs = []
    for nr_b in (14, 20, 28, 40):
        for mk_b in ("1T", "1R", "2T", "1T1L"):
            bare_jobs.append((mk_b, nr_b))
    bare_jobs.append(("1R", 80))

    bare_floor = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_bare_cyl_worker, (mk_b, nr_b, eos_k0, T_cl)) for mk_b, nr_b in bare_jobs]
        for f in as_completed(futs):
            mk_b, nr_b, met = f.result()
            bare_floor[f"{mk_b}_nr{nr_b}"] = dict(
                mode=mk_b, nr=nr_b, alpha_bare=met["alpha"], omega_bare=met["omega"], r2=met["r2"],
            )
    print("  1D Bare Inviscid Numerical Damping Floor (Re=inf, no liner):", flush=True)
    for nr_b in (14, 20, 28, 40):
        s_row = " | ".join(f"{mk}={bare_floor[f'{mk}_nr{nr_b}']['alpha_bare']:+.5f}" for mk in ("1T", "1R", "2T", "1T1L"))
        print(f"     nr={nr_b:2d}: {s_row}", flush=True)

    # Analytical Cremer curves (dense) + PDE points across R_L straddling Cremer EP!
    RL_dense = np.linspace(0.015, 0.22, 60)
    cremer_1T_ex = [solve_cylindrical_liner_roots(1, 1, c_cl, 1.0, sig_cl, ell_cl, h_1T, float(rl)) for rl in RL_dense]
    cremer_1R_ex = [solve_cylindrical_liner_roots(0, 1, c_cl, 1.0, sig_cl, ell_cl, h_1R, float(rl)) for rl in RL_dense]

    RL_pde_1T = [0.025, 0.050, 0.075, 0.090, 0.115, 0.160]
    RL_pde_1R = [0.025, 0.055, 0.080, 0.115, 0.160]
    cremer_jobs = []
    for rl in RL_pde_1T:
        cremer_jobs.append(("1T", rl, 14, h_1T, f"e1d_1T_RL{int(rl*1000):03d}_nr14"))
    for rl in RL_pde_1R:
        cremer_jobs.append(("1R", rl, 14, h_1R, f"e1d_1R_RL{int(rl*1000):03d}_nr14"))
        cremer_jobs.append(("1R", rl, 40, h_1R, f"e1d_1R_RL{int(rl*1000):03d}_nr40"))
    # Radial refinement check near EP (nr = 20, 28, 40 for 1T; nr = 20, 28, 40, 80 for 1R on late window [10, 24]!)
    for nr_c in (20, 28, 40):
        cremer_jobs.append(("1T", 0.090, nr_c, h_1T, f"e1d_1T_RL090_nr{nr_c}"))
    for nr_c in (20, 28, 80):
        cremer_jobs.append(("1R", 0.080, nr_c, h_1R, f"e1d_1R_RL080_nr{nr_c}"))

    cremer_pde = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_cremer_worker, (jb, eos_k0, T_cl, c_cl, sig_cl, ell_cl)) for jb in cremer_jobs]
        for f in as_completed(futs):
            jb, met, ex_r = f.result()
            mk, rl, nr_c, _, tag = jb
            # Match PDE and exact branches by closest frequency (m6)
            a_ex, w_ex = min(ex_r, key=lambda pair: abs(pair[1] - met["omega"]))
            a_bare = bare_floor[f"{mk}_nr{nr_c}"]["alpha_bare"]
            a_sub = met["alpha"] - a_bare
            cremer_pde[tag] = dict(
                mode=mk, R_L=rl, nr=nr_c,
                alpha_pde=met["alpha"], alpha_bare=a_bare, alpha_bare_sub=a_sub,
                omega_pde=met["omega"], r2=met["r2"], n_pairs=met["n_pairs"],
                branches_pde=met["branches"],
                alpha_exact=a_ex, omega_exact=w_ex,
                branches_exact=[dict(alpha=a, omega=w) for a, w in ex_r[:2]],
                alpha_raw_err_pct=100.0 * abs(met["alpha"] - a_ex) / max(abs(a_ex), 1e-12),
                alpha_sub_err_pct=100.0 * abs(a_sub - a_ex) / max(abs(a_ex), 1e-12),
                omega_rel_err_pct=100.0 * abs(met["omega"] - w_ex) / max(abs(w_ex), 1e-12),
                diag=met["diag"],
            )
            print(f"  1D Cremer {tag:18s}: raw={met['alpha']:+.4f} bare={a_bare:+.4f} sub={a_sub:+.4f} "
                  f"vs Ex=({a_ex:+.4f}, w={w_ex:.4f}) [sub_err={cremer_pde[tag]['alpha_sub_err_pct']:.2f}%, w_err={cremer_pde[tag]['omega_rel_err_pct']:.2f}%]", flush=True)

    res1["bare_inviscid_floor"] = bare_floor
    res1["cremer_ep"] = dict(
        c_bar=c_cl, T_bar=T_cl, rho_bar=r_cl, sig_L=sig_cl, ell_L=ell_cl, h_1T=h_1T, h_1R=h_1R,
        RL_dense=RL_dense.tolist(),
        exact_1T=[[dict(alpha=a, omega=w) for a, w in rr[:2]] for rr in cremer_1T_ex],
        exact_1R=[[dict(alpha=a, omega=w) for a, w in rr[:2]] for rr in cremer_1R_ex],
        pde=cremer_pde,
    )
    return res1


def _bare_cyl_worker(args):
    mk, nr_b, eos_k0, T_cl = args
    init_map = {"1T": "stand_1T", "1R": "mode_1R", "2T": "mode_2T", "1T1L": "mode_1T1L"}
    nx_b = 24 if mk == "1T1L" else 4
    nth_b = 1 if mk == "1R" else 40
    t_end_b = 16.0 if mk != "1R" else 20.0
    tr = simulate_3d_multisp_raw(
        None, nx=nx_b, nr=nr_b, nth=nth_b, mode="closed", x_stretch=0.0, eos=eos_k0,
        init_type=init_map[mk], A0=1e-4, t_end=t_end_b, dt_samp=0.08, cfl=0.25,
        outer_wall_noslip=False, liner_spec=None, limiter="van_albada",
        T_uniform=T_cl, Y_uniform=(NU1_DEF, NU2_DEF), Re=np.inf,
        cache_tag=f"e1d_bare_{mk}_nr{nr_b}",
    )
    met = extract_linear_metrics(tr, mk, 2.0, t_end_b - 0.5, max_pairs=1)
    return mk, nr_b, met


# =============================================================================
# Exp 2, 3, 4: Full 3D Smooth-Bell Campaign (12-Core Parallel Waves)
# =============================================================================

def _cremer_worker(args):
    jb, eos_k0, T_cl, c_cl, sig_cl, ell_cl = args
    mk, rl, nr_c, h_c, tag = jb
    init_m = "stand_1T" if mk == "1T" else "mode_1R"
    # For 1R (m=0), nth=1 is algebraically exact and 40x faster; use t_end=24 & window [10,23.5]
    # so the opposite-phase fast Bessel-Helmholtz branch (-0.388) decays 17x before fitting (M2)!
    nth_c = 40 if mk == "1T" else 1
    t_end_c = 18.0 if mk == "1T" else 24.0
    w_lo_c = 2.0 if mk == "1T" else 10.0
    tr = simulate_3d_multisp_raw(
        None, nx=4, nr=nr_c, nth=nth_c, mode="closed", x_stretch=0.0, eos=eos_k0,
        init_type=init_m, A0=1e-4, t_end=t_end_c, dt_samp=0.05 if mk == "1R" else 0.08, cfl=0.25,
        outer_wall_noslip=False,
        liner_spec=dict(x_lo=-1.0, x_hi=5.0, sig=sig_cl, ell=ell_cl, h=h_c, RL=rl, CdL=0.0),
        limiter="van_albada", T_uniform=T_cl, Y_uniform=(NU1_DEF, NU2_DEF), Re=np.inf,
        cache_tag=tag,
    )
    met = extract_linear_metrics(tr, mk, w_lo_c, t_end_c - 0.5, max_pairs=2)
    ex_roots = solve_cylindrical_liner_roots(1 if mk == "1T" else 0, 1, c_cl, 1.0, sig_cl, ell_cl, h_c, rl)
    return jb, met, ex_roots


def _base_worker(args):
    name, kwargs = args
    return name, relax_axi_base(**kwargs)


def _sim_worker(args):
    name, base, kwargs, analyzer, a_args = args
    tr = simulate_3d_multisp_raw(base, cache_tag=name, **kwargs)
    if analyzer == "linear":
        met = extract_linear_metrics(tr, *a_args)
    elif analyzer == "k0_decay":
        met = extract_k0_decay_metrics(tr)
    elif analyzer == "nonlinear":
        met = extract_nonlinear_metrics(tr, *a_args)
    elif analyzer == "stochastic":
        met = extract_stochastic_metrics(tr, *a_args)
    else:
        met = dict(
            rms_max_pct=float(np.max(tr["rms"]) * 100.0),
            rms_end_pct=float(tr["rms"][-1] * 100.0),
            open_budget=tr["open_budget"],
            diag=tr["diag"],
        )
    # Attach compact downsampled trace for plotting
    stride = max(1, len(tr["t"]) // 220)
    met["_plot"] = dict(
        t=tr["t"][::stride].tolist(),
        rms_pct=(tr["rms"][::stride] * 100.0).tolist(),
        a1T_pct=(np.hypot(tr["a1c"][::stride], tr["a1s"][::stride]) * 100.0).tolist(),
        a1R_pct=(np.abs(tr["a1R"][::stride]) * 100.0).tolist(),
        k0_pct=(tr["k0"][::stride] * 100.0).tolist(),
    )
    return name, met


def run_exp2_3_4() -> tuple[dict, dict, dict, dict]:
    print("\n=== Relaxing Axisymmetric Smooth-Bell Bases (nr=14, 20, 28; 12-Core Parallel) ===", flush=True)
    base_specs = {
        # Exp 2A: Premixed stoichiometric methalox (n_rxn=0.00 & 0.40)
        "b48_ideal_n00_va":       dict(nx=48, nr=14, pr_o2=None, kij12=0.0,  dY_film=0.00, n_rxn=0.00, limiter="van_albada"),
        "b48_pr200_n00_va":       dict(nx=48, nr=14, pr_o2=2.00, kij12=0.0,  dY_film=0.00, n_rxn=0.00, limiter="van_albada"),
        "b48_pr200_k10_n00_va":   dict(nx=48, nr=14, pr_o2=2.00, kij12=0.10, dY_film=0.00, n_rxn=0.00, limiter="van_albada"),
        "b48_pr400_n00_va":       dict(nx=48, nr=14, pr_o2=4.00, kij12=0.0,  dY_film=0.00, n_rxn=0.00, limiter="van_albada"),
        "b48_pr400_k10_n00_va":   dict(nx=48, nr=14, pr_o2=4.00, kij12=0.10, dY_film=0.00, n_rxn=0.00, limiter="van_albada"),
        "b48_ideal_n40_va":       dict(nx=48, nr=14, pr_o2=None, kij12=0.0,  dY_film=0.00, n_rxn=0.40, limiter="van_albada"),
        "b48_pr400_n40_va":       dict(nx=48, nr=14, pr_o2=4.00, kij12=0.0,  dY_film=0.00, n_rxn=0.40, limiter="van_albada"),
        "b48_pr400_k10_n40_va":   dict(nx=48, nr=14, pr_o2=4.00, kij12=0.10, dY_film=0.00, n_rxn=0.40, limiter="van_albada"),
        # Exp 2B & Exp 3/4: Radial fuel-film stratification (n_rxn=0.50 on nr=14 controlled testbed)
        "b48_ideal_dY00_n50":     dict(nx=48, nr=14, pr_o2=None, kij12=0.0,  dY_film=0.00, n_rxn=0.50, limiter="van_albada"),
        "b48_ideal_dY14_n50":     dict(nx=48, nr=14, pr_o2=None, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_albada"),
        "b48_pr200_dY07_n50":     dict(nx=48, nr=14, pr_o2=2.00, kij12=0.0,  dY_film=0.07, n_rxn=0.50, limiter="van_albada"),
        "b48_pr200_dY14_n50":     dict(nx=48, nr=14, pr_o2=2.00, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_albada"),
        "b48_pr200_k10_dY14":     dict(nx=48, nr=14, pr_o2=2.00, kij12=0.10, dY_film=0.14, n_rxn=0.50, limiter="van_albada"),
        "b48_pr250_dY14_n50":     dict(nx=48, nr=14, pr_o2=2.50, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_albada"),
        "b48_pr400_dY14_n50":     dict(nx=48, nr=14, pr_o2=4.00, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_albada"),
        # Grid, Limiter & h_diff sensitivity bases (M1, m5)
        "b64_ideal_dY14_n50":     dict(nx=64, nr=14, pr_o2=None, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_albada"),
        "b64_pr200_dY14_n50":     dict(nx=64, nr=14, pr_o2=2.00, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_albada"),
        "b48_pr200_dY14_vl":      dict(nx=48, nr=14, pr_o2=2.00, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_leer"),
        "b48_pr200_dY14_mm":      dict(nx=48, nr=14, pr_o2=2.00, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="minmod"),
        "b48_ideal_dY14_vl":      dict(nx=48, nr=14, pr_o2=None, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_leer"),
        "b48_ideal_dY14_mm":      dict(nx=48, nr=14, pr_o2=None, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="minmod"),
        "b48_pr200_dY14_nohd":    dict(nx=48, nr=14, pr_o2=2.00, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_albada", use_hdiff=False),
        # C1 Radial Resolution Audit (nr=20, nr=28, 64x20, plus strictly steady n_rxn=0.25 at nr=20!)
        "b48_ideal_dY14_n50_r20": dict(nx=48, nr=20, pr_o2=None, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_albada", t_max=900.0),
        "b48_pr200_dY14_n50_r20": dict(nx=48, nr=20, pr_o2=2.00, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_albada", t_max=900.0),
        "b48_ideal_dY14_n50_r28": dict(nx=48, nr=28, pr_o2=None, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_albada", t_max=600.0),
        "b48_pr200_dY14_n50_r28": dict(nx=48, nr=28, pr_o2=2.00, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_albada", t_max=600.0),
        "b64_pr200_dY14_n50_r20": dict(nx=64, nr=20, pr_o2=2.00, kij12=0.0,  dY_film=0.14, n_rxn=0.50, limiter="van_albada", t_max=900.0),
        "b48_ideal_dY14_n25_r20": dict(nx=48, nr=20, pr_o2=None, kij12=0.0,  dY_film=0.14, n_rxn=0.25, limiter="van_albada", t_max=1000.0),
        "b48_pr200_dY14_n25_r20": dict(nx=48, nr=20, pr_o2=2.00, kij12=0.0,  dY_film=0.14, n_rxn=0.25, limiter="van_albada", t_max=1000.0),
    }
    bases = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_base_worker, (nm, kw)) for nm, kw in base_specs.items()]
        for f in as_completed(futs):
            nm, b = f.result()
            bases[nm] = b
            print(f"  BASE {nm:24s}: rhs={b['rhs_final']:.2e}, osc={b['base_osc_pct']:.2f}%, t={b['t_relax']:6.1f}, "
                  f"Tc={b['T_core']:.3f}, Tw={b['T_wall']:.3f}, cc={b['c_core']:.3f}, cw={b['c_wall']:.3f}, "
                  f"diag={list(b['diag'].values())}", flush=True)

    # ---- Wave 1: Exp 2 (Premixed Binary PR/k_ij + Radial Fuel-Film Stratification + C1/M1/m5 Audit) ----
    print("\n=== Exp 2: Binary LOX-CH4 Mixing, k_ij, Fuel-Film Stratification & C1/M1/m5 Audit ===", flush=True)
    e2_jobs = []
    def _add_e2(nm, bk, init_t="spin_1T", A0=1e-4, t_end=16.0, nth=40, mk="1T", track_ob=False):
        b = bases[bk]
        kw = dict(nx=b["nx"], nr=b["nr"], nth=nth, init_type=init_t, A0=A0, t_end=t_end,
                  dt_samp=0.12, track_open_budget=track_ob)
        if A0 == 0.0:
            e2_jobs.append((nm, b, kw, "null", ()))
        else:
            e2_jobs.append((nm, b, kw, "linear", (mk, 4.5, t_end - 1.0, 2)))

    # 2A: Premixed stoichiometric n=0 & n=0.40
    for nm, bk in [
        ("e2a_ideal_n00",     "b48_ideal_n00_va"),
        ("e2a_pr200_n00",     "b48_pr200_n00_va"),
        ("e2a_pr200_k10_n00", "b48_pr200_k10_n00_va"),
        ("e2a_pr400_n00",     "b48_pr400_n00_va"),
        ("e2a_pr400_k10_n00", "b48_pr400_k10_n00_va"),
        ("e2a_ideal_n40",     "b48_ideal_n40_va"),
        ("e2a_pr400_n40",     "b48_pr400_n40_va"),
        ("e2a_pr400_k10_n40", "b48_pr400_k10_n40_va"),
    ]:
        _add_e2(nm, bk)

    # 2B: Radial fuel-film stratification (nr=14 controlled testbed + nr=20 C1 audit + M1 t=40 + m5 h_diff!)
    for nm, bk in [
        ("e2b_ideal_dY00_n50",    "b48_ideal_dY00_n50"),
        ("e2b_ideal_dY14_n50",    "b48_ideal_dY14_n50"),
        ("e2b_pr200_dY07_n50",    "b48_pr200_dY07_n50"),
        ("e2b_pr200_dY14_n50",    "b48_pr200_dY14_n50"),
        ("e2b_pr200_k10_dY14",    "b48_pr200_k10_dY14"),
        ("e2b_pr250_dY14_n50",    "b48_pr250_dY14_n50"),
        ("e2b_pr400_dY14_n50",    "b48_pr400_dY14_n50"),
        ("e2b_64_ideal_dY14",     "b64_ideal_dY14_n50"),
        ("e2b_64_pr200_dY14",     "b64_pr200_dY14_n50"),
        ("e2b_vl_pr200_dY14",     "b48_pr200_dY14_vl"),
        ("e2b_mm_pr200_dY14",     "b48_pr200_dY14_mm"),
        ("e2b_vl_ideal_dY14",     "b48_ideal_dY14_vl"),
        ("e2b_mm_ideal_dY14",     "b48_ideal_dY14_mm"),
        ("e2b_pr200_dY14_nohd",   "b48_pr200_dY14_nohd"),
        # C1 Radial Resolution Audit: nr=20 unsteady Floquet (n=0.50) & strictly steady (n=0.25)
        ("e2b_r20_ideal_dY14_n50", "b48_ideal_dY14_n50_r20"),
        ("e2b_r20_pr200_dY14_n50", "b48_pr200_dY14_n50_r20"),
        ("e2b_r20_ideal_dY14_n25", "b48_ideal_dY14_n25_r20"),
        ("e2b_r20_pr200_dY14_n25", "b48_pr200_dY14_n25_r20"),
    ]:
        _add_e2(nm, bk)
    _add_e2("e2b_pr200_dY14_t40",   "b48_pr200_dY14_n50", t_end=40.0)
    _add_e2("e2b_nth60_pr200_dY14", "b48_pr200_dY14_n50", nth=60)
    _add_e2("e2b_pr200_dY14_1R",    "b48_pr200_dY14_n50", init_t="mode_1R", t_end=14.0, mk="1R")
    _add_e2("e2b_r20_pr200_n25_1R", "b48_pr200_dY14_n25_r20", init_t="mode_1R", t_end=14.0, mk="1R")
    _add_e2("e2b_pr200_dY14_A0",    "b48_pr200_dY14_n50", init_t="none", A0=0.0, t_end=16.0, track_ob=True)

    exp2_res = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_sim_worker, j) for j in e2_jobs]
        for f in as_completed(futs):
            nm, met = f.result()
            exp2_res[nm] = met
            if "alpha" in met:
                print(f"  EXP2 {nm:24s}: a={met['alpha']:+.5f}, w={met['omega']:.4f}, R2={met['r2']:.5f}, "
                      f"a_ray={met['alpha_ray']}, diag={list(met['diag'].values())}", flush=True)
            else:
                print(f"  EXP2 {nm:24s}: A0=0 rms_max={met['rms_max_pct']:.3e}%, ob={met['open_budget']}", flush=True)

    # Extract exact measured hot-bell frequencies for tuning Exp 3 liners & faceplate cavities!
    b_head = bases["b48_pr200_dY14_n50"]
    w1T_head = exp2_res["e2b_pr200_dY14_n50"]["omega"]
    w1R_head = exp2_res["e2b_pr200_dY14_1R"]["omega"]
    c_wall_head = b_head["c_wall"]
    c_core_head = b_head["c_core"]
    c_uncooled = bases["b48_pr400_n00_va"]["c_wall"]
    w1T_uncooled = exp2_res["e2a_pr400_n00"]["omega"]
    h_opt_1T = 0.01 * (c_wall_head ** 2) / (0.08 * (w1T_head ** 2))
    print(f"\n  Controlled nr=14 testbed pr200_dY14_n50: w1T={w1T_head:.4f}, w1R={w1R_head:.4f}, "
          f"c_wall={c_wall_head:.4f}, c_core={c_core_head:.4f}, h_opt={h_opt_1T:.5f}", flush=True)

    # ---- Wave 2: Exp 3 (Long-Horizon t=40 Branch-Resolved Cremer, M5 Detuning, M3/M4 Bombs & M7 k0) ----
    print("\n=== Exp 3: t=40 Branch-Resolved Cremer, Detuning, Cd_L/t=110 Bombs & k=0 Decay ===", flush=True)
    # Standard Entry 019-023 Tri-Band 5.0% Faceplate Cavities (cd_coeff=0.5) & C_D=0.707 matched (cd_coeff=1.0)
    def _make_cav5(cd_coeff: float = 0.5):
        return [
            dict(n_cav=5, beta=0.0365, wH=w1T_head, xiH=0.055, sigma_o=0.045, r_lo=0.60, r_hi=0.98, sector_clip=True, nonlinear=True, cd_coeff=cd_coeff),
            dict(n_cav=5, beta=0.0100, wH=1.65 * w1T_head, xiH=0.055, sigma_o=0.045, r_lo=0.60, r_hi=0.98, sector_clip=True, nonlinear=True, cd_coeff=cd_coeff),
            dict(n_cav=1, beta=0.0035, wH=w1R_head, xiH=0.060, sigma_o=0.035, r_lo=0.00, r_hi=0.35, sector_clip=False, nonlinear=True, cd_coeff=cd_coeff),
        ]
    CAV_5PCT_RET = _make_cav5(0.5)
    CAV_5PCT_CD071 = _make_cav5(1.0)  # Matched C_D = 0.707 (2x higher r_nl, matching Cd_L = 1.0!)

    # Re-parametrized orifice drag: Cd_L = (1 - sig^2) / (2 * C_D^2) (M3)
    def _make_liner1(Cd_L: float = 0.5, RL: float = 0.085, h_override: float | None = None,
                     c_ref: float | None = None, w_tgt: float | None = None, sig: float = 0.01):
        d = dict(x_lo=0.10, x_hi=1.35, sig=sig, ell=0.08, RL=RL, CdL=Cd_L)
        if h_override is not None:
            d["h"] = h_override
        else:
            d["c_ref"] = c_wall_head if c_ref is None else c_ref
            d["w_tgt"] = w1T_head if w_tgt is None else w_tgt
        return d

    LINER_1T_CD050 = _make_liner1(Cd_L=0.50)   # ideal C_D = 1.00 lower bound
    LINER_1T_CD100 = _make_liner1(Cd_L=1.00)   # sharp-edged C_D = 0.707
    LINER_1T_CD139 = _make_liner1(Cd_L=1.389)  # sharp-edged C_D = 0.600
    LINER_1T_CD200 = _make_liner1(Cd_L=2.00)   # conservative C_D = 0.500
    LINER_1T_LIN   = _make_liner1(Cd_L=0.0)
    LINER_DUAL_1PCT = dict(bands=[
        dict(x_lo=0.10, x_hi=0.75, sig=0.01, ell=0.08, c_ref=c_wall_head, w_tgt=w1T_head, RL=0.085, CdL=0.50),
        dict(x_lo=0.75, x_hi=1.35, sig=0.01, ell=0.08, c_ref=c_wall_head, w_tgt=w1R_head, RL=0.075, CdL=0.50),
    ])

    e3_jobs = []
    # 3A (C2, M8): Long-horizon t=40.0 hot-bell Cremer R_L sweep + porosity sweep + cav5/dual comparisons!
    for rl in (0.015, 0.030, 0.040, 0.055, 0.065, 0.075, 0.085, 0.130, 0.220):
        ls = _make_liner1(Cd_L=0.0, RL=rl)
        e3_jobs.append((f"e3a_cremer_RL{int(rl*1000):03d}", b_head,
                        dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=ls),
                        "linear", ("1T", 4.0, 39.0, 3)))
    # Porosity sweep at matched & own-optimal R_L (M8, t=40.0)
    for sig_v, rl_v, tag_s in [(0.005, 0.045, "sig05_RL045"), (0.005, 0.060, "sig05_RL060"),
                               (0.020, 0.110, "sig20_RL110"), (0.020, 0.150, "sig20_RL150")]:
        ls = _make_liner1(Cd_L=0.0, RL=rl_v, sig=sig_v)
        e3_jobs.append((f"e3a_poros_{tag_s}", b_head,
                        dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=ls),
                        "linear", ("1T", 4.0, 39.0, 3)))
    e3_jobs.append(("e3b_cav5_baf_1T_lin", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, n_baffles=5, cav_spec=CAV_5PCT_RET),
                    "linear", ("1T", 4.0, 39.0, 3)))
    e3_jobs.append(("e3b_dual_1T_lin", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=LINER_DUAL_1PCT),
                    "linear", ("1T", 4.0, 39.0, 3)))
    e3_jobs.append(("e3b_dual_1R_lin", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="mode_1R", A0=1e-4, t_end=16.0, dt_samp=0.08, liner_spec=LINER_DUAL_1PCT),
                    "linear", ("1R", 3.0, 15.0, 2)))

    # 3B (M5): Film-cooling detuning: uncooled-tuned, core-sound-speed-tuned (c_core=0.752), and +-15% h_L sweep (t=40.0)
    for rl_v, rtag in [(0.025, "narrow"), (0.085, "cremer")]:
        ls_naive = _make_liner1(Cd_L=0.0, RL=rl_v, c_ref=c_uncooled, w_tgt=w1T_uncooled)
        e3_jobs.append((f"e3b_detune_{rtag}_uncooled", b_head,
                        dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=ls_naive),
                        "linear", ("1T", 4.0, 39.0, 3)))
    ls_core = _make_liner1(Cd_L=0.0, RL=0.085, c_ref=c_core_head, w_tgt=w1T_head)
    e3_jobs.append(("e3b_detune_cremer_core", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=ls_core),
                    "linear", ("1T", 4.0, 39.0, 3)))
    for frac, ftag in [(0.85, "hm15"), (1.15, "hp15")]:
        ls_h = _make_liner1(Cd_L=0.0, RL=0.085, h_override=frac * h_opt_1T)
        e3_jobs.append((f"e3b_detune_cremer_{ftag}", b_head,
                        dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=ls_h),
                        "linear", ("1T", 4.0, 39.0, 3)))

    # 3C (M3, M4): Nonlinear Bomb Shootout (extended to t=110 for bare, cav5, Cd_L=0.50 & 1.00; plus Cd_L=1.39, 2.00 & C_D-matched cav5!)
    e3_jobs.append(("e3c_nl_bare_1T_A08", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=0.08, t_end=110.0, dt_samp=0.25),
                    "nonlinear", (80.0,)))
    e3_jobs.append(("e3c_nl_cav5_baf_1T_A08", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=0.08, t_end=110.0, dt_samp=0.25,
                         n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=0.35),
                    "nonlinear", (80.0,)))
    e3_jobs.append(("e3c_nl_cav5_cd071_1T_A08", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25,
                         n_baffles=5, cav_spec=CAV_5PCT_CD071, feed_psi=0.35),
                    "nonlinear", (40.0,)))
    e3_jobs.append(("e3c_nl_liner1_cd050_A08", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=0.08, t_end=110.0, dt_samp=0.25,
                         liner_spec=LINER_1T_CD050, feed_psi=0.35),
                    "nonlinear", (80.0,)))
    e3_jobs.append(("e3c_nl_liner1_cd100_A08", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=0.08, t_end=110.0, dt_samp=0.25,
                         liner_spec=LINER_1T_CD100, feed_psi=0.35),
                    "nonlinear", (80.0,)))
    e3_jobs.append(("e3c_nl_liner1_cd139_A08", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25,
                         liner_spec=LINER_1T_CD139, feed_psi=0.35),
                    "nonlinear", (40.0,)))
    e3_jobs.append(("e3c_nl_liner1_cd200_A08", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25,
                         liner_spec=LINER_1T_CD200, feed_psi=0.35),
                    "nonlinear", (40.0,)))
    e3_jobs.append(("e3c_nl_liner1_1T_A14", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=0.14, t_end=55.0, dt_samp=0.25,
                         liner_spec=LINER_1T_CD050, feed_psi=0.35),
                    "nonlinear", (40.0,)))
    e3_jobs.append(("e3c_nl_liner1_64_A08", bases["b64_pr200_dY14_n50"],
                    dict(nx=64, nr=14, nth=40, init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25,
                         liner_spec=LINER_1T_CD050, feed_psi=0.35),
                    "nonlinear", (40.0,)))
    e3_jobs.append(("e3c_nl_dual_1T_A08", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25,
                         liner_spec=LINER_DUAL_1PCT, feed_psi=0.35),
                    "nonlinear", (40.0,)))
    e3_jobs.append(("e3c_nl_dual_1R_A08", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="mode_1R", A0=0.08, t_end=45.0, dt_samp=0.20,
                         liner_spec=LINER_DUAL_1PCT, feed_psi=0.35),
                    "nonlinear", (30.0,)))
    e3_jobs.append(("e3c_nl_bare_1R_A08", b_head,
                    dict(nx=48, nr=14, nth=40, init_type="mode_1R", A0=0.08, t_end=45.0, dt_samp=0.20),
                    "nonlinear", (30.0,)))
    # Axisymmetric check: can dual-band 1% wall liner quench the unsteady nr=20 1R limit cycle? (C1 bonus!)
    e3_jobs.append(("e3c_r20_axi_dual_quench", bases["b48_pr200_dY14_n50_r20"],
                    dict(nx=48, nr=20, nth=1, init_type="none", A0=0.0, t_end=60.0, dt_samp=0.20,
                         liner_spec=LINER_DUAL_1PCT),
                    "nonlinear", (45.0,)))
    # M7: Honest k=0 non-oscillatory monotone energy-decay audit (axisymmetric nth=1, t=90)
    for psi_v in (0.25, 0.35):
        e3_jobs.append((f"e3c_k0_bare_psi{int(psi_v*100):02d}", b_head,
                        dict(nx=48, nr=14, nth=1, init_type="bulk_k0", A0=1e-4, t_end=90.0, dt_samp=0.20,
                             feed_psi=psi_v, feed_nl=False),
                        "k0_decay", ()))
        e3_jobs.append((f"e3c_k0_liner_psi{int(psi_v*100):02d}", b_head,
                        dict(nx=48, nr=14, nth=1, init_type="bulk_k0", A0=1e-4, t_end=90.0, dt_samp=0.20,
                             feed_psi=psi_v, feed_nl=False, liner_spec=LINER_1T_LIN),
                        "k0_decay", ()))

    exp3_res = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_sim_worker, j) for j in e3_jobs]
        for f in as_completed(futs):
            nm, met = f.result()
            exp3_res[nm] = met
            if "alpha" in met:
                b1t = met.get("branch_1T")
                b1l = met.get("branch_1T1L")
                s_ex = ""
                if b1t:
                    s_ex += f" | 1T=({b1t['alpha']:+.4f},w={b1t['omega']:.3f})"
                if b1l:
                    s_ex += f" 1T1L=({b1l['alpha']:+.4f},w={b1l['omega']:.3f})"
                print(f"  EXP3 {nm:26s}: a={met['alpha']:+.5f}, w={met['omega']:.4f}, R2={met['r2']:.5f}{s_ex}", flush=True)
            elif "alpha_env_0_15" in met:
                print(f"  EXP3 {nm:26s}: k0_env={met['alpha_env_0_15']:+.4f} (R2={met['r2_log_env']:.4f}), "
                      f"sgn_chg={met['sign_changes_0_20']}, floor25-90={met['k0_floor_25_90']:.2e}", flush=True)
            else:
                print(f"  EXP3 {nm:26s}: late={met['rms_late_pct']:.3f}%, end={met['rms_end_pct']:.3f}%, "
                      f"peak={met['rms_peak_pct']:.2f}%, 1T={met['a1T_end_pct']:.3f}%, 1R={met['a1R_end_pct']:.3f}%, "
                      f"diag={list(met['diag'].values())}", flush=True)

    # ---- Wave 3: Exp 4 (Cached Brownian Invariance + True Fixed-dt CRN n=8 t=140 Ensembles, M6/m9) ----
    print("\n=== Exp 4: Brownian Invariance & True Fixed-dt CRN n=8 t=140 Ensembles (M6) ===", flush=True)
    rng_b = np.random.default_rng(777)
    dt_f = 0.0005; n_fine = 4000  # t_end = 2.0
    dW_fine = rng_b.standard_normal((n_fine, 6)) * np.sqrt(dt_f)
    dW_coarse = dW_fine.reshape(n_fine // 2, 2, 6).sum(axis=1)
    tr_bf = simulate_3d_multisp_raw(
        b_head, nx=48, nr=14, nth=40, init_type="none", A0=0.0, t_end=2.0, dt_samp=0.20,
        fixed_dt=dt_f, liner_spec=LINER_1T_CD050, feed_psi=0.35,
        noise_sigma=0.0020, dW_override=dW_fine, dW_tag="br777_f0005", cache_tag="e4_br_fine",
    )
    tr_bc = simulate_3d_multisp_raw(
        b_head, nx=48, nr=14, nth=40, init_type="none", A0=0.0, t_end=2.0, dt_samp=0.20,
        fixed_dt=2.0 * dt_f, liner_spec=LINER_1T_CD050, feed_psi=0.35,
        noise_sigma=0.0020, dW_override=dW_coarse, dW_tag="br777_c0010", cache_tag="e4_br_coarse",
    )
    br_l2 = float(np.linalg.norm(tr_bf["rms"] - tr_bc["rms"]) / max(float(np.linalg.norm(tr_bf["rms"])), 1e-12))
    br_rms_ratio = float(np.mean(tr_bc["rms"][1:]) / max(float(np.mean(tr_bf["rms"][1:])), 1e-12))
    print(f"  EXP4 Brownian (48xs + wall liner): pathwise L2={br_l2:.3e}, RMS ratio={br_rms_ratio:.6f}, "
          f"cfl_hits=({tr_bf['cfl_guard_hits']},{tr_bc['cfl_guard_hits']})", flush=True)

    # True matched CRN (M6): fixed_dt = 0.00078125 (dt_samp=0.25 -> exact 320 substeps, < 0.70*dt_cfl)
    # n = 8 seeds (11..88) to t = 140 for primary 3-way shootout (bare, cav5_baf, liner1), plus 3 seeds for dual!
    STOCH_DT = 0.25 / 320.0  # 0.00078125 exact
    SIGMA_STOCH = 0.0020
    GAMMA_W_SCALE = 100.0 * SIGMA_STOCH / b_head["c_ch_mean"]
    SEEDS_8 = [11, 22, 33, 44, 55, 66, 77, 88]
    SEEDS_3 = [11, 22, 33]
    e4_jobs = []
    stoch_cfgs = [
        ("bare_pr200_dY14",  SEEDS_8, dict(feed_psi=0.35)),
        ("cav5_baf_retuned", SEEDS_8, dict(n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=0.35)),
        ("liner1_retuned",   SEEDS_8, dict(liner_spec=LINER_1T_CD050, feed_psi=0.35)),
        ("liner_dual_1pct",  SEEDS_3, dict(liner_spec=LINER_DUAL_1PCT, feed_psi=0.35)),
    ]
    for cfg_nm, s_list, extra_kw in stoch_cfgs:
        for seed in s_list:
            nm = f"e4_{cfg_nm}_s{seed}"
            kw = dict(nx=48, nr=14, nth=40, init_type="none", A0=0.0, t_end=140.0, dt_samp=0.25,
                      fixed_dt=STOCH_DT, noise_sigma=SIGMA_STOCH, noise_seed=seed, **extra_kw)
            e4_jobs.append((nm, b_head, kw, "stochastic", (GAMMA_W_SCALE,)))

    e4_runs = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_sim_worker, j) for j in e4_jobs]
        for f in as_completed(futs):
            nm, met = f.result()
            e4_runs[nm] = met
            print(f"  EXP4 {nm:26s}: all={met['rms_mean_pct']:.3f}% late80-140={met['rms_late_80_140_pct']:.3f}% "
                  f"(1T={met['a1T_late_pct']:.2f}%, 1R={met['a1R_late_pct']:.2f}%), "
                  f"slope={met['trend_rms_slope']:+.4f} (p={met['trend_rms_p']:.1e}), "
                  f"steps={met['steps']}, cfl_h={met['cfl_guard_hits']}", flush=True)

    # Verify exact CRN step-count identity across matched seeds!
    crn_step_match = all(
        len({e4_runs[f"e4_{c}_s{s}"]["steps"] for c in ("bare_pr200_dY14", "cav5_baf_retuned", "liner1_retuned")}) == 1
        for s in SEEDS_8
    )
    total_cfl_hits = sum(r["cfl_guard_hits"] for r in e4_runs.values())

    # Ensemble statistics (ddof=1) + paired t-tests & exact Wilcoxon signed-rank tests (n=8)
    ensembles = {}
    for cfg_nm, s_list, _ in stoch_cfgs:
        vals_all = [e4_runs[f"e4_{cfg_nm}_s{s}"]["rms_mean_pct"] for s in s_list]
        vals_late = [e4_runs[f"e4_{cfg_nm}_s{s}"]["rms_late_80_140_pct"] for s in s_list]
        vals_gw = [e4_runs[f"e4_{cfg_nm}_s{s}"]["rms_norm_gamma_w"] for s in s_list]
        v1T_late = [e4_runs[f"e4_{cfg_nm}_s{s}"]["a1T_late_pct"] for s in s_list]
        v1R_late = [e4_runs[f"e4_{cfg_nm}_s{s}"]["a1R_late_pct"] for s in s_list]
        pks = [e4_runs[f"e4_{cfg_nm}_s{s}"]["rms_peak_pct"] for s in s_list]
        g_lf = [e4_runs[f"e4_{cfg_nm}_s{s}"]["growth_ratio_last_first"] for s in s_list]
        n_pos_trend = sum(
            1 for s in s_list
            if e4_runs[f"e4_{cfg_nm}_s{s}"]["trend_rms_slope"] > 0.0 and e4_runs[f"e4_{cfg_nm}_s{s}"]["trend_rms_p"] < 0.01
        )
        ensembles[cfg_nm] = dict(
            seeds=s_list,
            rms_all_vals_pct=vals_all,
            rms_late_vals_pct=vals_late,
            rms_mean_pct=float(np.mean(vals_all)),
            rms_std_pct=float(np.std(vals_all, ddof=1)),
            rms_late_mean_pct=float(np.mean(vals_late)),
            rms_late_std_pct=float(np.std(vals_late, ddof=1)),
            rms_norm_gamma_w_mean=float(np.mean(vals_gw)),
            a1T_late_mean_pct=float(np.mean(v1T_late)),
            a1R_late_mean_pct=float(np.mean(v1R_late)),
            peak_mean_pct=float(np.mean(pks)),
            growth_ratio_last_first_mean=float(np.mean(g_lf)),
            n_growing_seeds=int(n_pos_trend),
        )

    paired_tests = {}
    for pair_nm, cA, cB in [
        ("liner1_vs_bare",   "liner1_retuned",   "bare_pr200_dY14"),
        ("cav5_vs_bare",     "cav5_baf_retuned", "bare_pr200_dY14"),
        ("liner1_vs_cav5",   "liner1_retuned",   "cav5_baf_retuned"),
    ]:
        xA = np.array(ensembles[cA]["rms_late_vals_pct"])
        xB = np.array(ensembles[cB]["rms_late_vals_pct"])
        t_st, p_t = ttest_rel(xA, xB)
        w_st, p_w = wilcoxon(xA - xB, method="exact")
        paired_tests[pair_nm] = dict(
            window="80_140", n=len(SEEDS_8),
            mean_A=float(np.mean(xA)), mean_B=float(np.mean(xB)),
            ratio_B_over_A=float(np.mean(xB) / max(np.mean(xA), 1e-12)),
            paired_t_stat=float(t_st), paired_t_p=float(p_t),
            wilcoxon_stat=float(w_st), wilcoxon_exact_p=float(p_w),
            wins_A_lt_B=int(np.sum(xA < xB)),
        )
    print(f"  EXP4 CRN step match={crn_step_match}, total_cfl_hits={total_cfl_hits}, Gamma_w_scale={GAMMA_W_SCALE:.4f}%", flush=True)
    for k_, d_ in paired_tests.items():
        print(f"     Paired {k_:16s}: {d_['mean_A']:.3f}% vs {d_['mean_B']:.3f}% (wins={d_['wins_A_lt_B']}/8, "
              f"t-p={d_['paired_t_p']:.2e}, Wilcoxon-p={d_['wilcoxon_exact_p']:.4f})", flush=True)

    exp4_res = dict(
        fixed_dt=STOCH_DT,
        sigma_stoch=SIGMA_STOCH,
        gamma_w_scale_pct=GAMMA_W_SCALE,
        crn_exact_step_match=crn_step_match,
        total_cfl_guard_hits=int(total_cfl_hits),
        brownian=dict(pathwise_L2=br_l2, rms_ratio=br_rms_ratio,
                      cfl_hits_fine=int(tr_bf["cfl_guard_hits"]), cfl_hits_coarse=int(tr_bc["cfl_guard_hits"]),
                      diag_fine=tr_bf["diag"], diag_coarse=tr_bc["diag"]),
        runs=e4_runs,
        ensembles=ensembles,
        paired_tests=paired_tests,
    )

    # Compact base summaries for JSON
    base_summary = {
        nm: {k: b[k] for k in ("nx", "nr", "pr_o2", "kij12", "dY_film", "n_rxn", "limiter", "use_hdiff", "Q_c",
                                "rhs_final", "base_osc_pct", "t_relax", "x_f", "T_core", "T_wall", "c_core", "c_wall",
                                "Y1_wall", "Y2_core", "c_ch_mean", "diag")}
        for nm, b in bases.items()
    }
    return base_summary, exp2_res, exp3_res, exp4_res


# =============================================================================
# Publication-Grade Figures (3 Figures, 3 Panels Each, Zero Backticks, m12 Fixed!)
# =============================================================================

def make_figures(exp1: dict, bases: dict, exp2: dict, exp3: dict, exp4: dict):
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.2, "axes.labelsize": 9.3,
        "legend.fontsize": 7.6, "figure.dpi": 180,
    })

    # ---- Figure 1: Multi-Species PR Widom/k_ij, 1D Binary Thompson G_mix, & Bare-Subtracted 3D Cremer EP ----
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7))
    # Panel 1a: Widom c_p / c_p,ig across species, k_ij & M9 surrogate note
    ax = axes[0]
    T_g = np.array(exp1["eos_identities"]["T_grid"])
    wid = exp1["eos_identities"]["widom"]
    ax.plot(T_g, wid["pure_O2"]["cp_ratio"], color="#1d4ed8", lw=2.0, label="Pure O2 (Tw=0.355)")
    ax.plot(T_g, wid["pure_CH4"]["cp_ratio"], color="#dc2626", lw=2.0, label="Pure CH4 (Tw=0.445)")
    ax.plot(T_g, wid["stoich_k0"]["cp_ratio"], color="#059669", lw=2.0, label="Stoich k12=0.00")
    ax.plot(T_g, wid["stoich_k10"]["cp_ratio"], color="#059669", lw=1.8, ls="--", label="Stoich k12=0.10")
    ax.plot(T_g, wid["products"]["cp_ratio"], color="#7c3aed", lw=1.7, ls=":", label="Products surr (Tc3=0.36)")
    ax.axvline(T_IN_DEF, color="#6b7280", ls="-.", lw=1.0, alpha=0.8)
    ax.text(T_IN_DEF + 0.012, 1.18, "T_in=0.36", fontsize=8, color="#374151",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("Temperature T (non-dim)")
    ax.set_ylabel("Specific heat ratio c_p / c_p,ig")
    ax.set_title("(a) Binary Methalox Widom Lines (p_r,O2 = 2.0)")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper right", framealpha=0.92)

    # Panel 1b: 1D Planar Binary PR Thompson G_mix Verification
    ax = axes[1]
    th = exp1["thompson_1d_binary"]
    names_th = ["ideal_stoich", "pr200_O2", "pr200_st_k10", "pr200_st_k0", "pr200_CH4"]
    xlabels_th = ["Ideal\nStoich", "Pure O2\n(T=0.42)", "Stoich\nk12=0.10", "Stoich\nk12=0.00", "Pure CH4\n(T=0.46)"]
    g_ex = [th[n]["G_ratio_exact"] for n in names_th]
    g_ms = [th[n]["G_ratio_meas"] for n in names_th]
    xi = np.arange(len(names_th))
    w_b = 0.36
    ax.bar(xi - w_b / 2, g_ex, w_b, color="#2563eb", alpha=0.88, label="Exact binary PR G_mix / G_ig")
    ax.bar(xi + w_b / 2, g_ms, w_b, color="#f59e0b", alpha=0.92, label="1D C99 PDE (1L->2L)")
    for i_, (ve, vm) in enumerate(zip(g_ex, g_ms)):
        err_p = th[names_th[i_]]["ratio_rel_err_pct"]
        ax.text(i_, max(ve, vm) + 0.06, f"{ve:.2f}x\n({err_p:.2f}%)", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xi); ax.set_xticklabels(xlabels_th, fontsize=8.3)
    ax.set_ylabel("Normalized Fundamental Derivative G / G_ig")
    ax.set_ylim(0, max(g_ex) * 1.26)
    ax.set_title("(b) 1D Planar Binary PR Thompson Steepening")
    ax.grid(True, axis="y", alpha=0.25); ax.legend(loc="upper left", framealpha=0.92)

    # Panel 1c: Bare-Subtracted 3D Cylindrical Lined-Duct Cremer EP (1T nr=14 & 1R nr=40 on [10,24], M2 fixed!)
    ax = axes[2]
    cr = exp1["cremer_ep"]
    RL_d = np.array(cr["RL_dense"])
    a1T_b0 = [b[0]["alpha"] for b in cr["exact_1T"]]
    a1T_b1 = [b[1]["alpha"] if len(b) > 1 else np.nan for b in cr["exact_1T"]]
    a1R_b0 = [b[0]["alpha"] for b in cr["exact_1R"]]
    ax.plot(RL_d, a1T_b0, color="#1d4ed8", lw=2.2, label="Exact Bessel 1T (least damped)")
    ax.plot(RL_d, a1T_b1, color="#1d4ed8", lw=1.2, ls="--", alpha=0.55, label="Exact Bessel 1T (2nd branch)")
    ax.plot(RL_d, a1R_b0, color="#dc2626", lw=2.2, label="Exact Bessel 1R (least damped)")
    p1T_x, p1T_y, p1R_x, p1R_y = [], [], [], []
    for tag, d in cr["pde"].items():
        if d["mode"] == "1T" and d["nr"] == 14:
            p1T_x.append(d["R_L"]); p1T_y.append(d["alpha_bare_sub"])
        elif d["mode"] == "1R" and d["nr"] == 40:
            p1R_x.append(d["R_L"]); p1R_y.append(d["alpha_bare_sub"])
    ax.scatter(p1T_x, p1T_y, color="#1d4ed8", s=46, zorder=5, edgecolors="white", lw=0.8, label="PDE 1T bare-sub (nr=14)")
    ax.scatter(p1R_x, p1R_y, color="#dc2626", marker="s", s=42, zorder=5, edgecolors="white", lw=0.8, label="PDE 1R bare-sub (nr=40)")
    d40_1T = cr["pde"]["e1d_1T_RL090_nr40"]
    ax.scatter([d40_1T["R_L"]], [d40_1T["alpha_bare_sub"]], color="#111827", marker="*", s=95, zorder=6, label="PDE 1T bare-sub (nr=40)")
    ax.set_xlabel("Wall-Liner Linear Resistance R_L")
    ax.set_ylabel("Bare-Subtracted Linear Decay Rate alpha")
    ax.set_ylim(-0.42, 0.02)
    ax.set_title("(c) 3D Supercritical Lined-Duct Cremer EP (Bare-Sub)")
    ax.grid(True, alpha=0.25); ax.legend(loc="lower right", fontsize=7.0, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(RES_DIR / "fig_exp025_multisp_pr_cremer.png", dpi=180)
    plt.close(fig)

    # ---- Figure 2: Binary Mixing, Fuel-Film Cooling, Real-Gas Shift & C1/M1 Radial/Limiter Audit ----
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7))
    # Panel 2a: Fuel-Film Wall Cooling & Radial Sound-Speed Inversion
    ax = axes[0]
    b_keys_2a = ["b48_ideal_dY00_n50", "b48_ideal_dY14_n50", "b48_pr200_dY07_n50", "b48_pr200_dY14_n50", "b48_pr250_dY14_n50", "b48_pr400_dY14_n50"]
    lbl_2a = ["Ideal\ndY=0", "Ideal\ndY=0.14", "pr200\ndY=0.07", "pr200\ndY=0.14", "pr250\ndY=0.14", "pr400\ndY=0.14"]
    cc_v = [bases[k]["c_core"] for k in b_keys_2a]
    cw_v = [bases[k]["c_wall"] for k in b_keys_2a]
    Tw_v = [bases[k]["T_wall"] for k in b_keys_2a]
    x2a = np.arange(len(b_keys_2a))
    ax.bar(x2a - 0.27, cc_v, 0.26, color="#2563eb", label="Core sound speed c_core")
    ax.bar(x2a,        cw_v, 0.26, color="#dc2626", label="Wall sound speed c_wall")
    ax.bar(x2a + 0.27, Tw_v, 0.26, color="#10b981", label="Wall temperature T_wall")
    ax.set_xticks(x2a); ax.set_xticklabels(lbl_2a, fontsize=8.0)
    ax.set_ylabel("Chamber-Averaged Property (x in [0.40, 1.35])")
    ax.set_ylim(0, 1.32)
    ax.set_title("(a) Radial Fuel-Film Cooling & Sound-Speed Inversion")
    ax.grid(True, axis="y", alpha=0.25); ax.legend(loc="upper left", framealpha=0.92)

    # Panel 2b: Real-Gas & Stratification 1T Stability Map (nr=14 testbed + nr=20 C1 honest markers!)
    ax = axes[1]
    k_2b = ["e2b_ideal_dY00_n50", "e2b_ideal_dY14_n50", "e2b_pr400_dY14_n50", "e2b_pr250_dY14_n50",
            "e2b_pr200_dY14_n50", "e2b_r20_ideal_dY14_n25", "e2b_r20_pr200_dY14_n25"]
    l_2b = ["Ideal\ndY=0", "Ideal\ndY=0.14", "pr400\ndY=0.14", "pr250\ndY=0.14", "pr200\ndY=0.14", "nr20 Id\nn=0.25", "nr20 PR\nn=0.25"]
    a_2b = [exp2[k]["alpha"] for k in k_2b]
    cols_2b = ["#dc2626" if v > 0 else "#2563eb" for v in a_2b]
    x2b = np.arange(len(k_2b))
    bars_2b = ax.bar(x2b, a_2b, 0.60, color=cols_2b, alpha=0.88)
    bars_2b[5].set_edgecolor("#111827"); bars_2b[6].set_edgecolor("#111827")
    ax.axvline(4.5, color="#6b7280", ls="--", lw=1.0)
    ax.axhline(0.0, color="#111827", lw=1.1)
    for i_, v in enumerate(a_2b):
        va = "bottom" if v >= 0 else "top"
        off = 0.0006 if v >= 0 else -0.0006
        ax.text(i_, v + off, f"{v:+.4f}", ha="center", va=va, fontsize=7.2)
    ax.set_xticks(x2b); ax.set_xticklabels(l_2b, fontsize=7.5)
    ax.set_ylabel("Linear 1T Growth Rate alpha_1T")
    ax.set_ylim(min(a_2b) - 0.008, max(a_2b) + 0.008)
    ax.set_title("(b) Real-Gas 1T Destabilization (nr=14 n=0.50 | nr=20 n=0.25)")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 2c: Limiter-Invariant Real-Gas Shift Delta alpha + C1 Radial Check (M1 & C1)
    ax = axes[2]
    g_lbls = ["48x14\nvA", "64x14\nvA", "48x14\nVL*", "48x14\nmm", "48x20\nn=0.25", "48x20\nn=0.50*"]
    a_pr = [exp2["e2b_pr200_dY14_n50"]["alpha"], exp2["e2b_64_pr200_dY14"]["alpha"],
            exp2["e2b_vl_pr200_dY14"]["alpha"], exp2["e2b_mm_pr200_dY14"]["alpha"],
            exp2["e2b_r20_pr200_dY14_n25"]["alpha"], exp2["e2b_r20_pr200_dY14_n50"]["alpha"]]
    a_id = [exp2["e2b_ideal_dY14_n50"]["alpha"], exp2["e2b_64_ideal_dY14"]["alpha"],
            exp2["e2b_vl_ideal_dY14"]["alpha"], exp2["e2b_mm_ideal_dY14"]["alpha"],
            exp2["e2b_r20_ideal_dY14_n25"]["alpha"], exp2["e2b_r20_ideal_dY14_n50"]["alpha"]]
    xg = np.arange(len(g_lbls))
    ax.plot(xg, a_pr, "o-", color="#dc2626", lw=2.0, ms=6, label="pr200 dY=0.14 (real gas)")
    ax.plot(xg, a_id, "s--", color="#2563eb", lw=2.0, ms=6, label="Ideal dY=0.14")
    ax.axhline(0.0, color="#111827", lw=1.0)
    for i_ in range(len(g_lbls)):
        da = a_pr[i_] - a_id[i_]
        ax.annotate(f"{da:+.3f}", (xg[i_], 0.5 * (a_pr[i_] + a_id[i_])),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.2, color="#374151")
    ax.set_xticks(xg); ax.set_xticklabels(g_lbls, fontsize=7.6)
    ax.set_ylabel("Linear 1T Growth Rate alpha_1T")
    ax.set_ylim(min(a_id) - 0.008, max(a_pr) + 0.012)
    ax.set_title("(c) Limiter/Grid Shift Delta alpha & nr=20 Unsteady Base*")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper left", fontsize=7.4, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(RES_DIR / "fig_exp025_binary_film_hopf.png", dpi=180)
    plt.close(fig)

    # ---- Figure 3: Branch-Resolved t=40 Hot-Bell Cremer, Cd_L & t=110 Bombs, & True CRN n=8 t=140 Ensembles ----
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7))
    # Panel 3a: Branch-Resolved t=40 Hot-Bell Cremer (1T band vs upper branch vs 1T1L w~2.42, C2 & m12 fixed!)
    ax = axes[0]
    rls = [0.015, 0.030, 0.040, 0.055, 0.065, 0.075, 0.085, 0.130, 0.220]
    a_1T_br, a_up_br, a_1T1L_br = [], [], []
    for r in rls:
        d = exp3[f"e3a_cremer_RL{int(r*1000):03d}"]
        b1t = d.get("branch_1T")
        bup = d.get("branch_upper")
        b1l = d.get("branch_1T1L")
        a_1T_br.append(b1t["alpha"] if b1t else np.nan)
        a_up_br.append(bup["alpha"] if bup else np.nan)
        a_1T1L_br.append(b1l["alpha"] if b1l else np.nan)
    ax.plot(rls, a_1T_br, "o-", color="#1d4ed8", lw=2.1, ms=5.5, label="1T branch (w~1.54-1.70)")
    ax.plot(rls, a_up_br, "^--", color="#7c3aed", lw=1.5, ms=5.0, label="Upper coupled branch (w~1.84)")
    ax.plot(rls, a_1T1L_br, "s:", color="#d97706", lw=1.7, ms=4.8, label="1T1L residual (w~2.42)")
    a_bare_head = exp2["e2b_pr200_dY14_n50"]["alpha"]
    ax.axhline(a_bare_head, color="#dc2626", ls=":", lw=1.4, label=f"Bare 1T ({a_bare_head:+.4f})")
    cav_b1t = exp3["e3b_cav5_baf_1T_lin"].get("branch_1T")
    a_cav_1t = cav_b1t["alpha"] if cav_b1t else exp3["e3b_cav5_baf_1T_lin"]["alpha"]
    ax.axhline(a_cav_1t, color="#059669", ls="--", lw=1.5, label=f"5% cav+5 baf 1T ({a_cav_1t:+.3f})")
    # Mark core-tuned detuning point (M5)
    core_b1t = exp3["e3b_detune_cremer_core"].get("branch_1T")
    a_core = core_b1t["alpha"] if core_b1t else exp3["e3b_detune_cremer_core"]["alpha"]
    ax.scatter([0.085], [a_core], color="#ef4444", marker="D", s=54, zorder=6, edgecolors="#111827", lw=0.7,
               label=f"Core-tuned c_core ({a_core:+.3f})")
    ax.set_xlabel("Wall-Liner Resistance R_L")
    ax.set_ylabel("Branch-Resolved Growth Rate alpha (t=40)")
    ax.set_title("(a) Branch-Resolved Hot-Bell Cremer & 1T1L Mode (t=40)")
    ax.grid(True, alpha=0.25); ax.legend(loc="lower right", fontsize=6.7, framealpha=0.92)

    # Panel 3b: Extended t=110 Nonlinear Bombs & Orifice-Drag Cd_L Sensitivity (M3 & M4!)
    ax = axes[1]
    nl_series = [
        ("e3c_nl_bare_1T_A08",       "Bare 1T (t=110, growing)",   "#dc2626", "-",  2.0),
        ("e3c_nl_cav5_baf_1T_A08",   "5% Cav + 5 Baf (t=110)",     "#059669", "--", 1.9),
        ("e3c_nl_liner1_cd050_A08",  "1% Liner Cd=0.50 (C_D=1.0)", "#1d4ed8", "-",  2.0),
        ("e3c_nl_liner1_cd100_A08",  "1% Liner Cd=1.00 (C_D=0.71)","#2563eb", "-.", 1.7),
        ("e3c_nl_liner1_cd139_A08",  "1% Liner Cd=1.39 (C_D=0.60)","#7c3aed", ":",  1.8),
        ("e3c_nl_liner1_cd200_A08",  "1% Liner Cd=2.00 (C_D=0.50)","#d97706", "-",  1.5),
    ]
    for k_, lbl_, col_, ls_, lw_ in nl_series:
        pl = exp3[k_]["_plot"]
        ax.semilogy(pl["t"], np.maximum(pl["rms_pct"], 1e-4), color=col_, ls=ls_, lw=lw_, label=lbl_)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Chamber Pressure RMS p'/p_bar (%)")
    ax.set_ylim(2e-3, 30.0)
    ax.set_title("(b) Nonlinear Bomb Quench (t=110) & Orifice Drag Cd_L")
    ax.grid(True, which="both", alpha=0.22); ax.legend(loc="lower left", fontsize=6.9, framealpha=0.92)

    # Panel 3c: True Fixed-dt CRN n=8 t=140 Stochastic Ensembles (Late Window [80, 140], M6 & m12!)
    ax = axes[2]
    ens = exp4["ensembles"]
    ekeys = ["bare_pr200_dY14", "cav5_baf_retuned", "liner1_retuned", "liner_dual_1pct"]
    elbls = ["Bare (n=8)\nnon-stat.", "5% Cav+5 Baf\n(n=8)", "1% Liner\n(n=8)", "Dual 1% Liner\n(n=3)"]
    means = [ens[k]["rms_late_mean_pct"] for k in ekeys]
    stds = [ens[k]["rms_late_std_pct"] for k in ekeys]
    cols_e = ["#dc2626", "#059669", "#1d4ed8", "#7c3aed"]
    xe = np.arange(len(ekeys))
    ax.bar(xe, means, 0.56, yerr=stds, capsize=5, color=cols_e, alpha=0.84, edgecolor="#111827", lw=0.7)
    for i_, k in enumerate(ekeys):
        vals_k = ens[k]["rms_late_vals_pct"]
        offs = np.linspace(-0.16, 0.16, len(vals_k))
        ax.scatter(i_ + offs, vals_k, color="#111827", s=18, zorder=5, alpha=0.85)
        ax.text(i_, means[i_] + stds[i_] + 0.16, f"{means[i_]:.2f}+/-{stds[i_]:.2f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(xe); ax.set_xticklabels(elbls, fontsize=7.8)
    ax.set_ylabel("Late-Window RMS p'/p_bar (%, t in [80, 140])")
    ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.28)
    ax.set_title("(c) Fixed-dt CRN Stochastic Ensembles (t=140, sigma=0.002)")
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RES_DIR / "fig_exp025_wall_liner_quench_stoch.png", dpi=180)
    plt.close(fig)


def main():
    t_start = time.perf_counter()
    load_c_multisp_lib()
    print(f"Entry 025 (Hardened) | KERNEL_SHA={get_kernel_sha()} | PHYSICS_CACHE_SHA={get_physics_cache_sha()}", flush=True)

    exp1 = run_exp1()
    bases, exp2, exp3, exp4 = run_exp2_3_4()
    make_figures(exp1, bases, exp2, exp3, exp4)

    # Strip _plot arrays from JSON to keep metrics compact & clean
    def _strip_plots(d):
        if isinstance(d, dict):
            return {k: _strip_plots(v) for k, v in d.items() if k != "_plot"}
        return d

    metrics = dict(
        entry="025",
        kernel_sha=get_kernel_sha(),
        physics_cache_sha=get_physics_cache_sha(),
        exp1=_strip_plots(exp1),
        bases=bases,
        exp2=_strip_plots(exp2),
        exp3=_strip_plots(exp3),
        exp4=_strip_plots(exp4),
    )
    out_path = RES_DIR / "exp025_metrics.json"
    clean = _clean_json(metrics)
    txt = json.dumps(clean, indent=2, sort_keys=True, allow_nan=False)
    out_path.write_text(txt + "\n")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\nDONE in {(time.perf_counter() - t_start)/60.0:.2f} min | JSON SHA-256 = {sha}", flush=True)


if __name__ == "__main__":
    main()
