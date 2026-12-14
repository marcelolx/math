"""
Entry 026: Grazing-Flow Outer-Wall Acoustic Liner Impedance (Pridmore-Brown /
Ingard-Myers Refraction & Guess Bias-Resistance Detuning) and Baffle-Free
Modal-Node-Graded Wall Liner + Micro-Hub All-Mode Stabilization (1T + 1T1L + 1R)

Builds on Entry 025's exact 7-equation binary methalox Peng-Robinson + conserved
distributed outer-wall acoustic liner C99 solver (KERNEL_SHA = c_grazing_liner_3d_kernel.c),
adding:
  - Grid-invariant (nr-independent) outer-band grazing-flow sampling (eta in [0.72, 0.94])
    driving Guess (1975) bias resistance dR_L = graz_cr * u_g and Rice/Guess
    end-correction washout ell_eff = ell_plate + ell_end / (1 + graz_beta_l * M_g^2).
  - Exact analytical cylindrical Ingard-Myers / no-vortex-sheet dispersion and
    exact 1D radial Chebyshev parity-folded Pridmore-Brown eigen-solver (verified
    against 3D periodic-axial grazing-flow PDE across nr = 14..40).
  - Exp 2: Grazing-flow detuning cliff & active local grazing-compensation law
    (verified on both controlled 48x14 n=0.50 and strictly steady 48x20 n=0.25 bases,
    plus high-Mach M_c=0.20 grazing-saturation porosity-floor rescue).
  - Exp 3: Modal-node-graded 3-zone 1T1L-1T-1T1L wall liner + baffle-free 0.35%
    faceplate micro-hub hybrid (t=40 branch-resolved Pareto, nr=20 n=0.50 unsteady
    1R limit-cycle quench test to t=120, and extended t=110 common-C_D=0.707 bombs
    across 1T, 1T1L, and 1R under active grazing flow).
  - Exp 4: Coupled-path Brownian invariance + true fixed-dt CRN n=8, t=140
    broadband stochastic shootout under active grazing flow & common C_D=0.707.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eig
from scipy.special import j0, j1, jv
from scipy.stats import linregress, ttest_rel, wilcoxon

_SIM_DIR = Path(__file__).resolve().parent
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))

import exp019_3d_spray_arrhenius_bell as e19
import exp025_3d_multisp_pr_wall_liner as e25
import c_multisp_liner_3d_wrapper as mw
import c_grazing_liner_3d_wrapper as gw
from c_grazing_liner_3d_wrapper import (
    GrazingLinerCKernel,
    NU1_DEF,
    NU2_DEF,
    P_BAR,
    T_B,
    compute_grazing_weights,
    get_kernel_sha,
    load_c_grazing_lib,
    make_methalox_eos,
    make_radial_film_profile,
    mspr_matched_Qc,
    mspr_p_T_c_from_rho_e_np,
    mspr_props_from_rho_T_np,
    mspr_rho_from_p_T_scalar,
    mspr_true_critical_envelope,
    solve_cheb_pridmore_brown,
    solve_cylindrical_liner_roots,
    solve_exact_ingard_myers,
)

RES_DIR = _SIM_DIR.parent / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path.home() / ".cache" / "marcelolx-math" / "exp026"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

L_A = 1.50
S11 = 1.8411837813406593
S21 = 3.0542369282271404
S02 = 3.8317059702075125
M_C_DEF = 0.12
RE_DEF = 2000.0
PR_DEF = 0.72
SC_DEF = 0.72
T_IN_DEF = e25.T_IN_DEF
ARXN_DEF = e25.ARXN_DEF
THETA_A_DEF = e25.THETA_A_DEF

# Standard physical grazing-flow parameters (Guess 1975 / Rice 1976 / Cummings)
GRAZ_CR_DEF = 0.35
GRAZ_BL_DEF = 35.0
ELL_PLATE_DEF = 0.04
ELL_END_DEF = 0.04

# Common sharp-edged discharge coefficient C_D = 0.707 -> Cd_L = (1 - sig^2)/(2*C_D^2) = 1.00
CD_SHARP_L = 1.00
CD_SHARP_CAV = 1.00


# =============================================================================
# 1. Geometry, Grazing-Flow NumPy Parity Reference & Liner Builder
# =============================================================================

def build_periodic_cyl_geom(nx: int, nr: int, nth: int, L_tot: float = 3.0, eta_stretch: float = 0.0) -> dict:
    """Exact straight periodic-axial cylindrical mesh (R === 1.0, dR === 0) for IM/PB verification."""
    dth = 2.0 * np.pi / nth
    xf = np.linspace(0.0, L_tot, nx + 1)
    dx_c = np.diff(xf)
    xc = 0.5 * (xf[:-1] + xf[1:])
    etaf = e19.stretched_faces_right(nr, 1.0, eta_stretch)
    deta_c = np.diff(etaf)
    etac = 0.5 * (etaf[:-1] + etaf[1:])
    thc = (np.arange(nth) + 0.5) * dth

    dx_f = np.full(nx + 1, L_tot / nx, dtype=np.float64)
    dx_span = dx_f[:-1] + dx_f[1:]
    deta_f = np.empty(nr + 1, dtype=np.float64)
    deta_f[1:-1] = etac[1:] - etac[:-1]
    deta_f[0] = deta_c[0]
    deta_f[-1] = deta_c[-1]
    deta_span = deta_f[:-1] + deta_f[1:]

    wR_xf = np.full(nx + 1, 0.5, dtype=np.float64)
    wL_xf = np.full(nx + 1, 0.5, dtype=np.float64)
    wR_ef = np.full(nr + 1, 0.5, dtype=np.float64)
    wR_ef[1:-1] = (etaf[1:-1] - etac[:-1]) / deta_f[1:-1]
    wL_ef = 1.0 - wR_ef

    Rm = np.ones(nx, dtype=np.float64)
    Rf = np.ones(nx + 1, dtype=np.float64)
    d_eta2 = etaf[1:] ** 2 - etaf[:-1] ** 2
    d_eta3 = etaf[1:] ** 3 - etaf[:-1] ** 3
    V = (0.5 * dx_c[:, None] * d_eta2[None, :] * dth)[:, :, None]
    r_bar = np.broadcast_to((2.0 / 3.0) * (d_eta3 / d_eta2)[None, :], (nx, nr))[:, :, None].copy()
    Sx = np.broadcast_to(0.5 * d_eta2[None, :] * dth, (nx + 1, nr))[:, :, None].copy()
    r_xf = np.broadcast_to((2.0 / 3.0) * (d_eta3 / d_eta2)[None, :], (nx + 1, nr))[:, :, None].copy()
    Sm = (dx_c[:, None] * etaf[None, :] * dth)[:, :, None]
    nxe = np.zeros((nx, nr + 1, 1), dtype=np.float64)
    nre = np.ones((nx, nr + 1, 1), dtype=np.float64)
    r_ef = np.broadcast_to(etaf[None, :], (nx, nr + 1))[:, :, None].copy()
    S_th = (dx_c[:, None] * deta_c[None, :])[:, :, None]
    r_thf = np.broadcast_to(etac[None, :], (nx, nr))[:, :, None].copy()
    hoop = (dx_c[:, None] * deta_c[None, :] * dth)[:, :, None]
    eta_Rp_c = np.zeros((nx, nr, 1), dtype=np.float64)
    eta_Rp_xf = np.zeros((nx + 1, nr, 1), dtype=np.float64)
    dn_wall = 0.5 * deta_c[-1] * np.ones(nx, dtype=np.float64)
    dA_in = 0.5 * d_eta2[:, None] * dth * np.ones((1, nth), dtype=np.float64)

    return dict(
        L_tot=float(L_tot), dth=float(dth),
        xf=xf, xc=xc, dx_c=dx_c, dx_f=dx_f, dx_span=dx_span, wL_xf=wL_xf, wR_xf=wR_xf,
        etaf=etaf, etac=etac, deta_c=deta_c, deta_f=deta_f, deta_span=deta_span, wL_ef=wL_ef, wR_ef=wR_ef,
        thc=thc, Rm=Rm, Rf=Rf, V=V, r_bar=r_bar, Sx=Sx, r_xf=r_xf,
        Sm=Sm, nxe=nxe, nre=nre, r_ef=r_ef, S_th=S_th, r_thf=r_thf, hoop=hoop,
        eta_Rp_c=eta_Rp_c, eta_Rp_xf=eta_Rp_xf, dn_wall=dn_wall, dA_in=dA_in,
    )


def compute_rhs_grazing_numpy(
    Q, g, eos, *,
    mode, M_c, mu, k_th, D_f,
    in_T0, in_rho0, in_Y1, in_Y2,
    Q_c, Arxn, theta_a, n_rxn,
    outer_wall_noslip=False,
    baffle_th_face=None, baffle_slope_zero=None, baffle_noslip=False,
    cavs=None, cav_Pc=None, cav_qt=None, p_in_base=None,
    feed_cfg=None, m_inj_now=0.0,
    liner_cfg=None, L_state=None,
    q_noise_step=None, wf_noise=None,
    limiter_id=0, use_hdiff=True,
):
    """Independent pure-NumPy 7-eq + grazing-flow outer-wall liner RHS reference."""
    # First compute exact Entry 025 RHS (with static liner), then update dL[4] if grazing active!
    # Wait: the chamber fluxes (Step 1-6) and mass/energy/species exchange (Step 7) depend only on
    # L_state (not dqL), and ONLY dL[4] = dqL changes under grazing-flow R_eff and ell_eff!
    res, dPc, dqt, dm, dL = e25.compute_rhs_multisp_numpy(
        Q, g, eos, mode=mode, M_c=M_c, mu=mu, k_th=k_th, D_f=D_f,
        in_T0=in_T0, in_rho0=in_rho0, in_Y1=in_Y1, in_Y2=in_Y2,
        Q_c=Q_c, Arxn=Arxn, theta_a=theta_a, n_rxn=n_rxn,
        outer_wall_noslip=outer_wall_noslip,
        baffle_th_face=baffle_th_face, baffle_slope_zero=baffle_slope_zero, baffle_noslip=baffle_noslip,
        cav_list=cavs, cav_Pc=cav_Pc, cav_qt=cav_qt, p_in_base=p_in_base,
        feed_cfg=feed_cfg, m_inj_now=m_inj_now,
        liner_cfg=liner_cfg, L_state=L_state,
        q_noise_step=q_noise_step, wf_noise=wf_noise,
        limiter_id=limiter_id, use_hdiff=use_hdiff,
    )
    if liner_cfg is not None and L_state is not None:
        g_cr = float(liner_cfg.get("graz_cr", 0.0))
        g_bl = float(liner_cfg.get("graz_beta_l", 0.0))
        ell_end_arr = liner_cfg.get("ell_end", None)
        if g_cr > 0.0 or g_bl > 0.0 or ell_end_arr is not None:
            nx, nr, nth = Q.shape[1], Q.shape[2], Q.shape[3]
            V = g["V"]
            rb = g["r_bar"]
            rho = np.maximum(Q[0] / V, 1e-10)
            u = Q[1] / (rho * V)
            v = Q[2] / (rho * V)
            w = Q[3] / (rho * rb * V)
            e_int = (Q[4] / V) / rho - 0.5 * (u * u + v * v + w * w)
            y1 = Q[5] / (rho * V)
            y2 = Q[6] / (rho * V)
            p, _, cs = mspr_p_T_c_from_rho_e_np(rho, e_int, y1, y2, eos)

            j_lo, j_hi, gw_arr = compute_grazing_weights(
                g["etac"], g["deta_c"],
                eta_lo=float(liner_cfg.get("graz_eta_lo", 0.72)),
                eta_hi=float(liner_cfg.get("graz_eta_hi", 0.94)),
            )
            use_graz = (g_cr > 0.0 or g_bl > 0.0)
            for i in range(nx):
                if not liner_cfg["mask"][i] or liner_cfg["sig"][i] <= 0.0:
                    continue
                ell_p = float(liner_cfg["ell"][i])
                ell_e = float(ell_end_arr[i]) if ell_end_arr is not None else 0.0
                RL = float(liner_cfg["RL"][i])
                CdL = float(liner_cfg["CdL"][i])
                rW = rho[i, nr - 1, :]
                pW = p[i, nr - 1, :]
                rL = np.maximum(L_state[0, i, :], 1e-10)
                eL = L_state[1, i, :] / rL
                y1L = L_state[2, i, :] / rL
                y2L = L_state[3, i, :] / rL
                qL = L_state[4, i, :]
                pL, _, _ = mspr_p_T_c_from_rho_e_np(rL, eL, y1L, y2L, eos)

                if use_graz:
                    ug = np.tensordot(gw_arr, np.abs(u[i, j_lo : j_hi + 1, :]), axes=([0], [0]))
                    cg = np.tensordot(gw_arr, cs[i, j_lo : j_hi + 1, :], axes=([0], [0]))
                    Mg = ug / np.maximum(cg, 1e-8)
                    RL_eff = RL + g_cr * ug
                    ell_eff = ell_p + ell_e / (1.0 + g_bl * Mg * Mg)
                else:
                    RL_eff = RL
                    ell_eff = ell_p + ell_e
                r_eff = 0.5 * (rW + rL)
                dL[4, i, :] = (pW - pL - RL_eff * qL - (CdL / r_eff) * np.abs(qL) * qL) / ell_eff
    return res, dPc, dqt, dm, dL


def extract_base_grazing_profile(base: dict, eta_lo: float = 0.72, eta_hi: float = 0.94) -> dict:
    """Compute nr-invariant axial grazing profile u_g(x), c_g(x), M_g(x), c_wall(x) on a base."""
    g = e19.build_3d_geom(base["nx"], base["nr"], 1, mode="bell_smooth", x_stretch=base["x_stretch"])
    j_lo, j_hi, w = compute_grazing_weights(g["etac"], g["deta_c"], eta_lo=eta_lo, eta_hi=eta_hi)
    ug = np.sum(w[None, :] * np.abs(base["u"][:, j_lo : j_hi + 1]), axis=1)
    cg = np.sum(w[None, :] * base["c"][:, j_lo : j_hi + 1], axis=1)
    Mg = ug / np.maximum(cg, 1e-8)
    cw = base["c"][:, -1].copy()
    return dict(xc=g["xc"].copy(), ug=ug, cg=cg, Mg=Mg, cw=cw, j_lo=j_lo, j_hi=j_hi, w=w)


def _build_grazing_liner_cfg(g: dict, liner_spec: dict | None, base: dict | None = None) -> dict | None:
    """
    Build per-axial-ring outer-wall liner arrays supporting:
      - Uniform or multi-band (`bands`) modal-node zoning (e.g., 3-zone 1T1L-1T-1T1L)
      - Optional local grazing-flow compensation (`compensate_graz = True`):
          RL_int[i] = max(RL_min, RL_tgt - graz_cr * ug_base[i])
          h[i]      = sig[i] * c_loc[i]^2 / (w_tgt^2 * ell_eff(Mg_base[i]))
      - Optional local wall sound-speed grading (`use_local_cw = True`)
    """
    if liner_spec is None:
        return None
    nx = len(g["xc"])
    xc = g["xc"]
    mask = np.zeros(nx, dtype=np.uint8)
    sig = np.zeros(nx, dtype=np.float64)
    ell = np.full(nx, ELL_PLATE_DEF + ELL_END_DEF, dtype=np.float64)
    ell_end = np.zeros(nx, dtype=np.float64)
    h = np.full(nx, 0.05, dtype=np.float64)
    RL = np.full(nx, 0.085, dtype=np.float64)
    CdL = np.zeros(nx, dtype=np.float64)

    g_cr = float(liner_spec.get("graz_cr", 0.0))
    g_bl = float(liner_spec.get("graz_beta_l", 0.0))
    eta_lo = float(liner_spec.get("graz_eta_lo", 0.72))
    eta_hi = float(liner_spec.get("graz_eta_hi", 0.94))

    prof = None
    if base is not None and (liner_spec.get("compensate_graz", False) or liner_spec.get("use_local_cw", False)):
        prof = extract_base_grazing_profile(base, eta_lo=eta_lo, eta_hi=eta_hi)

    bands = liner_spec["bands"] if "bands" in liner_spec else [liner_spec]
    has_ell_end = False
    for b in bands:
        x_lo = float(b.get("x_lo", -1e9))
        x_hi = float(b.get("x_hi", 1e9))
        sel = (xc >= x_lo) & (xc <= x_hi)
        s_val = float(b["sig"])
        if "ell_plate" in b or "ell_end" in b:
            ep_val = float(b.get("ell_plate", ELL_PLATE_DEF))
            ee_val = float(b.get("ell_end", ELL_END_DEF))
            has_ell_end = True
        else:
            e0 = float(b.get("ell", ELL_PLATE_DEF + ELL_END_DEF))
            if g_bl > 0.0:
                ep_val = 0.5 * e0
                ee_val = 0.5 * e0
                has_ell_end = True
            else:
                ep_val = e0
                ee_val = 0.0
        rl_tgt = float(b["RL"])
        rl_min = float(b.get("RL_min", 0.005))
        cd_val = float(b.get("CdL", 0.0))
        comp = bool(b.get("compensate_graz", liner_spec.get("compensate_graz", False)))
        loc_cw = bool(b.get("use_local_cw", liner_spec.get("use_local_cw", False)))

        mask[sel] = 1
        sig[sel] = s_val
        ell[sel] = ep_val
        ell_end[sel] = ee_val
        CdL[sel] = cd_val

        for i in np.where(sel)[0]:
            ug_i = float(prof["ug"][i]) if prof is not None else 0.0
            Mg_i = float(prof["Mg"][i]) if prof is not None else 0.0
            cw_i = float(prof["cw"][i]) if (prof is not None and loc_cw) else float(b.get("c_ref", 0.95))
            if comp and prof is not None:
                RL[i] = max(rl_min, rl_tgt - g_cr * ug_i)
                ell_eff_i = ep_val + (ee_val / (1.0 + g_bl * Mg_i * Mg_i))
            else:
                RL[i] = rl_tgt
                ell_eff_i = ep_val + ee_val
            if "h" in b:
                h[i] = float(b["h"])
            else:
                w_tgt = float(b["w_tgt"])
                h[i] = s_val * (cw_i ** 2) / ((w_tgt ** 2) * ell_eff_i)

    out = dict(
        mask=mask, sig=sig, ell=ell, h=h, RL=RL, CdL=CdL,
        graz_cr=g_cr, graz_beta_l=g_bl, graz_eta_lo=eta_lo, graz_eta_hi=eta_hi,
    )
    if has_ell_end or g_bl > 0.0:
        out["ell_end"] = ell_end
    return out


# =============================================================================
# 2. Caching, Base Relaxation & 3D Simulation Runner
# =============================================================================

_PHYSICS_SHA_CACHE: str | None = None


def get_physics_cache_sha() -> str:
    global _PHYSICS_SHA_CACHE
    if _PHYSICS_SHA_CACHE is None:
        h = hashlib.sha256()
        h.update(get_kernel_sha().encode())
        for fn in (
            build_periodic_cyl_geom,
            extract_base_grazing_profile,
            _build_grazing_liner_cfg,
            relax_axi_base_026,
            simulate_3d_grazing_raw,
        ):
            h.update(inspect.getsource(fn).encode())
        _PHYSICS_SHA_CACHE = h.hexdigest()[:16]
    return _PHYSICS_SHA_CACHE


def _cache_key(tag: str, payload: dict) -> Path:
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    h = hashlib.sha256(get_physics_cache_sha().encode() + blob).hexdigest()[:16]
    return CACHE_DIR / f"{tag}_{h}.pkl"


def relax_axi_base_026(
    nx: int, nr: int, pr_o2: float | None, *,
    kij12: float = 0.0, dY_film: float = 0.14,
    Arxn: float = ARXN_DEF, theta_a: float = THETA_A_DEF, n_rxn: float = 0.50,
    T_in0: float = T_IN_DEF, M_c: float = M_C_DEF, Re: float = RE_DEF,
    limiter: str = "van_albada", t_max: float = 1400.0, rhs_tol: float = 1e-9,
    x_stretch: float = 1.35, use_hdiff: bool = True,
) -> dict:
    payload = dict(
        nx=nx, nr=nr, pr_o2=pr_o2, kij12=kij12, dY_film=dY_film,
        Arxn=Arxn, theta_a=theta_a, n_rxn=n_rxn, T_in0=T_in0, M_c=M_c, Re=Re,
        limiter=limiter, t_max=t_max, rhs_tol=rhs_tol, x_stretch=x_stretch, use_hdiff=use_hdiff,
    )
    cp = _cache_key("base", payload)
    if cp.exists():
        with open(cp, "rb") as f:
            return pickle.load(f)

    load_c_grazing_lib()
    eos = make_methalox_eos(pr_o2=pr_o2, kij12=kij12)
    g = e19.build_3d_geom(nx, nr, 1, M_c=M_c, mode="bell_smooth", x_stretch=x_stretch)
    r_in = g["r_bar"][0, :, 0]; dA_1d = g["dA_in"][:, 0]
    Y1_in, Y2_in = make_radial_film_profile(r_in, dA_1d, dY_film=dY_film, r_film=e25.R_FILM_DEF, w_film=e25.W_FILM_DEF)
    in_T0 = np.full(nr, T_in0, dtype=np.float64)
    in_rho0 = np.array(
        [mspr_rho_from_p_T_scalar(P_BAR, T_in0, float(Y1_in[j]), float(Y2_in[j]), eos) for j in range(nr)],
        dtype=np.float64,
    )
    Q_c = mspr_matched_Qc(T_in0, T_B, eos) if Arxn > 0.0 else 0.0

    xc = g["xc"][:, None]
    if Arxn > 0.0:
        s = 0.5 * (1.0 + np.tanh((xc - 0.35) / 0.15))
        burn = np.minimum(Y1_in[None, :] / NU1_DEF, Y2_in[None, :] / NU2_DEF)
        Y1 = Y1_in[None, :] - NU1_DEF * burn * s
        Y2 = Y2_in[None, :] - NU2_DEF * burn * s
        T_0 = T_in0 + (T_B - T_in0) * burn * s
    else:
        Y1 = np.broadcast_to(Y1_in[None, :], (nx, nr)).copy()
        Y2 = np.broadcast_to(Y2_in[None, :], (nx, nr)).copy()
        T_0 = np.full((nx, nr), T_in0, dtype=np.float64)
    p_init = np.where(xc <= L_A, P_BAR, P_BAR * np.maximum(0.18, 1.0 - 0.65 * (xc - L_A) / 0.95))
    r_0 = np.empty((nx, nr), dtype=np.float64)
    e_0 = np.empty((nx, nr), dtype=np.float64)
    for i in range(nx):
        for j in range(nr):
            r_ij = mspr_rho_from_p_T_scalar(float(p_init[i, 0]), float(T_0[i, j]), float(Y1[i, j]), float(Y2[i, j]), eos)
            r_0[i, j] = r_ij
            e_0[i, j] = float(mspr_props_from_rho_T_np(r_ij, float(T_0[i, j]), float(Y1[i, j]), float(Y2[i, j]), eos)["e"])
    u_0 = M_c / (r_0 * (g["Rm"][:, None] ** 2))
    V = g["V"]
    Q = np.zeros((7, nx, nr, 1), dtype=np.float64)
    Q[0] = r_0[:, :, None] * V; Q[1] = (r_0 * u_0)[:, :, None] * V
    Q[4] = (r_0 * (e_0 + 0.5 * u_0 * u_0))[:, :, None] * V
    Q[5] = (r_0 * Y1)[:, :, None] * V; Q[6] = (r_0 * Y2)[:, :, None] * V

    mu = 0.0 if not np.isfinite(Re) else (1.0 / Re)
    k_th = 5.0 * mu / PR_DEF
    D_f = mu / SC_DEF
    lim_id = {"van_leer": 0, "minmod": 1, "van_albada": 2}[limiter]

    kern = GrazingLinerCKernel(
        g, eos, mode="bell_smooth", M_c=M_c, mu=mu, k_th=k_th, D_f=D_f,
        in_T0=in_T0, in_rho0=in_rho0, in_Y1=Y1_in, in_Y2=Y2_in,
        Q_c=Q_c, Arxn=Arxn, theta_a=theta_a, n_rxn=n_rxn,
        outer_wall_noslip=True, cfl=0.28, limiter_id=lim_id, use_hdiff=use_hdiff,
    )
    t_now = 0.0
    rhs = 1e30
    while t_now < t_max - 1e-9:
        t_now, rhs = kern.relax_axi_block(Q, t_now, min(t_max, t_now + 25.0), dt_cap=0.04, rhs_tol=rhs_tol)
        if rhs < rhs_tol:
            break
    base_osc_pct = 0.0
    if rhs >= 1e-6:
        Q_probe = Q.copy()
        t_pr = t_now
        p_probe = []
        for _ in range(50):
            t_pr, _ = kern.relax_axi_block(Q_probe, t_pr, t_pr + 0.20, dt_cap=0.04, rhs_tol=0.0)
            r_p = Q_probe[0, :, :, 0] / V[:, :, 0]
            u_p = Q_probe[1, :, :, 0] / Q_probe[0, :, :, 0]; v_p = Q_probe[2, :, :, 0] / Q_probe[0, :, :, 0]
            e_p = Q_probe[4, :, :, 0] / Q_probe[0, :, :, 0] - 0.5 * (u_p**2 + v_p**2)
            p_p, _, _ = mspr_p_T_c_from_rho_e_np(r_p, e_p, Q_probe[5, :, :, 0] / Q_probe[0, :, :, 0], Q_probe[6, :, :, 0] / Q_probe[0, :, :, 0], eos)
            p_probe.append(float(p_p[min(6, nx - 1), -1]))
        base_osc_pct = 0.5 * (max(p_probe) - min(p_probe)) / P_BAR * 100.0
    diag = kern.get_diag()
    kern.close()

    r2 = Q[0, :, :, 0] / V[:, :, 0]
    u2 = Q[1, :, :, 0] / Q[0, :, :, 0]
    v2 = Q[2, :, :, 0] / Q[0, :, :, 0]
    e2 = Q[4, :, :, 0] / Q[0, :, :, 0] - 0.5 * (u2**2 + v2**2)
    y12 = Q[5, :, :, 0] / Q[0, :, :, 0]
    y22 = Q[6, :, :, 0] / Q[0, :, :, 0]
    p2, T2, c2 = mspr_p_T_c_from_rho_e_np(r2, e2, y12, y22, eos)

    mid = (g["xc"] >= 0.40) & (g["xc"] <= 1.35)
    ch = g["xc"] <= L_A
    out = dict(
        rho=r2, u=u2, v=v2, e=e2, y1=y12, y2=y22, p=p2, T=T2, c=c2,
        eos=eos, in_T0=in_T0, in_rho0=in_rho0, Y1_in=Y1_in, Y2_in=Y2_in,
        Q_c=Q_c, Arxn=Arxn, theta_a=theta_a, n_rxn=n_rxn, M_c=M_c, Re=Re,
        limiter=limiter, x_stretch=x_stretch, use_hdiff=use_hdiff,
        nx=nx, nr=nr, dY_film=dY_film, pr_o2=pr_o2, kij12=kij12,
        rhs_final=float(rhs), t_relax=float(t_now), base_osc_pct=float(base_osc_pct),
        diag=diag,
        p_face_base=float(np.sum(p2[0, :] * dA_1d) / np.sum(dA_1d)),
        T_core=float(np.mean(T2[mid, 0])), T_wall=float(np.mean(T2[mid, -1])),
        c_core=float(np.mean(c2[mid, 0])), c_wall=float(np.mean(c2[mid, -1])),
        c_ch_mean=float(np.sum(c2[ch, :] * V[ch, :, 0]) / np.sum(V[ch, :, 0])),
    )
    with open(cp, "wb") as f:
        pickle.dump(out, f)
    return out


def simulate_3d_grazing_raw(
    base: dict | None, *,
    nx: int, nr: int, nth: int, mode: str = "bell_smooth", x_stretch: float = 1.35,
    eos: dict | None = None,
    init_type: str = "spin_1T", A0: float = 1e-4,
    t_end: float = 40.0, dt_samp: float = 0.10, cfl: float = 0.28, fixed_dt: float = -1.0,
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
    u_prof_spec: tuple | None = None, L_periodic: float = 3.0, kx_init: float = 0.0,
    Re: float = RE_DEF, cache_tag: str = "sim",
) -> dict:
    """Run one 3D simulation with GrazingLinerCKernel and cache RAW modal/diagnostic traces."""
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
                     base["M_c"], base["Arxn"], base["n_rxn"], base["limiter"],
                     base["use_hdiff"], round(base["rhs_final"], 14)) if base is not None else None,
            nx=nx, nr=nr, nth=nth, mode=mode, x_stretch=x_stretch,
            eos_id=(eos["is_ideal"], eos["pr_o2"], float(eos["K"][0, 1]), float(eos["M"][0]), float(eos["Tc"][2])),
            init_type=init_type, A0=A0, t_end=t_end, dt_samp=dt_samp, cfl=cfl, fixed_dt=fixed_dt,
            outer_wall_noslip=outer_wall_noslip, n_baffles=n_baffles, baffle_noslip=baffle_noslip,
            cav_spec=cav_spec, feed_psi=feed_psi, feed_tau=feed_tau, feed_nl=feed_nl,
            liner_spec=liner_spec, noise_sigma=noise_sigma, noise_seed=noise_seed,
            noise_t_off=noise_t_off, dW_tag=dW_tag, limiter=limiter, use_hdiff=use_hdiff,
            track_open_budget=track_open_budget, check_cons=check_cons,
            T_uniform=T_uniform, Y_uniform=Y_uniform, L_periodic=L_periodic,
            kx_init=kx_init, u_prof_spec=u_prof_spec,
            Re=Re if np.isfinite(Re) else "inf",
        )
        cp = _cache_key(cache_tag, payload)
        if cp.exists():
            with open(cp, "rb") as f:
                return pickle.load(f)

    load_c_grazing_lib()
    if mode == "periodic_cyl":
        g = build_periodic_cyl_geom(nx, nr, nth, L_tot=L_periodic)
        kern_mode = "periodic_bump"  # periodic axial BCs in C99 kernel
    else:
        M_geom = base["M_c"] if base is not None else M_C_DEF
        g = e19.build_3d_geom(nx, nr, nth, M_c=M_geom, mode=mode, x_stretch=x_stretch)
        kern_mode = mode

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
        if u_prof_spec is not None:
            r_1d = r_bar[0, :, 0]
            if u_prof_spec[0] == "unif":
                u_r = np.full_like(r_1d, float(u_prof_spec[1]))
            elif u_prof_spec[0] == "shear":
                u_r = float(u_prof_spec[1]) * (1.0 - r_1d ** float(u_prof_spec[2]))
            else:
                raise ValueError(u_prof_spec)
            u0 = np.broadcast_to(u_r[None, :, None], (nx, nr, nth)).copy()
        else:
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
    xc_3 = g["xc"][:, None, None]
    dp = np.zeros((nx, nr, nth), dtype=np.float64)
    du_p = np.zeros((nx, nr, nth), dtype=np.float64)
    dv_p = np.zeros((nx, nr, nth), dtype=np.float64)
    dw_p = np.zeros((nx, nr, nth), dtype=np.float64)
    if A0 != 0.0 and init_type != "none":
        if init_type == "stand_1T":
            dp = A0 * P_BAR * j1(S11 * r_n) * np.cos(th) * ch_w
        elif init_type == "spin_1T":
            dp = A0 * P_BAR * j1(S11 * r_n) * np.cos(th) * ch_w
            dw_p = (A0 * P_BAR / (r0 * c0)) * (j1(S11 * r_n) / np.maximum(S11 * r_n, 1e-6)) * np.cos(th) * ch_w
        elif init_type == "mode_1R":
            dp = A0 * P_BAR * j0(S02 * r_n) * np.ones_like(th) * ch_w
        elif init_type == "mode_1T1L":
            L_dom = float(g["L_tot"]) if mode in ("closed", "quiescent") else L_A
            dp = A0 * P_BAR * j1(S11 * r_n) * np.cos(th) * np.cos(np.pi * xc_3 / L_dom) * ch_w
        elif init_type == "trav_helical":
            # Exact travelling helical eigenmode exp(i*(w*t - kx*x - theta)) in periodic cylinder!
            # Rigid-wall Bessel dispersion: Om = c0 * sqrt(S11^2 + kx^2), w = Om + kx*u0
            kx_v = float(kx_init)
            Om_v = c0 * np.sqrt(S11**2 + kx_v**2)
            phase = -kx_v * xc_3 - th
            J1 = j1(S11 * r_n)
            # p' = A0*P_BAR * J1 * cos(phase)
            # u' = (kx / (r0*Om)) * p'
            # w' = (1 / (r0*Om*r)) * p'
            # v' = -(1 / (r0*Om)) * d(J1)/dr * sin(phase)  (from i*Om*v = -dp/dr)
            dJ1 = S11 * (j0(S11 * r_n) - J1 / np.maximum(S11 * r_n, 1e-6))
            dp = A0 * P_BAR * J1 * np.cos(phase)
            du_p = (kx_v / (r0 * Om_v)) * dp
            dw_p = (1.0 / (r0 * Om_v * np.maximum(r_bar, 1e-6))) * dp
            dv_p = -(A0 * P_BAR / (r0 * Om_v)) * dJ1 * np.sin(phase)
        elif init_type == "wavy_test":
            dp = A0 * P_BAR * (0.6 * j1(S11 * r_n) * np.cos(th) + 0.4 * np.sin(2.0 * np.pi * xc_3 / g["L_tot"]))
            du_p = 0.05 * np.cos(2.0 * np.pi * xc_3 / g["L_tot"])
            dw_p = 0.04 * r_n
            y10 = np.broadcast_to(np.clip(0.20 + 0.12 * (r_n - 0.5) + 0.04 * np.cos(th), 0.05, 0.45), (nx, nr, nth)).copy()
            y20 = np.broadcast_to(np.clip(0.65 - 0.12 * (r_n - 0.5), 0.25, 0.80), (nx, nr, nth)).copy()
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
    un = u0 + du_p; vn = v0 + dv_p; wn = w0 + dw_p
    Q = np.zeros((7, nx, nr, nth), dtype=np.float64)
    Q[0] = rn * V; Q[1] = rn * un * V; Q[2] = rn * vn * V; Q[3] = rn * wn * r_bar * V
    Q[4] = rn * (en + 0.5 * (un**2 + vn**2 + wn**2)) * V
    Q[5] = rn * y10 * V; Q[6] = rn * y20 * V

    b_tf, b_sz = e25._build_baffles(g, n_baffles) if n_baffles > 0 else (None, None)
    cav_list = e25._build_cavities(g, cav_spec) if cav_spec else []
    cav_Pc = np.zeros(len(cav_list), dtype=np.float64) if cav_list else None
    cav_qt = np.zeros(len(cav_list), dtype=np.float64) if cav_list else None
    feed_cfg = dict(psi=float(feed_psi), tau_inj=float(feed_tau), nonlinear=bool(feed_nl),
                    check_valve=True, p_face_base=p_face_base) if feed_psi is not None else None
    liner_cfg = _build_grazing_liner_cfg(g, liner_spec, base=base)
    L_state = None
    if liner_cfg is not None:
        L_state = np.zeros((5, nx, nth), dtype=np.float64)
        rW = r0[:, nr - 1, :]; eW = e0[:, nr - 1, :]; y1W = y10[:, nr - 1, :]; y2W = y20[:, nr - 1, :]
        L_state[0] = rW; L_state[1] = rW * eW; L_state[2] = rW * y1W; L_state[3] = rW * y2W
        L_state[4] = 0.0

    noise_cfg = None
    if noise_sigma > 0.0 or dW_override is not None:
        wf_x, nbasis = e25._build_noise_basis(g)
        noise_cfg = dict(sigma=float(noise_sigma), t_off=float(noise_t_off), wf_noise=wf_x, basis=nbasis)

    mu = 0.0 if not np.isfinite(Re) else (1.0 / Re)
    k_th = (1.25 * 4.0) * mu / PR_DEF
    D_f = mu / SC_DEF
    lim_id = {"van_leer": 0, "minmod": 1, "van_albada": 2}[limiter]

    kern = GrazingLinerCKernel(
        g, eos, mode=kern_mode, M_c=M_c, mu=mu, k_th=k_th, D_f=D_f,
        in_T0=in_T0, in_rho0=in_rho0, in_Y1=in_Y1, in_Y2=in_Y2,
        Q_c=Q_c, Arxn=Arxn, theta_a=theta_a, n_rxn=n_rxn,
        outer_wall_noslip=outer_wall_noslip,
        baffle_th_face=b_tf, baffle_slope_zero=b_sz, baffle_noslip=baffle_noslip,
        cavs=cav_list, p_in_base=p_in_base, feed_cfg=feed_cfg,
        liner_cfg=liner_cfg, noise_cfg=noise_cfg,
        cfl=cfl, track_open_budget=track_open_budget,
        limiter_id=lim_id, use_hdiff=use_hdiff,
    )
    kern.reset_diag()

    # Orthonormal modal projection weights
    V_ch_3 = V * ch_w
    V_ch_tot = float(np.sum(V_ch_3) * nth)
    w_cos1 = j1(S11 * r_n) * np.cos(th)
    w_sin1 = j1(S11 * r_n) * np.sin(th)
    w_1R = j0(S02 * r_n) * np.ones_like(th)
    w_cos2 = jv(2, S21 * r_n) * np.cos(2.0 * th)
    w_sin2 = jv(2, S21 * r_n) * np.sin(2.0 * th)
    L_dom_p = float(g["L_tot"]) if mode in ("closed", "quiescent", "periodic_cyl") else L_A
    cos_1L = np.cos(np.pi * xc_3 / L_dom_p)
    w_1T1L_c = w_cos1 * cos_1L
    w_1T1L_s = w_sin1 * cos_1L
    # Travelling helical projection for periodic cylinder
    kx_p = float(kx_init) if kx_init != 0.0 else (2.0 * np.pi / L_dom_p)
    w_hel_re = j1(S11 * r_n) * np.cos(-kx_p * xc_3 - th)
    w_hel_im = j1(S11 * r_n) * np.sin(-kx_p * xc_3 - th)

    def _norm(w_arr):
        return float(np.sum(V_ch_3 * w_arr * w_arr))

    n_1T = _norm(w_cos1); n_1R = _norm(w_1R); n_2T = _norm(w_cos2)
    n_1T1L = _norm(w_1T1L_c); n_hel = _norm(w_hel_re)

    init_cons = kern.invariants(Q, L_state)
    max_cons_err = np.zeros(4, dtype=np.float64)
    cum_open_flux = np.zeros(3, dtype=np.float64) if track_open_budget else None

    rng = np.random.default_rng(noise_seed) if (noise_sigma > 0.0 and dW_override is None) else None
    dW_idx = 0
    t_now = 0.0
    m_inj = M_c
    total_steps = 0

    t_list, rms_list, k0_list = [], [], []
    a1T_c, a1T_s, a1R_l, a2T_l = [], [], [], []
    a1T1L_c, a1T1L_s, ahel_re, ahel_im = [], [], [], []
    qL_rms_l = []
    pmax_all, Tmax_all = 0.0, 0.0

    def _record(t_v):
        nonlocal pmax_all, Tmax_all
        rho_c = Q[0] / V
        u_c = Q[1] / Q[0]; v_c = Q[2] / Q[0]; w_c = Q[3] / (Q[0] * r_bar)
        e_c = Q[4] / Q[0] - 0.5 * (u_c**2 + v_c**2 + w_c**2)
        p_c, T_c, _ = mspr_p_T_c_from_rho_e_np(rho_c, e_c, Q[5] / Q[0], Q[6] / Q[0], eos)
        dp_c = p_c - p0
        t_list.append(float(t_v))
        rms_list.append(float(np.sqrt(np.sum(V_ch_3 * dp_c * dp_c) / V_ch_tot) / P_BAR))
        k0_list.append(float(np.sum(V_ch_3 * dp_c) / (V_ch_tot * P_BAR)))
        a1T_c.append(float(np.sum(V_ch_3 * dp_c * w_cos1) / (n_1T * P_BAR)))
        a1T_s.append(float(np.sum(V_ch_3 * dp_c * w_sin1) / (n_1T * P_BAR)))
        a1R_l.append(float(np.sum(V_ch_3 * dp_c * w_1R) / (n_1R * P_BAR)))
        c2c = float(np.sum(V_ch_3 * dp_c * w_cos2) / (n_2T * P_BAR))
        c2s = float(np.sum(V_ch_3 * dp_c * w_sin2) / (n_2T * P_BAR))
        a2T_l.append(float(math.hypot(c2c, c2s)))
        a1T1L_c.append(float(np.sum(V_ch_3 * dp_c * w_1T1L_c) / (n_1T1L * P_BAR)))
        a1T1L_s.append(float(np.sum(V_ch_3 * dp_c * w_1T1L_s) / (n_1T1L * P_BAR)))
        ahel_re.append(float(np.sum(V_ch_3 * dp_c * w_hel_re) / (n_hel * P_BAR)))
        ahel_im.append(float(np.sum(V_ch_3 * dp_c * w_hel_im) / (n_hel * P_BAR)))
        if L_state is not None and liner_cfg is not None:
            m_act = liner_cfg["mask"].astype(bool)
            qL_rms_l.append(float(np.sqrt(np.mean(L_state[4, m_act, :] ** 2))) if np.any(m_act) else 0.0)
        else:
            qL_rms_l.append(0.0)
        pmax_all = max(pmax_all, float(np.max(p_c)) / P_BAR)
        Tmax_all = max(Tmax_all, float(np.max(T_c)))

    _record(0.0)
    n_samp = max(1, int(round(t_end / dt_samp)))
    for isamp in range(1, n_samp + 1):
        t_tgt = min(isamp * dt_samp, t_end)
        dW_blk = None
        if dW_override is not None:
            dW_blk = dW_override
        elif rng is not None:
            if fixed_dt > 0.0:
                n_sub = max(1, int(round((t_tgt - t_now) / fixed_dt)))
                dt_use = (t_tgt - t_now) / n_sub
            else:
                dt_est = 1.0 / max(kern.max_inv_dt(Q, L_state), 1e-12)
                dt_step = min(0.90 * dt_est, 0.0012)
                n_sub = max(1, int(math.ceil((t_tgt - t_now) / dt_step)))
                dt_use = (t_tgt - t_now) / n_sub
            dW_blk = np.ascontiguousarray(rng.standard_normal((n_sub, 6)) * math.sqrt(dt_use), dtype=np.float64)
            dW_idx = 0
            t_now, m_inj, st, dW_idx = kern.advance_block(
                Q, cav_Pc, cav_qt, m_inj, L_state,
                t_now, t_tgt, fixed_dt=dt_use,
                dW_block=dW_blk, dW_idx=dW_idx,
                check_cons=check_cons, init_cons=init_cons, max_cons_err=max_cons_err,
                cum_open_flux=cum_open_flux,
            )
            total_steps += st
            _record(t_now)
            continue

        t_now, m_inj, st, dW_idx = kern.advance_block(
            Q, cav_Pc, cav_qt, m_inj, L_state,
            t_now, t_tgt, fixed_dt=fixed_dt,
            dW_block=dW_blk, dW_idx=dW_idx,
            check_cons=check_cons, init_cons=init_cons, max_cons_err=max_cons_err,
            cum_open_flux=cum_open_flux,
        )
        total_steps += st
        _record(t_now)

    end_cons = kern.invariants(Q, L_state)
    diag = kern.get_diag()
    cfl_hits = kern.get_cfl_hits()
    kern.close()

    open_budget = None
    if track_open_budget and cum_open_flux is not None:
        m_rel = abs((end_cons[0] - init_cons[0]) - cum_open_flux[0]) / max(abs(init_cons[0]), 1e-12)
        E_rel = abs((end_cons[2] - init_cons[2]) - cum_open_flux[1]) / max(abs(init_cons[2]), 1e-12)
        Lz_dep = float(cum_open_flux[2])
        Lz_bal = abs((end_cons[1] - init_cons[1]) + Lz_dep) / max(abs(init_cons[1]), 1e-12)
        open_budget = dict(
            mass_rel_err=float(m_rel), energy_rel_err=float(E_rel),
            Lz_init=float(init_cons[1]), Lz_end=float(end_cons[1]),
            Lz_liner_departed=Lz_dep, Lz_balance_rel_err=float(Lz_bal),
        )

    out = dict(
        t=np.array(t_list), rms=np.array(rms_list), k0=np.array(k0_list),
        a1T_c=np.array(a1T_c), a1T_s=np.array(a1T_s),
        a1R=np.array(a1R_l), a2T=np.array(a2T_l),
        a1T1L_c=np.array(a1T1L_c), a1T1L_s=np.array(a1T1L_s),
        ahel_re=np.array(ahel_re), ahel_im=np.array(ahel_im),
        qL_rms=np.array(qL_rms_l),
        pmax_pbar=float(pmax_all), Tmax=float(Tmax_all),
        steps=int(total_steps), diag=diag, cfl_guard_hits=int(cfl_hits),
        max_cons_err=max_cons_err.tolist(), open_budget=open_budget,
    )
    if use_cache:
        with open(cp, "wb") as f:
            pickle.dump(out, f)
    return out


def fit_complex_helical_mode(t: np.ndarray, re: np.ndarray, im: np.ndarray, t_lo: float, t_hi: float) -> dict:
    """Fit single complex exponential z(t) = A * exp((alpha + i*omega)*t) cleanly."""
    sel = (t >= t_lo) & (t <= t_hi)
    tt = t[sel] - t[sel][0]
    z = re[sel] + 1j * im[sel]
    amp = np.abs(z)
    valid = amp > 1e-14
    tt = tt[valid]; z = z[valid]; amp = amp[valid]
    slope_a, b_a = np.polyfit(tt, np.log(amp), 1)
    phi = np.unwrap(np.angle(z))
    slope_w, b_w = np.polyfit(tt, phi, 1)
    pred = np.exp(b_a + slope_a * tt + 1j * (b_w + slope_w * tt))
    ss_res = float(np.sum(np.abs(z - pred) ** 2))
    ss_tot = float(np.sum(np.abs(z - np.mean(z)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    return dict(alpha=float(slope_a), omega=float(abs(slope_w)), r2=float(r2))


# =============================================================================
# 3. Exp 1: Exact Reduction, 10-Config Parity, Conservation, IM/PB & 3D PDE
# =============================================================================

def _autocorr_trend_stats(t: np.ndarray, y: np.ndarray, block_len: int = 32, n_boot: int = 2000) -> dict:
    """Autocorrelation-corrected trend test (integrated tau_int / N_eff + moving-block bootstrap)."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    dt = float(t[1] - t[0]) if n > 1 else 0.25
    t_c = t - np.mean(t)
    slope = float(np.sum(t_c * (y - np.mean(y))) / max(np.sum(t_c * t_c), 1e-30))
    resid = (y - np.mean(y)) - slope * t_c
    # Bartlett-windowed integrated autocorrelation time tau_int (in physical time units)
    var_r = float(np.var(resid))
    if var_r < 1e-30 or n < 10:
        return dict(slope=slope, tau_int=dt, n_eff=float(n), neff_p=1.0, mbb_p=1.0)
    r_cent = resid - np.mean(resid)
    max_lag = min(n // 3, 80)
    acf = np.array([
        float(np.dot(r_cent[:n - lag], r_cent[lag:]) / (n * var_r))
        for lag in range(1, max_lag + 1)
    ])
    # Positive-sequence / Bartlett cutoff at first negative pair
    sum_rho = 0.0
    for k_lag in range(len(acf)):
        if acf[k_lag] <= 0.0:
            break
        sum_rho += acf[k_lag]
    tau_samples = max(1.0, 1.0 + 2.0 * sum_rho)
    tau_int = float(tau_samples * dt)
    n_eff = max(3.0, float(n / tau_samples))
    # Effective-N t-statistic for OLS slope
    sxx = float(np.sum(t_c * t_c))
    se_ols = math.sqrt(max(float(np.sum(resid * resid)) / max(n - 2, 1), 1e-30) / max(sxx, 1e-30))
    se_eff = se_ols * math.sqrt(tau_samples)
    t_eff = abs(slope) / max(se_eff, 1e-30)
    from scipy.stats import t as t_dist
    neff_p = float(2.0 * t_dist.sf(t_eff, df=max(n_eff - 2.0, 1.0)))
    # Deterministic moving-block bootstrap under null (block-resample detrended residuals)
    rng_mbb = np.random.default_rng(202604)
    L = min(max(4, block_len), max(4, n // 3))
    n_blk = int(math.ceil(n / L))
    n_starts = max(1, n - L + 1)
    starts = rng_mbb.integers(0, n_starts, size=(n_boot, n_blk))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(n_boot, -1)[:, :n]
    y_boot = resid[idx]
    y_boot -= np.mean(y_boot, axis=1, keepdims=True)
    slopes_b = (y_boot @ t_c) / max(sxx, 1e-30)
    mbb_p = float((np.sum(np.abs(slopes_b) >= abs(slope)) + 1.0) / (n_boot + 1.0))
    return dict(slope=slope, tau_int=tau_int, n_eff=float(n_eff), neff_p=neff_p, mbb_p=mbb_p)


def _cyl_graz_worker(args):
    nm, kw = args
    tr = simulate_3d_grazing_raw(None, **kw)
    t_end = float(kw["t_end"])
    if kw["init_type"] == "trav_helical":
        fit = fit_complex_helical_mode(tr["t"], tr["ahel_re"], tr["ahel_im"], 1.0, min(14.0, t_end - 0.5))
        wins = {}
        for wlbl, t0, t1 in (("w_1_14", 1.0, 14.0), ("w_1_7", 1.0, 7.0), ("w_4_14", 4.0, 14.0), ("w_7_14p5", 7.0, 14.5)):
            wins[wlbl] = fit_complex_helical_mode(tr["t"], tr["ahel_re"], tr["ahel_im"], t0, min(t1, t_end))
        mp2 = e25.fit_matrix_pencil(tr["t"], tr["ahel_re"], 1.0, min(14.5, t_end), max_pairs=2, w_min=0.8, w_max=3.8)
        fit["windows"] = wins
        fit["mp2_alpha"] = float(mp2["alpha"])
        fit["mp2_omega"] = float(mp2["omega"])
        fit["mp2_r2"] = float(mp2["r2"])
    else:
        mp = e25.fit_matrix_pencil(tr["t"], tr["a1T_c"], 1.5, min(14.0, t_end - 0.5), max_pairs=2, w_min=0.5, w_max=3.5)
        fit = dict(alpha=float(mp["alpha"]), omega=float(mp["omega"]), r2=float(mp["r2"]))
    return nm, fit, tr["diag"]


def run_exp1() -> dict:
    print(f"Entry 026 | KERNEL_SHA={get_kernel_sha()} | PHYSICS_CACHE_SHA={get_physics_cache_sha()}", flush=True)
    print("\n=== Exp 1: Entry 025 Reduction, 10-Config Grazing Parity, Conservation & Ingard-Myers / Pridmore-Brown ===", flush=True)
    load_c_grazing_lib()

    # 1A. Bit-exact reduction to Entry 025 + 10-Config Pure-NumPy Grazing RHS Parity
    rng = np.random.default_rng(2026)
    cfgs = [
        ("01_e025_reduction",    "bell_smooth", 10, 6, 8, 2.0, 0.10, 2, True,  True,  False, False, False, 0.0,  0.0),
        ("02_graz_res_only",     "bell_smooth", 10, 6, 8, 2.0, 0.10, 2, True,  True,  False, False, False, 0.35, 0.0),
        ("03_graz_washout",      "bell_smooth", 10, 6, 8, 2.0, 0.10, 2, True,  True,  False, False, False, 0.35, 35.0),
        ("04_3zone_graz_hub",    "bell_smooth", 10, 6, 8, 2.0, 0.00, 2, True,  True,  True,  True,  False, 0.45, 40.0),
        ("05_full_stack_vl",     "bell_smooth", 10, 6, 8, 2.0, 0.10, 0, True,  True,  True,  True,  True,  0.35, 35.0),
        ("06_full_stack_mm",     "bell_smooth", 10, 6, 8, 2.0, 0.00, 1, True,  True,  True,  True,  True,  0.50, 50.0),
        ("07_periodic_cyl_graz", "periodic_cyl", 12, 6, 8, 2.0, 0.00, 2, False, True,  False, False, False, 0.35, 35.0),
        ("08_ideal_graz_hub",    "bell_smooth", 10, 6, 8, None, 0.00, 2, True,  True,  True,  True,  False, 0.35, 35.0),
        ("09_wavy_graz_liner",   "periodic_bump", 10, 6, 8, 2.0, 0.10, 2, False, True,  False, False, False, 0.35, 35.0),
        ("10_closed_no_hdiff",   "closed",      10, 6, 8, 2.0, 0.00, 2, True,  True,  False, False, False, 0.35, 35.0),
    ]
    parity_cases = {}
    max_par = 0.0
    e025_red = {}
    for (cname, md, nxp, nrp, nthp, pr_v, k12, lim_id, ow_ns, use_lin, use_cav, use_feed, use_baf, g_cr, g_bl) in cfgs:
        gp = build_periodic_cyl_geom(nxp, nrp, nthp, L_tot=3.0) if md == "periodic_cyl" else e19.build_3d_geom(
            nxp, nrp, nthp, mode=md, x_stretch=1.2 if md == "bell_smooth" else 0.0
        )
        k_md = "periodic_bump" if md == "periodic_cyl" else md
        eos_p = make_methalox_eos(pr_o2=pr_v, kij12=k12)
        rho = 1.15 + 0.15 * rng.standard_normal((nxp, nrp, nthp))
        u = 0.14 + 0.06 * rng.standard_normal((nxp, nrp, nthp))
        v = 0.02 * rng.standard_normal((nxp, nrp, nthp))
        w = 0.03 * rng.standard_normal((nxp, nrp, nthp))
        T = 0.56 + 0.05 * rng.standard_normal((nxp, nrp, nthp))
        y1 = np.clip(0.20 + 0.04 * rng.standard_normal((nxp, nrp, nthp)), 0.02, 0.88)
        y2 = np.clip(0.50 + 0.04 * rng.standard_normal((nxp, nrp, nthp)), 0.02, 0.94 - y1)
        pr = mspr_props_from_rho_T_np(rho, T, y1, y2, eos_p)
        Vp = gp["V"]; rbp = gp["r_bar"]
        Qp = np.ascontiguousarray(np.stack([
            rho * Vp, rho * u * Vp, rho * v * Vp, rho * w * rbp * Vp,
            rho * (pr["e"] + 0.5 * (u**2 + v**2 + w**2)) * Vp, rho * y1 * Vp, rho * y2 * Vp,
        ], axis=0))
        in_T0 = np.full(nrp, 0.36); in_r0 = np.full(nrp, 5.2)
        in_Y1 = np.full(nrp, 0.20); in_Y2 = np.full(nrp, 0.80)
        b_tf, b_sz = e25._build_baffles(gp, 5) if use_baf else (None, None)
        cavs = e25._build_cavities(gp, [dict(r_lo=0.0, r_hi=0.30, beta=0.0035, wH=3.2, xiH=0.18, sigma_o=0.06, cd_coeff=1.0, n_cav=1, sector_clip=False)]) if use_cav else []
        cPc = np.array([0.01]) if cavs else None
        cqt = np.array([-0.005]) if cavs else None
        fcfg = dict(psi=0.30, tau_inj=0.35, nonlinear=True, check_valve=True, p_face_base=P_BAR) if use_feed else None
        lspec = dict(bands=[
            dict(x_lo=0.10, x_hi=0.45, sig=0.01, ell_plate=0.04, ell_end=0.04, h=0.025, RL=0.080, CdL=1.0),
            dict(x_lo=0.45, x_hi=1.05, sig=0.01, ell_plate=0.04, ell_end=0.04, h=0.042, RL=0.075, CdL=1.0),
            dict(x_lo=1.05, x_hi=1.45, sig=0.01, ell_plate=0.04, ell_end=0.04, h=0.025, RL=0.080, CdL=1.0),
        ], graz_cr=g_cr, graz_beta_l=g_bl) if (cname == "04_3zone_graz_hub") else (
            dict(x_lo=0.10, x_hi=2.50, sig=0.01, ell=0.08, h=0.042, RL=0.085, CdL=1.0, graz_cr=g_cr, graz_beta_l=g_bl)
        )
        lcfg = _build_grazing_liner_cfg(gp, lspec) if use_lin else None
        Ls = None
        if lcfg is not None:
            Ls = np.zeros((5, nxp, nthp), dtype=np.float64)
            Ls[0] = 1.15; Ls[1] = 1.15 * 2.15; Ls[2] = 1.15 * 0.20; Ls[3] = 1.15 * 0.50
            Ls[4] = 0.02 * rng.standard_normal((nxp, nthp))
        uhd = (cname != "10_closed_no_hdiff")
        kw_k = dict(
            mode=k_md, M_c=0.12, mu=5e-4, k_th=6e-4, D_f=6e-4,
            in_T0=in_T0, in_rho0=in_r0, in_Y1=in_Y1, in_Y2=in_Y2,
            Q_c=1.6, Arxn=8.0, theta_a=3.5, n_rxn=0.5, outer_wall_noslip=ow_ns,
            baffle_th_face=b_tf, baffle_slope_zero=b_sz, baffle_noslip=use_baf,
            cavs=cavs, feed_cfg=fcfg, liner_cfg=lcfg, cfl=0.28, limiter_id=lim_id, use_hdiff=uhd,
        )
        kc = GrazingLinerCKernel(gp, eos_p, **kw_k)
        rc, dPc_c, dqt_c, dm_c, dL_c, _ = kc.compute_rhs(Qp, cPc, cqt, 0.11, Ls)
        dt_c = kc.max_inv_dt(Qp, Ls)
        kc.close()

        if cname == "01_e025_reduction":
            k25 = mw.MultiLinerCKernel(gp, eos_p, **kw_k)
            r25, _, _, _, dL25, _ = k25.compute_rhs(Qp, cPc, cqt, 0.11, Ls)
            dt25 = k25.max_inv_dt(Qp, Ls)
            k25.close()
            e025_red = dict(
                dQ_max=float(np.max(np.abs(rc - r25))),
                dL_max=float(np.max(np.abs(dL_c - dL25))),
                inv_dt_diff=float(abs(dt_c - dt25)),
            )

        rn, dPc_n, dqt_n, dm_n, dL_n = compute_rhs_grazing_numpy(
            Qp, gp, eos_p, mode=k_md, M_c=0.12, mu=5e-4, k_th=6e-4, D_f=6e-4,
            in_T0=in_T0, in_rho0=in_r0, in_Y1=in_Y1, in_Y2=in_Y2,
            Q_c=1.6, Arxn=8.0, theta_a=3.5, n_rxn=0.5, outer_wall_noslip=ow_ns,
            baffle_th_face=b_tf, baffle_slope_zero=b_sz, baffle_noslip=use_baf,
            cavs=cavs, cav_Pc=cPc, cav_qt=cqt, feed_cfg=fcfg, m_inj_now=0.11,
            liner_cfg=lcfg, L_state=Ls, limiter_id=lim_id, use_hdiff=uhd,
        )
        pde_err = float(np.max(np.abs(rc - rn)) / max(float(np.max(np.abs(rn))), 1e-12))
        lin_err = float(np.max(np.abs(dL_c - dL_n)) / max(float(np.max(np.abs(dL_n))), 1e-12)) if dL_c is not None else 0.0
        cav_err = float(max(np.max(np.abs(dPc_c - dPc_n)), np.max(np.abs(dqt_c - dqt_n)))) if dPc_c is not None else 0.0
        feed_err = float(abs(dm_c - dm_n))
        max_par = max(max_par, pde_err, lin_err, cav_err, feed_err)
        parity_cases[cname] = dict(pde_rel=pde_err, liner_rel=lin_err, cav_abs=cav_err, feed_abs=feed_err)

    print(f"  1A E025 Reduction: dQ={e025_red['dQ_max']:.2e}, dL={e025_red['dL_max']:.2e}, inv_dt={e025_red['inv_dt_diff']:.2e}", flush=True)
    print(f"  1A 10-Config Grazing + 3-Zone + Hub RHS Parity max_err = {max_par:.3e}", flush=True)

    # 1B. Closed Wavy-Bell + Active Grazing-Flow Graded Liner + Swirl Conservation
    eos_pr2 = make_methalox_eos(2.0, kij12=0.10)
    ls_wavy = dict(bands=[
        dict(x_lo=0.10, x_hi=0.50, sig=0.01, ell_plate=0.04, ell_end=0.04, h=0.030, RL=0.080, CdL=1.0),
        dict(x_lo=0.50, x_hi=1.05, sig=0.01, ell_plate=0.04, ell_end=0.04, h=0.045, RL=0.075, CdL=1.0),
        dict(x_lo=1.05, x_hi=1.40, sig=0.01, ell_plate=0.04, ell_end=0.04, h=0.030, RL=0.080, CdL=1.0),
    ], graz_cr=GRAZ_CR_DEF, graz_beta_l=GRAZ_BL_DEF)
    tr_wavy = simulate_3d_grazing_raw(
        None, nx=12, nr=8, nth=12, mode="periodic_bump", x_stretch=0.0, eos=eos_pr2,
        init_type="wavy_test", A0=0.03, t_end=0.5, dt_samp=0.1, outer_wall_noslip=False,
        liner_spec=ls_wavy, Re=1000.0, check_cons=True, track_open_budget=True, cache_tag="e1b_wavy_graz",
    )
    ob_w = tr_wavy["open_budget"]
    cons_wavy = dict(
        max_mass_err=float(tr_wavy["max_cons_err"][0]),
        max_Etot_err=float(tr_wavy["max_cons_err"][2]),
        max_Zmix_err=float(tr_wavy["max_cons_err"][3]),
        Lz_liner_departed=float(ob_w["Lz_liner_departed"]),
        Lz_departed_balance_err=float(ob_w["Lz_balance_rel_err"]),
        diag=tr_wavy["diag"],
    )
    print(
        f"  1B Wavy+Grazing-Liner Cons: m={cons_wavy['max_mass_err']:.2e}, E={cons_wavy['max_Etot_err']:.2e}, "
        f"Z={cons_wavy['max_Zmix_err']:.2e}, Lz_bal={cons_wavy['Lz_departed_balance_err']:.2e}",
        flush=True,
    )

    # 1C. Exact Analytical Ingard-Myers vs 1D Radial Chebyshev Pridmore-Brown (1T, 1T1L+, 1T1L-)
    eos_cyl = make_methalox_eos(2.0, kij12=0.0)
    rho_c0 = mspr_rho_from_p_T_scalar(P_BAR, 0.50, NU1_DEF, NU2_DEF, eos_cyl)
    c_c0 = float(mspr_props_from_rho_T_np(rho_c0, 0.50, NU1_DEF, NU2_DEF, eos_cyl)["c"])
    kx_cyl = 2.0 * np.pi / 3.0  # == pi / 1.50
    sig_c, ell_c, RL_c = 0.01, 0.08, 0.090
    w_1T_c = S11 * c_c0
    h_c = sig_c * (c_c0**2) / ((w_1T_c**2) * ell_c)

    im_pb_table = {}
    for M_g in (0.0, 0.15, 0.20, 0.25):
        u_b = M_g * c_c0
        for lbl, kx_v in (("1T", 0.0), ("1T1L_down", +kx_cyl), ("1T1L_up", -kx_cyl)):
            s_im = solve_exact_ingard_myers(1, kx_v, u_b, c_c0, 1.0, sig_c, ell_c, h_c, RL_c, "ingard_myers")[0]
            s_nv = solve_exact_ingard_myers(1, kx_v, u_b, c_c0, 1.0, sig_c, ell_c, h_c, RL_c, "no_vortex_sheet")[0]
            ch_im = solve_cheb_pridmore_brown(
                24, 1, kx_v, lambda r, ub=u_b: np.full_like(r, ub),
                lambda r: np.full_like(r, c_c0), lambda r: np.full_like(r, rho_c0),
                1.0, sig_c, ell_c, h_c, RL_c, "ingard_myers",
            )
            s_ch = ch_im[np.argmin(np.abs(ch_im - s_im))]
            im_pb_table[f"M{int(M_g*100):02d}_{lbl}"] = dict(
                M_g=M_g, kx=kx_v,
                im_alpha=float(s_im.real), im_omega=float(s_im.imag),
                nv_alpha=float(s_nv.real), nv_omega=float(s_nv.imag),
                cheb_err=float(abs(s_ch - s_im)),
            )

    # Finite-thickness no-slip boundary layer convergence to exact Ingard-Myers at M_g = 0.20
    bl_conv = {}
    u_20 = 0.20 * c_c0
    for p_exp in (4, 8, 20, 60):
        row = {}
        for lbl, kx_v in (("1T1L_down", +kx_cyl), ("1T1L_up", -kx_cyl)):
            s_im = solve_exact_ingard_myers(1, kx_v, u_20, c_c0, 1.0, sig_c, ell_c, h_c, RL_c, "ingard_myers")[0]
            ch_pb = solve_cheb_pridmore_brown(
                40, 1, kx_v, lambda r, ub=u_20, p=p_exp: ub * (1.0 - r**p),
                lambda r: np.full_like(r, c_c0), lambda r: np.full_like(r, rho_c0),
                1.0, sig_c, ell_c, h_c, RL_c, "no_vortex_sheet",
            )
            s_pb = ch_pb[np.argmin(np.abs(ch_pb - s_im))]
            row[lbl] = dict(alpha=float(s_pb.real), omega=float(s_pb.imag), im_alpha=float(s_im.real), im_omega=float(s_im.imag))
        bl_conv[f"p{p_exp}"] = row
    max_cheb_err = max(v["cheb_err"] for v in im_pb_table.values())
    asym_im = im_pb_table["M20_1T1L_up"]["im_alpha"] / im_pb_table["M20_1T1L_down"]["im_alpha"]
    print(f"  1C IM vs Cheb PB max_err = {max_cheb_err:.2e} | M=0.20 IM 1T1L up/down asymmetry = {asym_im:.3f}x", flush=True)

    # 1D. 3D C99 Periodic-Axial Supercritical Cylinder PDE Verification (bare-subtracted, multi-window & grid-refined!):
    #     Hardened post Peer Review #23 (C1): nr=20/28/40 + refined low-floor (nx=48, nth=56) + zero-flow Cremer + mirror test
    u_zero = ("unif", 0.0)
    u_unif_20 = ("unif", float(u_20))
    u_unif_m20 = ("unif", -float(u_20))
    u_shear4_20 = ("shear", float(u_20), 4.0)

    ls_cyl_stat = dict(x_lo=-1.0, x_hi=4.0, sig=sig_c, ell=ell_c, h=h_c, RL=RL_c, CdL=0.0)
    ls_cyl_graz = dict(x_lo=-1.0, x_hi=4.0, sig=sig_c, ell_plate=0.04, ell_end=0.04, h=h_c, RL=RL_c, CdL=0.0,
                       graz_cr=GRAZ_CR_DEF, graz_beta_l=GRAZ_BL_DEF)

    cyl_jobs = [
        # Baseline nr=28 (nx=24, nth=40) — cached hits
        ("bare_unif_down",     dict(nx=24, nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, Re=np.inf, cache_tag="e1d_b_ud")),
        ("bare_unif_up",       dict(nx=24, nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=-kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, Re=np.inf, cache_tag="e1d_b_uu")),
        ("lined_unif_down",    dict(nx=24, nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, liner_spec=ls_cyl_stat, Re=np.inf, cache_tag="e1d_l_ud")),
        ("lined_unif_up",      dict(nx=24, nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=-kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, liner_spec=ls_cyl_stat, Re=np.inf, cache_tag="e1d_l_uu")),
        ("bare_sh4_down",      dict(nx=24, nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_shear4_20, Re=np.inf, cache_tag="e1d_b_sd")),
        ("bare_sh4_up",        dict(nx=24, nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=-kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_shear4_20, Re=np.inf, cache_tag="e1d_b_su")),
        ("lined_sh4_down",     dict(nx=24, nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_shear4_20, liner_spec=ls_cyl_stat, Re=np.inf, cache_tag="e1d_l_sd")),
        ("lined_sh4_up",       dict(nx=24, nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=-kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_shear4_20, liner_spec=ls_cyl_stat, Re=np.inf, cache_tag="e1d_l_su")),
        ("bare_1T_M20",        dict(nx=8,  nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="spin_1T",      kx_init=0.0,     A0=1e-4, t_end=16.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, Re=np.inf, cache_tag="e1d_b_1t")),
        ("lined_1T_grazM20",   dict(nx=8,  nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="spin_1T",      kx_init=0.0,     A0=1e-4, t_end=16.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, liner_spec=ls_cyl_graz, Re=np.inf, cache_tag="e1d_l_1tg")),
        # C1 hardening: zero-flow 1T1L Cremer baseline + exact mirror-symmetry check
        ("bare_zero_1T1L",     dict(nx=24, nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_zero, Re=np.inf, cache_tag="e1d_b_z1")),
        ("lined_zero_1T1L",    dict(nx=24, nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_zero, liner_spec=ls_cyl_stat, Re=np.inf, cache_tag="e1d_l_z1")),
        ("lined_unif_mirror",  dict(nx=24, nr=28, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_m20, liner_spec=ls_cyl_stat, Re=np.inf, cache_tag="e1d_l_mir")),
        # C1 radial refinement (nr=20 and nr=40)
        ("bare_unif_down_r20", dict(nx=24, nr=20, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, Re=np.inf, cache_tag="e1d_b_ud20")),
        ("lined_unif_down_r20",dict(nx=24, nr=20, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, liner_spec=ls_cyl_stat, Re=np.inf, cache_tag="e1d_l_ud20")),
        ("bare_unif_up_r20",   dict(nx=24, nr=20, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=-kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, Re=np.inf, cache_tag="e1d_b_uu20")),
        ("lined_unif_up_r20",  dict(nx=24, nr=20, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=-kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, liner_spec=ls_cyl_stat, Re=np.inf, cache_tag="e1d_l_uu20")),
        ("bare_unif_down_r40", dict(nx=24, nr=40, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, Re=np.inf, cache_tag="e1d_b_ud40")),
        ("lined_unif_down_r40",dict(nx=24, nr=40, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, liner_spec=ls_cyl_stat, Re=np.inf, cache_tag="e1d_l_ud40")),
        ("bare_unif_up_r40",   dict(nx=24, nr=40, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=-kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, Re=np.inf, cache_tag="e1d_b_uu40")),
        ("lined_unif_up_r40",  dict(nx=24, nr=40, nth=40, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=-kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, liner_spec=ls_cyl_stat, Re=np.inf, cache_tag="e1d_l_uu40")),
        # C1 axial+azimuthal low-floor refinement (nx=48, nr=28, nth=56) to slash bare numerical damping
        ("bare_unif_down_hi",  dict(nx=48, nr=28, nth=56, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, Re=np.inf, cache_tag="e1d_b_udhi")),
        ("lined_unif_down_hi", dict(nx=48, nr=28, nth=56, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=+kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, liner_spec=ls_cyl_stat, Re=np.inf, cache_tag="e1d_l_udhi")),
        ("bare_unif_up_hi",    dict(nx=48, nr=28, nth=56, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=-kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, Re=np.inf, cache_tag="e1d_b_uuhi")),
        ("lined_unif_up_hi",   dict(nx=48, nr=28, nth=56, mode="periodic_cyl", eos=eos_cyl, init_type="trav_helical", kx_init=-kx_cyl, A0=1e-4, t_end=15.0, dt_samp=0.10, outer_wall_noslip=False, u_prof_spec=u_unif_20, liner_spec=ls_cyl_stat, Re=np.inf, cache_tag="e1d_l_uuhi")),
    ]
    cyl_res = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for nm, fit, dg in ex.map(_cyl_graz_worker, cyl_jobs):
            cyl_res[nm] = dict(**fit, diag=dg)

    # Compare bare-subtracted PDE vs exact IM, NVS & Cheb PB across ALL windows & grids!
    RL_graz_ex = RL_c + GRAZ_CR_DEF * u_20
    ell_graz_ex = 0.04 + 0.04 / (1.0 + GRAZ_BL_DEF * 0.20 * 0.20)
    s_1T_graz_ex = solve_exact_ingard_myers(1, 0.0, u_20, c_c0, 1.0, sig_c, ell_graz_ex, h_c, RL_graz_ex, "ingard_myers")[0]
    pde_checks = {}
    pairs = [
        ("zero_1T1L_cremer",  "lined_zero_1T1L",    "bare_zero_1T1L",     im_pb_table["M00_1T1L_down"]["im_alpha"], im_pb_table["M00_1T1L_down"]["im_omega"], None),
        ("unif_1T1L_down_r20","lined_unif_down_r20","bare_unif_down_r20", im_pb_table["M20_1T1L_down"]["im_alpha"], im_pb_table["M20_1T1L_down"]["im_omega"], im_pb_table["M20_1T1L_down"]["nv_alpha"]),
        ("unif_1T1L_down",    "lined_unif_down",    "bare_unif_down",     im_pb_table["M20_1T1L_down"]["im_alpha"], im_pb_table["M20_1T1L_down"]["im_omega"], im_pb_table["M20_1T1L_down"]["nv_alpha"]),
        ("unif_1T1L_down_r40","lined_unif_down_r40","bare_unif_down_r40", im_pb_table["M20_1T1L_down"]["im_alpha"], im_pb_table["M20_1T1L_down"]["im_omega"], im_pb_table["M20_1T1L_down"]["nv_alpha"]),
        ("unif_1T1L_down_hi", "lined_unif_down_hi", "bare_unif_down_hi",  im_pb_table["M20_1T1L_down"]["im_alpha"], im_pb_table["M20_1T1L_down"]["im_omega"], im_pb_table["M20_1T1L_down"]["nv_alpha"]),
        ("unif_1T1L_up_r20",  "lined_unif_up_r20",  "bare_unif_up_r20",   im_pb_table["M20_1T1L_up"]["im_alpha"],   im_pb_table["M20_1T1L_up"]["im_omega"],   im_pb_table["M20_1T1L_up"]["nv_alpha"]),
        ("unif_1T1L_up",      "lined_unif_up",      "bare_unif_up",       im_pb_table["M20_1T1L_up"]["im_alpha"],   im_pb_table["M20_1T1L_up"]["im_omega"],   im_pb_table["M20_1T1L_up"]["nv_alpha"]),
        ("unif_1T1L_up_r40",  "lined_unif_up_r40",  "bare_unif_up_r40",   im_pb_table["M20_1T1L_up"]["im_alpha"],   im_pb_table["M20_1T1L_up"]["im_omega"],   im_pb_table["M20_1T1L_up"]["nv_alpha"]),
        ("unif_1T1L_up_hi",   "lined_unif_up_hi",   "bare_unif_up_hi",    im_pb_table["M20_1T1L_up"]["im_alpha"],   im_pb_table["M20_1T1L_up"]["im_omega"],   im_pb_table["M20_1T1L_up"]["nv_alpha"]),
        ("sh4_1T1L_down",     "lined_sh4_down",     "bare_sh4_down",      bl_conv["p4"]["1T1L_down"]["alpha"],       bl_conv["p4"]["1T1L_down"]["omega"],       None),
        ("sh4_1T1L_up",       "lined_sh4_up",       "bare_sh4_up",        bl_conv["p4"]["1T1L_up"]["alpha"],         bl_conv["p4"]["1T1L_up"]["omega"],         None),
        ("graz_1T_guess",     "lined_1T_grazM20",   "bare_1T_M20",        float(s_1T_graz_ex.real),                  float(s_1T_graz_ex.imag),                  None),
    ]
    for lbl, lk, bk, a_ex, w_ex, a_nv in pairs:
        a_raw = cyl_res[lk]["alpha"]; a_bare = cyl_res[bk]["alpha"]
        a_sub = a_raw - a_bare
        w_pde = cyl_res[lk]["omega"]
        a_err = 100.0 * abs(a_sub - a_ex) / max(abs(a_ex), 1e-12)
        w_err = 100.0 * abs(w_pde - w_ex) / max(abs(w_ex), 1e-12)
        win_sub = {}
        if "windows" in cyl_res[lk] and "windows" in cyl_res[bk]:
            for wlbl in cyl_res[lk]["windows"]:
                ws_sub = cyl_res[lk]["windows"][wlbl]["alpha"] - cyl_res[bk]["windows"][wlbl]["alpha"]
                im_frac = float((ws_sub - a_nv) / (a_ex - a_nv)) if (a_nv is not None and abs(a_ex - a_nv) > 1e-12) else None
                win_sub[wlbl] = dict(
                    alpha_raw=cyl_res[lk]["windows"][wlbl]["alpha"],
                    alpha_bare=cyl_res[bk]["windows"][wlbl]["alpha"],
                    alpha_sub=float(ws_sub),
                    err_vs_ex_pct=float(100.0 * abs(ws_sub - a_ex) / max(abs(a_ex), 1e-12)),
                    im_frac=im_frac,
                )
        im_frac_main = float((a_sub - a_nv) / (a_ex - a_nv)) if (a_nv is not None and abs(a_ex - a_nv) > 1e-12) else None
        mp2_sub = float(cyl_res[lk]["mp2_alpha"] - cyl_res[bk]["mp2_alpha"]) if "mp2_alpha" in cyl_res[lk] else None
        pde_checks[lbl] = dict(
            alpha_raw=a_raw, alpha_bare=a_bare, alpha_sub=a_sub, alpha_exact=a_ex,
            alpha_nv=a_nv, alpha_sub_err_pct=a_err, omega=w_pde, omega_exact=w_ex, omega_err_pct=w_err,
            im_frac=im_frac_main, windows=win_sub, mp2_alpha_sub=mp2_sub,
            r2=cyl_res[lk]["r2"], diag=cyl_res[lk]["diag"],
        )
        im_s = f", IMfrac[1-14]={im_frac_main:.2f}, IMfrac[7-14.5]={win_sub['w_7_14p5']['im_frac']:.2f}" if (im_frac_main is not None and "w_7_14p5" in win_sub) else ""
        print(
            f"  1D PDE {lbl:18s}: raw={a_raw:+.5f} bare={a_bare:+.5f} sub={a_sub:+.5f} vs Ex=({a_ex:+.5f}, w={w_ex:.4f}) "
            f"[err={a_err:.2f}%{im_s}]",
            flush=True,
        )
    mirror_diff = abs(cyl_res["lined_unif_mirror"]["alpha"] - cyl_res["lined_unif_up"]["alpha"])
    pde_checks["mirror_symmetry_diff"] = float(mirror_diff)
    print(f"  1D PDE mirror symmetry (down@-u0 vs up@+u0): |da| = {mirror_diff:.2e}", flush=True)

    return dict(
        e025_reduction=e025_red,
        rhs_parity_10cfg=dict(max_err=max_par, cases=parity_cases),
        conservation_wavy_grazing=cons_wavy,
        im_vs_cheb_pb=dict(max_cheb_err=max_cheb_err, c_c0=c_c0, rho_c0=rho_c0, table=im_pb_table, bl_conv_M20=bl_conv),
        pde_grazing_checks=pde_checks,
    )


# =============================================================================
# 4. Exp 2, 3 & 4 Parallel Workers & Full Suite
# =============================================================================

def _base_worker(args):
    nm, kw = args
    return nm, relax_axi_base_026(**kw)


def _adapt_tr_for_e25(tr: dict) -> dict:
    """Adapt raw trace keys to Entry 025 extractors without altering cached raw traces."""
    out = dict(tr)
    out["a1c"] = tr["a1T_c"]
    out["a1s"] = tr["a1T_s"]
    out["a1L_c"] = tr["a1T1L_c"]
    out["a1L_s"] = tr["a1T1L_s"]
    out["a2c"] = tr["a2T"]
    out["a2s"] = np.zeros_like(tr["a2T"])
    out["pmax"] = np.array([tr["pmax_pbar"]], dtype=np.float64)
    out["Tmax"] = np.array([tr["Tmax"]], dtype=np.float64)
    out["ray_int"] = np.array([], dtype=np.float64)
    out["ac_en"] = np.array([], dtype=np.float64)
    out["ac_epot"] = np.array([], dtype=np.float64)
    return out


def _sim_worker(args):
    nm, base, kw, post_kind, post_args = args
    tr = simulate_3d_grazing_raw(base, **kw)
    tr_a = _adapt_tr_for_e25(tr)
    if post_kind == "linear":
        mode_k, t_lo, t_hi, max_p = post_args
        if mode_k == "1T1L":
            mp1l = e25.fit_matrix_pencil(tr["t"], tr["a1T1L_c"], t_lo, t_hi, max_pairs=max_p, w_min=1.0, w_max=3.4)
            met = dict(
                alpha=float(mp1l["alpha"]), omega=float(mp1l["omega"]), r2=float(mp1l["r2"]),
                alpha_1pair=float(mp1l["alpha_1pair"]), omega_1pair=float(mp1l["omega_1pair"]),
                branches=mp1l["branches"], steps=int(tr["steps"]), diag=tr["diag"],
            )
        else:
            met = e25.extract_linear_metrics(tr_a, mode_k, t_lo, t_hi, max_pairs=max_p)
            # Hardening m4: compute 5-window x 3-order Matrix-Pencil spread on 1T runs
            if mode_k == "1T" and float(tr["t"][-1]) >= 34.0:
                t_e = float(tr["t"][-1])
                w1t_list = [(4.0, 22.0), (6.0, 24.0), (8.0, 26.0), (10.0, 28.0), (12.0, min(32.0, t_e - 1.0))]
                w1l_list = [(8.0, min(34.0, t_e - 1.0)), (10.0, min(39.0, t_e - 1.0)), (12.0, min(39.0, t_e - 1.0)), (14.0, min(39.0, t_e - 1.0)), (16.0, min(39.0, t_e - 1.0))]
                a1t_vals, a1l_vals = [], []
                for tl, th in w1t_list:
                    for mp_o in (2, 3, 4):
                        mp_r = e25.fit_matrix_pencil(tr["t"], tr["a1T_c"], tl, th, max_pairs=mp_o, w_min=0.9, w_max=2.8)
                        cands = [b for b in mp_r["branches"] if 1.25 <= b["omega"] <= 1.85 and b["alpha"] < 0.05]
                        if cands:
                            a1t_vals.append(max(cands, key=lambda b: b["alpha"])["alpha"])
                for tl, th in w1l_list:
                    for mp_o in (2, 3, 4):
                        mp_r = e25.fit_matrix_pencil(tr["t"], tr["a1T1L_c"], tl, th, max_pairs=mp_o, w_min=1.0, w_max=3.4)
                        cands = [b for b in mp_r["branches"] if 2.00 <= b["omega"] <= 2.75 and b["alpha"] < 0.05]
                        if cands:
                            a1l_vals.append(max(cands, key=lambda b: b["alpha"])["alpha"])
                if a1t_vals:
                    met["win_spread_1T"] = dict(min=float(np.min(a1t_vals)), median=float(np.median(a1t_vals)), max=float(np.max(a1t_vals)), n=len(a1t_vals))
                if a1l_vals:
                    met["win_spread_1T1L"] = dict(min=float(np.min(a1l_vals)), median=float(np.median(a1l_vals)), max=float(np.max(a1l_vals)), n=len(a1l_vals))
        return nm, met, None
    elif post_kind == "nonlinear":
        t_late_lo = post_args[0]
        met = e25.extract_nonlinear_metrics(tr_a, t_late_lo)
        # Add 1T1L late & end amplitudes, AC oscillation metrics, matched-time snapshots & invariant decay rates
        t_arr = tr["t"]
        t_e = float(t_arr[-1])
        a1T_amp = np.hypot(tr["a1T_c"], tr["a1T_s"])
        a1T1L_amp = np.hypot(tr["a1T1L_c"], tr["a1T1L_s"])
        ml = t_arr >= t_late_lo
        me = t_arr >= (t_e - 5.0)
        me10 = t_arr >= (t_e - 10.0)
        met["a1T1L_late_pct"] = float(100.0 * np.mean(a1T1L_amp[ml]))
        met["a1T1L_end_pct"] = float(100.0 * np.mean(a1T1L_amp[me]))
        met["rms_ac_late_pct"] = float(100.0 * np.std(tr["rms"][ml]))
        met["rms_ac_end10_pct"] = float(100.0 * np.std(tr["rms"][me10]))
        met["a1R_ac_late_pct"] = float(100.0 * np.std(tr["a1R"][ml]))
        met["a1R_ac_end10_pct"] = float(100.0 * np.std(tr["a1R"][me10]))
        met["k0_ac_end10_pct"] = float(100.0 * np.std(tr["k0"][me10]))
        # M1: matched-time 5-unit snapshots at t = 20, 40, 55, 80, 110
        snaps = {}
        for ts_v in (20, 40, 55, 80, 110):
            if t_e >= ts_v - 0.1:
                ms = (t_arr >= ts_v - 5.0) & (t_arr <= ts_v + 1e-6)
                if np.any(ms):
                    snaps[f"t{ts_v}"] = dict(
                        rms_pct=float(100.0 * np.mean(tr["rms"][ms])),
                        a1T_pct=float(100.0 * np.mean(a1T_amp[ms])),
                        a1T1L_pct=float(100.0 * np.mean(a1T1L_amp[ms])),
                        a1R_ac_pct=float(100.0 * np.std(tr["a1R"][ms])),
                    )
        met["snapshots"] = snaps
        # M2: invariant 10-unit-binned 1R AC exponential decay rate (for t >= 30)
        b_t, b_v = [], []
        bins_1R_ac = {}
        for b0 in range(20, int(round(t_e)), 10):
            mb = (t_arr >= b0) & (t_arr < b0 + 10.0)
            if np.sum(mb) >= 5:
                sv = float(100.0 * np.std(tr["a1R"][mb]))
                bins_1R_ac[f"b_{b0}_{b0+10}"] = sv
                if b0 >= 30 and sv > 1e-4:
                    b_t.append(b0 + 5.0); b_v.append(math.log(sv))
        met["bins_1R_ac_pct"] = bins_1R_ac
        if len(b_t) >= 3:
            sl_1r, _, rv_1r, _, _ = linregress(b_t, b_v)
            met["alpha_1R_ac_bin"] = float(sl_1r)
            met["r2_1R_ac_bin"] = float(rv_1r ** 2)
        # Smooth sliding-window AC std of a1R (window=2.5 time units) for clean visual envelope on unsteady nr=20 base
        dt_s = float(t_arr[1] - t_arr[0]) if len(t_arr) > 1 else 0.1
        hw = max(3, int(round(1.25 / max(dt_s, 1e-6))))
        a1R_ac_env = np.array([
            100.0 * float(np.std(tr["a1R"][max(0, j - hw):min(len(t_arr), j + hw + 1)]))
            for j in range(len(t_arr))
        ], dtype=np.float64)
        plot_tr = dict(
            t=tr["t"].tolist(), rms_pct=(100.0 * tr["rms"]).tolist(),
            a1T_pct=(100.0 * a1T_amp).tolist(),
            a1T1L_pct=(100.0 * a1T1L_amp).tolist(),
            a1R_pct=(100.0 * np.abs(tr["a1R"])).tolist(),
            a1R_ac_env_pct=a1R_ac_env.tolist(),
        )
        return nm, met, plot_tr
    elif post_kind == "stochastic":
        gw_scale = post_args[0]
        met = e25.extract_stochastic_metrics(tr_a, gamma_w_scale=gw_scale)
        t_arr = tr["t"]
        t_e = float(t_arr[-1])
        m_late = t_arr >= 80.0
        a1T1L_amp = np.hypot(tr["a1T1L_c"], tr["a1T1L_s"])
        met["a1T1L_late_pct"] = float(100.0 * np.mean(a1T1L_amp[m_late]))
        # M7: autocorrelation-corrected trend test (tau_int / N_eff + moving-block bootstrap) on [80, t_end]
        ac_stats = _autocorr_trend_stats(t_arr[m_late], 100.0 * tr["rms"][m_late], block_len=32, n_boot=2000)
        met["autocorr_trend"] = ac_stats
        # 20-unit bin means across full horizon (including [140, 220] for long probes)
        bins_20 = {}
        for b0 in range(20, int(round(t_e)), 20):
            mb = (t_arr >= b0) & (t_arr <= b0 + 20.0)
            if np.any(mb):
                bins_20[f"b_{b0}_{b0+20}"] = float(100.0 * np.mean(tr["rms"][mb]))
        met["bins_20_pct"] = bins_20
        if t_e >= 219.0:
            m140 = t_arr >= 140.0
            met["rms_140_220_pct"] = float(100.0 * np.mean(tr["rms"][m140]))
        return nm, met, None
    raise ValueError(post_kind)


def run_exp2_3_4() -> tuple[dict, dict, dict, dict]:
    # ---- Wave 0: 7 Axisymmetric Smooth-Bell Bases (incl. same-n b48_14_n25 for m3!) ----
    print("\n=== Relaxing 7 Axisymmetric Smooth-Bell Bases (nr=14, 20, 28 + High-Mach Mc=0.20) ===", flush=True)
    base_specs = [
        ("b48_14_n50",  dict(nx=48, nr=14, pr_o2=2.0, dY_film=0.14, n_rxn=0.50, M_c=0.12)),
        ("b64_14_n50",  dict(nx=64, nr=14, pr_o2=2.0, dY_film=0.14, n_rxn=0.50, M_c=0.12)),
        ("b48_14_n25",  dict(nx=48, nr=14, pr_o2=2.0, dY_film=0.14, n_rxn=0.25, M_c=0.12, t_max=1000.0)),
        ("b48_20_n25",  dict(nx=48, nr=20, pr_o2=2.0, dY_film=0.14, n_rxn=0.25, M_c=0.12, t_max=1000.0)),
        ("b48_28_n25",  dict(nx=48, nr=28, pr_o2=2.0, dY_film=0.14, n_rxn=0.25, M_c=0.12, t_max=800.0)),
        ("b48_20_n50",  dict(nx=48, nr=20, pr_o2=2.0, dY_film=0.14, n_rxn=0.50, M_c=0.12, t_max=900.0)),
        ("b48_14_Mc20", dict(nx=48, nr=14, pr_o2=2.0, dY_film=0.14, n_rxn=0.25, M_c=0.20, t_max=1000.0)),
    ]
    bases = {}
    bases_meta = {}
    with ProcessPoolExecutor(max_workers=7) as ex:
        for nm, b in ex.map(_base_worker, base_specs):
            bases[nm] = b
            prof = extract_base_grazing_profile(b)
            ch_l = (prof["xc"] >= 0.10) & (prof["xc"] <= 1.35)
            ch_full = (prof["xc"] <= L_A)
            pc_hk = float(mspr_true_critical_envelope(b["eos"])["pc_env_max"])
            ch_subcrit = int(np.sum(b["p"][ch_full, :] < pc_hk))
            u_w_mean = float(np.mean(np.abs(b["u"][ch_l, -1])))
            bases_meta[nm] = dict(
                nx=b["nx"], nr=b["nr"], n_rxn=b["n_rxn"], M_c=b["M_c"],
                rhs_final=b["rhs_final"], base_osc_pct=b["base_osc_pct"], t_relax=b["t_relax"],
                T_core=b["T_core"], T_wall=b["T_wall"], c_core=b["c_core"], c_wall=b["c_wall"],
                c_ch_mean=b["c_ch_mean"],
                u_g_mean=float(np.mean(prof["ug"][ch_l])), u_g_max=float(np.max(prof["ug"][ch_l])),
                u_w_mean=u_w_mean,
                M_g_mean=float(np.mean(prof["Mg"][ch_l])), M_g_max=float(np.max(prof["Mg"][ch_l])),
                chamber_subcrit_cells=ch_subcrit,
                diag=b["diag"],
            )
            print(
                f"  BASE {nm:12s}: rhs={b['rhs_final']:.2e}, osc={b['base_osc_pct']:.2f}%, "
                f"cw={b['c_wall']:.4f}, ug={bases_meta[nm]['u_g_mean']:.4f}, uw={u_w_mean:.4f}, "
                f"Mg_max={bases_meta[nm]['M_g_max']:.4f}, ch_subcrit={ch_subcrit}",
                flush=True,
            )

    b14 = bases["b48_14_n50"]
    b64 = bases["b64_14_n50"]
    b20_n25 = bases["b48_20_n25"]
    b28_n25 = bases["b48_28_n25"]
    b20_n50 = bases["b48_20_n50"]
    bMc20 = bases["b48_14_Mc20"]

    cw14 = b14["c_wall"]
    cw20 = b20_n25["c_wall"]
    cw28 = b28_n25["c_wall"]
    cwMc20 = bMc20["c_wall"]
    w1T = 1.6409
    w1T1L = 2.430
    w1R = 3.2280

    # Stratified radial Chebyshev Pridmore-Brown prediction on steady b48_20_n25 (m6: record BOTH least-damped & upper branches!)
    g20 = e19.build_3d_geom(48, 20, 1, mode="bell_smooth", x_stretch=1.35)
    mid20 = (g20["xc"] >= 0.40) & (g20["xc"] <= 1.35)
    r_grid20 = g20["etac"]
    u_rad20 = np.mean(b20_n25["u"][mid20, :], axis=0)
    c_rad20 = np.mean(b20_n25["c"][mid20, :], axis=0)
    rho_rad20 = np.mean(b20_n25["rho"][mid20, :], axis=0)
    cs_u = CubicSpline(np.concatenate([[0.0], r_grid20, [1.0]]), np.concatenate([[u_rad20[0]], u_rad20, [0.0]]), bc_type="natural")
    cs_c = CubicSpline(np.concatenate([[0.0], r_grid20, [1.0]]), np.concatenate([[c_rad20[0]], c_rad20, [c_rad20[-1]]]), bc_type="natural")
    cs_r = CubicSpline(np.concatenate([[0.0], r_grid20, [1.0]]), np.concatenate([[rho_rad20[0]], rho_rad20, [rho_rad20[-1]]]), bc_type="natural")
    strat_pb = {}
    h_st = 0.01 * (cw20**2) / ((w1T**2) * 0.08)
    for rl_v in (0.045, 0.065, 0.085, 0.130):
        vals_1T = solve_cheb_pridmore_brown(32, 1, 0.0, cs_u, cs_c, cs_r, 1.0, 0.01, 0.08, h_st, rl_v, "no_vortex_sheet")
        vals_d = solve_cheb_pridmore_brown(32, 1, +np.pi / L_A, cs_u, cs_c, cs_r, 1.0, 0.01, 0.08, h_st, rl_v, "no_vortex_sheet")
        vals_u = solve_cheb_pridmore_brown(32, 1, -np.pi / L_A, cs_u, cs_c, cs_r, 1.0, 0.01, 0.08, h_st, rl_v, "no_vortex_sheet")
        # Filter physical acoustic 1T roots in omega in [1.20, 2.00], alpha in [-0.40, 0.05]
        cands_1T = [z for z in vals_1T if 1.20 <= z.imag <= 2.00 and -0.40 <= z.real <= 0.05]
        cands_1T.sort(key=lambda z: z.real, reverse=True)  # least damped first!
        s1t_least = cands_1T[0]
        s1t_upper = cands_1T[1] if len(cands_1T) > 1 else cands_1T[0]
        sd = vals_d[np.argmin(np.abs(vals_d.imag - 2.65))]
        su = vals_u[np.argmin(np.abs(vals_u.imag - 2.15))]
        strat_pb[f"RL{int(rl_v*1000):03d}"] = dict(
            RL=rl_v,
            a_1T=float(s1t_least.real), w_1T=float(s1t_least.imag),
            a_1T_upper=float(s1t_upper.real), w_1T_upper=float(s1t_upper.imag),
            a_1T1L_down=float(sd.real), w_1T1L_down=float(sd.imag),
            a_1T1L_up=float(su.real), w_1T1L_up=float(su.imag),
        )
    bases_meta["stratified_pb_b20_n25"] = strat_pb

    # Helper builders for liners & faceplate cavities (common C_D = 0.707!)
    def _unif_liner(cw_v, RL=0.085, sig=0.01, CdL=0.0, graz_cr=0.0, graz_bl=0.0, comp=False, loc_cw=False, w_t=w1T):
        return dict(
            x_lo=0.10, x_hi=1.35, sig=sig, ell_plate=ELL_PLATE_DEF, ell_end=ELL_END_DEF,
            c_ref=cw_v, w_tgt=w_t, RL=RL, RL_min=0.005, CdL=CdL,
            graz_cr=graz_cr, graz_beta_l=graz_bl, compensate_graz=comp, use_local_cw=loc_cw,
        )

    def _3zone_liner(cw_v, x_end=0.32, RL_1T=0.075, RL_1T1L=0.080, sig=0.01, CdL=0.0, graz_cr=0.0, graz_bl=0.0, comp=False, loc_cw=False):
        return dict(
            bands=[
                dict(x_lo=0.10,          x_hi=x_end,         sig=sig, ell_plate=ELL_PLATE_DEF, ell_end=ELL_END_DEF, c_ref=cw_v, w_tgt=w1T1L, RL=RL_1T1L, RL_min=0.005, CdL=CdL),
                dict(x_lo=x_end,         x_hi=1.40 - x_end,  sig=sig, ell_plate=ELL_PLATE_DEF, ell_end=ELL_END_DEF, c_ref=cw_v, w_tgt=w1T,   RL=RL_1T,   RL_min=0.005, CdL=CdL),
                dict(x_lo=1.40 - x_end,  x_hi=1.35,          sig=sig, ell_plate=ELL_PLATE_DEF, ell_end=ELL_END_DEF, c_ref=cw_v, w_tgt=w1T1L, RL=RL_1T1L, RL_min=0.005, CdL=CdL),
            ],
            graz_cr=graz_cr, graz_beta_l=graz_bl, compensate_graz=comp, use_local_cw=loc_cw,
        )

    def _2zone_naive(cw_v, x_split=0.72, RL_1T=0.075, RL_1T1L=0.080, sig=0.01, CdL=0.0, graz_cr=0.0, graz_bl=0.0, comp=False, loc_cw=False):
        return dict(
            bands=[
                dict(x_lo=0.10,    x_hi=x_split, sig=sig, ell_plate=ELL_PLATE_DEF, ell_end=ELL_END_DEF, c_ref=cw_v, w_tgt=w1T,   RL=RL_1T,   RL_min=0.005, CdL=CdL),
                dict(x_lo=x_split, x_hi=1.35,    sig=sig, ell_plate=ELL_PLATE_DEF, ell_end=ELL_END_DEF, c_ref=cw_v, w_tgt=w1T1L, RL=RL_1T1L, RL_min=0.005, CdL=CdL),
            ],
            graz_cr=graz_cr, graz_beta_l=graz_bl, compensate_graz=comp, use_local_cw=loc_cw,
        )

    # Faceplate 0.35% & 0.70% micro-hub (1R-tuned, common C_D=0.707 -> cd_coeff=1.0)
    HUB_035 = [dict(r_lo=0.0, r_hi=0.25, beta=0.0035, wH=w1R, xiH=0.18, sigma_o=0.05, cd_coeff=CD_SHARP_CAV, n_cav=1, sector_clip=False, nonlinear=True)]
    HUB_035_LIN = [dict(r_lo=0.0, r_hi=0.25, beta=0.0035, wH=w1R, xiH=0.18, sigma_o=0.05, cd_coeff=0.0, n_cav=1, sector_clip=False, nonlinear=False)]
    HUB_070 = [dict(r_lo=0.0, r_hi=0.30, beta=0.0070, wH=w1R, xiH=0.20, sigma_o=0.08, cd_coeff=CD_SHARP_CAV, n_cav=1, sector_clip=False, nonlinear=True)]

    # Entry 025 5.0% Faceplate Cavities + 5 Baffles benchmark (common C_D = 0.707!)
    CAV_5PCT_CD071 = [
        dict(r_lo=0.72, r_hi=1.00, beta=0.0365, wH=w1T,         xiH=0.18, sigma_o=0.24, cd_coeff=CD_SHARP_CAV, n_cav=5, sector_clip=True, nonlinear=True),
        dict(r_lo=0.44, r_hi=0.74, beta=0.0100, wH=w1T * 1.15,  xiH=0.18, sigma_o=0.16, cd_coeff=CD_SHARP_CAV, n_cav=5, sector_clip=True, nonlinear=True),
        dict(r_lo=0.00, r_hi=0.25, beta=0.0035, wH=w1R,         xiH=0.18, sigma_o=0.05, cd_coeff=CD_SHARP_CAV, n_cav=1, sector_clip=False, nonlinear=True),
    ]
    CAV_5PCT_LIN = [dict(d, cd_coeff=0.0, nonlinear=False) for d in CAV_5PCT_CD071]

    # Dual-band Entry 025 reference for nr=20 comparison
    L_DUAL_E25 = dict(bands=[
        dict(x_lo=0.10, x_hi=0.75, sig=0.01, ell_plate=0.04, ell_end=0.04, c_ref=cw14, w_tgt=w1T, RL=0.085, CdL=CD_SHARP_L),
        dict(x_lo=0.75, x_hi=1.35, sig=0.01, ell_plate=0.04, ell_end=0.04, c_ref=cw14, w_tgt=w1R, RL=0.075, CdL=CD_SHARP_L),
    ], graz_cr=GRAZ_CR_DEF, graz_beta_l=GRAZ_BL_DEF)

    def _offdesign_liner(base_des, design_spec, actual_cr: float, actual_bl: float) -> dict:
        """Freeze locally compensated (RL[i], h[i]) from design_spec and run at off-design (actual_cr, actual_bl)."""
        g_d = e19.build_3d_geom(base_des["nx"], base_des["nr"], 1, M_c=base_des["M_c"], mode="bell_smooth", x_stretch=base_des["x_stretch"])
        cfg_d = _build_grazing_liner_cfg(g_d, design_spec, base=base_des)
        xc_d = g_d["xc"]; dx_d = g_d["dx_c"]
        ee_arr = cfg_d.get("ell_end", np.zeros_like(cfg_d["ell"]))
        bands_d = []
        for ii in np.where(cfg_d["mask"] > 0)[0]:
            bands_d.append(dict(
                x_lo=float(xc_d[ii] - 0.25 * dx_d[ii]),
                x_hi=float(xc_d[ii] + 0.25 * dx_d[ii]),
                sig=float(cfg_d["sig"][ii]),
                ell_plate=float(cfg_d["ell"][ii]),
                ell_end=float(ee_arr[ii]),
                h=float(cfg_d["h"][ii]),
                RL=float(cfg_d["RL"][ii]),
                CdL=float(cfg_d["CdL"][ii]),
            ))
        return dict(bands=bands_d, graz_cr=float(actual_cr), graz_beta_l=float(actual_bl), compensate_graz=False, use_local_cw=False)

    # Record exact active-cell 3-zone geometry metadata on 48x14 (M5 reconciliation)
    g14_meta = e19.build_3d_geom(48, 14, 1, M_c=M_C_DEF, mode="bell_smooth", x_stretch=1.35)
    xc14 = g14_meta["xc"]; dx14 = g14_meta["dx_c"]
    m_z1 = (xc14 >= 0.10) & (xc14 <= 0.32)
    m_z2 = (xc14 >= 0.32) & (xc14 <= 1.08)
    m_z3 = (xc14 >= 1.08) & (xc14 <= 1.35)
    m_z2 = m_z2 & (~m_z1) & (~m_z3)
    len_ends = float(np.sum(dx14[m_z1 | m_z3]))
    len_tot_l = float(np.sum(dx14[m_z1 | m_z2 | m_z3]))
    zone3_geometry = dict(
        formula_x_hi="1.40 - x_end",
        x_end=0.32, x_hi=1.08,
        end1_xc_range=[float(xc14[m_z1][0]), float(xc14[m_z1][-1])],
        center_xc_range=[float(xc14[m_z2][0]), float(xc14[m_z2][-1])],
        end2_xc_range=[float(xc14[m_z3][0]), float(xc14[m_z3][-1])],
        center_midpoint=float(0.5 * (xc14[m_z2][0] + xc14[m_z2][-1])),
        end_band_length_fraction=float(len_ends / max(len_tot_l, 1e-12)),
        n_cells_end1=int(np.sum(m_z1)), n_cells_center=int(np.sum(m_z2)), n_cells_end2=int(np.sum(m_z3)),
    )

    # ---- Wave 1: Exp 2 (Grazing Detuning Cliff, Compensation, Off-Design kappa_g & High-Mach Controls) ----
    print("\n=== Exp 2: Grazing-Flow Detuning, Compensation, Off-Design kappa_g (M3) & High-Mach Controls (M4) ===", flush=True)
    L_UNIF_DES35 = _unif_liner(cw14, RL=0.085, graz_cr=0.35, graz_bl=35.0, comp=True, loc_cw=True)
    L_HYB_DES35 = _3zone_liner(cw14, x_end=0.32, RL_1T=0.075, RL_1T1L=0.080, sig=0.01, CdL=0.0, graz_cr=0.35, graz_bl=35.0, comp=True, loc_cw=True)
    L_HYB_DES20 = _3zone_liner(cw14, x_end=0.32, RL_1T=0.075, RL_1T1L=0.080, sig=0.01, CdL=0.0, graz_cr=0.20, graz_bl=20.0, comp=True, loc_cw=True)

    e2_jobs = [
        # 2A: Detuning cliff on static-design 1% RL=0.085 liner (b48_14_n50)
        ("e2a_stat_cr00_bl00",   b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_unif_liner(cw14, RL=0.085, graz_cr=0.00, graz_bl=0.0)), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2a_graz_cr20_bl00",   b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_unif_liner(cw14, RL=0.085, graz_cr=0.20, graz_bl=0.0)), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2a_graz_cr35_bl00",   b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_unif_liner(cw14, RL=0.085, graz_cr=0.35, graz_bl=0.0)), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2a_graz_cr50_bl00",   b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_unif_liner(cw14, RL=0.085, graz_cr=0.50, graz_bl=0.0)), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2a_graz_cr35_bl35",   b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_unif_liner(cw14, RL=0.085, graz_cr=0.35, graz_bl=35.0)), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2a_graz_cr50_bl50",   b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_unif_liner(cw14, RL=0.085, graz_cr=0.50, graz_bl=50.0)), "linear", ("1T", 4.0, 39.0, 3)),
        # 2B: Grazing-compensated recovery on b48_14_n50
        ("e2b_comp_cr35_bl35",   b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=L_UNIF_DES35), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2b_comp_cr50_bl50",   b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_unif_liner(cw14, RL=0.085, graz_cr=0.50, graz_bl=50.0, comp=True, loc_cw=True)), "linear", ("1T", 4.0, 39.0, 3)),
        # 2C: Steady (rhs=3.1e-7) nr=20 n=0.25 verification of grazing detuning & recovery
        ("e2c_r20_bare_n25",     b20_n25, dict(nx=48, nr=20, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10), "linear", ("1T", 4.0, 34.0, 3)),
        ("e2c_r20_stat_cr00",    b20_n25, dict(nx=48, nr=20, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10, liner_spec=_unif_liner(cw20, RL=0.085, graz_cr=0.00, graz_bl=0.0)), "linear", ("1T", 4.0, 34.0, 3)),
        ("e2c_r20_graz_uncomp",  b20_n25, dict(nx=48, nr=20, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10, liner_spec=_unif_liner(cw20, RL=0.085, graz_cr=0.35, graz_bl=35.0)), "linear", ("1T", 4.0, 34.0, 3)),
        ("e2c_r20_graz_comp",    b20_n25, dict(nx=48, nr=20, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10, liner_spec=_unif_liner(cw20, RL=0.085, graz_cr=0.35, graz_bl=35.0, comp=True, loc_cw=True)), "linear", ("1T", 4.0, 34.0, 3)),
        # 2D: High-Mach Mc=0.20 full 2x3 matrix (M4: zero-grazing, uncompensated & compensated for BOTH 1% and 2%!)
        ("e2d_Mc20_bare",        bMc20, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10), "linear", ("1T", 4.0, 34.0, 3)),
        ("e2d_Mc20_sig1_stat",   bMc20, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10, liner_spec=_unif_liner(cwMc20, RL=0.085, sig=0.01, graz_cr=0.00, graz_bl=0.0)), "linear", ("1T", 4.0, 34.0, 3)),
        ("e2d_Mc20_sig1_uncomp", bMc20, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10, liner_spec=_unif_liner(cwMc20, RL=0.085, sig=0.01, graz_cr=0.50, graz_bl=50.0)), "linear", ("1T", 4.0, 34.0, 3)),
        ("e2d_Mc20_sig1_RL0",    bMc20, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10, liner_spec=_unif_liner(cwMc20, RL=0.085, sig=0.01, graz_cr=0.50, graz_bl=50.0, comp=True, loc_cw=True)), "linear", ("1T", 4.0, 34.0, 3)),
        ("e2d_Mc20_sig2_stat",   bMc20, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10, liner_spec=_unif_liner(cwMc20, RL=0.130, sig=0.02, graz_cr=0.00, graz_bl=0.0)), "linear", ("1T", 4.0, 34.0, 3)),
        ("e2d_Mc20_sig2_uncomp", bMc20, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10, liner_spec=_unif_liner(cwMc20, RL=0.130, sig=0.02, graz_cr=0.50, graz_bl=50.0)), "linear", ("1T", 4.0, 34.0, 3)),
        ("e2d_Mc20_sig2_comp",   bMc20, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10, liner_spec=_unif_liner(cwMc20, RL=0.130, sig=0.02, graz_cr=0.50, graz_bl=50.0, comp=True, loc_cw=True)), "linear", ("1T", 4.0, 34.0, 3)),
        # 2E: Off-design kappa_g robustness band (M3: design=0.35 tested at 0/0.20/0.50 for unif & 3-zone, plus conservative design=0.20!)
        ("e2e_off_unif_cr00",    b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_offdesign_liner(b14, L_UNIF_DES35, 0.00,  0.0)), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2e_off_unif_cr20",    b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_offdesign_liner(b14, L_UNIF_DES35, 0.20, 20.0)), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2e_off_unif_cr50",    b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_offdesign_liner(b14, L_UNIF_DES35, 0.50, 50.0)), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2e_off_hyb_cr00",     b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_offdesign_liner(b14, L_HYB_DES35,  0.00,  0.0), cav_spec=HUB_035_LIN), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2e_off_hyb_cr20",     b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_offdesign_liner(b14, L_HYB_DES35,  0.20, 20.0), cav_spec=HUB_035_LIN), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2e_off_hyb_cr50",     b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_offdesign_liner(b14, L_HYB_DES35,  0.50, 50.0), cav_spec=HUB_035_LIN), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2e_cons_hyb_cr00",    b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_offdesign_liner(b14, L_HYB_DES20,  0.00,  0.0), cav_spec=HUB_035_LIN), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2e_cons_hyb_cr20",    b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_offdesign_liner(b14, L_HYB_DES20,  0.20, 20.0), cav_spec=HUB_035_LIN), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2e_cons_hyb_cr35",    b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_offdesign_liner(b14, L_HYB_DES20,  0.35, 35.0), cav_spec=HUB_035_LIN), "linear", ("1T", 4.0, 39.0, 3)),
        ("e2e_cons_hyb_cr50",    b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T", A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_offdesign_liner(b14, L_HYB_DES20,  0.50, 50.0), cav_spec=HUB_035_LIN), "linear", ("1T", 4.0, 39.0, 3)),
    ]
    exp2 = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for nm, met, _ in ex.map(_sim_worker, e2_jobs):
            exp2[nm] = met
            b1t = met.get("branch_1T")
            b1l = met.get("branch_1T1L")
            s1t = f"{b1t['alpha']:+.5f}(w={b1t['omega']:.3f})" if b1t else f"{met['alpha']:+.5f}"
            s1l = f"{b1l['alpha']:+.5f}(w={b1l['omega']:.3f})" if b1l else "None"
            print(f"  EXP2 {nm:22s}: 1T={s1t} | 1T1L={s1l}", flush=True)

    # ---- Wave 2: Exp 3 (3-Zone Modal-Node Pareto, Micro-Hub Hybrid, nr=20/28 1R Quench & Common-C_D t=110 Bombs) ----
    print("\n=== Exp 3: Modal-Node 3-Zone Grading, Micro-Hub Hybrid, nr=20/28 1R Quench & t=110 Multi-Mode Bombs ===", flush=True)
    L_HYB_LIN = L_HYB_DES35
    L_HYB_NL = _3zone_liner(cw14, x_end=0.32, RL_1T=0.075, RL_1T1L=0.080, sig=0.01, CdL=CD_SHARP_L, graz_cr=GRAZ_CR_DEF, graz_bl=GRAZ_BL_DEF, comp=True, loc_cw=True)
    L_HYB_NL_CD20 = _3zone_liner(cw14, x_end=0.32, RL_1T=0.075, RL_1T1L=0.080, sig=0.01, CdL=2.0, graz_cr=GRAZ_CR_DEF, graz_bl=GRAZ_BL_DEF, comp=True, loc_cw=True)
    L_HYB_LIN_20 = _3zone_liner(cw20, x_end=0.32, RL_1T=0.075, RL_1T1L=0.080, sig=0.01, CdL=0.0, graz_cr=GRAZ_CR_DEF, graz_bl=GRAZ_BL_DEF, comp=True, loc_cw=True)
    L_HYB_NL_20 = _3zone_liner(cw20, x_end=0.32, RL_1T=0.075, RL_1T1L=0.080, sig=0.01, CdL=CD_SHARP_L, graz_cr=GRAZ_CR_DEF, graz_bl=GRAZ_BL_DEF, comp=True, loc_cw=True)
    L_HYB_NL_28 = _3zone_liner(cw28, x_end=0.32, RL_1T=0.075, RL_1T1L=0.080, sig=0.01, CdL=CD_SHARP_L, graz_cr=GRAZ_CR_DEF, graz_bl=GRAZ_BL_DEF, comp=True, loc_cw=True)
    L_UNIF_GRAZ_NL = _unif_liner(cw14, RL=0.085, sig=0.01, CdL=CD_SHARP_L, graz_cr=GRAZ_CR_DEF, graz_bl=GRAZ_BL_DEF, comp=False, loc_cw=False)
    L_UNIF_COMP_NL = _unif_liner(cw14, RL=0.085, sig=0.01, CdL=CD_SHARP_L, graz_cr=GRAZ_CR_DEF, graz_bl=GRAZ_BL_DEF, comp=True, loc_cw=True)

    e3_jobs = [
        # 3A: Modal-Node Pareto under active grazing flow (cr=0.35, bl=35)
        ("e3a_2zone_naive_1T",    b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_2zone_naive(cw14, x_split=0.72, graz_cr=GRAZ_CR_DEF, graz_bl=GRAZ_BL_DEF, comp=True, loc_cw=True)), "linear", ("1T", 4.0, 39.0, 3)),
        ("e3a_3zone_x28_1T",      b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_3zone_liner(cw14, x_end=0.28, graz_cr=GRAZ_CR_DEF, graz_bl=GRAZ_BL_DEF, comp=True, loc_cw=True)), "linear", ("1T", 4.0, 39.0, 3)),
        ("e3a_3zone_x32_1T",      b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=L_HYB_LIN), "linear", ("1T", 4.0, 39.0, 3)),
        ("e3a_3zone_x38_1T",      b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=_3zone_liner(cw14, x_end=0.38, graz_cr=GRAZ_CR_DEF, graz_bl=GRAZ_BL_DEF, comp=True, loc_cw=True)), "linear", ("1T", 4.0, 39.0, 3)),
        ("e3a_hyb_1T",            b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=1e-4, t_end=40.0, dt_samp=0.10, liner_spec=L_HYB_LIN, cav_spec=HUB_035_LIN), "linear", ("1T", 4.0, 39.0, 3)),
        ("e3a_cav5_baf_1T",       b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=1e-4, t_end=40.0, dt_samp=0.10, n_baffles=5, cav_spec=CAV_5PCT_LIN), "linear", ("1T", 4.0, 39.0, 3)),
        # Steady (rhs=3.1e-7) nr=20 n=0.25 verification of hybrid vs 5% cav+5 baf Pareto advantage
        ("e3a_r20_hyb_1T",        b20_n25, dict(nx=48, nr=20, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10, liner_spec=L_HYB_LIN_20, cav_spec=HUB_035_LIN), "linear", ("1T", 4.0, 34.0, 3)),
        ("e3a_r20_cav5_baf_1T",   b20_n25, dict(nx=48, nr=20, nth=40, init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.10, n_baffles=5, cav_spec=CAV_5PCT_LIN), "linear", ("1T", 4.0, 34.0, 3)),
        # Direct 1T1L & 1R linear seeding
        ("e3a_unif_direct_1T1L",  b14, dict(nx=48, nr=14, nth=40, init_type="mode_1T1L", A0=1e-4, t_end=35.0, dt_samp=0.10, liner_spec=_unif_liner(cw14, RL=0.085, graz_cr=GRAZ_CR_DEF, graz_bl=GRAZ_BL_DEF, comp=True, loc_cw=True)), "linear", ("1T1L", 4.0, 34.0, 3)),
        ("e3a_hyb_direct_1T1L",   b14, dict(nx=48, nr=14, nth=40, init_type="mode_1T1L", A0=1e-4, t_end=35.0, dt_samp=0.10, liner_spec=L_HYB_LIN, cav_spec=HUB_035_LIN), "linear", ("1T1L", 4.0, 34.0, 3)),
        ("e3a_hyb_1R_nr14",       b14,     dict(nx=48, nr=14, nth=40, init_type="mode_1R", A0=1e-4, t_end=25.0, dt_samp=0.10, liner_spec=L_HYB_LIN, cav_spec=HUB_035_LIN), "linear", ("1R", 3.5, 22.0, 2)),
        ("e3a_bare_1R_nr20",      b20_n25, dict(nx=48, nr=20, nth=40, init_type="mode_1R", A0=1e-4, t_end=25.0, dt_samp=0.10), "linear", ("1R", 3.5, 22.0, 2)),
        ("e3a_hyb_1R_nr20",       b20_n25, dict(nx=48, nr=20, nth=40, init_type="mode_1R", A0=1e-4, t_end=25.0, dt_samp=0.10, liner_spec=L_HYB_LIN_20, cav_spec=HUB_035_LIN), "linear", ("1R", 3.5, 22.0, 2)),

        # 3B: nr=20 n=0.50 & nr=28 n=0.25 Axisymmetric 1R LC Quench (M2: bare 3D controls + t=180 decay rates!)
        ("e3b_r20_bare",          b20_n50, dict(nx=48, nr=20, nth=40, init_type="none", A0=0.0, t_end=120.0, dt_samp=0.25, feed_psi=0.35), "nonlinear", (90.0,)),
        ("e3b_r20_dual_e25",      b20_n50, dict(nx=48, nr=20, nth=40, init_type="none", A0=0.0, t_end=120.0, dt_samp=0.25, liner_spec=L_DUAL_E25, feed_psi=0.35), "nonlinear", (90.0,)),
        ("e3b_r20_hyb_hub035",    b20_n50, dict(nx=48, nr=20, nth=40, init_type="none", A0=0.0, t_end=120.0, dt_samp=0.25, liner_spec=L_HYB_NL_20, cav_spec=HUB_035, feed_psi=0.35), "nonlinear", (90.0,)),
        ("e3b_r20_hyb_hub070",    b20_n50, dict(nx=48, nr=20, nth=40, init_type="none", A0=0.0, t_end=120.0, dt_samp=0.25, liner_spec=L_HYB_NL_20, cav_spec=HUB_070, feed_psi=0.35), "nonlinear", (90.0,)),
        ("e3b_r20_hyb_hub035_180",b20_n50, dict(nx=48, nr=20, nth=40, init_type="none", A0=0.0, t_end=180.0, dt_samp=0.25, liner_spec=L_HYB_NL_20, cav_spec=HUB_035, feed_psi=0.35), "nonlinear", (140.0,)),
        ("e3b_r20_hyb_hub070_180",b20_n50, dict(nx=48, nr=20, nth=40, init_type="none", A0=0.0, t_end=180.0, dt_samp=0.25, liner_spec=L_HYB_NL_20, cav_spec=HUB_070, feed_psi=0.35), "nonlinear", (140.0,)),
        ("e3b_r20_cav5_baf",      b20_n50, dict(nx=48, nr=20, nth=40, init_type="none", A0=0.0, t_end=120.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_CD071, feed_psi=0.35), "nonlinear", (90.0,)),
        ("e3b_r28_bare",          b28_n25, dict(nx=48, nr=28, nth=40, init_type="none", A0=0.0, t_end=80.0,  dt_samp=0.25, feed_psi=0.35), "nonlinear", (60.0,)),
        ("e3b_r28_hyb_hub070",    b28_n25, dict(nx=48, nr=28, nth=40, init_type="none", A0=0.0, t_end=80.0,  dt_samp=0.25, liner_spec=L_HYB_NL_28, cav_spec=HUB_070, feed_psi=0.35), "nonlinear", (60.0,)),

        # 3C: Extended Common-C_D=0.707 Multi-Mode Nonlinear Bomb Shootout (M1, m12: matched t=110, cav5 A0=0 & 1R, unif_comp 1T1L, Cd_L=2.0!)
        ("e3c_nl_bare_1T_A08",    b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=0.08, t_end=110.0, dt_samp=0.25), "nonlinear", (80.0,)),
        ("e3c_nl_cav5_A0_ctrl",   b14, dict(nx=48, nr=14, nth=40, init_type="none",      A0=0.00, t_end=110.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_CD071, feed_psi=0.35), "nonlinear", (80.0,)),
        ("e3c_nl_cav5_1T_A08",    b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=0.08, t_end=110.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_CD071, feed_psi=0.35), "nonlinear", (80.0,)),
        ("e3c_nl_unif_graz_1T",   b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=0.08, t_end=110.0, dt_samp=0.25, liner_spec=L_UNIF_GRAZ_NL, feed_psi=0.35), "nonlinear", (80.0,)),
        ("e3c_nl_unif_comp_1T",   b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=0.08, t_end=110.0, dt_samp=0.25, liner_spec=L_UNIF_COMP_NL, feed_psi=0.35), "nonlinear", (80.0,)),
        ("e3c_nl_hyb_1T_A08",     b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=0.08, t_end=110.0, dt_samp=0.25, liner_spec=L_HYB_NL, cav_spec=HUB_035, feed_psi=0.35), "nonlinear", (80.0,)),
        ("e3c_nl_hyb_Cd20_1T_A08",b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=0.08, t_end=110.0, dt_samp=0.25, liner_spec=L_HYB_NL_CD20, cav_spec=HUB_035, feed_psi=0.35), "nonlinear", (80.0,)),
        ("e3c_nl_hyb_1T_A14_110", b14, dict(nx=48, nr=14, nth=40, init_type="spin_1T",   A0=0.14, t_end=110.0, dt_samp=0.25, liner_spec=L_HYB_NL, cav_spec=HUB_035, feed_psi=0.35), "nonlinear", (80.0,)),
        ("e3c_nl_hyb_64_1T_110",  b64, dict(nx=64, nr=14, nth=40, init_type="spin_1T",   A0=0.08, t_end=110.0, dt_samp=0.25, liner_spec=L_HYB_NL, cav_spec=HUB_035, feed_psi=0.35), "nonlinear", (80.0,)),
        # Direct 1T1L A0=8% bombs (t=80, incl. compensated uniform!)
        ("e3c_nl_bare_1T1L_A08",     b14, dict(nx=48, nr=14, nth=40, init_type="mode_1T1L", A0=0.08, t_end=80.0,  dt_samp=0.25), "nonlinear", (55.0,)),
        ("e3c_nl_unif_1T1L_A08",     b14, dict(nx=48, nr=14, nth=40, init_type="mode_1T1L", A0=0.08, t_end=80.0,  dt_samp=0.25, liner_spec=L_UNIF_GRAZ_NL, feed_psi=0.35), "nonlinear", (55.0,)),
        ("e3c_nl_unif_comp_1T1L_A08",b14, dict(nx=48, nr=14, nth=40, init_type="mode_1T1L", A0=0.08, t_end=80.0,  dt_samp=0.25, liner_spec=L_UNIF_COMP_NL, feed_psi=0.35), "nonlinear", (55.0,)),
        ("e3c_nl_hyb_1T1L_A08",      b14, dict(nx=48, nr=14, nth=40, init_type="mode_1T1L", A0=0.08, t_end=80.0,  dt_samp=0.25, liner_spec=L_HYB_NL, cav_spec=HUB_035, feed_psi=0.35), "nonlinear", (55.0,)),
        ("e3c_nl_cav5_1T1L_A08",     b14, dict(nx=48, nr=14, nth=40, init_type="mode_1T1L", A0=0.08, t_end=80.0,  dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_CD071, feed_psi=0.35), "nonlinear", (55.0,)),
        # Direct 1R A0=8% bombs (t=60, incl. cav5+5 baf!)
        ("e3c_nl_bare_1R_A08",    b14, dict(nx=48, nr=14, nth=40, init_type="mode_1R",   A0=0.08, t_end=60.0,  dt_samp=0.20), "nonlinear", (40.0,)),
        ("e3c_nl_unif_1R_A08",    b14, dict(nx=48, nr=14, nth=40, init_type="mode_1R",   A0=0.08, t_end=60.0,  dt_samp=0.20, liner_spec=L_UNIF_GRAZ_NL, feed_psi=0.35), "nonlinear", (40.0,)),
        ("e3c_nl_hyb_1R_A08",     b14, dict(nx=48, nr=14, nth=40, init_type="mode_1R",   A0=0.08, t_end=60.0,  dt_samp=0.20, liner_spec=L_HYB_NL, cav_spec=HUB_035, feed_psi=0.35), "nonlinear", (40.0,)),
        ("e3c_nl_cav5_1R_A08",    b14, dict(nx=48, nr=14, nth=40, init_type="mode_1R",   A0=0.08, t_end=60.0,  dt_samp=0.20, n_baffles=5, cav_spec=CAV_5PCT_CD071, feed_psi=0.35), "nonlinear", (40.0,)),
    ]
    exp3 = dict(zone3_geometry=zone3_geometry)
    exp3_plots = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for nm, met, pl in ex.map(_sim_worker, e3_jobs):
            exp3[nm] = met
            if pl is not None:
                exp3_plots[nm] = pl
            if "branch_1T" in met:
                b1t = met["branch_1T"]; b1l = met["branch_1T1L"]
                s1l = f"{b1l['alpha']:+.5f}(w={b1l['omega']:.3f})" if b1l else "None"
                print(f"  EXP3 {nm:24s}: 1T={b1t['alpha']:+.5f}(w={b1t['omega']:.3f}) | 1T1L={s1l}", flush=True)
            elif "alpha" in met:
                print(f"  EXP3 {nm:24s}: a={met['alpha']:+.5f}(w={met['omega']:.3f}) 1p={met['alpha_1pair']:+.5f}", flush=True)
            else:
                a1r_b = f", a_1R_ac={met['alpha_1R_ac_bin']:+.4f}" if "alpha_1R_ac_bin" in met else ""
                print(
                    f"  EXP3 {nm:24s}: late={met['rms_late_pct']:.4f}%, end={met['rms_end_pct']:.4f}%, "
                    f"1T={met['a1T_end_pct']:.4f}%, 1T1L={met['a1T1L_end_pct']:.4f}%, 1R_AC10={met['a1R_ac_end10_pct']:.3f}%{a1r_b}",
                    flush=True,
                )

    # ---- Wave 3: Exp 4 (Brownian + True Fixed-dt CRN n=8 t=140 incl. unif_comp [m1] + t=220 Long Checks [M7]) ----
    print("\n=== Exp 4: Brownian Invariance, True Fixed-dt CRN n=8 t=140 (incl. unif_comp) & t=220 Stationarity ===", flush=True)
    rng_b = np.random.default_rng(777)
    dt_f = 0.0005; n_fine = 4000
    dW_fine = rng_b.standard_normal((n_fine, 6)) * math.sqrt(dt_f)
    dW_coarse = dW_fine.reshape(n_fine // 2, 2, 6).sum(axis=1)
    tr_bf = simulate_3d_grazing_raw(
        b14, nx=48, nr=14, nth=40, init_type="none", A0=0.0, t_end=2.0, dt_samp=0.20,
        fixed_dt=dt_f, liner_spec=L_HYB_NL, cav_spec=HUB_035, feed_psi=0.35,
        noise_sigma=0.0020, dW_override=dW_fine, dW_tag="br777_f0005", cache_tag="e4_br_fine",
    )
    tr_bc = simulate_3d_grazing_raw(
        b14, nx=48, nr=14, nth=40, init_type="none", A0=0.0, t_end=2.0, dt_samp=0.20,
        fixed_dt=2.0 * dt_f, liner_spec=L_HYB_NL, cav_spec=HUB_035, feed_psi=0.35,
        noise_sigma=0.0020, dW_override=dW_coarse, dW_tag="br777_c0010", cache_tag="e4_br_coarse",
    )
    br_l2 = float(np.linalg.norm(tr_bf["rms"] - tr_bc["rms"]) / max(float(np.linalg.norm(tr_bf["rms"])), 1e-12))
    br_ratio = float(np.mean(tr_bc["rms"][1:]) / max(float(np.mean(tr_bf["rms"][1:])), 1e-12))
    print(f"  EXP4 Brownian (grazing 3-zone + hub): L2={br_l2:.3e}, ratio={br_ratio:.6f}, cfl_hits=({tr_bf['cfl_guard_hits']},{tr_bc['cfl_guard_hits']})", flush=True)

    STOCH_DT = 0.25 / 320.0  # 0.00078125 exact
    SIGMA_STOCH = 0.0020
    GAMMA_W_SCALE = 100.0 * SIGMA_STOCH / b14["c_ch_mean"]
    SEEDS_8 = [11, 22, 33, 44, 55, 66, 77, 88]
    stoch_cfgs = [
        ("bare",        dict(feed_psi=0.35)),
        ("cav5_baf",    dict(n_baffles=5, cav_spec=CAV_5PCT_CD071, feed_psi=0.35)),
        ("unif_graz",   dict(liner_spec=L_UNIF_GRAZ_NL, feed_psi=0.35)),
        ("unif_comp",   dict(liner_spec=L_UNIF_COMP_NL, feed_psi=0.35)),
        ("hyb_3z_hub",  dict(liner_spec=L_HYB_NL, cav_spec=HUB_035, feed_psi=0.35)),
    ]
    e4_jobs = []
    for cfg_nm, extra_kw in stoch_cfgs:
        for seed in SEEDS_8:
            nm = f"e4_{cfg_nm}_s{seed}"
            kw = dict(
                nx=48, nr=14, nth=40, init_type="none", A0=0.0, t_end=140.0, dt_samp=0.25,
                fixed_dt=STOCH_DT, noise_sigma=SIGMA_STOCH, noise_seed=seed, **extra_kw,
            )
            e4_jobs.append((nm, b14, kw, "stochastic", (GAMMA_W_SCALE,)))
    # M7: extend 4 previously OLS-flagged seeds to t=220 to verify bounded stationarity!
    long_specs = [
        ("e4_long_hyb_s44",  44, dict(liner_spec=L_HYB_NL, cav_spec=HUB_035, feed_psi=0.35)),
        ("e4_long_hyb_s88",  88, dict(liner_spec=L_HYB_NL, cav_spec=HUB_035, feed_psi=0.35)),
        ("e4_long_cav5_s66", 66, dict(n_baffles=5, cav_spec=CAV_5PCT_CD071, feed_psi=0.35)),
        ("e4_long_cav5_s88", 88, dict(n_baffles=5, cav_spec=CAV_5PCT_CD071, feed_psi=0.35)),
    ]
    for nm, seed, extra_kw in long_specs:
        kw = dict(
            nx=48, nr=14, nth=40, init_type="none", A0=0.0, t_end=220.0, dt_samp=0.25,
            fixed_dt=STOCH_DT, noise_sigma=SIGMA_STOCH, noise_seed=seed, **extra_kw,
        )
        e4_jobs.append((nm, b14, kw, "stochastic", (GAMMA_W_SCALE,)))

    e4_runs = {}
    e4_long = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for nm, met, _ in ex.map(_sim_worker, e4_jobs):
            ac = met["autocorr_trend"]
            if nm.startswith("e4_long_"):
                e4_long[nm] = met
                print(
                    f"  EXP4 LONG {nm:18s}: rms140-220={met['rms_140_220_pct']:.3f}%, "
                    f"slope80-220={ac['slope']:+.4f} (tau={ac['tau_int']:.1f}, Neff_p={ac['neff_p']:.3f}, mbb_p={ac['mbb_p']:.3f}), cfl={met['cfl_guard_hits']}",
                    flush=True,
                )
            else:
                e4_runs[nm] = met
                print(
                    f"  EXP4 {nm:20s}: late80-140={met['rms_late_80_140_pct']:.3f}% "
                    f"(1T={met['a1T_late_pct']:.2f}%, 1T1L={met['a1T1L_late_pct']:.2f}%, 1R={met['a1R_late_pct']:.2f}%), "
                    f"slope={ac['slope']:+.4f} (tau={ac['tau_int']:.1f}, Neff_p={ac['neff_p']:.2f}, mbb_p={ac['mbb_p']:.2f}), cfl={met['cfl_guard_hits']}",
                    flush=True,
                )

    ensembles = {}
    all_steps = set()
    total_cfl_hits = 0
    for cfg_nm, _ in stoch_cfgs:
        r_list = [e4_runs[f"e4_{cfg_nm}_s{s}"] for s in SEEDS_8]
        for r_ in r_list:
            all_steps.add(r_["steps"])
            total_cfl_hits += r_["cfl_guard_hits"]
        late_v = np.array([r_["rms_late_80_140_pct"] for r_ in r_list])
        all_v = np.array([r_["rms_mean_pct"] for r_ in r_list])
        ensembles[cfg_nm] = dict(
            seeds=SEEDS_8,
            rms_late_vals_pct=late_v.tolist(),
            rms_late_mean_pct=float(np.mean(late_v)),
            rms_late_std_pct=float(np.std(late_v, ddof=1)),
            rms_all_mean_pct=float(np.mean(all_v)),
            rms_norm_gamma_w_mean=float(np.mean(late_v) / GAMMA_W_SCALE),
            a1T_late_mean_pct=float(np.mean([r_["a1T_late_pct"] for r_ in r_list])),
            a1T1L_late_mean_pct=float(np.mean([r_["a1T1L_late_pct"] for r_ in r_list])),
            a1R_late_mean_pct=float(np.mean([r_["a1R_late_pct"] for r_ in r_list])),
            tau_int_mean=float(np.mean([r_["autocorr_trend"]["tau_int"] for r_ in r_list])),
            n_growing_neff=int(sum(1 for r_ in r_list if r_["autocorr_trend"]["slope"] > 0 and r_["autocorr_trend"]["neff_p"] < 0.05)),
            n_growing_mbb=int(sum(1 for r_ in r_list if r_["autocorr_trend"]["slope"] > 0 and r_["autocorr_trend"]["mbb_p"] < 0.05)),
            growth_ratio_last_first_mean=float(np.mean([r_["growth_ratio_last_first"] for r_ in r_list])),
        )

    def _paired(kA: str, kB: str) -> dict:
        vA = np.array(ensembles[kA]["rms_late_vals_pct"])
        vB = np.array(ensembles[kB]["rms_late_vals_pct"])
        t_st, t_p = ttest_rel(vA, vB)
        w_st, w_p = wilcoxon(vA - vB, method="exact")
        return dict(
            mean_A=float(np.mean(vA)), mean_B=float(np.mean(vB)), n=len(vA),
            wins_A_lt_B=int(np.sum(vA < vB)),
            ratio_B_over_A=float(np.mean(vB) / np.mean(vA)),
            paired_t_stat=float(t_st), paired_t_p=float(t_p),
            wilcoxon_stat=float(w_st), wilcoxon_exact_p=float(w_p),
        )

    paired = dict(
        hyb_vs_bare=_paired("hyb_3z_hub", "bare"),
        hyb_vs_unif=_paired("hyb_3z_hub", "unif_graz"),
        hyb_vs_unif_comp=_paired("hyb_3z_hub", "unif_comp"),
        unif_comp_vs_unif_graz=_paired("unif_comp", "unif_graz"),
        unif_comp_vs_cav5=_paired("unif_comp", "cav5_baf"),
        hyb_vs_cav5=_paired("hyb_3z_hub", "cav5_baf"),
        cav5_vs_bare=_paired("cav5_baf", "bare"),
        unif_vs_bare=_paired("unif_graz", "bare"),
    )
    print(f"  EXP4 CRN exact_step_match={len(all_steps)==1} ({all_steps}), total_cfl_hits={total_cfl_hits}, Gamma_w={GAMMA_W_SCALE:.4f}%", flush=True)
    for pk, pv in paired.items():
        print(f"     Paired {pk:22s}: {pv['mean_A']:.3f}% vs {pv['mean_B']:.3f}% (wins={pv['wins_A_lt_B']}/8, t-p={pv['paired_t_p']:.2e}, W-p={pv['wilcoxon_exact_p']:.4f})", flush=True)

    exp4 = dict(
        brownian=dict(pathwise_L2=br_l2, rms_ratio=br_ratio, cfl_hits=[tr_bf["cfl_guard_hits"], tr_bc["cfl_guard_hits"]]),
        fixed_dt=STOCH_DT, sigma_stoch=SIGMA_STOCH, gamma_w_scale_pct=GAMMA_W_SCALE,
        crn_exact_step_match=(len(all_steps) == 1), total_cfl_guard_hits=total_cfl_hits,
        ensembles=ensembles, paired_tests=paired, runs=e4_runs, long_t220=e4_long,
    )
    return bases_meta, exp2, dict(metrics=exp3, plots=exp3_plots), exp4


# =============================================================================
# 5. Publication-Grade Figures (Hardened Post Peer Review #23: C1, M1-M4, m1, m6, m11)
# =============================================================================

def make_figures(exp1: dict, bases: dict, exp2: dict, exp3_bundle: dict, exp4: dict):
    exp3 = exp3_bundle["metrics"]
    plots3 = exp3_bundle["plots"]

    # --- Figure 1: Exact IM/PB Convergence, Honest Multi-Window IMfrac Audit & Least-Damped Stratified PB ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), constrained_layout=True)

    # Panel 1a: Exact IM vs NVS vs finite-BL Pridmore-Brown (m11: all p=4,8,20,60 in legend!)
    ax = axes[0]
    tbl = exp1["im_vs_cheb_pb"]["table"]
    Ms = [0.0, 0.15, 0.20, 0.25]
    a_im_d = [tbl[f"M{int(m*100):02d}_1T1L_down"]["im_alpha"] for m in Ms]
    a_im_u = [tbl[f"M{int(m*100):02d}_1T1L_up"]["im_alpha"] for m in Ms]
    a_nv_d = [tbl[f"M{int(m*100):02d}_1T1L_down"]["nv_alpha"] for m in Ms]
    a_nv_u = [tbl[f"M{int(m*100):02d}_1T1L_up"]["nv_alpha"] for m in Ms]
    ax.plot(Ms, a_im_u, "o-", color="#1d4ed8", lw=2.0, label="Exact IM 1T1L- (up)")
    ax.plot(Ms, a_im_d, "s-", color="#dc2626", lw=2.0, label="Exact IM 1T1L+ (down)")
    ax.plot(Ms, a_nv_u, "--", color="#60a5fa", lw=1.4, label="No-vortex-sheet 1T1L-")
    ax.plot(Ms, a_nv_d, "--", color="#f87171", lw=1.4, label="No-vortex-sheet 1T1L+")
    bl = exp1["im_vs_cheb_pb"]["bl_conv_M20"]
    for p_e, mk in ((4, "^"), (8, "P"), (20, "v"), (60, "D")):
        ax.scatter([0.20], [bl[f"p{p_e}"]["1T1L_up"]["alpha"]], color="#1e3a8a", marker=mk, s=42, zorder=6, label=f"No-slip BL p={p_e}")
        ax.scatter([0.20], [bl[f"p{p_e}"]["1T1L_down"]["alpha"]], color="#991b1b", marker=mk, s=42, zorder=6)
    ax.set_xlabel("Grazing Mach Number M_g")
    ax.set_ylabel("Linear Decay Rate alpha")
    ax.set_title("(a) Exact IM & No-Slip BL Pridmore-Brown (1T1L+/-)")
    ax.grid(True, alpha=0.25); ax.legend(loc="lower left", fontsize=6.6, ncol=2, framealpha=0.92)

    # Panel 1b: Honest Multi-Window / Multi-Grid 3D Cylinder IMfrac Audit (C1)
    ax = axes[1]
    pc = exp1["pde_grazing_checks"]
    g_keys_d = ["unif_1T1L_down_r20", "unif_1T1L_down", "unif_1T1L_down_r40", "unif_1T1L_down_hi"]
    g_keys_u = ["unif_1T1L_up_r20",   "unif_1T1L_up",   "unif_1T1L_up_r40",   "unif_1T1L_up_hi"]
    g_lbls = ["nr=20\n24x40", "nr=28\n24x40", "nr=40\n24x40", "nr=28\n48x56"]
    xp = np.arange(len(g_lbls))
    w_d_14 = [pc[k]["windows"]["w_1_14"]["im_frac"] for k in g_keys_d]
    w_d_7  = [pc[k]["windows"]["w_7_14p5"]["im_frac"] for k in g_keys_d]
    w_u_14 = [pc[k]["windows"]["w_1_14"]["im_frac"] for k in g_keys_u]
    w_u_7  = [pc[k]["windows"]["w_7_14p5"]["im_frac"] for k in g_keys_u]
    ax.bar(xp - 0.27, w_d_14, width=0.17, color="#dc2626", alpha=0.55, label="1T1L+ [1,14]")
    ax.bar(xp - 0.09, w_d_7,  width=0.17, color="#dc2626", label="1T1L+ [7,14.5]")
    ax.bar(xp + 0.09, w_u_14, width=0.17, color="#2563eb", alpha=0.55, label="1T1L- [1,14]")
    ax.bar(xp + 0.27, w_u_7,  width=0.17, color="#2563eb", label="1T1L- [7,14.5]")
    ax.axhline(1.0, color="#111827", ls="--", lw=1.1, label="Exact IM (1.0)")
    ax.axhline(0.0, color="#6b7280", ls=":",  lw=1.1, label="NVS (0.0)")
    ax.set_xticks(xp); ax.set_xticklabels(g_lbls, fontsize=8.0)
    ax.set_ylabel("IM Fraction (PDE - NVS) / (IM - NVS)")
    ax.set_ylim(-0.08, 1.18)
    ax.set_title("(b) 3D Grazing PDE Window & Grid IMfrac Audit (C1)")
    ax.grid(True, axis="y", alpha=0.25); ax.legend(loc="upper right", fontsize=6.4, ncol=2, framealpha=0.92)

    # Panel 1c: Stratified Methalox PB — Least-Damped 1T Branch + Upper Branch + Steady nr=20 PDE (m6!)
    ax = axes[2]
    spb = bases["stratified_pb_b20_n25"]
    rls = [0.045, 0.065, 0.085, 0.130]
    ax.plot(rls, [spb[f"RL{int(r*1000):03d}"]["a_1T"] for r in rls], "o-", color="#1d4ed8", lw=2.1, label="Strat. PB 1T (least-damped)")
    ax.plot(rls[:3], [spb[f"RL{int(r*1000):03d}"]["a_1T_upper"] for r in rls[:3]], "o--", color="#93c5fd", lw=1.4, label="Strat. PB 1T (upper branch)")
    ax.plot(rls, [spb[f"RL{int(r*1000):03d}"]["a_1T1L_up"] for r in rls], "s--", color="#059669", lw=1.7, label="Strat. PB 1T1L- (up duct)")
    ax.plot(rls, [spb[f"RL{int(r*1000):03d}"]["a_1T1L_down"] for r in rls], "^:", color="#dc2626", lw=1.7, label="Strat. PB 1T1L+ (down duct)")
    pde_r20_stat = exp2["e2c_r20_stat_cr00"]["branch_1T"]["alpha"]
    ax.scatter([0.085], [pde_r20_stat], color="#f59e0b", marker="*", s=160, edgecolors="#111827", lw=0.7, zorder=7, label=f"3D PDE nr=20 ({pde_r20_stat:+.3f})")
    ax.set_xlabel("Wall-Liner Resistance R_L")
    ax.set_ylabel("Decay Rate alpha")
    ax.set_title("(c) Stratified Methalox Cheb PB vs nr=20 PDE (m6)")
    ax.grid(True, alpha=0.25); ax.legend(loc="lower right", fontsize=6.7, framealpha=0.92)

    fig.savefig(RES_DIR / "fig_exp026_ingard_myers_pb.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: Grazing Detuning + Off-Design kappa_g (M3), nr=20 Audit, & Like-for-Like Mc=0.20 (M4) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), constrained_layout=True)

    # Panel 2a: Detuning cliff, compensation recovery & off-design kappa_g robustness (M3)
    ax = axes[0]
    crs = [0.0, 0.20, 0.35, 0.50]
    a_res = [exp2[k]["branch_1T"]["alpha"] for k in ("e2a_stat_cr00_bl00", "e2a_graz_cr20_bl00", "e2a_graz_cr35_bl00", "e2a_graz_cr50_bl00")]
    a_off_hyb = [
        exp2["e2e_off_hyb_cr00"]["branch_1T"]["alpha"],
        exp2["e2e_off_hyb_cr20"]["branch_1T"]["alpha"],
        exp3["e3a_hyb_1T"]["branch_1T"]["alpha"],
        exp2["e2e_off_hyb_cr50"]["branch_1T"]["alpha"],
    ]
    a_cons_hyb = [
        exp2["e2e_cons_hyb_cr00"]["branch_1T"]["alpha"],
        exp2["e2e_cons_hyb_cr20"]["branch_1T"]["alpha"],
        exp2["e2e_cons_hyb_cr35"]["branch_1T"]["alpha"],
        exp2["e2e_cons_hyb_cr50"]["branch_1T"]["alpha"],
    ]
    ax.plot(crs, a_res, "o-", color="#dc2626", lw=2.0, label="Static 1% uncomp. (1T)")
    ax.plot(crs, a_off_hyb, "s--", color="#2563eb", lw=1.7, label="3Z+Hub des=0.35 (off-des 1T)")
    ax.plot(crs, a_cons_hyb, "^-", color="#059669", lw=1.9, label="3Z+Hub cons. des=0.20 (1T)")
    ax.scatter([0.35, 0.50], [exp2["e2b_comp_cr35_bl35"]["branch_1T"]["alpha"], exp2["e2b_comp_cr50_bl50"]["branch_1T"]["alpha"]],
               color="#f59e0b", marker="*", s=135, zorder=6, edgecolors="#111827", lw=0.6, label="Matched unif. comp. (1T)")
    ax.set_xlabel("Actual Guess Grazing Coefficient kappa_g")
    ax.set_ylabel("1T Branch Decay Rate alpha ([4, 22])")
    ax.set_title("(a) Grazing Cliff & Off-Design kappa_g Margin (M3)")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper left", fontsize=6.7, framealpha=0.92)

    # Panel 2b: Steady (rhs=3.1e-7) nr=20 n=0.25 Verification
    ax = axes[1]
    k20 = ["e2c_r20_bare_n25", "e2c_r20_stat_cr00", "e2c_r20_graz_uncomp", "e2c_r20_graz_comp"]
    l20 = ["Bare\n(nr=20)", "Static\n(cr=0)", "Grazing\nUncomp.", "Grazing\nComp."]
    v20 = [(exp2[k]["branch_1T"]["alpha"] if exp2[k].get("branch_1T") else exp2[k]["alpha"]) for k in k20]
    cols20 = ["#94a3b8", "#2563eb", "#dc2626", "#059669"]
    bars = ax.bar(np.arange(4), v20, color=cols20, edgecolor="#1e293b", lw=0.7)
    for b_, vv in zip(bars, v20):
        ax.text(b_.get_x() + b_.get_width() / 2, vv - 0.003, f"{vv:+.4f}", ha="center", va="top", fontsize=7.9, color="#0f172a", fontweight="bold")
    ax.axhline(0.0, color="#111827", lw=0.9)
    ax.set_ylim(min(v20) * 1.18, 0.006)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(l20, fontsize=8.5)
    ax.set_ylabel("1T Decay Rate alpha (nr=20, rhs=3.1e-7)")
    ax.set_title("(b) Steady nr=20 n=0.25 Grazing Audit")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 2c: High-Mach Mc=0.20 Like-for-Like 1% vs 2% Matrix (M4: 88% vs 95% recovery!)
    ax = axes[2]
    kmc = ["e2d_Mc20_sig1_stat", "e2d_Mc20_sig1_uncomp", "e2d_Mc20_sig1_RL0", "e2d_Mc20_sig2_stat", "e2d_Mc20_sig2_uncomp", "e2d_Mc20_sig2_comp"]
    lmc = ["1%\ncr=0", "1%\nUncomp", "1% Comp\n(88%)", "2%\ncr=0", "2%\nUncomp", "2% Comp\n(95%)"]
    vmc = [(exp2[k]["branch_1T"]["alpha"] if exp2[k].get("branch_1T") else exp2[k]["alpha"]) for k in kmc]
    colsmc = ["#60a5fa", "#dc2626", "#f59e0b", "#1d4ed8", "#ef4444", "#059669"]
    bars = ax.bar(np.arange(6), vmc, color=colsmc, edgecolor="#1e293b", lw=0.7)
    for b_, vv in zip(bars, vmc):
        ax.text(b_.get_x() + b_.get_width() / 2, vv - 0.0035, f"{vv:+.3f}", ha="center", va="top", fontsize=7.4, color="#0f172a", fontweight="bold")
    ax.axhline(0.0, color="#111827", lw=0.9)
    ax.set_ylim(min(vmc) * 1.18, 0.007)
    ax.set_xticks(np.arange(6)); ax.set_xticklabels(lmc, fontsize=7.6)
    ax.set_ylabel("1T Decay Rate alpha (Mc=0.20, cr=0.50)")
    ax.set_title("(c) High-Mach Like-for-Like 1% vs 2% Recovery (M4)")
    ax.grid(True, axis="y", alpha=0.25)

    fig.savefig(RES_DIR / "fig_exp026_grazing_detuning_compensation.png", dpi=180)
    plt.close(fig)

    # --- Figure 3 (2x2 Clean Separation! Resolves m11, M1, M2, m1) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), constrained_layout=True)

    # Panel 3a: 1T vs 1T1L Pareto Frontier (m11: distinct markers & colors for x=0.28 vs x=0.38!)
    ax = axes[0, 0]
    pts = [
        ("Unif. Uncomp.",       exp2["e2a_graz_cr35_bl35"], "#dc2626", "X", 90),
        ("Unif. Comp.",         exp2["e2b_comp_cr35_bl35"], "#f59e0b", "s", 70),
        ("2-Zone Naive",        exp3["e3a_2zone_naive_1T"], "#8b5cf6", "^", 75),
        ("3-Zone x=0.28",       exp3["e3a_3zone_x28_1T"],   "#2563eb", "o", 70),
        ("3-Zone x=0.32 + Hub", exp3["e3a_hyb_1T"],         "#059669", "*", 170),
        ("3-Zone x=0.38",       exp3["e3a_3zone_x38_1T"],   "#0891b2", "P", 85),
        ("5% Cav + 5 Baf",      exp3["e3a_cav5_baf_1T"],    "#111827", "D", 70),
    ]
    for lbl, d_, col, mk, sz in pts:
        x_v = -d_["branch_1T"]["alpha"]
        y_v = -d_["branch_1T1L"]["alpha"] if d_.get("branch_1T1L") else 0.0
        ax.scatter([x_v], [y_v], color=col, marker=mk, s=sz, zorder=5, label=lbl)
    ax.set_xlim(0.070, 0.128)
    ax.set_ylim(0.028, 0.068)
    ax.set_xlabel("1T Branch Damping -alpha_1T ([4, 22])")
    ax.set_ylabel("Least-Damped 1T1L Damping -alpha_1T1L ([10, 39])")
    ax.set_title("(a) Modal-Node 1T vs 1T1L Pareto (Active Grazing)")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    # Panel 3b: Dedicated Nonlinear 1T Bombs to t=110 (Single RMS Metric! Shows t<=55 vs t>=80 crossover & Cd_L=2.0!)
    ax = axes[0, 1]
    nl_1t = [
        ("e3c_nl_bare_1T_A08",     "Bare 1T (growing)",            "#dc2626", "-",  1.9),
        ("e3c_nl_cav5_1T_A08",     "5% Cav+5 Baf (0.047% DC)",     "#111827", ":",  1.8),
        ("e3c_nl_unif_graz_1T",    "1% Unif. Uncomp. (Cd=1.0)",    "#f59e0b", "--", 1.7),
        ("e3c_nl_unif_comp_1T",    "1% Unif. Comp. (Cd=1.0)",      "#d97706", "-.", 1.7),
        ("e3c_nl_hyb_Cd20_1T_A08", "Hybrid 3Z+Hub (Cd=2.0)",       "#0891b2", "--", 1.7),
        ("e3c_nl_hyb_1T_A08",      "Hybrid 3Z+Hub (Cd=1.0)",       "#059669", "-",  2.2),
    ]
    for k_, lbl_, col_, ls_, lw_ in nl_1t:
        pl = plots3[k_]
        ax.semilogy(pl["t"], np.maximum(pl["rms_pct"], 1e-4), color=col_, ls=ls_, lw=lw_, label=lbl_)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Chamber Pressure RMS p'/p_bar (%)")
    ax.set_ylim(5e-4, 8.0)
    ax.set_title("(b) Nonlinear 1T A0=8% Bombs (t=110, Early vs Late)")
    ax.grid(True, which="both", alpha=0.22); ax.legend(loc="lower left", fontsize=7.2, framealpha=0.92)

    # Panel 3c: Dedicated nr=20 n=0.50 1R AC Limit-Cycle Quench to t=180 (Single 1R AC Metric! M2, m11)
    ax = axes[1, 0]
    a_c5 = exp3["e3b_r20_cav5_baf"]["alpha_1R_ac_bin"]
    a_h35 = exp3["e3b_r20_hyb_hub035_180"]["alpha_1R_ac_bin"]
    a_h70 = exp3["e3b_r20_hyb_hub070_180"]["alpha_1R_ac_bin"]
    r20_pl = [
        ("e3b_r20_bare",           "Bare 3D nr=20 (LC ~21.1%)",           "#dc2626", "-",  1.9),
        ("e3b_r20_dual_e25",       "E025 Dual Wall (LC ~12.5%)",          "#9333ea", "-.", 1.7),
        ("e3b_r20_cav5_baf",       f"5% Cav+5 Baf (a={a_c5:+.3f})",       "#111827", ":",  1.9),
        ("e3b_r20_hyb_hub035_180", f"Hybrid+0.35% Hub (a={a_h35:+.3f})",  "#2563eb", "-",  2.0),
        ("e3b_r20_hyb_hub070_180", f"Hybrid+0.70% Hub (a={a_h70:+.3f})",  "#059669", "--", 2.0),
    ]
    for k_, lbl_, col_, ls_, lw_ in r20_pl:
        pl = plots3[k_]
        ax.semilogy(pl["t"], np.maximum(pl["a1R_ac_env_pct"], 1e-3), color=col_, ls=ls_, lw=lw_, label=lbl_)
    ax.set_xlabel("Time t")
    ax.set_ylabel("1R Modal AC Std (%)")
    ax.set_ylim(2e-3, 35.0)
    ax.set_title("(c) nr=20 n=0.50 1R Limit-Cycle Quench & Decay Rates (M2)")
    ax.grid(True, which="both", alpha=0.22); ax.legend(loc="lower left", fontsize=7.3, framealpha=0.92)

    # Panel 3d: True Fixed-dt CRN n=8 t=140 Stochastic Shootout (incl. unif_comp! m1)
    ax = axes[1, 1]
    ens = exp4["ensembles"]
    ekeys = ["bare", "unif_graz", "unif_comp", "hyb_3z_hub", "cav5_baf"]
    elbls = ["Bare\n(growing)", "1% Unif.\nUncomp.", "1% Unif.\nComp.", "Baffle-Free\n3Z+0.35% Hub", "5% Cav +\n5 Baffles"]
    ecols = ["#ef4444", "#f59e0b", "#fbbf24", "#10b981", "#2563eb"]
    means = [ens[k]["rms_late_mean_pct"] for k in ekeys]
    stds = [ens[k]["rms_late_std_pct"] for k in ekeys]
    xpos = np.arange(len(ekeys))
    ax.bar(xpos, means, yerr=stds, capsize=4, width=0.58, color=ecols, alpha=0.88, edgecolor="#1e293b", lw=0.8)
    for i, k in enumerate(ekeys):
        vals = ens[k]["rms_late_vals_pct"]
        jit = np.linspace(-0.14, 0.14, len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, color="#0f172a", s=20, zorder=5)
        y_txt = max(max(vals), means[i] + stds[i]) + 0.10
        ax.text(i, y_txt, f"{means[i]:.2f}+/-{stds[i]:.2f}%", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(xpos); ax.set_xticklabels(elbls, fontsize=7.8)
    ax.set_ylabel("Late-Window RMS p'/p_bar (%, t in [80, 140])")
    ax.set_ylim(0, max(max(ens[k]["rms_late_vals_pct"]) for k in ekeys) + 0.65)
    ax.set_title("(d) Fixed-dt CRN Stochastic Shootout (n=8, t=140, incl. Unif. Comp.)")
    ax.grid(True, axis="y", alpha=0.25)

    fig.savefig(RES_DIR / "fig_exp026_modal_node_hybrid_stoch.png", dpi=180)
    plt.close(fig)


def main():
    t0 = time.time()
    exp1_only = ("--exp1-only" in sys.argv)
    exp1 = run_exp1()
    if exp1_only:
        print(f"\nExp 1 ONLY completed in {(time.time() - t0)/60:.2f} min", flush=True)
        return

    bases_meta, exp2, exp3_bundle, exp4 = run_exp2_3_4()
    make_figures(exp1, bases_meta, exp2, exp3_bundle, exp4)

    out = e25._clean_json(dict(
        entry="026",
        kernel_sha=get_kernel_sha(),
        physics_cache_sha=get_physics_cache_sha(),
        exp1=exp1,
        bases=bases_meta,
        exp2=exp2,
        exp3=exp3_bundle["metrics"],
        exp4=exp4,
    ))
    json_path = RES_DIR / "exp026_metrics.json"
    blob = json.dumps(out, indent=2, sort_keys=True) + "\n"
    json_path.write_text(blob, encoding="utf-8")
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    print(f"\nDONE in {(time.time() - t0)/60:.2f} min | JSON SHA-256 = {sha}", flush=True)


if __name__ == "__main__":
    main()
