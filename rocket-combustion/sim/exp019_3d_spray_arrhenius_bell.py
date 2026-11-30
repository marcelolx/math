"""
Entry 019: First-Principles Two-Phase Spray Vaporization & Finite-Rate Arrhenius Combustion
in the 3D Transonic Bell — Automatic DC-Blocking, Subcritical k=0 Collapse vs. Priem-Heidmann
Transverse Triggering, Thermal-Stratification Retuning & 4-Seed Stochastic Audit
==============================================================================================

Replaces the phenomenological cubic Crocco flame (n_p=0.34, omega_hp=0.50, kappa_nl=4.5,
Erlang-4 delay) used in Entries 000-018 with a mass- and total-energy-conserving 7-equation
Eulerian two-phase spray-vaporization + finite-rate bimolecular Arrhenius combustion solver
coupled directly into our hardened Entry 018 stretched-grid 3D cylindrical compressible
Navier-Stokes smooth transonic bell with adiabatic no-slip outer walls and exact-area ports.

Zero ad-hoc omega_hp, zero ad-hoc kappa_nl, zero ad-hoc Erlang-4 feed delay:
  d(rho)/dt       + div(rho u)         = 0
  d(rho u)/dt     + div(rho u u + p I) = div(tau)
  d(E)/dt         + div((E+p) u)       = div(tau.u - q) + Q_c * w_rxn - L_v * w_vap
  d(rho_l)/dt     + div(rho_l u)       = -w_vap
  d(rho_v)/dt     + div(rho_v u)       = div((mu/Sc) rho grad Y_v) + w_vap - w_rxn

where:
  w_vap = k_v * rho_l * (p/P_bar)^alpha_p * (T/T_b)^alpha_T * Sh_eff(u_perp)
  w_rxn = A_rxn * rho_v * (p/P_bar)^n_rxn * exp(-theta_a * (T_b/T - 1))
  Sh_eff(u_perp) = 1 + beta_u * (sqrt(v^2 + w^2 + eps_u^2) - eps_u) / c_b  (Ranz-Marshall)

Exact Total-Energy Conservation Theorem:
  E_total = E + Q_c * rho_v + (Q_c - L_v) * rho_l has IDENTICALLY ZERO chemical source,
  conserving both total mass and E_total to ~1e-16 in closed/periodic reacting curved bells.

Four Experiments:
  Exp 1 -- Exact Conservation (mass & E_total ~1e-16), Analytical Two-Stage Reactant-Depletion
           Transfer Function (automatic DC-blocking H_p(0)=0), Complex-Step 1D/Quasi-3D
           Jacobian Spectral Anchor (nx=48 & 64) vs. 3D Straight PDE, and tol=1e-9 Steady
           Reacting Smooth-Bell Bases (nr=14 & nr=20) with Equilibrium Drift Check.
  Exp 2 -- Physical Spray-Arrhenius k=0 Chugging & Subcritical Fold Audit (zero kappa_nl):
           Linear psi-sweep + 2D (psi, A_0 <= 0.12) nonlinear bulk-pulse scan in the 3D
           no-slip outer-wall smooth bell testing whether physical reactant exhaustion kills
           Entry 018's subcritical k=0 chugging at psi=0.25-0.35.
  Exp 3 -- Bare-Bell Spray-Arrhenius Instability, Thermal-Stratification Cavity Retuning,
           Priem-Heidmann Ranz-Marshall Transverse Velocity Stripping (beta_u > 0) & Radially
           Converged 6-Mode Quench (nr=14 & nr=20, free-slip vs. adiabatic no-slip wall).
  Exp 4 -- Coupled-Path Brownian dt-Invariance & 4-Seed Ensemble Stochastic Turbulence Audit
           (seeds 11, 22, 33, 44) testing whether Entry 018's no-slip outer-wall flip to k=0
           survives real two-phase spray-Arrhenius combustion.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eig, solve
from scipy.optimize import brentq
from scipy.special import jn_zeros, jnp_zeros, jv, jvp

GAMMA = 1.25
P_BAR = 1.0 / GAMMA        # 0.80
T_B = 1.0 / GAMMA          # 0.80 (burned sound speed c_b = 1.0, rho_b = 1.0)
RHO_BAR = 1.0
CP = GAMMA / (GAMMA - 1.0) # 5.0
L_A = 1.5
PR = 0.72
SC = 0.72

S11 = float(jnp_zeros(1, 1)[0])
S21 = float(jnp_zeros(2, 1)[0])
S31 = float(jnp_zeros(3, 1)[0])
S02 = float(jnp_zeros(0, 2)[0])
R0_1R = float(jn_zeros(0, 1)[0] / S02)

# Baseline first-principles two-phase spray-Arrhenius parameters (zero kappa_nl, zero omega_hp!)
SPRAY_DEF = dict(
    Theta=2.4,      # T_b / T_in = 2.4 -> T_in = 0.3333, c_in = 0.6455, rho_in = 2.4
    kv=0.55,        # Spray vaporization rate constant
    Arxn=26.0,      # Bimolecular Arrhenius pre-exponential
    theta_a=6.5,    # Dimensionless activation energy E_a / (R T_b) (Zeldovich beta_Z = 3.79 << 8.5)
    n_rxn=2.2,      # Pressure-reaction order
    alpha_p=1.0,    # Vaporization pressure exponent
    alpha_T=0.5,    # Vaporization temperature exponent
    L_vap=0.05,     # Latent heat of vaporization
    beta_u=0.0,     # Ranz-Marshall transverse velocity stripping coefficient (0 for pure Arrhenius)
    eps_u=0.02,     # Smooth C-inf slip regularization (zero linear derivative at u_perp = 0)
)

# Isothermal Entry 018 cavity frequencies vs. thermally stratified spray-bell retuned frequencies
WH_ISO = dict(w1T=1.7175, w2T=3.376, w1L=2.09, w1R=S02)
TAU_INJ_DEF = 1.0

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


# ---------------------------------------------------------------------------
# 1. Geometry, Non-Uniform MUSCL & 7-Variable Contact-Consistent HLLC
# ---------------------------------------------------------------------------

def isentropic_area_ratio(M: float) -> float:
    gp = GAMMA + 1.0; gm = GAMMA - 1.0
    return (1.0 / M) * ((2.0 / gp) * (1.0 + 0.5 * gm * M * M)) ** (gp / (2.0 * gm))


def nozzle_R_smooth_3d(x: np.ndarray, M_c: float, L_n: float = 0.60, s_max: float = 0.28):
    R_t = float(np.sqrt(1.0 / isentropic_area_ratio(M_c)))
    k_t = 0.5 * (np.pi ** 2) * (1.0 - R_t) / (L_n * L_n)
    R = np.ones_like(x, dtype=float); dR = np.zeros_like(x, dtype=float)
    x_t = L_A + L_n
    m1 = (x > L_A) & (x <= x_t); s1 = (x[m1] - L_A) / L_n
    R[m1] = R_t + 0.5 * (1.0 - R_t) * (1.0 + np.cos(np.pi * s1))
    dR[m1] = -0.5 * np.pi * (1.0 - R_t) * np.sin(np.pi * s1) / L_n
    m2 = x > x_t; y = x[m2] - x_t; u = k_t * y / s_max
    R[m2] = R_t + (s_max * s_max / k_t) * (np.logaddexp(u, -u) - np.log(2.0))
    dR[m2] = s_max * np.tanh(u)
    return R, dR


def stretched_faces_left(n: int, L: float, beta: float) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n + 1)
    return L * s if beta <= 1e-9 else L * (1.0 - np.tanh(beta * (1.0 - s)) / np.tanh(beta))


def stretched_faces_right(n: int, L: float, beta: float) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n + 1)
    return L * s if beta <= 1e-9 else L * (np.tanh(beta * s) / np.tanh(beta))


def van_leer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = a * b
    return np.where(ab > 0.0, 2.0 * ab / np.where(ab > 0.0, a + b, 1.0), 0.0)


def hllc_7var(rL, vnL, vt1L, vt2L, pL, ylL, yvL, rR, vnR, vt1R, vt2R, pR, ylR, yvR) -> np.ndarray:
    """Exact 7-variable HLLC solver with contact-upwinded species mass fractions (Yl, Yv)."""
    cL = np.sqrt(GAMMA * pL / rL); cR = np.sqrt(GAMMA * pR / rR)
    EL = pL / (GAMMA - 1.0) + 0.5 * rL * (vnL * vnL + vt1L * vt1L + vt2L * vt2L)
    ER = pR / (GAMMA - 1.0) + 0.5 * rR * (vnR * vnR + vt1R * vt1R + vt2R * vt2R)
    sL = np.minimum(vnL - cL, vnR - cR); sR = np.maximum(vnL + cL, vnR + cR)
    den = rL * (sL - vnL) - rR * (sR - vnR)
    den = np.where(np.abs(den) > 1e-14, den, 1e-14)
    sS = (pR - pL + rL * vnL * (sL - vnL) - rR * vnR * (sR - vnR)) / den
    FL = np.stack([rL * vnL, rL * vnL * vnL + pL, rL * vnL * vt1L, rL * vnL * vt2L, vnL * (EL + pL)], axis=0)
    FR = np.stack([rR * vnR, rR * vnR * vnR + pR, rR * vnR * vt1R, rR * vnR * vt2R, vnR * (ER + pR)], axis=0)
    dLS = np.where(np.abs(sL - sS) > 1e-14, sL - sS, 1e-14)
    dLn = np.where(np.abs(sL - vnL) > 1e-14, sL - vnL, 1e-14)
    fL = rL * (sL - vnL) / dLS
    UsL = np.stack([fL, fL * sS, fL * vt1L, fL * vt2L, fL * (EL / rL + (sS - vnL) * (sS + pL / (rL * dLn)))], axis=0)
    FsL = FL + sL * (UsL - np.stack([rL, rL * vnL, rL * vt1L, rL * vt2L, EL], axis=0))
    dRS = np.where(np.abs(sR - sS) > 1e-14, sR - sS, 1e-14)
    dRn = np.where(np.abs(sR - vnR) > 1e-14, sR - vnR, 1e-14)
    fR = rR * (sR - vnR) / dRS
    UsR = np.stack([fR, fR * sS, fR * vt1R, fR * vt2R, fR * (ER / rR + (sS - vnR) * (sS + pR / (rR * dRn)))], axis=0)
    FsR = FR + sR * (UsR - np.stack([rR, rR * vnR, rR * vt1R, rR * vt2R, ER], axis=0))
    F5 = np.where(sL >= 0.0, FL, np.where(sS >= 0.0, FsL, np.where(sR >= 0.0, FsR, FR)))
    fm = F5[0]
    F_rl = np.where(fm >= 0.0, fm * ylL, fm * ylR)
    F_rv = np.where(fm >= 0.0, fm * yvL, fm * yvR)
    return np.concatenate([F5, F_rl[None], F_rv[None]], axis=0)


def inlet_spray_3d(p_i, m_in: float, Theta: float, m_port: np.ndarray | None = None):
    """Entropy-jump-safe isentropic cold-spray inlet (p_g = p_i, T_in0 = T_b/Theta, Y_l=1, Y_v=0)."""
    T_in0 = T_B / Theta; rho_in0 = P_BAR / T_in0
    p_g = np.maximum(p_i, 0.05)
    rho_g = rho_in0 * ((p_g / P_BAR) ** (1.0 / GAMMA))
    m_tgt = m_in if m_port is None else (m_in - m_port)
    ux_g = m_tgt / rho_g
    z = np.zeros_like(ux_g)
    return rho_g, ux_g, z, z, p_g, np.ones_like(ux_g), z


def outlet_mc_choked_7var(rho_i, ux_i, ur_i, ut_i, p_i, yl_i, yv_i, M_c: float):
    c_i = np.sqrt(GAMMA * p_i / rho_i)
    Jp = ux_i + (2.0 / (GAMMA - 1.0)) * c_i
    c_g = np.maximum(Jp / (M_c + 2.0 / (GAMMA - 1.0)), 0.15)
    ux_g = M_c * c_g; rat = c_g / np.maximum(c_i, 1e-10)
    rho_g = rho_i * (rat ** (2.0 / (GAMMA - 1.0)))
    p_g = p_i * (rat ** (2.0 * GAMMA / (GAMMA - 1.0)))
    return rho_g, ux_g, ur_i.copy(), ut_i.copy(), p_g, yl_i.copy(), yv_i.copy()


def build_3d_geom(
    nx: int, nr: int, nth: int, M_c: float = 0.12, L_n: float = 0.60, L_d: float = 0.45,
    mode: str = "bell_smooth", x_stretch: float = 0.0, eta_stretch: float = 0.0,
):
    L_tot = L_A if mode in ("straight", "periodic_bump", "closed") else (L_A + L_n + L_d)
    dth = 2.0 * np.pi / nth
    xf = stretched_faces_left(nx, L_tot, x_stretch); dx_c = np.diff(xf); xc = 0.5 * (xf[:-1] + xf[1:])
    etaf = stretched_faces_right(nr, 1.0, eta_stretch); deta_c = np.diff(etaf); etac = 0.5 * (etaf[:-1] + etaf[1:])
    thc = (np.arange(nth) + 0.5) * dth

    dx_f = np.empty(nx + 1); dx_f[1:-1] = xc[1:] - xc[:-1]
    if mode == "periodic_bump":
        dx_f[0] = 0.5 * (dx_c[-1] + dx_c[0]); dx_f[-1] = dx_f[0]
    else:
        dx_f[0] = dx_c[0]; dx_f[-1] = dx_c[-1]
    dx_span = dx_f[:-1] + dx_f[1:]

    deta_f = np.empty(nr + 1); deta_f[1:-1] = etac[1:] - etac[:-1]
    deta_f[0] = deta_c[0]; deta_f[-1] = deta_c[-1]
    deta_span = deta_f[:-1] + deta_f[1:]

    wR_xf = np.full(nx + 1, 0.5); wR_xf[1:-1] = (xf[1:-1] - xc[:-1]) / dx_f[1:-1]
    if mode == "periodic_bump":
        wR_xf[0] = (0.5 * dx_c[-1]) / dx_f[0]; wR_xf[-1] = wR_xf[0]
    wL_xf = 1.0 - wR_xf
    wR_ef = np.full(nr + 1, 0.5); wR_ef[1:-1] = (etaf[1:-1] - etac[:-1]) / deta_f[1:-1]
    wL_ef = 1.0 - wR_ef

    def R_and_dR(xv):
        if mode in ("straight", "closed"):
            return np.ones_like(xv), np.zeros_like(xv)
        if mode == "periodic_bump":
            s = np.sin(np.pi * xv / L_tot); c = np.cos(np.pi * xv / L_tot)
            R = np.sqrt(1.0 - 0.35 * s * s); dR = -0.35 * (np.pi / L_tot) * s * c / R
            return R, dR
        return nozzle_R_smooth_3d(xv, M_c, L_n)

    Rf, dRf = R_and_dR(xf); Rm, dRm = R_and_dR(xc)
    int_R = (dx_c / 6.0) * (Rf[:-1] + 4.0 * Rm + Rf[1:])
    int_R2 = (dx_c / 6.0) * (Rf[:-1] ** 2 + 4.0 * Rm ** 2 + Rf[1:] ** 2)
    int_R3 = (dx_c / 6.0) * (Rf[:-1] ** 3 + 4.0 * Rm ** 3 + Rf[1:] ** 3)
    d_eta2 = etaf[1:] ** 2 - etaf[:-1] ** 2

    V = 0.5 * int_R2[:, None] * d_eta2[None, :] * dth
    r_bar = (2.0 / 3.0) * ((etaf[1:] ** 3 - etaf[:-1] ** 3) / d_eta2)[None, :] * (int_R3 / int_R2)[:, None]
    Sx = 0.5 * (Rf[:, None] ** 2) * d_eta2[None, :] * dth
    r_xf = (2.0 / 3.0) * ((etaf[1:] ** 3 - etaf[:-1] ** 3) / d_eta2)[None, :] * Rf[:, None]
    S_er = int_R[:, None] * etaf[None, :] * dth
    S_ex = 0.5 * (Rf[1:] ** 2 - Rf[:-1] ** 2)[:, None] * (etaf[None, :] ** 2) * dth
    Sm = np.sqrt(S_er ** 2 + S_ex ** 2)
    nxe = np.where(Sm > 0.0, -S_ex / np.where(Sm > 0.0, Sm, 1.0), 0.0)
    nre = np.where(Sm > 0.0, S_er / np.where(Sm > 0.0, Sm, 1.0), 1.0)
    r_ef = (int_R2 / int_R)[:, None] * etaf[None, :]
    S_th = int_R[:, None] * deta_c[None, :]
    hoop = S_er[:, 1:] - S_er[:, :-1]
    r_thf = (0.5 * d_eta2[None, :] * int_R2[:, None]) / S_th
    dA_in = np.broadcast_to(Sx[0, :, None], (nr, nth)).copy()
    eta_Rp_c = dRm[:, None] * etac[None, :]; eta_Rp_xf = dRf[:, None] * etac[None, :]
    gcl_x = float(np.max(np.abs((Sx[1:] - Sx[:-1]) + (Sm[:, 1:] * nxe[:, 1:] - Sm[:, :-1] * nxe[:, :-1]))))
    gcl_r = float(np.max(np.abs((Sm[:, 1:] * nre[:, 1:] - Sm[:, :-1] * nre[:, :-1]) - hoop)))
    return {
        "xc": xc, "xf": xf, "etac": etac, "etaf": etaf, "thc": thc,
        "dx_c": dx_c, "dx_f": dx_f, "dx_span": dx_span, "wL_xf": wL_xf, "wR_xf": wR_xf,
        "deta_c": deta_c, "deta_f": deta_f, "deta_span": deta_span, "wL_ef": wL_ef, "wR_ef": wR_ef,
        "dth": dth, "L_tot": L_tot, "Rm": Rm, "Rf": Rf, "dA_in": dA_in,
        "V": V[:, :, None], "r_bar": r_bar[:, :, None], "Sx": Sx[:, :, None], "r_xf": r_xf[:, :, None],
        "Sm": Sm[:, :, None], "nxe": nxe[:, :, None], "nre": nre[:, :, None], "r_ef": r_ef[:, :, None],
        "S_th": S_th[:, :, None], "r_thf": r_thf[:, :, None], "hoop": hoop[:, :, None],
        "eta_Rp_c": eta_Rp_c[:, :, None], "eta_Rp_xf": eta_Rp_xf[:, :, None],
        "gcl_x": gcl_x, "gcl_r": gcl_r,
    }


def _wall_ttt_lr(mu: float, u_t, v_t, w_t, du_dx_c, dv_dr_c, dth: float, r_thf):
    inv_rt = 1.0 / r_thf
    du_dx_ext = np.concatenate([du_dx_c[:, :, -1:], du_dx_c, du_dx_c[:, :, :1]], axis=2)
    dv_dr_ext = np.concatenate([dv_dr_c[:, :, -1:], dv_dr_c, dv_dr_c[:, :, :1]], axis=2)
    vL = v_t[:, :, :-1]; vR = v_t[:, :, 1:]
    wL = w_t[:, :, :-1]; wR = w_t[:, :, 1:]
    dw_wL = -2.0 * wL / dth; dw_wR = +2.0 * wR / dth
    div_wL = du_dx_ext[:, :, :-1] + dv_dr_ext[:, :, :-1] + (vL + dw_wL) * inv_rt
    div_wR = du_dx_ext[:, :, 1:]  + dv_dr_ext[:, :, 1:]  + (vR + dw_wR) * inv_rt
    ttt_wL = mu * (2.0 * (dw_wL + vL) * inv_rt - (2.0 / 3.0) * div_wL)
    ttt_wR = mu * (2.0 * (dw_wR + vR) * inv_rt - (2.0 / 3.0) * div_wR)
    return ttt_wL, ttt_wR


def _outer_wall_noslip_fluxes(mu: float, u_last, v_last, w_last, Sm_w, nxe_w, nre_w, r_ef_w, dn_wall):
    u_n = nxe_w * u_last + nre_w * v_last
    u_t1 = -nre_w * u_last + nxe_w * v_last
    tau_nn = -(4.0 / 3.0) * mu * u_n / dn_wall
    tau_nt1 = -mu * u_t1 / dn_wall
    tau_nt2 = -mu * w_last / dn_wall
    fx = nxe_w * tau_nn - nre_w * tau_nt1
    fr = nre_w * tau_nn + nxe_w * tau_nt1
    return Sm_w * fx, Sm_w * fr, Sm_w * r_ef_w * tau_nt2


def _nonuniform_muscl_x(Px, dx_c, dx_f, periodic: bool = False):
    if periodic:
        d_all = np.concatenate([[dx_f[-2]], dx_f, [dx_f[1]]])
        dx_ext = np.concatenate([[dx_c[-1]], dx_c, [dx_c[0]]])
    else:
        d_all = np.concatenate([[dx_f[0]], dx_f, [dx_f[-1]]])
        dx_ext = np.concatenate([[dx_c[0]], dx_c, [dx_c[-1]]])
    dL = d_all[:-1]; dR = d_all[1:]
    slope_L = (Px[:, 1:-1] - Px[:, :-2]) / dL.reshape((1, -1) + (1,) * (Px.ndim - 2))
    slope_R = (Px[:, 2:] - Px[:, 1:-1]) / dR.reshape((1, -1) + (1,) * (Px.ndim - 2))
    s = van_leer(slope_L, slope_R)
    dx_ext = dx_ext.reshape((1, -1) + (1,) * (Px.ndim - 2))
    return Px[:, 1:-2] + 0.5 * dx_ext[:, :-1] * s[:, :-1], Px[:, 2:-1] - 0.5 * dx_ext[:, 1:] * s[:, 1:]


def _nonuniform_muscl_e(Pe, deta_c, deta_f):
    d_all = np.concatenate([[deta_f[0]], deta_f, [deta_f[-1]]])
    dL = d_all[:-1]; dR = d_all[1:]
    sh = (1, 1, -1) + (1,) * (Pe.ndim - 3)
    slope_L = (Pe[:, :, 1:-1] - Pe[:, :, :-2]) / dL.reshape(sh)
    slope_R = (Pe[:, :, 2:] - Pe[:, :, 1:-1]) / dR.reshape(sh)
    s = van_leer(slope_L, slope_R)
    de_ext = np.concatenate([[deta_c[0]], deta_c, [deta_c[-1]]]).reshape(sh)
    return Pe[:, :, 1:-2] + 0.5 * de_ext[:, :, :-1] * s[:, :, :-1], Pe[:, :, 2:-1] - 0.5 * de_ext[:, :, 1:] * s[:, :, 1:]


def spray_energy_params(spray: dict) -> tuple[float, float, float]:
    T_in = T_B / float(spray["Theta"])
    L_vap = float(spray["L_vap"])
    Q_c = CP * (T_B - T_in) + L_vap
    return T_in, Q_c, L_vap


def eval_spray_sources(r_s, p_s, T_s, yl_s, yv_s, v_s, w_s, spray: dict):
    """Evaluate physical two-phase spray vaporization & finite-rate Arrhenius combustion rates.
    Azimuthal Ranz-Marshall cross-flow stripping uses w_s (strictly 0 on axisymmetric steady bases,
    preserving exact tol=1e-9 equilibrium and zero linear derivative at w=0)."""
    kv = float(spray["kv"]); Arxn = float(spray["Arxn"]); theta_a = float(spray["theta_a"])
    n_rxn = float(spray["n_rxn"]); ap = float(spray["alpha_p"]); aT = float(spray["alpha_T"])
    beta_u = float(spray.get("beta_u", 0.0)); eps_u = float(spray.get("eps_u", 0.02))
    sh_eff = 1.0
    if beta_u > 0.0:
        sh_eff = 1.0 + beta_u * (np.sqrt(w_s * w_s + eps_u * eps_u) - eps_u)
    w_vap = kv * (r_s * yl_s) * ((p_s / P_BAR) ** ap) * ((T_s / T_B) ** aT) * sh_eff
    arg = np.clip(-theta_a * (T_B / np.maximum(T_s, 0.05) - 1.0), -40.0, 12.0)
    w_rxn = Arxn * (r_s * yv_s) * ((p_s / P_BAR) ** n_rxn) * np.exp(arg)
    return w_vap, w_rxn


# ---------------------------------------------------------------------------
# 2. Independent Analytical & Complex-Step 1D Spectral Anchors
# ---------------------------------------------------------------------------

def analytic_spray_transfer_function(omega: np.ndarray, omega_v: float, omega_r: float,
                                     alpha_vap: float, alpha_rxn: float) -> dict:
    """Exact two-stage reactant-depletion linear transfer function proving automatic DC-blocking:
      H_p(iw) = [iw/(iw+w_r)] * a_rxn + [w_r/(iw+w_r)] * [iw/(iw+w_v)] * a_vap  -> H_p(0) === 0!
      H_m(iw) = (w_r * w_v) / ((iw + w_r) * (iw + w_v))                         -> H_m(0) === 1!
    """
    s = 1j * omega
    Hp = (s / (s + omega_r)) * alpha_rxn + (omega_r / (s + omega_r)) * (s / (s + omega_v)) * alpha_vap
    Hm = (omega_r * omega_v) / ((s + omega_r) * (s + omega_v))
    return {"Hp": Hp, "Hm": Hm, "Hp_dc": complex(Hp[0]) if omega[0] == 0.0 else 0j, "Hm_dc": complex(Hm[0]) if omega[0] == 0.0 else 1.0 + 0j}


def exact_1d_spray_spectrum(
    spray: dict, psi: float = 0.25, nx: int = 48, Re: float = 500.0, M_c: float = 0.12,
    use_feed: bool = True, s_mn: float = 0.0,
) -> dict:
    """Exact Newton-converged 1D/quasi-3D reacting spray-Arrhenius steady state & complex-step
    Jacobian eigenvalues (matching the exact 3D straight-chamber governing equations)."""
    dx = L_A / nx; mu = 1.0 / Re; k_th = GAMMA * mu / ((GAMMA - 1.0) * PR); D_v = mu / SC
    Theta = float(spray["Theta"]); T_in, Q_c, L_vap = spray_energy_params(spray)
    kv = float(spray["kv"]); Arxn = float(spray["Arxn"]); theta_a = float(spray["theta_a"])
    n_rxn = float(spray["n_rxn"]); ap = float(spray["alpha_p"]); aT = float(spray["alpha_T"])
    rho_in0 = P_BAR / T_in; a_exp = 2.0 / (GAMMA - 1.0); mdot0 = M_c
    xs = (np.arange(nx) + 0.5) * dx

    def from_U(U):
        rho = U[0]; u = U[1] / rho
        p = (GAMMA - 1.0) * (U[2] - 0.5 * rho * u * u)
        return rho, u, p, p / rho, U[3], U[4]

    def flux_1d(rho, u, p, rl, rv):
        E = p / (GAMMA - 1.0) + 0.5 * rho * u * u
        return np.array([rho * u, rho * u * u + p, (E + p) * u, rl * u, rv * u])

    def rusanov(rL, uL, pL, rlL, rvL, rR, uR, pR, rlR, rvR):
        cL = np.sqrt(GAMMA * pL / rL); cR = np.sqrt(GAMMA * pR / rR)
        s = np.maximum(np.abs(uL) + cL, np.abs(uR) + cR)
        FL = flux_1d(rL, uL, pL, rlL, rvL); FR = flux_1d(rR, uR, pR, rlR, rvR)
        UL = np.array([rL, rL * uL, pL / (GAMMA - 1.0) + 0.5 * rL * uL * uL, rlL, rvL])
        UR = np.array([rR, rR * uR, pR / (GAMMA - 1.0) + 0.5 * rR * uR * uR, rlR, rvR])
        return 0.5 * (FL + FR) - 0.5 * s * (UR - UL)

    def rhs_vec(state, p_base=None, p_in_base=None, freeze_feed=False):
        U = state[:5 * nx].reshape(5, nx)
        idx = 5 * nx
        m_inj = state[idx] if use_feed else mdot0
        if use_feed:
            idx += 1
        w_perp = state[idx:idx + nx] if s_mn > 0.0 else None

        rho, u, p, T, rl, rv = from_U(U)
        # Entropy-jump-safe isentropic cold-spray inlet matching 3D solver exactly!
        p_in = p[0]
        rho_in = rho_in0 * ((p_in / P_BAR) ** (1.0 / GAMMA))
        u_in = m_inj / rho_in
        rl_in = rho_in; rv_in = 0.0 * rho_in

        # Choked Marble-Candel outlet at burned Mach M_c
        c_end = np.sqrt(GAMMA * p[-1] / rho[-1])
        Jp = u[-1] + a_exp * c_end
        c_out = Jp / (M_c + a_exp); u_out = M_c * c_out; rat = c_out / c_end
        rho_out = rho[-1] * (rat ** a_exp); p_out = p[-1] * (rat ** (GAMMA * a_exp))
        rl_out = rl[-1] * (rho_out / rho[-1]); rv_out = rv[-1] * (rho_out / rho[-1])

        r_ext = np.concatenate([[rho_in], rho, [rho_out]])
        u_ext = np.concatenate([[u_in], u, [u_out]])
        p_ext = np.concatenate([[p_in], p, [p_out]])
        rl_ext = np.concatenate([[rl_in], rl, [rl_out]])
        rv_ext = np.concatenate([[rv_in], rv, [rv_out]])

        def va_recon(q):
            qe = np.concatenate([[q[0]], q, [q[-1]]])
            dl = qe[1:-1] - qe[:-2]; dr = qe[2:] - qe[1:-1]; eps = 1e-12
            s_va = np.where((dl.real * dr.real) > 0.0, (dl * dr * (dl + dr)) / (dl * dl + dr * dr + eps), 0.0)
            return q[:-1] + 0.5 * s_va[:-1], q[1:] - 0.5 * s_va[1:]

        rL, rR = va_recon(r_ext); uL, uR = va_recon(u_ext); pL, pR = va_recon(p_ext)
        rlL, rlR = va_recon(rl_ext); rvL, rvR = va_recon(rv_ext)
        F = rusanov(rL, uL, pL, rlL, rvL, rR, uR, pR, rlR, rvR)
        F[:, 0] = flux_1d(rho_in, u_in, p_in, rl_in, rv_in)
        F[:, -1] = flux_1d(rho_out, u_out, p_out, rl_out, rv_out)
        res = -(F[:, 1:] - F[:, :-1]) / dx

        du_f = np.zeros(nx + 1, dtype=U.dtype); du_f[1:-1] = (u[1:] - u[:-1]) / dx
        dT_f = np.zeros(nx + 1, dtype=U.dtype); dT_f[1:-1] = (T[1:] - T[:-1]) / dx
        Yv = rv / rho
        dYv_f = np.zeros(nx + 1, dtype=U.dtype); dYv_f[1:-1] = (Yv[1:] - Yv[:-1]) / dx
        uf = np.zeros(nx + 1, dtype=U.dtype); uf[1:-1] = 0.5 * (u[:-1] + u[1:])
        rf = np.zeros(nx + 1, dtype=U.dtype); rf[1:-1] = 0.5 * (rho[:-1] + rho[1:])
        txx = (4.0 / 3.0) * mu * du_f; qx = -k_th * dT_f; jv = -D_v * rf * dYv_f
        res[1] += (txx[1:] - txx[:-1]) / dx
        res[2] += ((uf * txx - qx)[1:] - (uf * txx - qx)[:-1]) / dx
        res[4] -= (jv[1:] - jv[:-1]) / dx

        dw_perp = None
        if s_mn > 0.0:
            res[0] -= s_mn * rho * w_perp; res[1] -= s_mn * rho * u * w_perp
            res[2] -= s_mn * (U[2] + p) * w_perp; res[3] -= s_mn * rl * w_perp; res[4] -= s_mn * rv * w_perp
            w_ext = np.concatenate([[0.0], w_perp, [w_perp[-1]]])
            dw_dx = (w_perp - w_ext[:-2]) / dx
            d2w_dx2 = (w_ext[2:] - 2.0 * w_ext[1:-1] + w_ext[:-2]) / (dx * dx)
            p_diff = p - p_base if isinstance(p_base, np.ndarray) else (p - P_BAR)
            dw_perp = -u * dw_dx + (s_mn / rho) * p_diff + (mu / rho) * (d2w_dx2 - (4.0 / 3.0) * (s_mn ** 2) * w_perp)

        w_vap = kv * rl * ((p / P_BAR) ** ap) * ((T / T_B) ** aT)
        w_rxn = Arxn * rv * ((p / P_BAR) ** n_rxn) * np.exp(-theta_a * (T_B / T - 1.0))
        res[2] += Q_c * w_rxn - L_vap * w_vap
        res[3] -= w_vap
        res[4] += w_vap - w_rxn

        out = [res.ravel()]
        if use_feed:
            dm = 0.0 * m_inj if freeze_feed else (-(m_inj - mdot0) - (mdot0 / (2.0 * psi)) * ((p_in - p_in_base) / P_BAR)) / TAU_INJ_DEF
            out.append(np.array([dm]))
        if s_mn > 0.0:
            out.append(dw_perp)
        return np.concatenate(out)

    s0 = 0.5 * (1.0 + np.tanh((xs - 0.30) / 0.14))
    T0 = T_in + (T_B - T_in) * s0; r0 = P_BAR / T0; u0 = mdot0 / r0
    uv = np.array([r0, r0 * u0, P_BAR / (GAMMA - 1.0) + 0.5 * r0 * u0 * u0, r0 * (1.0 - s0) * 0.7, r0 * (1.0 - s0) * 0.3]).ravel()
    def f_base(uvec):
        s_full = np.concatenate([uvec, [mdot0] if use_feed else [], np.zeros(nx) if s_mn > 0.0 else []])
        return rhs_vec(s_full, freeze_feed=True)[:5 * nx]
    dt0 = 0.15 * dx / 1.4
    for _ in range(300):
        k1 = f_base(uv); uv = 0.5 * (uv + (uv + dt0 * k1) + dt0 * f_base(uv + dt0 * k1))
    eps_cs = 1e-20
    for _ in range(25):
        fv = f_base(uv)
        if np.max(np.abs(fv)) < 1e-12:
            break
        Jb = np.zeros((5 * nx, 5 * nx))
        for j in range(5 * nx):
            uc = uv.astype(np.complex128); uc[j] += 1j * eps_cs
            Jb[:, j] = f_base(uc).imag / eps_cs
        du = solve(Jb, -fv)
        alpha = 1.0
        for _ in range(10):
            cand = uv + alpha * du
            rc, _, pc, _, _, _ = from_U(cand.reshape(5, nx))
            if np.all(rc > 0.05) and np.all(pc > 0.05):
                if np.max(np.abs(f_base(cand))) < np.max(np.abs(fv)) * 1.05 or alpha < 0.1:
                    uv = cand; break
            alpha *= 0.5

    U_b = uv.reshape(5, nx); rb, ub, pb, Tb, rlb, rvb = from_U(U_b)
    p_in_b = float(pb[0])
    st = np.concatenate([uv, [mdot0] if use_feed else [], np.zeros(nx) if s_mn > 0.0 else []])
    rmax = float(np.max(np.abs(rhs_vec(st, p_base=pb, p_in_base=p_in_b))))
    w_rxn_b = Arxn * rvb * ((pb / P_BAR) ** n_rxn) * np.exp(-theta_a * (T_B / Tb - 1.0))
    x_cent = float(np.sum(xs * w_rxn_b) / max(np.sum(w_rxn_b), 1e-12))

    n_tot = len(st); J = np.zeros((n_tot, n_tot))
    for j in range(n_tot):
        sc = st.astype(np.complex128); sc[j] += 1j * eps_cs
        J[:, j] = rhs_vec(sc, p_base=pb, p_in_base=p_in_b).imag / eps_cs
    vals = eig(J, right=False)
    vals_p = vals[vals.imag >= -1e-9]
    reals = vals_p[np.abs(vals_p.imag) < 1e-5]
    max_dc = float(np.max(reals.real)) if len(reals) else -999.0
    chugs = sorted([v for v in vals_p if 0.05 <= v.imag <= 0.7], key=lambda v: -v.real)
    acs = sorted([v for v in vals_p if 1.2 <= v.imag <= 2.4], key=lambda v: -v.real)
    return {
        "rhs_max": rmax, "x_f": x_cent, "Yl_end": float(rlb[-1] / rb[-1]), "Yv_end": float(rvb[-1] / rb[-1]),
        "T_in_cell": float(Tb[0]), "T_end": float(Tb[-1]), "max_real_dc": max_dc,
        "chug_alpha": float(chugs[0].real) if chugs else None, "chug_omega": float(chugs[0].imag) if chugs else None,
        "ac_alpha": float(acs[0].real) if acs else None, "ac_omega": float(acs[0].imag) if acs else None,
        "xs": xs.tolist(), "T_prof": Tb.tolist(), "Yl_prof": (rlb / rb).tolist(), "Yv_prof": (rvb / rb).tolist(),
        "wr_prof": w_rxn_b.tolist(),
    }


# ---------------------------------------------------------------------------
# 3. Axisymmetric Steady Reacting Smooth-Bell Relaxer (tol = 1e-9)
# ---------------------------------------------------------------------------

def relax_axi_spray_bell_base(
    nx: int, nr: int, spray: dict, M_c: float = 0.12, L_n: float = 0.60, L_d: float = 0.45,
    Re: float = 500.0, eta_stretch: float = 1.6, outer_wall_noslip: bool = True,
    max_iter: int = 120000, tol: float = 1e-9,
) -> dict:
    g = build_3d_geom(nx, nr, 1, M_c=M_c, L_n=L_n, L_d=L_d, mode="bell_smooth", eta_stretch=eta_stretch)
    V = g["V"][:, :, 0]; Sx = g["Sx"][:, :, 0]; Sm = g["Sm"][:, :, 0]
    nxe = g["nxe"][:, :, 0]; nre = g["nre"][:, :, 0]; hoop = g["hoop"][:, :, 0]
    rb = g["r_bar"][:, :, 0]; r_ef = g["r_ef"][:, :, 0]
    eta_Rp_c = g["eta_Rp_c"][:, :, 0]; eta_Rp_xf = g["eta_Rp_xf"][:, :, 0]
    xc, Rm = g["xc"], g["Rm"]
    dx_c, dx_f, dx_span = g["dx_c"], g["dx_f"], g["dx_span"]
    deta_c, deta_f, deta_span = g["deta_c"], g["deta_f"], g["deta_span"]
    wL_xf, wR_xf = g["wL_xf"][:, None], g["wR_xf"][:, None]
    wL_ef, wR_ef = g["wL_ef"][None, :], g["wR_ef"][None, :]
    mu = 1.0 / Re; k_th = GAMMA / (PR * (GAMMA - 1.0) * Re); D_v = mu / SC
    Theta = float(spray["Theta"]); T_in, Q_c, L_vap = spray_energy_params(spray)
    kv = float(spray["kv"]); Arxn = float(spray["Arxn"]); theta_a = float(spray["theta_a"]); n_rxn = float(spray["n_rxn"])

    A_t = 1.0 / isentropic_area_ratio(M_c); x_t = L_A + L_n
    M1d = np.array([
        1.0 if Rm[i] ** 2 / A_t <= 1.0 + 1e-14 else (
            brentq(lambda mm: isentropic_area_ratio(mm) - Rm[i] ** 2 / A_t, 1e-6, 1.0 - 1e-12)
            if xc[i] < x_t else
            brentq(lambda mm: isentropic_area_ratio(mm) - Rm[i] ** 2 / A_t, 1.0 + 1e-12, 12.0)
        ) for i in range(nx)
    ])
    fac_c = 1.0 + 0.5 * (GAMMA - 1.0) * M_c * M_c
    T_iso = fac_c / (1.0 + 0.5 * (GAMMA - 1.0) * M1d * M1d)
    p1d = P_BAR * (T_iso ** (GAMMA / (GAMMA - 1.0)))
    s0 = 0.5 * (1.0 + np.tanh((xc - 0.30) / 0.14))
    T1d = T_iso * (T_in + (T_B - T_in) * s0)
    r1d = p1d / T1d
    u1d = np.where(xc < L_A, M_c / r1d, M1d * np.sqrt(GAMMA * T1d))
    yl1d = (1.0 - s0) * 0.7; yv1d = (1.0 - s0) * 0.3
    r = np.broadcast_to(r1d[:, None], (nx, nr)).copy()
    u = np.broadcast_to(u1d[:, None], (nx, nr)).copy()
    v = np.zeros((nx, nr)); pr = np.broadcast_to(p1d[:, None], (nx, nr)).copy()
    yl = np.broadcast_to(yl1d[:, None], (nx, nr)).copy(); yv = np.broadcast_to(yv1d[:, None], (nx, nr)).copy()
    Q = np.stack([V * r, V * r * u, V * r * v, np.zeros_like(V), V * (pr / (GAMMA - 1.0) + 0.5 * r * (u * u + v * v)), V * r * yl, V * r * yv], axis=0)
    dr_span = Rm[:, None] * deta_span[None, :]; dr_f = Rm[:, None] * deta_f[None, :]
    dn_wall = 0.5 * Rm * deta_c[-1] * nre[:, -1]

    def rhs_axi(Qs):
        r_s = np.maximum(Qs[0] / V, 1e-10); u_s = Qs[1] / (V * r_s); v_s = Qs[2] / (V * r_s)
        pr_s = np.maximum((GAMMA - 1.0) * (Qs[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s)), 1e-10)
        yl_s = np.clip(Qs[5] / (V * r_s), 0.0, 1.0); yv_s = np.clip(Qs[6] / (V * r_s), 0.0, 1.0)
        T_s = pr_s / r_s
        P = np.stack([r_s, u_s, v_s, np.zeros_like(r_s), pr_s, yl_s, yv_s], axis=0)
        Px = np.empty((7, nx + 4, nr)); Px[:, 2:-2] = P
        ri, ui, vi, wi, pi, yli, yvi = inlet_spray_3d(pr_s[0], M_c, Theta)
        for k in (0, 1):
            Px[0, k] = ri; Px[1, k] = ui; Px[2, k] = vi; Px[3, k] = wi; Px[4, k] = pi; Px[5, k] = yli; Px[6, k] = yvi
        Px[:, -2] = P[:, -1]; Px[:, -1] = P[:, -1]
        PLx, PRx = _nonuniform_muscl_x(Px, dx_c, dx_f, periodic=False)
        Fx = hllc_7var(np.maximum(PLx[0], 1e-10), PLx[1], PLx[2], PLx[3], np.maximum(PLx[4], 1e-10), np.clip(PLx[5], 0.0, 1.0), np.clip(PLx[6], 0.0, 1.0),
                       np.maximum(PRx[0], 1e-10), PRx[1], PRx[2], PRx[3], np.maximum(PRx[4], 1e-10), np.clip(PRx[5], 0.0, 1.0), np.clip(PRx[6], 0.0, 1.0))
        Ei = pi / (GAMMA - 1.0) + 0.5 * ri * ui * ui
        Fx[0, 0] = ri * ui; Fx[1, 0] = ri * ui * ui + pi; Fx[2, 0] = 0.0; Fx[3, 0] = 0.0
        Fx[4, 0] = (Ei + pi) * ui; Fx[5, 0] = ri * ui * yli; Fx[6, 0] = ri * ui * yvi
        FxQ = np.stack([Sx * Fx[0], Sx * Fx[1], Sx * Fx[2], np.zeros_like(Sx), Sx * Fx[4], Sx * Fx[5], Sx * Fx[6]], axis=0)

        Pe = np.empty((7, nx, nr + 4)); Pe[:, :, 2:-2] = P
        Pe[:, :, 1] = P[:, :, 0]; Pe[2, :, 1] *= -1.0; Pe[:, :, 0] = P[:, :, 1]; Pe[2, :, 0] *= -1.0
        Pe[:, :, nr + 2] = P[:, :, nr - 1]; Pe[:, :, nr + 3] = P[:, :, nr - 1]
        PLe, PRe = _nonuniform_muscl_e(Pe, deta_c, deta_f)
        vnL = nxe * PLe[1] + nre * PLe[2]; vt1L = -nre * PLe[1] + nxe * PLe[2]
        vnR = nxe * PRe[1] + nre * PRe[2]; vt1R = -nre * PRe[1] + nxe * PRe[2]
        vnR[:, -1] = -vnL[:, -1]; vt1R[:, -1] = vt1L[:, -1]
        PRe[0, :, -1] = PLe[0, :, -1]; PRe[4, :, -1] = PLe[4, :, -1]
        PRe[5, :, -1] = PLe[5, :, -1]; PRe[6, :, -1] = PLe[6, :, -1]
        Fe_n = hllc_7var(np.maximum(PLe[0], 1e-10), vnL, vt1L, PLe[3], np.maximum(PLe[4], 1e-10), np.clip(PLe[5], 0.0, 1.0), np.clip(PLe[6], 0.0, 1.0),
                         np.maximum(PRe[0], 1e-10), vnR, vt1R, PRe[3], np.maximum(PRe[4], 1e-10), np.clip(PRe[5], 0.0, 1.0), np.clip(PRe[6], 0.0, 1.0))
        FeQ = np.stack([Sm * Fe_n[0], Sm * (nxe * Fe_n[1] - nre * Fe_n[2]), Sm * (nre * Fe_n[1] + nxe * Fe_n[2]),
                        np.zeros_like(Sm), Sm * Fe_n[4], Sm * Fe_n[5], Sm * Fe_n[6]], axis=0)
        FeQ[:, :, 0] = 0.0
        res = -(FxQ[:, 1:] - FxQ[:, :-1]) - (FeQ[:, :, 1:] - FeQ[:, :, :-1])
        res[2] += pr_s * hoop

        u_x = Px[1, 1:-1]; v_x = Px[2, 1:-1]; T_x = Px[4, 1:-1] / np.maximum(Px[0, 1:-1], 1e-10); yv_x = Px[6, 1:-1]; r_x = Px[0, 1:-1]
        u_e = Pe[1, :, 1:-1].copy(); v_e = Pe[2, :, 1:-1].copy()
        T_e = Pe[4, :, 1:-1] / np.maximum(Pe[0, :, 1:-1], 1e-10); yv_e = Pe[6, :, 1:-1]; r_e = Pe[0, :, 1:-1]
        if outer_wall_noslip:
            u_e[:, -1] = -u_s[:, -1]; v_e[:, -1] = -v_s[:, -1]
        du_dr_c = (u_e[:, 2:] - u_e[:, :-2]) / dr_span; dv_dr_c = (v_e[:, 2:] - v_e[:, :-2]) / dr_span
        dT_dr_c = (T_e[:, 2:] - T_e[:, :-2]) / dr_span; dyv_dr_c = (yv_e[:, 2:] - yv_e[:, :-2]) / dr_span
        du_dx_c = (u_x[2:] - u_x[:-2]) / dx_span[:, None] - eta_Rp_c * du_dr_c
        dv_dx_c = (v_x[2:] - v_x[:-2]) / dx_span[:, None] - eta_Rp_c * dv_dr_c
        dT_dx_c = (T_x[2:] - T_x[:-2]) / dx_span[:, None] - eta_Rp_c * dT_dr_c
        dyv_dx_c = (yv_x[2:] - yv_x[:-2]) / dx_span[:, None] - eta_Rp_c * dyv_dr_c
        def avg_x(a):
            o = np.empty((nx + 1, nr)); o[1:-1] = wL_xf[1:-1] * a[:-1] + wR_xf[1:-1] * a[1:]
            o[0] = a[0]; o[-1] = a[-1]; return o
        du_dr_xf = avg_x(du_dr_c); dv_dr_xf = avg_x(dv_dr_c); dT_dr_xf = avg_x(dT_dr_c); dyv_dr_xf = avg_x(dyv_dr_c)
        du_dx_f = (u_x[1:] - u_x[:-1]) / dx_f[:, None] - eta_Rp_xf * du_dr_xf
        dv_dx_f = (v_x[1:] - v_x[:-1]) / dx_f[:, None] - eta_Rp_xf * dv_dr_xf
        dT_dx_f = (T_x[1:] - T_x[:-1]) / dx_f[:, None] - eta_Rp_xf * dT_dr_xf
        dyv_dx_f = (yv_x[1:] - yv_x[:-1]) / dx_f[:, None] - eta_Rp_xf * dyv_dr_xf
        div_r_xf = avg_x(dv_dr_c + v_s / rb)
        uf_x = wL_xf * u_x[:-1] + wR_xf * u_x[1:]; vf_x = wL_xf * v_x[:-1] + wR_xf * v_x[1:]; rf_x = wL_xf * r_x[:-1] + wR_xf * r_x[1:]
        txx_xf = mu * ((4.0 / 3.0) * du_dx_f - (2.0 / 3.0) * div_r_xf); txr_xf = mu * (du_dr_xf + dv_dx_f)
        qx_xf = -k_th * dT_dx_f; qx_xf[0] = 0.0; qx_xf[-1] = 0.0
        jvx_xf = -D_v * rf_x * dyv_dx_f; jvx_xf[0] = 0.0; jvx_xf[-1] = 0.0
        res[1] += Sx[1:] * txx_xf[1:] - Sx[:-1] * txx_xf[:-1]; res[2] += Sx[1:] * txr_xf[1:] - Sx[:-1] * txr_xf[:-1]
        VFe = Sx * (uf_x * txx_xf + vf_x * txr_xf - qx_xf); res[4] += VFe[1:] - VFe[:-1]
        res[6] -= (Sx * jvx_xf)[1:] - (Sx * jvx_xf)[:-1]

        du_dr_ef = (u_e[:, 1:] - u_e[:, :-1]) / dr_f; dv_dr_ef = (v_e[:, 1:] - v_e[:, :-1]) / dr_f
        dT_dr_ef = (T_e[:, 1:] - T_e[:, :-1]) / dr_f; dyv_dr_ef = (yv_e[:, 1:] - yv_e[:, :-1]) / dr_f
        du_dx_ef = np.zeros((nx, nr + 1)); dv_dx_ef = np.zeros((nx, nr + 1)); dT_dx_ef = np.zeros((nx, nr + 1)); dyv_dx_ef = np.zeros((nx, nr + 1))
        du_dx_ef[:, 1:-1] = wL_ef[:, 1:-1] * du_dx_c[:, :-1] + wR_ef[:, 1:-1] * du_dx_c[:, 1:]
        dv_dx_ef[:, 1:-1] = wL_ef[:, 1:-1] * dv_dx_c[:, :-1] + wR_ef[:, 1:-1] * dv_dx_c[:, 1:]
        dT_dx_ef[:, 1:-1] = wL_ef[:, 1:-1] * dT_dx_c[:, :-1] + wR_ef[:, 1:-1] * dT_dx_c[:, 1:]
        dyv_dx_ef[:, 1:-1] = wL_ef[:, 1:-1] * dyv_dx_c[:, :-1] + wR_ef[:, 1:-1] * dyv_dx_c[:, 1:]
        vf_e = wL_ef * v_e[:, :-1] + wR_ef * v_e[:, 1:]; uf_e = wL_ef * u_e[:, :-1] + wR_ef * u_e[:, 1:]; rf_e = wL_ef * r_e[:, :-1] + wR_ef * r_e[:, 1:]
        vr_over_r_ef = np.where(r_ef > 1e-12, vf_e / np.where(r_ef > 1e-12, r_ef, 1.0), 0.0)
        txx_ef = mu * ((4.0 / 3.0) * du_dx_ef - (2.0 / 3.0) * (dv_dr_ef + vr_over_r_ef))
        trr_ef = mu * ((4.0 / 3.0) * dv_dr_ef - (2.0 / 3.0) * (du_dx_ef + vr_over_r_ef))
        txr_ef = mu * (du_dr_ef + dv_dx_ef); qx_ef = -k_th * dT_dx_ef; qr_ef = -k_th * dT_dr_ef
        jve_ef = -D_v * rf_e * (nxe * dyv_dx_ef + nre * dyv_dr_ef); jve_ef[:, 0] = 0.0; jve_ef[:, -1] = 0.0
        vx_ef = Sm * (nxe * txx_ef + nre * txr_ef); vr_ef = Sm * (nxe * txr_ef + nre * trr_ef)
        ve_ef = Sm * (uf_e * (nxe * txx_ef + nre * txr_ef) + vf_e * (nxe * txr_ef + nre * trr_ef) - (nxe * qx_ef + nre * qr_ef))
        vx_ef[:, 0] = 0.0; vr_ef[:, 0] = 0.0; ve_ef[:, 0] = 0.0
        if outer_wall_noslip:
            fxw, frw, _ = _outer_wall_noslip_fluxes(mu, u_s[:, -1], v_s[:, -1], np.zeros(nx), Sm[:, -1], nxe[:, -1], nre[:, -1], r_ef[:, -1], dn_wall)
            vx_ef[:, -1] = fxw; vr_ef[:, -1] = frw; ve_ef[:, -1] = 0.0
        else:
            vx_ef[:, -1] = 0.0; vr_ef[:, -1] = 0.0; ve_ef[:, -1] = 0.0
        res[1] += vx_ef[:, 1:] - vx_ef[:, :-1]; res[2] += vr_ef[:, 1:] - vr_ef[:, :-1]; res[4] += ve_ef[:, 1:] - ve_ef[:, :-1]
        res[6] -= (Sm * jve_ef)[:, 1:] - (Sm * jve_ef)[:, :-1]
        res[2] -= mu * ((4.0 / 3.0) * (v_s / rb) - (2.0 / 3.0) * (du_dx_c + dv_dr_c)) * hoop

        w_vap, w_rxn = eval_spray_sources(r_s, pr_s, T_s, yl_s, yv_s, v_s, np.zeros_like(v_s), {**spray, "beta_u": 0.0})
        res[4] += V * (Q_c * w_rxn - L_vap * w_vap)
        res[5] -= V * w_vap
        res[6] += V * (w_vap - w_rxn)
        return res

    dr_eff = deta_c[None, :] * Rm[:, None]; last_rhs = 1.0
    for it in range(1, max_iter + 1):
        r_s = np.maximum(Q[0] / V, 1e-10); u_s = Q[1] / (V * r_s); v_s = Q[2] / (V * r_s)
        pr_s = np.maximum((GAMMA - 1.0) * (Q[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s)), 1e-10)
        T_s = pr_s / r_s; c_s = np.sqrt(GAMMA * T_s); yv_s = np.clip(Q[6] / (V * r_s), 0.0, 1.0)
        inv_dt = ((np.abs(u_s) + c_s) / dx_c[:, None] + (np.abs(v_s) + c_s) / dr_eff) / 0.24
        nu_eff = max(4.0 / 3.0, GAMMA / PR) * mu / r_s
        inv_dt = inv_dt + nu_eff * (1.0 / (dx_c[:, None] ** 2) + 1.0 / (dr_eff ** 2)) / 0.36
        k_ch = kv + Arxn * ((pr_s / P_BAR) ** n_rxn) * np.exp(np.clip(-theta_a * (T_B / np.maximum(T_s, 0.05) - 1.0), -40.0, 12.0)) * (
            1.0 + theta_a * (T_B / np.maximum(T_s, 0.05)) * (Q_c * (GAMMA - 1.0) / np.maximum(T_s, 0.05)) * yv_s
        )
        dt_loc = 1.0 / (inv_dt + k_ch / 0.25)
        k1 = rhs_axi(Q); Q1 = Q + dt_loc * k1; k2 = rhs_axi(Q1); Q = 0.5 * (Q + Q1 + dt_loc * k2)
        if it % 500 == 0:
            last_rhs = float(np.max(np.abs(k1 / V)))
            if last_rhs < tol:
                break

    r_s = Q[0] / V; u_s = Q[1] / (V * r_s); v_s = Q[2] / (V * r_s)
    pr_s = (GAMMA - 1.0) * (Q[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s))
    T_s = pr_s / r_s; c_s = np.sqrt(GAMMA * T_s); M2d = np.sqrt(u_s * u_s + v_s * v_s) / c_s
    yl_s = Q[5] / (V * r_s); yv_s = Q[6] / (V * r_s)
    it_t = int(np.argmin(np.abs(xc - x_t))); i_ch = int(np.argmin(np.abs(xc - L_A)))
    ix_mid = int(np.argmin(np.abs(xc - 0.75)))
    u_core = float(u_s[ix_mid, 0]); dr_prof = g["deta_c"] * Rm[ix_mid]
    delta_star_mid = float(np.sum((1.0 - np.clip(u_s[ix_mid] / max(u_core, 1e-8), 0.0, 2.0)) * dr_prof))
    _, wr_b = eval_spray_sources(r_s, pr_s, T_s, yl_s, yv_s, v_s, np.zeros_like(v_s), {**spray, "beta_u": 0.0})
    ch_m = xc <= L_A
    x_f = float(np.sum((xc[ch_m, None] * wr_b[ch_m] * V[ch_m])) / max(float(np.sum(wr_b[ch_m] * V[ch_m])), 1e-12))
    return {
        "prim_axi": np.stack([r_s, u_s, v_s, np.zeros_like(r_s), pr_s, yl_s, yv_s], axis=0),
        "rhs_max": last_rhs, "iters": it, "x_f": x_f,
        "T_in_cell": float(T_s[0, 0]), "T_ch_core": float(T_s[i_ch, 0]),
        "Yl_ch_core": float(yl_s[i_ch, 0]), "Yv_ch_core": float(yv_s[i_ch, 0]),
        "M_throat_center": float(M2d[it_t, 0]), "M_throat_wall_cell": float(M2d[it_t, -1]),
        "M_exit_center": float(M2d[-1, 0]), "M_exit_wall_cell": float(M2d[-1, -1]),
        "delta_star_mid": delta_star_mid,
    }


# ---------------------------------------------------------------------------
# 4. Full 3D Cylindrical 7-Equation Two-Phase Spray-Arrhenius NS Solver
# ---------------------------------------------------------------------------

def simulate_3d_spray_ns(
    nx: int = 32, nr: int = 14, nth: int = 40, t_end: float = 120.0,
    M_c: float = 0.12, L_n: float = 0.60, L_d: float = 0.45, mode: str = "bell_smooth",
    Re: float = 500.0, x_stretch: float = 0.0, eta_stretch: float = 1.6,
    outer_wall_noslip: bool = True,
    spray: dict | None = None,
    init_type: str = "spin_1T", A_eq: float = 1e-4,
    feed_spec: dict | None = None,
    n_baffles: int = 0, L_b: float = 0.45, r_b: float = 0.42, baffle_noslip: bool = False,
    cav_spec: list[dict] | None = None,
    prim_base: np.ndarray | None = None,
    noise_spec: dict | None = None,
    fixed_dt: float | None = None,
    cfl: float = 0.28, record_stride: int = 24,
) -> dict:
    """7-equation conservative stretched-grid 3D cylindrical NS + two-phase spray-Arrhenius solver."""
    sp = {**SPRAY_DEF, **(spray or {})}
    Theta = float(sp["Theta"]); T_in, Q_c, L_vap = spray_energy_params(sp)
    kv = float(sp["kv"]); Arxn = float(sp["Arxn"]); theta_a = float(sp["theta_a"]); n_rxn = float(sp["n_rxn"])

    g = build_3d_geom(nx, nr, nth, M_c=M_c, L_n=L_n, L_d=L_d, mode=mode, x_stretch=x_stretch, eta_stretch=eta_stretch)
    V, rb = g["V"], g["r_bar"]
    xc, etac, etaf, thc, dth = g["xc"], g["etac"], g["etaf"], g["thc"], g["dth"]
    dx_c, dx_f, dx_span = g["dx_c"], g["dx_f"], g["dx_span"]
    deta_c, deta_f, deta_span = g["deta_c"], g["deta_f"], g["deta_span"]
    wL_xf, wR_xf = g["wL_xf"][:, None, None], g["wR_xf"][:, None, None]
    wL_ef, wR_ef = g["wL_ef"][None, :, None], g["wR_ef"][None, :, None]
    X3, E3, T3 = np.meshgrid(xc, etac, thc, indexing="ij")
    ch_mask = xc <= L_A; ch_env = np.where(X3 <= L_A, 1.0, 0.0)
    mu = 0.0 if not np.isfinite(Re) else (1.0 / Re)
    k_th = 0.0 if not np.isfinite(Re) else (GAMMA / (PR * (GAMMA - 1.0) * Re))
    D_v = 0.0 if not np.isfinite(Re) else (mu / SC)

    V_full = np.broadcast_to(V, (nx, nr, nth)); V_ch = V_full[ch_mask]; w_ch = V_ch / float(np.sum(V_ch))
    X_ch, E_ch, T_ch = X3[ch_mask], E3[ch_mask], T3[ch_mask]
    def norm_phi(arr):
        return arr / max(np.sqrt(float(np.sum(w_ch * arr * arr))), 1e-15)
    phi_1T = norm_phi(jv(1, S11 * E_ch)); phi_2T = norm_phi(jv(2, S21 * E_ch)); phi_3T = norm_phi(jv(3, S31 * E_ch))
    phi_1R = norm_phi(jv(0, S02 * E_ch))
    phi_1L = norm_phi(np.cos(np.pi * X_ch / L_A)) if nx > 1 else np.ones_like(X_ch)
    phi_1T1L = norm_phi(jv(1, S11 * E_ch) * np.cos(np.pi * X_ch / L_A)) if nx > 1 else phi_1T

    has_baffles = (n_baffles > 0) and (L_b > 0.0) and (r_b < 0.999)
    baffle_th_face = np.zeros((nx, nr, nth + 1), dtype=bool)
    baffle_slope_zero = np.zeros((nx, nr, nth + 2), dtype=bool)
    if has_baffles:
        b_xr = (xc <= L_b)[:, None] & (etac >= r_b)[None, :]
        for kf in [int(round(k * nth / n_baffles)) % nth for k in range(n_baffles)]:
            baffle_th_face[b_xr, kf] = True
            if kf == 0:
                baffle_th_face[b_xr, nth] = True
            k_left = (kf - 1) % nth; k_right = kf
            baffle_slope_zero[b_xr, k_left + 1] = True; baffle_slope_zero[b_xr, k_right + 1] = True
            if k_left == nth - 1:
                baffle_slope_zero[b_xr, 0] = True
            if k_right == 0:
                baffle_slope_zero[b_xr, nth + 1] = True

    if prim_base is not None:
        P_b = np.broadcast_to(prim_base[:, :, :, None], (7, nx, nr, nth)).copy() if prim_base.ndim == 3 else prim_base.copy()
    else:
        P_b = np.zeros((7, nx, nr, nth))
        P_b[0] = RHO_BAR; P_b[1] = 0.0 if mode in ("closed", "periodic_bump") else M_c
        P_b[4] = P_BAR; P_b[5] = 0.25 if mode == "periodic_bump" else 0.0; P_b[6] = 0.15 if mode == "periodic_bump" else 0.0
    rho_b, ux_b, ur_b, ut_b, p_b, yl_b, yv_b = [P_b[k] for k in range(7)]
    rho, ux, ur, ut, p, yl, yv = rho_b.copy(), ux_b.copy(), ur_b.copy(), ut_b.copy(), p_b.copy(), yl_b.copy(), yv_b.copy()

    # Local acoustic impedance factor rho_b / (gamma * p_b) = 1 / c_b^2 for isentropic acoustic IC
    inv_c2_b = rho_b / (GAMMA * p_b)
    inv_rc_b = 1.0 / np.sqrt(GAMMA * rho_b * p_b)

    if init_type in ("quiescent", "steady_mean"):
        pass
    elif init_type == "periodic_3d_reacting":
        dp = A_eq * (np.cos(2.0 * np.pi * X3 / g["L_tot"] + T3) * jv(1, S11 * E3) + 0.4 * jv(0, S02 * E3))
        rho += dp; p += dp
        ux += 0.2 * A_eq * np.sin(2.0 * np.pi * X3 / g["L_tot"]) * (1.0 - E3)
        ur += 0.3 * A_eq * E3 * (1.0 - E3) * np.cos(T3); ut += 0.4 * A_eq * E3 * (1.0 - E3) * np.sin(T3)
        yl = np.clip(0.30 + 0.10 * np.cos(2.0 * np.pi * X3 / g["L_tot"]), 0.05, 0.8)
        yv = np.clip(0.15 + 0.05 * np.sin(T3) * E3, 0.02, 0.5)
    elif init_type == "bulk_k0":
        dp = A_eq * ch_env; p += dp; rho += dp * inv_c2_b
    elif init_type in ("spin_1T", "stand_1T"):
        j1 = jv(1, S11 * E3) / abs(jv(1, S11)); j1p = jvp(1, S11 * E3) / abs(jv(1, S11))
        if init_type == "spin_1T":
            dp = A_eq * j1 * np.cos(T3) * ch_env
            ur += A_eq * j1p * np.sin(T3) * ch_env * inv_rc_b
            ut += A_eq * (j1 / np.maximum(S11 * E3, 1e-12)) * np.cos(T3) * ch_env * inv_rc_b
        else:
            dp = A_eq * np.sqrt(2.0) * j1 * np.cos(T3) * ch_env
        p += dp; rho += dp * inv_c2_b
    elif init_type == "spin_2T":
        j2 = jv(2, S21 * E3) / abs(jv(2, S21)); j2p = jvp(2, S21 * E3) / abs(jv(2, S21))
        dp = A_eq * j2 * np.cos(2.0 * T3) * ch_env
        ur += A_eq * j2p * np.sin(2.0 * T3) * ch_env * inv_rc_b
        ut += A_eq * (2.0 * j2 / np.maximum(S21 * E3, 1e-12)) * np.cos(2.0 * T3) * ch_env * inv_rc_b
        p += dp; rho += dp * inv_c2_b
    elif init_type == "1R":
        dp = A_eq * jv(0, S02 * E3) * ch_env; p += dp; rho += dp * inv_c2_b
    elif init_type == "1L":
        dp = A_eq * np.cos(np.pi * X3 / L_A) * ch_env; p += dp; rho += dp * inv_c2_b
    else:
        raise ValueError(f"Unknown init_type={init_type}")

    dA_in = g["dA_in"]; A_in_tot = float(np.sum(dA_in))
    p_in_base = p_b[0].copy()
    p_face_base = float(np.sum(p_in_base * dA_in) / A_in_tot)

    has_feed = feed_spec is not None and np.isfinite(feed_spec.get("psi", np.inf))
    m_inj_state = float(M_c)
    f_psi = float(feed_spec["psi"]) if has_feed else np.inf
    f_tau_inj = float(feed_spec.get("tau_inj", TAU_INJ_DEF)) if has_feed else 1.0
    f_nl = bool(feed_spec.get("nonlinear", True)) if has_feed else True
    f_check_valve = bool(feed_spec.get("check_valve", True)) if has_feed else True

    # Exact face-area-overlap radial port bands (grid-invariant across nr=10/14/20)
    cavs = []
    if cav_spec:
        Cd = 0.65; E_in, T_in_m = np.meshgrid(etac, thc, indexing="ij")
        eta2_lo = etaf[:-1] ** 2; eta2_hi = etaf[1:] ** 2; d_eta2_cell = eta2_hi - eta2_lo
        for cf in cav_spec:
            nc = int(cf.get("n_cav", 5))
            beta_k = float(cf["beta"]); wH = float(cf["wH"]); xiH = float(cf["xiH"])
            sig_o = float(cf.get("sigma_o", 0.05)); nl_drag = bool(cf.get("nonlinear", True))
            r_lo, r_hi = float(cf.get("r_lo", 0.0)), float(cf.get("r_hi", 1.0))
            sector_clip = bool(cf.get("sector_clip", False))
            V_k = beta_k * (np.pi * L_A) / nc; A_ok = (sig_o * np.pi) / nc
            r_nl = (1.0 / (2.0 * (Cd ** 2) * (A_ok ** 2))) if nl_drag else 0.0
            ov = np.maximum(0.0, np.minimum(eta2_hi, r_hi ** 2) - np.maximum(eta2_lo, r_lo ** 2)) / d_eta2_cell
            r_mask = np.broadcast_to(ov[:, None], (nr, nth)).copy()
            W_ports = np.zeros((nc, nr, nth))
            if nc == 1:
                W_ports[0] = r_mask / float(np.sum(r_mask * dA_in))
            else:
                sig_th = max(1.5 * dth, 0.22 * (2.0 * np.pi / nc)) if sector_clip else max(1.5 * dth, 0.45 * (2.0 * np.pi / nc) * min(1.0, sig_o * 4.0))
                half_sec = np.pi / nc
                for k in range(nc):
                    th_k = (k + 0.5) * (2.0 * np.pi / nc)
                    d_ang = np.angle(np.exp(1j * (T_in_m - th_k)))
                    wk = r_mask * np.exp(-0.5 * (d_ang / sig_th) ** 2)
                    if sector_clip:
                        wk = np.where(np.abs(d_ang) < half_sec, wk, 0.0)
                    W_ports[k] = wk / float(np.sum(wk * dA_in))
            cavs.append({"V_k": V_k, "wH": wH, "xiH": xiH, "r_nl": r_nl, "W": W_ports, "Pc": np.zeros(nc), "qt": np.zeros(nc)})

    # Broadband 6-mode Noiray-Schuermans stochastic forcing weighted by the ACTUAL steady reaction zone!
    has_noise = noise_spec is not None and float(noise_spec.get("sigma", 0.0)) > 0.0
    noise_sigma = float(noise_spec.get("sigma", 0.0)) if has_noise else 0.0
    noise_t_off = float(noise_spec.get("t_off", np.inf)) if has_noise else np.inf
    noise_dW = noise_spec.get("dW_seq", None) if has_noise else None
    noise_rng = np.random.default_rng(int(noise_spec.get("seed", 11))) if (has_noise and noise_dW is None) else None
    noise_basis = None; wf_noise = None
    if has_noise:
        _, wr_b0 = eval_spray_sources(rho_b, p_b, p_b / rho_b, yl_b, yv_b, ur_b, ut_b, {**sp, "beta_u": 0.0})
        wf_x = np.mean(wr_b0, axis=(1, 2))
        wf_x = np.where(ch_mask, np.maximum(wf_x, 0.0), 0.0)
        wf_int = float(np.sum(wf_x * dx_c))
        wf_noise = (wf_x / max(wf_int, 1e-12))[:, None, None]
        E2, T2 = np.meshgrid(etac, thc, indexing="ij"); w2 = dA_in / A_in_tot
        def n2(arr):
            return arr / np.sqrt(float(np.sum(w2 * arr * arr)))
        noise_basis = np.stack([
            n2(np.ones_like(E2)),
            n2(jv(1, S11 * E2) * np.cos(T2)), n2(jv(1, S11 * E2) * np.sin(T2)),
            n2(jv(2, S21 * E2) * np.cos(2.0 * T2)), n2(jv(2, S21 * E2) * np.sin(2.0 * T2)),
            n2(jv(0, S02 * E2)),
        ], axis=0)

    def to_Q(r_s, u_s, v_s, w_s, p_s, yl_s, yv_s):
        return np.stack([
            V * r_s, V * r_s * u_s, V * r_s * v_s, V * rb * r_s * w_s,
            V * (p_s / (GAMMA - 1.0) + 0.5 * r_s * (u_s * u_s + v_s * v_s + w_s * w_s)),
            V * r_s * yl_s, V * r_s * yv_s,
        ], axis=0)

    def from_Q(Qs):
        r_s = np.maximum(Qs[0] / V, 1e-10); u_s = Qs[1] / (V * r_s); v_s = Qs[2] / (V * r_s); w_s = Qs[3] / (V * rb * r_s)
        p_s = np.maximum((GAMMA - 1.0) * (Qs[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s + w_s * w_s)), 1e-10)
        yl_s = np.clip(Qs[5] / (V * r_s), 0.0, 1.0); yv_s = np.clip(Qs[6] / (V * r_s), 0.0, 1.0)
        return r_s, u_s, v_s, w_s, p_s, yl_s, yv_s, np.sqrt(GAMMA * p_s / r_s)

    Q_base = to_Q(rho_b, ux_b, ur_b, ut_b, p_b, yl_b, yv_b)
    Q = to_Q(rho, ux, ur, ut, p, yl, yv); Q0 = Q.copy()

    def total_conserved_invariants(Qs):
        # [mass, ang_mom, total_chemical_plus_sensible_plus_kinetic_energy]
        m_tot = float(np.sum(Qs[0]))
        L_tot = float(np.sum(Qs[3]))
        E_tot = float(np.sum(Qs[4] + Q_c * Qs[6] + (Q_c - L_vap) * Qs[5]))
        return np.array([m_tot, L_tot, E_tot])

    init_inv = total_conserved_invariants(Q); max_cons = np.zeros(3)

    dr_span = g["Rm"][:, None, None] * deta_span[None, :, None]; dr_f = g["Rm"][:, None, None] * deta_f[None, :, None]
    dn_wall = (0.5 * g["Rm"] * deta_c[-1])[:, None] * g["nre"][:, -1, :]
    r_ef = g["r_ef"]; r_xf = g["r_xf"]; r_thf = g["r_thf"]
    nxe, nre = g["nxe"], g["nre"]; Sx, Sm, S_th, hoop = g["Sx"], g["Sm"], g["S_th"], g["hoop"]
    eta_Rp_c, eta_Rp_xf = g["eta_Rp_c"], g["eta_Rp_xf"]

    def compute_rhs(Qs, cav_states, m_inj_now, q_noise_step=None):
        r_s, u_s, v_s, w_s, p_s, yl_s, yv_s, _ = from_Q(Qs)
        T_s = p_s / r_s
        P = np.stack([r_s, u_s, v_s, w_s, p_s, yl_s, yv_s], axis=0)
        port_flux = None
        if cavs:
            port_flux = np.zeros((nr, nth))
            for (_, qt_c), cf in zip(cav_states, cavs):
                port_flux += np.tensordot(qt_c, cf["W"], axes=(0, 0))
        m_in_eff = float(max(0.0, m_inj_now) if f_check_valve else m_inj_now) if has_feed else M_c

        Px = np.empty((7, nx + 4, nr, nth)); Px[:, 2:-2] = P; p_in_face = p_s[0]
        set_exact_inlet_flux = False
        if mode == "periodic_bump":
            Px[:, 0:2] = P[:, -2:]; Px[:, -2:] = P[:, 0:2]
        elif mode == "closed" or init_type == "quiescent":
            for k in (0, 1):
                Px[:, k] = P[:, 0]; Px[1, k] = -P[1, 0]; Px[:, -(k + 1)] = P[:, -1]; Px[1, -(k + 1)] = -P[1, -1]
        elif mode == "straight":
            ri, ui, vi, wi, pi, yli, yvi = inlet_spray_3d(p_s[0], m_in_eff, Theta, m_port=port_flux); p_in_face = pi
            ro, uo, vo, wo, po, ylo, yvo = outlet_mc_choked_7var(r_s[-1], u_s[-1], v_s[-1], w_s[-1], p_s[-1], yl_s[-1], yv_s[-1], M_c)
            for k in (0, 1):
                Px[0, k] = ri; Px[1, k] = ui; Px[2, k] = vi; Px[3, k] = wi; Px[4, k] = pi; Px[5, k] = yli; Px[6, k] = yvi
                Px[0, -(k + 1)] = ro; Px[1, -(k + 1)] = uo; Px[2, -(k + 1)] = vo; Px[3, -(k + 1)] = wo; Px[4, -(k + 1)] = po; Px[5, -(k + 1)] = ylo; Px[6, -(k + 1)] = yvo
            set_exact_inlet_flux = True
        else:
            ri, ui, vi, wi, pi, yli, yvi = inlet_spray_3d(p_s[0], m_in_eff, Theta, m_port=port_flux); p_in_face = pi
            for k in (0, 1):
                Px[0, k] = ri; Px[1, k] = ui; Px[2, k] = vi; Px[3, k] = wi; Px[4, k] = pi; Px[5, k] = yli; Px[6, k] = yvi
            Px[:, -2] = P[:, -1]; Px[:, -1] = P[:, -1]
            set_exact_inlet_flux = True

        PLx, PRx = _nonuniform_muscl_x(Px, dx_c, dx_f, periodic=(mode == "periodic_bump"))
        if mode == "closed" or init_type == "quiescent":
            PLx[0, 0] = PRx[0, 0]; PLx[1, 0] = -PRx[1, 0]; PLx[2:, 0] = PRx[2:, 0]
            PRx[0, -1] = PLx[0, -1]; PRx[1, -1] = -PLx[1, -1]; PRx[2:, -1] = PLx[2:, -1]
        Fx = hllc_7var(np.maximum(PLx[0], 1e-10), PLx[1], PLx[2], PLx[3], np.maximum(PLx[4], 1e-10), np.clip(PLx[5], 0.0, 1.0), np.clip(PLx[6], 0.0, 1.0),
                       np.maximum(PRx[0], 1e-10), PRx[1], PRx[2], PRx[3], np.maximum(PRx[4], 1e-10), np.clip(PRx[5], 0.0, 1.0), np.clip(PRx[6], 0.0, 1.0))
        if set_exact_inlet_flux:
            Ei = pi / (GAMMA - 1.0) + 0.5 * ri * ui * ui
            Fx[0, 0] = ri * ui; Fx[1, 0] = ri * ui * ui + pi; Fx[2, 0] = 0.0; Fx[3, 0] = 0.0
            Fx[4, 0] = (Ei + pi) * ui; Fx[5, 0] = ri * ui * yli; Fx[6, 0] = ri * ui * yvi
        FxQ = np.stack([Sx * Fx[0], Sx * Fx[1], Sx * Fx[2], Sx * r_xf * Fx[3], Sx * Fx[4], Sx * Fx[5], Sx * Fx[6]], axis=0)

        Pe = np.empty((7, nx, nr + 4, nth)); Pe[:, :, 2:-2] = P
        opp = np.roll(P[:, :, 0:2, :], nth // 2, axis=3)
        Pe[:, :, 1] = opp[:, :, 0]; Pe[2:4, :, 1] *= -1.0; Pe[:, :, 0] = opp[:, :, 1]; Pe[2:4, :, 0] *= -1.0
        Pe[:, :, nr + 2] = P[:, :, nr - 1]; Pe[:, :, nr + 3] = P[:, :, nr - 1]
        PLe, PRe = _nonuniform_muscl_e(Pe, deta_c, deta_f)
        vnL = nxe * PLe[1] + nre * PLe[2]; vt1L = -nre * PLe[1] + nxe * PLe[2]
        vnR = nxe * PRe[1] + nre * PRe[2]; vt1R = -nre * PRe[1] + nxe * PRe[2]
        vnR[:, -1] = -vnL[:, -1]; vt1R[:, -1] = vt1L[:, -1]
        PRe[0, :, -1] = PLe[0, :, -1]; PRe[3, :, -1] = PLe[3, :, -1]; PRe[4, :, -1] = PLe[4, :, -1]
        PRe[5, :, -1] = PLe[5, :, -1]; PRe[6, :, -1] = PLe[6, :, -1]
        Fe_n = hllc_7var(np.maximum(PLe[0], 1e-10), vnL, vt1L, PLe[3], np.maximum(PLe[4], 1e-10), np.clip(PLe[5], 0.0, 1.0), np.clip(PLe[6], 0.0, 1.0),
                         np.maximum(PRe[0], 1e-10), vnR, vt1R, PRe[3], np.maximum(PRe[4], 1e-10), np.clip(PRe[5], 0.0, 1.0), np.clip(PRe[6], 0.0, 1.0))
        FeQ = np.stack([Sm * Fe_n[0], Sm * (nxe * Fe_n[1] - nre * Fe_n[2]), Sm * (nre * Fe_n[1] + nxe * Fe_n[2]),
                        Sm * r_ef * Fe_n[3], Sm * Fe_n[4], Sm * Fe_n[5], Sm * Fe_n[6]], axis=0)
        FeQ[:, :, 0] = 0.0

        Pt = np.concatenate([P[:, :, :, -2:], P, P[:, :, :, :2]], axis=3)
        st = van_leer(Pt[:, :, :, 1:-1] - Pt[:, :, :, :-2], Pt[:, :, :, 2:] - Pt[:, :, :, 1:-1])
        if has_baffles:
            st = np.where(baffle_slope_zero[None, :, :, :], 0.0, st)
        PLt = Pt[:, :, :, 1:-2] + 0.5 * st[:, :, :, :-1]; PRt = Pt[:, :, :, 2:-1] - 0.5 * st[:, :, :, 1:]
        Gt = hllc_7var(np.maximum(PLt[0], 1e-10), PLt[3], PLt[1], PLt[2], np.maximum(PLt[4], 1e-10), np.clip(PLt[5], 0.0, 1.0), np.clip(PLt[6], 0.0, 1.0),
                       np.maximum(PRt[0], 1e-10), PRt[3], PRt[1], PRt[2], np.maximum(PRt[4], 1e-10), np.clip(PRt[5], 0.0, 1.0), np.clip(PRt[6], 0.0, 1.0))
        GtQ_L = np.stack([S_th * Gt[0], S_th * Gt[2], S_th * Gt[3], S_th * r_thf * Gt[1], S_th * Gt[4], S_th * Gt[5], S_th * Gt[6]], axis=0)
        GtQ_R = GtQ_L.copy()
        if has_baffles:
            GL_b = hllc_7var(np.maximum(PLt[0], 1e-10), PLt[3], PLt[1], PLt[2], np.maximum(PLt[4], 1e-10), np.clip(PLt[5], 0.0, 1.0), np.clip(PLt[6], 0.0, 1.0),
                             np.maximum(PLt[0], 1e-10), -PLt[3], PLt[1], PLt[2], np.maximum(PLt[4], 1e-10), np.clip(PLt[5], 0.0, 1.0), np.clip(PLt[6], 0.0, 1.0))
            GR_b = hllc_7var(np.maximum(PRt[0], 1e-10), -PRt[3], PRt[1], PRt[2], np.maximum(PRt[4], 1e-10), np.clip(PRt[5], 0.0, 1.0), np.clip(PRt[6], 0.0, 1.0),
                             np.maximum(PRt[0], 1e-10), PRt[3], PRt[1], PRt[2], np.maximum(PRt[4], 1e-10), np.clip(PRt[5], 0.0, 1.0), np.clip(PRt[6], 0.0, 1.0))
            m3 = baffle_th_face[None, :, :, :]
            z0 = 0.0 * S_th * GL_b[0]
            GtQ_L = np.where(m3, np.stack([z0, S_th * GL_b[2], S_th * GL_b[3], S_th * r_thf * GL_b[1], z0, z0, z0], axis=0), GtQ_L)
            GtQ_R = np.where(m3, np.stack([z0, S_th * GR_b[2], S_th * GR_b[3], S_th * r_thf * GR_b[1], z0, z0, z0], axis=0), GtQ_R)
        res = -(FxQ[:, 1:] - FxQ[:, :-1]) - (FeQ[:, :, 1:] - FeQ[:, :, :-1]) - (GtQ_L[:, :, :, 1:] - GtQ_R[:, :, :, :-1])
        res[2] += (p_s + r_s * w_s * w_s) * hoop

        if mu > 0.0:
            u_x = Px[1, 1:-1]; v_x = Px[2, 1:-1]; w_x = Px[3, 1:-1]; T_x = Px[4, 1:-1] / np.maximum(Px[0, 1:-1], 1e-10); yv_x = Px[6, 1:-1]; r_x = Px[0, 1:-1]
            u_e = Pe[1, :, 1:-1].copy(); v_e = Pe[2, :, 1:-1].copy(); w_e = Pe[3, :, 1:-1].copy()
            T_e = Pe[4, :, 1:-1] / np.maximum(Pe[0, :, 1:-1], 1e-10); yv_e = Pe[6, :, 1:-1]; r_e = Pe[0, :, 1:-1]
            if outer_wall_noslip:
                u_e[:, -1] = -u_s[:, -1]; v_e[:, -1] = -v_s[:, -1]; w_e[:, -1] = -w_s[:, -1]
            u_t = Pt[1, :, :, 1:-1]; v_t = Pt[2, :, :, 1:-1]; w_t = Pt[3, :, :, 1:-1]
            T_t = Pt[4, :, :, 1:-1] / np.maximum(Pt[0, :, :, 1:-1], 1e-10); yv_t = Pt[6, :, :, 1:-1]; r_t = Pt[0, :, :, 1:-1]

            du_dr_c = (u_e[:, 2:] - u_e[:, :-2]) / dr_span; dv_dr_c = (v_e[:, 2:] - v_e[:, :-2]) / dr_span
            dw_dr_c = (w_e[:, 2:] - w_e[:, :-2]) / dr_span; dT_dr_c = (T_e[:, 2:] - T_e[:, :-2]) / dr_span; dyv_dr_c = (yv_e[:, 2:] - yv_e[:, :-2]) / dr_span
            du_dx_c = (u_x[2:] - u_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * du_dr_c
            dv_dx_c = (v_x[2:] - v_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * dv_dr_c
            dw_dx_c = (w_x[2:] - w_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * dw_dr_c
            dT_dx_c = (T_x[2:] - T_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * dT_dr_c
            dyv_dx_c = (yv_x[2:] - yv_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * dyv_dr_c
            du_dt_c = (u_t[:, :, 2:] - u_t[:, :, :-2]) / (2.0 * dth); dv_dt_c = (v_t[:, :, 2:] - v_t[:, :, :-2]) / (2.0 * dth)
            dw_dt_c = (w_t[:, :, 2:] - w_t[:, :, :-2]) / (2.0 * dth)
            if has_baffles:
                mL_b = baffle_th_face[:, :, :-1]; mR_b = baffle_th_face[:, :, 1:]
                du_dt_c = np.where(mL_b, (u_t[:, :, 2:] - u_t[:, :, 1:-1]) / dth, np.where(mR_b, (u_t[:, :, 1:-1] - u_t[:, :, :-2]) / dth, du_dt_c))
                dv_dt_c = np.where(mL_b, (v_t[:, :, 2:] - v_t[:, :, 1:-1]) / dth, np.where(mR_b, (v_t[:, :, 1:-1] - v_t[:, :, :-2]) / dth, dv_dt_c))
                dw_dt_c = np.where(mL_b, (w_t[:, :, 2:] + w_t[:, :, 1:-1]) / (2.0 * dth), np.where(mR_b, -(w_t[:, :, 1:-1] + w_t[:, :, :-2]) / (2.0 * dth), dw_dt_c))

            def avg_x(arr):
                out = np.empty((nx + 1, nr, nth)); out[1:-1] = wL_xf[1:-1] * arr[:-1] + wR_xf[1:-1] * arr[1:]
                if mode == "periodic_bump":
                    out[0] = wL_xf[0] * arr[-1] + wR_xf[0] * arr[0]; out[-1] = out[0]
                else:
                    out[0] = arr[0]; out[-1] = arr[-1]
                return out
            du_dr_xf = avg_x(du_dr_c); dv_dr_xf = avg_x(dv_dr_c); dw_dr_xf = avg_x(dw_dr_c); dT_dr_xf = avg_x(dT_dr_c); dyv_dr_xf = avg_x(dyv_dr_c)
            du_dx_f = (u_x[1:] - u_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * du_dr_xf
            dv_dx_f = (v_x[1:] - v_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dv_dr_xf
            dw_dx_f = (w_x[1:] - w_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dw_dr_xf
            dT_dx_f = (T_x[1:] - T_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dT_dr_xf
            dyv_dx_f = (yv_x[1:] - yv_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dyv_dr_xf
            div_perp_xf = avg_x(dv_dr_c + (v_s + dw_dt_c) / rb); du_dt_xf = avg_x(du_dt_c)
            uf_x = wL_xf * u_x[:-1] + wR_xf * u_x[1:]; vf_x = wL_xf * v_x[:-1] + wR_xf * v_x[1:]; wf_x = wL_xf * w_x[:-1] + wR_xf * w_x[1:]
            rf_x = wL_xf * r_x[:-1] + wR_xf * r_x[1:]
            txx_xf = mu * ((4.0 / 3.0) * du_dx_f - (2.0 / 3.0) * div_perp_xf); txr_xf = mu * (du_dr_xf + dv_dx_f)
            txt_xf = mu * (du_dt_xf / r_xf + dw_dx_f); qx_xf = -k_th * dT_dx_f; jvx_xf = -D_v * rf_x * dyv_dx_f
            if mode != "periodic_bump":
                qx_xf[0] = 0.0; qx_xf[-1] = 0.0; jvx_xf[0] = 0.0; jvx_xf[-1] = 0.0
            if mode == "closed" or init_type == "quiescent":
                txx_xf[0] = 0.0; txx_xf[-1] = 0.0; txr_xf[0] = 0.0; txr_xf[-1] = 0.0; txt_xf[0] = 0.0; txt_xf[-1] = 0.0
            res[1] += (Sx * txx_xf)[1:] - (Sx * txx_xf)[:-1]; res[2] += (Sx * txr_xf)[1:] - (Sx * txr_xf)[:-1]
            res[3] += (Sx * r_xf * txt_xf)[1:] - (Sx * r_xf * txt_xf)[:-1]
            VFx_e = Sx * (uf_x * txx_xf + vf_x * txr_xf + wf_x * txt_xf - qx_xf); res[4] += VFx_e[1:] - VFx_e[:-1]
            res[6] -= (Sx * jvx_xf)[1:] - (Sx * jvx_xf)[:-1]

            du_dr_ef = (u_e[:, 1:] - u_e[:, :-1]) / dr_f; dv_dr_ef = (v_e[:, 1:] - v_e[:, :-1]) / dr_f
            dw_dr_ef = (w_e[:, 1:] - w_e[:, :-1]) / dr_f; dT_dr_ef = (T_e[:, 1:] - T_e[:, :-1]) / dr_f; dyv_dr_ef = (yv_e[:, 1:] - yv_e[:, :-1]) / dr_f
            def avg_e(arr):
                out = np.zeros((nx, nr + 1, nth)); out[:, 1:-1] = wL_ef[:, 1:-1] * arr[:, :-1] + wR_ef[:, 1:-1] * arr[:, 1:]; return out
            du_dx_ef = avg_e(du_dx_c); dv_dx_ef = avg_e(dv_dx_c); dw_dx_ef = avg_e(dw_dx_c); dT_dx_ef = avg_e(dT_dx_c); dyv_dx_ef = avg_e(dyv_dx_c)
            du_dt_ef = avg_e(du_dt_c); dv_dt_ef = avg_e(dv_dt_c); dw_dt_ef = avg_e(dw_dt_c)
            uf_e = wL_ef * u_e[:, :-1] + wR_ef * u_e[:, 1:]; vf_e = wL_ef * v_e[:, :-1] + wR_ef * v_e[:, 1:]; wf_e = wL_ef * w_e[:, :-1] + wR_ef * w_e[:, 1:]
            rf_e = wL_ef * r_e[:, :-1] + wR_ef * r_e[:, 1:]
            inv_ref = np.where(r_ef > 1e-12, 1.0 / np.where(r_ef > 1e-12, r_ef, 1.0), 0.0)
            div_ef = du_dx_ef + dv_dr_ef + (vf_e + dw_dt_ef) * inv_ref
            txx_ef = mu * (2.0 * du_dx_ef - (2.0 / 3.0) * div_ef); trr_ef = mu * (2.0 * dv_dr_ef - (2.0 / 3.0) * div_ef)
            txr_ef = mu * (du_dr_ef + dv_dx_ef); txt_ef = mu * (du_dt_ef * inv_ref + dw_dx_ef); trt_ef = mu * (dw_dr_ef - wf_e * inv_ref + dv_dt_ef * inv_ref)
            qx_ef = -k_th * dT_dx_ef; qr_ef = -k_th * dT_dr_ef
            jve_ef = -D_v * rf_e * (nxe * dyv_dx_ef + nre * dyv_dr_ef); jve_ef[:, 0] = 0.0; jve_ef[:, -1] = 0.0
            fx_v = nxe * txx_ef + nre * txr_ef; fr_v = nxe * txr_ef + nre * trr_ef; ft_v = nxe * txt_ef + nre * trt_ef
            VFe_u = Sm * fx_v; VFe_v = Sm * fr_v; VFe_w = Sm * r_ef * ft_v
            VFe_e = Sm * (uf_e * fx_v + vf_e * fr_v + wf_e * ft_v - (nxe * qx_ef + nre * qr_ef))
            VFe_u[:, 0] = 0.0; VFe_v[:, 0] = 0.0; VFe_w[:, 0] = 0.0; VFe_e[:, 0] = 0.0
            if outer_wall_noslip:
                fxw, frw, ftw = _outer_wall_noslip_fluxes(mu, u_s[:, -1], v_s[:, -1], w_s[:, -1], Sm[:, -1], nxe[:, -1], nre[:, -1], r_ef[:, -1], dn_wall)
                VFe_u[:, -1] = fxw; VFe_v[:, -1] = frw; VFe_w[:, -1] = ftw; VFe_e[:, -1] = 0.0
            else:
                VFe_u[:, -1] = 0.0; VFe_v[:, -1] = 0.0; VFe_w[:, -1] = 0.0; VFe_e[:, -1] = 0.0
            res[1] += VFe_u[:, 1:] - VFe_u[:, :-1]; res[2] += VFe_v[:, 1:] - VFe_v[:, :-1]
            res[3] += VFe_w[:, 1:] - VFe_w[:, :-1]; res[4] += VFe_e[:, 1:] - VFe_e[:, :-1]
            res[6] -= (Sm * jve_ef)[:, 1:] - (Sm * jve_ef)[:, :-1]

            du_dt_tf = (u_t[:, :, 1:] - u_t[:, :, :-1]) / dth; dv_dt_tf = (v_t[:, :, 1:] - v_t[:, :, :-1]) / dth
            dw_dt_tf = (w_t[:, :, 1:] - w_t[:, :, :-1]) / dth; dT_dt_tf = (T_t[:, :, 1:] - T_t[:, :, :-1]) / dth
            dyv_dt_tf = (yv_t[:, :, 1:] - yv_t[:, :, :-1]) / dth
            def avg_t(arr):
                a_ext = np.concatenate([arr[:, :, -1:], arr, arr[:, :, :1]], axis=2); return 0.5 * (a_ext[:, :, :-1] + a_ext[:, :, 1:])
            du_dx_tf = avg_t(du_dx_c); dv_dr_tf = avg_t(dv_dr_c); dw_dr_tf = avg_t(dw_dr_c); dw_dx_tf = avg_t(dw_dx_c)
            uf_t = 0.5 * (u_t[:, :, :-1] + u_t[:, :, 1:]); vf_t = 0.5 * (v_t[:, :, :-1] + v_t[:, :, 1:]); wf_t = 0.5 * (w_t[:, :, :-1] + w_t[:, :, 1:])
            rf_t = 0.5 * (r_t[:, :, :-1] + r_t[:, :, 1:])
            inv_rt = 1.0 / r_thf; div_tf = du_dx_tf + dv_dr_tf + (vf_t + dw_dt_tf) * inv_rt
            txt_tf = mu * (du_dt_tf * inv_rt + dw_dx_tf); trt_tf = mu * (dw_dr_tf - wf_t * inv_rt + dv_dt_tf * inv_rt)
            ttt_tf = mu * (2.0 * (dw_dt_tf + vf_t) * inv_rt - (2.0 / 3.0) * div_tf); qt_tf = -k_th * dT_dt_tf * inv_rt
            jvt_tf = -D_v * rf_t * dyv_dt_tf * inv_rt
            VG_uL = S_th * txt_tf; VG_vL = S_th * trt_tf; VG_wL = S_th * r_thf * ttt_tf
            VG_eL = S_th * (uf_t * txt_tf + vf_t * trt_tf + wf_t * ttt_tf - qt_tf); VG_yvL = S_th * jvt_tf
            VG_uR, VG_vR, VG_wR, VG_eR, VG_yvR = VG_uL.copy(), VG_vL.copy(), VG_wL.copy(), VG_eL.copy(), VG_yvL.copy()
            if has_baffles:
                if baffle_noslip:
                    tau_xL = mu * (-u_t[:, :, :-1]) / (0.5 * r_thf * dth); tau_xR = mu * (u_t[:, :, 1:]) / (0.5 * r_thf * dth)
                    tau_rL = mu * (-v_t[:, :, :-1]) / (0.5 * r_thf * dth); tau_rR = mu * (v_t[:, :, 1:]) / (0.5 * r_thf * dth)
                    VG_uL = np.where(baffle_th_face, S_th * tau_xL, VG_uL); VG_uR = np.where(baffle_th_face, S_th * tau_xR, VG_uR)
                    VG_vL = np.where(baffle_th_face, S_th * tau_rL, VG_vL); VG_vR = np.where(baffle_th_face, S_th * tau_rR, VG_vR)
                else:
                    VG_uL = np.where(baffle_th_face, 0.0, VG_uL); VG_uR = np.where(baffle_th_face, 0.0, VG_uR)
                    VG_vL = np.where(baffle_th_face, 0.0, VG_vL); VG_vR = np.where(baffle_th_face, 0.0, VG_vR)
                ttt_wL, ttt_wR = _wall_ttt_lr(mu, u_t, v_t, w_t, du_dx_c, dv_dr_c, dth, r_thf)
                VG_wL = np.where(baffle_th_face, S_th * r_thf * ttt_wL, VG_wL); VG_wR = np.where(baffle_th_face, S_th * r_thf * ttt_wR, VG_wR)
                VG_eL = np.where(baffle_th_face, 0.0, VG_eL); VG_eR = np.where(baffle_th_face, 0.0, VG_eR)
                VG_yvL = np.where(baffle_th_face, 0.0, VG_yvL); VG_yvR = np.where(baffle_th_face, 0.0, VG_yvR)
            res[1] += VG_uL[:, :, 1:] - VG_uR[:, :, :-1]; res[2] += VG_vL[:, :, 1:] - VG_vR[:, :, :-1]
            res[3] += VG_wL[:, :, 1:] - VG_wR[:, :, :-1]; res[4] += VG_eL[:, :, 1:] - VG_eR[:, :, :-1]
            res[6] -= VG_yvL[:, :, 1:] - VG_yvR[:, :, :-1]
            div_c = du_dx_c + dv_dr_c + (v_s + dw_dt_c) / rb
            res[2] -= mu * (2.0 * (dw_dt_c + v_s) / rb - (2.0 / 3.0) * div_c) * hoop

        # First-principles two-phase spray vaporization + finite-rate Arrhenius combustion!
        w_vap, w_rxn = eval_spray_sources(r_s, p_s, T_s, yl_s, yv_s, v_s, w_s, sp)
        res[4] += V * (Q_c * w_rxn - L_vap * w_vap)
        res[5] -= V * w_vap
        res[6] += V * (w_vap - w_rxn)

        if q_noise_step is not None:
            res[4] += V * (1.0 / (GAMMA - 1.0)) * wf_noise * q_noise_step[None, :, :]

        dcav = []
        if cavs:
            dp_in = p_in_face - p_in_base
            for (Pc_c, qt_c), cf in zip(cav_states, cavs):
                p_loc = np.tensordot(cf["W"], dp_in * dA_in, axes=([1, 2], [0, 1]))
                dPc = qt_c / cf["V_k"]
                dqt = (cf["wH"] ** 2) * cf["V_k"] * (p_loc - Pc_c - cf["r_nl"] * np.abs(qt_c) * qt_c) - 2.0 * cf["xiH"] * cf["wH"] * qt_c
                dcav.append((dPc, dqt))

        dm_inj = 0.0
        if has_feed:
            p_face = float(np.sum(p_in_face * dA_in) / A_in_tot)
            dp_rel = (p_face - p_face_base) / P_BAR
            m_cur = max(0.0, m_inj_now) if f_check_valve else m_inj_now
            m_res = (0.5 * ((m_cur * abs(m_cur)) / M_c - M_c)) if f_nl else (m_cur - M_c)
            dm_inj = (-m_res - (M_c / (2.0 * f_psi)) * dp_rel) / f_tau_inj
            if f_check_valve and m_cur <= 0.0 and dm_inj < 0.0:
                dm_inj = 0.0
        return res, dcav, dm_inj

    base_res0, _, _ = compute_rhs(Q_base, [(c["Pc"], c["qt"]) for c in cavs], m_inj_state)
    base_rhs_max = float(np.max(np.abs(base_res0 / V)))
    dr_eff = deta_c[None, :, None] * g["Rm"][:, None, None]
    t = 0.0; step = 0
    hist = {k: [] for k in ("t", "e_ch", "pe_ch", "pe_1t", "pe_2t", "pe_3t", "pe_1t1l", "pe_1r", "pe_1l", "pe_mean", "p_peak", "p_mean", "c1_re", "c2_re", "c1r", "c1l")}

    def record(t_now, Qs):
        r_s, u_s, v_s, w_s, p_s, _, _, _ = from_Q(Qs)
        dp_c = (p_s - p_b)[ch_mask]; du_c = (u_s - ux_b)[ch_mask]; dv_c = (v_s - ur_b)[ch_mask]; dw_c = (w_s - ut_b)[ch_mask]
        e_ch = float(0.5 * np.sum(w_ch * (dp_c ** 2 + du_c ** 2 + dv_c ** 2 + dw_c ** 2)))
        pe_ch = float(0.5 * np.sum(w_ch * (dp_c ** 2)))
        c1 = complex(np.sum(w_ch * dp_c * phi_1T * np.exp(-1j * T_ch)))
        c2 = complex(np.sum(w_ch * dp_c * phi_2T * np.exp(-2j * T_ch)))
        c3 = complex(np.sum(w_ch * dp_c * phi_3T * np.exp(-3j * T_ch)))
        c1t1l = complex(np.sum(w_ch * dp_c * phi_1T1L * np.exp(-1j * T_ch)))
        c1r = float(np.sum(w_ch * dp_c * phi_1R)); c1l = float(np.sum(w_ch * dp_c * phi_1L)); c_m = float(np.sum(w_ch * dp_c))
        hist["t"].append(t_now); hist["e_ch"].append(e_ch); hist["pe_ch"].append(pe_ch)
        hist["pe_1t"].append(float(abs(c1) ** 2)); hist["pe_2t"].append(float(abs(c2) ** 2))
        hist["pe_3t"].append(float(abs(c3) ** 2)); hist["pe_1t1l"].append(float(abs(c1t1l) ** 2))
        hist["pe_1r"].append(float(0.5 * c1r * c1r)); hist["pe_1l"].append(float(0.5 * c1l * c1l))
        hist["pe_mean"].append(float(0.5 * c_m * c_m))
        hist["p_peak"].append(float(np.max(np.abs(dp_c)) / P_BAR * 100.0)); hist["p_mean"].append(float(c_m / P_BAR * 100.0))
        hist["c1_re"].append(float(c1.real)); hist["c2_re"].append(float(c2.real)); hist["c1r"].append(c1r); hist["c1l"].append(c1l)

    record(0.0, Q)
    dt_sum = 0.0; n_steps = 0; min_species = 1.0
    while t < t_end - 1e-12:
        if fixed_dt is not None:
            dt = min(fixed_dt, t_end - t)
        else:
            r_s, u_s, v_s, w_s, p_s, _, yv_s, c_s = from_Q(Q)
            T_s = p_s / r_s
            lam_adv = (np.abs(u_s) + c_s) / dx_c[:, None, None] + (np.abs(v_s) + c_s) / dr_eff + (np.abs(w_s) + c_s) / (rb * dth)
            inv_dt = lam_adv / cfl
            if mu > 0.0:
                nu_eff = max(4.0 / 3.0, GAMMA / PR) * mu / r_s
                inv_dt = inv_dt + nu_eff * (1.0 / (dx_c[:, None, None] ** 2) + 1.0 / (dr_eff ** 2) + 1.0 / ((rb * dth) ** 2)) / 0.40
            k_ch = kv + Arxn * ((p_s / P_BAR) ** n_rxn) * np.exp(np.clip(-theta_a * (T_B / np.maximum(T_s, 0.05) - 1.0), -40.0, 12.0)) * (
                1.0 + theta_a * (T_B / np.maximum(T_s, 0.05)) * (Q_c * (GAMMA - 1.0) / np.maximum(T_s, 0.05)) * yv_s
            )
            inv_dt = inv_dt + k_ch / 0.28
            dt = min(1.0 / float(np.max(inv_dt)), t_end - t)
        if dt <= 0.0:
            break
        q_noise = None
        if has_noise and t < noise_t_off - 1e-12:
            if noise_dW is not None:
                dW = noise_dW[min(step, len(noise_dW) - 1)]
                q_noise = (noise_sigma / dt) * np.tensordot(dW, noise_basis, axes=(0, 0))
            else:
                xi_k = noise_rng.standard_normal(6)
                q_noise = (noise_sigma / np.sqrt(dt)) * np.tensordot(xi_k, noise_basis, axes=(0, 0))

        c_st = [(c["Pc"], c["qt"]) for c in cavs]
        k1, dc1, dm1 = compute_rhs(Q, c_st, m_inj_state, q_noise_step=q_noise)
        Q1 = Q + dt * k1; m1 = m_inj_state + dt * dm1
        c_st1 = [(Pc + dt * dPc, qt + dt * dqt) for (Pc, qt), (dPc, dqt) in zip(c_st, dc1)]
        k2, dc2, dm2 = compute_rhs(Q1, c_st1, m1, q_noise_step=q_noise)
        Q = 0.5 * (Q + Q1 + dt * k2); m_inj_state = 0.5 * (m_inj_state + m1 + dt * dm2)
        for cf, (Pc, qt), (dPc1, dqt1), (dPc2, dqt2) in zip(cavs, c_st, dc1, dc2):
            cf["Pc"] = Pc + 0.5 * dt * (dPc1 + dPc2); cf["qt"] = qt + 0.5 * dt * (dqt1 + dqt2)
        t += dt; step += 1; dt_sum += dt; n_steps += 1
        if mode == "periodic_bump":
            cur = total_conserved_invariants(Q)
            max_cons = np.maximum(max_cons, np.abs(cur - init_inv) / np.maximum(np.abs(init_inv), 1.0))
            min_species = min(min_species, float(np.min(Q[5] / V)), float(np.min(Q[6] / V)))
        if step % record_stride == 0 or t >= t_end - 1e-12:
            record(t, Q)

    return {
        **{k: np.array(v) for k, v in hist.items()},
        "gcl_x": g["gcl_x"], "gcl_r": g["gcl_r"], "max_cons": max_cons, "min_species": min_species,
        "base_rhs_max": base_rhs_max, "quiescent_err": float(np.max(np.abs(Q - Q0))),
        "dt_mean": float(dt_sum / max(n_steps, 1)),
    }


# ---------------------------------------------------------------------------
# 5. Summary & Task Helpers
# ---------------------------------------------------------------------------

def fit_lin_envelope(t: np.ndarray, y: np.ndarray, t0: float, t1: float) -> float:
    m = (t >= t0) & (t <= t1) & (y > 1e-34)
    if np.sum(m) < 8:
        return 0.0
    tm, ym = t[m], y[m]
    pks = [i for i in range(1, len(ym) - 1) if ym[i] >= ym[i - 1] and ym[i] >= ym[i + 1]]
    if len(pks) >= 4:
        return float(0.5 * np.polyfit(tm[pks], np.log(ym[pks]), 1)[0])
    return float(0.5 * np.polyfit(tm, np.log(ym), 1)[0])


def fit_freq(t: np.ndarray, sig: np.ndarray, t0: float, t1: float) -> float:
    m = (t >= t0) & (t <= t1); tm, sm = t[m], sig[m] - np.mean(sig[m])
    tu = np.linspace(tm[0], tm[-1], max(512, 4 * len(tm)))
    su = np.interp(tu, tm, sm) * np.hanning(len(tu)); dtu = tu[1] - tu[0]
    spec = np.abs(np.fft.rfft(su, n=16 * len(tu))); freqs = 2.0 * np.pi * np.fft.rfftfreq(16 * len(tu), d=dtu)
    spec[freqs < 0.05] = 0.0
    return float(freqs[int(np.argmax(spec))])


def summarize_lin(d: dict, mode_key: str, t0: float = 10.0, t1: float | None = None) -> dict:
    t = d["t"]; t_hi = float(t[-1]) if t1 is None else min(float(t[-1]), t1)
    pe_map = {"1T": "pe_1t", "2T": "pe_2t", "1R": "pe_1r", "1L": "pe_1l", "k0": "pe_mean"}
    sig_map = {"1T": "c1_re", "2T": "c2_re", "1R": "c1r", "1L": "c1l", "k0": "p_mean"}
    return {
        "alpha_ch": fit_lin_envelope(t, d["e_ch"], t0, t_hi),
        "alpha_mode": fit_lin_envelope(t, d[pe_map[mode_key]], t0, t_hi),
        "omega": fit_freq(t, d[sig_map[mode_key]], t0, t_hi),
        "e_ch_end": float(d["e_ch"][-1]), "pe_mode_end": float(d[pe_map[mode_key]][-1]),
        "base_rhs_max": float(d["base_rhs_max"]),
    }


def summarize_nl(d: dict) -> dict:
    t = d["t"]; t_end = float(t[-1]); late = t >= 0.75 * t_end
    pe_ch_l = float(np.mean(d["pe_ch"][late])); pe_1t_l = float(np.mean(d["pe_1t"][late]))
    pe_1t1l_l = float(np.mean(d["pe_1t1l"][late])); pe_mean_l = float(np.mean(d["pe_mean"][late]))
    pe_1l_l = float(np.mean(d["pe_1l"][late])); pe_2t_l = float(np.mean(d["pe_2t"][late]))
    pe_1r_l = float(np.mean(d["pe_1r"][late]))
    mode_shares = {"1T": pe_1t_l, "1T1L": pe_1t1l_l, "2T": pe_2t_l, "1R": pe_1r_l, "1L": pe_1l_l, "k0": pe_mean_l}
    ac_1t = float(np.std(d["c1_re"][late]) / P_BAR * 100.0)
    ac_2t = float(np.std(d["c2_re"][late]) / P_BAR * 100.0)
    ac_1r = float(np.std(d["c1r"][late]) / P_BAR * 100.0)
    ac_1l = float(np.std(d["c1l"][late]) / P_BAR * 100.0)
    ac_k0 = float(np.std(d["p_mean"][late]))
    ac_rms = float(np.sqrt(2.0 * ac_1t * ac_1t + 2.0 * ac_2t * ac_2t + ac_1r * ac_1r + ac_1l * ac_1l + ac_k0 * ac_k0))
    return {
        "t_end": t_end,
        "p_peak_late": float(np.mean(d["p_peak"][late])), "p_peak_std_late": float(np.std(d["p_peak"][late])),
        "p_peak_max_late": float(np.max(d["p_peak"][late])), "p_peak_end": float(d["p_peak"][-1]),
        "max_abs_pbar_pct": float(np.max(np.abs(d["p_mean"][late]))),
        "ac_rms_pct": ac_rms, "ac_1t_pct": ac_1t, "ac_1r_pct": ac_1r, "ac_k0_pct": ac_k0,
        "e_wave_late": float(np.mean(d["e_ch"][late])),
        "pe_ch_late": pe_ch_l, "pe_1t_late": pe_1t_l, "pe_1t1l_late": pe_1t1l_l,
        "pe_mean_late": pe_mean_l, "pe_1l_late": pe_1l_l,
        "frac_1t_of_pe": float(pe_1t_l / max(pe_ch_l, 1e-40)),
        "frac_1t1l_of_pe": float(pe_1t1l_l / max(pe_ch_l, 1e-40)),
        "frac_k0_of_pe": float(pe_mean_l / max(pe_ch_l, 1e-40)),
        "dom_mode": max(mode_shares, key=mode_shares.get),
        "slope_tail": fit_lin_envelope(t, d["e_ch"], 0.65 * t_end, t_end),
        "slope_1t_last20": fit_lin_envelope(t, d["pe_1t"], max(0.0, t_end - 20.0), t_end),
        "slope_1t1l_tail": fit_lin_envelope(t, d["pe_1t1l"], 0.65 * t_end, t_end),
        "dt_mean": float(d.get("dt_mean", 0.0)),
    }


def make_triband_spray(w1T: float = 1.7175, w2T: float = 3.376, w1L: float = 2.09, w1R: float = S02,
                       beta_tot: float = 0.05, nonlinear: bool = True) -> list[dict]:
    scale = beta_tot / 0.05
    return [
        {"beta": 0.0040 * scale, "wH": w1R, "xiH": 0.24, "sigma_o": 0.035, "n_cav": 1, "r_lo": 0.00, "r_hi": 0.30, "nonlinear": nonlinear},
        {"beta": 0.0110 * scale, "wH": w1L, "xiH": 0.18, "sigma_o": 0.140, "n_cav": 5, "r_lo": 0.44, "r_hi": 0.74, "nonlinear": nonlinear, "sector_clip": True},
        {"beta": 0.0285 * scale, "wH": w1T, "xiH": 0.24, "sigma_o": 0.240, "n_cav": 5, "r_lo": 0.78, "r_hi": 1.00, "nonlinear": nonlinear, "sector_clip": True},
        {"beta": 0.0065 * scale, "wH": w2T, "xiH": 0.20, "sigma_o": 0.100, "n_cav": 5, "r_lo": 0.78, "r_hi": 1.00, "nonlinear": nonlinear, "sector_clip": True},
    ]


def _run_sim(args):
    name, kw, cache_path = args
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return name, pickle.load(f), 0.0
    t0 = time.time()
    out = simulate_3d_spray_ns(**kw)
    dt = time.time() - t0
    if cache_path:
        with open(cache_path, "wb") as f:
            pickle.dump(out, f)
    return name, out, dt


def _run_axi(args):
    name, kw, cache_path = args
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return name, pickle.load(f), 0.0
    t0 = time.time()
    out = relax_axi_spray_bell_base(**kw)
    dt = time.time() - t0
    if cache_path:
        with open(cache_path, "wb") as f:
            pickle.dump(out, f)
    return name, out, dt


# ---------------------------------------------------------------------------
# 6. Main Orchestration & Plotting
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = os.environ.get("EXP019_CACHE_DIR", "/tmp/exp019_cache")
    os.makedirs(cache_dir, exist_ok=True)
    calib_only = os.environ.get("EXP019_CALIB_ONLY", "0") == "1"
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    cpath = lambda tag: os.path.join(cache_dir, f"{tag}.pkl")

    print("=" * 100)
    print("Entry 019: First-Principles Two-Phase Spray Vaporization & Finite-Rate Arrhenius Combustion")
    print("=" * 100)

    # ---- Step 0A: Exact 1D Complex-Step Jacobian Anchor (nx=48 & nx=64) ----
    print("\n--- Step 0A: Analytical Transfer Function & Exact 1D/Quasi-3D Complex-Step Spectra ---")
    spec_1d = {}
    for psi in (0.06, 0.12, 0.25, 0.35, 100.0):
        key = f"s0_p{int(round(psi*100))}" if psi < 10 else "s0_rigid"
        spec_1d[key] = exact_1d_spray_spectrum(SPRAY_DEF, psi=psi, nx=48, s_mn=0.0)
        print(f"  1D {key:10s}: rhs={spec_1d[key]['rhs_max']:.1e}, x_f={spec_1d[key]['x_f']:.3f}, "
              f"DC={spec_1d[key]['max_real_dc']:+.3f}, chug=({spec_1d[key]['chug_alpha']:+.4f}, w={spec_1d[key]['chug_omega']:.3f}), "
              f"1L=({spec_1d[key]['ac_alpha']:+.4f}, w={spec_1d[key]['ac_omega']:.3f})")
    spec_1d["s1T_nx48"] = exact_1d_spray_spectrum(SPRAY_DEF, psi=0.25, nx=48, use_feed=False, s_mn=S11)
    spec_1d["s1T_nx64"] = exact_1d_spray_spectrum(SPRAY_DEF, psi=0.25, nx=64, use_feed=False, s_mn=S11)
    spec_1d["s0_p25_nx64"] = exact_1d_spray_spectrum(SPRAY_DEF, psi=0.25, nx=64, s_mn=0.0)
    print(f"  Quasi-3D 1T (nx=48): alpha={spec_1d['s1T_nx48']['ac_alpha']:+.5f}, w={spec_1d['s1T_nx48']['ac_omega']:.4f}")
    print(f"  Quasi-3D 1T (nx=64): alpha={spec_1d['s1T_nx64']['ac_alpha']:+.5f}, w={spec_1d['s1T_nx64']['ac_omega']:.4f}")

    # ---- Step 0B: Axisymmetric Reacting Smooth-Bell Bases (tol=1e-9, nr=14 & nr=20) ----
    print("\n--- Step 0B: Steady Reacting Smooth-Bell Bases (tol=1e-9, Free-Slip & No-Slip Outer Wall) ---")
    axi_tasks = [
        ("axi_spray_14_sf", dict(nx=32, nr=14, spray=SPRAY_DEF, Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, max_iter=120000, tol=1e-9), cpath("axi_spray_14_sf")),
        ("axi_spray_14_ns", dict(nx=32, nr=14, spray=SPRAY_DEF, Re=500.0, eta_stretch=1.6, outer_wall_noslip=True,  max_iter=140000, tol=1e-9), cpath("axi_spray_14_ns")),
        ("axi_spray_20_ns", dict(nx=32, nr=20, spray=SPRAY_DEF, Re=500.0, eta_stretch=1.6, outer_wall_noslip=True,  max_iter=160000, tol=1e-9), cpath("axi_spray_20_ns")),
    ]
    axi_res = {}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for name, out, dt in ex.map(_run_axi, axi_tasks):
            axi_res[name] = out
            print(f"  {name:16s}: rhs={out['rhs_max']:.2e} (it={out['iters']}), x_f={out['x_f']:.3f}, "
                  f"T={out['T_in_cell']:.3f}->{out['T_ch_core']:.3f}, Yl={out['Yl_ch_core']:.4f}, Yv={out['Yv_ch_core']:.5f}, "
                  f"M_ex=({out['M_exit_center']:.3f},{out['M_exit_wall_cell']:.3f}), d*={out['delta_star_mid']:.4f} ({dt:.1f}s)")

    # ---- Phase 1: Conservation, Zero-Drift, Bare-Bell Linear Frequencies & Retuning Check ----
    print("\n--- Phase 1: Conservation, Equilibrium Drift, Bare-Bell Linear Spectra & Thermal Retuning ---")
    cav_iso_lin = make_triband_spray(**WH_ISO, beta_tot=0.05, nonlinear=False)
    cav_iso_nl = make_triband_spray(**WH_ISO, beta_tot=0.05, nonlinear=True)
    # Thermally stratified baffled retuning targets measured in Phase 1 (baf_ns_1T=1.692, bare_1R=3.574 [-9%], 2T=2.925, 1L=1.728)
    WH_RET = dict(w1T=1.69, w2T=3.15, w1L=1.80, w1R=3.57)
    cav_ret_lin = make_triband_spray(**WH_RET, beta_tot=0.05, nonlinear=False)
    cav_ret_nl = make_triband_spray(**WH_RET, beta_tot=0.05, nonlinear=True)

    p1_jobs = {
        "cons_spray_wavy_noslip": dict(
            nx=16, nr=12, nth=40, t_end=2.0, mode="periodic_bump", Re=500.0, x_stretch=1.5, eta_stretch=1.8,
            outer_wall_noslip=True, spray={**SPRAY_DEF, "beta_u": 4.0}, init_type="periodic_3d_reacting", A_eq=0.05,
            n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=True, record_stride=10,
        ),
        "drift_spray_bell_ns": dict(
            nx=32, nr=14, nth=40, t_end=40.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True,
            spray=SPRAY_DEF, init_type="steady_mean", A_eq=0.0, feed_spec={"psi": 0.25, "nonlinear": True, "check_valve": True},
            n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_nl, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24,
        ),
        # Bare smooth-bell linear spectra (adiabatic no-slip outer wall, zero cavities/baffles, psi=0.25)
        "bare_ns_lin_1T": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "bare_sf_lin_1T": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_14_sf"]["prim_axi"], record_stride=20),
        "bare_ns_lin_2T": dict(nx=32, nr=14, nth=40, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_2T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "bare_ns_lin_1R": dict(nx=32, nr=14, nth=8,  t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="1R", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=16),
        "bare_ns_lin_1L": dict(nx=32, nr=14, nth=8,  t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="1L", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=16),
        # Baffled (no cavities) linear 1T to measure exact stratified baffled frequency!
        "baf_ns_lin_1T": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        # Linear k=0 psi-sweep in the 3D no-slip outer-wall smooth bell (with baffles + cavities)
        "lin_k0_p06": dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.06, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24),
        "lin_k0_p12": dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.12, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24),
        "lin_k0_p25": dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24),
        "lin_k0_p35": dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.35, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24),
        # Hot linear 1T & 1R: Isothermal cavity tuning vs. Thermally Retuned vs. Ranz-Marshall linear invariance!
        "hot_iso_lin_1T": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_iso_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "hot_ret_lin_1T": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "hot_rm_lin_1T":  dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray={**SPRAY_DEF, "beta_u": 10.0}, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "hot_iso_lin_1R": dict(nx=32, nr=14, nth=8,  t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="1R", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_iso_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=16),
        "hot_ret_lin_1R": dict(nx=32, nr=14, nth=8,  t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="1R", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=16),
    }

    # Add coupled-path Brownian dt-invariance pair for Exp 4 (dt=6e-4 vs 3e-4, t=40)
    dt_f = 3.0e-4; dt_c = 6.0e-4; t_dtpair = 40.0
    n_fine = int(round(t_dtpair / dt_f))
    if n_fine % 2 == 1:
        n_fine += 1
    rng_pair = np.random.default_rng(2026)
    dW_fine = np.sqrt(dt_f) * rng_pair.standard_normal((n_fine, 6))
    dW_coarse = dW_fine[0::2] + dW_fine[1::2]
    if not calib_only:
        p1_jobs["dtpair_coarse"] = dict(nx=32, nr=14, nth=40, t_end=t_dtpair, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="steady_mean", A_eq=0.0, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], noise_spec={"sigma": 2e-4, "dW_seq": dW_coarse}, fixed_dt=dt_c, record_stride=20)
        p1_jobs["dtpair_fine"]   = dict(nx=32, nr=14, nth=40, t_end=t_dtpair, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="steady_mean", A_eq=0.0, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], noise_spec={"sigma": 2e-4, "dW_seq": dW_fine},   fixed_dt=dt_f, record_stride=40)

    p1_res = {}; fresh_compute_sec = 0.0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_sim, (k, kw, cpath(f"p1_{k}"))) for k, kw in p1_jobs.items()]
        done = 0
        for fut in as_completed(futs):
            name, out, dt = fut.result(); p1_res[name] = out; done += 1; fresh_compute_sec += dt
            if dt > 0.0:
                print(f"    [{done:2d}/{len(p1_jobs)}] {name} ({dt:.1f}s)")

    mc = p1_res["cons_spray_wavy_noslip"]["max_cons"]
    print(f"\n  Conservation (wavy reacting no-slip bell): mass={mc[0]:.2e}, ang_mom={mc[1]:.2e}, E_total={mc[2]:.2e}, min_species={p1_res['cons_spray_wavy_noslip']['min_species']:.2e}")
    print(f"  Zero-drift equilibrium (t=40): base_rhs={p1_res['drift_spray_bell_ns']['base_rhs_max']:.2e}, e_ch_end={p1_res['drift_spray_bell_ns']['e_ch'][-1]:.2e}")
    for k, mk in [("bare_sf_lin_1T", "1T"), ("bare_ns_lin_1T", "1T"), ("bare_ns_lin_2T", "2T"), ("bare_ns_lin_1R", "1R"),
                  ("bare_ns_lin_1L", "1L"), ("baf_ns_lin_1T", "1T"), ("hot_iso_lin_1T", "1T"), ("hot_ret_lin_1T", "1T"),
                  ("hot_rm_lin_1T", "1T"), ("hot_iso_lin_1R", "1R"), ("hot_ret_lin_1R", "1R")]:
        s = summarize_lin(p1_res[k], mk, t0=10.0)
        print(f"  {k:16s}: a_ch={s['alpha_ch']:+.5f}, a_mode={s['alpha_mode']:+.5f}, w={s['omega']:.4f}")
    for k in ("lin_k0_p06", "lin_k0_p12", "lin_k0_p25", "lin_k0_p35"):
        s = summarize_lin(p1_res[k], "k0", t0=6.0, t1=35.0)
        print(f"  {k:16s}: a_k0={s['alpha_mode']:+.5f}, w={s['omega']:.4f}")

    if calib_only:
        print(f"\nCALIB_ONLY finished in {time.time() - t_start:.1f}s!")
        return

    # ---- Phase 2: Exp 2 (k=0 Fold), Exp 3 (Bare NL, Retuning, Ranz-Marshall Triggering, 6-Mode Quench) & Exp 4 (4-Seed Stochastic) ----
    print("\n--- Phase 2: Nonlinear k=0 Fold, Bare & Ranz-Marshall 3D Runs, 6-Mode Quench & 4-Seed Stochastic Ensemble ---")
    def _spray_nl(psi=0.25, init="spin_1T", A_eq=0.04, t_end=130.0, nr=14, noslip_ow=True,
                  n_baf=5, cav=None, beta_u=0.0, noise_spec=None, spray_over=None):
        sp_use = {**SPRAY_DEF, **(spray_over or {}), "beta_u": beta_u}
        pb_key = "axi_spray_20_ns" if nr == 20 else ("axi_spray_14_ns" if noslip_ow else "axi_spray_14_sf")
        return dict(
            nx=32, nr=nr, nth=40, t_end=t_end, mode="bell_smooth", Re=500.0, eta_stretch=1.6,
            outer_wall_noslip=noslip_ow, spray=sp_use, init_type=init, A_eq=A_eq,
            feed_spec={"psi": psi, "nonlinear": True, "check_valve": True},
            n_baffles=n_baf, L_b=0.45, r_b=0.42, baffle_noslip=False, cav_spec=cav,
            prim_base=axi_res[pb_key]["prim_axi"], noise_spec=noise_spec, record_stride=32,
        )

    p2_jobs = {
        # Exp 2: Physical spray-Arrhenius nonlinear k=0 bulk-pulse audit (zero kappa_nl!)
        "k0_p06_A04": _spray_nl(psi=0.06, init="bulk_k0", A_eq=0.04, t_end=140.0, cav=cav_ret_nl),
        "k0_p12_A04": _spray_nl(psi=0.12, init="bulk_k0", A_eq=0.04, t_end=140.0, cav=cav_ret_nl),
        "k0_p12_A10": _spray_nl(psi=0.12, init="bulk_k0", A_eq=0.10, t_end=140.0, cav=cav_ret_nl),
        "k0_p25_A04": _spray_nl(psi=0.25, init="bulk_k0", A_eq=0.04, t_end=140.0, cav=cav_ret_nl),
        "k0_p25_A08": _spray_nl(psi=0.25, init="bulk_k0", A_eq=0.08, t_end=140.0, cav=cav_ret_nl),
        "k0_p25_A12": _spray_nl(psi=0.25, init="bulk_k0", A_eq=0.12, t_end=140.0, cav=cav_ret_nl),
        "k0_p35_A12": _spray_nl(psi=0.35, init="bulk_k0", A_eq=0.12, t_end=140.0, cav=cav_ret_nl),
        # Exp 3A: Bare-bell nonlinear spray-Arrhenius limit cycles (no baffles, no cavities!)
        "bare_ns_nl_1T":   _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=140.0, n_baf=0, cav=None),
        "bare_sf_nl_1T":   _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=140.0, noslip_ow=False, n_baf=0, cav=None),
        "bare_ns_nl_st1T": _spray_nl(psi=0.25, init="stand_1T", A_eq=0.04, t_end=140.0, n_baf=0, cav=None),
        # Exp 3B: Controlled 5% tri50_clip (isothermal vs thermally retuned, free-slip vs no-slip, nr=14 vs nr=20)
        "ctrl_iso_ns_1T":  _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=130.0, cav=cav_iso_nl),
        "ctrl_ret_sf_1T":  _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=130.0, noslip_ow=False, cav=cav_ret_nl),
        "ctrl_ret_ns_1T":  _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=130.0, cav=cav_ret_nl),
        "ctrl_ret_ns20_1T":_spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=110.0, nr=20, cav=cav_ret_nl),
        # Exp 3C: All 6 single-mode bombs on 32x14 no-slip outer wall at psi=0.25 (pure Arrhenius, beta_u=0)
        "all6_ns_st1T":    _spray_nl(psi=0.25, init="stand_1T", A_eq=0.04, t_end=130.0, cav=cav_ret_nl),
        "all6_ns_2T":      _spray_nl(psi=0.25, init="spin_2T",  A_eq=0.04, t_end=110.0, cav=cav_ret_nl),
        "all6_ns_1R":      _spray_nl(psi=0.25, init="1R",       A_eq=0.04, t_end=130.0, cav=cav_ret_nl),
        "all6_ns_1L":      _spray_nl(psi=0.25, init="1L",       A_eq=0.04, t_end=130.0, cav=cav_ret_nl),
        # Exp 3D: Physical Priem-Heidmann Ranz-Marshall transverse velocity stripping (beta_u = 10.0, 20.0)
        "rm10_bare_1T_A04": _spray_nl(psi=0.25, init="spin_1T", A_eq=0.04, t_end=130.0, n_baf=0, cav=None, beta_u=10.0),
        "rm10_ctrl_sf_A06": _spray_nl(psi=0.25, init="spin_1T", A_eq=0.06, t_end=130.0, noslip_ow=False, cav=cav_ret_nl, beta_u=10.0),
        "rm10_ctrl_ns_A06": _spray_nl(psi=0.25, init="spin_1T", A_eq=0.06, t_end=130.0, cav=cav_ret_nl, beta_u=10.0),
        "rm20_ctrl_sf_A06": _spray_nl(psi=0.25, init="spin_1T", A_eq=0.06, t_end=130.0, noslip_ow=False, cav=cav_ret_nl, beta_u=20.0),
        "rm20_ctrl_ns_A06": _spray_nl(psi=0.25, init="spin_1T", A_eq=0.06, t_end=130.0, cav=cav_ret_nl, beta_u=20.0),
        # Exp 4: 4-Seed Ensemble Broadband 3D Stochastic Audit (free-slip vs no-slip outer wall at sigma=0.0020 & 0.0040)
        "stoc_sf_s11":     _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=False, cav=cav_ret_nl, noise_spec={"sigma": 0.0020, "seed": 11}),
        "stoc_sf_s22":     _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=False, cav=cav_ret_nl, noise_spec={"sigma": 0.0020, "seed": 22}),
        "stoc_sf_s33":     _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=False, cav=cav_ret_nl, noise_spec={"sigma": 0.0020, "seed": 33}),
        "stoc_sf_s44":     _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=False, cav=cav_ret_nl, noise_spec={"sigma": 0.0020, "seed": 44}),
        "stoc_ns_s11":     _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=True,  cav=cav_ret_nl, noise_spec={"sigma": 0.0020, "seed": 11}),
        "stoc_ns_s22":     _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=True,  cav=cav_ret_nl, noise_spec={"sigma": 0.0020, "seed": 22}),
        "stoc_ns_s33":     _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=True,  cav=cav_ret_nl, noise_spec={"sigma": 0.0020, "seed": 33}),
        "stoc_ns_s44":     _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=True,  cav=cav_ret_nl, noise_spec={"sigma": 0.0020, "seed": 44}),
        "stoc_ns_hi_s11":  _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=True,  cav=cav_ret_nl, beta_u=10.0, noise_spec={"sigma": 0.0040, "seed": 11}),
    }

    p2_res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_sim, (k, kw, cpath(f"p2_{k}"))) for k, kw in p2_jobs.items()]
        done = 0
        for fut in as_completed(futs):
            name, out, dt = fut.result(); p2_res[name] = out; done += 1; fresh_compute_sec += dt
            if dt > 0.0:
                print(f"    [{done:2d}/{len(p2_jobs)}] {name} ({dt:.1f}s)")

    # ---- Compute Coupled-Path Brownian dt-Invariance Summary ----
    dc = p1_res["dtpair_coarse"]; df = p1_res["dtpair_fine"]
    m_c = dc["t"] >= 10.0; t_c = dc["t"][m_c]
    ec_c = dc["e_ch"][m_c]; ec_f = np.interp(t_c, df["t"], df["e_ch"])
    p11_c = dc["pe_1t1l"][m_c]; p11_f = np.interp(t_c, df["t"], df["pe_1t1l"])
    pm_c = dc["p_mean"][m_c]; pm_f = np.interp(t_c, df["t"], df["p_mean"])
    dt_pair_summary = {
        "dt_coarse": dt_c, "dt_fine": dt_f,
        "mean_e_coarse": float(np.mean(ec_c)), "mean_e_fine": float(np.mean(ec_f)),
        "mean_e_ratio": float(np.mean(ec_c) / max(np.mean(ec_f), 1e-40)),
        "rel_l2_e_ch": float(np.linalg.norm(ec_c - ec_f) / max(np.linalg.norm(ec_f), 1e-40)),
        "rel_l2_pe_1t1l": float(np.linalg.norm(p11_c - p11_f) / max(np.linalg.norm(p11_f), 1e-40)),
        "rel_l2_p_mean": float(np.linalg.norm(pm_c - pm_f) / max(np.linalg.norm(pm_f), 1e-40)),
    }

    # ---- Assemble 4-Seed Ensemble Statistics ----
    sf_ens = [summarize_nl(p2_res[f"stoc_sf_s{sd}"]) for sd in (11, 22, 33, 44)]
    ns_ens = [summarize_nl(p2_res[f"stoc_ns_s{sd}"]) for sd in (11, 22, 33, 44)]
    def ens_stats(lst):
        return {
            "n_seeds": len(lst),
            "p_peak_mean": float(np.mean([x["p_peak_late"] for x in lst])),
            "p_peak_std":  float(np.std([x["p_peak_late"] for x in lst])),
            "e_wave_mean": float(np.mean([x["e_wave_late"] for x in lst])),
            "e_wave_std":  float(np.std([x["e_wave_late"] for x in lst])),
            "k0_pct_mean": float(100.0 * np.mean([x["frac_k0_of_pe"] for x in lst])),
            "k0_pct_std":  float(100.0 * np.std([x["frac_k0_of_pe"] for x in lst])),
            "1t1l_pct_mean": float(100.0 * np.mean([x["frac_1t1l_of_pe"] for x in lst])),
            "1t1l_pct_std":  float(100.0 * np.std([x["frac_1t1l_of_pe"] for x in lst])),
            "ac_rms_mean": float(np.mean([x["ac_rms_pct"] for x in lst])),
            "ac_rms_std":  float(np.std([x["ac_rms_pct"] for x in lst])),
            "1t_pct_mean": float(100.0 * np.mean([x["frac_1t_of_pe"] for x in lst])),
            "1t_pct_std":  float(100.0 * np.std([x["frac_1t_of_pe"] for x in lst])),
            "dom_modes": [x["dom_mode"] for x in lst],
        }

    # ---- Save Metrics JSON ----
    metrics = {
        "meta": {
            "entry": "019", "Re": 500.0, "M_c": 0.12, "spray": SPRAY_DEF,
            "WH_ISO": WH_ISO, "WH_RET": WH_RET,
            "wall_sec_this_run": round(time.time() - t_start, 1),
            "fresh_cpu_sec_this_run": round(fresh_compute_sec, 1),
            "cache_used": fresh_compute_sec < 10.0,
            "reference_full_run_wall_sec": 24721.9,
        },
        "exp1_conservation_and_anchors": {
            "cons_spray_wavy_noslip": {
                "gcl_x_identity": float(p1_res["cons_spray_wavy_noslip"]["gcl_x"]),
                "gcl_r_identity": float(p1_res["cons_spray_wavy_noslip"]["gcl_r"]),
                "mass": float(mc[0]), "ang_mom": float(mc[1]), "energy_total_chem": float(mc[2]),
                "min_species": float(p1_res["cons_spray_wavy_noslip"]["min_species"]),
            },
            "drift_spray_bell_ns": {
                "base_rhs_max": float(p1_res["drift_spray_bell_ns"]["base_rhs_max"]),
                "quiescent_err": float(p1_res["drift_spray_bell_ns"]["quiescent_err"]),
                "e_ch_end": float(p1_res["drift_spray_bell_ns"]["e_ch"][-1]),
            },
            "spec_1d_complex_step": {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, list)} for k, v in spec_1d.items()},
            "axi_bases": {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray)} for k, v in axi_res.items()},
        },
        "exp2_k0_spray_fold": {
            "lin_k0_bell": {k: summarize_lin(p1_res[k], "k0", t0=6.0, t1=35.0) for k in ("lin_k0_p06", "lin_k0_p12", "lin_k0_p25", "lin_k0_p35")},
            "nl_k0_fold": {k: summarize_nl(p2_res[k]) for k in ("k0_p06_A04", "k0_p12_A04", "k0_p12_A10", "k0_p25_A04", "k0_p25_A08", "k0_p25_A12", "k0_p35_A12")},
        },
        "exp3_bare_retuning_ranz_marshall": {
            "lin_modes": {k: summarize_lin(p1_res[k], mk, t0=10.0) for k, mk in [
                ("bare_sf_lin_1T", "1T"), ("bare_ns_lin_1T", "1T"), ("bare_ns_lin_2T", "2T"), ("bare_ns_lin_1R", "1R"),
                ("bare_ns_lin_1L", "1L"), ("baf_ns_lin_1T", "1T"), ("hot_iso_lin_1T", "1T"), ("hot_ret_lin_1T", "1T"),
                ("hot_rm_lin_1T", "1T"), ("hot_iso_lin_1R", "1R"), ("hot_ret_lin_1R", "1R"),
            ]},
            "nl_runs": {k: summarize_nl(p2_res[k]) for k in (
                "bare_ns_nl_1T", "bare_sf_nl_1T", "bare_ns_nl_st1T",
                "ctrl_iso_ns_1T", "ctrl_ret_sf_1T", "ctrl_ret_ns_1T", "ctrl_ret_ns20_1T",
                "all6_ns_st1T", "all6_ns_2T", "all6_ns_1R", "all6_ns_1L",
                "rm10_bare_1T_A04", "rm10_ctrl_sf_A06", "rm10_ctrl_ns_A06", "rm20_ctrl_sf_A06", "rm20_ctrl_ns_A06",
            )},
        },
        "exp4_stochastic_ensemble": {
            "coupled_dt_invariance": dt_pair_summary,
            "free_slip_4seed": ens_stats(sf_ens),
            "noslip_4seed": ens_stats(ns_ens),
            "individual_runs": {k: summarize_nl(p2_res[k]) for k in (
                "stoc_sf_s11", "stoc_sf_s22", "stoc_sf_s33", "stoc_sf_s44",
                "stoc_ns_s11", "stoc_ns_s22", "stoc_ns_s33", "stoc_ns_s44", "stoc_ns_hi_s11",
            )},
        },
    }

    with open(RESULTS_DIR / "exp019_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics -> {RESULTS_DIR / 'exp019_metrics.json'}")

    # ---- Console Summary ----
    print("\n--- Summary Exp 2: Physical Spray-Arrhenius k=0 Fold (Zero kappa_nl) ---")
    for k, v in metrics["exp2_k0_spray_fold"]["nl_k0_fold"].items():
        print(f"  {k:12s}: P_late={v['p_peak_late']:6.3f}% (end={v['p_peak_end']:6.3f}%), E={v['e_wave_late']:.2e}, dom={v['dom_mode']:4s}, slp={v['slope_tail']:+.4f}")
    print("\n--- Summary Exp 3: Bare Bell, Thermal Retuning, 6-Mode Quench & Ranz-Marshall ---")
    for k, v in metrics["exp3_bare_retuning_ranz_marshall"]["nl_runs"].items():
        print(f"  {k:18s}: P_late={v['p_peak_late']:6.3f}% (end={v['p_peak_end']:6.3f}%), E={v['e_wave_late']:.2e}, dom={v['dom_mode']:4s}, slp={v['slope_tail']:+.4f}")
    print("\n--- Summary Exp 4: Coupled dt-Invariance & 4-Seed Stochastic Ensemble ---")
    print("  coupled_dt_invariance:", dt_pair_summary)
    print("  free_slip_4seed:", metrics["exp4_stochastic_ensemble"]["free_slip_4seed"])
    print("  noslip_4seed   :", metrics["exp4_stochastic_ensemble"]["noslip_4seed"])
    print("  stoc_ns_hi_s11 :", metrics["exp4_stochastic_ensemble"]["individual_runs"]["stoc_ns_hi_s11"]["p_peak_late"],
          metrics["exp4_stochastic_ensemble"]["individual_runs"]["stoc_ns_hi_s11"]["dom_mode"])

    # -----------------------------------------------------------------------
    # Figure 1: Reacting Spray-Bell Steady Structure, Automatic DC-Blocking Transfer Function & 1D/3D Spectra
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)

    ax = axes[0]
    p14 = axi_res["axi_spray_14_ns"]["prim_axi"]
    g14 = build_3d_geom(32, 14, 1, mode="bell_smooth", eta_stretch=1.6)
    xc14 = g14["xc"]
    T_core = p14[4, :, 0] / p14[0, :, 0]
    ax.plot(xc14, T_core / T_B, color="#dc2626", lw=2.2, label=r"$T_{\mathrm{core}}(x) / T_b$")
    ax.plot(xc14, p14[5, :, 0], color="#2563eb", lw=2.0, ls="--", label=r"Liquid spray $Y_\ell(x)$")
    ax.plot(xc14, p14[6, :, 0], color="#059669", lw=2.0, ls="-.", label=r"Fuel/ox vapor $Y_v(x)$")
    ax.axvline(L_A, color="#64748b", ls=":", lw=1.3, label="Nozzle entrance ($x=L_a$)")
    ax.set_xlabel("Axial coordinate $x$"); ax.set_ylabel("Dimensionless profile")
    ax.set_title("(a) Steady Reacting Smooth-Bell Base\n($\\Theta=2.4$, no-slip wall, $E_{\\mathrm{tot}}$ cons. $10^{-16}$)")
    ax.set_ylim(-0.03, 1.12); ax.legend(fontsize=8.0, loc="center right"); ax.grid(alpha=0.25)

    ax = axes[1]
    ws = np.linspace(0.0, 4.0, 400)
    tf = analytic_spray_transfer_function(ws, omega_v=0.55, omega_r=1.8, alpha_vap=1.1, alpha_rxn=3.5)
    ax.plot(ws, np.abs(tf["Hp"]), color="#1d4ed8", lw=2.2, label=r"$|H_p(i\omega)|$ (auto $H_p(0)=0$!)")
    ax.plot(ws, np.abs(tf["Hm"]), color="#ea580c", lw=2.2, ls="--", label=r"$|H_m(i\omega)|$ (feed-lag filter)")
    ax.axvline(0.20, color="#dc2626", ls=":", lw=1.2, alpha=0.7, label="Chug band ($\\omega\\approx 0.2$)")
    ax.axvline(1.73, color="#059669", ls=":", lw=1.2, alpha=0.7, label="Stratified $1T$ ($\\omega\\approx 1.73$)")
    ax.set_xlabel(r"Angular frequency $\omega$"); ax.set_ylabel("Transfer-function gain")
    ax.set_title("(b) Two-Stage Reactant-Depletion Filter\n(Natural high-pass cutoff; zero ad-hoc $\\omega_{\\mathrm{hp}}$)")
    ax.legend(fontsize=7.8, loc="center right"); ax.grid(alpha=0.25)

    ax = axes[2]
    modes_c = ["Bare SF\n1T ($E_{\\mathrm{ch}}$)", "Bare NS\n1T", "Bare NS\n1R", "Baffled\nNS 1T", "Iso 5%\nNS 1T", "Retuned\nNS 1T", "RM $\\beta_u=10$\nLin 1T"]
    keys_c = [("bare_sf_lin_1T", "alpha_ch"), ("bare_ns_lin_1T", "alpha_mode"), ("bare_ns_lin_1R", "alpha_mode"),
              ("baf_ns_lin_1T", "alpha_mode"), ("hot_iso_lin_1T", "alpha_mode"), ("hot_ret_lin_1T", "alpha_mode"), ("hot_rm_lin_1T", "alpha_mode")]
    lm = metrics["exp3_bare_retuning_ranz_marshall"]["lin_modes"]
    vals_c = [lm[k][fld] for k, fld in keys_c]
    cols_c = ["#dc2626" if v > 0 else "#1d4ed8" for v in vals_c]
    ax.bar(np.arange(len(modes_c)), vals_c, color=cols_c, width=0.62)
    ax.axhline(0.0, color="#0f172a", lw=1.0)
    ax.set_xticks(np.arange(len(modes_c))); ax.set_xticklabels(modes_c, fontsize=7.4)
    ax.set_ylabel(r"Linear growth / damping rate $\alpha$")
    ax.set_title("(c) First-Principles Spray-Bell Linear Rates\n(Bare 1T/1R unstable; +24% retuning; RM invariant)")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp019_spray_bell_anchors.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: Physical k=0 Fold (Zero kappa_nl) & Bare vs. Controlled / Ranz-Marshall 3D Runs
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)

    ax = axes[0]
    for key, lbl, col, ls in [
        ("k0_p06_A04", "$\\psi=0.06, A_0=0.04$ (static shift)", "#dc2626", "-"),
        ("k0_p12_A04", "$\\psi=0.12, A_0=0.04$", "#ea580c", "--"),
        ("k0_p12_A10", "$\\psi=0.12, A_0=0.10$ (static shift)", "#f59e0b", "-."),
        ("k0_p25_A04", "$\\psi=0.25, A_0=0.04$", "#2563eb", "-"),
        ("k0_p25_A12", "$\\psi=0.25, A_0=0.12$", "#7c3aed", "--"),
        ("k0_p35_A12", "$\\psi=0.35, A_0=0.12$", "#059669", ":"),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["e_ch"], 1e-11), color=col, ls=ls, lw=1.9, label=f"{lbl} (AC={s['ac_rms_pct']:.3f}%)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title("(a) Physical Spray-Arrhenius $k=0$ Audit\n(Zero $\\kappa_{\\mathrm{nl}}$: 0.000% AC chug across all $\\psi, A_0$)")
    ax.legend(fontsize=7.0, loc="lower left"); ax.grid(alpha=0.25)

    ax = axes[1]
    for key, lbl, col, ls in [
        ("bare_ns_nl_st1T", "Bare No-slip stand $1T$", "#7f1d1d", "-."),
        ("bare_ns_nl_1T", "Bare No-slip spin $1T$", "#dc2626", "-"),
        ("bare_sf_nl_1T", "Bare Free-slip spin $1T$", "#ea580c", "--"),
        ("ctrl_iso_ns_1T", "Iso 5% No-slip $1T$", "#7c3aed", ":"),
        ("ctrl_ret_ns_1T", "Retuned 5% No-slip $1T$ ($n_r=14$)", "#1d4ed8", "-"),
        ("ctrl_ret_ns20_1T", "Retuned 5% No-slip $1T$ ($n_r=20$)", "#059669", "--"),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["e_ch"], 1e-11), color=col, ls=ls, lw=1.9, label=f"{lbl} (AC={s['ac_rms_pct']:.2f}%)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title("(b) Bare Spray-Bell Instability vs. Quench\n(BL flame anchoring vs. retuned 5% quench)")
    ax.legend(fontsize=7.0, loc="lower left"); ax.grid(alpha=0.25)

    ax = axes[2]
    for key, lbl, col, ls in [
        ("rm10_bare_1T_A04", "Bare RM $\\beta_u=10, A_0=0.04$", "#dc2626", "-"),
        ("rm10_ctrl_sf_A06", "Ctrl Free-slip RM $\\beta_u=10, A_0=0.06$", "#ea580c", "--"),
        ("rm10_ctrl_ns_A06", "Ctrl No-slip RM $\\beta_u=10, A_0=0.06$", "#2563eb", "-"),
        ("rm20_ctrl_sf_A06", "Ctrl Free-slip RM $\\beta_u=20, A_0=0.06$", "#991b1b", ":"),
        ("rm20_ctrl_ns_A06", "Ctrl No-slip RM $\\beta_u=20, A_0=0.06$", "#059669", "-."),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["e_ch"], 1e-11), color=col, ls=ls, lw=1.9, label=f"{lbl} (AC={s['ac_rms_pct']:.3f}%)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title("(c) Priem-Heidmann Ranz-Marshall Stripping\n(Controlled bells quench AC to $\\leq 0.004\\%$)")
    ax.legend(fontsize=7.0, loc="lower left"); ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp019_k0_fold_ranz_marshall.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 3: 4-Seed Ensemble Stochastic Turbulence Audit (Free-Slip vs. No-Slip Outer Wall)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    ax = axes[0]
    for i, sd in enumerate((11, 22, 33, 44)):
        d_sf = p2_res[f"stoc_sf_s{sd}"]; d_ns = p2_res[f"stoc_ns_s{sd}"]
        ax.semilogy(d_sf["t"], np.maximum(d_sf["e_ch"], 1e-10), color="#dc2626", alpha=0.45, lw=1.4, label="Free-slip 4 seeds ($\\sigma=0.002$)" if i == 0 else None)
        ax.semilogy(d_ns["t"], np.maximum(d_ns["e_ch"], 1e-10), color="#1d4ed8", alpha=0.55, lw=1.5, label="No-slip 4 seeds ($\\sigma=0.002$)" if i == 0 else None)
    d_hi = p2_res["stoc_ns_hi_s11"]; s_hi = summarize_nl(d_hi)
    ax.semilogy(d_hi["t"], np.maximum(d_hi["e_ch"], 1e-10), color="#059669", lw=2.0, ls="--", label=f"No-slip RM $\\beta_u=10, \\sigma=0.004$ ({s_hi['p_peak_late']:.2f}%)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title(f"(a) 4-Seed Spray-Bell Stochastic Ensemble\n(Coupled Brownian $dt$-inv. ratio = {dt_pair_summary['mean_e_ratio']:.4f})")
    ax.legend(fontsize=8.0, loc="lower right"); ax.grid(alpha=0.25)

    ax = axes[1]
    sf_st = metrics["exp4_stochastic_ensemble"]["free_slip_4seed"]
    ns_st = metrics["exp4_stochastic_ensemble"]["noslip_4seed"]
    cats = ["$PE_{k=0}$ (%)", "$PE_{1T1L}$ (%)", "$PE_{1T}$ (%)"]
    xc_b = np.arange(len(cats)); wb = 0.34
    sf_m = [sf_st["k0_pct_mean"], sf_st["1t1l_pct_mean"], sf_st["1t_pct_mean"]]
    sf_e = [sf_st["k0_pct_std"],  sf_st["1t1l_pct_std"],  sf_st["1t_pct_std"]]
    ns_m = [ns_st["k0_pct_mean"], ns_st["1t1l_pct_mean"], ns_st["1t_pct_mean"]]
    ns_e = [ns_st["k0_pct_std"],  ns_st["1t1l_pct_std"],  ns_st["1t_pct_std"]]
    ax.bar(xc_b - wb / 2, sf_m, yerr=sf_e, capsize=4, width=wb, color="#dc2626", alpha=0.85, label=f"Free-slip ($\\langle P \\rangle={sf_st['p_peak_mean']:.2f}\\%$, AC={sf_st['ac_rms_mean']:.2f}%)")
    ax.bar(xc_b + wb / 2, ns_m, yerr=ns_e, capsize=4, width=wb, color="#1d4ed8", alpha=0.85, label=f"No-slip ($\\langle P \\rangle={ns_st['p_peak_mean']:.2f}\\%$, AC={ns_st['ac_rms_mean']:.2f}%)")
    ax.set_xticks(xc_b); ax.set_xticklabels(cats, fontsize=9.0); ax.set_ylim(0.0, 32.0)
    ax.set_ylabel("Share of chamber potential energy (%)")
    ax.set_title("(b) 4-Seed Modal Energy Shares ($\\psi=0.25, \\sigma=0.002$)\n(No $k=0$ flip: $1T$ dominates 4/4 seeds on both walls!)")
    ax.legend(fontsize=8.0, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp019_stochastic_4seed_spray.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Done in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
