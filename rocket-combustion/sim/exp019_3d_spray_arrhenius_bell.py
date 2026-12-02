"""
Entry 019 (Hardened — Peer Review #16): Conserved 3-Species, 2-Step Finite-Rate Gas-Phase
Kinetics (L -> V -> P) in the 3D Transonic Bell — Axial Flame-Resolution Audit, Complete-
Burnout DC-Blocking, Fast vs. Slow Vaporization k=0 Scope, Retuning & Stochastic Audit
=============================================================================================

Replaces the phenomenological cubic Crocco flame (n_p=0.34, omega_hp=0.50, kappa_nl=4.5,
Erlang-4 delay) of Entries 000-018 with a mass- and total-energy-conserving 7-equation
single-fluid 3-species, 2-step finite-rate gas-phase kinetics solver (endothermic pyrolysis/
vaporization proxy L -> V with latent heat L_v, followed by exothermic bimolecular Arrhenius
reaction V -> P with heat release Q_c) coupled directly into our hardened Entry 018 stretched-
grid 3D cylindrical compressible Navier-Stokes smooth transonic bell.

Explicit Modeling Scope & 8 Kinetic Closure Constants (Peer Review #16 M1):
  Single-fluid ideal-gas equation of state p = (gamma - 1)(E - 0.5 rho |u|^2), T = p / rho,
  where the unvaporized propellant species rho_l = rho Y_l contributes to ideal-gas partial
  pressure (no liquid volume fraction, droplet slip, drag, or size distribution; true dilute
  two-phase EOS p = rho(1 - Y_l) R T + Euler-Euler slip is deferred to Entry 020).
  Eight tuned kinetic constants replace the 3 Crocco parameters:
    1) k_v = 0.55       (step-1 L->V rate constant; also varied to 0.25 and 0.15)
    2) alpha_p = 1.0    (step-1 pressure exponent)
    3) alpha_T = 0.5    (step-1 temperature exponent)
    4) A_rxn = 26.0     (step-2 Arrhenius pre-exponential)
    5) n_rxn = 2.2      (step-2 pressure order)
    6) theta_a = 6.5    (dimensionless activation energy E_a / (R T_b); also tested at 9.0)
    7) beta_u = 0..20   (azimuthal cross-flow stripping coefficient)
    8) eps_u = 0.02     (C-inf regularization at w = 0)
  (Plus Theta = T_b / T_in = 2.4 and L_v = 0.05.)

Governing Equations:
  d(rho)/dt       + div(rho u)         = 0
  d(rho u)/dt     + div(rho u u + p I) = div(tau)
  d(E)/dt         + div((E+p) u)       = div(tau.u - q) + Q_c * w_rxn - L_v * w_vap
  d(rho_l)/dt     + div(rho_l u)       = -w_vap
  d(rho_v)/dt     + div(rho_v u)       = div((mu/Sc) rho grad Y_v) + w_vap - w_rxn

where (matching code exactly, Peer Review #16 m1):
  w_vap = k_v * rho_l * (p/P_bar)^alpha_p * (T/T_b)^alpha_T * Sh_eff(w)
  w_rxn = A_rxn * rho_v * (p/P_bar)^n_rxn * exp(-theta_a * (T_b/T - 1))
  Sh_eff(w) = 1 + beta_u * (sqrt(w^2 + eps_u^2) - eps_u)   (azimuthal cross-flow stripping)

Exact Total-Energy Conservation Theorem:
  E_total = E + Q_c * rho_v + (Q_c - L_v) * rho_l has IDENTICALLY ZERO chemical source,
  conserving both total mass and E_total to ~1e-16 in closed/periodic reacting curved bells
  and matching open-domain boundary flux budgets to machine precision.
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

try:
    from c_spray_3d_wrapper import SprayCKernel, load_c_spray_lib
except ImportError:
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from c_spray_3d_wrapper import SprayCKernel, load_c_spray_lib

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

# Baseline conserved 3-species, 2-step finite-rate gas-phase kinetics (L -> V -> P)
SPRAY_DEF = dict(
    Theta=2.4,      # T_b / T_in = 2.4 -> T_in = 0.3333, c_in = 0.6455, rho_in = 2.4
    kv=0.55,        # Step-1 L->V rate constant
    Arxn=26.0,      # Step-2 Arrhenius pre-exponential
    theta_a=6.5,    # Dimensionless activation energy E_a / (R T_b)
    n_rxn=2.2,      # Step-2 pressure-reaction order
    alpha_p=1.0,    # Step-1 pressure exponent
    alpha_T=0.5,    # Step-1 temperature exponent
    L_vap=0.05,     # Step-1 endothermic latent heat proxy
    beta_u=0.0,     # Azimuthal cross-flow stripping coefficient
    eps_u=0.02,     # Smooth C-inf regularization at w = 0
)

WH_ISO = dict(w1T=1.7175, w2T=3.376, w1L=2.09, w1R=S02)
WH_RET = dict(w1T=1.69, w2T=3.15, w1L=1.80, w1R=3.57)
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
    """Entropy-jump-safe isentropic cold-propellant inlet (p_g = p_i, T_in0 = T_b/Theta, Y_l=1, Y_v=0)."""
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
    """Evaluate conserved 2-step finite-rate gas-phase kinetics (L -> V -> P).
    Azimuthal cross-flow stripping uses w_s only: Sh_eff(w) = 1 + beta_u*(sqrt(w^2+eps_u^2)-eps_u)
    (strictly 1 on axisymmetric steady bases where w_b == 0, with O(w^2/eps_u) linear behavior)."""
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
# 2. Analytical Transfer Function & Converged 1D HLLC PTC-Newton Anchor
# ---------------------------------------------------------------------------

def analytic_spray_transfer_function(omega: np.ndarray, omega_v: float, omega_r: float,
                                     alpha_vap: float, alpha_rxn: float) -> dict:
    """Exact lumped two-stage reactant-depletion linear transfer function (assuming complete
    in-chamber burnout so steady total heat release is strictly fixed by inlet mass flow):
      H_p(iw) = [iw/(iw+w_r)] * a_rxn + [w_r/(iw+w_r)] * [iw/(iw+w_v)] * a_vap  -> H_p(0) === 0
      H_m(iw) = (w_r * w_v) / ((iw + w_r) * (iw + w_v))                         -> H_m(0) === 1
    """
    s = 1j * omega
    Hp = (s / (s + omega_r)) * alpha_rxn + (omega_r / (s + omega_r)) * (s / (s + omega_v)) * alpha_vap
    Hm = (omega_r * omega_v) / ((s + omega_r) * (s + omega_v))
    return {"Hp": Hp, "Hm": Hm, "Hp_dc": complex(Hp[0]) if omega[0] == 0.0 else 0j, "Hm_dc": complex(Hm[0]) if omega[0] == 0.0 else 1.0 + 0j}


def exact_1d_hllc_continuation(
    spray: dict, nx_list: tuple[int, ...] = (32, 48, 64, 96, 128, 192),
    psi: float = 0.25, Re: float = 500.0, M_c: float = 0.12,
    use_feed: bool = True, s_mn: float = 0.0,
) -> dict[int, dict]:
    """Grid-continuation Pseudo-Transient-Continuation (PTC) Newton solver for the 1D/quasi-3D
    7-equation HLLC reacting duct (matching the 3D HLLC flux!), proving grid convergence up to
    nx = 192 (rhs ~ 1e-13) and computing exact complex-step Jacobian eigenvalues."""
    mu = 1.0 / Re; k_th = GAMMA * mu / ((GAMMA - 1.0) * PR); D_v = mu / SC
    T_in, Q_c, L_vap = spray_energy_params(spray)
    kv = float(spray["kv"]); Arxn = float(spray["Arxn"]); theta_a = float(spray["theta_a"])
    n_rxn = float(spray["n_rxn"]); ap = float(spray["alpha_p"]); aT = float(spray["alpha_T"])
    rho_in0 = P_BAR / T_in; a_exp = 2.0 / (GAMMA - 1.0); mdot0 = M_c
    prev_xs, prev_U = None, None
    results = {}

    for nx in nx_list:
        dx = L_A / nx; xs = (np.arange(nx) + 0.5) * dx

        def from_U(U):
            rho = U[0]; u = U[1] / rho
            p = (GAMMA - 1.0) * (U[2] - 0.5 * rho * u * u)
            return rho, u, p, p / rho, U[3], U[4]

        def flux_1d(rho, u, p, rl, rv):
            E = p / (GAMMA - 1.0) + 0.5 * rho * u * u
            return np.array([rho * u, rho * u * u + p, (E + p) * u, rl * u, rv * u])

        def hllc_1d(rL, uL, pL, rlL, rvL, rR, uR, pR, rlR, rvR):
            cL = np.sqrt(GAMMA * pL / rL); cR = np.sqrt(GAMMA * pR / rR)
            EL = pL / (GAMMA - 1.0) + 0.5 * rL * uL * uL
            ER = pR / (GAMMA - 1.0) + 0.5 * rR * uR * uR
            sL = np.where((uL - cL).real <= (uR - cR).real, uL - cL, uR - cR)
            sR = np.where((uL + cL).real >= (uR + cR).real, uL + cL, uR + cR)
            den = rL * (sL - uL) - rR * (sR - uR)
            sS = (pR - pL + rL * uL * (sL - uL) - rR * uR * (sR - uR)) / den
            FL = flux_1d(rL, uL, pL, rlL, rvL)[:3]; FR = flux_1d(rR, uR, pR, rlR, rvR)[:3]
            fL = rL * (sL - uL) / (sL - sS); fR = rR * (sR - uR) / (sR - sS)
            UsL = np.array([fL, fL * sS, fL * (EL / rL + (sS - uL) * (sS + pL / (rL * (sL - uL))))])
            UsR = np.array([fR, fR * sS, fR * (ER / rR + (sS - uR) * (sS + pR / (rR * (sR - uR))))])
            FsL = FL + sL * (UsL - np.array([rL, rL * uL, EL]))
            FsR = FR + sR * (UsR - np.array([rR, rR * uR, ER]))
            F3 = np.where(sL.real >= 0.0, FL, np.where(sS.real >= 0.0, FsL, np.where(sR.real >= 0.0, FsR, FR)))
            fm = F3[0]
            Frl = np.where(fm.real >= 0.0, fm * (rlL / rL), fm * (rlR / rR))
            Frv = np.where(fm.real >= 0.0, fm * (rvL / rL), fm * (rvR / rR))
            return np.vstack([F3, Frl[None], Frv[None]])

        def rhs_vec(state, uf=False, p_in_b=P_BAR, sm=0.0, pb_arr=None):
            U = state[:5 * nx].reshape(5, nx); idx = 5 * nx
            m_inj = state[idx] if uf else mdot0
            if uf:
                idx += 1
            w_perp = state[idx:idx + nx] if sm > 0.0 else None
            rho, u, p, T, rl, rv = from_U(U)
            p_in = p[0]; rho_in = rho_in0 * ((p_in / P_BAR) ** (1.0 / GAMMA)); u_in = m_inj / rho_in
            rl_in = rho_in; rv_in = 0.0 * rho_in
            c_end = np.sqrt(GAMMA * p[-1] / rho[-1]); Jp = u[-1] + a_exp * c_end
            c_out = Jp / (M_c + a_exp); u_out = M_c * c_out; rat = c_out / c_end
            rho_out = rho[-1] * (rat ** a_exp); p_out = p[-1] * (rat ** (GAMMA * a_exp))
            rl_out = rl[-1] * (rho_out / rho[-1]); rv_out = rv[-1] * (rho_out / rho[-1])
            r_ext = np.concatenate([[rho_in], rho, [rho_out]]); u_ext = np.concatenate([[u_in], u, [u_out]])
            p_ext = np.concatenate([[p_in], p, [p_out]]); rl_ext = np.concatenate([[rl_in], rl, [rl_out]])
            rv_ext = np.concatenate([[rv_in], rv, [rv_out]])

            def va_recon(q):
                qe = np.concatenate([[q[0]], q, [q[-1]]])
                dl = qe[1:-1] - qe[:-2]; dr = qe[2:] - qe[1:-1]
                s_va = np.where((dl.real * dr.real) > 0.0, (dl * dr * (dl + dr)) / (dl * dl + dr * dr + 1e-12), 0.0)
                return q[:-1] + 0.5 * s_va[:-1], q[1:] - 0.5 * s_va[1:]

            rL, rR = va_recon(r_ext); uL, uR = va_recon(u_ext); pL, pR = va_recon(p_ext)
            rlL, rlR = va_recon(rl_ext); rvL, rvR = va_recon(rv_ext)
            F = hllc_1d(rL, uL, pL, rlL, rvL, rR, uR, pR, rlR, rvR)
            F[:, 0] = flux_1d(rho_in, u_in, p_in, rl_in, rv_in)
            F[:, -1] = flux_1d(rho_out, u_out, p_out, rl_out, rv_out)
            res = -(F[:, 1:] - F[:, :-1]) / dx
            du_f = np.zeros(nx + 1, dtype=U.dtype); du_f[1:-1] = (u[1:] - u[:-1]) / dx
            dT_f = np.zeros(nx + 1, dtype=U.dtype); dT_f[1:-1] = (T[1:] - T[:-1]) / dx
            Yv = rv / rho; dYv_f = np.zeros(nx + 1, dtype=U.dtype); dYv_f[1:-1] = (Yv[1:] - Yv[:-1]) / dx
            uf_v = np.zeros(nx + 1, dtype=U.dtype); uf_v[1:-1] = 0.5 * (u[:-1] + u[1:])
            rf_v = np.zeros(nx + 1, dtype=U.dtype); rf_v[1:-1] = 0.5 * (rho[:-1] + rho[1:])
            txx = (4.0 / 3.0) * mu * du_f; qx = -k_th * dT_f; jv = -D_v * rf_v * dYv_f
            res[1] += (txx[1:] - txx[:-1]) / dx
            res[2] += ((uf_v * txx - qx)[1:] - (uf_v * txx - qx)[:-1]) / dx
            res[4] -= (jv[1:] - jv[:-1]) / dx
            dw_perp = None
            if sm > 0.0:
                res[0] -= sm * rho * w_perp; res[1] -= sm * rho * u * w_perp
                res[2] -= sm * (U[2] + p) * w_perp; res[3] -= sm * rl * w_perp; res[4] -= sm * rv * w_perp
                w_ext = np.concatenate([[0.0], w_perp, [w_perp[-1]]])
                dw_dx = (w_perp - w_ext[:-2]) / dx
                d2w_dx2 = (w_ext[2:] - 2.0 * w_ext[1:-1] + w_ext[:-2]) / (dx * dx)
                dw_perp = -u * dw_dx + (sm / rho) * (p - pb_arr) + (mu / rho) * (d2w_dx2 - (4.0 / 3.0) * (sm ** 2) * w_perp)
            w_vap = kv * rl * ((p / P_BAR) ** ap) * ((T / T_B) ** aT)
            w_rxn = Arxn * rv * ((p / P_BAR) ** n_rxn) * np.exp(-theta_a * (T_B / T - 1.0))
            res[2] += Q_c * w_rxn - L_vap * w_vap; res[3] -= w_vap; res[4] += w_vap - w_rxn
            o = [res.ravel()]
            if uf:
                o.append(np.array([(-(m_inj - mdot0) - (mdot0 / (2.0 * psi)) * ((p_in - p_in_b) / P_BAR)) / TAU_INJ_DEF]))
            if sm > 0.0:
                o.append(dw_perp)
            return np.concatenate(o)

        if prev_U is None:
            s0 = 0.5 * (1.0 + np.tanh((xs - 0.90) / 0.10))
            T0 = T_in + (T_B - T_in) * s0; r0 = P_BAR / T0; u0 = mdot0 / r0
            uv = np.array([r0, r0 * u0, P_BAR / (GAMMA - 1.0) + 0.5 * r0 * u0 * u0, r0 * (1.0 - s0) * 0.7, r0 * (1.0 - s0) * 0.3]).ravel()
        else:
            uv = np.array([np.interp(xs, prev_xs, prev_U[k]) for k in range(5)]).ravel()

        eps_cs = 1e-20; dt_ptc = 0.2
        for _ in range(90):
            fv = rhs_vec(uv); nrm = float(np.max(np.abs(fv)))
            if nrm < 1e-12:
                break
            Jb = np.zeros((5 * nx, 5 * nx))
            for j in range(5 * nx):
                uc = uv.astype(np.complex128); uc[j] += 1j * eps_cs
                Jb[:, j] = rhs_vec(uc).imag / eps_cs
            du = solve(np.eye(5 * nx) / dt_ptc - Jb, fv)
            alpha = 1.0
            for _ in range(12):
                cand = uv + alpha * du
                rc, _, pc, _, _, _ = from_U(cand.reshape(5, nx))
                if np.all(rc > 0.05) and np.all(pc > 0.05):
                    uv = cand; break
                alpha *= 0.5
            fn = float(np.max(np.abs(rhs_vec(uv))))
            dt_ptc = min(dt_ptc * (3.0 if (alpha == 1.0 and fn < nrm) else 0.5), 1e12)

        U_b = uv.reshape(5, nx); prev_xs, prev_U = xs, U_b.copy()
        rb, ub, pb, Tb, rlb, rvb = from_U(U_b); p_in_b = float(pb[0])
        rmax = float(np.max(np.abs(rhs_vec(uv))))
        w_rxn_b = Arxn * rvb * ((pb / P_BAR) ** n_rxn) * np.exp(-theta_a * (T_B / Tb - 1.0))
        x_f = float(np.sum(xs * w_rxn_b) / max(np.sum(w_rxn_b), 1e-12))
        w_sort = np.sort(w_rxn_b)[::-1]
        n90 = int(np.searchsorted(np.cumsum(w_sort) / max(np.sum(w_sort), 1e-12), 0.90)) + 1

        st = np.concatenate([uv, [mdot0] if use_feed else [], np.zeros(nx) if s_mn > 0.0 else []])
        J = np.zeros((len(st), len(st)))
        for j in range(len(st)):
            sc = st.astype(np.complex128); sc[j] += 1j * eps_cs
            J[:, j] = rhs_vec(sc, uf=use_feed, p_in_b=p_in_b, sm=s_mn, pb_arr=pb).imag / eps_cs
        vals = eig(J, right=False); vals_p = vals[vals.imag >= -1e-9]
        reals = vals_p[np.abs(vals_p.imag) < 1e-5]
        chugs = sorted([v for v in vals_p if 0.04 <= v.imag <= 0.7], key=lambda v: -v.real)
        acs = sorted([v for v in vals_p if 1.0 <= v.imag <= 2.4], key=lambda v: -v.real)
        results[nx] = {
            "nx": nx, "rhs_max": rmax, "x_f": x_f, "n90": n90,
            "Yl_end": float(rlb[-1] / rb[-1]), "Yv_end": float(rvb[-1] / rb[-1]),
            "T_end": float(Tb[-1]), "max_real_dc": float(np.max(reals.real)) if len(reals) else -999.0,
            "chug_alpha": float(chugs[0].real) if chugs else None,
            "chug_omega": float(chugs[0].imag) if chugs else None,
            "ac_alpha": float(acs[0].real) if acs else None,
            "ac_omega": float(acs[0].imag) if acs else None,
        }
    return results


# ---------------------------------------------------------------------------
# 3. Axisymmetric Steady Reacting Smooth-Bell Relaxer (Adaptive CFL -> tol=1e-9)
# ---------------------------------------------------------------------------

def relax_axi_spray_bell_base(
    nx: int, nr: int, spray: dict, M_c: float = 0.12, L_n: float = 0.60, L_d: float = 0.45,
    Re: float = 500.0, x_stretch: float = 0.0, eta_stretch: float = 1.6,
    outer_wall_noslip: bool = True, max_iter: int = 240000, tol: float = 1e-9,
    init_prim: np.ndarray | None = None, init_x_stretch: float = 0.0,
) -> dict:
    g = build_3d_geom(nx, nr, 1, M_c=M_c, L_n=L_n, L_d=L_d, mode="bell_smooth", x_stretch=x_stretch, eta_stretch=eta_stretch)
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
    if init_prim is not None and init_prim.shape[2] == nr:
        g0 = build_3d_geom(init_prim.shape[1], nr, 1, M_c=M_c, L_n=L_n, L_d=L_d, mode="bell_smooth", x_stretch=init_x_stretch, eta_stretch=eta_stretch)
        P_init = np.zeros((7, nx, nr))
        for k in range(7):
            for j in range(nr):
                P_init[k, :, j] = np.interp(xc, g0["xc"], init_prim[k, :, j])
        r, u, v, _, pr, yl, yv = P_init
    else:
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
    sp0 = {**spray, "beta_u": 0.0}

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

        w_vap, w_rxn = eval_spray_sources(r_s, pr_s, T_s, yl_s, yv_s, v_s, np.zeros_like(v_s), sp0)
        res[4] += V * (Q_c * w_rxn - L_vap * w_vap)
        res[5] -= V * w_vap
        res[6] += V * (w_vap - w_rxn)
        return res

    dr_eff = deta_c[None, :] * Rm[:, None]; last_rhs = 1.0
    cfl_adv, cfl_diff, cfl_ch = 0.24, 0.36, 0.25
    best_rhs = 1e9; stall_cnt = 0
    for it in range(1, max_iter + 1):
        r_s = np.maximum(Q[0] / V, 1e-10); u_s = Q[1] / (V * r_s); v_s = Q[2] / (V * r_s)
        pr_s = np.maximum((GAMMA - 1.0) * (Q[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s)), 1e-10)
        T_s = pr_s / r_s; c_s = np.sqrt(GAMMA * T_s); yv_s = np.clip(Q[6] / (V * r_s), 0.0, 1.0)
        inv_dt = ((np.abs(u_s) + c_s) / dx_c[:, None] + (np.abs(v_s) + c_s) / dr_eff) / cfl_adv
        nu_eff = max(4.0 / 3.0, GAMMA / PR) * mu / r_s
        inv_dt = inv_dt + nu_eff * (1.0 / (dx_c[:, None] ** 2) + 1.0 / (dr_eff ** 2)) / cfl_diff
        k_ch = kv + Arxn * ((pr_s / P_BAR) ** n_rxn) * np.exp(np.clip(-theta_a * (T_B / np.maximum(T_s, 0.05) - 1.0), -40.0, 12.0)) * (
            1.0 + theta_a * (T_B / np.maximum(T_s, 0.05)) * (Q_c * (GAMMA - 1.0) / np.maximum(T_s, 0.05)) * yv_s
        )
        dt_loc = 1.0 / (inv_dt + k_ch / cfl_ch)
        k1 = rhs_axi(Q); Q1 = Q + dt_loc * k1; k2 = rhs_axi(Q1); Q = 0.5 * (Q + Q1 + dt_loc * k2)
        if it % 500 == 0:
            last_rhs = float(np.max(np.abs(k1 / V)))
            if last_rhs < tol:
                break
            if last_rhs < 0.96 * best_rhs:
                best_rhs = last_rhs; stall_cnt = 0
            else:
                stall_cnt += 1
            # Adaptive CFL polish to damp stiff-front van Leer chatter (Peer Review #16 Checklist #1)
            if stall_cnt >= 16 and cfl_adv > 0.13 and last_rhs < 0.02:
                cfl_adv, cfl_diff, cfl_ch = 0.12, 0.20, 0.20; stall_cnt = 0; best_rhs = last_rhs
            elif stall_cnt >= 24 and cfl_adv > 0.09 and last_rhs < 5e-5:
                cfl_adv, cfl_diff, cfl_ch = 0.08, 0.14, 0.16; stall_cnt = 0; best_rhs = last_rhs

    r_s = Q[0] / V; u_s = Q[1] / (V * r_s); v_s = Q[2] / (V * r_s)
    pr_s = (GAMMA - 1.0) * (Q[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s))
    T_s = pr_s / r_s; c_s = np.sqrt(GAMMA * T_s); M2d = np.sqrt(u_s * u_s + v_s * v_s) / c_s
    yl_s = Q[5] / (V * r_s); yv_s = Q[6] / (V * r_s)
    it_t = int(np.argmin(np.abs(xc - x_t))); i_ch = int(np.argmin(np.abs(xc - L_A)))
    ix_mid = int(np.argmin(np.abs(xc - 0.75)))
    u_core = float(u_s[ix_mid, 0]); dr_prof = g["deta_c"] * Rm[ix_mid]
    delta_star_mid = float(np.sum((1.0 - np.clip(u_s[ix_mid] / max(u_core, 1e-8), 0.0, 2.0)) * dr_prof))
    wv_b, wr_b = eval_spray_sources(r_s, pr_s, T_s, yl_s, yv_s, v_s, np.zeros_like(v_s), sp0)
    ch_m = xc <= L_A
    q_x = np.sum(wr_b[ch_m] * V[ch_m], axis=1)
    q_x_norm = q_x / max(float(np.sum(q_x)), 1e-12)
    q_sort = np.sort(q_x_norm)[::-1]
    n90_ax = int(np.searchsorted(np.cumsum(q_sort), 0.90)) + 1
    x_f = float(np.sum(xc[ch_m] * q_x_norm))
    x_f_core = float(np.sum(xc[ch_m] * wr_b[ch_m, 0] * dx_c[ch_m]) / max(float(np.sum(wr_b[ch_m, 0] * dx_c[ch_m])), 1e-12))
    x_f_wall = float(np.sum(xc[ch_m] * wr_b[ch_m, -1] * dx_c[ch_m]) / max(float(np.sum(wr_b[ch_m, -1] * dx_c[ch_m])), 1e-12))
    # Base-derived transfer-function rates & geometric forcing projection (m2, M7)
    om_v_base = float(np.sum(wv_b[ch_m] * V[ch_m]) / max(float(np.sum((r_s * yl_s)[ch_m] * V[ch_m])), 1e-12))
    om_r_base = float(np.sum(wr_b[ch_m] * V[ch_m]) / max(float(np.sum((r_s * yv_s)[ch_m] * V[ch_m])), 1e-12))
    T_eff_rxn = float(np.sum(T_s[ch_m] * wr_b[ch_m] * V[ch_m]) / max(float(np.sum(wr_b[ch_m] * V[ch_m])), 1e-12))
    gm_g = (GAMMA - 1.0) / GAMMA
    alpha_vap_lin = float(spray["alpha_p"]) + float(spray["alpha_T"]) * gm_g
    alpha_rxn_lin = float(spray["n_rxn"]) + float(spray["theta_a"]) * (T_B / max(T_eff_rxn, 1e-6)) * gm_g
    wf_x = np.mean(wr_b, axis=1); wf_x = np.where(ch_m, np.maximum(wf_x, 0.0), 0.0)
    wf_x /= max(float(np.sum(wf_x * dx_c)), 1e-12)
    phi_0 = np.ones(int(np.sum(ch_m))); phi_0 /= np.sqrt(float(np.sum(phi_0 ** 2 * dx_c[ch_m])) / L_A)
    phi_1 = np.cos(np.pi * xc[ch_m] / L_A); phi_1 /= np.sqrt(float(np.sum(phi_1 ** 2 * dx_c[ch_m])) / L_A)
    wf_i0 = float(np.sum(wf_x[ch_m] * phi_0 * dx_c[ch_m]))
    wf_i1 = float(np.sum(wf_x[ch_m] * phi_1 * dx_c[ch_m]))
    return {
        "prim_axi": np.stack([r_s, u_s, v_s, np.zeros_like(r_s), pr_s, yl_s, yv_s], axis=0),
        "rhs_max": last_rhs, "iters": it, "x_f": x_f, "x_f_core": x_f_core, "x_f_wall": x_f_wall,
        "n90_ax": n90_ax, "max_cell_q_frac": float(q_sort[0]),
        "T_in_cell": float(T_s[0, 0]), "T_ch_core": float(T_s[i_ch, 0]),
        "Yl_ch_core": float(yl_s[i_ch, 0]), "Yv_ch_core": float(yv_s[i_ch, 0]),
        "M_throat_center": float(M2d[it_t, 0]), "M_throat_wall_cell": float(M2d[it_t, -1]),
        "M_exit_center": float(M2d[-1, 0]), "M_exit_wall_cell": float(M2d[-1, -1]),
        "delta_star_mid": delta_star_mid,
        "om_v_base": om_v_base, "om_r_base": om_r_base, "T_eff_rxn": T_eff_rxn,
        "alpha_vap_lin": alpha_vap_lin, "alpha_rxn_lin": alpha_rxn_lin,
        "wf_proj_i0": wf_i0, "wf_proj_i1": wf_i1, "wf_proj_power_ratio": float((wf_i1 / max(abs(wf_i0), 1e-12)) ** 2),
    }


def enrich_axi_meta(d: dict, nx: int, nr: int, x_stretch: float = 0.0, spray: dict | None = None) -> dict:
    """Compute new flame-resolution & base-derived diagnostics on legacy cached axisymmetric pickles."""
    if "n90_ax" in d and "wf_proj_power_ratio" in d:
        return d
    sp = {**SPRAY_DEF, **(spray or {}), "beta_u": 0.0}
    g = build_3d_geom(nx, nr, 1, mode="bell_smooth", x_stretch=x_stretch, eta_stretch=1.6)
    V = g["V"][:, :, 0]; xc = g["xc"]; dx_c = g["dx_c"]; ch_m = xc <= L_A
    P = d["prim_axi"]; r_s, _, v_s, _, pr_s, yl_s, yv_s = P; T_s = pr_s / r_s
    wv_b, wr_b = eval_spray_sources(r_s, pr_s, T_s, yl_s, yv_s, v_s, np.zeros_like(v_s), sp)
    q_x = np.sum(wr_b[ch_m] * V[ch_m], axis=1); q_x_norm = q_x / max(float(np.sum(q_x)), 1e-12)
    q_sort = np.sort(q_x_norm)[::-1]
    n90_ax = int(np.searchsorted(np.cumsum(q_sort), 0.90)) + 1
    x_f_core = float(np.sum(xc[ch_m] * wr_b[ch_m, 0] * dx_c[ch_m]) / max(float(np.sum(wr_b[ch_m, 0] * dx_c[ch_m])), 1e-12))
    x_f_wall = float(np.sum(xc[ch_m] * wr_b[ch_m, -1] * dx_c[ch_m]) / max(float(np.sum(wr_b[ch_m, -1] * dx_c[ch_m])), 1e-12))
    om_v_base = float(np.sum(wv_b[ch_m] * V[ch_m]) / max(float(np.sum((r_s * yl_s)[ch_m] * V[ch_m])), 1e-12))
    om_r_base = float(np.sum(wr_b[ch_m] * V[ch_m]) / max(float(np.sum((r_s * yv_s)[ch_m] * V[ch_m])), 1e-12))
    T_eff_rxn = float(np.sum(T_s[ch_m] * wr_b[ch_m] * V[ch_m]) / max(float(np.sum(wr_b[ch_m] * V[ch_m])), 1e-12))
    gm_g = (GAMMA - 1.0) / GAMMA
    wf_x = np.mean(wr_b, axis=1); wf_x = np.where(ch_m, np.maximum(wf_x, 0.0), 0.0)
    wf_x /= max(float(np.sum(wf_x * dx_c)), 1e-12)
    phi_0 = np.ones(int(np.sum(ch_m))); phi_0 /= np.sqrt(float(np.sum(phi_0 ** 2 * dx_c[ch_m])) / L_A)
    phi_1 = np.cos(np.pi * xc[ch_m] / L_A); phi_1 /= np.sqrt(float(np.sum(phi_1 ** 2 * dx_c[ch_m])) / L_A)
    wf_i0 = float(np.sum(wf_x[ch_m] * phi_0 * dx_c[ch_m])); wf_i1 = float(np.sum(wf_x[ch_m] * phi_1 * dx_c[ch_m]))
    return {
        **d, "x_f_core": x_f_core, "x_f_wall": x_f_wall, "n90_ax": n90_ax, "max_cell_q_frac": float(q_sort[0]),
        "om_v_base": om_v_base, "om_r_base": om_r_base, "T_eff_rxn": T_eff_rxn,
        "alpha_vap_lin": float(sp["alpha_p"]) + float(sp["alpha_T"]) * gm_g,
        "alpha_rxn_lin": float(sp["n_rxn"]) + float(sp["theta_a"]) * (T_B / max(T_eff_rxn, 1e-6)) * gm_g,
        "wf_proj_i0": wf_i0, "wf_proj_i1": wf_i1, "wf_proj_power_ratio": float((wf_i1 / max(abs(wf_i0), 1e-12)) ** 2),
    }


# ---------------------------------------------------------------------------
# 4. Full 3D Cylindrical 7-Equation 3-Species Finite-Rate NS Solver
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
    track_open_budget: bool = False,
) -> dict:
    """7-equation conservative stretched-grid 3D cylindrical NS + 3-species 2-step kinetics solver."""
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
    # Extended modal basis (Peer Review #16 M5: adds 2L, 3L, 1T2L, 1R1L alongside 1T, 2T, 3T, 1T1L, 1R, 1L, k0)
    phi_1T = norm_phi(jv(1, S11 * E_ch)); phi_2T = norm_phi(jv(2, S21 * E_ch)); phi_3T = norm_phi(jv(3, S31 * E_ch))
    phi_1R = norm_phi(jv(0, S02 * E_ch))
    phi_1L = norm_phi(np.cos(np.pi * X_ch / L_A)) if nx > 1 else np.ones_like(X_ch)
    phi_2L = norm_phi(np.cos(2.0 * np.pi * X_ch / L_A)) if nx > 2 else phi_1L
    phi_3L = norm_phi(np.cos(3.0 * np.pi * X_ch / L_A)) if nx > 3 else phi_1L
    phi_1T1L = norm_phi(jv(1, S11 * E_ch) * np.cos(np.pi * X_ch / L_A)) if nx > 1 else phi_1T
    phi_1T2L = norm_phi(jv(1, S11 * E_ch) * np.cos(2.0 * np.pi * X_ch / L_A)) if nx > 2 else phi_1T
    phi_1R1L = norm_phi(jv(0, S02 * E_ch) * np.cos(np.pi * X_ch / L_A)) if nx > 1 else phi_1R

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
        m_tot = float(np.sum(Qs[0]))
        L_tot = float(np.sum(Qs[3]))
        E_tot = float(np.sum(Qs[4] + Q_c * Qs[6] + (Q_c - L_vap) * Qs[5]))
        return np.array([m_tot, L_tot, E_tot])

    init_inv = total_conserved_invariants(Q); max_cons = np.zeros(3)
    cum_open_flux = np.zeros(2)  # [net mass flux in-out, net E_total flux in-out]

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

        VFx_e_in_out = 0.0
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
            VFx_e_in_out = float(np.sum(VFx_e[-1] - VFx_e[0]))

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

        b_flux = None
        if track_open_budget:
            fm_net = float(np.sum(FxQ[0, 0] - FxQ[0, -1]))
            fE_in = FxQ[4, 0] + Q_c * FxQ[6, 0] + (Q_c - L_vap) * FxQ[5, 0]
            fE_out = FxQ[4, -1] + Q_c * FxQ[6, -1] + (Q_c - L_vap) * FxQ[5, -1]
            fE_net = float(np.sum(fE_in - fE_out)) + VFx_e_in_out
            b_flux = np.array([fm_net, fE_net])
        return res, dcav, dm_inj, b_flux

    c_lib = load_c_spray_lib()
    c_kern = None
    if c_lib is not None:
        c_kern = SprayCKernel(
            c_lib, nx, nr, nth, mode, init_type, outer_wall_noslip, has_baffles, baffle_noslip,
            has_feed, f_nl, f_check_valve, cavs, has_noise, track_open_budget,
            M_c, mu, k_th, D_v, sp, Q_c, L_vap, f_psi, f_tau_inj, p_face_base, A_in_tot,
            cfl, noise_sigma, noise_t_off, g, dn_wall, p_in_base,
            baffle_th_face, baffle_slope_zero, wf_noise, noise_basis,
        )
        Q = np.ascontiguousarray(Q, dtype=np.float64)
        base_res0, _, _, _, _ = c_kern.compute_rhs(Q_base, m_inj_state)
    else:
        base_res0, _, _, _ = compute_rhs(Q_base, [(c["Pc"], c["qt"]) for c in cavs], m_inj_state)
    base_rhs_max = float(np.max(np.abs(base_res0 / V)))
    dr_eff = deta_c[None, :, None] * g["Rm"][:, None, None]
    t = 0.0; step = 0
    hist = {k: [] for k in (
        "t", "e_ch", "pe_ch", "pe_1t", "pe_2t", "pe_3t", "pe_1t1l", "pe_1t2l",
        "pe_1r", "pe_1r1l", "pe_1l", "pe_2l", "pe_3l", "pe_mean",
        "p_peak", "p_mean", "c1_re", "c2_re", "c3_re", "c1t1l_re", "c1t2l_re", "c1r", "c1r1l", "c1l", "c2l", "c3l",
    )}
    p_max_over_pbar = 0.0; T_max_over_Tb = 0.0; T_min_over_Tb = 1e9; min_species_all = 1.0

    def record(t_now, Qs):
        nonlocal p_max_over_pbar, T_max_over_Tb, T_min_over_Tb, min_species_all
        r_s, u_s, v_s, w_s, p_s, _, _, _ = from_Q(Qs)
        T_s = p_s / r_s
        p_max_over_pbar = max(p_max_over_pbar, float(np.max(p_s[ch_mask]) / P_BAR))
        T_max_over_Tb = max(T_max_over_Tb, float(np.max(T_s[ch_mask]) / T_B))
        T_min_over_Tb = min(T_min_over_Tb, float(np.min(T_s[ch_mask]) / T_B))
        min_species_all = min(min_species_all, float(np.min(Qs[5] / V)), float(np.min(Qs[6] / V)))
        dp_c = (p_s - p_b)[ch_mask]; du_c = (u_s - ux_b)[ch_mask]; dv_c = (v_s - ur_b)[ch_mask]; dw_c = (w_s - ut_b)[ch_mask]
        e_ch = float(0.5 * np.sum(w_ch * (dp_c ** 2 + du_c ** 2 + dv_c ** 2 + dw_c ** 2)))
        pe_ch = float(0.5 * np.sum(w_ch * (dp_c ** 2)))
        c1 = complex(np.sum(w_ch * dp_c * phi_1T * np.exp(-1j * T_ch)))
        c2 = complex(np.sum(w_ch * dp_c * phi_2T * np.exp(-2j * T_ch)))
        c3 = complex(np.sum(w_ch * dp_c * phi_3T * np.exp(-3j * T_ch)))
        c1t1l = complex(np.sum(w_ch * dp_c * phi_1T1L * np.exp(-1j * T_ch)))
        c1t2l = complex(np.sum(w_ch * dp_c * phi_1T2L * np.exp(-1j * T_ch)))
        c1r = float(np.sum(w_ch * dp_c * phi_1R)); c1r1l = float(np.sum(w_ch * dp_c * phi_1R1L))
        c1l = float(np.sum(w_ch * dp_c * phi_1L)); c2l = float(np.sum(w_ch * dp_c * phi_2L)); c3l = float(np.sum(w_ch * dp_c * phi_3L))
        c_m = float(np.sum(w_ch * dp_c))
        hist["t"].append(t_now); hist["e_ch"].append(e_ch); hist["pe_ch"].append(pe_ch)
        hist["pe_1t"].append(float(abs(c1) ** 2)); hist["pe_2t"].append(float(abs(c2) ** 2))
        hist["pe_3t"].append(float(abs(c3) ** 2)); hist["pe_1t1l"].append(float(abs(c1t1l) ** 2))
        hist["pe_1t2l"].append(float(abs(c1t2l) ** 2))
        hist["pe_1r"].append(float(0.5 * c1r * c1r)); hist["pe_1r1l"].append(float(0.5 * c1r1l * c1r1l))
        hist["pe_1l"].append(float(0.5 * c1l * c1l)); hist["pe_2l"].append(float(0.5 * c2l * c2l))
        hist["pe_3l"].append(float(0.5 * c3l * c3l)); hist["pe_mean"].append(float(0.5 * c_m * c_m))
        hist["p_peak"].append(float(np.max(np.abs(dp_c)) / P_BAR * 100.0)); hist["p_mean"].append(float(c_m / P_BAR * 100.0))
        hist["c1_re"].append(float(c1.real)); hist["c2_re"].append(float(c2.real)); hist["c3_re"].append(float(c3.real))
        hist["c1t1l_re"].append(float(c1t1l.real)); hist["c1t2l_re"].append(float(c1t2l.real))
        hist["c1r"].append(c1r); hist["c1r1l"].append(c1r1l)
        hist["c1l"].append(c1l); hist["c2l"].append(c2l); hist["c3l"].append(c3l)

    record(0.0, Q)
    dt_sum = 0.0; n_steps = 0; min_species = 1.0
    if c_kern is not None:
        init_inv_c = np.ascontiguousarray(init_inv, dtype=np.float64)
        max_cons_c = np.ascontiguousarray(max_cons, dtype=np.float64)
        cum_open_c = np.ascontiguousarray(cum_open_flux, dtype=np.float64)
        while t < t_end - 1e-12:
            xi_blk = None
            is_dW = False
            if has_noise and t < noise_t_off - 1e-12:
                if noise_dW is not None:
                    is_dW = True
                    idxs = np.minimum(step + np.arange(record_stride), len(noise_dW) - 1)
                    xi_blk = np.ascontiguousarray(noise_dW[idxs], dtype=np.float64)
                else:
                    xi_blk = np.empty((record_stride, 6), dtype=np.float64)
                    for _s in range(record_stride):
                        xi_blk[_s] = noise_rng.standard_normal(6)
            n_done, m_inj_state, t, min_species, dt_sum = c_kern.advance_block(
                Q, m_inj_state, t, t_end, fixed_dt, record_stride, xi_blk, is_dW,
                init_inv_c, max_cons_c, min_species, cum_open_c, dt_sum,
            )
            if n_done <= 0:
                break
            step += n_done; n_steps += n_done
            record(t, Q)
        max_cons = max_cons_c; cum_open_flux = cum_open_c
        end_res, _, _, _, _ = c_kern.compute_rhs(Q, m_inj_state, None)
        c_kern.close()
    else:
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
            k1, dc1, dm1, bf1 = compute_rhs(Q, c_st, m_inj_state, q_noise_step=q_noise)
            Q1 = Q + dt * k1; m1 = m_inj_state + dt * dm1
            c_st1 = [(Pc + dt * dPc, qt + dt * dqt) for (Pc, qt), (dPc, dqt) in zip(c_st, dc1)]
            k2, dc2, dm2, bf2 = compute_rhs(Q1, c_st1, m1, q_noise_step=q_noise)
            Q = 0.5 * (Q + Q1 + dt * k2); m_inj_state = 0.5 * (m_inj_state + m1 + dt * dm2)
            for cf, (Pc, qt), (dPc1, dqt1), (dPc2, dqt2) in zip(cavs, c_st, dc1, dc2):
                cf["Pc"] = Pc + 0.5 * dt * (dPc1 + dPc2); cf["qt"] = qt + 0.5 * dt * (dqt1 + dqt2)
            if track_open_budget:
                cum_open_flux += 0.5 * dt * (bf1 + bf2)
            t += dt; step += 1; dt_sum += dt; n_steps += 1
            if mode == "periodic_bump":
                cur = total_conserved_invariants(Q)
                max_cons = np.maximum(max_cons, np.abs(cur - init_inv) / np.maximum(np.abs(init_inv), 1.0))
                min_species = min(min_species, float(np.min(Q[5] / V)), float(np.min(Q[6] / V)))
            if step % record_stride == 0 or t >= t_end - 1e-12:
                record(t, Q)
        end_res, _, _, _ = compute_rhs(Q, [(c["Pc"], c["qt"]) for c in cavs], m_inj_state, q_noise_step=None)

    # Final 3D state diagnostics (Peer Review #16 Checklist #3)
    final_rhs_max = float(np.max(np.abs(end_res / V)))
    r_e, _, _, _, p_e, yl_e, yv_e, _ = from_Q(Q)
    dp_all = (p_e - p_b) / P_BAR * 100.0
    dp_ch = dp_all[ch_mask]
    idx_ch = np.unravel_index(int(np.argmax(np.abs(dp_ch))), dp_ch.shape)
    ix_ch_arr = np.where(ch_mask)[0]
    ix_m = int(ix_ch_arr[idx_ch[0]]); ir_m = int(idx_ch[1]); ith_m = int(idx_ch[2])
    max_dp_loc = {
        "ix": ix_m, "x": float(xc[ix_m]), "ir": ir_m, "eta": float(etac[ir_m]), "ith": ith_m,
        "signed_dp_pct": float(dp_all[ix_m, ir_m, ith_m]),
        "abs_dp_pct": float(abs(dp_all[ix_m, ir_m, ith_m])),
        "azim_min_pct": float(np.min(dp_all[ix_m, ir_m, :])),
        "azim_max_pct": float(np.max(dp_all[ix_m, ir_m, :])),
        "max_dYv_at_ix": float(np.max(np.abs(yv_e[ix_m] - yv_b[ix_m]))),
        "max_dT_at_ix": float(np.max(np.abs(p_e[ix_m] / r_e[ix_m] - p_b[ix_m] / rho_b[ix_m]))),
        "max_dp_nozzle_pct": float(np.max(np.abs(dp_all[~ch_mask]))) if np.any(~ch_mask) else 0.0,
    }
    open_budget_err = None
    if track_open_budget:
        end_inv = total_conserved_invariants(Q)
        dm_err = float(abs((end_inv[0] - init_inv[0]) - cum_open_flux[0]) / max(abs(init_inv[0]), 1.0))
        dE_err = float(abs((end_inv[2] - init_inv[2]) - cum_open_flux[1]) / max(abs(init_inv[2]), 1.0))
        open_budget_err = {"mass_rel_err": dm_err, "energy_total_chem_rel_err": dE_err, "min_species_all": min_species_all}

    return {
        **{k: np.array(v) for k, v in hist.items()},
        "gcl_x": g["gcl_x"], "gcl_r": g["gcl_r"], "max_cons": max_cons, "min_species": min_species,
        "min_species_all": min_species_all, "base_rhs_max": base_rhs_max, "final_rhs_max": final_rhs_max,
        "quiescent_err": float(np.max(np.abs(Q - Q0))), "dt_mean": float(dt_sum / max(n_steps, 1)),
        "p_max_over_pbar": p_max_over_pbar, "T_max_over_Tb": T_max_over_Tb, "T_min_over_Tb": T_min_over_Tb,
        "max_dp_loc": max_dp_loc, "open_budget_err": open_budget_err, "m_inj_end": float(m_inj_state),
    }


# ---------------------------------------------------------------------------
# 5. Summary & Task Helpers (Window Sensitivity + Split Static/Dynamic Norms)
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


def summarize_lin(d: dict, mode_key: str, t0: float = 10.0, t1: float | None = None,
                  w_early: tuple[float, float] | None = None, w_late: tuple[float, float] | None = None) -> dict:
    t = d["t"]; t_hi = float(t[-1]) if t1 is None else min(float(t[-1]), t1)
    pe_map = {"1T": "pe_1t", "2T": "pe_2t", "1R": "pe_1r", "1L": "pe_1l", "k0": "pe_mean"}
    sig_map = {"1T": "c1_re", "2T": "c2_re", "1R": "c1r", "1L": "c1l", "k0": "p_mean"}
    if w_early is None:
        w_early = (6.0, 35.0) if mode_key == "k0" else (t0, 0.5 * (t0 + t_hi) + 4.0)
    if w_late is None:
        w_late = (25.0, min(70.0, float(t[-1]))) if mode_key == "k0" else (0.5 * (t0 + t_hi) - 4.0, t_hi)
    a_full = fit_lin_envelope(t, d[pe_map[mode_key]], t0, t_hi)
    a_early = fit_lin_envelope(t, d[pe_map[mode_key]], w_early[0], w_early[1])
    a_late = fit_lin_envelope(t, d[pe_map[mode_key]], w_late[0], w_late[1])
    return {
        "alpha_ch": fit_lin_envelope(t, d["e_ch"], t0, t_hi),
        "alpha_mode": a_full,
        "alpha_early": a_early, "alpha_late": a_late,
        "alpha_win_halfspread": float(0.5 * abs(a_late - a_early)),
        "omega": fit_freq(t, d[sig_map[mode_key]], t0, t_hi),
        "e_ch_end": float(d["e_ch"][-1]), "pe_mode_end": float(d[pe_map[mode_key]][-1]),
        "base_rhs_max": float(d["base_rhs_max"]),
    }


def summarize_nl(d: dict) -> dict:
    """Split amplitude into static vs dynamic norms and include extended modal basis (Peer Review #16 M5, m7, m8)."""
    t = d["t"]; t_end = float(t[-1]); late = t >= 0.75 * t_end
    pe_ch_l = float(np.mean(d["pe_ch"][late]))
    def _mean(k):
        return float(np.mean(d[k][late])) if k in d else 0.0
    mode_shares = {
        "1T": _mean("pe_1t"), "1T1L": _mean("pe_1t1l"), "2T": _mean("pe_2t"), "3T": _mean("pe_3t"),
        "1R": _mean("pe_1r"), "1L": _mean("pe_1l"), "k0": _mean("pe_mean"),
    }
    has_ext = "pe_2l" in d
    if has_ext:
        mode_shares.update({
            "1T2L": _mean("pe_1t2l"), "1R1L": _mean("pe_1r1l"), "2L": _mean("pe_2l"), "3L": _mean("pe_3l"),
        })
    listed_sum = sum(mode_shares.values())
    listed_pct = float(100.0 * listed_sum / max(pe_ch_l, 1e-40))

    ac_1t = float(np.std(d["c1_re"][late]) / P_BAR * 100.0)
    ac_2t = float(np.std(d["c2_re"][late]) / P_BAR * 100.0)
    ac_1r = float(np.std(d["c1r"][late]) / P_BAR * 100.0)
    ac_1l = float(np.std(d["c1l"][late]) / P_BAR * 100.0)
    ac_k0 = float(np.std(d["p_mean"][late]))
    ac_sq = 2.0 * ac_1t * ac_1t + 2.0 * ac_2t * ac_2t + ac_1r * ac_1r + ac_1l * ac_1l + ac_k0 * ac_k0
    if "c3_re" in d:
        ac_3t = float(np.std(d["c3_re"][late]) / P_BAR * 100.0); ac_sq += 2.0 * ac_3t * ac_3t
    if "c1t1l_re" in d:
        ac_1t1l = float(np.std(d["c1t1l_re"][late]) / P_BAR * 100.0); ac_sq += 2.0 * ac_1t1l * ac_1t1l
    if "c1t2l_re" in d:
        ac_1t2l = float(np.std(d["c1t2l_re"][late]) / P_BAR * 100.0); ac_sq += 2.0 * ac_1t2l * ac_1t2l
    if "c1r1l" in d:
        ac_sq += float(np.std(d["c1r1l"][late]) / P_BAR * 100.0) ** 2
    if "c2l" in d:
        ac_sq += float(np.std(d["c2l"][late]) / P_BAR * 100.0) ** 2
    if "c3l" in d:
        ac_sq += float(np.std(d["c3l"][late]) / P_BAR * 100.0) ** 2
    ac_rms = float(np.sqrt(ac_sq))
    pe_rms_pct = float(np.sqrt(2.0 * max(pe_ch_l, 0.0)) / P_BAR * 100.0)
    pbar_shift_pct = float(np.mean(d["p_mean"][late]))

    # 20-unit sliding-window k0 share uncertainty (Peer Review #16 M7)
    win_k0 = []
    if t_end >= 80.0:
        for t_lo in np.arange(40.0, t_end - 19.9, 20.0):
            mw = (t >= t_lo) & (t < t_lo + 20.0)
            if np.sum(mw) >= 5:
                win_k0.append(float(100.0 * np.mean(d["pe_mean"][mw]) / max(float(np.mean(d["pe_ch"][mw])), 1e-40)))

    out = {
        "t_end": t_end,
        "p_peak_late": float(np.mean(d["p_peak"][late])), "p_peak_std_late": float(np.std(d["p_peak"][late])),
        "p_peak_max_late": float(np.max(d["p_peak"][late])), "p_peak_end": float(d["p_peak"][-1]),
        "pe_rms_pct": pe_rms_pct, "pbar_shift_pct": pbar_shift_pct,
        "max_abs_pbar_pct": float(np.max(np.abs(d["p_mean"][late]))),
        "ac_rms_pct": ac_rms, "ac_1t_pct": ac_1t, "ac_1r_pct": ac_1r, "ac_k0_pct": ac_k0,
        "e_wave_late": float(np.mean(d["e_ch"][late])),
        "pe_ch_late": pe_ch_l, "pe_1t_late": mode_shares["1T"], "pe_1t1l_late": mode_shares["1T1L"],
        "pe_mean_late": mode_shares["k0"], "pe_1l_late": mode_shares["1L"],
        "frac_1t_of_pe": float(mode_shares["1T"] / max(pe_ch_l, 1e-40)),
        "frac_1t1l_of_pe": float(mode_shares["1T1L"] / max(pe_ch_l, 1e-40)),
        "frac_k0_of_pe": float(mode_shares["k0"] / max(pe_ch_l, 1e-40)),
        "frac_3t_of_pe": float(mode_shares["3T"] / max(pe_ch_l, 1e-40)),
        "listed_pe_pct": listed_pct, "unlisted_pe_pct": float(max(0.0, 100.0 - listed_pct)),
        "has_extended_basis": has_ext,
        "dom_mode": max(mode_shares, key=mode_shares.get),
        "slope_tail": fit_lin_envelope(t, d["e_ch"], 0.65 * t_end, t_end),
        "slope_1t_last20": fit_lin_envelope(t, d["pe_1t"], max(0.0, t_end - 20.0), t_end),
        "slope_1t1l_tail": fit_lin_envelope(t, d["pe_1t1l"], 0.65 * t_end, t_end),
        "dt_mean": float(d.get("dt_mean", 0.0)),
    }
    if win_k0:
        out["k0_pct_win20_min"] = float(min(win_k0))
        out["k0_pct_win20_max"] = float(max(win_k0))
        out["k0_pct_win20_std"] = float(np.std(win_k0))
    for fk in ("final_rhs_max", "p_max_over_pbar", "T_max_over_Tb", "T_min_over_Tb", "min_species_all", "max_dp_loc", "m_inj_end"):
        if fk in d:
            out[fk] = d[fk]
    return out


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
# 6. Main Orchestration & Publication Figures
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    default_cache = str(Path.home() / ".cache" / "marcelolx-math" / "exp019")
    cache_dir = os.environ.get("EXP019_CACHE_DIR", default_cache)
    os.makedirs(cache_dir, exist_ok=True)
    n_workers = min(10, max(1, (os.cpu_count() or 4) - 2))
    cpath = lambda tag: os.path.join(cache_dir, f"{tag}.pkl")

    print("=" * 100)
    print("Entry 019 (Hardened — Peer Review #16): Conserved 3-Species 2-Step Kinetics in 3D Transonic Bell")
    print("=" * 100)

    # ---- Step 0A: Converged 1D HLLC PTC-Newton Continuation (nx=32..192) ----
    print("\n--- Step 0A: Converged 1D HLLC PTC-Newton Continuation & Burnout Condition ---")
    spec_hllc_cache = cpath("h_spec_1d_hllc")
    if os.path.exists(spec_hllc_cache):
        with open(spec_hllc_cache, "rb") as f:
            spec_1d_hllc = pickle.load(f)
    else:
        spec_1d_hllc = {
            "psi025": exact_1d_hllc_continuation(SPRAY_DEF, (32, 48, 64, 96, 128, 192), psi=0.25, use_feed=True, s_mn=0.0),
            "psi006": exact_1d_hllc_continuation(SPRAY_DEF, (32, 48, 64, 96, 128, 192), psi=0.06, use_feed=True, s_mn=0.0),
            "q3d_1T": exact_1d_hllc_continuation(SPRAY_DEF, (32, 48, 64, 96, 128, 192), psi=0.25, use_feed=False, s_mn=S11),
            "tha9_partial_burnout": exact_1d_hllc_continuation({**SPRAY_DEF, "theta_a": 9.0}, (32, 48, 64, 96), psi=0.25, use_feed=True, s_mn=0.0),
        }
        with open(spec_hllc_cache, "wb") as f:
            pickle.dump(spec_1d_hllc, f)
    for tag, tbl in spec_1d_hllc.items():
        print(f"  1D HLLC [{tag}]:")
        for nx_k, v in tbl.items():
            print(f"    nx={nx_k:3d}: rhs={v['rhs_max']:.1e}, x_f={v['x_f']:.4f}, n90={v['n90']:2d}, Yv_end={v['Yv_end']:.2e}, "
                  f"DC={v['max_real_dc']:+.4f}, chug=({v['chug_alpha']},{v['chug_omega']}), ac=({v['ac_alpha']},{v['ac_omega']})")

    # ---- Step 0B: Axisymmetric Reacting Smooth-Bell Bases (Axial, Radial & Kinetic Sweep) ----
    print("\n--- Step 0B: Steady Reacting Smooth-Bell Bases (Adaptive CFL -> tol=1e-9) ---")
    axi_tasks_stage1 = [
        ("axi_spray_14_sf", dict(nx=32, nr=14, spray=SPRAY_DEF, Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, max_iter=120000, tol=1e-9), cpath("axi_spray_14_sf")),
        ("axi_spray_14_ns", dict(nx=32, nr=14, spray=SPRAY_DEF, Re=500.0, eta_stretch=1.6, outer_wall_noslip=True,  max_iter=140000, tol=1e-9), cpath("axi_spray_14_ns")),
        ("axi_spray_20_ns", dict(nx=32, nr=20, spray=SPRAY_DEF, Re=500.0, eta_stretch=1.6, outer_wall_noslip=True,  max_iter=160000, tol=1e-9), cpath("axi_spray_20_ns")),
        ("axi_48_sf",       dict(nx=48, nr=14, spray=SPRAY_DEF, Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, max_iter=260000, tol=1e-9), cpath("h_axi_48_sf")),
        ("axi_48_ns",       dict(nx=48, nr=14, spray=SPRAY_DEF, Re=500.0, eta_stretch=1.6, outer_wall_noslip=True,  max_iter=260000, tol=1e-9), cpath("h_axi_48_ns")),
        ("axi_32xs_sf",     dict(nx=32, nr=14, spray=SPRAY_DEF, Re=500.0, x_stretch=1.5, eta_stretch=1.6, outer_wall_noslip=False, max_iter=260000, tol=1e-9), cpath("h_axi_32xs_sf")),
        ("axi_32xs_ns",     dict(nx=32, nr=14, spray=SPRAY_DEF, Re=500.0, x_stretch=1.5, eta_stretch=1.6, outer_wall_noslip=True,  max_iter=260000, tol=1e-9), cpath("h_axi_32xs_ns")),
        ("axi_kv25_ns",     dict(nx=32, nr=14, spray={**SPRAY_DEF, "kv": 0.25}, Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, max_iter=160000, tol=1e-9), cpath("h_axi_kv25_ns")),
        ("axi_kv15_ns",     dict(nx=32, nr=14, spray={**SPRAY_DEF, "kv": 0.15}, Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, max_iter=180000, tol=1e-9), cpath("h_axi_kv15_ns")),
        ("axi_tha9_ns",     dict(nx=32, nr=14, spray={**SPRAY_DEF, "theta_a": 9.0}, Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, max_iter=180000, tol=1e-9), cpath("h_axi_tha9_ns")),
    ]
    axi_res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for name, out, dt in ex.map(_run_axi, axi_tasks_stage1):
            axi_res[name] = out
    # Warm-started fine axial bases (nx=64 uniform & nx=48 stretched -> fast convergence!)
    axi_tasks_stage2 = [
        ("axi_64_ns",   dict(nx=64, nr=14, spray=SPRAY_DEF, Re=500.0, x_stretch=0.0, eta_stretch=1.6, outer_wall_noslip=True, max_iter=260000, tol=1e-9, init_prim=axi_res["axi_48_ns"]["prim_axi"], init_x_stretch=0.0), cpath("h_axi_64_ns")),
        ("axi_48xs_ns", dict(nx=48, nr=14, spray=SPRAY_DEF, Re=500.0, x_stretch=1.5, eta_stretch=1.6, outer_wall_noslip=True, max_iter=260000, tol=1e-9, init_prim=axi_res["axi_32xs_ns"]["prim_axi"], init_x_stretch=1.5), cpath("h_axi_48xs_ns")),
    ]
    with ProcessPoolExecutor(max_workers=2) as ex:
        for name, out, dt in ex.map(_run_axi, axi_tasks_stage2):
            axi_res[name] = out

    # Enrich legacy cached bases with new flame-resolution & transfer-function fields
    axi_geom_meta = {
        "axi_spray_14_sf": (32, 14, 0.0, SPRAY_DEF), "axi_spray_14_ns": (32, 14, 0.0, SPRAY_DEF),
        "axi_spray_20_ns": (32, 20, 0.0, SPRAY_DEF), "axi_48_sf": (48, 14, 0.0, SPRAY_DEF),
        "axi_48_ns": (48, 14, 0.0, SPRAY_DEF), "axi_64_ns": (64, 14, 0.0, SPRAY_DEF),
        "axi_32xs_sf": (32, 14, 1.5, SPRAY_DEF), "axi_32xs_ns": (32, 14, 1.5, SPRAY_DEF),
        "axi_48xs_ns": (48, 14, 1.5, SPRAY_DEF),
        "axi_kv25_ns": (32, 14, 0.0, {**SPRAY_DEF, "kv": 0.25}),
        "axi_kv15_ns": (32, 14, 0.0, {**SPRAY_DEF, "kv": 0.15}),
        "axi_tha9_ns": (32, 14, 0.0, {**SPRAY_DEF, "theta_a": 9.0}),
    }
    for k, (nxk, nrk, xsk, spk) in axi_geom_meta.items():
        axi_res[k] = enrich_axi_meta(axi_res[k], nxk, nrk, xsk, spk)
        o = axi_res[k]
        print(f"  {k:16s}: rhs={o['rhs_max']:.2e}, x_f={o['x_f']:.3f} (core={o['x_f_core']:.3f}, wall={o['x_f_wall']:.3f}), "
              f"n90={o['n90_ax']:2d} (max1={100*o['max_cell_q_frac']:4.1f}%), Yv_end={o['Yv_ch_core']:.2e}")

    # ---- Phase 1: Conservation (Closed + Open Budget), Linear Grid Study & k=0 Scope ----
    print("\n--- Phase 1: Conservation, Linear Axial/Radial/Azimuthal Grid Study & k=0 Scope ---")
    cav_iso_lin = make_triband_spray(**WH_ISO, beta_tot=0.05, nonlinear=False)
    cav_iso_nl = make_triband_spray(**WH_ISO, beta_tot=0.05, nonlinear=True)
    cav_ret_lin = make_triband_spray(**WH_RET, beta_tot=0.05, nonlinear=False)
    cav_ret_nl = make_triband_spray(**WH_RET, beta_tot=0.05, nonlinear=True)
    cav_ret25_nl = make_triband_spray(**WH_RET, beta_tot=0.025, nonlinear=True)

    p1_jobs = {
        # Legacy cached nx=32 baseline runs (cache key: p1_<name>)
        "cons_spray_wavy_noslip": dict(nx=16, nr=12, nth=40, t_end=2.0, mode="periodic_bump", Re=500.0, x_stretch=1.5, eta_stretch=1.8, outer_wall_noslip=True, spray={**SPRAY_DEF, "beta_u": 4.0}, init_type="periodic_3d_reacting", A_eq=0.05, n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=True, record_stride=10),
        "drift_spray_bell_ns": dict(nx=32, nr=14, nth=40, t_end=40.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="steady_mean", A_eq=0.0, feed_spec={"psi": 0.25, "nonlinear": True, "check_valve": True}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_nl, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24),
        "bare_ns_lin_1T": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "bare_sf_lin_1T": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_14_sf"]["prim_axi"], record_stride=20),
        "bare_ns_lin_2T": dict(nx=32, nr=14, nth=40, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_2T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "bare_ns_lin_1R": dict(nx=32, nr=14, nth=8,  t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="1R", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=16),
        "bare_ns_lin_1L": dict(nx=32, nr=14, nth=8,  t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="1L", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=16),
        "baf_ns_lin_1T": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "lin_k0_p06": dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.06, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24),
        "lin_k0_p12": dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.12, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24),
        "lin_k0_p25": dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24),
        "lin_k0_p35": dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.35, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24),
        "hot_iso_lin_1T": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_iso_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "hot_ret_lin_1T": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "hot_rm_lin_1T":  dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray={**SPRAY_DEF, "beta_u": 10.0}, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "hot_iso_lin_1R": dict(nx=32, nr=14, nth=8,  t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="1R", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_iso_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=16),
        "hot_ret_lin_1R": dict(nx=32, nr=14, nth=8,  t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="1R", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=16),
    }
    dt_f = 3.0e-4; dt_c = 6.0e-4; t_dtpair = 40.0
    n_fine = int(round(t_dtpair / dt_f))
    if n_fine % 2 == 1:
        n_fine += 1
    rng_pair = np.random.default_rng(2026)
    dW_fine = np.sqrt(dt_f) * rng_pair.standard_normal((n_fine, 6))
    dW_coarse = dW_fine[0::2] + dW_fine[1::2]
    p1_jobs["dtpair_coarse"] = dict(nx=32, nr=14, nth=40, t_end=t_dtpair, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="steady_mean", A_eq=0.0, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], noise_spec={"sigma": 2e-4, "dW_seq": dW_coarse}, fixed_dt=dt_c, record_stride=20)
    p1_jobs["dtpair_fine"]   = dict(nx=32, nr=14, nth=40, t_end=t_dtpair, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="steady_mean", A_eq=0.0, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], noise_spec={"sigma": 2e-4, "dW_seq": dW_fine},   fixed_dt=dt_f, record_stride=40)

    # Hardened Phase-1 additions (Peer Review #16 Checklist #1, #2, #4, #6, #9, #10, m4)
    h1_jobs = {
        # Open-domain flux-budget conservation check (m4: exercises inlet, outlet, feed, cavities, near-zero species)
        "h_cons_open_bell_ns": dict(nx=32, nr=14, nth=40, t_end=5.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=0.04, feed_spec={"psi": 0.25, "nonlinear": True, "check_valve": True}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_nl, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=16, track_open_budget=True),
        # Axial, radial & azimuthal linear convergence of bare & controlled modes (C1, H, Checklist #1)
        "h_bare_ns_lin_1T_nr20": dict(nx=32, nr=20, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_20_ns"]["prim_axi"], record_stride=20),
        "h_bare_ns_lin_1T_th60": dict(nx=32, nr=14, nth=60, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "h_bare_ns_lin_1T_nx48": dict(nx=48, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_48_ns"]["prim_axi"], record_stride=20),
        "h_bare_ns_lin_1T_32xs": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, x_stretch=1.5, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_32xs_ns"]["prim_axi"], record_stride=20),
        "h_bare_ns_lin_1T_48xs": dict(nx=48, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, x_stretch=1.5, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_48xs_ns"]["prim_axi"], record_stride=20),
        "h_bare_ns_lin_1R_nr20": dict(nx=32, nr=20, nth=8,  t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="1R", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_20_ns"]["prim_axi"], record_stride=16),
        "h_bare_ns_lin_1R_nx48": dict(nx=48, nr=14, nth=8,  t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="1R", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_48_ns"]["prim_axi"], record_stride=16),
        "h_bare_ns_lin_1R_32xs": dict(nx=32, nr=14, nth=8,  t_end=30.0, mode="bell_smooth", Re=500.0, x_stretch=1.5, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="1R", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_32xs_ns"]["prim_axi"], record_stride=16),
        "h_bare_ns_lin_1R_48xs": dict(nx=48, nr=14, nth=8,  t_end=30.0, mode="bell_smooth", Re=500.0, x_stretch=1.5, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="1R", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_48xs_ns"]["prim_axi"], record_stride=16),
        "h_bare_sf_lin_1T_nx48": dict(nx=48, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_48_sf"]["prim_axi"], record_stride=20),
        "h_bare_sf_lin_1T_32xs": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, x_stretch=1.5, eta_stretch=1.6, outer_wall_noslip=False, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_32xs_sf"]["prim_axi"], record_stride=20),
        # Controlled retuning grid convergence (nr=20, ntheta=60, nx=48, 32xs)
        "h_hot_iso_lin_1T_nr20": dict(nx=32, nr=20, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_iso_lin, prim_base=axi_res["axi_spray_20_ns"]["prim_axi"], record_stride=20),
        "h_hot_ret_lin_1T_nr20": dict(nx=32, nr=20, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_20_ns"]["prim_axi"], record_stride=20),
        "h_hot_iso_lin_1T_th60": dict(nx=32, nr=14, nth=60, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_iso_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "h_hot_ret_lin_1T_th60": dict(nx=32, nr=14, nth=60, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=20),
        "h_hot_iso_lin_1T_nx48": dict(nx=48, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_iso_lin, prim_base=axi_res["axi_48_ns"]["prim_axi"], record_stride=20),
        "h_hot_ret_lin_1T_nx48": dict(nx=48, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_48_ns"]["prim_axi"], record_stride=20),
        "h_hot_iso_lin_1T_32xs": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, x_stretch=1.5, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_iso_lin, prim_base=axi_res["axi_32xs_ns"]["prim_axi"], record_stride=20),
        "h_hot_ret_lin_1T_32xs": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, x_stretch=1.5, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="spin_1T", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_32xs_ns"]["prim_axi"], record_stride=20),
        # Linear k=0 scope: bare vs controlled, axial grids, slow vaporization (kv=0.25, 0.15) & high activation (theta_a=9)
        "h_lin_k0_p03":          dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.03, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_p06_bare":     dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.06, "nonlinear": False}, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_p25_bare":     dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, prim_base=axi_res["axi_spray_14_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_p06_nx48":     dict(nx=48, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.06, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_48_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_p25_nx48":     dict(nx=48, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_48_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_p06_32xs":     dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, x_stretch=1.5, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.06, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_32xs_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_p25_32xs":     dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, x_stretch=1.5, eta_stretch=1.6, outer_wall_noslip=True, spray=SPRAY_DEF, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_32xs_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_kv25_p06":     dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray={**SPRAY_DEF, "kv": 0.25}, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.06, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_kv25_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_kv25_p25":     dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray={**SPRAY_DEF, "kv": 0.25}, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_kv25_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_kv15_p03":     dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray={**SPRAY_DEF, "kv": 0.15}, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.03, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_kv15_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_kv15_p06":     dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray={**SPRAY_DEF, "kv": 0.15}, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.06, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_kv15_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_kv15_p25":     dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray={**SPRAY_DEF, "kv": 0.15}, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_kv15_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_kv15_p06_bare":dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray={**SPRAY_DEF, "kv": 0.15}, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.06, "nonlinear": False}, prim_base=axi_res["axi_kv15_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_tha9_p06":     dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray={**SPRAY_DEF, "theta_a": 9.0}, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.06, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_tha9_ns"]["prim_axi"], record_stride=24),
        "h_lin_k0_tha9_p25":     dict(nx=32, nr=14, nth=8, t_end=70.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, spray={**SPRAY_DEF, "theta_a": 9.0}, init_type="bulk_k0", A_eq=1e-4, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav_ret_lin, prim_base=axi_res["axi_tha9_ns"]["prim_axi"], record_stride=24),
    }

    p1_res = {}; fresh_compute_sec = 0.0
    all_p1 = [(k, kw, cpath(f"p1_{k}")) for k, kw in p1_jobs.items()] + [(k, kw, cpath(k)) for k, kw in h1_jobs.items()]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_sim, item) for item in all_p1]
        done = 0
        for fut in as_completed(futs):
            name, out, dt = fut.result(); p1_res[name] = out; done += 1; fresh_compute_sec += dt
            if dt > 0.0:
                print(f"    [{done:2d}/{len(all_p1)}] {name} ({dt:.1f}s)")

    mc = p1_res["cons_spray_wavy_noslip"]["max_cons"]
    ob = p1_res["h_cons_open_bell_ns"]["open_budget_err"]
    print(f"\n  Closed wavy conservation: mass={mc[0]:.2e}, ang_mom={mc[1]:.2e}, E_tot={mc[2]:.2e}")
    print(f"  Open-domain flux budget : mass={ob['mass_rel_err']:.2e}, E_tot={ob['energy_total_chem_rel_err']:.2e}, min_species={ob['min_species_all']:.2e}")
    for k, mk in [
        ("bare_ns_lin_1T", "1T"), ("h_bare_ns_lin_1T_nr20", "1T"), ("h_bare_ns_lin_1T_th60", "1T"),
        ("h_bare_ns_lin_1T_nx48", "1T"), ("h_bare_ns_lin_1T_32xs", "1T"), ("h_bare_ns_lin_1T_48xs", "1T"),
        ("bare_ns_lin_1R", "1R"), ("h_bare_ns_lin_1R_nr20", "1R"), ("h_bare_ns_lin_1R_nx48", "1R"),
        ("h_bare_ns_lin_1R_32xs", "1R"), ("h_bare_ns_lin_1R_48xs", "1R"),
        ("bare_sf_lin_1T", "1T"), ("h_bare_sf_lin_1T_nx48", "1T"), ("h_bare_sf_lin_1T_32xs", "1T"),
        ("hot_iso_lin_1T", "1T"), ("hot_ret_lin_1T", "1T"),
        ("h_hot_iso_lin_1T_nr20", "1T"), ("h_hot_ret_lin_1T_nr20", "1T"),
        ("h_hot_iso_lin_1T_th60", "1T"), ("h_hot_ret_lin_1T_th60", "1T"),
        ("h_hot_iso_lin_1T_nx48", "1T"), ("h_hot_ret_lin_1T_nx48", "1T"),
        ("h_hot_iso_lin_1T_32xs", "1T"), ("h_hot_ret_lin_1T_32xs", "1T"),
    ]:
        s = summarize_lin(p1_res[k], mk, t0=10.0)
        print(f"  {k:24s}: a_mode={s['alpha_mode']:+.5f} (±{s['alpha_win_halfspread']:.4f}), a_ch={s['alpha_ch']:+.5f}, w={s['omega']:.4f}")

    # ---- Phase 2: Legacy nx=32 + Hardened Axial-Resolved, Slow-Vap, Marginal-RM & Same-Seed Stochastic ----
    print("\n--- Phase 2: Hardened Nonlinear Audit (Axial Convergence, Slow-Vap k=0, Marginal RM & Same-Seed Stochastic) ---")
    def _spray_nl(psi=0.25, init="spin_1T", A_eq=0.04, t_end=130.0, nx=32, nr=14, nth=40, x_stretch=0.0,
                  noslip_ow=True, n_baf=5, cav=None, beta_u=0.0, noise_spec=None, spray_over=None, pb_key=None):
        sp_use = {**SPRAY_DEF, **(spray_over or {}), "beta_u": beta_u}
        if pb_key is None:
            pb_key = "axi_spray_20_ns" if nr == 20 else ("axi_spray_14_ns" if noslip_ow else "axi_spray_14_sf")
        return dict(
            nx=nx, nr=nr, nth=nth, t_end=t_end, mode="bell_smooth", Re=500.0, x_stretch=x_stretch, eta_stretch=1.6,
            outer_wall_noslip=noslip_ow, spray=sp_use, init_type=init, A_eq=A_eq,
            feed_spec={"psi": psi, "nonlinear": True, "check_valve": True},
            n_baffles=n_baf, L_b=0.45, r_b=0.42, baffle_noslip=False, cav_spec=cav,
            prim_base=axi_res[pb_key]["prim_axi"], noise_spec=noise_spec, record_stride=32,
        )

    # Legacy cached nx=32 nonlinear runs (cache key: p2_<name>)
    p2_jobs = {
        "k0_p06_A04": _spray_nl(psi=0.06, init="bulk_k0", A_eq=0.04, t_end=140.0, cav=cav_ret_nl),
        "k0_p12_A04": _spray_nl(psi=0.12, init="bulk_k0", A_eq=0.04, t_end=140.0, cav=cav_ret_nl),
        "k0_p12_A10": _spray_nl(psi=0.12, init="bulk_k0", A_eq=0.10, t_end=140.0, cav=cav_ret_nl),
        "k0_p25_A04": _spray_nl(psi=0.25, init="bulk_k0", A_eq=0.04, t_end=140.0, cav=cav_ret_nl),
        "k0_p25_A08": _spray_nl(psi=0.25, init="bulk_k0", A_eq=0.08, t_end=140.0, cav=cav_ret_nl),
        "k0_p25_A12": _spray_nl(psi=0.25, init="bulk_k0", A_eq=0.12, t_end=140.0, cav=cav_ret_nl),
        "k0_p35_A12": _spray_nl(psi=0.35, init="bulk_k0", A_eq=0.12, t_end=140.0, cav=cav_ret_nl),
        "bare_ns_nl_1T":   _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=140.0, n_baf=0, cav=None),
        "bare_sf_nl_1T":   _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=140.0, noslip_ow=False, n_baf=0, cav=None),
        "bare_ns_nl_st1T": _spray_nl(psi=0.25, init="stand_1T", A_eq=0.04, t_end=140.0, n_baf=0, cav=None),
        "ctrl_iso_ns_1T":  _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=130.0, cav=cav_iso_nl),
        "ctrl_ret_sf_1T":  _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=130.0, noslip_ow=False, cav=cav_ret_nl),
        "ctrl_ret_ns_1T":  _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=130.0, cav=cav_ret_nl),
        "ctrl_ret_ns20_1T":_spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=110.0, nr=20, cav=cav_ret_nl),
        "all6_ns_st1T":    _spray_nl(psi=0.25, init="stand_1T", A_eq=0.04, t_end=130.0, cav=cav_ret_nl),
        "all6_ns_2T":      _spray_nl(psi=0.25, init="spin_2T",  A_eq=0.04, t_end=110.0, cav=cav_ret_nl),
        "all6_ns_1R":      _spray_nl(psi=0.25, init="1R",       A_eq=0.04, t_end=130.0, cav=cav_ret_nl),
        "all6_ns_1L":      _spray_nl(psi=0.25, init="1L",       A_eq=0.04, t_end=130.0, cav=cav_ret_nl),
        "rm10_bare_1T_A04": _spray_nl(psi=0.25, init="spin_1T", A_eq=0.04, t_end=130.0, n_baf=0, cav=None, beta_u=10.0),
        "rm10_ctrl_sf_A06": _spray_nl(psi=0.25, init="spin_1T", A_eq=0.06, t_end=130.0, noslip_ow=False, cav=cav_ret_nl, beta_u=10.0),
        "rm10_ctrl_ns_A06": _spray_nl(psi=0.25, init="spin_1T", A_eq=0.06, t_end=130.0, cav=cav_ret_nl, beta_u=10.0),
        "rm20_ctrl_sf_A06": _spray_nl(psi=0.25, init="spin_1T", A_eq=0.06, t_end=130.0, noslip_ow=False, cav=cav_ret_nl, beta_u=20.0),
        "rm20_ctrl_ns_A06": _spray_nl(psi=0.25, init="spin_1T", A_eq=0.06, t_end=130.0, cav=cav_ret_nl, beta_u=20.0),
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

    # New hardened nonlinear runs (cache key: <name>)
    h2_jobs = {
        # C1 & C2: Resolved axial grid Exp 3A (nx=48 uniform + 32xs flame-resolved n90=8) + nx=32 runaway full-state diag
        "h_bare_ns_nl_1T_nx48":     _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=100.0, nx=48, n_baf=0, cav=None, pb_key="axi_48_ns"),
        "h_bare_ns_nl_st1T_nx48":   _spray_nl(psi=0.25, init="stand_1T", A_eq=0.04, t_end=100.0, nx=48, n_baf=0, cav=None, pb_key="axi_48_ns"),
        "h_ctrl_ret_ns_1T_nx48":    _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=100.0, nx=48, cav=cav_ret_nl, pb_key="axi_48_ns"),
        "h_bare_ns_nl_1T_32xs":     _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=100.0, nx=32, x_stretch=1.5, n_baf=0, cav=None, pb_key="axi_32xs_ns"),
        "h_bare_ns_nl_st1T_32xs":   _spray_nl(psi=0.25, init="stand_1T", A_eq=0.04, t_end=100.0, nx=32, x_stretch=1.5, n_baf=0, cav=None, pb_key="axi_32xs_ns"),
        "h_ctrl_ret_ns_1T_32xs":    _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.04, t_end=100.0, nx=32, x_stretch=1.5, cav=cav_ret_nl, pb_key="axi_32xs_ns"),
        "h_bare_ns_nl_st1T_nx32_d": _spray_nl(psi=0.25, init="stand_1T", A_eq=0.04, t_end=140.0, nx=32, n_baf=0, cav=None, pb_key="axi_spray_14_ns"),
        # C3: Flame-front locking localization across nx=32 / nx=48 / 32xs (nth=10 axisymmetric proxy)
        "h_shift_p06_A04_nx32":     _spray_nl(psi=0.06, init="bulk_k0",  A_eq=0.04, t_end=140.0, nx=32, nth=10, cav=cav_ret_nl, pb_key="axi_spray_14_ns"),
        "h_shift_p06_A04_nx48":     _spray_nl(psi=0.06, init="bulk_k0",  A_eq=0.04, t_end=140.0, nx=48, nth=10, cav=cav_ret_nl, pb_key="axi_48_ns"),
        "h_shift_p06_A04_32xs":     _spray_nl(psi=0.06, init="bulk_k0",  A_eq=0.04, t_end=140.0, nx=32, nth=10, x_stretch=1.5, cav=cav_ret_nl, pb_key="axi_32xs_ns"),
        "h_shift_p12_A10_nx32":     _spray_nl(psi=0.12, init="bulk_k0",  A_eq=0.10, t_end=140.0, nx=32, nth=10, cav=cav_ret_nl, pb_key="axi_spray_14_ns"),
        "h_shift_p12_A10_nx48":     _spray_nl(psi=0.12, init="bulk_k0",  A_eq=0.10, t_end=140.0, nx=48, nth=10, cav=cav_ret_nl, pb_key="axi_48_ns"),
        # M4: Large-pulse (A0=0.30) fast (kv=0.55) vs slow (kv=0.15, t=220!) vaporization k=0 scope
        "h_k0_kv55_p06_A30":        _spray_nl(psi=0.06, init="bulk_k0",  A_eq=0.30, t_end=140.0, nx=32, nth=10, cav=cav_ret_nl, pb_key="axi_spray_14_ns"),
        "h_k0_kv55_p25_A30":        _spray_nl(psi=0.25, init="bulk_k0",  A_eq=0.30, t_end=140.0, nx=32, nth=10, cav=cav_ret_nl, pb_key="axi_spray_14_ns"),
        "h_k0_kv15_p06_A30_t220":   _spray_nl(psi=0.06, init="bulk_k0",  A_eq=0.30, t_end=220.0, nx=32, nth=10, cav=cav_ret_nl, spray_over={"kv": 0.15}, pb_key="axi_kv15_ns"),
        "h_k0_kv15_p25_A30_t220":   _spray_nl(psi=0.25, init="bulk_k0",  A_eq=0.30, t_end=220.0, nx=32, nth=10, cav=cav_ret_nl, spray_over={"kv": 0.15}, pb_key="axi_kv15_ns"),
        "h_k0_kv15_p06_bare_t220":  _spray_nl(psi=0.06, init="bulk_k0",  A_eq=0.30, t_end=220.0, nx=32, nth=10, n_baf=0, cav=None, spray_over={"kv": 0.15}, pb_key="axi_kv15_ns"),
        # m3: Marginal-cavity (2.5%) & baffles-only (0% cavities) Ranz-Marshall stripping audit
        "h_rm_cav25_bu0":           _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.06, t_end=130.0, cav=cav_ret25_nl, beta_u=0.0),
        "h_rm_cav25_bu10":          _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.06, t_end=130.0, cav=cav_ret25_nl, beta_u=10.0),
        "h_rm_cav25_bu20":          _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.06, t_end=130.0, cav=cav_ret25_nl, beta_u=20.0),
        "h_rm_baf0_bu0":            _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.06, t_end=130.0, cav=None, beta_u=0.0),
        "h_rm_baf0_bu20":           _spray_nl(psi=0.25, init="spin_1T",  A_eq=0.06, t_end=130.0, cav=None, beta_u=20.0),
        # M7 & M5: Same-seed sigma-scaling (beta_u=0), unconfounded beta_u=10, t=200 & extended modal completeness
        "h_stoc_ns_s11_sig0005":    _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=True,  cav=cav_ret_nl, beta_u=0.0,  noise_spec={"sigma": 0.0005, "seed": 11}),
        "h_stoc_ns_s11_sig0020_b10":_spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=True,  cav=cav_ret_nl, beta_u=10.0, noise_spec={"sigma": 0.0020, "seed": 11}),
        "h_stoc_ns_s11_sig0040_b0": _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=True,  cav=cav_ret_nl, beta_u=0.0,  noise_spec={"sigma": 0.0040, "seed": 11}),
        "h_stoc_ns_hi_s11_t200":    _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=200.0, noslip_ow=True,  cav=cav_ret_nl, beta_u=10.0, noise_spec={"sigma": 0.0040, "seed": 11}),
        "h_stoc_sf_s11_ext":        _spray_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=140.0, noslip_ow=False, cav=cav_ret_nl, beta_u=0.0,  noise_spec={"sigma": 0.0020, "seed": 11}),
    }

    p2_res = {}
    all_p2 = [(k, kw, cpath(f"p2_{k}")) for k, kw in p2_jobs.items()] + [(k, kw, cpath(k)) for k, kw in h2_jobs.items()]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_sim, item) for item in all_p2]
        done = 0
        for fut in as_completed(futs):
            name, out, dt = fut.result(); p2_res[name] = out; done += 1; fresh_compute_sec += dt
            if dt > 0.0:
                print(f"    [{done:2d}/{len(all_p2)}] {name} ({dt:.1f}s)")

    # ---- Coupled-Path Brownian dt-Invariance & 4-Seed Ensemble ----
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

    sf_ens = [summarize_nl(p2_res[f"stoc_sf_s{sd}"]) for sd in (11, 22, 33, 44)]
    ns_ens = [summarize_nl(p2_res[f"stoc_ns_s{sd}"]) for sd in (11, 22, 33, 44)]
    def ens_stats(lst):
        return {
            "n_seeds": len(lst),
            "p_peak_mean": float(np.mean([x["p_peak_late"] for x in lst])),
            "p_peak_std":  float(np.std([x["p_peak_late"] for x in lst])),
            "pe_rms_mean": float(np.mean([x["pe_rms_pct"] for x in lst])),
            "pe_rms_std":  float(np.std([x["pe_rms_pct"] for x in lst])),
            "ac_rms_mean": float(np.mean([x["ac_rms_pct"] for x in lst])),
            "ac_rms_std":  float(np.std([x["ac_rms_pct"] for x in lst])),
            "e_wave_mean": float(np.mean([x["e_wave_late"] for x in lst])),
            "e_wave_std":  float(np.std([x["e_wave_late"] for x in lst])),
            "k0_pct_mean": float(100.0 * np.mean([x["frac_k0_of_pe"] for x in lst])),
            "k0_pct_std":  float(100.0 * np.std([x["frac_k0_of_pe"] for x in lst])),
            "1t1l_pct_mean": float(100.0 * np.mean([x["frac_1t1l_of_pe"] for x in lst])),
            "1t1l_pct_std":  float(100.0 * np.std([x["frac_1t1l_of_pe"] for x in lst])),
            "1t_pct_mean": float(100.0 * np.mean([x["frac_1t_of_pe"] for x in lst])),
            "1t_pct_std":  float(100.0 * np.std([x["frac_1t_of_pe"] for x in lst])),
            "listed_pe_pct_mean": float(np.mean([x["listed_pe_pct"] for x in lst])),
            "dom_modes": [x["dom_mode"] for x in lst],
        }

    # Geometric forcing projection comparison (Peer Review #16 M7)
    geom_forcing_bias = {
        "free_slip_i0": axi_res["axi_spray_14_sf"]["wf_proj_i0"],
        "free_slip_i1": axi_res["axi_spray_14_sf"]["wf_proj_i1"],
        "free_slip_1T1L_to_1T_power_ratio": axi_res["axi_spray_14_sf"]["wf_proj_power_ratio"],
        "noslip_i0": axi_res["axi_spray_14_ns"]["wf_proj_i0"],
        "noslip_i1": axi_res["axi_spray_14_ns"]["wf_proj_i1"],
        "noslip_1T1L_to_1T_power_ratio": axi_res["axi_spray_14_ns"]["wf_proj_power_ratio"],
        "noslip_over_freeslip_geometric_boost": float(
            axi_res["axi_spray_14_ns"]["wf_proj_power_ratio"] / axi_res["axi_spray_14_sf"]["wf_proj_power_ratio"]
        ),
    }

    # Same-seed sigma-scaling & unconfounded beta_u table (Peer Review #16 M7, Checklist #11)
    s_sig0005 = summarize_nl(p2_res["h_stoc_ns_s11_sig0005"])
    s_sig0020_b0 = summarize_nl(p2_res["stoc_ns_s11"])
    s_sig0020_b10 = summarize_nl(p2_res["h_stoc_ns_s11_sig0020_b10"])
    s_sig0040_b0 = summarize_nl(p2_res["h_stoc_ns_s11_sig0040_b0"])
    s_sig0040_b10 = summarize_nl(p2_res["stoc_ns_hi_s11"])
    s_sig0040_t200 = summarize_nl(p2_res["h_stoc_ns_hi_s11_t200"])
    same_seed_scaling = {}
    for lbl, sig_v, bu_v, s_obj in [
        ("sig0005_bu0", 0.0005, 0.0, s_sig0005),
        ("sig0020_bu0", 0.0020, 0.0, s_sig0020_b0),
        ("sig0020_bu10", 0.0020, 10.0, s_sig0020_b10),
        ("sig0040_bu0", 0.0040, 0.0, s_sig0040_b0),
        ("sig0040_bu10", 0.0040, 10.0, s_sig0040_b10),
        ("sig0040_bu10_t200", 0.0040, 10.0, s_sig0040_t200),
    ]:
        same_seed_scaling[lbl] = {
            **s_obj, "sigma": sig_v, "beta_u": bu_v,
            "p_over_sigma": float(s_obj["p_peak_late"] / sig_v),
            "ac_over_sigma": float(s_obj["ac_rms_pct"] / sig_v),
            "pe_rms_over_sigma": float(s_obj["pe_rms_pct"] / sig_v),
            "e_over_sigma2": float(s_obj["e_wave_late"] / (sig_v ** 2)),
        }

    # ---- Save Hardened Metrics JSON ----
    metrics = {
        "meta": {
            "entry": "019", "status": "hardened_peer_review_16",
            "model_name": "Conserved 3-species, 2-step finite-rate gas-phase kinetics (L -> V -> P) with single-fluid ideal-gas EOS",
            "Re": 500.0, "M_c": 0.12, "spray": SPRAY_DEF,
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
            "cons_open_bell_ns": ob,
            "drift_spray_bell_ns": {
                "base_rhs_max": float(p1_res["drift_spray_bell_ns"]["base_rhs_max"]),
                "quiescent_err": float(p1_res["drift_spray_bell_ns"]["quiescent_err"]),
                "e_ch_end": float(p1_res["drift_spray_bell_ns"]["e_ch"][-1]),
            },
            "spec_1d_hllc_continuation": {
                tag: {str(nx_k): val for nx_k, val in tbl.items()} for tag, tbl in spec_1d_hllc.items()
            },
            "axi_bases": {k: {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray)} for k, v in axi_res.items()},
        },
        "exp2_k0_spray_fold": {
            "lin_k0_bell": {
                k: summarize_lin(p1_res[k], "k0", t0=6.0, t1=35.0, w_early=(6.0, 35.0), w_late=(25.0, 70.0))
                for k in (
                    "lin_k0_p06", "lin_k0_p12", "lin_k0_p25", "lin_k0_p35",
                    "h_lin_k0_p03", "h_lin_k0_p06_bare", "h_lin_k0_p25_bare",
                    "h_lin_k0_p06_nx48", "h_lin_k0_p25_nx48", "h_lin_k0_p06_32xs", "h_lin_k0_p25_32xs",
                    "h_lin_k0_kv25_p06", "h_lin_k0_kv25_p25",
                    "h_lin_k0_kv15_p03", "h_lin_k0_kv15_p06", "h_lin_k0_kv15_p25", "h_lin_k0_kv15_p06_bare",
                    "h_lin_k0_tha9_p06", "h_lin_k0_tha9_p25",
                )
            },
            "nl_k0_fold": {k: summarize_nl(p2_res[k]) for k in (
                "k0_p06_A04", "k0_p12_A04", "k0_p12_A10", "k0_p25_A04", "k0_p25_A08", "k0_p25_A12", "k0_p35_A12",
                "h_k0_kv55_p06_A30", "h_k0_kv55_p25_A30",
                "h_k0_kv15_p06_A30_t220", "h_k0_kv15_p25_A30_t220", "h_k0_kv15_p06_bare_t220",
            )},
            "front_locking_diag": {k: summarize_nl(p2_res[k]) for k in (
                "h_shift_p06_A04_nx32", "h_shift_p06_A04_nx48", "h_shift_p06_A04_32xs",
                "h_shift_p12_A10_nx32", "h_shift_p12_A10_nx48",
            )},
        },
        "exp3_bare_retuning_ranz_marshall": {
            "lin_modes": {k: summarize_lin(p1_res[k], mk, t0=10.0) for k, mk in [
                ("bare_sf_lin_1T", "1T"), ("h_bare_sf_lin_1T_nx48", "1T"), ("h_bare_sf_lin_1T_32xs", "1T"),
                ("bare_ns_lin_1T", "1T"), ("h_bare_ns_lin_1T_nr20", "1T"), ("h_bare_ns_lin_1T_th60", "1T"),
                ("h_bare_ns_lin_1T_nx48", "1T"), ("h_bare_ns_lin_1T_32xs", "1T"), ("h_bare_ns_lin_1T_48xs", "1T"),
                ("bare_ns_lin_2T", "2T"), ("bare_ns_lin_1L", "1L"), ("baf_ns_lin_1T", "1T"),
                ("bare_ns_lin_1R", "1R"), ("h_bare_ns_lin_1R_nr20", "1R"), ("h_bare_ns_lin_1R_nx48", "1R"),
                ("h_bare_ns_lin_1R_32xs", "1R"), ("h_bare_ns_lin_1R_48xs", "1R"),
                ("hot_iso_lin_1T", "1T"), ("hot_ret_lin_1T", "1T"), ("hot_rm_lin_1T", "1T"),
                ("h_hot_iso_lin_1T_nr20", "1T"), ("h_hot_ret_lin_1T_nr20", "1T"),
                ("h_hot_iso_lin_1T_th60", "1T"), ("h_hot_ret_lin_1T_th60", "1T"),
                ("h_hot_iso_lin_1T_nx48", "1T"), ("h_hot_ret_lin_1T_nx48", "1T"),
                ("h_hot_iso_lin_1T_32xs", "1T"), ("h_hot_ret_lin_1T_32xs", "1T"),
                ("hot_iso_lin_1R", "1R"), ("hot_ret_lin_1R", "1R"),
            ]},
            "nl_runs": {k: summarize_nl(p2_res[k]) for k in (
                "bare_ns_nl_1T", "bare_sf_nl_1T", "bare_ns_nl_st1T", "h_bare_ns_nl_st1T_nx32_d",
                "h_bare_ns_nl_1T_nx48", "h_bare_ns_nl_st1T_nx48", "h_ctrl_ret_ns_1T_nx48",
                "h_bare_ns_nl_1T_32xs", "h_bare_ns_nl_st1T_32xs", "h_ctrl_ret_ns_1T_32xs",
                "ctrl_iso_ns_1T", "ctrl_ret_sf_1T", "ctrl_ret_ns_1T", "ctrl_ret_ns20_1T",
                "all6_ns_st1T", "all6_ns_2T", "all6_ns_1R", "all6_ns_1L",
                "rm10_bare_1T_A04", "rm10_ctrl_sf_A06", "rm10_ctrl_ns_A06", "rm20_ctrl_sf_A06", "rm20_ctrl_ns_A06",
                "h_rm_cav25_bu0", "h_rm_cav25_bu10", "h_rm_cav25_bu20", "h_rm_baf0_bu0", "h_rm_baf0_bu20",
            )},
        },
        "exp4_stochastic_ensemble": {
            "coupled_dt_invariance": dt_pair_summary,
            "geometric_forcing_bias": geom_forcing_bias,
            "free_slip_4seed": ens_stats(sf_ens),
            "noslip_4seed": ens_stats(ns_ens),
            "same_seed_sigma_scaling": same_seed_scaling,
            "extended_modal_sf_s11": summarize_nl(p2_res["h_stoc_sf_s11_ext"]),
            "individual_runs": {k: summarize_nl(p2_res[k]) for k in (
                "stoc_sf_s11", "stoc_sf_s22", "stoc_sf_s33", "stoc_sf_s44",
                "stoc_ns_s11", "stoc_ns_s22", "stoc_ns_s33", "stoc_ns_s44", "stoc_ns_hi_s11",
            )},
        },
    }

    with open(RESULTS_DIR / "exp019_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved hardened metrics -> {RESULTS_DIR / 'exp019_metrics.json'}")

    # -----------------------------------------------------------------------
    # Figure 1: Conical Flame Axial Resolution, Base-Derived Filter & Grid Convergence of 1T/1R
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1), dpi=160)

    ax = axes[0]
    for bkey, nxk, xsk, lbl, col, ls in [
        ("axi_spray_14_ns", 32, 0.0, "$n_x=32$ uniform ($n_{90}=4$, $x_f=0.227$)", "#dc2626", "-"),
        ("axi_48_ns",       48, 0.0, "$n_x=48$ uniform ($n_{90}=5$, $x_f=0.261$)", "#ea580c", "--"),
        ("axi_32xs_ns",     32, 1.5, "$n_x=32$ stretched ($n_{90}=8$, $x_f=0.290$)", "#1d4ed8", "-"),
        ("axi_48xs_ns",     48, 1.5, "$n_x=48$ stretched ($n_{90}=%d$, $x_f=%.3f$)" % (axi_res["axi_48xs_ns"]["n90_ax"], axi_res["axi_48xs_ns"]["x_f"]), "#059669", "-."),
    ]:
        gb = build_3d_geom(nxk, 14, 1, mode="bell_smooth", x_stretch=xsk, eta_stretch=1.6)
        Pb = axi_res[bkey]["prim_axi"]
        Tc = (Pb[4, :, 0] / Pb[0, :, 0]) / T_B
        ax.plot(gb["xc"], Tc, color=col, ls=ls, lw=2.0, label=lbl)
    # Also plot wall temperature for 32xs to show conical Bunsen anchoring
    g_xs = build_3d_geom(32, 14, 1, mode="bell_smooth", x_stretch=1.5, eta_stretch=1.6)
    P_xs = axi_res["axi_32xs_ns"]["prim_axi"]
    ax.plot(g_xs["xc"], (P_xs[4, :, -1] / P_xs[0, :, -1]) / T_B, color="#7c3aed", ls=":", lw=2.0, label=r"Wall BL $T/T_b$ ($x_{\mathrm{wall}}\approx 0.126$)")
    ax.axvline(L_A, color="#64748b", ls=":", lw=1.1)
    ax.set_xlim(0.0, 1.65); ax.set_ylim(0.35, 1.08)
    ax.set_xlabel("Axial coordinate $x$"); ax.set_ylabel(r"Normalized temperature $T / T_b$")
    ax.set_title("(a) Conical Flame Axial Convergence\n(Wall anchor fixed at $x\\approx 0.126$; core shifts $0.24\\to 0.50$)")
    ax.legend(fontsize=7.3, loc="lower right"); ax.grid(alpha=0.25)

    ax = axes[1]
    ws = np.linspace(0.0, 4.0, 400)
    b_ns = axi_res["axi_spray_14_ns"]
    tf = analytic_spray_transfer_function(ws, omega_v=b_ns["om_v_base"], omega_r=b_ns["om_r_base"],
                                          alpha_vap=b_ns["alpha_vap_lin"], alpha_rxn=b_ns["alpha_rxn_lin"])
    ax.plot(ws, np.abs(tf["Hp"]), color="#1d4ed8", lw=2.2,
            label=rf"$|H_p(i\omega)|$ (base $\omega_v={b_ns['om_v_base']:.2f}, \omega_r={b_ns['om_r_base']:.2f}$)")
    ax.plot(ws, np.abs(tf["Hm"]), color="#ea580c", lw=2.2, ls="--", label=r"$|H_m(i\omega)|$ (complete-burnout $H_p(0)=0$)")
    ax.axvline(0.20, color="#dc2626", ls=":", lw=1.2, alpha=0.7, label="Chug band ($\\omega\\approx 0.2$)")
    ax.axvline(1.69, color="#059669", ls=":", lw=1.2, alpha=0.7, label="Stratified $1T$ ($\\omega\\approx 1.69$)")
    ax.set_xlabel(r"Angular frequency $\omega$"); ax.set_ylabel("Transfer-function gain")
    ax.set_title("(b) Base-Derived Two-Stage Filter\n($\\alpha_{\\mathrm{vap}}=1.10, \\alpha_{\\mathrm{rxn}}=3.78$; requires burnout)")
    ax.legend(fontsize=7.3, loc="center right"); ax.grid(alpha=0.25)

    ax = axes[2]
    lm = metrics["exp3_bare_retuning_ranz_marshall"]["lin_modes"]
    modes_c = ["Bare 1T\n32", "Bare 1T\n48", "Bare 1T\n32xs", "Bare 1R\n32", "Bare 1R\n48", "Iso 1T\n48", "Ret 1T\n48", "Ret 1T\n32xs"]
    keys_c = [
        "bare_ns_lin_1T", "h_bare_ns_lin_1T_nx48", "h_bare_ns_lin_1T_32xs",
        "bare_ns_lin_1R", "h_bare_ns_lin_1R_nx48",
        "h_hot_iso_lin_1T_nx48", "h_hot_ret_lin_1T_nx48", "h_hot_ret_lin_1T_32xs",
    ]
    vals_c = [lm[k]["alpha_mode"] for k in keys_c]
    errs_c = [lm[k]["alpha_win_halfspread"] for k in keys_c]
    cols_c = ["#dc2626" if v > 0 else "#1d4ed8" for v in vals_c]
    ax.bar(np.arange(len(modes_c)), vals_c, yerr=errs_c, capsize=3, color=cols_c, width=0.62, ecolor="#334155")
    ax.axhline(0.0, color="#0f172a", lw=1.0)
    ax.set_xticks(np.arange(len(modes_c))); ax.set_xticklabels(modes_c, fontsize=7.3)
    ax.set_ylabel(r"Linear growth / damping rate $\alpha$")
    ax.set_title("(c) Axial Grid Study of Linear Rates\n(Bare $1T/1R$ flip damped at $n_x=48$/32xs; retuning holds)")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp019_spray_bell_anchors.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: k=0 Fast vs Slow Vap Scope, Resolved Bare/Ctrl 1T & Marginal-Cavity RM
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1), dpi=160)

    ax = axes[0]
    for key, lbl, col, ls in [
        ("k0_p25_A12",              "$k_v=0.55, \\psi=0.25, A_0=0.12$", "#2563eb", "-"),
        ("h_k0_kv55_p25_A30",       "$k_v=0.55, \\psi=0.25, A_0=0.30$ (offset)", "#7c3aed", "--"),
        ("h_shift_p06_A04_nx48",    "$k_v=0.55, \\psi=0.06, n_x=48$ (front lock)", "#64748b", ":"),
        ("h_k0_kv15_p06_A30_t220",  "$k_v=0.15, \\psi=0.06, A_0=0.30$", "#ea580c", "-."),
        ("h_k0_kv15_p25_A30_t220",  "$k_v=0.15, \\psi=0.25, A_0=0.30$", "#dc2626", "-"),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["e_ch"], 1e-11), color=col, ls=ls, lw=1.9, label=f"{lbl} (AC={s['ac_k0_pct']:.2f}%)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title("(a) $k=0$ Scope: Fast vs. Slow Vaporization\n($k_v=0.55$ AC-quenched; $k_v=0.15, A_0=0.30$ slow chug)")
    ax.legend(fontsize=6.9, loc="lower left"); ax.grid(alpha=0.25)

    ax = axes[1]
    for key, lbl, col, ls in [
        ("h_bare_ns_nl_st1T_nx32_d", "Bare st1T $n_x=32$ (runaway!)", "#7f1d1d", "-."),
        ("bare_ns_nl_1T",            "Bare 1T $n_x=32$ (under-res.)", "#dc2626", "--"),
        ("h_bare_ns_nl_st1T_nx48",   "Bare st1T $n_x=48$ (decays)",   "#ea580c", "-"),
        ("h_bare_ns_nl_1T_32xs",     "Bare 1T 32xs ($n_{90}=8$, decays)", "#d97706", ":"),
        ("h_ctrl_ret_ns_1T_nx48",    "Retuned 5% $n_x=48$",           "#1d4ed8", "-"),
        ("h_ctrl_ret_ns_1T_32xs",    "Retuned 5% 32xs ($n_{90}=8$)",  "#059669", "--"),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["e_ch"], 1e-11), color=col, ls=ls, lw=1.9, label=f"{lbl} (AC={s['ac_rms_pct']:.2f}%)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title("(b) Axial Resolution Fixes Bare-Bell Runaway\n($n_x=48$ & 32xs bare bombs decay; 5% retuned quenches)")
    ax.legend(fontsize=6.9, loc="lower left"); ax.grid(alpha=0.25)

    ax = axes[2]
    for key, lbl, col, ls in [
        ("h_rm_baf0_bu20",  "Baffles-only (0% cav), $\\beta_u=20$", "#dc2626", "-"),
        ("h_rm_baf0_bu0",   "Baffles-only (0% cav), $\\beta_u=0$",  "#ea580c", "--"),
        ("h_rm_cav25_bu20", "2.5% cavities, $\\beta_u=20$",         "#7c3aed", "-."),
        ("h_rm_cav25_bu0",  "2.5% cavities, $\\beta_u=0$",          "#2563eb", ":"),
        ("rm20_ctrl_ns_A06","5.0% cavities, $\\beta_u=20$",         "#059669", "-"),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["pe_1t"], 1e-13), color=col, ls=ls, lw=1.9, label=f"{lbl} ($1T$ AC={s['ac_1t_pct']:.3f}%)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"$1T$ modal energy $\mathrm{PE}_{1T}(t)$")
    ax.set_title("(c) Cross-Flow Stripping in Marginal Bells\n(Baffles-only: $\\beta_u=20$ weakens decay; no trigger)")
    ax.legend(fontsize=7.0, loc="lower left"); ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp019_k0_fold_ranz_marshall.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 3: 4-Seed Ensemble + t=200, Same-Seed Linear Scaling & Extended Modal Completeness
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1), dpi=160)

    ax = axes[0]
    for i, sd in enumerate((11, 22, 33, 44)):
        dsf = p2_res[f"stoc_sf_s{sd}"]; dns = p2_res[f"stoc_ns_s{sd}"]
        ax.semilogy(dsf["t"], np.maximum(dsf["e_ch"], 1e-8), color="#2563eb", lw=1.1, alpha=0.55, label="Free-slip 4 seeds ($\\sigma=2\\times 10^{-3}$)" if i == 0 else None)
        ax.semilogy(dns["t"], np.maximum(dns["e_ch"], 1e-8), color="#dc2626", lw=1.1, alpha=0.55, label="No-slip 4 seeds ($\\sigma=2\\times 10^{-3}$)" if i == 0 else None)
    dhi = p2_res["h_stoc_ns_hi_s11_t200"]
    ax.semilogy(dhi["t"], np.maximum(dhi["e_ch"], 1e-8), color="#7f1d1d", lw=1.9, ls="--", label="No-slip seed 11 ($\\sigma=4\\times 10^{-3}, t=200$)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title("(a) Broadband Stochastic Ensemble ($t\\leq 200$)\n(No escape, no $k=0$ flip; $dt$-ratio $0.999992$)")
    ax.legend(fontsize=7.2, loc="lower right"); ax.grid(alpha=0.25)

    ax = axes[1]
    sigs_b0 = [0.0005, 0.0020, 0.0040]
    acs_b0 = [same_seed_scaling[k]["ac_rms_pct"] for k in ("sig0005_bu0", "sig0020_bu0", "sig0040_bu0")]
    sigs_b10 = [0.0020, 0.0040]
    acs_b10 = [same_seed_scaling[k]["ac_rms_pct"] for k in ("sig0020_bu10", "sig0040_bu10")]
    ax.plot(np.array(sigs_b0) * 1e3, acs_b0, "o-", color="#1d4ed8", lw=2.2, ms=7, label=r"Seed 11, $\beta_u=0$ (pure $\sigma$)")
    ax.plot(np.array(sigs_b10) * 1e3, acs_b10, "s--", color="#dc2626", lw=1.8, ms=7, mfc="none", label=r"Seed 11, $\beta_u=10$ (invariant)")
    # Linear reference through sigma=0.0005
    s_ref = np.linspace(0.0, 4.2, 50)
    ax.plot(s_ref, s_ref * (acs_b0[0] / 0.5), ":", color="#64748b", lw=1.4, label=r"Exact linear $AC/\sigma = %.0f$" % (acs_b0[0] / 0.0005))
    ax.set_xlabel(r"Forcing amplitude $\sigma \times 10^3$"); ax.set_ylabel("Late dynamic AC RMS (%)")
    ax.set_title("(b) Same-Seed Linear Scaling Audit\n(Unconfounded: $AC/\\sigma$ const $\\pm 4\\%$, $\\beta_u=10$ inert)")
    ax.legend(fontsize=7.4, loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[2]
    ext_sf = metrics["exp4_stochastic_ensemble"]["extended_modal_sf_s11"]
    ext_ns = same_seed_scaling["sig0020_bu10"]  # has full extended basis (11 modes) at sigma=0.0020!
    cats = ["$1T$", "$1T1L$", "$k=0$", "Other\nListed", "Unlisted\n(Flame)"]
    def _buckets(x):
        m1t = 100.0 * x["frac_1t_of_pe"]; m1t1l = 100.0 * x["frac_1t1l_of_pe"]; mk0 = 100.0 * x["frac_k0_of_pe"]
        other = max(0.0, x["listed_pe_pct"] - (m1t + m1t1l + mk0))
        unl = x["unlisted_pe_pct"]
        return [m1t, m1t1l, mk0, other, unl]
    v_sf = _buckets(ext_sf); v_ns = _buckets(ext_ns)
    x_pos = np.arange(len(cats)); w = 0.36
    ax.bar(x_pos - w / 2, v_sf, w, color="#2563eb", label=f"Free-slip (listed={ext_sf['listed_pe_pct']:.0f}%)")
    ax.bar(x_pos + w / 2, v_ns, w, color="#dc2626", label=f"No-slip (listed={ext_ns['listed_pe_pct']:.0f}%)")
    ax.set_xticks(x_pos); ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Share of chamber $\\mathrm{PE}_{\\mathrm{ch}}$ (%)")
    ax.set_ylim(0, max(max(v_sf), max(v_ns)) + 14.0)
    ax.set_title("(c) Extended 11-Mode Completeness (Seed 11)\n(Geom. $1T1L/1T$ forcing boost $= 1.64\\times$; no $k=0$ flip)")
    ax.legend(fontsize=7.3, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp019_stochastic_4seed_spray.png", bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved all 3 hardened figures -> {RESULTS_DIR}")
    print(f"Total wall time: {time.time() - t_start:.1f}s (fresh compute: {fresh_compute_sec:.1f}s)")


if __name__ == "__main__":
    main()
