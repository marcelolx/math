"""Entry 022 (Hardened per Peer Review #19): Non-Isothermal 3D Euler-Euler Spray
(11-Equation C99 Kernel) — Coupled Thermo-Viscous Marble-Temkin-Dobbins Damping,
Smooth Vaporization-Onset Sigmoid & Matched-Z Decomposition, Limiter Audit,
Linearly Unstable k=0 Chugging vs. Retuned-Cavity Stiff-Feed Quench, and Multi-Seed
Long-Horizon Stochastic Ensembles.

Upgrades Entry 020's 10-equation isothermal dilute two-phase Euler-Euler solver to an
11-equation non-isothermal Euler-Euler C99 solver (c_noniso_3d_kernel.c) supporting
three selectable TVD MUSCL limiters (0=van_leer, 1=minmod, 2=van_albada [C^0 at ab=0,
C^inf for ab>0, phi_max=1.207]):
  - Gas phase (6 conserved vars): rho_g, rho_g*u_g, rho_g*v_g, r*rho_g*w_g, E_g, rho_v
    with ideal gas EOS p = (gamma - 1)*(E_g - 0.5*rho_g*|u_g|^2) = rho_g*R*T_g.
  - Dispersed liquid phase (5 conserved vars): rho_l, rho_l*u_l, rho_l*v_l, r*rho_l*w_l,
    and liquid sensible thermal energy rho_l*e_l where e_l = c_l*(T_l - T_in0),
    c_l = kappa_c * c_p.
  - Exact Conserved Thermo-Viscous Interphase Exchange:
      F_d  = (rho_l / tau_d) * (u_l - u_g),
      Q_th = (rho_l * c_l / tau_T) * (T_g - T_l) * (1 + beta_T * slip_reg),
      w_vap = kv * rho_l * (p/P_bar)^alpha_p * (T_g/T_b)^alpha_T * Sh_eff * f_vap(T_l),
      f_vap(T_l) = 1 / (1 + exp(-(T_l - T_boil)/dT_boil))  [smooth vaporization-onset
      sigmoid; f_vap(T_in=0.333) = 0.282 at T_boil=0.38, T_l not wet-bulb clamped].
    Total energy E_tot = E_g + rho_l*e_l + 0.5*rho_l*|u_l|^2 + Q_c*rho_v + H_l0*rho_l
    cancels all interphase drag, heat-transfer, vaporization, and Arrhenius sources identically.
"""

from __future__ import annotations

import hashlib
import json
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
from scipy.special import jv, jvp

SIM_DIR = Path(__file__).resolve().parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import exp019_3d_spray_arrhenius_bell as e19
import exp020_3d_two_phase_euler_euler as e20
import exp021_3d_polydisperse_breakup as e21
from c_noniso_3d_wrapper import LIMITER_MAP, NonIsoCKernel, get_kernel_sha, load_c_noniso_lib
from c_twophase_3d_wrapper import TwoPhaseCKernel

GAMMA = e20.GAMMA
P_BAR = e20.P_BAR
T_B = e20.T_B
RHO_BAR = e20.RHO_BAR
CP = e20.CP
CV = 1.0 / (GAMMA - 1.0)
L_A = e20.L_A
PR = e20.PR
SC = e20.SC
M_C_DEF = e20.M_C_DEF
RE_DEF = e20.RE_DEF
TAU_INJ_DEF = e20.TAU_INJ_DEF
S11, S21, S31, S02 = e20.S11, e20.S21, e20.S31, e20.S02

NI_DEF = dict(
    Theta=2.4,
    Y_l_in=0.55,
    L_vap=0.12,
    kv=0.35,
    Arxn=18.0,
    theta_a=5.0,
    n_rxn=0.6,
    alpha_p=0.3,
    alpha_T=0.5,
    beta_u=0.0,
    eps_u=0.02,
    tau_d=0.55,
    kappa_c=1.5,     # c_l / c_p (liquid heat capacity ratio; c_l = 7.5, typical LOX/RP-1)
    tau_T=0.55,      # droplet thermal relaxation time scale
    beta_T=0.0,      # convective Nusselt slip enhancement (0 baseline; 10 in Exp 4)
    heatup_gate=0,   # 0 = pure sensible heat sink, 1 = Priem-Heidmann boiling gate f_heat(T_l)
    T_boil=0.38,     # droplet boiling/rapid-evap transition temperature (lit sweet spot; blowout cliff in (0.45, 0.48))
    dT_boil=0.05,    # smooth sigmoid width
    limiter="van_leer",
)

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path.home() / ".cache" / "marcelolx-math" / "exp022"


def ni_energy_params(sp: dict) -> tuple[float, float, float, float]:
    T_in = T_B / float(sp["Theta"])
    Y_l_in = float(sp["Y_l_in"])
    L_vap = float(sp["L_vap"])
    Q_c = (CP * (T_B - T_in) / Y_l_in + L_vap) if Y_l_in > 1e-12 else 0.0
    H_l_const = Q_c - L_vap + CP * T_in
    return T_in, Q_c, L_vap, H_l_const


def marble_thermoviscous_root(
    k: float, Z: float, tau_v: float, kappa_c: float, tau_T: float, c_g: float = 1.0
) -> tuple[float, float]:
    """Exact Marble (1970) / Temkin-Dobbins (1966) coupled thermo-viscous quartic root (alpha, omega).

    Solves:
      s^2 * (1 + Z + s*tau_v) * (1 + gamma*Z*kappa_c + s*tau_T)
      + k^2*c_g^2 * (1 + s*tau_v) * (1 + Z*kappa_c + s*tau_T) = 0
    """
    if Z <= 0.0:
        return 0.0, float(k * c_g)
    has_v = np.isfinite(tau_v) and tau_v > 0.0 and tau_v < 1e5
    has_t = (kappa_c > 0.0) and np.isfinite(tau_T) and tau_T > 0.0 and tau_T < 1e5
    k2c2 = (k * c_g) ** 2
    km = Z * kappa_c
    if not has_v and not has_t:
        return 0.0, float(k * c_g)
    if has_v and not has_t:
        return e20.marble_cubic_root(k, Z, tau_v, c_g)
    if not has_v and has_t:
        # Pure thermal relaxation cubic (tau_v -> inf):
        # tau_T*s^3 + (1 + gamma*km)*s^2 + k2c2*tau_T*s + k2c2*(1 + km) = 0
        roots = np.roots([tau_T, 1.0 + GAMMA * km, k2c2 * tau_T, k2c2 * (1.0 + km)])
        osc = roots[np.argmax(np.abs(roots.imag))]
        return float(osc.real), float(abs(osc.imag))
    coeffs = [
        tau_v * tau_T,
        (1.0 + Z) * tau_T + (1.0 + GAMMA * km) * tau_v,
        (1.0 + Z) * (1.0 + GAMMA * km) + k2c2 * tau_v * tau_T,
        k2c2 * (tau_T + (1.0 + km) * tau_v),
        k2c2 * (1.0 + km),
    ]
    roots = np.roots(coeffs)
    osc = roots[np.argmax(np.abs(roots.imag))]
    return float(osc.real), float(abs(osc.imag))


def to_Q11(P: np.ndarray, g: dict) -> np.ndarray:
    V = g["V"]
    rb = g["r_bar"]
    return np.ascontiguousarray(np.stack([
        V * P[0], V * P[0] * P[1], V * P[0] * P[2], V * rb * P[0] * P[3],
        V * (P[4] / (GAMMA - 1.0) + 0.5 * P[0] * (P[1] ** 2 + P[2] ** 2 + P[3] ** 2)),
        V * P[0] * P[5],
        V * P[6], V * P[6] * P[7], V * P[6] * P[8], V * rb * P[6] * P[9],
        V * P[6] * P[10],
    ], axis=0), dtype=np.float64)


def from_Q11(Q: np.ndarray, g: dict, sp: dict) -> np.ndarray:
    V = g["V"]
    rb = g["r_bar"]
    eps = 1e-12
    c_l = float(sp.get("kappa_c", 0.0)) * CP
    T_in = T_B / float(sp["Theta"])
    rg = np.maximum(Q[0] / V, 1e-10)
    ug = Q[1] / (V * rg)
    vg = Q[2] / (V * rg)
    wg = Q[3] / (V * rb * rg)
    p = np.maximum((GAMMA - 1.0) * (Q[4] / V - 0.5 * rg * (ug * ug + vg * vg + wg * wg)), 1e-10)
    yvg = np.clip(Q[5] / (V * rg), 0.0, 1.0)
    Tg = p / rg
    rl = np.maximum(Q[6] / V, 0.0)
    ul = (Q[7] / V + eps * ug) / (rl + eps)
    vl = (Q[8] / V + eps * vg) / (rl + eps)
    wl = (Q[9] / (V * rb) + eps * wg) / (rl + eps)
    el = (Q[10] / V + eps * c_l * (Tg - T_in)) / (rl + eps) if c_l > 0.0 else np.zeros_like(rl)
    return np.stack([rg, ug, vg, wg, p, yvg, rl, ul, vl, wl, el], axis=0)


def conserved_invariants_11(Q: np.ndarray, g: dict, sp: dict) -> tuple[float, float, float]:
    V = g["V"]
    rb = g["r_bar"]
    _, Q_c, _, H_l_const = ni_energy_params(sp)
    mass = float(np.sum(Q[0] + Q[6]))
    ang = float(np.sum(Q[3] + Q[9]))
    rl = np.maximum(Q[6] / V, 0.0)
    ul = np.where(rl > 1e-12, Q[7] / np.maximum(Q[6], 1e-30), 0.0)
    vl = np.where(rl > 1e-12, Q[8] / np.maximum(Q[6], 1e-30), 0.0)
    wl = np.where(rl > 1e-12, Q[9] / np.maximum(Q[6] * rb, 1e-30), 0.0)
    ke_l = 0.5 * Q[6] * (ul * ul + vl * vl + wl * wl)
    E_tot = float(np.sum(Q[4] + Q[10] + ke_l + Q_c * Q[5] + H_l_const * Q[6]))
    return mass, ang, E_tot


def relax_axi_ni_base(
    nx: int,
    nr: int,
    x_stretch: float = 1.5,
    Re: float = RE_DEF,
    outer_wall_noslip: bool = True,
    sp_override: dict | None = None,
    t_max: float = 500.0,
    rhs_tol: float = 1e-10,
) -> dict:
    """Relax exact axisymmetric 11-eq smooth-bell base using global-dt C99 RK2."""
    sp = dict(NI_DEF)
    if sp_override:
        sp.update(sp_override)
    T_in, Q_c, L_vap, _ = ni_energy_params(sp)
    Y_l_in = float(sp["Y_l_in"])
    c_l = float(sp["kappa_c"]) * CP
    mu = (1.0 / Re) if np.isfinite(Re) and Re > 0.0 else 0.0
    k_th = CP * mu / PR
    D_v = mu / SC

    gb = e19.build_3d_geom(nx, nr, 1, M_c=M_C_DEF, mode="bell_smooth", x_stretch=x_stretch)
    V = gb["V"]
    xc = gb["xc"][:, None, None]
    Rm = gb["Rm"][:, None, None]

    is_cold = (float(sp["kv"]) == 0.0 and float(sp["Arxn"]) == 0.0)
    if is_cold:
        Tg = np.full_like(xc, T_in)
        rg = P_BAR / Tg
        Z_in = Y_l_in / max(1.0 - Y_l_in, 1e-6)
        rl = Z_in * rg
        ug = ((1.0 - Y_l_in) * M_C_DEF) / (rg * Rm * Rm)
        ul = ug.copy()
        el0 = np.zeros_like(rl)
    else:
        s = np.clip(xc / 0.45, 0.0, 1.0)
        Tg = T_in * (1.0 - s) + T_B * s
        rg = P_BAR / Tg
        yl = Y_l_in * np.exp(-xc / 0.35)
        rl = rg * (yl / np.maximum(1.0 - yl, 1e-4))
        ug = ((1.0 - yl) * M_C_DEF) / (rg * Rm * Rm)
        ul = np.where(rl > 1e-12, (yl * M_C_DEF) / np.maximum(rl * Rm * Rm, 1e-12), ug)
        el0 = c_l * (Tg - T_in) * 0.6 if c_l > 0.0 else np.zeros_like(rl)

    P0 = np.zeros((11, nx, nr, 1), dtype=np.float64)
    P0[0] = rg; P0[1] = ug; P0[4] = P_BAR
    P0[5] = 0.0 if is_cold else (0.04 * np.exp(-((xc - 0.22) / 0.15) ** 2))
    P0[6] = rl; P0[7] = ul; P0[10] = el0
    Q = to_Q11(P0, gb)

    dn_w = 0.5 * gb["Rm"] * gb["deta_c"][-1]
    ker = NonIsoCKernel(
        nx, nr, 1, "bell_smooth", "base", outer_wall_noslip, False, False, False, False, False,
        [], False, False, 0, M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap,
        1e30, TAU_INJ_DEF, P_BAR, float(np.sum(gb["dA_in"])), 0.24, 0.0, 1e30,
        gb, dn_w[:, None], np.full((nr, 1), P_BAR),
        np.zeros((nx, nr, 2), dtype=np.uint8), np.zeros((nx, nr, 3), dtype=np.uint8),
        None, None,
    )
    t_now = 0.0
    rhs_max = 1.0
    while t_now < t_max - 1e-9:
        t_next = min(t_now + 25.0, t_max)
        ker.advance_block(Q, M_C_DEF, t_now, t_next, -1.0, 500000, None, False,
                          np.ones(3), np.zeros(3), 1e9, np.zeros(2))
        t_now = t_next
        res, _, _, _, _ = ker.compute_rhs(Q, M_C_DEF)
        rmat = np.abs(res / V[None])
        rmat[3] = 0.0; rmat[9] = 0.0
        rhs_max = float(np.max(rmat))
        if rhs_max < rhs_tol and t_now >= 120.0:
            break
    ker.close()

    P = from_Q11(Q, gb, sp)
    ch = gb["xc"] <= L_A
    rg_, ug_, vg_, _, p_, yvg_, rl_, ul_, vl_, _, el_ = [P[k] for k in range(11)]
    Tg_ = p_ / rg_
    Tl_ = (T_in + el_ / c_l) if c_l > 0.0 else np.full_like(Tg_, T_in)
    w_rxn = e20.eval_tp_rxn_rate(rg_, p_, Tg_, yvg_, sp)
    q_ax = np.sum((Q_c * w_rxn)[ch] * V[ch], axis=(1, 2))
    q_sum = float(np.sum(q_ax))
    x_f = float(np.sum(gb["xc"][ch] * q_ax) / max(q_sum, 1e-30)) if q_sum > 1e-20 else 0.0
    cum = np.cumsum(q_ax) / max(q_sum, 1e-30) if q_sum > 1e-20 else np.zeros_like(q_ax)
    n90 = int(np.sum((cum >= 0.05) & (cum <= 0.95))) + 1 if q_sum > 1e-20 else 0
    # Mass-weighted axial liquid temperature profile & boiling-onset distance x_boil
    rl_ax = np.sum(rl_[ch] * V[ch], axis=(1, 2))
    Tl_ax = np.sum((rl_ * Tl_)[ch] * V[ch], axis=(1, 2)) / np.maximum(rl_ax, 1e-30)
    T_boil = float(sp["T_boil"])
    idx_b = np.where((rl_ax > 1e-6 * np.max(rl_ax)) & (Tl_ax >= T_boil))[0]
    x_boil = float(gb["xc"][ch][idx_b[0]]) if len(idx_b) > 0 else float(L_A)
    i_end = int(np.where(ch)[0][-1])
    Z_ch = float(np.sum(rl_[ch] * V[ch]) / np.sum(rg_[ch] * V[ch]))
    rl_exit_frac = float(rl_ax[-1] / max(rl_ax[0], 1e-30)) if rl_ax[0] > 1e-12 else 0.0
    return {
        "P_axi": P[:, :, :, 0],
        "nx": nx, "nr": nr, "x_stretch": x_stretch, "Re": Re, "sp": sp,
        "t_final": t_now, "rhs_max": rhs_max,
        "x_f": x_f, "n90": n90, "x_boil": x_boil,
        "Tl_ax": [float(v) for v in Tl_ax],
        "Tg_ax": [float(v) for v in (np.sum((rg_ * Tg_)[ch] * V[ch], axis=(1, 2)) / np.sum(rg_[ch] * V[ch], axis=(1, 2)))],
        "xc_ch": [float(v) for v in gb["xc"][ch]],
        "p_ch_mean": float(np.sum(p_[ch] * V[ch]) / np.sum(V[ch])),
        "T_core_end": float(np.mean(Tg_[i_end, : max(nr // 2, 1), 0])),
        "Z_ch": Z_ch, "rl_exit_frac": rl_exit_frac,
    }


def simulate_3d_ni_ns(
    nx: int = 48,
    nr: int = 14,
    nth: int = 40,
    mode: str = "bell_smooth",
    x_stretch: float = 1.5,
    Re: float = RE_DEF,
    outer_wall_noslip: bool = True,
    sp_override: dict | None = None,
    prim_base: np.ndarray | None = None,
    init_type: str = "spin_1T",
    A0: float = 1e-4,
    t_end: float = 20.0,
    dt_samp: float = 0.20,
    cfl: float = 0.24,
    fixed_dt: float | None = None,
    n_baffles: int = 0,
    baffle_noslip: bool = True,
    cav_spec: list[dict] | None = None,
    feed_psi: float = np.inf,
    feed_nl: bool = True,
    feed_check_valve: bool = True,
    noise_spec: dict | None = None,
    track_open_budget: bool = False,
) -> dict:
    """Run a 3D 11-equation non-isothermal Euler-Euler simulation via C99 kernel."""
    sp = dict(NI_DEF)
    if sp_override:
        sp.update(sp_override)
    T_in, Q_c, L_vap, _ = ni_energy_params(sp)
    c_l = float(sp["kappa_c"]) * CP
    mu = (1.0 / Re) if np.isfinite(Re) and Re > 0.0 else 0.0
    k_th = CP * mu / PR
    D_v = mu / SC

    g = e19.build_3d_geom(nx, nr, nth, M_c=M_C_DEF, mode=mode, x_stretch=x_stretch)
    V = g["V"]
    xc, etac, thc = g["xc"], g["etac"], g["thc"]
    ch = xc <= L_A
    V_ch = V[ch]
    V_ch_tot = float(np.sum(V_ch)) * nth
    r_3d = g["r_bar"]
    th_3d = thc[None, None, :]
    R_in = float(g["Rm"][0])

    if prim_base is not None:
        P0 = np.broadcast_to(prim_base[:, :, :, None], (11, nx, nr, nth)).copy()
    else:
        P0 = np.zeros((11, nx, nr, nth), dtype=np.float64)
        Z_q = float(sp["Y_l_in"]) / max(1.0 - float(sp["Y_l_in"]), 1e-6)
        P0[0] = RHO_BAR
        P0[4] = P_BAR
        P0[6] = Z_q * RHO_BAR
        if c_l > 0.0:
            P0[10] = c_l * (P_BAR / RHO_BAR - T_in)

    p_base = P0[4].copy()
    rg_base = P0[0].copy()
    p_in_base = p_base[0].copy()
    p_face_base = float(np.sum(p_in_base * g["dA_in"]) / np.sum(g["dA_in"]))

    # Acoustic modal basis
    j1_r = jv(1, S11 * etac)
    j02_r = jv(0, S02 * etac)
    j1_max = float(np.max(np.abs(j1_r)))
    j02_max = float(np.max(np.abs(j02_r)))
    proj_1T_c = np.broadcast_to((j1_r / j1_max)[None, :, None] * np.cos(th_3d), (nx, nr, nth))
    proj_1T_s = np.broadcast_to((j1_r / j1_max)[None, :, None] * np.sin(th_3d), (nx, nr, nth))
    proj_1R = np.broadcast_to((j02_r / j02_max)[None, :, None], (nx, nr, nth))
    n1T = float(np.sum((proj_1T_c[ch] ** 2) * V_ch))
    n1R = float(np.sum((proj_1R[ch] ** 2) * V_ch))

    # Apply initial perturbation
    P = P0.copy()
    if A0 != 0.0 and init_type != "none":
        c0 = np.sqrt(GAMMA * P0[4] / P0[0])
        if init_type == "spin_1T":
            phi = (j1_r / j1_max)[None, :, None] * np.cos(th_3d)
            dphi_dr = (S11 * jvp(1, S11 * etac) / (j1_max * np.maximum(g["Rm"][:, None], 1e-6)))[:, :, None] * np.cos(th_3d)
            dphi_dt = -(j1_r / j1_max)[None, :, None] * np.sin(th_3d) / np.maximum(r_3d, 1e-4)
            dp = A0 * P0[4] * phi
            P[4] += dp
            P[0] += dp / (c0 * c0)
            # Spinning velocity phase (traveling +theta)
            P[2] += A0 * (P0[4] / (P0[0] * c0)) * (-(S11 * jvp(1, S11 * etac) / (j1_max * g["Rm"][:, None]))[:, :, None] * np.sin(th_3d)) / (S11 / R_in)
            P[3] += A0 * (P0[4] / (P0[0] * c0)) * ((j1_r / j1_max)[None, :, None] * np.cos(th_3d) / np.maximum(r_3d, 1e-4)) / (S11 / R_in)
            _ = (dphi_dr, dphi_dt)
        elif init_type == "stand_1T":
            phi = (j1_r / j1_max)[None, :, None] * np.cos(th_3d)
            dp = A0 * P0[4] * phi
            P[4] += dp
            P[0] += dp / (c0 * c0)
        elif init_type == "mode_1R":
            phi = (j02_r / j02_max)[None, :, None] * np.ones((nx, 1, nth))
            dp = A0 * P0[4] * phi
            P[4] += dp
            P[0] += dp / (c0 * c0)
        elif init_type == "bulk_k0":
            wx = np.where(xc <= L_A, 1.0, np.exp(-((xc - L_A) / 0.15) ** 2))[:, None, None]
            dp = A0 * P0[4] * wx
            P[4] += dp
            P[0] += dp / (c0 * c0)

    Q = to_Q11(P, g)
    b_th, b_sz = e21.build_baffle_masks(g, n_baffles)
    cavs = e21.build_cavities(g, cav_spec)
    dn_w = 0.5 * g["Rm"] * g["deta_c"][-1]
    has_feed = bool(np.isfinite(feed_psi) and feed_psi < 1e12)

    has_noise = noise_spec is not None and float(noise_spec.get("sigma", 0.0)) > 0.0
    noise_sigma = float(noise_spec.get("sigma", 0.0)) if has_noise else 0.0
    noise_t_off = float(noise_spec.get("t_off", 1e30)) if has_noise else 1e30
    wf_noise = None
    noise_basis = None
    if has_noise:
        wf_1d = np.exp(-0.5 * ((xc - 0.30) / 0.18) ** 2) * (xc <= L_A)
        wf_1d = wf_1d / max(float(np.sum(wf_1d * g["dx_c"])), 1e-12)
        wf_noise = np.broadcast_to(wf_1d[:, None, None], (nx, nr, nth)).copy()
        j2_r = jv(2, S21 * etac)
        j2_r = j2_r / max(float(np.max(np.abs(j2_r))), 1e-12)
        raw_b = np.stack([
            np.ones((nr, nth)),
            (j1_r / j1_max)[:, None] * np.cos(thc[None, :]),
            (j1_r / j1_max)[:, None] * np.sin(thc[None, :]),
            j2_r[:, None] * np.cos(2.0 * thc[None, :]),
            j2_r[:, None] * np.sin(2.0 * thc[None, :]),
            np.broadcast_to((j02_r / j02_max)[:, None], (nr, nth)),
        ], axis=0)
        dA = g["dA_in"]
        A_tot = float(np.sum(dA))
        noise_basis = np.zeros_like(raw_b)
        for m in range(6):
            nrm = np.sqrt(float(np.sum((raw_b[m] ** 2) * dA)) / A_tot)
            noise_basis[m] = raw_b[m] / max(nrm, 1e-12)

    ker = NonIsoCKernel(
        nx, nr, nth, mode, "quiescent" if mode == "closed" else "base",
        outer_wall_noslip, n_baffles > 0, baffle_noslip, has_feed, feed_nl, feed_check_valve,
        cavs, has_noise, track_open_budget, 0,
        M_C_DEF if mode != "closed" else 0.0, mu, k_th, D_v,
        sp, Q_c, L_vap,
        float(feed_psi) if has_feed else 1e30, TAU_INJ_DEF, p_face_base, float(np.sum(g["dA_in"])),
        cfl, noise_sigma, noise_t_off,
        g, dn_w[:, None], p_in_base, b_th, b_sz, wf_noise, noise_basis,
    )

    init_m, init_L, init_E = conserved_invariants_11(Q, g, sp)
    init_inv = np.array([init_m, init_L, init_E], dtype=np.float64)
    max_cons = np.zeros(3, dtype=np.float64)
    cum_open_flux = np.zeros(2, dtype=np.float64)
    min_sp = 1e9
    m_inj = M_C_DEF if mode != "closed" else 0.0

    # Pre-build Brownian increments if coupled-path dW provided or seeded
    use_dW = bool(has_noise and noise_spec.get("dW_seq") is not None)
    dW_seq = noise_spec.get("dW_seq") if use_dW else None
    rng = np.random.default_rng(int(noise_spec.get("seed", 11))) if (has_noise and not use_dW) else None

    ts, p_rms_l, p_max_l, c1t_l, s1t_l, a1r_l, p_mean_l, Tl_ch_l, Tg_ch_l = [], [], [], [], [], [], [], [], []
    t_now = 0.0
    step_idx = 0
    total_steps = 0

    def sample(t_val: float):
        Pc = from_Q11(Q, g, sp)
        p_c = Pc[4]
        dp = p_c - p_base
        dp_ch = dp[ch]
        rms_pct = 100.0 * float(np.sqrt(np.sum((dp_ch ** 2) * V_ch) / V_ch_tot)) / P_BAR
        pmax_r = float(np.max(p_c[ch])) / P_BAR
        c1t = float(np.sum(dp_ch * proj_1T_c[ch] * V_ch) / n1T) / P_BAR
        s1t = float(np.sum(dp_ch * proj_1T_s[ch] * V_ch) / n1T) / P_BAR
        a1r = float(np.sum(dp_ch * proj_1R[ch] * V_ch) / n1R) / P_BAR
        pmean = 100.0 * float(np.sum(dp_ch * V_ch) / V_ch_tot) / P_BAR
        rl_c = Pc[6][ch]
        Tg_c = (Pc[4] / Pc[0])[ch]
        Tl_c = (T_in + Pc[10][ch] / c_l) if c_l > 0.0 else np.full_like(Tg_c, T_in)
        rl_sum = float(np.sum(rl_c * V_ch))
        Tl_m = float(np.sum(rl_c * Tl_c * V_ch) / rl_sum) if rl_sum > 1e-12 else float(T_in)
        Tg_m = float(np.sum(Pc[0][ch] * Tg_c * V_ch) / np.sum(Pc[0][ch] * V_ch))
        ts.append(t_val); p_rms_l.append(rms_pct); p_max_l.append(pmax_r)
        c1t_l.append(c1t); s1t_l.append(s1t); a1r_l.append(a1r); p_mean_l.append(pmean)
        Tl_ch_l.append(Tl_m); Tg_ch_l.append(Tg_m)

    sample(0.0)
    while t_now < t_end - 1e-11:
        t_tgt = min(t_now + dt_samp, t_end)
        if has_noise:
            if use_dW:
                n_est = max(1, int(round((t_tgt - t_now) / fixed_dt)))
                xi_blk = np.ascontiguousarray(dW_seq[step_idx : step_idx + n_est], dtype=np.float64)
                st, m_inj, t_now, min_sp, _ = ker.advance_block(
                    Q, m_inj, t_now, t_tgt, float(fixed_dt), n_est, xi_blk, True,
                    init_inv, max_cons, min_sp, cum_open_flux,
                )
                step_idx += st; total_steps += st
            else:
                # Generate small chunk of normals per block
                while t_now < t_tgt - 1e-11:
                    n_chunk = 32
                    xi_blk = np.ascontiguousarray(rng.standard_normal((n_chunk, 6)), dtype=np.float64)
                    st, m_inj, t_now, min_sp, _ = ker.advance_block(
                        Q, m_inj, t_now, t_tgt, float(fixed_dt) if fixed_dt else -1.0, n_chunk, xi_blk, False,
                        init_inv, max_cons, min_sp, cum_open_flux,
                    )
                    total_steps += st
                    if st == 0:
                        break
        else:
            st, m_inj, t_now, min_sp, _ = ker.advance_block(
                Q, m_inj, t_now, t_tgt, float(fixed_dt) if fixed_dt else -1.0, 200000, None, False,
                init_inv, max_cons, min_sp, cum_open_flux,
            )
            total_steps += st
        sample(t_now)

    ker.close()
    ts_a = np.array(ts); p_rms_a = np.array(p_rms_l); p_max_a = np.array(p_max_l)
    c1t_a = np.array(c1t_l); s1t_a = np.array(s1t_l); a1r_a = np.array(a1r_l)
    amp_1T = np.hypot(c1t_a, s1t_a)

    # Windowed late diagnostics
    w_late = (ts_a >= max(t_end - 10.0, 0.5 * t_end)) & (ts_a <= t_end + 1e-9)
    w_35_45 = (ts_a >= 35.0) & (ts_a <= 45.0)
    p_rms_late = float(np.mean(p_rms_a[w_late])) if np.any(w_late) else float(p_rms_a[-1])
    p_rms_35_45 = float(np.mean(p_rms_a[w_35_45])) if np.any(w_35_45) else p_rms_late
    p_rms_late_max = float(np.max(p_rms_a[w_late])) if np.any(w_late) else float(p_rms_a[-1])

    # Linear fits (consistent env, cos, pk, r2)
    fit_lo = 3.0 if t_end >= 12.0 else 0.25 * t_end
    fit_hi = min(t_end - 0.5, 16.0 if t_end >= 16.0 else 0.92 * t_end)
    m_fit = (ts_a >= fit_lo) & (ts_a <= fit_hi)
    fit_1T, fit_1R = {}, {}
    if np.sum(m_fit) >= 12:
        t_f = ts_a[m_fit]
        a_env_1T = float(np.polyfit(t_f, np.log(np.maximum(amp_1T[m_fit], 1e-16)), 1)[0])
        a_cos_1T, w_1T, r2_1T = e21.fit_damped_cos(t_f, c1t_a[m_fit])
        a_pk_1T = e21.fit_sliding_peak_decay(ts_a, c1t_a, fit_lo, fit_hi, win=2.6)
        fit_1T = {"alpha_env": a_env_1T, "alpha_cos": a_cos_1T, "omega": w_1T, "r2": r2_1T, "alpha_pk": a_pk_1T}
        a_cos_1R, w_1R, r2_1R = e21.fit_damped_cos(t_f, a1r_a[m_fit])
        a_pk_1R = e21.fit_sliding_peak_decay(ts_a, a1r_a, fit_lo, fit_hi, win=1.8)
        fit_1R = {"alpha_cos": a_cos_1R, "omega": w_1R, "r2": r2_1R, "alpha_pk": a_pk_1R}

    # Open-domain conservation budget
    fin_m, fin_L, fin_E = conserved_invariants_11(Q, g, sp)
    open_m_err = abs((fin_m - init_m) - cum_open_flux[0]) / max(abs(init_m), 1.0) if track_open_budget else 0.0
    open_E_err = abs((fin_E - init_E) - cum_open_flux[1]) / max(abs(init_E), 1.0) if track_open_budget else 0.0

    return {
        "ts": ts_a, "p_rms": p_rms_a, "p_max": p_max_a,
        "c1t": c1t_a, "s1t": s1t_a, "a1r": a1r_a, "amp_1T": amp_1T,
        "p_mean": np.array(p_mean_l), "Tl_ch": np.array(Tl_ch_l), "Tg_ch": np.array(Tg_ch_l),
        "p_end": float(p_rms_a[-1]), "p_rms_late": p_rms_late, "p_rms_35_45": p_rms_35_45,
        "p_rms_late_max": p_rms_late_max, "p_max_global": float(np.max(p_max_a)),
        "Tl_ch_end": float(Tl_ch_l[-1]), "Tg_ch_end": float(Tg_ch_l[-1]),
        "fit_1T": fit_1T, "fit_1R": fit_1R,
        "max_cons": [float(v) for v in max_cons], "min_species": float(min_sp),
        "open_m_err": float(open_m_err), "open_E_err": float(open_E_err),
        "steps": int(total_steps),
    }


_SCRIPT_SHA_CACHE: str | None = None


def get_script_sha() -> str:
    """Hash all Python driver/helper files so diagnostic or solver edits invalidate stale caches."""
    global _SCRIPT_SHA_CACHE
    if _SCRIPT_SHA_CACHE is None:
        h = hashlib.sha256()
        for fname in (
            "exp022_3d_nonisothermal_spray.py",
            "c_noniso_3d_wrapper.py",
            "exp021_3d_polydisperse_breakup.py",
            "exp020_3d_two_phase_euler_euler.py",
            "exp019_3d_spray_arrhenius_bell.py",
        ):
            p = SIM_DIR / fname
            if p.exists():
                h.update(p.read_bytes())
        _SCRIPT_SHA_CACHE = h.hexdigest()[:12]
    return _SCRIPT_SHA_CACHE


def _cache_key(prefix: str, spec: dict) -> Path:
    payload = json.dumps(
        {"sha": get_kernel_sha(), "py_sha": get_script_sha(), "prefix": prefix, "spec": spec},
        sort_keys=True,
    )
    h = hashlib.sha256(payload.encode()).hexdigest()[:16]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{prefix}_{h}.pkl"


def fit_damped_cos_offset(ts: np.ndarray, ys: np.ndarray) -> tuple[float, float, float, float]:
    """Offset-aware damped-cosine fit: y(t) = c0 + A * exp(alpha * (t - t0)) * cos(omega * (t - t0) + phi)."""
    t0 = ts - ts[0]
    dt = float(np.mean(np.diff(t0)))
    c0_init = float(np.mean(ys))
    yc = ys - c0_init
    fft_v = np.abs(np.fft.rfft(yc))
    freqs = np.fft.rfftfreq(len(yc), dt) * 2.0 * np.pi
    w0 = float(freqs[np.argmax(fft_v[1:]) + 1]) if len(fft_v) > 2 else 0.13
    A0 = max(float(np.max(np.abs(yc))), 1e-12)
    sol = least_squares(
        lambda p: p[0] + p[1] * np.exp(p[2] * t0) * np.cos(p[3] * t0 + p[4]) - ys,
        [c0_init, A0, -0.005, max(w0, 0.04), 0.0],
        max_nfev=800,
    )
    c0, _, a, w, _ = sol.x
    denom = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - float(np.sum(sol.fun ** 2)) / max(denom, 1e-30)
    return float(a), float(abs(w)), float(c0), float(r2)


def fit_k0_multiwindow(ts: np.ndarray, p_mean: np.ndarray) -> dict:
    """Multi-window offset-aware k=0 eigenvalue fit over >= 2.5-3.4 oscillation periods."""
    wins = [(20.0, 140.0), (30.0, 150.0), (40.0, 160.0), (20.0, 160.0)]
    per_win = {}
    alphas, omegas, r2s = [], [], []
    for t_lo, t_hi in wins:
        m = (ts >= t_lo) & (ts <= t_hi)
        if np.sum(m) >= 20:
            a, w, c0, r2 = fit_damped_cos_offset(ts[m], p_mean[m])
            per_win[f"{int(t_lo)}_{int(t_hi)}"] = {"alpha": a, "omega": w, "c0": c0, "r2": r2}
            alphas.append(a); omegas.append(w); r2s.append(r2)
    w_full = per_win.get("20_160", list(per_win.values())[-1])
    return {
        "alpha_full": w_full["alpha"], "omega_full": w_full["omega"], "r2_full": w_full["r2"],
        "alpha_min": float(min(alphas)), "alpha_max": float(max(alphas)),
        "omega_min": float(min(omegas)), "omega_max": float(max(omegas)),
        "r2_min": float(min(r2s)), "windows": per_win,
    }


def peak_trend_20(ts: np.ndarray, y: np.ndarray) -> list[float]:
    """Peak |y| in consecutive 20-time-unit bins across the simulation horizon."""
    t_max = float(ts[-1])
    out = []
    t0 = 0.0
    while t0 < t_max - 1e-6:
        m = (ts >= t0) & (ts <= t0 + 20.0 + 1e-9)
        if np.any(m):
            out.append(float(np.max(np.abs(y[m]))))
        t0 += 20.0
    return out


def compute_local_quartic_passive_1T(base: dict) -> dict:
    """Evaluate 1T-acoustic-energy-weighted (J1^2 * V) local Z and passive Marble-Temkin-Dobbins
    damping across the chamber (x <= L_a) from the exact axisymmetric base."""
    nx, nr = int(base["nx"]), int(base["nr"])
    gb = e19.build_3d_geom(nx, nr, 1, M_c=M_C_DEF, mode="bell_smooth", x_stretch=float(base["x_stretch"]))
    P = base["P_axi"]
    sp = base["sp"]
    ch = gb["xc"] <= L_A
    V = gb["V"][ch, :, 0]
    etac = gb["etac"]
    j1_sq = (jv(1, S11 * etac) ** 2)[None, :]
    W = V * j1_sq
    W_tot = float(np.sum(W))
    rg = np.maximum(P[0, ch, :], 1e-10)
    p = np.maximum(P[4, ch, :], 1e-10)
    rl = np.maximum(P[6, ch, :], 0.0)
    Z_loc = rl / rg
    cg_loc = np.sqrt(GAMMA * p / rg)
    Rm_ch = gb["Rm"][ch][:, None]
    k_loc = S11 / np.maximum(Rm_ch, 1e-6)
    tv = float(sp["tau_d"]) if float(sp["tau_d"]) > 0.0 else 1e9
    kc = float(sp.get("kappa_c", 0.0))
    tT = float(sp.get("tau_T", 0.55)) if kc > 0.0 else 1e9
    a_loc = np.zeros_like(Z_loc)
    w_loc = np.zeros_like(Z_loc)
    for ii in range(Z_loc.shape[0]):
        for jj in range(Z_loc.shape[1]):
            a_loc[ii, jj], w_loc[ii, jj] = marble_thermoviscous_root(
                float(k_loc[ii, 0]), float(Z_loc[ii, jj]), tv, kc, tT, float(cg_loc[ii, jj])
            )
    return {
        "Z_1T_weighted": float(np.sum(W * Z_loc) / W_tot),
        "alpha_passive_local": float(np.sum(W * a_loc) / W_tot),
        "omega_passive_local": float(np.sum(W * w_loc) / W_tot),
    }


def _run_base_job(job: tuple[str, dict]) -> tuple[str, dict]:
    name, cfg = job
    kp = _cache_key(f"base_{name}", cfg)
    if kp.exists():
        with open(kp, "rb") as f:
            return name, pickle.load(f)
    res = relax_axi_ni_base(**cfg)
    with open(kp, "wb") as f:
        pickle.dump(res, f)
    return name, res


def _run_sim_job(job: tuple[str, dict, np.ndarray | None, dict]) -> tuple[str, dict]:
    name, cfg, prim_base, key_extra = job
    kp = _cache_key(f"sim_{name}", {"cfg": cfg, "extra": key_extra})
    if kp.exists():
        with open(kp, "rb") as f:
            return name, pickle.load(f)
    res = simulate_3d_ni_ns(**cfg, prim_base=prim_base)
    with open(kp, "wb") as f:
        pickle.dump(res, f)
    return name, res


def run_exp1_verification() -> dict:
    """Exp 1: 11->10 parity, pure-NumPy 11-eq source parity, O(dt^2) energy, uniform T_l,
    rigid rotation, wavy-duct invariants, and Coupled Thermo-Viscous Marble Quartic Benchmark."""
    print("[Exp 1] Running 11-eq parity, active non-isothermal conservation, rigid-rot & Marble thermo-viscous quartic...")
    out = {}

    # 1A. 11 -> 10 bit-exact reduction parity
    g12 = e19.build_3d_geom(12, 8, 16, M_c=M_C_DEF, mode="bell_smooth", x_stretch=1.5)
    sp10 = dict(e20.TP_DEF, tau_d=0.55, beta_u=10.0)
    sp10_c = dict(sp10, ap=sp10["alpha_p"], aT=sp10["alpha_T"])
    T_in, Q_c, L_vap, H_l = ni_energy_params(sp10)
    dn12 = 0.5 * g12["Rm"] * g12["deta_c"][-1]
    b_tf = np.zeros((12, 8, 17), dtype=np.uint8)
    b_sz = np.zeros((12, 8, 18), dtype=np.uint8)
    p_in12 = np.full((8, 16), P_BAR)
    rng = np.random.default_rng(101)
    V12 = g12["V"]; rb12 = g12["r_bar"]
    P10 = np.zeros((10, 12, 8, 16), dtype=np.float64)
    P10[0] = 1.1 + 0.1 * rng.standard_normal((12, 8, 16))
    P10[1] = 0.2 + 0.04 * rng.standard_normal((12, 8, 16))
    P10[2] = 0.02 * rng.standard_normal((12, 8, 16))
    P10[3] = 0.03 * rng.standard_normal((12, 8, 16))
    P10[4] = 0.8 + 0.04 * rng.standard_normal((12, 8, 16))
    P10[5] = 0.1 + 0.02 * np.abs(rng.standard_normal((12, 8, 16)))
    P10[6] = 0.35 + 0.05 * np.abs(rng.standard_normal((12, 8, 16)))
    P10[7] = 0.15 + 0.03 * rng.standard_normal((12, 8, 16))
    P10[8] = 0.01 * rng.standard_normal((12, 8, 16))
    P10[9] = 0.02 * rng.standard_normal((12, 8, 16))
    Q10 = e20.to_Q10(P10, g12)
    Q11 = np.zeros((11, 12, 8, 16), dtype=np.float64); Q11[:10] = Q10

    k10 = TwoPhaseCKernel(12, 8, 16, "bell_smooth", "base", True, False, False, False, False, False, [], False, True, 0,
                          M_C_DEF, 1.0/500, CP/(500*PR), 1.0/(500*SC), sp10_c, Q_c, L_vap, 0.25, 1.0, P_BAR, float(np.sum(g12["dA_in"])),
                          0.38, 0.0, 1e9, g12, dn12[:, None], p_in12, b_tf, b_sz, None, None)
    sp11_red = dict(NI_DEF, tau_d=0.55, beta_u=10.0, kappa_c=0.0, heatup_gate=0, limiter="van_leer")
    k11 = NonIsoCKernel(12, 8, 16, "bell_smooth", "base", True, False, False, False, False, False, [], False, True, 0,
                        M_C_DEF, 1.0/500, CP/(500*PR), 1.0/(500*SC), sp11_red, Q_c, L_vap, 0.25, 1.0, P_BAR, float(np.sum(g12["dA_in"])),
                        0.38, 0.0, 1e9, g12, dn12[:, None], p_in12, b_tf, b_sz, None, None)
    r10, _, _, _, bf10 = k10.compute_rhs(Q10, M_C_DEF)
    r11, _, _, _, bf11 = k11.compute_rhs(Q11, M_C_DEF)
    k10.close(); k11.close()
    out["red10_rhs_diff"] = float(np.max(np.abs(r11[:10] - r10)))
    out["red10_q10_rhs"] = float(np.max(np.abs(r11[10])))
    out["red10_flux_diff"] = float(np.max(np.abs(bf11 - bf10)))

    # 1B. Independent pure-NumPy 11-eq source parity (with active heat transfer, beta_T, heatup_gate=1)
    gc4 = e19.build_3d_geom(4, 6, 8, mode="closed")
    sp_src = dict(NI_DEF, tau_d=0.55, beta_u=15.0, kappa_c=1.5, tau_T=0.40, beta_T=10.0, heatup_gate=1, T_boil=0.52, dT_boil=0.05)
    T_in_s, Qc_s, Lv_s, Hl_s = ni_energy_params(sp_src)
    c_l_s = sp_src["kappa_c"] * CP
    # Uniform state so all fluxes vanish identically (isolating pure 11-eq interphase sources!)
    P_u = np.zeros((11, 4, 6, 8), dtype=np.float64)
    P_u[0] = 1.12; P_u[4] = 0.88; P_u[5] = 0.14; P_u[6] = 0.42; P_u[10] = c_l_s * (0.48 - T_in_s)
    # Give non-zero azimuthal velocities on periodic straight? Even better: compare C99 (kv,Arxn,tau_d,tau_T active) minus C99 (all sources off) on full 3D random bell!
    Q11_rand = np.zeros((11, 12, 8, 16), dtype=np.float64)
    P11_rand = np.zeros((11, 12, 8, 16), dtype=np.float64)
    P11_rand[:10] = P10
    P11_rand[10] = c_l_s * (0.45 + 0.08 * rng.standard_normal((12, 8, 16)) - T_in_s)
    Q11_rand = to_Q11(P11_rand, g12)
    sp_off = dict(sp_src, kv=0.0, Arxn=0.0, tau_d=0.0, tau_T=0.0)
    k_on = NonIsoCKernel(12, 8, 16, "bell_smooth", "base", True, False, False, False, False, False, [], False, False, 0,
                         M_C_DEF, 1.0/500, CP/(500*PR), 1.0/(500*SC), sp_src, Qc_s, Lv_s, 0.25, 1.0, P_BAR, float(np.sum(g12["dA_in"])),
                         0.38, 0.0, 1e9, g12, dn12[:, None], p_in12, b_tf, b_sz, None, None)
    k_of = NonIsoCKernel(12, 8, 16, "bell_smooth", "base", True, False, False, False, False, False, [], False, False, 0,
                         M_C_DEF, 1.0/500, CP/(500*PR), 1.0/(500*SC), sp_off, Qc_s, Lv_s, 0.25, 1.0, P_BAR, float(np.sum(g12["dA_in"])),
                         0.38, 0.0, 1e9, g12, dn12[:, None], p_in12, b_tf, b_sz, None, None)
    r_on, *_ = k_on.compute_rhs(Q11_rand, M_C_DEF)
    r_of, *_ = k_of.compute_rhs(Q11_rand, M_C_DEF)
    k_on.close(); k_of.close()
    src_c = r_on - r_of
    # Independent pure-NumPy 11-eq source calculation
    Pp = from_Q11(Q11_rand, g12, sp_src)
    rg, ug, vg, wg, p, yvg, rl, ul, vl, wl, el = [Pp[k] for k in range(11)]
    Tg = p / rg
    Tl = T_in_s + el / c_l_s
    du, dv, dw = ul - ug, vl - vg, wl - wg
    slip_r = np.sqrt(du*du + dv*dv + dw*dw + sp_src["eps_u"]**2) - sp_src["eps_u"]
    Fx = rl * du / sp_src["tau_d"]; Fy = rl * dv / sp_src["tau_d"]; Fz = rl * dw / sp_src["tau_d"]
    Qth = rl * c_l_s * (Tg - Tl) / sp_src["tau_T"] * (1.0 + sp_src["beta_T"] * slip_r)
    f_h = 1.0 / (1.0 + np.exp(np.clip(-(Tl - sp_src["T_boil"]) / sp_src["dT_boil"], -40.0, 40.0)))
    w_vap = sp_src["kv"] * rl * ((p / P_BAR) ** sp_src["alpha_p"]) * np.sqrt(Tg / T_B) * (1.0 + sp_src["beta_u"] * slip_r) * f_h
    w_rxn = sp_src["Arxn"] * (rg * yvg) * ((p / P_BAR) ** sp_src["n_rxn"]) * np.exp(np.clip(-sp_src["theta_a"] * (T_B / np.maximum(Tg, 0.05) - 1.0), -40.0, 12.0))
    el0_c = CP * T_in_s - Lv_s
    src_np = np.zeros_like(src_c)
    src_np[0] = V12 * w_vap
    src_np[1] = V12 * (Fx + w_vap * ul)
    src_np[2] = V12 * (Fy + w_vap * vl)
    src_np[3] = V12 * rb12 * (Fz + w_vap * wl)
    src_np[4] = V12 * (Qc_s * w_rxn + (el0_c + el) * w_vap + Fx*ul + Fy*vl + Fz*wl + 0.5*w_vap*(ul*ul + vl*vl + wl*wl) - Qth)
    src_np[5] = V12 * (w_vap - w_rxn)
    src_np[6] = -V12 * w_vap
    src_np[7] = -src_np[1]; src_np[8] = -src_np[2]; src_np[9] = -src_np[3]
    src_np[10] = V12 * (Qth - w_vap * el)
    out["numpy_11eq_source_rel_err"] = float(np.max(np.abs(src_c - src_np)) / max(float(np.max(np.abs(src_np))), 1e-30))

    # 1C. Uniform closed-cylinder active heating + heatup-vap + Arrhenius machine-precision conservation
    #     AND uniform-velocity straight-periodic O(dt^2) energy convergence with active drag + heating + vap!
    dn4 = 0.5 * gc4["Rm"] * gc4["deta_c"][-1]
    b_tf4 = np.zeros((4, 6, 9), dtype=np.uint8); b_sz4 = np.zeros((4, 6, 10), dtype=np.uint8)
    p_in4 = np.full((6, 8), P_BAR)
    Q_u = to_Q11(P_u, gc4)
    im_u, iL_u, iE_u = conserved_invariants_11(Q_u, gc4, sp_src)
    k_u = NonIsoCKernel(4, 6, 8, "closed", "quiescent", False, False, False, False, False, False, [], False, False, 0,
                        0.0, 0.0, 0.0, 0.0, sp_src, Qc_s, Lv_s, 0.25, 1.0, P_BAR, float(np.sum(gc4["dA_in"])),
                        0.38, 0.0, 1e9, gc4, dn4[:, None], p_in4, b_tf4, b_sz4, None, None)
    mc_u = np.zeros(3); cof_u = np.zeros(2)
    k_u.advance_block(Q_u, 0.0, 0.0, 0.5, 2e-3, 300, None, False, np.array([im_u, iL_u, iE_u]), mc_u, 1e9, cof_u)
    k_u.close()
    out["closed_uniform_active_mass_err"] = float(mc_u[0])
    out["closed_uniform_active_energy_err"] = float(mc_u[2])

    # Straight periodic (zero wall curvature R'=0) with active axial slip u_g != u_l + heating + vap => pure O(dt^2) RK2 liquid-KE convergence!
    gs = e19.build_3d_geom(4, 6, 8, mode="straight")
    dn_s = 0.5 * gs["Rm"] * gs["deta_c"][-1]
    dt_list = [4e-3, 2e-3, 1e-3]
    odt2_errs = []
    for dt_v in dt_list:
        Ps = np.zeros((11, 4, 6, 8), dtype=np.float64)
        Ps[0] = 1.15; Ps[1] = 0.22; Ps[4] = 0.92; Ps[5] = 0.12
        Ps[6] = 0.45; Ps[7] = 0.06; Ps[10] = c_l_s * (0.40 - T_in_s)
        Qs = to_Q11(Ps, gs)
        im_s, iL_s, iE_s = conserved_invariants_11(Qs, gs, sp_src)
        ks = NonIsoCKernel(4, 6, 8, "periodic_bump", "quiescent", False, False, False, False, False, False, [], False, False, 0,
                           0.0, 0.0, 0.0, 0.0, sp_src, Qc_s, Lv_s, 0.25, 1.0, P_BAR, float(np.sum(gs["dA_in"])),
                           0.38, 0.0, 1e9, gs, dn_s[:, None], p_in4, b_tf4, b_sz4, None, None)
        mc_s = np.zeros(3); cof_s = np.zeros(2)
        ks.advance_block(Qs, 0.0, 0.0, 0.4, dt_v, int(round(0.4 / dt_v)) + 2, None, False, np.array([im_s, iL_s, iE_s]), mc_s, 1e9, cof_s)
        ks.close()
        odt2_errs.append(float(mc_s[2]))
    out["active_odt2_energy_errs"] = odt2_errs
    out["active_odt2_ratios"] = [odt2_errs[0] / odt2_errs[1], odt2_errs[1] / odt2_errs[2]]

    # 1D. Uniform-T_l advection preservation & periodic wavy-duct invariants (van_albada)
    gw = e19.build_3d_geom(10, 8, 12, mode="periodic_bump")
    dn_w = 0.5 * gw["Rm"] * gw["deta_c"][-1]
    b_tfw = np.zeros((10, 8, 13), dtype=np.uint8); b_szw = np.zeros((10, 8, 14), dtype=np.uint8)
    p_inw = np.full((8, 12), P_BAR)
    sp_adv = dict(NI_DEF, kv=0.0, Arxn=0.0, tau_d=0.0, tau_T=0.0, kappa_c=1.5, limiter="van_albada")
    T_in_a, Qc_a, Lv_a, _ = ni_energy_params(sp_adv)
    c_l_a = 1.5 * CP
    el_const = c_l_a * (0.55 - T_in_a)
    Pw = np.zeros((11, 10, 8, 12), dtype=np.float64)
    xcw = gw["xc"][:, None, None]; thw = gw["thc"][None, None, :]
    Pw[0] = 1.0 + 0.06 * np.sin(2.0 * np.pi * xcw / L_A)
    Pw[1] = 0.12 + 0.03 * np.cos(2.0 * np.pi * xcw / L_A)
    Pw[3] = 0.04 * gw["r_bar"]
    Pw[4] = P_BAR + 0.05 * np.cos(2.0 * np.pi * xcw / L_A) * np.cos(thw)
    Pw[6] = 0.35 + 0.08 * np.sin(2.0 * np.pi * xcw / L_A) * np.cos(thw)
    Pw[7] = 0.10 + 0.02 * np.sin(2.0 * np.pi * xcw / L_A)
    Pw[9] = 0.03 * gw["r_bar"]
    Pw[10] = el_const
    Qw = to_Q11(Pw, gw)
    im_w, iL_w, iE_w = conserved_invariants_11(Qw, gw, sp_adv)
    kw = NonIsoCKernel(10, 8, 12, "periodic_bump", "quiescent", False, False, False, False, False, False, [], False, False, 0,
                       0.0, 1.0/500, CP/(500*PR), 1.0/(500*SC), sp_adv, Qc_a, Lv_a, 0.25, 1.0, P_BAR, float(np.sum(gw["dA_in"])),
                       0.30, 0.0, 1e9, gw, dn_w[:, None], p_inw, b_tfw, b_szw, None, None)
    mc_w = np.zeros(3); cof_w = np.zeros(2)
    kw.advance_block(Qw, 0.0, 0.0, 0.5, 2e-3, 300, None, False, np.array([im_w, iL_w, iE_w]), mc_w, 1e9, cof_w)
    kw.close()
    Pw_end = from_Q11(Qw, gw, sp_adv)
    out["wavy_mass_err"] = float(mc_w[0])
    out["wavy_ang_err"] = float(mc_w[1])
    out["wavy_rusanov_ke_err"] = float(mc_w[2])
    out["uniform_Tl_advection_err"] = float(np.max(np.abs(Pw_end[10] - el_const)) / abs(el_const))

    # 1E. Rigid-body rotation pure viscous axis torque (nr = 8, 14, 28, 64)
    rot_torques = {}
    for nr_r in (8, 14, 28, 64):
        gr = e19.build_3d_geom(4, nr_r, 8, mode="closed")
        dn_r = 0.5 * gr["Rm"] * gr["deta_c"][-1]
        Pr = np.zeros((11, 4, nr_r, 8), dtype=np.float64)
        Pr[0] = 1.0; Pr[3] = 0.5 * gr["r_bar"]; Pr[4] = P_BAR + 0.5 * (0.5 ** 2) * (gr["r_bar"] ** 2)
        Qr = to_Q11(Pr, gr)
        r_pair = []
        for mu_v in (0.0, 1.0 / 500.0):
            kr = NonIsoCKernel(4, nr_r, 8, "closed", "quiescent", False, False, False, False, False, False, [], False, False, 0,
                               0.0, mu_v, CP * mu_v / PR, mu_v / SC, sp_adv, Qc_a, Lv_a, 0.25, 1.0, P_BAR, float(np.sum(gr["dA_in"])),
                               0.30, 0.0, 1e9, gr, dn_r[:, None], np.full((nr_r, 8), P_BAR),
                               np.zeros((4, nr_r, 9), dtype=np.uint8), np.zeros((4, nr_r, 10), dtype=np.uint8), None, None)
            rr, *_ = kr.compute_rhs(Qr, 0.0)
            kr.close()
            r_pair.append(rr[3])
        rot_torques[str(nr_r)] = float(np.max(np.abs((r_pair[1] - r_pair[0]) / gr["V"])))
    out["rigid_rot_torque"] = rot_torques

    # 1F. Exact Coupled Thermo-Viscous Marble-Temkin-Dobbins Quartic Benchmark (3D inviscid closed cylinder)
    #     Compare PDE (Z=0.35, kappa_c=1.5) against exact analytical quartic roots for:
    #     (i) Pure thermal (tau_v = 1e8, sweeping tau_T in {0.05, 0.25, 0.55, 2.0}) for 1T & 1R
    #     (ii) Coupled thermo-viscous (tau_v = 0.55, sweeping tau_T in {0.10, 0.55, 2.0}) for 1T & 1R
    Z_bm = 0.35
    Y_l_bm = Z_bm / (1.0 + Z_bm)
    sp_bm_clean = dict(NI_DEF, Theta=1.0, Y_l_in=0.0, kv=0.0, Arxn=0.0, tau_d=0.0, tau_T=0.0, kappa_c=0.0, limiter="van_albada")
    bm_clean_1T = simulate_3d_ni_ns(4, 20, 40, mode="closed", x_stretch=0.0, Re=np.inf, outer_wall_noslip=False,
                                    sp_override=sp_bm_clean, init_type="stand_1T", A0=1e-4, t_end=16.0, dt_samp=0.10, cfl=0.28)
    bm_clean_1R = simulate_3d_ni_ns(4, 20, 16, mode="closed", x_stretch=0.0, Re=np.inf, outer_wall_noslip=False,
                                    sp_override=sp_bm_clean, init_type="mode_1R", A0=1e-4, t_end=14.0, dt_samp=0.08, cfl=0.28)
    a0_1T = bm_clean_1T["fit_1T"]["alpha_cos"]
    a0_1R = bm_clean_1R["fit_1R"]["alpha_cos"]
    w0_1T = bm_clean_1T["fit_1T"]["omega"]
    w0_1R = bm_clean_1R["fit_1R"]["omega"]

    bm_rows = []
    bm_cases = [
        ("pure_th_tT005", 1e8, 1.5, 0.05),
        ("pure_th_tT025", 1e8, 1.5, 0.25),
        ("pure_th_tT055", 1e8, 1.5, 0.55),
        ("pure_th_tT200", 1e8, 1.5, 2.00),
        ("pure_v_tv055",  0.55, 0.0, 0.55),
        ("coup_tT010",    0.55, 1.5, 0.10),
        ("coup_tT055",    0.55, 1.5, 0.55),
        ("coup_tT200",    0.55, 1.5, 2.00),
    ]
    for cname, tv, kc, tT in bm_cases:
        sp_c = dict(NI_DEF, Theta=1.0, Y_l_in=Y_l_bm, kv=0.0, Arxn=0.0, tau_d=tv, kappa_c=kc, tau_T=tT, limiter="van_albada")
        r1T = simulate_3d_ni_ns(4, 20, 40, mode="closed", x_stretch=0.0, Re=np.inf, outer_wall_noslip=False,
                                sp_override=sp_c, init_type="stand_1T", A0=1e-4, t_end=16.0, dt_samp=0.10, cfl=0.28)
        r1R = simulate_3d_ni_ns(4, 20, 16, mode="closed", x_stretch=0.0, Re=np.inf, outer_wall_noslip=False,
                                sp_override=sp_c, init_type="mode_1R", A0=1e-4, t_end=14.0, dt_samp=0.08, cfl=0.28)
        th_a1T, th_w1T = marble_thermoviscous_root(S11, Z_bm, tv, kc, tT, 1.0)
        th_a1R, th_w1R = marble_thermoviscous_root(S02, Z_bm, tv, kc, tT, 1.0)
        pde_da1T = r1T["fit_1T"]["alpha_cos"] - a0_1T
        pde_da1R = r1R["fit_1R"]["alpha_cos"] - a0_1R
        w1T_norm_err = 100.0 * abs((r1T["fit_1T"]["omega"] / w0_1T) - (th_w1T / S11)) / (th_w1T / S11)
        w1R_norm_err = 100.0 * abs((r1R["fit_1R"]["omega"] / w0_1R) - (th_w1R / S02)) / (th_w1R / S02)
        bm_rows.append({
            "case": cname, "tau_v": tv, "kappa_c": kc, "tau_T": tT,
            "th_a1T": th_a1T, "pde_da1T": pde_da1T, "da1T_err": abs(pde_da1T - th_a1T),
            "th_w1T": th_w1T, "pde_w1T": r1T["fit_1T"]["omega"],
            "w1T_rel_pct": 100.0 * abs(r1T["fit_1T"]["omega"] - th_w1T) / th_w1T,
            "w1T_norm_rel_pct": w1T_norm_err,
            "th_a1R": th_a1R, "pde_da1R": pde_da1R, "da1R_err": abs(pde_da1R - th_a1R),
            "th_w1R": th_w1R, "pde_w1R": r1R["fit_1R"]["omega"],
            "w1R_rel_pct": 100.0 * abs(r1R["fit_1R"]["omega"] - th_w1R) / th_w1R,
            "w1R_norm_rel_pct": w1R_norm_err,
        })
    # Radial grid convergence for coup_tT055 across nr = 14, 20, 28 (Checklist #14)
    nr_conv = []
    th_a1T_c, th_w1T_c = marble_thermoviscous_root(S11, Z_bm, 0.55, 1.5, 0.55, 1.0)
    th_a1R_c, th_w1R_c = marble_thermoviscous_root(S02, Z_bm, 0.55, 1.5, 0.55, 1.0)
    sp_coup = dict(NI_DEF, Theta=1.0, Y_l_in=Y_l_bm, kv=0.0, Arxn=0.0, tau_d=0.55, kappa_c=1.5, tau_T=0.55, limiter="van_albada")
    for nr_v in (14, 20, 28):
        rc1T = simulate_3d_ni_ns(4, nr_v, 40, mode="closed", x_stretch=0.0, Re=np.inf, outer_wall_noslip=False,
                                 sp_override=sp_bm_clean, init_type="stand_1T", A0=1e-4, t_end=16.0, dt_samp=0.10, cfl=0.28)
        rc1R = simulate_3d_ni_ns(4, nr_v, 16, mode="closed", x_stretch=0.0, Re=np.inf, outer_wall_noslip=False,
                                 sp_override=sp_bm_clean, init_type="mode_1R", A0=1e-4, t_end=14.0, dt_samp=0.08, cfl=0.28)
        rp1T = simulate_3d_ni_ns(4, nr_v, 40, mode="closed", x_stretch=0.0, Re=np.inf, outer_wall_noslip=False,
                                 sp_override=sp_coup, init_type="stand_1T", A0=1e-4, t_end=16.0, dt_samp=0.10, cfl=0.28)
        rp1R = simulate_3d_ni_ns(4, nr_v, 16, mode="closed", x_stretch=0.0, Re=np.inf, outer_wall_noslip=False,
                                 sp_override=sp_coup, init_type="mode_1R", A0=1e-4, t_end=14.0, dt_samp=0.08, cfl=0.28)
        da1T_nr = rp1T["fit_1T"]["alpha_cos"] - rc1T["fit_1T"]["alpha_cos"]
        da1R_nr = rp1R["fit_1R"]["alpha_cos"] - rc1R["fit_1R"]["alpha_cos"]
        nr_conv.append({
            "nr": nr_v,
            "1T_da_err": abs(da1T_nr - th_a1T_c),
            "1T_w_raw_pct": 100.0 * abs(rp1T["fit_1T"]["omega"] - th_w1T_c) / th_w1T_c,
            "1T_w_norm_pct": 100.0 * abs((rp1T["fit_1T"]["omega"] / rc1T["fit_1T"]["omega"]) - (th_w1T_c / S11)) / (th_w1T_c / S11),
            "1R_da_err": abs(da1R_nr - th_a1R_c),
            "1R_w_raw_pct": 100.0 * abs(rp1R["fit_1R"]["omega"] - th_w1R_c) / th_w1R_c,
            "1R_w_norm_pct": 100.0 * abs((rp1R["fit_1R"]["omega"] / rc1R["fit_1R"]["omega"]) - (th_w1R_c / S02)) / (th_w1R_c / S02),
        })
    out["marble_bm_clean_a0"] = {"1T": a0_1T, "1R": a0_1R, "w0_1T": w0_1T, "w0_1R": w0_1R}
    out["marble_bm"] = bm_rows
    out["marble_nr_conv"] = nr_conv
    max_w_norm = max(max(r["w1T_norm_rel_pct"], r["w1R_norm_rel_pct"]) for r in bm_rows)
    max_a_err = max(max(r["da1T_err"], r["da1R_err"]) for r in bm_rows)
    print(f"  Exp 1 done: red10={out['red10_rhs_diff']:.2e}, src11={out['numpy_11eq_source_rel_err']:.2e}, "
          f"O(dt^2)={out['active_odt2_ratios'][0]:.2f}x/{out['active_odt2_ratios'][1]:.2f}x, "
          f"unif_Tl={out['uniform_Tl_advection_err']:.2e}, Marble norm_w={max_w_norm:.3f}%, max_da={max_a_err:.4f}")
    return out


def main():
    t0_wall = time.time()
    load_c_noniso_lib()
    exp1 = run_exp1_verification()

    # =========================================================================
    # Relax all matched axisymmetric smooth-bell bases in parallel
    # =========================================================================
    Z_cold = 0.35
    Y_l_cold = Z_cold / (1.0 + Z_cold)
    base_specs: dict[str, dict] = {
        # Cold frozen-chemistry 48xs bases (Theta=1.0 -> T_in=0.80, no flame confound; actual Z_ch recorded!)
        "cold48_clean":   dict(nx=48, nr=14, sp_override=dict(Theta=1.0, Y_l_in=0.0, kv=0.0, Arxn=0.0, tau_d=0.0, kappa_c=0.0, tau_T=0.0)),
        "cold48_isodrag": dict(nx=48, nr=14, sp_override=dict(Theta=1.0, Y_l_in=Y_l_cold, kv=0.0, Arxn=0.0, tau_d=0.55, kappa_c=0.0, tau_T=0.55)),
        "cold48_pureth":  dict(nx=48, nr=14, sp_override=dict(Theta=1.0, Y_l_in=Y_l_cold, kv=0.0, Arxn=0.0, tau_d=1e8, kappa_c=1.5, tau_T=0.55)),
        "cold48_coupled": dict(nx=48, nr=14, sp_override=dict(Theta=1.0, Y_l_in=Y_l_cold, kv=0.0, Arxn=0.0, tau_d=0.55, kappa_c=1.5, tau_T=0.55)),
        # Hot reacting 48xs bases across limiters, 2x2 matched-Z decomposition & thermal regimes
        "hot48_iso_vl":        dict(nx=48, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, limiter="van_leer")),
        "hot48_iso_va":        dict(nx=48, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, limiter="van_albada")),
        "hot48_iso_mm":        dict(nx=48, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, limiter="minmod")),
        "hot48_iso_matchZ_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, kv=0.143, limiter="van_leer")),
        "hot48_sink_tT055_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=0, limiter="van_leer")),
        "hot48_sink_tT055_va": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=0, limiter="van_albada")),
        "hot48_gate_tT020_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.20, heatup_gate=1, limiter="van_leer")),
        "hot48_gate_tT055_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, limiter="van_leer")),
        "hot48_gate_tT055_va": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, limiter="van_albada")),
        "hot48_gate_tT055_mm": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, limiter="minmod")),
        "hot48_gate_tT150_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=1.50, heatup_gate=1, limiter="van_leer")),
        # Matched beta_u=15/25 (& beta_T=10) hot reacting 48xs bases for Exp 3 & Exp 4
        "hot48_iso_bu15_vl":             dict(nx=48, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, beta_u=15.0, limiter="van_leer")),
        "hot48_iso_bu25_vl":             dict(nx=48, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, beta_u=25.0, limiter="van_leer")),
        "hot48_iso_matchZ_bu15_vl":      dict(nx=48, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, kv=0.143, beta_u=15.0, limiter="van_leer")),
        "hot48_sink_tT055_bu15_vl":      dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=0, beta_u=15.0, limiter="van_leer")),
        "hot48_gate_tT055_bu15_vl":      dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, limiter="van_leer")),
        "hot48_gate_tT055_bu15_va":      dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, limiter="van_albada")),
        "hot48_gate_tT055_bu25_vl":      dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=25.0, limiter="van_leer")),
        "hot48_gate_tT150_bu15_vl":      dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=1.50, heatup_gate=1, beta_u=15.0, limiter="van_leer")),
        "hot48_gate_tT055_bu15_bT10_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, beta_T=10.0, limiter="van_leer")),
        # Like-for-like 64xs axial refinement bases (isothermal AND heated, van_leer & van_albada; Checklist #8)
        "hot64_iso_vl":        dict(nx=64, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, limiter="van_leer")),
        "hot64_iso_va":        dict(nx=64, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, limiter="van_albada")),
        "hot64_gate_tT055_vl": dict(nx=64, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, limiter="van_leer")),
        "hot64_gate_tT055_va": dict(nx=64, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, limiter="van_albada")),
        # Converged blowout cliff scan to t_max=1200, rhs_tol=1e-9 (Checklist #6)
        "cliff_Tb036": dict(nx=48, nr=14, t_max=1200.0, rhs_tol=1e-9, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, T_boil=0.36, limiter="van_leer")),
        "cliff_Tb040": dict(nx=48, nr=14, t_max=1200.0, rhs_tol=1e-9, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, T_boil=0.40, limiter="van_leer")),
        "cliff_Tb042": dict(nx=48, nr=14, t_max=1200.0, rhs_tol=1e-9, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, T_boil=0.42, limiter="van_leer")),
        "cliff_Tb045": dict(nx=48, nr=14, t_max=1200.0, rhs_tol=1e-9, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, T_boil=0.45, limiter="van_leer")),
        "cliff_Tb046": dict(nx=48, nr=14, t_max=1200.0, rhs_tol=1e-9, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, T_boil=0.46, limiter="van_leer")),
        "cliff_Tb047": dict(nx=48, nr=14, t_max=1200.0, rhs_tol=1e-9, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, T_boil=0.47, limiter="van_leer")),
        "cliff_Tb048": dict(nx=48, nr=14, t_max=1200.0, rhs_tol=1e-9, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, T_boil=0.48, limiter="van_leer")),
    }
    print(f"[Bases] Relaxing {len(base_specs)} matched global-dt axisymmetric 11-eq bases across 10 workers...")
    bases: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_run_base_job, (k, v)): k for k, v in base_specs.items()}
        for f in as_completed(futs):
            k, b = f.result()
            bases[k] = b
    for k in ("hot48_iso_vl", "hot48_iso_matchZ_vl", "hot48_sink_tT055_vl", "hot48_gate_tT055_vl",
              "hot64_iso_vl", "hot64_gate_tT055_vl", "cliff_Tb045", "cliff_Tb046", "cliff_Tb047", "cliff_Tb048"):
        b = bases[k]
        print(f"  base {k:24s}: rhs={b['rhs_max']:.2e}, x_f={b['x_f']:.4f}, Z_ch={b['Z_ch']:.4f}, p_ch={b['p_ch_mean']:.4f}, T_end={b['T_core_end']:.4f}")

    # =========================================================================
    # Build Hardened 66-Run 3D Simulation Suite (All 17 Review #19 Items)
    # =========================================================================
    # Detuned (isothermal wH=1.69) vs. Retuned (heated wH=1.45) 5.0% cavity packages (Checklist #10)
    CAV_5PCT_DET = [
        dict(n_cav=5, beta=0.035, wH=1.69, xiH=0.075, sigma_o=0.24, r_lo=0.72, r_hi=1.00, sector_clip=True, nonlinear=True),
        dict(n_cav=1, beta=0.015, wH=3.50, xiH=0.075, sigma_o=0.14, r_lo=0.00, r_hi=0.42, sector_clip=False, nonlinear=True),
    ]
    CAV_5PCT_RET = [
        dict(n_cav=5, beta=0.035, wH=1.45, xiH=0.075, sigma_o=0.24, r_lo=0.72, r_hi=1.00, sector_clip=True, nonlinear=True),
        dict(n_cav=1, beta=0.015, wH=3.50, xiH=0.075, sigma_o=0.14, r_lo=0.00, r_hi=0.42, sector_clip=False, nonlinear=True),
    ]

    # Coupled-path Brownian increments for Exp 4A (dt_f = 2.5e-4 vs dt_c = 5.0e-4 on 48xs, t=4.0)
    rng_cp = np.random.default_rng(4242)
    n_cp_f = int(round(4.0 / 2.5e-4))
    dW_f = rng_cp.standard_normal((n_cp_f, 6)) * np.sqrt(2.5e-4)
    dW_c = dW_f.reshape(-1, 2, 6).sum(axis=1)

    sim_jobs: list[tuple[str, dict, np.ndarray | None, dict]] = []

    def add_sim(name: str, base_key: str, cfg: dict):
        b = bases[base_key]
        full_cfg = dict(nx=b["nx"], nr=b["nr"], nth=40, sp_override=b["sp"])
        full_cfg.update(cfg)
        sim_jobs.append((name, full_cfg, b["P_axi"], {"base": base_key}))

    # --- Exp 2A: Cold Frozen-Chemistry 48xs Bell (8 runs: no flame confound; actual Z_ch recorded) ---
    for bk, tag in [("cold48_clean", "clean"), ("cold48_isodrag", "isodrag"),
                    ("cold48_pureth", "pureth"), ("cold48_coupled", "coupled")]:
        add_sim(f"e2a_cold48_{tag}_1T", bk, dict(init_type="spin_1T", A0=1e-4, t_end=16.0, dt_samp=0.12))
        add_sim(f"e2a_cold48_{tag}_1R", bk, dict(init_type="mode_1R", A0=1e-4, t_end=14.0, dt_samp=0.10))

    # --- Exp 2B: Hot Reacting Bare Linear 1T (18 runs: 2x2 matched-Z + 3 limiters + like-for-like 64xs + nth60 + eq_drift) ---
    exp2b_pairs = [
        ("hot48_iso_vl", "48_iso_vl"),
        ("hot48_iso_va", "48_iso_va"),
        ("hot48_iso_mm", "48_iso_mm"),
        ("hot48_iso_matchZ_vl", "48_iso_matchZ_vl"),
        ("hot48_sink_tT055_vl", "48_sink_tT055_vl"),
        ("hot48_sink_tT055_va", "48_sink_tT055_va"),
        ("hot48_gate_tT020_vl", "48_gate_tT020_vl"),
        ("hot48_gate_tT055_vl", "48_gate_tT055_vl"),
        ("hot48_gate_tT055_va", "48_gate_tT055_va"),
        ("hot48_gate_tT055_mm", "48_gate_tT055_mm"),
        ("hot48_gate_tT150_vl", "48_gate_tT150_vl"),
        ("hot64_iso_vl", "64_iso_vl"),
        ("hot64_iso_va", "64_iso_va"),
        ("hot64_gate_tT055_vl", "64_gate_tT055_vl"),
        ("hot64_gate_tT055_va", "64_gate_tT055_va"),
    ]
    for bk, tag in exp2b_pairs:
        add_sim(f"e2b_lin_{tag}", bk, dict(init_type="spin_1T", A0=1e-4, t_end=18.0, dt_samp=0.15, track_open_budget=(tag == "48_gate_tT055_vl")))
    add_sim("e2b_lin_48_nth60_iso_vl", "hot48_iso_vl", dict(nth=60, init_type="spin_1T", A0=1e-4, t_end=18.0, dt_samp=0.15))
    add_sim("e2b_lin_48_nth60_gate_vl", "hot48_gate_tT055_vl", dict(nth=60, init_type="spin_1T", A0=1e-4, t_end=18.0, dt_samp=0.15))
    add_sim("e2b_eq_drift_48_gate_vl", "hot48_gate_tT055_vl", dict(init_type="none", A0=0.0, t_end=18.0, dt_samp=0.20))

    # --- Exp 3A: Bare Nonlinear Bombs (11 runs: matched-Z + beta_u=0/15/25 + A0=0.08/0.14) ---
    bare_specs = [
        ("e3_bare_iso_bu0_vl", "hot48_iso_vl", 0.08),
        ("e3_bare_iso_bu15_vl", "hot48_iso_bu15_vl", 0.08),
        ("e3_bare_iso_bu25_vl", "hot48_iso_bu25_vl", 0.08),
        ("e3_bare_iso_matchZ_bu15_vl", "hot48_iso_matchZ_bu15_vl", 0.08),
        ("e3_bare_sink_tT055_bu15_vl", "hot48_sink_tT055_bu15_vl", 0.08),
        ("e3_bare_gate_tT055_bu0_vl", "hot48_gate_tT055_vl", 0.08),
        ("e3_bare_gate_tT055_bu15_vl", "hot48_gate_tT055_bu15_vl", 0.08),
        ("e3_bare_gate_tT055_bu15_va", "hot48_gate_tT055_bu15_va", 0.08),
        ("e3_bare_gate_tT055_bu25_vl", "hot48_gate_tT055_bu25_vl", 0.08),
        ("e3_bare_gate_tT055_bu15_A14_vl", "hot48_gate_tT055_bu15_vl", 0.14),
        ("e3_bare_gate_tT150_bu15_vl", "hot48_gate_tT150_bu15_vl", 0.08),
    ]
    for nm, bk, amp in bare_specs:
        add_sim(nm, bk, dict(init_type="spin_1T", A0=amp, t_end=55.0, dt_samp=0.25))

    # --- Exp 3B: Cavity Retuning Audit (wH=1.69 detuned vs. wH=1.45 retuned; Checklist #10) ---
    add_sim("e3_ctrl_lin1T_det169", "hot48_gate_tT055_bu15_vl",
            dict(init_type="spin_1T", A0=1e-4, t_end=18.0, dt_samp=0.15, n_baffles=5, cav_spec=CAV_5PCT_DET, feed_psi=0.65))
    add_sim("e3_ctrl_lin1T_ret145", "hot48_gate_tT055_bu15_vl",
            dict(init_type="spin_1T", A0=1e-4, t_end=18.0, dt_samp=0.15, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=0.65))
    add_sim("e3_ctrl_A08_psi065_det169", "hot48_gate_tT055_bu15_vl",
            dict(init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_DET, feed_psi=0.65))
    add_sim("e3_ctrl_A08_psi065_ret145", "hot48_gate_tT055_bu15_vl",
            dict(init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=0.65))

    # --- Exp 3C: Multi-Period (t=160, >=3 periods) Linear k=0 Stability Bracket (Checklist #1, #2, #4) ---
    for psi_v in (0.25, 0.30, 0.35, 0.45, 0.65):
        pt = f"{int(round(psi_v * 100)):03d}"
        add_sim(f"e3_lin_k0_tT055_psi{pt}", "hot48_gate_tT055_bu15_vl",
                dict(init_type="bulk_k0", A0=1e-3, t_end=160.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=psi_v))
    for psi_v in (0.25, 0.35, 0.45, 0.65):
        pt = f"{int(round(psi_v * 100)):03d}"
        add_sim(f"e3_lin_k0_tT150_psi{pt}", "hot48_gate_tT150_bu15_vl",
                dict(init_type="bulk_k0", A0=1e-3, t_end=160.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=psi_v))

    # --- Exp 3D: Long-Horizon (t=160) Nonlinear Controlled Runs (Checklist #3) ---
    add_sim("e3_ctrl_tT055_psi025_A08_t160", "hot48_gate_tT055_bu15_vl",
            dict(init_type="spin_1T", A0=0.08, t_end=160.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=0.25))
    add_sim("e3_ctrl_tT055_psi025_A14_t160", "hot48_gate_tT055_bu15_vl",
            dict(init_type="spin_1T", A0=0.14, t_end=160.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=0.25))
    add_sim("e3_ctrl_tT150_psi025_k0_t160", "hot48_gate_tT150_bu15_vl",
            dict(init_type="bulk_k0", A0=0.15, t_end=160.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=0.25))
    add_sim("e3_ctrl_tT150_psi065_k0_t160", "hot48_gate_tT150_bu15_vl",
            dict(init_type="bulk_k0", A0=0.15, t_end=160.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=0.65))
    add_sim("e3_ctrl_tT055_psi065_A14_t160", "hot48_gate_tT055_bu15_vl",
            dict(init_type="spin_1T", A0=0.14, t_end=160.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=0.65))

    # --- Exp 4: Coupled-Path Brownian + Multi-Seed Long-Horizon (t=200) Stochastic Ensembles (Checklist #9) ---
    b_st = bases["hot48_gate_tT055_bu15_bT10_vl"]
    sim_jobs.append((
        "e4_cp48_fine",
        dict(nx=48, nr=14, nth=40, sp_override=b_st["sp"], init_type="none", A0=0.0, t_end=4.0, dt_samp=0.10,
             fixed_dt=2.5e-4, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=0.65,
             noise_spec=dict(sigma=0.0020, dW_seq=dW_f)),
        b_st["P_axi"], {"base": "hot48_gate_tT055_bu15_bT10_vl", "cp": "fine_2.5e-4_4242_ret"},
    ))
    sim_jobs.append((
        "e4_cp48_coarse",
        dict(nx=48, nr=14, nth=40, sp_override=b_st["sp"], init_type="none", A0=0.0, t_end=4.0, dt_samp=0.10,
             fixed_dt=5.0e-4, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=0.65,
             noise_spec=dict(sigma=0.0020, dW_seq=dW_c)),
        b_st["P_axi"], {"base": "hot48_gate_tT055_bu15_bT10_vl", "cp": "coarse_5.0e-4_4242_ret"},
    ))
    for psi_v in (0.25, 0.65):
        pt = f"{int(round(psi_v * 100)):03d}"
        for sd in (11, 22, 33):
            add_sim(f"e4_stoch48_psi{pt}_s0040_sd{sd}", "hot48_gate_tT055_bu15_bT10_vl",
                    dict(init_type="none", A0=0.0, t_end=200.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=psi_v,
                         noise_spec=dict(sigma=0.0040, seed=sd)))
    for sd in (11, 22, 33):
        add_sim(f"e4_stoch48_psi065_s0020_sd{sd}", "hot48_gate_tT055_bu15_bT10_vl",
                dict(init_type="none", A0=0.0, t_end=160.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT_RET, feed_psi=0.65,
                     noise_spec=dict(sigma=0.0020, seed=sd)))

    # Sort heaviest first (t_end * nx)
    def _cost(job):
        cfg = job[1]
        return float(cfg["t_end"]) * int(cfg["nx"]) * (1.2 if cfg.get("cav_spec") else 1.0)
    sim_jobs.sort(key=_cost, reverse=True)

    print(f"[Runner] Dispatching {len(sim_jobs)} hardened 3D 11-eq simulations across 10 workers (heaviest first)...")
    sims: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_run_sim_wrapped_top, job): job[0] for job in sim_jobs}
        done_n = 0
        for f in as_completed(futs):
            name, res = f.result()
            sims[name] = res
            done_n += 1
            a1t = res["fit_1T"].get("alpha_cos", 0.0)
            print(f"  [{done_n:2d}/{len(sim_jobs)}] {name:34s}: p_late={res['p_rms_late']:6.2f}%, "
                  f"p_max={res['p_max_global']:4.2f}, a1T={a1t:+.4f}, Tl_end={res['Tl_ch_end']:.3f} "
                  f"(elapsed {time.time() - t0_wall:5.0f}s)", flush=True)

    # =========================================================================
    # Assemble Hardened Deterministic Metrics JSON (zero wall_s, allow_nan=False)
    # =========================================================================
    cp_f, cp_c = sims["e4_cp48_fine"], sims["e4_cp48_coarse"]
    cp_rel_L2 = float(np.linalg.norm(cp_f["p_rms"] - cp_c["p_rms"]) / max(np.linalg.norm(cp_f["p_rms"]), 1e-12))
    cp_rel_end = float(abs(cp_f["p_end"] - cp_c["p_end"]) / max(cp_f["p_end"], 1e-12))

    # Exp 2A: Cold 48xs bell with actual base p_ch, T_core, Z_ch & Z_ch-normalized damping (Checklist #7)
    c0_1T = sims["e2a_cold48_clean_1T"]["fit_1T"]["alpha_cos"]
    c0_1R = sims["e2a_cold48_clean_1R"]["fit_1R"]["alpha_cos"]
    exp2a = {}
    for bk, tag in [("cold48_clean", "clean"), ("cold48_isodrag", "isodrag"),
                    ("cold48_pureth", "pureth"), ("cold48_coupled", "coupled")]:
        b = bases[bk]
        r1T = sims[f"e2a_cold48_{tag}_1T"]
        r1R = sims[f"e2a_cold48_{tag}_1R"]
        da1T = r1T["fit_1T"]["alpha_cos"] - c0_1T
        da1R = r1R["fit_1R"]["alpha_cos"] - c0_1R
        Zc = b["Z_ch"]
        loc_q = compute_local_quartic_passive_1T(b)
        exp2a[tag] = {
            "rhs_max": b["rhs_max"], "p_ch_mean": b["p_ch_mean"], "T_core_end": b["T_core_end"],
            "Tl_ch_end": r1T["Tl_ch_end"], "Z_ch": Zc,
            "1T_alpha": r1T["fit_1T"]["alpha_cos"], "1T_omega": r1T["fit_1T"]["omega"],
            "1T_r2": r1T["fit_1T"]["r2"], "1T_da": da1T,
            "1T_da_per_Z": (da1T / Zc) if Zc > 1e-6 else 0.0,
            "1R_alpha": r1R["fit_1R"]["alpha_cos"], "1R_omega": r1R["fit_1R"]["omega"],
            "1R_r2": r1R["fit_1R"]["r2"], "1R_da": da1R,
            "1R_da_per_Z": (da1R / Zc) if Zc > 1e-6 else 0.0,
            "local_quartic_1T": loc_q,
        }

    # Exp 2B: Hot reacting bases with local-quartic passive decomposition & like-for-like spreads (Checklist #5, #8)
    exp2b = {}
    for bk, tag in exp2b_pairs:
        b = bases[bk]; r = sims[f"e2b_lin_{tag}"]
        exp2b[tag] = {
            "rhs_max": b["rhs_max"], "x_f": b["x_f"], "x_boil": b["x_boil"], "n90": b["n90"],
            "Z_ch": b["Z_ch"], "rl_exit_frac": b["rl_exit_frac"],
            "local_quartic_1T": compute_local_quartic_passive_1T(b),
            "fit_1T": r["fit_1T"], "open_m_err": r["open_m_err"], "open_E_err": r["open_E_err"],
        }
    exp2b["48_nth60_iso_vl"] = {"fit_1T": sims["e2b_lin_48_nth60_iso_vl"]["fit_1T"]}
    exp2b["48_nth60_gate_vl"] = {"fit_1T": sims["e2b_lin_48_nth60_gate_vl"]["fit_1T"]}
    exp2b["48_eq_drift_gate_vl"] = {
        "p_end": sims["e2b_eq_drift_48_gate_vl"]["p_end"],
        "p_rms_max": float(np.max(sims["e2b_eq_drift_48_gate_vl"]["p_rms"])),
    }
    # Explicit like-for-like limiter & axial spreads (Checklist #8)
    iso_3 = [exp2b[k]["fit_1T"]["alpha_cos"] for k in ("48_iso_vl", "48_iso_va", "48_iso_mm")]
    gat_3 = [exp2b[k]["fit_1T"]["alpha_cos"] for k in ("48_gate_tT055_vl", "48_gate_tT055_va", "48_gate_tT055_mm")]
    exp2b_summary = {
        "spread_3lim_iso": float(max(iso_3) - min(iso_3)),
        "spread_3lim_gate": float(max(gat_3) - min(gat_3)),
        "spread_VL_vA_iso_48": float(abs(exp2b["48_iso_vl"]["fit_1T"]["alpha_cos"] - exp2b["48_iso_va"]["fit_1T"]["alpha_cos"])),
        "spread_VL_vA_gate_48": float(abs(exp2b["48_gate_tT055_vl"]["fit_1T"]["alpha_cos"] - exp2b["48_gate_tT055_va"]["fit_1T"]["alpha_cos"])),
        "spread_VL_vA_iso_64": float(abs(exp2b["64_iso_vl"]["fit_1T"]["alpha_cos"] - exp2b["64_iso_va"]["fit_1T"]["alpha_cos"])),
        "spread_VL_vA_gate_64": float(abs(exp2b["64_gate_tT055_vl"]["fit_1T"]["alpha_cos"] - exp2b["64_gate_tT055_va"]["fit_1T"]["alpha_cos"])),
        "axial_shift_48_64_iso_vl": float(exp2b["64_iso_vl"]["fit_1T"]["alpha_cos"] - exp2b["48_iso_vl"]["fit_1T"]["alpha_cos"]),
        "axial_shift_48_64_gate_vl": float(exp2b["64_gate_tT055_vl"]["fit_1T"]["alpha_cos"] - exp2b["48_gate_tT055_vl"]["fit_1T"]["alpha_cos"]),
        "decomp_obs_iso_to_gate": float(exp2b["48_gate_tT055_vl"]["fit_1T"]["alpha_cos"] - exp2b["48_iso_vl"]["fit_1T"]["alpha_cos"]),
        "decomp_obs_iso_to_matchZ": float(exp2b["48_iso_matchZ_vl"]["fit_1T"]["alpha_cos"] - exp2b["48_iso_vl"]["fit_1T"]["alpha_cos"]),
        "decomp_obs_matchZ_to_gate": float(exp2b["48_gate_tT055_vl"]["fit_1T"]["alpha_cos"] - exp2b["48_iso_matchZ_vl"]["fit_1T"]["alpha_cos"]),
        "decomp_obs_iso_to_sink": float(exp2b["48_sink_tT055_vl"]["fit_1T"]["alpha_cos"] - exp2b["48_iso_vl"]["fit_1T"]["alpha_cos"]),
        "decomp_passive_local_iso_to_gate": float(exp2b["48_gate_tT055_vl"]["local_quartic_1T"]["alpha_passive_local"]
                                                  - exp2b["48_iso_vl"]["local_quartic_1T"]["alpha_passive_local"]),
    }

    # Converged blowout cliff (Checklist #6)
    blowout_cliff = []
    for Tb_v, bk in [(0.36, "cliff_Tb036"), (0.38, "hot48_gate_tT055_vl"), (0.40, "cliff_Tb040"),
                     (0.42, "cliff_Tb042"), (0.45, "cliff_Tb045"), (0.46, "cliff_Tb046"),
                     (0.47, "cliff_Tb047"), (0.48, "cliff_Tb048")]:
        bc = bases[bk]
        blowout_cliff.append({
            "T_boil": Tb_v, "t_final": bc["t_final"], "rhs_max": bc["rhs_max"],
            "x_f": bc["x_f"], "x_boil": bc["x_boil"], "n90": bc["n90"],
            "p_ch_mean": bc["p_ch_mean"], "T_core_end": bc["T_core_end"],
            "rl_exit_frac": bc["rl_exit_frac"],
        })

    # Exp 3: Bare, Cavity Retuning, Multi-Period Linear k=0 & Long-Horizon Nonlinear (Checklist #1-#5, #10, m5)
    exp3_bare = {}
    for nm, _, _ in bare_specs:
        r = sims[nm]
        w_m = r["ts"] >= 30.0
        k0_s = float(np.mean(r["p_mean"][w_m] ** 2) / max(float(np.mean(r["p_rms"][w_m] ** 2)), 1e-16))
        exp3_bare[nm] = {
            "p_end": r["p_end"], "p_rms_35_45": r["p_rms_35_45"], "p_rms_late": r["p_rms_late"],
            "p_rms_late_max": r["p_rms_late_max"], "p_max_global": r["p_max_global"],
            "k0_share_pct": 100.0 * k0_s, "Tl_ch_end": r["Tl_ch_end"],
        }

    exp3_retune = {}
    for nm in ("e3_ctrl_lin1T_det169", "e3_ctrl_lin1T_ret145", "e3_ctrl_A08_psi065_det169", "e3_ctrl_A08_psi065_ret145"):
        r = sims[nm]
        exp3_retune[nm] = {
            "p_end": r["p_end"], "p_rms_late": r["p_rms_late"], "p_rms_35_45": r["p_rms_35_45"],
            "fit_1T": r["fit_1T"],
        }

    exp3_lin_k0 = {}
    for tT_tag, psi_list in [("tT055", (0.25, 0.30, 0.35, 0.45, 0.65)), ("tT150", (0.25, 0.35, 0.45, 0.65))]:
        for psi_v in psi_list:
            pt = f"{int(round(psi_v * 100)):03d}"
            nm = f"e3_lin_k0_{tT_tag}_psi{pt}"
            r = sims[nm]
            exp3_lin_k0[nm] = {
                "tau_T": 0.55 if tT_tag == "tT055" else 1.50, "psi": psi_v,
                "fit_k0_offset": fit_k0_multiwindow(r["ts"], r["p_mean"]),
                "p_mean_peak_20": peak_trend_20(r["ts"], r["p_mean"]),
            }

    exp3_ctrl_long = {}
    for nm in ("e3_ctrl_tT055_psi025_A08_t160", "e3_ctrl_tT055_psi025_A14_t160",
               "e3_ctrl_tT150_psi025_k0_t160", "e3_ctrl_tT150_psi065_k0_t160",
               "e3_ctrl_tT055_psi065_A14_t160"):
        r = sims[nm]
        ts_r = r["ts"]
        w_last40 = ts_r >= 120.0
        k0_s = float(np.mean(r["p_mean"][w_last40] ** 2) / max(float(np.mean(r["p_rms"][w_last40] ** 2)), 1e-16))
        exp3_ctrl_long[nm] = {
            "p_end": r["p_end"], "p_rms_120_160": float(np.mean(r["p_rms"][w_last40])),
            "p_max_global": r["p_max_global"], "k0_share_pct": 100.0 * k0_s,
            "p_mean_peak_20": peak_trend_20(ts_r, r["p_mean"]),
            "p_rms_peak_20": peak_trend_20(ts_r, r["p_rms"]),
            "Tl_ch_end": r["Tl_ch_end"],
        }

    # Exp 4: Multi-Seed Long-Horizon Stationary Stochastic Ensembles + PSD peak (Checklist #9)
    def _stoch_long(name: str, t_stat: float) -> dict:
        r = sims[name]
        ts_r = r["ts"]
        m_st = ts_r >= t_stat
        pm = r["p_mean"][m_st]
        pr = r["p_rms"][m_st]
        dt_s = float(np.mean(np.diff(ts_r[m_st])))
        yc = pm - np.mean(pm)
        fft_v = np.abs(np.fft.rfft(yc)) ** 2 / max(len(yc), 1)
        freqs = np.fft.rfftfreq(len(yc), dt_s) * 2.0 * np.pi
        ipk = int(np.argmax(fft_v[1:]) + 1) if len(fft_v) > 2 else 0
        k0_s = float(np.mean(pm ** 2) / max(float(np.mean(pr ** 2)), 1e-16))
        return {
            "p_end": r["p_end"],
            "p_rms_stat_mean": float(np.mean(pr)),
            "p_rms_stat_max": float(np.max(pr)),
            "p_rms_time_rms": float(np.sqrt(np.mean(pr ** 2))),
            "p_max_global": r["p_max_global"],
            "k0_share_pct": 100.0 * k0_s,
            "psd_omega_peak": float(freqs[ipk]),
            "rms_bins_40": [float(np.mean(r["p_rms"][(ts_r >= a) & (ts_r <= a + 40.0)])) for a in range(0, int(ts_r[-1]), 40)],
        }

    ens_p25_s4 = {f"sd{sd}": _stoch_long(f"e4_stoch48_psi025_s0040_sd{sd}", 100.0) for sd in (11, 22, 33)}
    ens_p65_s4 = {f"sd{sd}": _stoch_long(f"e4_stoch48_psi065_s0040_sd{sd}", 100.0) for sd in (11, 22, 33)}
    ens_p65_s2 = {f"sd{sd}": _stoch_long(f"e4_stoch48_psi065_s0020_sd{sd}", 80.0) for sd in (11, 22, 33)}

    def _ens_stats(ens: dict) -> dict:
        vals = [v["p_rms_stat_mean"] for v in ens.values()]
        maxs = [v["p_rms_stat_max"] for v in ens.values()]
        return {
            "mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)),
            "min": float(np.min(vals)), "max": float(np.max(vals)),
            "peak_max_mean": float(np.mean(maxs)), "seeds": ens,
        }

    exp4 = {
        "cp48_rel_L2": cp_rel_L2, "cp48_rel_end": cp_rel_end,
        "cp48_fine_end": cp_f["p_end"], "cp48_coarse_end": cp_c["p_end"],
        "psi025_s0040_t200": _ens_stats(ens_p25_s4),
        "psi065_s0040_t200": _ens_stats(ens_p65_s4),
        "psi065_s0020_t160": _ens_stats(ens_p65_s2),
    }

    metrics = {
        "entry": "022",
        "kernel_sha": get_kernel_sha(),
        "script_sha": get_script_sha(),
        "exp1": exp1,
        "exp2a_cold48": exp2a,
        "exp2b_hot_limiters": exp2b,
        "exp2b_summary": exp2b_summary,
        "exp2b_blowout_cliff": blowout_cliff,
        "exp3_bare": exp3_bare,
        "exp3_retune": exp3_retune,
        "exp3_lin_k0": exp3_lin_k0,
        "exp3_ctrl_long": exp3_ctrl_long,
        "exp4_stochastic": exp4,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mpath = OUT_DIR / "exp022_metrics.json"
    with open(mpath, "w") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)
    print(f"[Metrics] Saved deterministic {mpath} (allow_nan=False, zero wall_s OK!)")

    # =========================================================================
    # Generate 3 Hardened Publication-Grade Figures (zero backticks in titles!)
    # =========================================================================
    plt.rcParams.update({"font.size": 9.3, "axes.grid": True, "grid.alpha": 0.28, "figure.dpi": 150})

    # Figure 1: Coupled Thermo-Viscous Marble Quartic Benchmark & Cold 48xs Bell (Z_ch-normalized)
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4))
    Z_bm = 0.35
    tT_grid = np.logspace(-2, 1.3, 180)
    ax = axes[0]
    a_th_1T = [-marble_thermoviscous_root(S11, Z_bm, 1e8, 1.5, tt)[0] for tt in tT_grid]
    a_cp_1T = [-marble_thermoviscous_root(S11, Z_bm, 0.55, 1.5, tt)[0] for tt in tT_grid]
    a_v_1T = -marble_thermoviscous_root(S11, Z_bm, 0.55, 0.0, 0.55)[0]
    ax.semilogx(tT_grid, a_th_1T, "C0-", lw=2.0, label="Pure thermal (exact cubic)")
    ax.semilogx(tT_grid, a_cp_1T, "C3-", lw=2.0, label="Coupled (tau_v=0.55, quartic)")
    ax.axhline(a_v_1T, color="C1", ls="--", lw=1.4, label="Isothermal drag only")
    for r in exp1["marble_bm"]:
        if r["case"].startswith("pure_th"):
            ax.plot(r["tau_T"], -r["pde_da1T"], "o", color="C0", ms=6.5, mec="k", mew=0.6)
        elif r["case"].startswith("coup"):
            ax.plot(r["tau_T"], -r["pde_da1T"], "s", color="C3", ms=6.5, mec="k", mew=0.6)
    ax.set_xlabel(r"Thermal relaxation time $\tau_T$")
    ax.set_ylabel(r"1T attenuation $-\Delta\alpha$ ($Z = 0.35, \kappa_c = 1.5$)")
    ax.set_title("1T Marble-Temkin-Dobbins Quartic vs. 3D PDE")
    ax.legend(fontsize=7.8, loc="center right")

    ax = axes[1]
    a_th_1R = [-marble_thermoviscous_root(S02, Z_bm, 1e8, 1.5, tt)[0] for tt in tT_grid]
    a_cp_1R = [-marble_thermoviscous_root(S02, Z_bm, 0.55, 1.5, tt)[0] for tt in tT_grid]
    a_v_1R = -marble_thermoviscous_root(S02, Z_bm, 0.55, 0.0, 0.55)[0]
    ax.semilogx(tT_grid, a_th_1R, "C0-", lw=2.0, label="Pure thermal (exact cubic)")
    ax.semilogx(tT_grid, a_cp_1R, "C3-", lw=2.0, label="Coupled (tau_v=0.55, quartic)")
    ax.axhline(a_v_1R, color="C1", ls="--", lw=1.4, label="Isothermal drag only")
    for r in exp1["marble_bm"]:
        if r["case"].startswith("pure_th"):
            ax.plot(r["tau_T"], -r["pde_da1R"], "o", color="C0", ms=6.5, mec="k", mew=0.6)
        elif r["case"].startswith("coup"):
            ax.plot(r["tau_T"], -r["pde_da1R"], "s", color="C3", ms=6.5, mec="k", mew=0.6)
    ax.set_xlabel(r"Thermal relaxation time $\tau_T$")
    ax.set_ylabel(r"1R attenuation $-\Delta\alpha$ ($Z = 0.35, \kappa_c = 1.5$)")
    ax.set_title("1R Marble-Temkin-Dobbins Quartic vs. 3D PDE")
    ax.legend(fontsize=7.8, loc="center right")

    ax = axes[2]
    tags_c = ["isodrag", "pureth", "coupled"]
    lbls_c = [f"Iso Drag\n(Z={exp2a['isodrag']['Z_ch']:.2f})",
              f"Pure Thermal\n(Z={exp2a['pureth']['Z_ch']:.2f})",
              f"Coupled\n(Z={exp2a['coupled']['Z_ch']:.2f})"]
    x_pos = np.arange(len(tags_c))
    w_bar = 0.34
    da1t_z = [-exp2a[t]["1T_da_per_Z"] for t in tags_c]
    da1r_z = [-exp2a[t]["1R_da_per_Z"] for t in tags_c]
    ax.bar(x_pos - w_bar/2, da1t_z, w_bar, color="C0", label="Cold 48xs Bell 1T (-da/Z)")
    ax.bar(x_pos + w_bar/2, da1r_z, w_bar, color="C3", label="Cold 48xs Bell 1R (-da/Z)")
    for idx_b, (v1, v2) in enumerate(zip(da1t_z, da1r_z)):
        ax.text(idx_b - w_bar/2, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.8)
        ax.text(idx_b + w_bar/2, v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x_pos); ax.set_xticklabels(lbls_c)
    ax.set_ylabel(r"Loading-normalized damping $-\Delta\alpha / Z_{\rm ch}$")
    ax.set_title("Cold Frozen-Chemistry 48xs Bell (Actual Z_ch)")
    ax.set_ylim(0, max(da1r_z) * 1.24)
    ax.legend(fontsize=7.6, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp022_thermoviscous_marble.png", dpi=150)
    plt.close(fig)

    # Figure 2: Converged Blowout Cliff, 2x2 Matched-Z Bare-1T Decomposition & Like-for-Like Limiters
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4))
    ax = axes[0]
    tb_arr = [c["T_boil"] for c in blowout_cliff]
    xf_arr = [c["x_f"] for c in blowout_cliff]
    pc_arr = [c["p_ch_mean"] for c in blowout_cliff]
    ax.plot(tb_arr, xf_arr, "o-", color="C0", lw=2.0, ms=6.5, label=r"Flame centroid $x_f$ (converged)")
    ax.axvline(0.38, color="C2", ls="--", lw=1.2, label=r"Nominal $T_{\rm boil}=0.38$")
    ax.axvspan(0.46, 0.48, color="C3", alpha=0.14, label="Blowout cliff")
    ax.set_xlabel(r"Sigmoid midpoint $T_{\rm boil}$ ($\Delta T = 0.05$)")
    ax.set_ylabel(r"Flame centroid $x_f$", color="C0")
    ax2 = ax.twinx()
    ax2.plot(tb_arr, pc_arr, "s--", color="C3", lw=1.6, ms=5.5, label=r"Mean $\bar{p}_{\rm ch}$")
    ax2.set_ylabel(r"Chamber mean pressure $\bar{p}_{\rm ch}$", color="C3")
    ax2.set_ylim(0.35, 0.95)
    ax.set_title("Converged Vaporization-Onset Blowout Cliff (t=1200)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="center left")

    ax = axes[1]
    cats = ["Iso\nZ=0.14", "Sink\nZ=0.14", "Iso MatchZ\nZ=0.29", "Sigmoid\nZ=0.29"]
    keys_2x2 = ["48_iso_vl", "48_sink_tT055_vl", "48_iso_matchZ_vl", "48_gate_tT055_vl"]
    obs_a = [exp2b[k]["fit_1T"]["alpha_cos"] for k in keys_2x2]
    pas_a = [exp2b[k]["local_quartic_1T"]["alpha_passive_local"] for k in keys_2x2]
    x_d = np.arange(len(cats))
    ax.bar(x_d - 0.18, obs_a, 0.34, color="C0", label=r"Observed 3D PDE $\alpha_{1T}$")
    ax.bar(x_d + 0.18, pas_a, 0.34, color="C1", alpha=0.82, label=r"Passive local-quartic $\alpha$")
    ax.axhline(0.0, color="k", lw=0.9)
    for idx_b, (v1, v2) in enumerate(zip(obs_a, pas_a)):
        ax.text(idx_b - 0.18, v1 - 0.003, f"{v1:+.3f}", ha="center", va="top", fontsize=7.4)
        ax.text(idx_b + 0.18, v2 - 0.003, f"{v2:+.3f}", ha="center", va="top", fontsize=7.4)
    ax.set_xticks(x_d); ax.set_xticklabels(cats)
    ax.set_ylabel(r"Bare 48xs 1T rate $\alpha_{1T}$")
    ax.set_ylim(min(min(obs_a), min(pas_a)) * 1.24, 0.005)
    ax.set_title("2x2 Bare-1T Mechanism Decomposition (Loading vs. Thermal)")
    ax.legend(fontsize=7.4, loc="lower left")

    ax = axes[2]
    x_l = np.arange(4)
    lbls_l = ["48xs\nvan Leer", "48xs\nvan Albada", "48xs\nminmod", "64xs\nvan Leer"]
    a_iso_l = [exp2b[k]["fit_1T"]["alpha_cos"] for k in ("48_iso_vl", "48_iso_va", "48_iso_mm", "64_iso_vl")]
    a_gat_l = [exp2b[k]["fit_1T"]["alpha_cos"] for k in ("48_gate_tT055_vl", "48_gate_tT055_va", "48_gate_tT055_mm", "64_gate_tT055_vl")]
    ax.bar(x_l - 0.18, a_iso_l, 0.34, color="C1", label="Isothermal (kappa_c = 0)")
    ax.bar(x_l + 0.18, a_gat_l, 0.34, color="C0", label="Non-iso sigmoid (tau_T = 0.55)")
    ax.axhline(0.0, color="k", lw=0.9)
    for idx_b, (v1, v2) in enumerate(zip(a_iso_l, a_gat_l)):
        ax.text(idx_b - 0.18, v1 + (0.002 if v1 >= 0 else -0.003), f"{v1:+.3f}", ha="center", va="bottom" if v1 >= 0 else "top", fontsize=7.3)
        ax.text(idx_b + 0.18, v2 - 0.003, f"{v2:+.3f}", ha="center", va="top", fontsize=7.3)
    ax.set_xticks(x_l); ax.set_xticklabels(lbls_l)
    ax.set_ylabel(r"Bare 1T linear rate $\alpha_{1T}$")
    ax.set_ylim(min(a_gat_l) * 1.22, max(max(a_iso_l), 0.0) + 0.012)
    ax.set_title("Like-for-Like Limiter & 48xs-to-64xs Audit")
    ax.legend(fontsize=7.4, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp022_preheating_limiters.png", dpi=150)
    plt.close(fig)

    # Figure 3: Linear k=0 Stability Bracket, t=160 Controlled Runs & t=200 Multi-Seed Stochastic Ensembles
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4))
    ax = axes[0]
    p55 = [0.25, 0.30, 0.35, 0.45, 0.65]
    a55 = [exp3_lin_k0[f"e3_lin_k0_tT055_psi{int(round(p*100)):03d}"]["fit_k0_offset"]["alpha_full"] for p in p55]
    e55_lo = [a - exp3_lin_k0[f"e3_lin_k0_tT055_psi{int(round(p*100)):03d}"]["fit_k0_offset"]["alpha_min"] for a, p in zip(a55, p55)]
    e55_hi = [exp3_lin_k0[f"e3_lin_k0_tT055_psi{int(round(p*100)):03d}"]["fit_k0_offset"]["alpha_max"] - a for a, p in zip(a55, p55)]
    p150 = [0.25, 0.35, 0.45, 0.65]
    a150 = [exp3_lin_k0[f"e3_lin_k0_tT150_psi{int(round(p*100)):03d}"]["fit_k0_offset"]["alpha_full"] for p in p150]
    e150_lo = [a - exp3_lin_k0[f"e3_lin_k0_tT150_psi{int(round(p*100)):03d}"]["fit_k0_offset"]["alpha_min"] for a, p in zip(a150, p150)]
    e150_hi = [exp3_lin_k0[f"e3_lin_k0_tT150_psi{int(round(p*100)):03d}"]["fit_k0_offset"]["alpha_max"] - a for a, p in zip(a150, p150)]
    ax.errorbar(p55, a55, yerr=[e55_lo, e55_hi], fmt="o-", color="C0", lw=2.0, capsize=4, label=r"$\tau_T = 0.55$ (offset fit, t=160)")
    ax.errorbar(p150, a150, yerr=[e150_lo, e150_hi], fmt="s--", color="C3", lw=2.0, capsize=4, label=r"$\tau_T = 1.50$ (offset fit, t=160)")
    ax.axhline(0.0, color="k", lw=1.0, ls=":")
    ax.set_xlabel(r"Feed-system stiffness $\psi = \Delta p_{\rm inj} / \bar{p}$")
    ax.set_ylabel(r"Linear k = 0 growth rate $\alpha_{k0}$")
    ax.set_title("Multi-Period Linear k = 0 Instability Bracket (wH = 1.45)")
    ax.legend(fontsize=7.6, loc="upper right")

    ax = axes[1]
    for nm, lbl, col, ls in [
        ("e3_ctrl_tT055_psi025_A08_t160", "psi=0.25 spin_1T A0=0.08 (grows)", "C0", "--"),
        ("e3_ctrl_tT055_psi025_A14_t160", "psi=0.25 spin_1T A0=0.14 (grows)", "C1", "-"),
        ("e3_ctrl_tT150_psi025_k0_t160",  "psi=0.25 bulk k=0 A0=0.15 (grows)", "C3", "-"),
        ("e3_ctrl_tT150_psi065_k0_t160",  "psi=0.65 bulk k=0 A0=0.15 (quench)", "C2", "-"),
        ("e3_ctrl_tT055_psi065_A14_t160", "psi=0.65 spin_1T A0=0.14 (quench)", "C4", "-."),
    ]:
        r = sims[nm]
        ax.semilogy(r["ts"], np.maximum(r["p_rms"], 1e-4), ls, color=col, lw=1.7, label=lbl)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Chamber pressure RMS (% of p_bar, log)")
    ax.set_title("Long-Horizon Controlled Runs (t = 160, Retuned wH = 1.45)")
    ax.legend(fontsize=6.9, loc="lower left")

    ax = axes[2]
    for sd, alpha_v in [(11, 0.55), (22, 0.85), (33, 0.55)]:
        r25 = sims[f"e4_stoch48_psi025_s0040_sd{sd}"]
        r65 = sims[f"e4_stoch48_psi065_s0040_sd{sd}"]
        lbl25 = f"psi=0.25 s=0.004 ({exp4['psi025_s0040_t200']['mean']:.2f}+/-{exp4['psi025_s0040_t200']['std']:.2f}%)" if sd == 22 else None
        lbl65 = f"psi=0.65 s=0.004 ({exp4['psi065_s0040_t200']['mean']:.2f}+/-{exp4['psi065_s0040_t200']['std']:.2f}%)" if sd == 22 else None
        ax.plot(r25["ts"], r25["p_rms"], color="C3", alpha=alpha_v, lw=1.4 if sd == 22 else 1.0, label=lbl25)
        ax.plot(r65["ts"], r65["p_rms"], color="C0", alpha=alpha_v, lw=1.5 if sd == 22 else 1.0, label=lbl65)
    r65_2 = sims["e4_stoch48_psi065_s0020_sd22"]
    ax.plot(r65_2["ts"], r65_2["p_rms"], "C2--", lw=1.5,
            label=f"psi=0.65 s=0.002 ({exp4['psi065_s0020_t160']['mean']:.2f}+/-{exp4['psi065_s0020_t160']['std']:.2f}%)")
    ax.axvspan(100, 200, color="gray", alpha=0.08)
    ax.set_xlabel("Time t (stationary window [100, 200] shaded)")
    ax.set_ylabel("Chamber pressure RMS (% of p_bar)")
    ax.set_title("3-Seed Long-Horizon Stochastic Ensembles (wH = 1.45)")
    ax.legend(fontsize=7.0, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp022_nonlinear_control_stochastic.png", dpi=150)
    plt.close(fig)

    print(f"[DONE] Hardened Entry 022 complete in {(time.time() - t0_wall) / 60.0:.1f} min!")


def _run_sim_wrapped_top(job):
    name, cfg, p_axi, extra = job
    cfg_key = {k: v for k, v in cfg.items() if k != "noise_spec"}
    if cfg.get("noise_spec"):
        cfg_key["noise_spec"] = {k: v for k, v in cfg["noise_spec"].items() if k != "dW_seq"}
    kp = _cache_key(f"sim_{name}", {"cfg": cfg_key, "extra": extra})
    if kp.exists():
        with open(kp, "rb") as f:
            return name, pickle.load(f)
    res = simulate_3d_ni_ns(**cfg, prim_base=p_axi)
    with open(kp, "wb") as f:
        pickle.dump(res, f)
    return name, res


if __name__ == "__main__":
    main()
