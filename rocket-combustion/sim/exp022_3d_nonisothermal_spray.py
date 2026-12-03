"""Entry 022: Non-Isothermal 3D Euler-Euler Spray (11-Equation C99 Kernel) —
Coupled Thermo-Viscous Marble-Temkin-Dobbins Damping, Priem-Heidmann Droplet
Heat-Up Vaporization Lag, Smooth C^inf van Albada Limiter Audit & Controlled Stability.

Upgrades Entry 020's 10-equation isothermal dilute two-phase Euler-Euler solver to an
11-equation non-isothermal Euler-Euler C99 solver (c_noniso_3d_kernel.c) supporting
three selectable TVD MUSCL limiters (0=van_leer, 1=minmod, 2=smooth C^inf van_albada):
  - Gas phase (6 conserved vars): rho_g, rho_g*u_g, rho_g*v_g, r*rho_g*w_g, E_g, rho_v
    with ideal gas EOS p = (gamma - 1)*(E_g - 0.5*rho_g*|u_g|^2) = rho_g*R*T_g.
  - Dispersed liquid phase (5 conserved vars): rho_l, rho_l*u_l, rho_l*v_l, r*rho_l*w_l,
    and liquid sensible thermal energy rho_l*e_l where e_l = c_l*(T_l - T_in0),
    c_l = kappa_c * c_p.
  - Exact Conserved Thermo-Viscous Interphase Exchange:
      F_d  = (rho_l / tau_d) * (u_l - u_g),
      Q_th = (rho_l * c_l / tau_T) * (T_g - T_l) * (1 + beta_T * slip_reg),
      w_vap = kv * rho_l * (p/P_bar)^alpha_p * (T_g/T_b)^alpha_T * Sh_eff * f_heat(T_l),
      f_heat(T_l) = 1 / (1 + exp(-(T_l - T_boil)/dT_boil))  [when heatup_gate=1].
    Total energy E_tot = E_g + rho_l*e_l + 0.5*rho_l*|u_l|^2 + Q_c*rho_v + H_l0*rho_l
    cancels all interphase drag, heat-transfer, vaporization, and Arrhenius sources identically.

Experiment Matrix:
  Exp 1: 11->10 bit-exact reduction, independent pure-NumPy 11-eq source parity,
         closed uniform active-heating+vap+Arrhenius machine-precision conservation,
         active-drag+heating+vap O(dt^2) energy convergence, periodic wavy-duct invariants,
         uniform-T_l advection preservation, rigid-body rotation torque (nr=8..64),
         and exact Coupled Thermo-Viscous Marble-Temkin-Dobbins Quartic Benchmark (1T & 1R).
  Exp 2: (2A) Cold frozen-chemistry (kv=Arxn=0, Z=0.35, kappa_c=1.5) 48xs 3D smooth bell
              isolating pure unconfounded thermal vs. Stokes vs. coupled acoustic damping.
         (2B) Hot reacting bare 48xs & 64xs bell: pure sensible heat sink (gate=0) vs.
              Priem-Heidmann droplet heat-up lag (gate=1, tau_T in {0.20, 0.55, 1.50})
              plus 3-limiter audit (van_leer vs. smooth C^inf van_albada vs. minmod).
  Exp 3: Nonlinear 48xs bare spin_1T bombs (A0=0.08, t=55) across isothermal, sensible-sink,
         and droplet-preheating regimes (beta_u=0, 15; van_leer vs. van_albada) contrasted
         with controlled 5-baffle + 5.0% cavity + psi=0.25 quench (A0=0.08, A0=0.14 to t=80,
         and bulk k=0 A0=0.15 to t=80 testing slow-preheating chugging).
  Exp 4: 48xs coupled-path Brownian dt-invariance near CFL + controlled 48xs stochastic
         robustness (sigma=0.0020 & 0.0040, t=55) under full non-isothermal preheating
         with convective Nusselt coupling (beta_T=10, beta_u=15).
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


def _cache_key(prefix: str, spec: dict) -> Path:
    payload = json.dumps({"sha": get_kernel_sha(), "prefix": prefix, "spec": spec}, sort_keys=True)
    h = hashlib.sha256(payload.encode()).hexdigest()[:16]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{prefix}_{h}.pkl"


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
        bm_rows.append({
            "case": cname, "tau_v": tv, "kappa_c": kc, "tau_T": tT,
            "th_a1T": th_a1T, "pde_da1T": pde_da1T, "da1T_err": abs(pde_da1T - th_a1T),
            "th_w1T": th_w1T, "pde_w1T": r1T["fit_1T"]["omega"], "w1T_rel_pct": 100.0 * abs(r1T["fit_1T"]["omega"] - th_w1T) / th_w1T,
            "th_a1R": th_a1R, "pde_da1R": pde_da1R, "da1R_err": abs(pde_da1R - th_a1R),
            "th_w1R": th_w1R, "pde_w1R": r1R["fit_1R"]["omega"], "w1R_rel_pct": 100.0 * abs(r1R["fit_1R"]["omega"] - th_w1R) / th_w1R,
        })
    out["marble_bm_clean_a0"] = {"1T": a0_1T, "1R": a0_1R}
    out["marble_bm"] = bm_rows
    max_w_err = max(max(r["w1T_rel_pct"], r["w1R_rel_pct"]) for r in bm_rows)
    max_a_err = max(max(r["da1T_err"], r["da1R_err"]) for r in bm_rows)
    print(f"  Exp 1 done: red10={out['red10_rhs_diff']:.2e}, src11={out['numpy_11eq_source_rel_err']:.2e}, "
          f"O(dt^2)={out['active_odt2_ratios'][0]:.2f}x/{out['active_odt2_ratios'][1]:.2f}x, "
          f"unif_Tl={out['uniform_Tl_advection_err']:.2e}, Marble max_w={max_w_err:.3f}%, max_da={max_a_err:.4f}")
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
        # Cold frozen-chemistry 48xs bases (Theta=1.0 -> T_in = T_b = 0.80, zero flame confound!)
        "cold48_clean":   dict(nx=48, nr=14, sp_override=dict(Theta=1.0, Y_l_in=0.0, kv=0.0, Arxn=0.0, tau_d=0.0, kappa_c=0.0, tau_T=0.0)),
        "cold48_isodrag": dict(nx=48, nr=14, sp_override=dict(Theta=1.0, Y_l_in=Y_l_cold, kv=0.0, Arxn=0.0, tau_d=0.55, kappa_c=0.0, tau_T=0.55)),
        "cold48_pureth":  dict(nx=48, nr=14, sp_override=dict(Theta=1.0, Y_l_in=Y_l_cold, kv=0.0, Arxn=0.0, tau_d=1e8, kappa_c=1.5, tau_T=0.55)),
        "cold48_coupled": dict(nx=48, nr=14, sp_override=dict(Theta=1.0, Y_l_in=Y_l_cold, kv=0.0, Arxn=0.0, tau_d=0.55, kappa_c=1.5, tau_T=0.55)),
        # Hot reacting 48xs bases across limiters (van_leer, van_albada, minmod) & thermal regimes
        "hot48_iso_vl":       dict(nx=48, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, limiter="van_leer")),
        "hot48_iso_va":       dict(nx=48, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, limiter="van_albada")),
        "hot48_iso_mm":       dict(nx=48, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, limiter="minmod")),
        "hot48_sink_tT055_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=0, limiter="van_leer")),
        "hot48_sink_tT055_va": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=0, limiter="van_albada")),
        "hot48_gate_tT020_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.20, heatup_gate=1, limiter="van_leer")),
        "hot48_gate_tT055_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, limiter="van_leer")),
        "hot48_gate_tT055_va": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, limiter="van_albada")),
        "hot48_gate_tT055_mm": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, limiter="minmod")),
        "hot48_gate_tT150_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=1.50, heatup_gate=1, limiter="van_leer")),
        # Matched beta_u=15 (& beta_T=10) hot reacting 48xs bases for Exp 3 & Exp 4
        "hot48_iso_bu15_vl":       dict(nx=48, nr=14, sp_override=dict(kappa_c=0.0, heatup_gate=0, beta_u=15.0, limiter="van_leer")),
        "hot48_sink_tT055_bu15_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=0, beta_u=15.0, limiter="van_leer")),
        "hot48_gate_tT055_bu15_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, limiter="van_leer")),
        "hot48_gate_tT055_bu15_va": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, limiter="van_albada")),
        "hot48_gate_tT150_bu15_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=1.50, heatup_gate=1, beta_u=15.0, limiter="van_leer")),
        "hot48_gate_tT055_bu15_bT10_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, beta_T=10.0, limiter="van_leer")),
        # 64xs axial refinement bases (van_leer & smooth van_albada)
        "hot64_gate_tT055_vl": dict(nx=64, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, limiter="van_leer")),
        "hot64_gate_tT055_va": dict(nx=64, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, limiter="van_albada")),
        # Priem-Heidmann droplet-preheating blowout cliff scan (T_boil = 0.36..0.48 at tau_T=0.55)
        "cliff_Tb036": dict(nx=48, nr=14, t_max=250.0, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, T_boil=0.36, limiter="van_leer")),
        "cliff_Tb040": dict(nx=48, nr=14, t_max=250.0, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, T_boil=0.40, limiter="van_leer")),
        "cliff_Tb042": dict(nx=48, nr=14, t_max=250.0, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, T_boil=0.42, limiter="van_leer")),
        "cliff_Tb045": dict(nx=48, nr=14, t_max=250.0, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, T_boil=0.45, limiter="van_leer")),
        "cliff_Tb048": dict(nx=48, nr=14, t_max=250.0, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, T_boil=0.48, limiter="van_leer")),
    }
    print(f"[Bases] Relaxing {len(base_specs)} matched global-dt axisymmetric 11-eq bases across 10 workers...")
    bases: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_run_base_job, (k, v)): k for k, v in base_specs.items()}
        for f in as_completed(futs):
            k, b = f.result()
            bases[k] = b
    for k in ("hot48_iso_vl", "hot48_sink_tT055_vl", "hot48_gate_tT020_vl", "hot48_gate_tT055_vl",
              "hot48_gate_tT055_va", "hot48_gate_tT055_mm", "hot48_gate_tT150_vl",
              "hot64_gate_tT055_vl", "hot64_gate_tT055_va"):
        b = bases[k]
        print(f"  base {k:24s}: rhs={b['rhs_max']:.2e}, x_f={b['x_f']:.4f}, x_boil={b['x_boil']:.4f}, n90={b['n90']}, rl_ex={b['rl_exit_frac']:.3f}")

    # =========================================================================
    # Build 34-Run 3D Simulation Suite (Exp 2, Exp 3, Exp 4)
    # =========================================================================
    # Control package matching Entries 019-021: 5 partial-span no-slip baffles + 5.0% cavities + psi=0.25
    CAV_5PCT = [
        dict(n_cav=5, beta=0.035, wH=1.69, xiH=0.075, sigma_o=0.24, r_lo=0.72, r_hi=1.00, sector_clip=True, nonlinear=True),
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

    # --- Exp 2A: Cold Frozen-Chemistry 48xs Bell (8 runs: clean/isodrag/pureth/coupled x 1T/1R) ---
    for bk, tag in [("cold48_clean", "clean"), ("cold48_isodrag", "isodrag"),
                    ("cold48_pureth", "pureth"), ("cold48_coupled", "coupled")]:
        add_sim(f"e2a_cold48_{tag}_1T", bk, dict(init_type="spin_1T", A0=1e-4, t_end=16.0, dt_samp=0.12))
        add_sim(f"e2a_cold48_{tag}_1R", bk, dict(init_type="mode_1R", A0=1e-4, t_end=14.0, dt_samp=0.10))

    # --- Exp 2B: Hot Reacting Bare Linear 1T (11 runs: 3 limiters x iso/sink/gate + tau_T sweep + 64xs) ---
    for bk, tag in [
        ("hot48_iso_vl", "48_iso_vl"),
        ("hot48_iso_va", "48_iso_va"),
        ("hot48_iso_mm", "48_iso_mm"),
        ("hot48_sink_tT055_vl", "48_sink_tT055_vl"),
        ("hot48_sink_tT055_va", "48_sink_tT055_va"),
        ("hot48_gate_tT020_vl", "48_gate_tT020_vl"),
        ("hot48_gate_tT055_vl", "48_gate_tT055_vl"),
        ("hot48_gate_tT055_va", "48_gate_tT055_va"),
        ("hot48_gate_tT055_mm", "48_gate_tT055_mm"),
        ("hot48_gate_tT150_vl", "48_gate_tT150_vl"),
        ("hot64_gate_tT055_vl", "64_gate_tT055_vl"),
        ("hot64_gate_tT055_va", "64_gate_tT055_va"),
    ]:
        add_sim(f"e2b_lin_{tag}", bk, dict(init_type="spin_1T", A0=1e-4, t_end=18.0, dt_samp=0.15, track_open_budget=(tag == "48_gate_tT055_vl")))
    # Azimuthal refinement (n_theta=60) + unforced A0=0 equilibrium drift check on 48xs
    add_sim("e2b_lin_48_nth60_iso_vl", "hot48_iso_vl", dict(nth=60, init_type="spin_1T", A0=1e-4, t_end=18.0, dt_samp=0.15))
    add_sim("e2b_lin_48_nth60_gate_vl", "hot48_gate_tT055_vl", dict(nth=60, init_type="spin_1T", A0=1e-4, t_end=18.0, dt_samp=0.15))
    add_sim("e2b_eq_drift_48_gate_vl", "hot48_gate_tT055_vl", dict(init_type="none", A0=0.0, t_end=18.0, dt_samp=0.20))

    # --- Exp 3: Nonlinear Bare Bombs vs. Controlled 5-Baffle + 5.0% Cavity + psi=0.25 Quench (11 runs) ---
    for bk, tag in [
        ("hot48_iso_vl", "bare_iso_bu0_vl"),
        ("hot48_iso_bu15_vl", "bare_iso_bu15_vl"),
        ("hot48_sink_tT055_bu15_vl", "bare_sink_tT055_bu15_vl"),
        ("hot48_gate_tT055_vl", "bare_gate_tT055_bu0_vl"),
        ("hot48_gate_tT055_bu15_vl", "bare_gate_tT055_bu15_vl"),
        ("hot48_gate_tT055_bu15_va", "bare_gate_tT055_bu15_va"),
        ("hot48_gate_tT150_bu15_vl", "bare_gate_tT150_bu15_vl"),
    ]:
        add_sim(f"e3_{tag}", bk, dict(init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25))

    # Controlled 5-baffle + 5.0% cavity + psi=0.25 stress suite
    add_sim("e3_ctrl_gate_tT055_A08", "hot48_gate_tT055_bu15_vl",
            dict(init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.25))
    add_sim("e3_ctrl_gate_tT150_A08", "hot48_gate_tT150_bu15_vl",
            dict(init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.25))
    add_sim("e3_ctrl_gate_tT055_A14_t80", "hot48_gate_tT055_bu15_vl",
            dict(init_type="spin_1T", A0=0.14, t_end=80.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.25))
    add_sim("e3_ctrl_gate_tT150_k0_t80", "hot48_gate_tT150_bu15_vl",
            dict(init_type="bulk_k0", A0=0.15, t_end=80.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.25))
    # Priem-Heidmann k=0 chugging feed-stiffening bracket (psi = 0.25 -> 0.45 -> 0.65)
    add_sim("e3_ctrl_lin_k0_psi025", "hot48_gate_tT055_bu15_vl",
            dict(init_type="bulk_k0", A0=1e-3, t_end=60.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.25))
    add_sim("e3_ctrl_lin_k0_psi045", "hot48_gate_tT055_bu15_vl",
            dict(init_type="bulk_k0", A0=1e-3, t_end=60.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.45))
    add_sim("e3_ctrl_lin_k0_psi065", "hot48_gate_tT055_bu15_vl",
            dict(init_type="bulk_k0", A0=1e-3, t_end=60.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.65))
    add_sim("e3_ctrl_gate_tT055_psi045_A08", "hot48_gate_tT055_bu15_vl",
            dict(init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.45))
    add_sim("e3_ctrl_gate_tT055_psi065_A08", "hot48_gate_tT055_bu15_vl",
            dict(init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.65))
    add_sim("e3_ctrl_gate_tT150_psi065_k0_t80", "hot48_gate_tT150_bu15_vl",
            dict(init_type="bulk_k0", A0=0.15, t_end=80.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.65))

    # --- Exp 4: 48xs Coupled-Path Brownian Invariance + Controlled Stochastic Robustness (4 runs) ---
    # Note: dW_seq not JSON-serializable in cache key, so pass via key_extra tag instead!
    b_st = bases["hot48_gate_tT055_bu15_bT10_vl"]
    sim_jobs.append((
        "e4_cp48_fine",
        dict(nx=48, nr=14, nth=40, sp_override=b_st["sp"], init_type="none", A0=0.0, t_end=4.0, dt_samp=0.10,
             fixed_dt=2.5e-4, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.25,
             noise_spec=dict(sigma=0.0020, dW_seq=dW_f)),
        b_st["P_axi"], {"base": "hot48_gate_tT055_bu15_bT10_vl", "cp": "fine_2.5e-4_4242"},
    ))
    sim_jobs.append((
        "e4_cp48_coarse",
        dict(nx=48, nr=14, nth=40, sp_override=b_st["sp"], init_type="none", A0=0.0, t_end=4.0, dt_samp=0.10,
             fixed_dt=5.0e-4, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.25,
             noise_spec=dict(sigma=0.0020, dW_seq=dW_c)),
        b_st["P_axi"], {"base": "hot48_gate_tT055_bu15_bT10_vl", "cp": "coarse_5.0e-4_4242"},
    ))
    add_sim("e4_stoch48_s0020", "hot48_gate_tT055_bu15_bT10_vl",
            dict(init_type="none", A0=0.0, t_end=55.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.25,
                 noise_spec=dict(sigma=0.0020, seed=11)))
    add_sim("e4_stoch48_s0040", "hot48_gate_tT055_bu15_bT10_vl",
            dict(init_type="none", A0=0.0, t_end=55.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.25,
                 noise_spec=dict(sigma=0.0040, seed=22)))
    add_sim("e4_stoch48_psi065_s0020", "hot48_gate_tT055_bu15_bT10_vl",
            dict(init_type="none", A0=0.0, t_end=55.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.65,
                 noise_spec=dict(sigma=0.0020, seed=11)))
    add_sim("e4_stoch48_psi065_s0040", "hot48_gate_tT055_bu15_bT10_vl",
            dict(init_type="none", A0=0.0, t_end=55.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_5PCT, feed_psi=0.65,
                 noise_spec=dict(sigma=0.0040, seed=22)))

    # Sort heaviest first (t_end * nx)
    def _cost(job):
        cfg = job[1]
        return float(cfg["t_end"]) * int(cfg["nx"]) * (1.2 if cfg.get("cav_spec") else 1.0)
    sim_jobs.sort(key=_cost, reverse=True)

    print(f"[Runner] Dispatching {len(sim_jobs)} 3D 11-eq simulations across 10 workers (heaviest first)...")
    sims: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_run_sim_wrapped_top, job): job[0] for job in sim_jobs}
        done_n = 0
        for f in as_completed(futs):
            name, res = f.result()
            sims[name] = res
            done_n += 1
            a1t = res["fit_1T"].get("alpha_cos", 0.0)
            print(f"  [{done_n:2d}/{len(sim_jobs)}] {name:30s}: p_late={res['p_rms_late']:6.2f}%, "
                  f"p_max={res['p_max_global']:4.2f}, a1T={a1t:+.4f}, Tl_end={res['Tl_ch_end']:.3f} "
                  f"(elapsed {time.time() - t0_wall:5.0f}s)", flush=True)

    # =========================================================================
    # Assemble Deterministic Metrics JSON (zero wall_s, allow_nan=False)
    # =========================================================================
    cp_f, cp_c = sims["e4_cp48_fine"], sims["e4_cp48_coarse"]
    cp_rel_L2 = float(np.linalg.norm(cp_f["p_rms"] - cp_c["p_rms"]) / max(np.linalg.norm(cp_f["p_rms"]), 1e-12))
    cp_rel_end = float(abs(cp_f["p_end"] - cp_c["p_end"]) / max(cp_f["p_end"], 1e-12))

    # Cold 48xs damping increments
    c0_1T = sims["e2a_cold48_clean_1T"]["fit_1T"]["alpha_cos"]
    c0_1R = sims["e2a_cold48_clean_1R"]["fit_1R"]["alpha_cos"]
    exp2a = {}
    for tag in ("clean", "isodrag", "pureth", "coupled"):
        r1T = sims[f"e2a_cold48_{tag}_1T"]
        r1R = sims[f"e2a_cold48_{tag}_1R"]
        exp2a[tag] = {
            "1T_alpha": r1T["fit_1T"]["alpha_cos"], "1T_omega": r1T["fit_1T"]["omega"],
            "1T_r2": r1T["fit_1T"]["r2"], "1T_da": r1T["fit_1T"]["alpha_cos"] - c0_1T,
            "1R_alpha": r1R["fit_1R"]["alpha_cos"], "1R_omega": r1R["fit_1R"]["omega"],
            "1R_r2": r1R["fit_1R"]["r2"], "1R_da": r1R["fit_1R"]["alpha_cos"] - c0_1R,
        }

    exp2b = {}
    for bk, tag in [
        ("hot48_iso_vl", "48_iso_vl"), ("hot48_iso_va", "48_iso_va"), ("hot48_iso_mm", "48_iso_mm"),
        ("hot48_sink_tT055_vl", "48_sink_tT055_vl"), ("hot48_sink_tT055_va", "48_sink_tT055_va"),
        ("hot48_gate_tT020_vl", "48_gate_tT020_vl"), ("hot48_gate_tT055_vl", "48_gate_tT055_vl"),
        ("hot48_gate_tT055_va", "48_gate_tT055_va"), ("hot48_gate_tT055_mm", "48_gate_tT055_mm"),
        ("hot48_gate_tT150_vl", "48_gate_tT150_vl"),
        ("hot64_gate_tT055_vl", "64_gate_tT055_vl"), ("hot64_gate_tT055_va", "64_gate_tT055_va"),
    ]:
        b = bases[bk]; r = sims[f"e2b_lin_{tag}"]
        exp2b[tag] = {
            "rhs_max": b["rhs_max"], "x_f": b["x_f"], "x_boil": b["x_boil"], "n90": b["n90"],
            "Z_ch": b["Z_ch"], "rl_exit_frac": b["rl_exit_frac"],
            "fit_1T": r["fit_1T"], "open_m_err": r["open_m_err"], "open_E_err": r["open_E_err"],
        }
    exp2b["48_nth60_iso_vl"] = {"fit_1T": sims["e2b_lin_48_nth60_iso_vl"]["fit_1T"]}
    exp2b["48_nth60_gate_vl"] = {"fit_1T": sims["e2b_lin_48_nth60_gate_vl"]["fit_1T"]}
    exp2b["48_eq_drift_gate_vl"] = {
        "p_end": sims["e2b_eq_drift_48_gate_vl"]["p_end"],
        "p_rms_max": float(np.max(sims["e2b_eq_drift_48_gate_vl"]["p_rms"])),
    }
    blowout_cliff = []
    for Tb_v, bk in [(0.36, "cliff_Tb036"), (0.38, "hot48_gate_tT055_vl"), (0.40, "cliff_Tb040"),
                     (0.42, "cliff_Tb042"), (0.45, "cliff_Tb045"), (0.48, "cliff_Tb048")]:
        bc = bases[bk]
        blowout_cliff.append({
            "T_boil": Tb_v, "rhs_max": bc["rhs_max"], "x_f": bc["x_f"], "x_boil": bc["x_boil"],
            "n90": bc["n90"], "p_ch_mean": bc["p_ch_mean"], "T_core_end": bc["T_core_end"],
            "rl_exit_frac": bc["rl_exit_frac"],
        })

    exp3 = {}
    for name in [
        "e3_bare_iso_bu0_vl", "e3_bare_iso_bu15_vl", "e3_bare_sink_tT055_bu15_vl",
        "e3_bare_gate_tT055_bu0_vl", "e3_bare_gate_tT055_bu15_vl", "e3_bare_gate_tT055_bu15_va",
        "e3_bare_gate_tT150_bu15_vl",
        "e3_ctrl_gate_tT055_A08", "e3_ctrl_gate_tT150_A08",
        "e3_ctrl_gate_tT055_A14_t80", "e3_ctrl_gate_tT150_k0_t80",
        "e3_ctrl_lin_k0_psi025", "e3_ctrl_lin_k0_psi045", "e3_ctrl_lin_k0_psi065",
        "e3_ctrl_gate_tT055_psi045_A08", "e3_ctrl_gate_tT055_psi065_A08", "e3_ctrl_gate_tT150_psi065_k0_t80",
    ]:
        r = sims[name]
        ts_r = r["ts"]
        w60_80 = (ts_r >= 60.0) & (ts_r <= 80.0)
        w_m = ts_r >= max(ts_r[-1] - 25.0, 20.0)
        k0_share = float(np.mean(r["p_mean"][w_m] ** 2) / max(float(np.mean(r["p_rms"][w_m] ** 2)), 1e-16))
        entry_d = {
            "p_end": r["p_end"], "p_rms_35_45": r["p_rms_35_45"], "p_rms_late": r["p_rms_late"],
            "p_rms_late_max": r["p_rms_late_max"], "p_max_global": r["p_max_global"],
            "p_rms_60_80": float(np.mean(r["p_rms"][w60_80])) if np.any(w60_80) else r["p_rms_late"],
            "k0_share_pct": 100.0 * k0_share,
            "Tl_ch_end": r["Tl_ch_end"], "Tg_ch_end": r["Tg_ch_end"],
        }
        if "lin_k0" in name:
            mk = (ts_r >= 10.0) & (ts_r <= 58.0)
            ak0, wk0, r2k0 = e21.fit_damped_cos(ts_r[mk], r["p_mean"][mk])
            entry_d["fit_k0"] = {"alpha_cos": ak0, "omega": wk0, "r2": r2k0}
        exp3[name] = entry_d

    def _stoch_summary(name: str) -> dict:
        r = sims[name]
        w_m = r["ts"] >= 25.0
        k0_s = float(np.mean(r["p_mean"][w_m] ** 2) / max(float(np.mean(r["p_rms"][w_m] ** 2)), 1e-16))
        return {
            "p_end": r["p_end"], "p_rms_late": r["p_rms_late"],
            "p_rms_late_max": r["p_rms_late_max"], "p_max_global": r["p_max_global"],
            "k0_share_pct": 100.0 * k0_s,
        }

    exp4 = {
        "cp48_rel_L2": cp_rel_L2, "cp48_rel_end": cp_rel_end,
        "cp48_fine_end": cp_f["p_end"], "cp48_coarse_end": cp_c["p_end"],
        "s0020_psi025": _stoch_summary("e4_stoch48_s0020"),
        "s0040_psi025": _stoch_summary("e4_stoch48_s0040"),
        "s0020_psi065": _stoch_summary("e4_stoch48_psi065_s0020"),
        "s0040_psi065": _stoch_summary("e4_stoch48_psi065_s0040"),
    }

    metrics = {
        "entry": "022",
        "kernel_sha": get_kernel_sha(),
        "exp1": exp1,
        "exp2a_cold48": exp2a,
        "exp2b_hot_limiters": exp2b,
        "exp2b_blowout_cliff": blowout_cliff,
        "exp3_nonlinear": exp3,
        "exp4_stochastic": exp4,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mpath = OUT_DIR / "exp022_metrics.json"
    with open(mpath, "w") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)
    print(f"[Metrics] Saved deterministic {mpath} (allow_nan=False, zero wall_s OK!)")

    # =========================================================================
    # Generate 3 Publication-Grade Figures (zero markdown backticks in titles!)
    # =========================================================================
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.28, "figure.dpi": 150})

    # Figure 1: Coupled Thermo-Viscous Marble Quartic Benchmark & Cold 48xs Bell
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    ax = axes[0]
    tT_grid = np.logspace(-2, 1.3, 180)
    a_th_1T = [-marble_thermoviscous_root(S11, Z_bm := 0.35, 1e8, 1.5, tt)[0] for tt in tT_grid]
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
    ax.set_ylabel(r"1T attenuation $-\Delta\alpha$ (Z = 0.35, $\kappa_c$ = 1.5)")
    ax.set_title("1T Marble-Temkin-Dobbins Quartic vs. 3D PDE")
    ax.legend(fontsize=8, loc="center right")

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
    ax.set_ylabel(r"1R attenuation $-\Delta\alpha$ (Z = 0.35, $\kappa_c$ = 1.5)")
    ax.set_title("1R Marble-Temkin-Dobbins Quartic vs. 3D PDE")
    ax.legend(fontsize=8, loc="center right")

    ax = axes[2]
    tags_c = ["isodrag", "pureth", "coupled"]
    lbls_c = ["Isothermal\nDrag Only", "Pure Thermal\n(No Drag)", "Coupled\nDrag + Thermal"]
    x_pos = np.arange(len(tags_c))
    w_bar = 0.34
    da1t_c = [-exp2a[t]["1T_da"] for t in tags_c]
    da1r_c = [-exp2a[t]["1R_da"] for t in tags_c]
    ax.bar(x_pos - w_bar/2, da1t_c, w_bar, color="C0", label="Cold 48xs Bell 1T")
    ax.bar(x_pos + w_bar/2, da1r_c, w_bar, color="C3", label="Cold 48xs Bell 1R")
    for idx_b, (v1, v2) in enumerate(zip(da1t_c, da1r_c)):
        ax.text(idx_b - w_bar/2, v1 + 0.004, f"{v1:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(idx_b + w_bar/2, v2 + 0.004, f"{v2:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x_pos); ax.set_xticklabels(lbls_c)
    ax.set_ylabel(r"Added bell damping $-\Delta\alpha$ vs. clean gas")
    ax.set_title("Cold Frozen-Chemistry 48xs Bell (Z = 0.35)")
    ax.set_ylim(0, max(da1r_c) * 1.22)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp022_thermoviscous_marble.png", dpi=150)
    plt.close(fig)

    # Figure 2: Hot Reacting Droplet Preheating Profile, Thermal Lag & 3-Limiter Audit
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    ax = axes[0]
    for bk, lbl, col, ls in [
        ("hot48_gate_tT020_vl", r"Heat-up $\tau_T = 0.20$", "C2", "-"),
        ("hot48_gate_tT055_vl", r"Heat-up $\tau_T = 0.55$", "C0", "-"),
        ("hot48_gate_tT150_vl", r"Heat-up $\tau_T = 1.50$", "C3", "-"),
        ("hot48_sink_tT055_vl", r"Sensible sink (no gate)", "C1", "--"),
    ]:
        b = bases[bk]
        ax.plot(b["xc_ch"], b["Tl_ax"], ls, color=col, lw=2.0, label=lbl + r" ($T_\ell$)")
    ax.plot(bases["hot48_gate_tT055_vl"]["xc_ch"], bases["hot48_gate_tT055_vl"]["Tg_ax"],
            ":", color="k", lw=1.6, label=r"Gas $T_g$ ($\tau_T=0.55$)")
    ax.axhline(NI_DEF["T_boil"], color="gray", ls="-.", lw=1.1, label=r"$T_{\rm boil} = 0.38$")
    ax.set_xlabel("Axial chamber coordinate x")
    ax.set_ylabel("Mass-averaged temperature T")
    ax.set_title("Droplet Preheating Lag Along 48xs Smooth Bell")
    ax.legend(fontsize=7.6, loc="lower right")

    ax = axes[1]
    tT_pts = [0.20, 0.55, 1.50]
    a_gate_vl = [exp2b[k]["fit_1T"]["alpha_cos"] for k in ("48_gate_tT020_vl", "48_gate_tT055_vl", "48_gate_tT150_vl")]
    xf_gate_vl = [exp2b[k]["x_f"] for k in ("48_gate_tT020_vl", "48_gate_tT055_vl", "48_gate_tT150_vl")]
    ax.plot(tT_pts, a_gate_vl, "o-", color="C0", lw=2.0, ms=7, label="48xs van Leer (heat-up gate)")
    ax.axhline(exp2b["48_iso_vl"]["fit_1T"]["alpha_cos"], color="C1", ls="--", lw=1.4, label="48xs van Leer (isothermal)")
    ax.axhline(exp2b["48_sink_tT055_vl"]["fit_1T"]["alpha_cos"], color="C2", ls=":", lw=1.6, label="48xs van Leer (sensible sink)")
    ax.axhline(0.0, color="k", lw=0.9, alpha=0.6)
    ax.plot(0.55, exp2b["64_gate_tT055_vl"]["fit_1T"]["alpha_cos"], "^", color="C3", ms=8, label="64xs van Leer (gate)")
    ax.plot(0.55, exp2b["64_gate_tT055_va"]["fit_1T"]["alpha_cos"], "D", color="C4", ms=7, label="64xs van Albada (gate)")
    for xv, av, xfv in zip(tT_pts, a_gate_vl, xf_gate_vl):
        ax.annotate(f"x_f={xfv:.2f}", (xv, av), textcoords="offset points", xytext=(6, 6), fontsize=7.5)
    ax.set_xlabel(r"Droplet thermal relaxation time $\tau_T$")
    ax.set_ylabel(r"Bare 1T linear growth rate $\alpha_{1T}$")
    ax.set_title("Thermal Sink vs. Preheating Lag Stability Shift")
    ax.legend(fontsize=7.3, loc="best")

    ax = axes[2]
    lims = ["van_leer", "van_albada", "minmod"]
    x_l = np.arange(len(lims))
    a_iso_l = [exp2b[k]["fit_1T"]["alpha_cos"] for k in ("48_iso_vl", "48_iso_va", "48_iso_mm")]
    a_gat_l = [exp2b[k]["fit_1T"]["alpha_cos"] for k in ("48_gate_tT055_vl", "48_gate_tT055_va", "48_gate_tT055_mm")]
    ax.bar(x_l - 0.18, a_iso_l, 0.34, color="C1", label="Isothermal (kappa_c = 0)")
    ax.bar(x_l + 0.18, a_gat_l, 0.34, color="C0", label="Non-iso heat-up (tau_T = 0.55)")
    ax.axhline(0.0, color="k", lw=0.9)
    for idx_b, (v1, v2) in enumerate(zip(a_iso_l, a_gat_l)):
        ax.text(idx_b - 0.18, v1 + (0.002 if v1 >= 0 else -0.004), f"{v1:+.3f}", ha="center", va="bottom" if v1 >= 0 else "top", fontsize=7.8)
        ax.text(idx_b + 0.18, v2 + (0.002 if v2 >= 0 else -0.004), f"{v2:+.3f}", ha="center", va="bottom" if v2 >= 0 else "top", fontsize=7.8)
    ax.set_xticks(x_l); ax.set_xticklabels(["van Leer", "van Albada\n(smooth C^inf)", "minmod"])
    ax.set_ylabel(r"Bare 48xs 1T linear rate $\alpha_{1T}$")
    ax.set_ylim(min(a_gat_l) * 1.18, 0.005)
    ax.set_title("3-Limiter Audit: Isothermal vs. Non-Isothermal")
    ax.legend(fontsize=7.8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp022_preheating_limiters.png", dpi=150)
    plt.close(fig)

    # Figure 3: Nonlinear Bare Bombs vs. Priem-Heidmann k=0 Chugging (psi=0.25 vs 0.65) & Stochastic Audit
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    ax = axes[0]
    for name, lbl, col, ls in [
        ("e3_bare_iso_bu15_vl", "Bare iso (beta_u=15, VL)", "C1", "--"),
        ("e3_bare_sink_tT055_bu15_vl", "Bare sink (no gate, VL)", "C2", "-."),
        ("e3_bare_gate_tT055_bu15_vl", "Bare heat-up tau_T=0.55 (VL)", "C0", "-"),
        ("e3_bare_gate_tT055_bu15_va", "Bare heat-up tau_T=0.55 (vA)", "C4", ":"),
        ("e3_bare_gate_tT150_bu15_vl", "Bare heat-up tau_T=1.50 (VL)", "C3", "-"),
    ]:
        r = sims[name]
        ax.plot(r["ts"], r["p_rms"], ls, color=col, lw=1.8, label=lbl)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Chamber pressure RMS (% of p_bar)")
    ax.set_title("Bare 48xs Bombs (A0 = 0.08, beta_u = 15)")
    ax.legend(fontsize=7.3, loc="upper left")

    ax = axes[1]
    for name, lbl, col, ls in [
        ("e3_ctrl_gate_tT055_A08", "Ctrl psi=0.25 spin_1T A0=0.08", "C0", "-"),
        ("e3_ctrl_gate_tT150_k0_t80", "Ctrl psi=0.25 bulk k=0 A0=0.15", "C3", "-"),
        ("e3_ctrl_gate_tT055_psi045_A08", "Ctrl psi=0.45 spin_1T A0=0.08", "C1", "--"),
        ("e3_ctrl_gate_tT055_psi065_A08", "Ctrl psi=0.65 spin_1T A0=0.08", "C2", "-"),
        ("e3_ctrl_gate_tT150_psi065_k0_t80", "Ctrl psi=0.65 bulk k=0 A0=0.15", "C4", "-."),
    ]:
        r = sims[name]
        ax.semilogy(r["ts"], np.maximum(r["p_rms"], 1e-4), ls, color=col, lw=1.8, label=lbl)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Chamber pressure RMS (% of p_bar, log)")
    ax.set_title("Priem-Heidmann k=0 Chugging vs. Stiff Feed Quench")
    ax.legend(fontsize=7.1, loc="lower left")

    ax = axes[2]
    ax.plot(cp_f["ts"], cp_f["p_rms"], "k-", lw=2.0, label=f"Coupled Brownian (L2={cp_rel_L2:.1e})")
    ax.plot(sims["e4_stoch48_s0020"]["ts"], sims["e4_stoch48_s0020"]["p_rms"], "C1--", lw=1.5,
            label=f"psi=0.25, sig=0.002 ({exp4['s0020_psi025']['p_rms_late']:.2f}%)")
    ax.plot(sims["e4_stoch48_s0040"]["ts"], sims["e4_stoch48_s0040"]["p_rms"], "C3-", lw=1.6,
            label=f"psi=0.25, sig=0.004 ({exp4['s0040_psi025']['p_rms_late']:.2f}%)")
    ax.plot(sims["e4_stoch48_psi065_s0020"]["ts"], sims["e4_stoch48_psi065_s0020"]["p_rms"], "C0-", lw=1.8,
            label=f"psi=0.65, sig=0.002 ({exp4['s0020_psi065']['p_rms_late']:.2f}%)")
    ax.plot(sims["e4_stoch48_psi065_s0040"]["ts"], sims["e4_stoch48_psi065_s0040"]["p_rms"], "C2-", lw=1.8,
            label=f"psi=0.65, sig=0.004 ({exp4['s0040_psi065']['p_rms_late']:.2f}%)")
    ax.set_xlabel("Time t")
    ax.set_ylabel("Chamber pressure RMS (% of p_bar)")
    ax.set_title("48xs Stochastic Audit: psi=0.25 vs. psi=0.65")
    ax.legend(fontsize=7.1, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp022_nonlinear_control_stochastic.png", dpi=150)
    plt.close(fig)

    print(f"[DONE] Entry 022 complete in {(time.time() - t0_wall) / 60.0:.1f} min!")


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
