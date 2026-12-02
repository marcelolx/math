"""Entry 020: True Dilute Two-Phase Euler-Euler Spray EOS, Finite-Stokes Droplet
Drag, and Physical Slip-Velocity Vaporization in a 3D Smooth-Bell Rocket Combustor.

Upgrades Entry 019's single-fluid 7-equation ideal-gas-mixture spray surrogate to
a true 10-equation dilute two-phase Euler-Euler finite-volume solver in 3D
cylindrical coordinates (c_twophase_3d_kernel.c):
  - Gas phase (6 conserved vars): rho_g, rho_g*u_g, rho_g*v_g, r*rho_g*w_g, E_g, rho_v
    with true gas-only EOS p = (gamma - 1)*(E_g - 0.5*rho_g*|u_g|^2) = rho_g * R * T_g
    (dispersed liquid exerts ZERO partial pressure!).
  - Dispersed liquid phase (4 conserved vars): rho_l, rho_l*u_l, rho_l*v_l, r*rho_l*w_l
    evolved as a pressureless continuum with positivity-preserving Rusanov flux,
    wall/baffle reflection, centrifugal hoop source, and smooth velocity
    regularization (eps_lm = 1e-12) in the burned tail.
  - Exact action-reaction Stokes drag F_d = (rho_l / tau_d) * (u_l - u_g),
    vaporization momentum exchange, exact Second-Law gas energy source
    Q_c*w_rxn + (c_p*T_in - L_v)*w_vap + F_d.u_l + 0.5*w_vap*|u_l|^2, and
    true gas-droplet slip-velocity Ranz-Marshall vaporization Sh_eff(|u_g - u_l|).

Dilute-spray modeling scope (stated explicitly):
  Liquid volume fraction phi_l << 1 (point-volume droplets), monodisperse constant
  Stokes relaxation time tau_d, isothermal liquid enthalpy at T_in with constant
  latent heat L_v = 0.12, no droplet-droplet collisions or secondary breakup.

Experiments:
  Exp 1: 10-eq conservation (closed wavy bell + straight-periodic exact source
         O(dt^2) check + open-domain flux budget), exact Marble (1970) /
         Temkin-Dobbins (1966) analytical cubic benchmark (1T & 1R, Z=0 & Z=0.35),
         flame-resolved reacting smooth-bell bases (32xs, 48xs, nr=20, free-slip),
         equilibrium drift check, and the High-Rayleigh (n_rxn=1.2) Non-Monotonic
         Marble-Drag Longitudinal Stability Window on 48xs.
  Exp 2: Linear 3D acoustic eigen-sweep (1T, 1R, 1L, bulk_k0) across 5 Stokes
         numbers tau_d in {0.05, 0.20, 0.55, 1.50, 5.00} on 32xs + 48xs & nr=20
         convergence + Entry-019-tuned vs Two-Phase-Retuned 5.0% cavities.
  Exp 3: Physical slip-velocity Ranz-Marshall vaporization (beta_u in {0, 10, 25})
         tug-of-war across tau_d in {0.05, 0.55, 5.00} (bare bell spin/stand 1T) +
         full 6-mode retuned-cavity bomb suite (32xs + 48xs verification) +
         slow-vaporization (k_v = 0.15) A0 = 0.30 bulk k=0 scope check.
  Exp 4: Coupled-path Brownian dt-invariance + 4-seed stochastic turbulence audit
         (tau_d = 0.05 vs 0.55) + same-seed sigma-scaling + 11-mode basis
         completeness and geometric forcing projection bias.
"""

from __future__ import annotations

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
from scipy.special import jn_zeros, jnp_zeros, jv, jvp

SIM_DIR = Path(__file__).resolve().parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import exp019_3d_spray_arrhenius_bell as e19
from c_twophase_3d_wrapper import TwoPhaseCKernel, load_c_twophase_lib

GAMMA = e19.GAMMA          # 1.25
P_BAR = e19.P_BAR          # 0.80
T_B = e19.T_B              # 0.80
RHO_BAR = e19.RHO_BAR      # 1.0
CP = e19.CP                # 5.0
L_A = e19.L_A              # 1.5
PR = e19.PR                # 0.72
SC = e19.SC                # 0.72
M_C_DEF = 0.12
RE_DEF = 2000.0
TAU_INJ_DEF = 0.35

S11 = e19.S11
S21 = e19.S21
S31 = e19.S31
S02 = e19.S02

# Baseline two-phase spray kinetics (axially resolved distributed spray flame,
# converged to rhs < 1e-9 across all tau_d in [0.05, 5.0] on both 32xs and 48xs)
TP_DEF = dict(
    Theta=2.4,      # T_b / T_in = 2.4 -> T_in = 0.3333, rho_g_in0 = 2.4
    Y_l_in=0.55,    # Inlet liquid mass fraction -> Z_in = Y_l_in / (1 - Y_l_in) = 1.2222
    L_vap=0.12,     # Latent heat of vaporization (2.7% of Q_c, realistic high-p spray)
    kv=0.35,        # Vaporization rate constant
    Arxn=18.0,      # Gas-phase Arrhenius pre-exponential
    theta_a=5.0,    # Dimensionless activation energy E_a / (R T_b)
    n_rxn=0.6,      # Baseline gas-phase reaction pressure order
    alpha_p=0.3,    # Baseline vaporization pressure exponent
    alpha_T=0.5,    # Vaporization temperature exponent
    beta_u=0.0,     # Slip-velocity Ranz-Marshall coefficient (0 in baseline; 10, 25 in Exp 3)
    eps_u=0.02,     # Smooth slip regularization
    tau_d=0.55,     # Stokes droplet momentum relaxation time
)

TAU_D_SWEEP = (0.05, 0.20, 0.55, 1.50, 5.00)

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path.home() / ".cache" / "marcelolx-math" / "exp020"


def tp_energy_params(sp: dict) -> tuple[float, float, float, float]:
    T_in = T_B / float(sp["Theta"])
    Y_l_in = float(sp["Y_l_in"])
    L_vap = float(sp["L_vap"])
    Q_c = CP * (T_B - T_in) / Y_l_in + L_vap
    H_l_const = Q_c - L_vap + CP * T_in
    return T_in, Q_c, L_vap, H_l_const


def marble_cubic_root(k: float, Z: float, tau_d: float, c_g: float = 1.0) -> tuple[float, float]:
    """Exact Marble (1970) / Temkin-Dobbins (1966) acoustic dispersion root."""
    if Z <= 0.0 or tau_d <= 0.0:
        return 0.0, float(k * c_g)
    roots = np.roots([1.0, (1.0 + Z) / tau_d, (k * c_g) ** 2, (k * c_g) ** 2 / tau_d])
    osc = roots[np.argmax(np.abs(roots.imag))]
    return float(osc.real), float(abs(osc.imag))


def conserved_invariants_10(Q: np.ndarray, g: dict, sp: dict) -> tuple[float, float, float]:
    V = g["V"]
    r_bar = g["r_bar"]
    _, Q_c, _, H_l_const = tp_energy_params(sp)
    mass = float(np.sum(Q[0] + Q[6]))
    ang = float(np.sum(Q[3] + Q[9]))
    rl = np.maximum(Q[6] / V, 0.0)
    ul = np.where(rl > 1e-12, Q[7] / np.maximum(Q[6], 1e-30), 0.0)
    vl = np.where(rl > 1e-12, Q[8] / np.maximum(Q[6], 1e-30), 0.0)
    wl = np.where(rl > 1e-12, Q[9] / np.maximum(Q[6] * r_bar, 1e-30), 0.0)
    ke_l = 0.5 * Q[6] * (ul * ul + vl * vl + wl * wl)
    E_tot = float(np.sum(Q[4] + ke_l + Q_c * Q[5] + H_l_const * Q[6]))
    return mass, ang, E_tot


def eval_tp_rxn_rate(rg: np.ndarray, p: np.ndarray, Tg: np.ndarray, yvg: np.ndarray, sp: dict) -> np.ndarray:
    if float(sp["Arxn"]) <= 0.0:
        return np.zeros_like(rg)
    T_cl = np.maximum(Tg, 0.05)
    arg = np.clip(-float(sp["theta_a"]) * (T_B / T_cl - 1.0), -40.0, 12.0)
    return float(sp["Arxn"]) * (rg * np.clip(yvg, 0.0, 1.0)) * ((p / P_BAR) ** float(sp["n_rxn"])) * np.exp(arg)


def to_Q10(P: np.ndarray, g: dict) -> np.ndarray:
    V = g["V"]
    rb = g["r_bar"]
    rg, ug, vg, wg, p, yvg, rl, ul, vl, wl = [P[i] for i in range(10)]
    return np.ascontiguousarray(np.stack([
        V * rg,
        V * rg * ug,
        V * rg * vg,
        V * rb * rg * wg,
        V * (p / (GAMMA - 1.0) + 0.5 * rg * (ug * ug + vg * vg + wg * wg)),
        V * rg * yvg,
        V * rl,
        V * rl * ul,
        V * rl * vl,
        V * rb * rl * wl,
    ], axis=0), dtype=np.float64)


def from_Q10(Q: np.ndarray, g: dict) -> np.ndarray:
    V = g["V"]
    rb = g["r_bar"]
    eps = 1e-12
    rg = np.maximum(Q[0] / V, 1e-10)
    ug = Q[1] / (V * rg)
    vg = Q[2] / (V * rg)
    wg = Q[3] / (V * rb * rg)
    p = np.maximum((GAMMA - 1.0) * (Q[4] / V - 0.5 * rg * (ug * ug + vg * vg + wg * wg)), 1e-10)
    yvg = np.clip(Q[5] / (V * rg), 0.0, 1.0)
    rl = np.maximum(Q[6] / V, 0.0)
    ul = (Q[7] / V + eps * ug) / (rl + eps)
    vl = (Q[8] / V + eps * vg) / (rl + eps)
    wl = (Q[9] / (V * rb) + eps * wg) / (rl + eps)
    return np.stack([rg, ug, vg, wg, p, yvg, rl, ul, vl, wl], axis=0)


def relax_axi_tp_base(
    nx: int,
    nr: int,
    x_stretch: float = 1.5,
    Re: float = RE_DEF,
    outer_wall_noslip: bool = True,
    sp_override: dict | None = None,
    t_max: float = 500.0,
    rhs_tol: float = 1e-10,
    record_ts: bool = False,
) -> dict:
    """Relax axisymmetric 10-eq reacting smooth-bell base using true global-dt C99 RK2."""
    sp = dict(TP_DEF)
    if sp_override:
        sp.update(sp_override)
    T_in, Q_c, L_vap, _ = tp_energy_params(sp)
    Y_l_in = float(sp["Y_l_in"])
    mu = (1.0 / Re) if np.isfinite(Re) and Re > 0.0 else 0.0
    k_th = CP * mu / PR
    D_v = mu / SC

    gb = e19.build_3d_geom(nx, nr, 1, M_c=M_C_DEF, mode="bell_smooth", x_stretch=x_stretch)
    V = gb["V"]
    xc = gb["xc"][:, None, None]
    Rm = gb["Rm"][:, None, None]

    # Smooth initial guess from faceplate to burned chamber & nozzle
    s = np.clip(xc / 0.45, 0.0, 1.0)
    Tg = T_in * (1.0 - s) + T_B * s
    rg = P_BAR / Tg
    yl = Y_l_in * np.exp(-xc / 0.30)
    rl = rg * (yl / np.maximum(1.0 - yl, 1e-4))
    ug = ((1.0 - yl) * M_C_DEF) / (rg * Rm * Rm)
    ul = np.where(rl > 1e-12, (yl * M_C_DEF) / np.maximum(rl * Rm * Rm, 1e-12), ug)
    P0 = np.zeros((10, nx, nr, 1), dtype=np.float64)
    P0[0] = rg; P0[1] = ug; P0[4] = P_BAR
    P0[5] = 0.04 * np.exp(-((xc - 0.20) / 0.15) ** 2)
    P0[6] = rl; P0[7] = ul
    Q = to_Q10(P0, gb)

    dn_w = 0.5 * gb["Rm"] * gb["deta_c"][-1]
    ker = TwoPhaseCKernel(
        nx, nr, 1, "bell_smooth", "base", outer_wall_noslip, False, False, False, False, False,
        [], False, False, 0, M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap,
        1e30, TAU_INJ_DEF, P_BAR, float(np.sum(gb["dA_in"])), 0.24, 0.0, 1e30,
        gb, dn_w[:, None], np.full((nr, 1), P_BAR),
        np.zeros((nx, nr, 2), dtype=np.uint8), np.zeros((nx, nr, 3), dtype=np.uint8),
        None, None,
    )

    t0_w = time.perf_counter()
    t_now = 0.0
    rhs_max = 1.0
    ch = gb["xc"] <= L_A
    ts_list, p0_list, pch_list, rhs_list = [], [], [], []
    dt_blk = 5.0 if record_ts else 25.0
    while t_now < t_max - 1e-9:
        t_next = min(t_now + dt_blk, t_max)
        ker.advance_block(Q, M_C_DEF, t_now, t_next, -1.0, 500000, None, False,
                          np.ones(3), np.zeros(3), 1e9, np.zeros(2), 0.0)
        t_now = t_next
        res, *_ = ker.compute_rhs(Q, M_C_DEF)
        rmat = np.abs(res / V[None])
        rmat[3] = 0.0; rmat[9] = 0.0
        rhs_max = float(np.max(rmat))
        if record_ts:
            P_cur = from_Q10(Q, gb)
            ts_list.append(t_now)
            p0_list.append(float(np.mean(P_cur[4, 0, :, 0])))
            pch_list.append(float(np.sum(P_cur[4, ch] * V[ch]) / np.sum(V[ch])))
            rhs_list.append(rhs_max)
        if not record_ts and rhs_max < rhs_tol and t_now >= 120.0:
            break
    wall = time.perf_counter() - t0_w
    ker.close()

    P = from_Q10(Q, gb)
    rg_, ug_, vg_, _, p_, yvg_, rl_, ul_, vl_, _ = [P[k] for k in range(10)]
    Tg_ = p_ / rg_
    w_rxn = eval_tp_rxn_rate(rg_, p_, Tg_, yvg_, sp)
    q_ax = np.sum((Q_c * w_rxn)[ch] * V[ch], axis=(1, 2))
    x_ch = gb["xc"][ch]
    q_sum = float(np.sum(q_ax))
    x_f = float(np.sum(x_ch * q_ax) / max(q_sum, 1e-30))
    cum = np.cumsum(q_ax) / max(q_sum, 1e-30)
    n90 = int(np.sum((cum >= 0.05) & (cum <= 0.95))) + 1
    i_end = int(np.where(ch)[0][-1])
    Z_0 = float(np.mean(rl_[0] / rg_[0]))
    Z_ch = float(np.sum(rl_[ch] * V[ch]) / np.sum(rg_[ch] * V[ch]))
    c_g_0 = float(np.mean(np.sqrt(GAMMA * Tg_[0])))
    c_eq_0 = float(np.mean(np.sqrt(GAMMA * Tg_[0] / (1.0 + rl_[0] / rg_[0]))))
    T_core_end = float(np.mean(Tg_[i_end, : max(nr // 2, 1), 0]))
    p_ch_mean = float(np.sum(p_[ch] * V[ch]) / np.sum(V[ch]))
    yl_end = float(np.mean(rl_[i_end] / (rg_[i_end] + rl_[i_end])))
    yv_end = float(np.mean(yvg_[i_end]))
    slip_ch_max = float(np.max(np.sqrt((ug_[ch] - ul_[ch]) ** 2 + (vg_[ch] - vl_[ch]) ** 2) * (rl_[ch] > 1e-3)))
    out = {
        "P_axi": P[:, :, :, 0],  # shape (10, nx, nr)
        "nx": nx, "nr": nr, "x_stretch": x_stretch, "Re": Re, "outer_wall_noslip": outer_wall_noslip,
        "sp": sp, "t_final": t_now, "rhs_max": rhs_max, "wall_s": wall,
        "x_f": x_f, "n90": n90, "p_ch_mean": p_ch_mean, "T_core_end": T_core_end,
        "Z_0": Z_0, "Z_ch": Z_ch, "c_g_0": c_g_0, "c_eq_0": c_eq_0,
        "yl_end": yl_end, "yv_end": yv_end, "slip_ch_max": slip_ch_max,
    }
    if record_ts:
        out["ts"] = np.array(ts_list)
        out["p0_ts"] = np.array(p0_list)
        out["pch_ts"] = np.array(pch_list)
        out["rhs_ts"] = np.array(rhs_list)
    return out


def make_triband_tp(
    w1T: float, w1R: float, w2T: float | None = None, w1L: float = 2.09,
    beta_tot: float = 0.05, nonlinear: bool = True,
) -> list[dict]:
    """Tri-band 5.0% acoustic cavity array (matches Entry 019 layout, retuned to 2-phase freqs)."""
    if w2T is None:
        w2T = w1T * (S21 / S11)
    return [
        dict(n_cav=5, beta=0.45 * beta_tot, wH=w1T, xiH=0.06, sigma_o=0.04, r_lo=0.68, r_hi=1.00,
             nonlinear=nonlinear, sector_clip=True),
        dict(n_cav=5, beta=0.25 * beta_tot, wH=w2T, xiH=0.06, sigma_o=0.04, r_lo=0.68, r_hi=1.00,
             nonlinear=nonlinear, sector_clip=True),
        dict(n_cav=1, beta=0.15 * beta_tot, wH=w1L, xiH=0.06, sigma_o=0.04, r_lo=0.00, r_hi=0.50,
             nonlinear=nonlinear, sector_clip=False),
        dict(n_cav=1, beta=0.15 * beta_tot, wH=w1R, xiH=0.06, sigma_o=0.04, r_lo=0.00, r_hi=0.45,
             nonlinear=nonlinear, sector_clip=False),
    ]


def simulate_3d_tp_ns(
    nx: int = 32,
    nr: int = 14,
    nth: int = 40,
    mode: str = "bell_smooth",
    x_stretch: float = 1.5,
    Re: float = RE_DEF,
    outer_wall_noslip: bool = True,
    sp_override: dict | None = None,
    prim_base: np.ndarray | None = None,  # shape (10, nx, nr)
    init_type: str = "spin_1T",
    A0: float = 1e-4,
    t_end: float = 35.0,
    dt_samp: float = 0.15,
    cfl: float = 0.25,
    fixed_dt: float | None = None,
    n_baffles: int = 0,
    L_b: float = 0.45,
    r_b: float = 0.40,
    baffle_noslip: bool = True,
    cav_spec: list[dict] | None = None,
    feed_spec: dict | None = None,
    noise_spec: dict | None = None,
    slip_mode: int = 0,
    track_open_budget: bool = False,
    Z_quiescent: float = 0.35,
) -> dict:
    """Run full 10-equation 3D Euler-Euler two-phase simulation via C99 kernel."""
    sp = dict(TP_DEF)
    if sp_override:
        sp.update(sp_override)
    T_in, Q_c, L_vap, H_l_const = tp_energy_params(sp)
    mode_c = "closed" if mode == "bell_wavy" else ("periodic_bump" if init_type == "uniform_slip_box" else mode)
    M_c = 0.0 if mode_c in ("closed", "periodic_bump") else M_C_DEF
    mu = (1.0 / Re) if np.isfinite(Re) and Re > 0.0 else 0.0
    k_th = CP * mu / PR
    D_v = mu / SC

    geom_mode = "straight" if init_type == "uniform_slip_box" else mode
    g = e19.build_3d_geom(nx, nr, nth, M_c=M_C_DEF, mode=geom_mode, x_stretch=x_stretch)
    V = g["V"]; rb = g["r_bar"]
    xc = g["xc"]; etac = g["etac"]; etaf = g["etaf"]; thc = g["thc"]; dth = g["dth"]
    dx_c = g["dx_c"]
    X3 = xc[:, None, None]; E3 = etac[None, :, None]; T3 = thc[None, None, :]
    ch_mask = xc <= L_A
    ch_env = np.where(ch_mask, 1.0, 0.0)[:, None, None]

    # Baffle masks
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

    # Base state (10, nx, nr, nth)
    if prim_base is not None:
        P_b = np.broadcast_to(prim_base[:, :, :, None], (10, nx, nr, nth)).copy()
    else:
        P_b = np.zeros((10, nx, nr, nth), dtype=np.float64)
        P_b[0] = RHO_BAR
        P_b[4] = P_BAR
        P_b[6] = Z_quiescent * RHO_BAR

    P = P_b.copy()
    rg_b, ug_b, vg_b, wg_b, p_b, yvg_b, rl_b, ul_b, vl_b, wl_b = [P_b[k] for k in range(10)]
    inv_c2_b = rg_b / (GAMMA * p_b)
    inv_rc_b = 1.0 / np.sqrt(GAMMA * rg_b * p_b)
    A_eq = A0 * P_BAR

    if init_type in ("quiescent", "steady_mean"):
        pass
    elif init_type == "uniform_slip_box":
        P[0] = 1.0; P[1] = 0.15; P[4] = P_BAR; P[5] = 0.10
        P[6] = 0.50; P[7] = -0.10
    elif init_type == "wavy_random":
        rng = np.random.default_rng(42)
        shp = (nx, nr, nth)
        P[0] = 1.0 + 0.08 * rng.standard_normal(shp)
        P[1] = 0.06 * rng.standard_normal(shp)
        P[2] = 0.05 * rng.standard_normal(shp)
        P[3] = 0.07 * rng.standard_normal(shp)
        P[4] = P_BAR + 0.05 * rng.standard_normal(shp)
        P[5] = 0.15 + 0.02 * rng.standard_normal(shp)
        P[6] = 0.40 + 0.05 * rng.standard_normal(shp)
        P[7] = 0.04 * rng.standard_normal(shp)
        P[8] = 0.03 * rng.standard_normal(shp)
        P[9] = 0.05 * rng.standard_normal(shp)
    elif init_type == "bulk_k0":
        dp = A_eq * ch_env
        P[4] += dp; P[0] += dp * inv_c2_b
    elif init_type in ("spin_1T", "stand_1T"):
        j1 = jv(1, S11 * E3) / abs(jv(1, S11)); j1p = jvp(1, S11 * E3) / abs(jv(1, S11))
        if init_type == "spin_1T":
            dp = A_eq * j1 * np.cos(T3) * ch_env
            P[2] += A_eq * j1p * np.sin(T3) * ch_env * inv_rc_b
            P[3] += A_eq * (j1 / np.maximum(S11 * E3, 1e-12)) * np.cos(T3) * ch_env * inv_rc_b
        else:
            dp = A_eq * np.sqrt(2.0) * j1 * np.cos(T3) * ch_env
        P[4] += dp; P[0] += dp * inv_c2_b
    elif init_type == "spin_2T":
        j2 = jv(2, S21 * E3) / abs(jv(2, S21)); j2p = jvp(2, S21 * E3) / abs(jv(2, S21))
        dp = A_eq * j2 * np.cos(2.0 * T3) * ch_env
        P[2] += A_eq * j2p * np.sin(2.0 * T3) * ch_env * inv_rc_b
        P[3] += A_eq * (2.0 * j2 / np.maximum(S21 * E3, 1e-12)) * np.cos(2.0 * T3) * ch_env * inv_rc_b
        P[4] += dp; P[0] += dp * inv_c2_b
    elif init_type == "1R":
        dp = A_eq * jv(0, S02 * E3) * ch_env
        P[4] += dp; P[0] += dp * inv_c2_b
    elif init_type == "1L":
        dp = A_eq * np.cos(np.pi * X3 / L_A) * ch_env
        P[4] += dp; P[0] += dp * inv_c2_b
    elif init_type == "disk_1T":
        dp = A_eq * jv(1, S11 * E3) * np.cos(T3)
        P[4] += dp; P[0] += dp * inv_c2_b
    elif init_type == "disk_1R":
        dp = A_eq * jv(0, S02 * E3)
        P[4] += dp; P[0] += dp * inv_c2_b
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
        Cd = 0.65
        E_in, T_in_m = np.meshgrid(etac, thc, indexing="ij")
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
            cavs.append({"V_k": V_k, "wH": wH, "xiH": xiH, "r_nl": r_nl, "W": W_ports,
                         "Pc": np.zeros(nc), "qt": np.zeros(nc)})

    has_noise = noise_spec is not None and float(noise_spec.get("sigma", 0.0)) > 0.0
    noise_sigma = float(noise_spec.get("sigma", 0.0)) if has_noise else 0.0
    noise_t_off = float(noise_spec.get("t_off", np.inf)) if has_noise else np.inf
    noise_dW = noise_spec.get("dW_seq", None) if has_noise else None
    noise_rng = np.random.default_rng(int(noise_spec.get("seed", 11))) if (has_noise and noise_dW is None) else None
    noise_basis = None; wf_noise = None
    forcing_proj_bias = {}
    if has_noise:
        wr_b0 = eval_tp_rxn_rate(rg_b, p_b, p_b / rg_b, yvg_b, sp)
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
        # Measure geometric projection of wf_x onto axial cosine modes (1, cos(pi x/L_a), cos(2 pi x/L_a))
        wf_ch = wf_x[ch_mask]; dx_ch = dx_c[ch_mask]; x_ch = xc[ch_mask]
        c0 = float(np.sum(wf_ch * dx_ch))
        c1 = float(np.sum(wf_ch * np.cos(np.pi * x_ch / L_A) * dx_ch))
        c2 = float(np.sum(wf_ch * np.cos(2.0 * np.pi * x_ch / L_A) * dx_ch))
        forcing_proj_bias = {
            "proj_k0_sq": c0 ** 2,
            "proj_1L_sq": 2.0 * (c1 ** 2),
            "proj_2L_sq": 2.0 * (c2 ** 2),
            "ratio_1L_to_k0": float(2.0 * (c1 ** 2) / max(c0 ** 2, 1e-30)),
        }

    # Build 11-mode chamber orthonormal pressure basis (for full modal decomposition & completeness)
    V3 = np.broadcast_to(V, (nx, nr, nth))
    V_ch = V3[ch_mask]
    V_ch_tot = float(np.sum(V_ch))
    Xc = np.broadcast_to(X3, (nx, nr, nth))[ch_mask]
    Ec = np.broadcast_to(E3, (nx, nr, nth))[ch_mask]
    Tc = np.broadcast_to(T3, (nx, nr, nth))[ch_mask]
    def norm_ch(phi):
        nrm = np.sqrt(float(np.sum(phi * phi * V_ch) / V_ch_tot))
        return phi / max(nrm, 1e-30)

    c1L = np.cos(np.pi * Xc / L_A); c2L = np.cos(2.0 * np.pi * Xc / L_A)
    j1_c = jv(1, S11 * Ec); j2_c = jv(2, S21 * Ec); j3_c = jv(3, S31 * Ec); j0_c = jv(0, S02 * Ec)
    basis_11 = {
        "k0":   [norm_ch(np.ones_like(Xc))],
        "1L":   [norm_ch(c1L)],
        "2L":   [norm_ch(c2L)],
        "1T":   [norm_ch(j1_c * np.cos(Tc)), norm_ch(j1_c * np.sin(Tc))],
        "1T1L": [norm_ch(j1_c * np.cos(Tc) * c1L), norm_ch(j1_c * np.sin(Tc) * c1L)],
        "2T":   [norm_ch(j2_c * np.cos(2.0 * Tc)), norm_ch(j2_c * np.sin(2.0 * Tc))],
        "2T1L": [norm_ch(j2_c * np.cos(2.0 * Tc) * c1L), norm_ch(j2_c * np.sin(2.0 * Tc) * c1L)],
        "3T":   [norm_ch(j3_c * np.cos(3.0 * Tc)), norm_ch(j3_c * np.sin(3.0 * Tc))],
        "1R":   [norm_ch(j0_c)],
        "1R1L": [norm_ch(j0_c * c1L)],
        "1T2L": [norm_ch(j1_c * np.cos(Tc) * c2L), norm_ch(j1_c * np.sin(Tc) * c2L)],
    }
    mode_names = list(basis_11.keys())

    # Raw 1T / 1R / 1L / k0 signed projections for linear frequency fitting
    phi_1T_c = norm_ch(j1_c * np.cos(Tc))
    phi_1T_s = norm_ch(j1_c * np.sin(Tc))
    phi_2T_c = norm_ch(j2_c * np.cos(2.0 * Tc))
    phi_1R_c = norm_ch(j0_c)
    phi_1L_c = norm_ch(c1L)
    phi_k0_c = norm_ch(np.ones_like(Xc))
    inv_p_b_ch = 1.0 / np.maximum(p_b[ch_mask], 1e-6)
    pe_weight = (V_ch / (2.0 * GAMMA * p_b[ch_mask])) / V_ch_tot

    Q = to_Q10(P, g)
    dn_wall = 0.5 * g["Rm"] * g["deta_c"][-1]
    ker = TwoPhaseCKernel(
        nx, nr, nth, mode_c, init_type, outer_wall_noslip,
        has_baffles, baffle_noslip, has_feed, f_nl, f_check_valve,
        cavs, has_noise, track_open_budget, slip_mode,
        M_c, mu, k_th, D_v, sp, Q_c, L_vap,
        f_psi, f_tau_inj, p_face_base, A_in_tot,
        cfl, noise_sigma, noise_t_off,
        g, dn_wall, p_in_base, baffle_th_face, baffle_slope_zero,
        wf_noise, noise_basis,
    )

    m0, a0, e0 = conserved_invariants_10(Q, g, sp)
    init_inv = np.array([m0, a0, e0], dtype=np.float64)
    max_cons = np.zeros(3, dtype=np.float64)
    cum_of = np.zeros(2, dtype=np.float64)
    min_sp = 1e9
    dt_sum = 0.0
    total_steps = 0
    dW_idx = 0

    ts_l, p_rms_l, p_max_l, dp_mean_l, E_pe_l, slip_max_l, m_inj_l = [], [], [], [], [], [], []
    sig_1T_l, sig_1Ts_l, sig_2T_l, sig_1R_l, sig_1L_l, sig_k0_l = [], [], [], [], [], []
    amp_11 = {k: [] for k in mode_names}
    sum11_frac_l = []
    max_p_abs = 0.0; max_T_abs = 0.0

    def sample(t_cur: float):
        nonlocal max_p_abs, max_T_abs
        P_c = from_Q10(Q, g)
        p_c = P_c[4]; rg_c = P_c[0]; rl_c = P_c[6]
        dp_c = p_c[ch_mask] - p_b[ch_mask]
        dp_rel = dp_c / P_BAR
        p_rms = float(np.sqrt(np.sum((dp_rel ** 2) * V_ch) / V_ch_tot))
        p_mx = float(np.max(np.abs(dp_rel)))
        dp_mn = float(np.sum(dp_rel * V_ch) / V_ch_tot)
        E_pe = float(np.sum(pe_weight * (dp_c ** 2)))
        du2 = (P_c[1][ch_mask] - P_c[7][ch_mask]) ** 2 + (P_c[2][ch_mask] - P_c[8][ch_mask]) ** 2 + (P_c[3][ch_mask] - P_c[9][ch_mask]) ** 2
        sl_mx = float(np.max(np.sqrt(du2) * (rl_c[ch_mask] > 1e-3)))
        max_p_abs = max(max_p_abs, float(np.max(p_c[ch_mask])))
        max_T_abs = max(max_T_abs, float(np.max(p_c[ch_mask] / rg_c[ch_mask])))

        ts_l.append(t_cur); p_rms_l.append(p_rms); p_max_l.append(p_mx)
        dp_mean_l.append(dp_mn); E_pe_l.append(E_pe); slip_max_l.append(sl_mx); m_inj_l.append(m_inj_state)

        sig_1T_l.append(float(np.sum(dp_rel * phi_1T_c * V_ch) / V_ch_tot))
        sig_1Ts_l.append(float(np.sum(dp_rel * phi_1T_s * V_ch) / V_ch_tot))
        sig_2T_l.append(float(np.sum(dp_rel * phi_2T_c * V_ch) / V_ch_tot))
        sig_1R_l.append(float(np.sum(dp_rel * phi_1R_c * V_ch) / V_ch_tot))
        sig_1L_l.append(float(np.sum(dp_rel * phi_1L_c * V_ch) / V_ch_tot))
        sig_k0_l.append(float(np.sum(dp_rel * phi_k0_c * V_ch) / V_ch_tot))

        tot_sq = float(np.sum((dp_rel ** 2) * V_ch) / V_ch_tot)
        s11 = 0.0
        for mk in mode_names:
            es = 0.0
            for ph in basis_11[mk]:
                c_k = float(np.sum(dp_rel * ph * V_ch) / V_ch_tot)
                es += c_k * c_k
            amp_11[mk].append(float(np.sqrt(es)))
            s11 += es
        sum11_frac_l.append(float(s11 / max(tot_sq, 1e-30)))

    t_now = 0.0
    sample(0.0)
    t0_w = time.perf_counter()

    while t_now < t_end - 1e-11:
        t_next = min(t_now + dt_samp, t_end)
        if has_noise:
            if noise_dW is not None:
                # Fixed-dt coupled Brownian path
                n_est = max(1, int(round((t_next - t_now) / fixed_dt)))
                xi_blk = noise_dW[dW_idx : dW_idx + n_est]
                n_done, m_inj_state, t_now, min_sp, dt_sum = ker.advance_block(
                    Q, m_inj_state, t_now, t_next, fixed_dt, n_est, xi_blk, True,
                    init_inv, max_cons, min_sp, cum_of, dt_sum,
                )
                dW_idx += n_done
            else:
                # Estimate steps in block and generate iid N(0,1)
                inv_dt = float(ker.lib.tp_max_inv_dt_c(ker.ctx, Q.ctypes.data_as(ker.lib.tp_max_inv_dt_c.argtypes[1])))
                dt_est = fixed_dt if fixed_dt is not None else (1.0 / max(inv_dt, 1e-6))
                n_need = max(16, int(np.ceil((t_next - t_now) / max(dt_est, 1e-6)) * 1.5) + 8)
                while t_now < t_next - 1e-11:
                    xi_blk = noise_rng.standard_normal((n_need, 6))
                    n_done, m_inj_state, t_now, min_sp, dt_sum = ker.advance_block(
                        Q, m_inj_state, t_now, t_next, fixed_dt, n_need, xi_blk, False,
                        init_inv, max_cons, min_sp, cum_of, dt_sum,
                    )
                    total_steps += n_done
                    if n_done == 0:
                        break
                sample(t_now)
                continue
        else:
            n_done, m_inj_state, t_now, min_sp, dt_sum = ker.advance_block(
                Q, m_inj_state, t_now, t_next, fixed_dt, 100000, None, False,
                init_inv, max_cons, min_sp, cum_of, dt_sum,
            )
        total_steps += n_done
        sample(t_now)

    wall = time.perf_counter() - t0_w
    # Final residual & conservation / open budget
    res_f, *_ = ker.compute_rhs(Q, m_inj_state)
    final_rhs_max = float(np.max(np.abs(res_f / V[None])))
    m1, a1, e1 = conserved_invariants_10(Q, g, sp)
    ker.close()

    open_budget = {}
    if track_open_budget:
        open_budget = {
            "dM_int": float(m1 - m0),
            "cum_M_flux": float(cum_of[0]),
            "rel_M_err": float(abs((m1 - m0) - cum_of[0]) / max(abs(m0), 1.0)),
            "dE_int": float(e1 - e0),
            "cum_E_flux": float(cum_of[1]),
            "rel_E_err": float(abs((e1 - e0) - cum_of[1]) / max(abs(e0), 1.0)),
        }

    return {
        "t": np.array(ts_l),
        "p_rms": np.array(p_rms_l),
        "p_max": np.array(p_max_l),
        "dp_mean": np.array(dp_mean_l),
        "E_pe": np.array(E_pe_l),
        "slip_max": np.array(slip_max_l),
        "m_inj": np.array(m_inj_l),
        "sig_1T": np.array(sig_1T_l),
        "sig_1Ts": np.array(sig_1Ts_l),
        "sig_2T": np.array(sig_2T_l),
        "sig_1R": np.array(sig_1R_l),
        "sig_1L": np.array(sig_1L_l),
        "sig_k0": np.array(sig_k0_l),
        "amp_11": {k: np.array(v) for k, v in amp_11.items()},
        "sum11_frac": np.array(sum11_frac_l),
        "max_cons": max_cons.tolist(),
        "end_cons": [abs(m1 - m0) / max(abs(m0), 1.0), abs(a1 - a0), abs(e1 - e0) / max(abs(e0), 1.0)],
        "min_species": float(min_sp),
        "open_budget": open_budget,
        "final_rhs_max": final_rhs_max,
        "max_p_abs": float(max_p_abs),
        "max_T_abs": float(max_T_abs),
        "wall_s": wall,
        "n_steps": total_steps,
        "dt_mean": float(dt_sum / max(total_steps, 1)),
        "forcing_proj_bias": forcing_proj_bias,
    }


def _fft_peak_omega(t: np.ndarray, sig: np.ndarray, t0: float, t1: float, wmin: float, wmax: float, fallback: float) -> float:
    m = (t >= t0) & (t <= t1)
    if np.sum(m) < 12:
        return fallback
    tm = t[m]
    ym = sig[m] - float(np.mean(sig[m]))
    if float(np.max(np.abs(ym))) < 1e-13:
        return fallback
    dt = float(np.median(np.diff(tm)))
    nfft = 4096
    freqs = 2.0 * np.pi * np.fft.rfftfreq(nfft, d=dt)
    spec = np.abs(np.fft.rfft(ym * np.hanning(len(ym)), n=nfft))
    msk = (freqs >= wmin) & (freqs <= wmax)
    if not np.any(msk):
        return fallback
    return float(freqs[msk][int(np.argmax(spec[msk]))])


def fit_damped_cos(t: np.ndarray, sig: np.ndarray, t0: float, t1: float, w_guess: float) -> tuple[float, float]:
    """Fit A*exp(a*t)*cos(w*t + phi) on [t0, t1]; returns (alpha, omega)."""
    m = (t >= t0) & (t <= t1)
    tm = t[m] - t0
    ym = sig[m]
    if len(tm) < 8 or float(np.max(np.abs(ym))) < 1e-13:
        return 0.0, w_guess
    A_est = float(np.max(np.abs(ym[: max(len(ym) // 3, 4)])))
    def res_fn(par):
        return par[0] * np.exp(par[1] * tm) * np.cos(par[2] * tm + par[3]) - ym
    best = None
    for a_init in (-0.02, -0.10, -0.25, 0.02):
        for w_mult in (1.0, 0.94, 1.06):
            try:
                sol = least_squares(
                    res_fn, [A_est, a_init, max(w_guess * w_mult, 0.1), 0.0],
                    bounds=([-10.0 * A_est - 1e-6, -2.5, 0.05, -2.0 * np.pi],
                            [10.0 * A_est + 1e-6, 1.5, 10.0, 2.0 * np.pi]),
                    max_nfev=500,
                )
                if best is None or sol.cost < best.cost:
                    best = sol
            except Exception:
                pass
    return float(best.x[1]), float(abs(best.x[2]))


def fit_sliding_peak_decay(t: np.ndarray, env: np.ndarray, t_lo: float = 4.0, t_hi: float = 32.0, half_w: float = 2.0) -> tuple[float, float]:
    """Sliding-window upper-envelope exponential fit (immune to coupled-cavity mode-splitting beat nodes)."""
    ts_p, pk_p = [], []
    for tc in np.arange(2.0, min(float(t[-1]) - 1.0, 34.0) + 1e-9, 2.0):
        m = (t >= tc - half_w) & (t <= tc + half_w)
        if np.any(m):
            ts_p.append(tc); pk_p.append(float(np.max(env[m])))
    ts_p = np.array(ts_p); pk_p = np.array(pk_p)
    m1 = (ts_p >= t_lo) & (ts_p <= t_hi) & (pk_p > 1e-10)
    a_pk = float(np.polyfit(ts_p[m1], np.log(pk_p[m1]), 1)[0]) if np.sum(m1) >= 4 else 0.0
    att = float(pk_p[0] / max(pk_p[-1], 1e-30)) if len(pk_p) >= 2 else 1.0
    return a_pk, att


def fit_lin_mode(d: dict, mode_key: str, t0: float = 10.0, t1: float = 28.0) -> dict:
    """Measure linear growth rate, FFT-seeded frequency, window spread +-da, and sliding-peak decay."""
    t = d["t"]
    if mode_key == "1T":
        env = np.hypot(d["sig_1T"], d["sig_1Ts"])
        sig = d["sig_1T"]
        w_g = _fft_peak_omega(t, sig, 4.0, 28.0, 1.0, 2.5, 1.70)
    elif mode_key == "1R":
        env = d["amp_11"]["1R"]
        sig = d["sig_1R"]
        w_g = _fft_peak_omega(t, sig, 4.0, 24.0, 2.2, 4.5, 3.18)
    elif mode_key == "1L":
        env = d["amp_11"]["1L"]
        sig = d["sig_1L"]
        w_g = _fft_peak_omega(t, sig, 4.0, 28.0, 1.0, 2.8, 1.80)
    elif mode_key == "k0":
        env = np.abs(d["sig_k0"])
        sig = d["sig_k0"]
        w_g = 0.0
    else:
        raise ValueError(mode_key)

    a_pk, att_32 = fit_sliding_peak_decay(t, env)

    if mode_key == "k0":
        def slope_win(a0, a1):
            m = (t >= a0) & (t <= a1) & (env > 1e-11)
            if np.sum(m) < 5:
                return float("nan")
            return float(np.polyfit(t[m], np.log(env[m]), 1)[0])
        a_main = slope_win(6.0, 22.0)
        a_w1 = slope_win(4.0, 16.0)
        a_w2 = slope_win(10.0, 26.0)
        vals = [x for x in (a_main, a_w1, a_w2) if np.isfinite(x)]
        spread = 0.5 * (max(vals) - min(vals)) if len(vals) >= 2 else 0.0
        return {"alpha": a_main if np.isfinite(a_main) else -0.09, "omega": 0.0,
                "da_win": float(spread), "alpha_pk": a_pk, "att_32": att_32}

    if mode_key == "1T":
        def slope_env(a0, a1):
            m = (t >= a0) & (t <= a1) & (env > 1e-11)
            if np.sum(m) < 6:
                return float("nan")
            return float(np.polyfit(t[m], np.log(env[m]), 1)[0])
        a_main = slope_env(t0, t1)
        a_w1 = slope_env(max(5.0, t0 - 3.0), max(16.0, t1 - 6.0))
        a_w2 = slope_env(t0 + 4.0, min(float(t[-1]), t1 + 5.0))
        _, w_main = fit_damped_cos(t, sig, t0, t1, w_g)
        vals = [x for x in (a_main, a_w1, a_w2) if np.isfinite(x)]
        spread = 0.5 * (max(vals) - min(vals)) if len(vals) >= 2 else 0.0
        return {"alpha": float(a_main), "omega": float(w_main), "da_win": float(spread),
                "alpha_pk": a_pk, "att_32": att_32}

    # Standing modes (1R, 1L): FFT-seeded damped-cosine nonlinear least squares on [6, 22] (before floor!)
    t0_s, t1_s = (6.0, 22.0) if mode_key == "1R" else (t0, t1)
    a_main, w_main = fit_damped_cos(t, sig, t0_s, t1_s, w_g)
    a_w1, _ = fit_damped_cos(t, sig, max(4.0, t0_s - 2.0), max(14.0, t1_s - 4.0), w_main)
    a_w2, _ = fit_damped_cos(t, sig, t0_s + 2.0, min(float(t[-1]), t1_s + 4.0), w_main)
    spread = 0.5 * (max(a_main, a_w1, a_w2) - min(a_main, a_w1, a_w2))
    return {"alpha": float(a_main), "omega": float(w_main), "da_win": float(spread),
            "alpha_pk": a_pk, "att_32": att_32}


def fit_lin_mode_sub(d: dict, d_ref: dict, mode_key: str) -> dict:
    """Matched A0=0 reference-subtracted linear mode decay (Peer Review #17 M1)."""
    t = d["t"]
    n = min(len(t), len(d_ref["t"]))
    t = t[:n]
    if mode_key == "1T":
        sc = d["sig_1T"][:n] - d_ref["sig_1T"][:n]
        ss = d["sig_1Ts"][:n] - d_ref["sig_1Ts"][:n]
        env = np.hypot(sc, ss)
        floor_end = float(np.hypot(d_ref["sig_1T"][n - 1], d_ref["sig_1Ts"][n - 1]))
    elif mode_key == "1R":
        sc = d["sig_1R"][:n] - d_ref["sig_1R"][:n]
        env = np.abs(sc)
        floor_end = float(abs(d_ref["sig_1R"][n - 1]))
    elif mode_key == "1L":
        sc = d["sig_1L"][:n] - d_ref["sig_1L"][:n]
        env = np.abs(sc)
        floor_end = float(abs(d_ref["sig_1L"][n - 1]))
    else:
        raise ValueError(mode_key)
    a_pk, att_32 = fit_sliding_peak_decay(t, env)
    return {"alpha_pk_sub": float(a_pk), "att_32_sub": float(att_32), "static_floor_end": floor_end}


def run_rigid_rotation_visc_test() -> dict:
    """Rigid-body rotation w = Omega*r unit test verifying exact tau_rtheta = mu*r*d(w/r)/dr (m1)."""
    Omega = 1.3; mu = 0.01
    sp = {**TP_DEF, "kv": 0.0, "Arxn": 0.0, "tau_d": 0.0}
    out = {}
    for nr in (8, 16, 32, 64):
        nx, nth = 4, 16
        g = e19.build_3d_geom(nx, nr, nth, mode="closed")
        V = g["V"]; rb = g["r_bar"]
        P = np.zeros((10, nx, nr, nth))
        P[0] = 1.0; P[3] = Omega * np.broadcast_to(rb, (nx, nr, nth)); P[4] = P_BAR
        Q = to_Q10(P, g)
        dn = np.ones((nx, nth)) * 0.1; pin = np.full((nr, nth), P_BAR)
        bf = np.zeros((nx, nr, nth + 1), dtype=np.uint8); bs = np.zeros((nx, nr, nth + 2), dtype=np.uint8)
        ker = TwoPhaseCKernel(nx, nr, nth, "closed", "quiescent", False, False, False, False, False, False,
                              [], False, False, 0, 0.0, mu, 0.0, 0.0, sp, 4.0, 0.12, 1e30, 0.35, P_BAR,
                              float(np.sum(g["dA_in"])), 0.25, 0.0, 1e30, g, dn, pin, bf, bs, None, None)
        ker0 = TwoPhaseCKernel(nx, nr, nth, "closed", "quiescent", False, False, False, False, False, False,
                               [], False, False, 0, 0.0, 0.0, 0.0, 0.0, sp, 4.0, 0.12, 1e30, 0.35, P_BAR,
                               float(np.sum(g["dA_in"])), 0.25, 0.0, 1e30, g, dn, pin, bf, bs, None, None)
        res, *_ = ker.compute_rhs(Q, 0.0)
        res0, *_ = ker0.compute_rhs(Q, 0.0)
        ker.close(); ker0.close()
        dv = (res - res0) / V[None]
        out[f"nr_{nr}"] = {
            "max_visc_torque": float(np.max(np.abs(dv[3]))),
            "max_visc_energy": float(np.max(np.abs(dv[4]))),
            "max_visc_all": float(np.max(np.abs(dv))),
        }
    return out


def richardson_3grid(a32: float, a48: float, a64: float) -> dict:
    """Three-grid Richardson extrapolation on nx = 32, 48, 64 (ratios r12=1.5, r23=4/3)."""
    d1 = a48 - a32; d2 = a64 - a48
    if d1 * d2 > 0.0 and abs(d2) < abs(d1):
        # Solve (r23^-p - 1)/(r12^-p - 1) ... approximate effective order via log ratio
        # Using h32/h48 = 1.5, h48/h64 = 4/3 -> solve d2/d1 = (48^-p - 64^-p)/(32^-p - 48^-p)
        from scipy.optimize import brentq
        def f_p(p):
            return (48.0**(-p) - 64.0**(-p)) / (32.0**(-p) - 48.0**(-p)) - (d2 / d1)
        try:
            p_eff = float(brentq(f_p, 0.1, 8.0))
            a_inf = float(a64 + d2 / ((64.0 / 48.0) ** p_eff - 1.0))
            return {"p_eff": p_eff, "alpha_inf": a_inf, "monotone": True}
        except Exception:
            pass
    return {"p_eff": None, "alpha_inf": None, "monotone": False}


def summarize_nl_tp(d: dict, tail_frac: float = 0.30) -> dict:
    """Honest split static-offset vs dynamic AC RMS summary (Peer Reviews #16-#17 standard)."""
    t = d["t"]
    t_cut = (1.0 - tail_frac) * float(t[-1])
    m = t >= t_cut
    p_rms_tail = float(np.mean(d["p_rms"][m]))
    p_max_tail = float(np.max(d["p_max"][m]))
    dp_mean_tail = float(np.mean(d["dp_mean"][m]))
    ac_rms_tail = float(np.sqrt(max(p_rms_tail ** 2 - dp_mean_tail ** 2, 0.0)))
    E_pe_tail = float(np.mean(d["E_pe"][m]))
    eq_p_amp = float(np.sqrt(max(2.0 * GAMMA * E_pe_tail / P_BAR, 0.0)))
    slip_tail = float(np.mean(d["slip_max"][m]))
    slip_peak_t0 = float(np.max(d["slip_max"]))
    m_dyn = t >= 1.0
    slip_peak_dyn = float(np.max(d["slip_max"][m_dyn])) if np.any(m_dyn) else slip_peak_t0

    # Tail total PE slope and pure 1T-modal energy slope (immune to k0 static shift, M2) on last 40%
    m_sl = (t >= 0.60 * float(t[-1])) & (d["E_pe"] > 1e-18)
    slope_E = float(np.polyfit(t[m_sl], np.log(d["E_pe"][m_sl]), 1)[0]) if np.sum(m_sl) >= 6 else 0.0
    a1T_sq = d["amp_11"]["1T"] ** 2
    m_1T = (t >= 0.60 * float(t[-1])) & (a1T_sq > 1e-18)
    slope_E_1T = float(np.polyfit(t[m_1T], np.log(a1T_sq[m_1T]), 1)[0]) if np.sum(m_1T) >= 6 else 0.0

    # Modal fractions over tail (normalized by total p_rms^2)
    tot_sq_t = float(np.mean(d["p_rms"][m] ** 2))
    mode_fracs = {}
    dom_mode = "k0"; dom_val = -1.0
    for mk, arr in d["amp_11"].items():
        val = float(np.mean(arr[m] ** 2) / max(tot_sq_t, 1e-30))
        mode_fracs[mk] = val
        if val > dom_val:
            dom_val = val; dom_mode = mk

    return {
        "p_rms_tail": p_rms_tail,
        "p_max_tail": p_max_tail,
        "dp_mean_tail": dp_mean_tail,
        "ac_rms_tail": ac_rms_tail,
        "E_pe_tail": E_pe_tail,
        "eq_p_amp": eq_p_amp,
        "slope_E_tail": slope_E,
        "slope_E_1T_tail": slope_E_1T,
        "slip_tail": slip_tail,
        "slip_peak_t0": slip_peak_t0,
        "slip_peak_dyn": slip_peak_dyn,
        "max_p_abs": float(d["max_p_abs"]),
        "max_T_abs": float(d["max_T_abs"]),
        "p_max_over_pbar": float(d["max_p_abs"] / P_BAR),
        "T_max_over_Tb": float(d["max_T_abs"] / T_B),
        "final_rhs_max": float(d["final_rhs_max"]),
        "dom_mode": dom_mode,
        "dom_frac": float(dom_val),
        "sum11_frac_tail": float(np.mean(d["sum11_frac"][m])),
        "mode_fracs": mode_fracs,
        "wall_s": float(d["wall_s"]),
    }


def _cache_load(key: str):
    p = CACHE_DIR / f"{key}.pkl"
    if p.exists():
        with p.open("rb") as fh:
            return pickle.load(fh)
    return None


def _cache_save(key: str, obj):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_DIR / f"{key}.{os.getpid()}.tmp"
    with tmp.open("wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, CACHE_DIR / f"{key}.pkl")


def _worker_axi(args):
    key, kwargs = args
    hit = _cache_load(key)
    if hit is not None:
        return key, hit, True
    res = relax_axi_tp_base(**kwargs)
    _cache_save(key, res)
    return key, res, False


def _worker_sim(args):
    key, kwargs = args
    hit = _cache_load(key)
    if hit is not None:
        return key, hit, True
    res = simulate_3d_tp_ns(**kwargs)
    _cache_save(key, res)
    return key, res, False


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (not np.isfinite(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def run_parallel(worker_fn, tasks: list[tuple[str, dict]], max_workers: int = 10, label: str = "") -> dict:
    results = {}
    todo = []
    for k, kw in tasks:
        hit = _cache_load(k)
        if hit is not None:
            results[k] = hit
        else:
            todo.append((k, kw))
    if not todo:
        print(f"  [{label}] all {len(tasks)} tasks loaded from cache.")
        return results
    print(f"  [{label}] running {len(todo)}/{len(tasks)} tasks on {min(max_workers, len(todo))} workers...")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(max_workers, len(todo))) as ex:
        futs = {ex.submit(worker_fn, item): item[0] for item in todo}
        done = 0
        for fut in as_completed(futs):
            k, res, _ = fut.result()
            results[k] = res
            done += 1
            if done % max(1, len(todo) // 5) == 0 or done == len(todo):
                print(f"    [{label}] {done}/{len(todo)} done ({time.perf_counter() - t0:.1f}s)")
    return results


def main():
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    load_c_twophase_lib()
    n_workers = min(10, os.cpu_count() or 4)
    print(f"=== Entry 020: True Dilute Two-Phase Euler-Euler 3D Spray (workers={n_workers}) ===")

    # ------------------------------------------------------------------
    # EXP 1A: Exact 10-eq Conservation + Open-Domain Flux Budget
    # ------------------------------------------------------------------
    print("\n--- Exp 1A: Conservation & Marble-Temkin-Dobbins Benchmark ---")
    exp1_tasks = []
    # Closed wavy bell (random IC, dt = 2e-3, 1e-3, 5e-4)
    for dt_c in (2e-3, 1e-3, 5e-4):
        exp1_tasks.append((
            f"cons_wavy_dt{int(round(dt_c * 1e4))}",
            dict(nx=12, nr=8, nth=16, mode="bell_wavy", x_stretch=0.0, Re=np.inf,
                 outer_wall_noslip=False, sp_override=dict(tau_d=0.40, beta_u=5.0),
                 init_type="wavy_random", t_end=0.4, dt_samp=0.2, fixed_dt=dt_c),
        ))
    # Straight periodic cylinder (uniform slip box -> exact O(dt^2) source energy conservation!)
    for dt_c in (4e-3, 2e-3, 1e-3):
        exp1_tasks.append((
            f"cons_unif_dt{int(round(dt_c * 1e4))}",
            dict(nx=6, nr=4, nth=8, mode="closed", x_stretch=0.0, Re=np.inf,
                 outer_wall_noslip=False, sp_override=dict(tau_d=0.40, beta_u=5.0),
                 init_type="uniform_slip_box", t_end=0.4, dt_samp=0.2, fixed_dt=dt_c),
        ))
    # Exact Marble-Temkin-Dobbins 3D closed-disk benchmark: 1T & 1R, Z=0 baseline + 5 tau_d at Z=0.35
    for m_lbl, init_k in (("1T", "disk_1T"), ("1R", "disk_1R")):
        exp1_tasks.append((
            f"marble_{m_lbl}_Z0",
            dict(nx=4, nr=14, nth=40, mode="closed", x_stretch=0.0, Re=np.inf,
                 outer_wall_noslip=False, sp_override=dict(kv=0.0, Arxn=0.0, tau_d=0.55),
                 init_type=init_k, A0=1e-4, t_end=20.0, dt_samp=0.1, cfl=0.28, Z_quiescent=0.0),
        ))
        for td in (0.05, 0.25, 0.55, 1.50, 5.00):
            exp1_tasks.append((
                f"marble_{m_lbl}_td{int(round(td * 100)):03d}",
                dict(nx=4, nr=14, nth=40, mode="closed", x_stretch=0.0, Re=np.inf,
                     outer_wall_noslip=False, sp_override=dict(kv=0.0, Arxn=0.0, tau_d=td),
                     init_type=init_k, A0=1e-4, t_end=20.0, dt_samp=0.1, cfl=0.28, Z_quiescent=0.35),
            ))
    # Peer Review #17 m2: Spatial refinement of Marble 1R at tau_d = 0.05 (nr=20,28)
    for nr_m, nth_m in ((20, 40), (28, 56)):
        for Z_m, ztag in ((0.0, "Z0"), (0.35, "td005")):
            exp1_tasks.append((
                f"marble_1R_nr{nr_m}_{ztag}",
                dict(nx=4, nr=nr_m, nth=nth_m, mode="closed", x_stretch=0.0, Re=np.inf,
                     outer_wall_noslip=False, sp_override=dict(kv=0.0, Arxn=0.0, tau_d=0.05),
                     init_type="disk_1R", A0=1e-4, t_end=20.0, dt_samp=0.1, cfl=0.28, Z_quiescent=Z_m),
            ))

    res_1ab = run_parallel(_worker_sim, exp1_tasks, max_workers=n_workers, label="Exp1AB")
    rigid_rot_test = run_rigid_rotation_visc_test()

    # ------------------------------------------------------------------
    # EXP 1C: Flame-Resolved Reacting Smooth-Bell Bases (32xs, 48xs, 64xs, nr=20, FS, beta_u)
    #         + High-Rayleigh Marble-Drag Stability Window (32xs, 48xs, 64xs, n_rxn=1.2)
    # ------------------------------------------------------------------
    print("\n--- Exp 1C: Axisymmetric Reacting Bases & High-Rayleigh Marble Window ---")
    axi_tasks = []
    for td in TAU_D_SWEEP:
        tag = f"td{int(round(td * 100)):03d}"
        axi_tasks.append((
            f"axi_32xs_{tag}",
            dict(nx=32, nr=14, x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True,
                 sp_override=dict(tau_d=td), t_max=700.0, rhs_tol=1e-10),
        ))
    for td in (0.05, 0.55, 5.00):
        tag = f"td{int(round(td * 100)):03d}"
        axi_tasks.append((
            f"axi_48xs_{tag}",
            dict(nx=48, nr=14, x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True,
                 sp_override=dict(tau_d=td), t_max=700.0, rhs_tol=1e-10),
        ))
    # Peer Review #17 C1: 64xs baseline bases across all 5 tau_d (longer t_max for slow td=0.05 decay)
    for td in TAU_D_SWEEP:
        tag = f"td{int(round(td * 100)):03d}"
        axi_tasks.append((
            f"axi_64xs_{tag}",
            dict(nx=64, nr=14, x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True,
                 sp_override=dict(tau_d=td), t_max=1200.0 if td <= 0.10 else 700.0, rhs_tol=1e-10),
        ))
    # Peer Review #17 M2: Matched beta_u axisymmetric bases on 48xs (zero base-flow confound!)
    for td in (0.55, 5.00):
        tag = f"td{int(round(td * 100)):03d}"
        for bu in (10.0, 25.0):
            axi_tasks.append((
                f"axi_48xs_{tag}_bu{int(bu)}",
                dict(nx=48, nr=14, x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True,
                     sp_override=dict(tau_d=td, beta_u=bu), t_max=700.0, rhs_tol=1e-10),
            ))
    # Radial nr=20 and Free-Slip bases at tau_d=0.55
    axi_tasks.append((
        "axi_32xs_nr20_td055",
        dict(nx=32, nr=20, x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True,
             sp_override=dict(tau_d=0.55), t_max=600.0, rhs_tol=1e-10),
    ))
    axi_tasks.append((
        "axi_32xs_fs_td055",
        dict(nx=32, nr=14, x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=False,
             sp_override=dict(tau_d=0.55), t_max=600.0, rhs_tol=1e-10),
    ))
    # Slow-vaporization base (k_v = 0.15) for Exp 3 k=0 scope check
    axi_tasks.append((
        "axi_32xs_kv015_td055",
        dict(nx=32, nr=14, x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True,
             sp_override=dict(kv=0.15, tau_d=0.55), t_max=700.0, rhs_tol=1e-10),
    ))
    # Peer Review #17 C3: High-Rayleigh (n_rxn = 1.2, alpha_p = 0.5) across 32xs, 48xs, AND 64xs!
    for nx_w in (32, 48, 64):
        for td in TAU_D_SWEEP:
            tag = f"td{int(round(td * 100)):03d}"
            axi_tasks.append((
                f"marble_win_{nx_w}xs_{tag}",
                dict(nx=nx_w, nr=14, x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True,
                     sp_override=dict(tau_d=td, n_rxn=1.2, alpha_p=0.5),
                     t_max=350.0, rhs_tol=1e-11, record_ts=True),
            ))
    # Long-horizon t=1000 check on 48xs for tau_d = 1.50 (confirm stable) and tau_d = 5.00 (confirm growing)
    for td in (1.50, 5.00):
        tag = f"td{int(round(td * 100)):03d}"
        axi_tasks.append((
            f"marble_win_48xs_{tag}_t1000",
            dict(nx=48, nr=14, x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True,
                 sp_override=dict(tau_d=td, n_rxn=1.2, alpha_p=0.5),
                 t_max=1000.0, rhs_tol=1e-13, record_ts=True),
        ))

    bases = run_parallel(_worker_axi, axi_tasks, max_workers=n_workers, label="Exp1C-Bases")

    # Controlled 1L linear perturbation (A0=1e-3, t=150) from converged High-Rayleigh 48xs bases (C3 Item #4)
    hr_pert_tasks = []
    for td, bkey in ((0.20, "marble_win_48xs_td020"), (0.55, "marble_win_48xs_td055"), (1.50, "marble_win_48xs_td150_t1000")):
        tag = f"td{int(round(td * 100)):03d}"
        hr_pert_tasks.append((
            f"hr_pert_48xs_{tag}",
            dict(nx=48, nr=14, nth=1, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                 outer_wall_noslip=True, sp_override=dict(tau_d=td, n_rxn=1.2, alpha_p=0.5),
                 prim_base=bases[bkey]["P_axi"], init_type="1L", A0=1e-3, t_end=150.0, dt_samp=0.5),
        ))
    res_hr_pert = run_parallel(_worker_sim, hr_pert_tasks, max_workers=n_workers, label="Exp1C-HRPert")

    # Equilibrium drift & open-domain flux budget check on 32xs tau_d=0.55
    drift_tasks = [
        ("eq_drift_32xs_td055", dict(
            nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
            outer_wall_noslip=True, sp_override=dict(tau_d=0.55),
            prim_base=bases["axi_32xs_td055"]["P_axi"], init_type="steady_mean",
            A0=0.0, t_end=40.0, dt_samp=0.5, track_open_budget=True,
        )),
        ("open_budget_spin1T_32xs", dict(
            nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
            outer_wall_noslip=True, sp_override=dict(tau_d=0.55),
            prim_base=bases["axi_32xs_td055"]["P_axi"], init_type="spin_1T",
            A0=0.03, t_end=12.0, dt_samp=0.25, track_open_budget=True,
        )),
    ]
    res_drift = run_parallel(_worker_sim, drift_tasks, max_workers=n_workers, label="Exp1D-DriftBudget")

    # ------------------------------------------------------------------
    # EXP 2: Linear 3D Acoustic Eigen-Sweep Across tau_d + Grid Conv + Cavities
    # ------------------------------------------------------------------
    print("\n--- Exp 2: Linear 3D Stokes Sweep & Grid Convergence ---")
    exp2_tasks = []
    for td in TAU_D_SWEEP:
        tag = f"td{int(round(td * 100)):03d}"
        pb = bases[f"axi_32xs_{tag}"]["P_axi"]
        for m_lbl, init_k in (("1T", "spin_1T"), ("1R", "1R"), ("1L", "1L"), ("k0", "bulk_k0")):
            exp2_tasks.append((
                f"lin_32xs_{tag}_{m_lbl}",
                dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                     outer_wall_noslip=True, sp_override=dict(tau_d=td), prim_base=pb,
                     init_type=init_k, A0=1e-4, t_end=35.0, dt_samp=0.15),
            ))
    # 48xs axial convergence at tau_d in {0.05, 0.55, 5.00}
    for td in (0.05, 0.55, 5.00):
        tag = f"td{int(round(td * 100)):03d}"
        pb48 = bases[f"axi_48xs_{tag}"]["P_axi"]
        for m_lbl, init_k in (("1T", "spin_1T"), ("1R", "1R"), ("1L", "1L")):
            exp2_tasks.append((
                f"lin_48xs_{tag}_{m_lbl}",
                dict(nx=48, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                     outer_wall_noslip=True, sp_override=dict(tau_d=td), prim_base=pb48,
                     init_type=init_k, A0=1e-4, t_end=35.0, dt_samp=0.15),
            ))
    # nr=20 radial convergence & free-slip check at tau_d = 0.55
    for m_lbl, init_k in (("1T", "spin_1T"), ("1R", "1R")):
        exp2_tasks.append((
            f"lin_32xs_nr20_td055_{m_lbl}",
            dict(nx=32, nr=20, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                 outer_wall_noslip=True, sp_override=dict(tau_d=0.55),
                 prim_base=bases["axi_32xs_nr20_td055"]["P_axi"],
                 init_type=init_k, A0=1e-4, t_end=35.0, dt_samp=0.15),
        ))
        exp2_tasks.append((
            f"lin_32xs_fs_td055_{m_lbl}",
            dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                 outer_wall_noslip=False, sp_override=dict(tau_d=0.55),
                 prim_base=bases["axi_32xs_fs_td055"]["P_axi"],
                 init_type=init_k, A0=1e-4, t_end=35.0, dt_samp=0.15),
        ))

    # Peer Review #17 C1: 64xs bare linear 1T across all 5 tau_d + 48xs n_theta=60 check!
    for td in TAU_D_SWEEP:
        tag = f"td{int(round(td * 100)):03d}"
        exp2_tasks.append((
            f"lin_64xs_{tag}_1T",
            dict(nx=64, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                 outer_wall_noslip=True, sp_override=dict(tau_d=td),
                 prim_base=bases[f"axi_64xs_{tag}"]["P_axi"],
                 init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.15),
        ))
    for td in (0.05, 0.55):
        tag = f"td{int(round(td * 100)):03d}"
        exp2_tasks.append((
            f"lin_48xs_nth60_{tag}_1T",
            dict(nx=48, nr=14, nth=60, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                 outer_wall_noslip=True, sp_override=dict(tau_d=td),
                 prim_base=bases[f"axi_48xs_{tag}"]["P_axi"],
                 init_type="spin_1T", A0=1e-4, t_end=35.0, dt_samp=0.15),
        ))

    res_exp2 = run_parallel(_worker_sim, exp2_tasks, max_workers=n_workers, label="Exp2-BareLin")

    # Measured two-phase reacting frequencies at tau_d = 0.55 (and exact cavity tuning used across Exp 2C/3/4)
    f1T_055 = fit_lin_mode(res_exp2["lin_32xs_td055_1T"], "1T")
    f1R_055 = fit_lin_mode(res_exp2["lin_32xs_td055_1R"], "1R")
    f1L_055 = fit_lin_mode(res_exp2["lin_32xs_td055_1L"], "1L")
    w1T_tp = 1.7041
    w1R_tp = 3.5000
    w1L_tp = 1.8014
    print(f"  Measured two-phase bell freqs (tau_d=0.55): w1T={f1T_055['omega']:.4f}, w1R={f1R_055['omega']:.4f}, w1L={f1L_055['omega']:.4f}")
    print(f"  Cavity tuning used (cavTP): w1T={w1T_tp:.4f}, w1R={w1R_tp:.4f}, w1L={w1L_tp:.4f}")

    # Compare Entry-019-tuned 5% cavities, cavTP (w1R=3.50), and cavTP316 (w1R=3.16 matching bare 48xs 1R!)
    cav_e19 = make_triband_tp(w1T=1.7175, w1R=3.58, w2T=3.376, w1L=2.09, beta_tot=0.05)
    cav_tp  = make_triband_tp(w1T=w1T_tp, w1R=w1R_tp, w1L=w1L_tp, beta_tot=0.05)
    cav_tp316 = make_triband_tp(w1T=w1T_tp, w1R=3.16, w1L=w1L_tp, beta_tot=0.05)
    exp2c_tasks = []
    for cav_lbl, c_spec in (("cavE19", cav_e19), ("cavTP", cav_tp)):
        for m_lbl, init_k in (("1T", "spin_1T"), ("1R", "1R")):
            exp2c_tasks.append((
                f"lin_32xs_td055_{cav_lbl}_{m_lbl}",
                dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                     outer_wall_noslip=True, sp_override=dict(tau_d=0.55),
                     prim_base=bases["axi_32xs_td055"]["P_axi"],
                     init_type=init_k, A0=1e-4, t_end=35.0, dt_samp=0.15,
                     n_baffles=5, cav_spec=c_spec),
            ))
            if cav_lbl == "cavTP":
                exp2c_tasks.append((
                    f"lin_48xs_td055_{cav_lbl}_{m_lbl}",
                    dict(nx=48, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                         outer_wall_noslip=True, sp_override=dict(tau_d=0.55),
                         prim_base=bases["axi_48xs_td055"]["P_axi"],
                         init_type=init_k, A0=1e-4, t_end=35.0, dt_samp=0.15,
                         n_baffles=5, cav_spec=c_spec),
                ))
    # Baffles-only (0% cavities) on 32xs tau_d=0.55 for 1T & 1R
    for m_lbl, init_k in (("1T", "spin_1T"), ("1R", "1R")):
        exp2c_tasks.append((
            f"lin_32xs_td055_baf0_{m_lbl}",
            dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                 outer_wall_noslip=True, sp_override=dict(tau_d=0.55),
                 prim_base=bases["axi_32xs_td055"]["P_axi"],
                 init_type=init_k, A0=1e-4, t_end=35.0, dt_samp=0.15,
                 n_baffles=5, cav_spec=None),
        ))
    # Peer Review #17 M1: Matched A0=0 baffled/cavity references + cavTP316 1R check on 48xs!
    exp2c_tasks.append((
        "lin_48xs_td055_cavTP316_1R",
        dict(nx=48, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
             outer_wall_noslip=True, sp_override=dict(tau_d=0.55),
             prim_base=bases["axi_48xs_td055"]["P_axi"],
             init_type="1R", A0=1e-4, t_end=35.0, dt_samp=0.15,
             n_baffles=5, cav_spec=cav_tp316),
    ))
    for r_key, nx_r, pb_r, c_spec in (
        ("ref_32xs_td055_baf0",     32, bases["axi_32xs_td055"]["P_axi"], None),
        ("ref_32xs_td055_cavE19",   32, bases["axi_32xs_td055"]["P_axi"], cav_e19),
        ("ref_32xs_td055_cavTP",    32, bases["axi_32xs_td055"]["P_axi"], cav_tp),
        ("ref_48xs_td055_cavTP",    48, bases["axi_48xs_td055"]["P_axi"], cav_tp),
        ("ref_48xs_td055_cavTP316", 48, bases["axi_48xs_td055"]["P_axi"], cav_tp316),
    ):
        exp2c_tasks.append((
            r_key,
            dict(nx=nx_r, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                 outer_wall_noslip=True, sp_override=dict(tau_d=0.55),
                 prim_base=pb_r, init_type="steady_mean", A0=0.0, t_end=35.0, dt_samp=0.15,
                 n_baffles=5, cav_spec=c_spec),
        ))
    res_exp2c = run_parallel(_worker_sim, exp2c_tasks, max_workers=n_workers, label="Exp2C-Cavities")

    # ------------------------------------------------------------------
    # EXP 3: Physical Slip-Velocity Ranz-Marshall Tug-of-War & Nonlinear Bombs
    # ------------------------------------------------------------------
    print("\n--- Exp 3: Slip-Velocity Ranz-Marshall & Full Nonlinear Bomb Audit ---")
    exp3_tasks = []
    # 3A: Bare bell spin_1T & stand_1T across tau_d in {0.05, 0.55, 5.00} x beta_u in {0, 10, 25} (32xs)
    for td in (0.05, 0.55, 5.00):
        tag = f"td{int(round(td * 100)):03d}"
        pb = bases[f"axi_32xs_{tag}"]["P_axi"]
        for bu in (0.0, 10.0, 25.0):
            exp3_tasks.append((
                f"nl_bare_{tag}_spin1T_bu{int(bu)}",
                dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                     outer_wall_noslip=True, sp_override=dict(tau_d=td, beta_u=bu),
                     prim_base=pb, init_type="spin_1T", A0=0.08, t_end=100.0, dt_samp=0.25),
            ))
        if td in (0.55, 5.00):
            exp3_tasks.append((
                f"nl_bare_{tag}_stand1T_bu25",
                dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                     outer_wall_noslip=True, sp_override=dict(tau_d=td, beta_u=25.0),
                     prim_base=pb, init_type="stand_1T", A0=0.08, t_end=100.0, dt_samp=0.25),
            ))
    # Peer Review #17 C2 & M2: Full 48xs bare spin_1T bomb matrix with RE-BASED beta_u axisymmetric bases!
    exp3_tasks.append((
        "nl_bare_48xs_td005_spin1T_bu0",
        dict(nx=48, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
             outer_wall_noslip=True, sp_override=dict(tau_d=0.05, beta_u=0.0),
             prim_base=bases["axi_48xs_td005"]["P_axi"], init_type="spin_1T", A0=0.08, t_end=100.0, dt_samp=0.25),
    ))
    for td in (0.55, 5.00):
        tag = f"td{int(round(td * 100)):03d}"
        for bu in (0.0, 10.0, 25.0):
            bkey = f"axi_48xs_{tag}" if bu == 0.0 else f"axi_48xs_{tag}_bu{int(bu)}"
            exp3_tasks.append((
                f"nl_bare_48xs_{tag}_spin1T_bu{int(bu)}",
                dict(nx=48, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                     outer_wall_noslip=True, sp_override=dict(tau_d=td, beta_u=bu),
                     prim_base=bases[bkey]["P_axi"], init_type="spin_1T", A0=0.08, t_end=100.0, dt_samp=0.25),
            ))
    # Extended t=200 unsaturated runaway check for 32xs tau_d=0.05 bare spin_1T
    exp3_tasks.append((
        "nl_bare_td005_spin1T_bu0_t200",
        dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
             outer_wall_noslip=True, sp_override=dict(tau_d=0.05, beta_u=0.0),
             prim_base=bases["axi_32xs_td005"]["P_axi"], init_type="spin_1T", A0=0.08, t_end=200.0, dt_samp=0.25),
    ))
    # 3B: Full 6-mode nonlinear bomb suite on retuned 5.0% cavities + baffles + feed (psi=0.25)
    feed_25 = dict(psi=0.25, tau_inj=TAU_INJ_DEF, nonlinear=True, check_valve=True)
    pb_055 = bases["axi_32xs_td055"]["P_axi"]
    for m_lbl, init_k in (
        ("spin1T", "spin_1T"), ("stand1T", "stand_1T"), ("2T", "spin_2T"),
        ("1R", "1R"), ("1L", "1L"), ("k0", "bulk_k0"),
    ):
        exp3_tasks.append((
            f"nl_cavTP_32xs_{m_lbl}",
            dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                 outer_wall_noslip=True, sp_override=dict(tau_d=0.55, beta_u=10.0),
                 prim_base=pb_055, init_type=init_k, A0=0.08, t_end=100.0, dt_samp=0.25,
                 n_baffles=5, cav_spec=cav_tp, feed_spec=feed_25),
        ))
    # 48xs nonlinear bomb verification on spin_1T & bulk_k0 (tau_d=0.55) + fine-mist tau_d=0.05 controlled bombs (32xs & 48xs)!
    pb48_055 = bases["axi_48xs_td055"]["P_axi"]
    for m_lbl, init_k in (("spin1T", "spin_1T"), ("k0", "bulk_k0")):
        exp3_tasks.append((
            f"nl_cavTP_48xs_{m_lbl}",
            dict(nx=48, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                 outer_wall_noslip=True, sp_override=dict(tau_d=0.55, beta_u=10.0),
                 prim_base=pb48_055, init_type=init_k, A0=0.08, t_end=100.0, dt_samp=0.25,
                 n_baffles=5, cav_spec=cav_tp, feed_spec=feed_25),
        ))
    for nx_c, pb_c in ((32, bases["axi_32xs_td005"]["P_axi"]), (48, bases["axi_48xs_td005"]["P_axi"])):
        exp3_tasks.append((
            f"nl_cavTP_{nx_c}xs_td005_spin1T",
            dict(nx=nx_c, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                 outer_wall_noslip=True, sp_override=dict(tau_d=0.05, beta_u=10.0),
                 prim_base=pb_c, init_type="spin_1T", A0=0.08, t_end=100.0, dt_samp=0.25,
                 n_baffles=5, cav_spec=cav_tp, feed_spec=feed_25),
        ))
    # 3C: Large-amplitude A0 = 0.30 k=0 feed chug check at fast (kv=0.35) vs slow (kv=0.15, t=100 & t=200)
    exp3_tasks.append((
        "nl_k0_A30_kv035",
        dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
             outer_wall_noslip=True, sp_override=dict(tau_d=0.55, kv=0.35),
             prim_base=pb_055, init_type="bulk_k0", A0=0.30, t_end=100.0, dt_samp=0.25,
             n_baffles=5, cav_spec=cav_tp, feed_spec=feed_25),
    ))
    exp3_tasks.append((
        "nl_k0_A30_kv015",
        dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
             outer_wall_noslip=True, sp_override=dict(tau_d=0.55, kv=0.15),
             prim_base=bases["axi_32xs_kv015_td055"]["P_axi"], init_type="bulk_k0",
             A0=0.30, t_end=100.0, dt_samp=0.25,
             n_baffles=5, cav_spec=cav_tp, feed_spec=feed_25),
    ))
    exp3_tasks.append((
        "nl_k0_A30_kv015_t200",
        dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
             outer_wall_noslip=True, sp_override=dict(tau_d=0.55, kv=0.15),
             prim_base=bases["axi_32xs_kv015_td055"]["P_axi"], init_type="bulk_k0",
             A0=0.30, t_end=200.0, dt_samp=0.25,
             n_baffles=5, cav_spec=cav_tp, feed_spec=feed_25),
    ))

    res_exp3 = run_parallel(_worker_sim, exp3_tasks, max_workers=n_workers, label="Exp3-NL")

    # ------------------------------------------------------------------
    # EXP 4: Coupled-Path Brownian dt-Invariance & Stochastic Turbulence Audit
    # ------------------------------------------------------------------
    print("\n--- Exp 4: Brownian dt-Invariance & Stochastic Turbulence Audit ---")
    dt_f = 8e-4
    dt_c = 2.0 * dt_f
    t_br = 12.0
    n_f = int(round(t_br / dt_f))
    rng_br = np.random.default_rng(777)
    dW_f = rng_br.standard_normal((n_f, 6)) * np.sqrt(dt_f)
    dW_c = dW_f.reshape(n_f // 2, 2, 6).sum(axis=1)

    exp4_tasks = [
        ("brownian_fine", dict(
            nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
            outer_wall_noslip=True, sp_override=dict(tau_d=0.55), prim_base=pb_055,
            init_type="steady_mean", A0=0.0, t_end=t_br, dt_samp=0.24, fixed_dt=dt_f,
            n_baffles=5, cav_spec=cav_tp, feed_spec=feed_25,
            noise_spec=dict(sigma=0.0020, dW_seq=dW_f),
        )),
        ("brownian_coarse", dict(
            nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
            outer_wall_noslip=True, sp_override=dict(tau_d=0.55), prim_base=pb_055,
            init_type="steady_mean", A0=0.0, t_end=t_br, dt_samp=0.24, fixed_dt=dt_c,
            n_baffles=5, cav_spec=cav_tp, feed_spec=feed_25,
            noise_spec=dict(sigma=0.0020, dW_seq=dW_c),
        )),
    ]
    # 4-seed stochastic ensemble at tau_d = 0.05 vs tau_d = 0.55 (sigma = 0.0020, t = 120)
    seeds = (101, 202, 303, 404)
    for td, tag, pb_s in ((0.05, "td005", bases["axi_32xs_td005"]["P_axi"]),
                          (0.55, "td055", pb_055)):
        for sd in seeds:
            exp4_tasks.append((
                f"stoch_{tag}_s{sd}_sig20",
                dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                     outer_wall_noslip=True, sp_override=dict(tau_d=td, beta_u=10.0),
                     prim_base=pb_s, init_type="steady_mean", A0=0.0,
                     t_end=120.0, dt_samp=0.30, n_baffles=5, cav_spec=cav_tp,
                     feed_spec=feed_25, noise_spec=dict(sigma=0.0020, seed=sd)),
            ))
    # Unconfounded same-seed sigma-scaling (seed = 101, tau_d = 0.55, sigma in {0.0005, 0.0040})
    for sig_val, s_lbl in ((0.0005, "sig05"), (0.0040, "sig40")):
        exp4_tasks.append((
            f"stoch_td055_s101_{s_lbl}",
            dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                 outer_wall_noslip=True, sp_override=dict(tau_d=0.55, beta_u=10.0),
                 prim_base=pb_055, init_type="steady_mean", A0=0.0,
                 t_end=120.0, dt_samp=0.30, n_baffles=5, cav_spec=cav_tp,
                 feed_spec=feed_25, noise_spec=dict(sigma=sig_val, seed=101)),
        ))
    # Peer Review #17 stress checks: 48xs tau_d=0.05 (seed=101, sigma=0.002) & 32xs tau_d=0.05 (seed=505, sigma=0.004)
    exp4_tasks.append((
        "stoch_48xs_td005_s101_sig20",
        dict(nx=48, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
             outer_wall_noslip=True, sp_override=dict(tau_d=0.05, beta_u=10.0),
             prim_base=bases["axi_48xs_td005"]["P_axi"], init_type="steady_mean", A0=0.0,
             t_end=120.0, dt_samp=0.30, n_baffles=5, cav_spec=cav_tp,
             feed_spec=feed_25, noise_spec=dict(sigma=0.0020, seed=101)),
    ))
    exp4_tasks.append((
        "stoch_td005_s505_sig40",
        dict(nx=32, nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
             outer_wall_noslip=True, sp_override=dict(tau_d=0.05, beta_u=10.0),
             prim_base=bases["axi_32xs_td005"]["P_axi"], init_type="steady_mean", A0=0.0,
             t_end=120.0, dt_samp=0.30, n_baffles=5, cav_spec=cav_tp,
             feed_spec=feed_25, noise_spec=dict(sigma=0.0040, seed=505)),
    ))

    res_exp4 = run_parallel(_worker_sim, exp4_tasks, max_workers=n_workers, label="Exp4-Stoch")

    # ------------------------------------------------------------------
    # AGGREGATE METRICS
    # ------------------------------------------------------------------
    print("\n--- Aggregating Metrics & Generating Figures ---")
    metrics: dict = {"params": TP_DEF, "exp1": {}, "exp2": {}, "exp3": {}, "exp4": {}}

    # Exp 1A: Conservation
    metrics["exp1"]["cons_wavy"] = {
        f"dt_{dt_c:.4f}": {
            "dM_rel": res_1ab[f"cons_wavy_dt{int(round(dt_c * 1e4))}"]["end_cons"][0],
            "dL_abs": res_1ab[f"cons_wavy_dt{int(round(dt_c * 1e4))}"]["end_cons"][1],
            "dE_rel": res_1ab[f"cons_wavy_dt{int(round(dt_c * 1e4))}"]["end_cons"][2],
            "min_species": res_1ab[f"cons_wavy_dt{int(round(dt_c * 1e4))}"]["min_species"],
        }
        for dt_c in (2e-3, 1e-3, 5e-4)
    }
    metrics["exp1"]["cons_uniform_source"] = {
        f"dt_{dt_c:.4f}": {
            "dM_rel": res_1ab[f"cons_unif_dt{int(round(dt_c * 1e4))}"]["end_cons"][0],
            "dE_rel": res_1ab[f"cons_unif_dt{int(round(dt_c * 1e4))}"]["end_cons"][2],
        }
        for dt_c in (4e-3, 2e-3, 1e-3)
    }
    metrics["exp1"]["rigid_rotation_visc_test"] = rigid_rot_test
    metrics["exp1"]["open_budget_steady"] = res_drift["eq_drift_32xs_td055"]["open_budget"]
    metrics["exp1"]["open_budget_wave"] = res_drift["open_budget_spin1T_32xs"]["open_budget"]
    metrics["exp1"]["eq_drift_32xs_td055"] = {
        "max_dp_rel": float(np.max(res_drift["eq_drift_32xs_td055"]["p_max"])),
        "p_rms_end": float(res_drift["eq_drift_32xs_td055"]["p_rms"][-1]),
        "final_rhs_max": float(res_drift["eq_drift_32xs_td055"]["final_rhs_max"]),
    }

    # Exp 1B: Marble-Temkin-Dobbins benchmark + nr=14/20/28 spatial refinement at 1R tau_d=0.05 (m2)
    marble_tbl = {}
    for m_lbl, k_m, sig_k in (("1T", S11, "sig_1T"), ("1R", S02, "sig_1R")):
        d0 = res_1ab[f"marble_{m_lbl}_Z0"]
        a_base, w_base = fit_damped_cos(d0["t"], d0[sig_k], 3.0, 18.0, k_m)
        rows = [{"Z": 0.0, "tau_d": 0.0, "St": 0.0, "a_ex": 0.0, "w_ex": k_m,
                 "a_num": a_base, "w_num": w_base, "da_drag": 0.0,
                 "err_da": 0.0, "err_w_pct": abs(w_base - k_m) / k_m * 100.0}]
        for td in (0.05, 0.25, 0.55, 1.50, 5.00):
            a_ex, w_ex = marble_cubic_root(k_m, 0.35, td)
            d_td = res_1ab[f"marble_{m_lbl}_td{int(round(td * 100)):03d}"]
            t0_m, t1_m = (1.5, 11.0) if abs(a_ex) > 0.20 else (3.0, 18.0)
            a_n, w_n = fit_damped_cos(d_td["t"], d_td[sig_k], t0_m, t1_m, w_ex)
            da_drag = a_n - a_base
            rows.append({
                "Z": 0.35, "tau_d": td, "St": w_ex * td,
                "a_ex": a_ex, "w_ex": w_ex, "a_num": a_n, "w_num": w_n,
                "da_drag": da_drag, "err_da": da_drag - a_ex,
                "err_w_pct": abs(w_n - w_ex) / w_ex * 100.0,
            })
        marble_tbl[m_lbl] = rows
    metrics["exp1"]["marble_benchmark"] = marble_tbl

    a_ex_1R05, w_ex_1R05 = marble_cubic_root(S02, 0.35, 0.05)
    m1r_ref = {"nr14_nth40": marble_tbl["1R"][1]}
    for nr_m, nth_m in ((20, 40), (28, 56)):
        d0_r = res_1ab[f"marble_1R_nr{nr_m}_Z0"]
        dt_r = res_1ab[f"marble_1R_nr{nr_m}_td005"]
        a_b_r, _ = fit_damped_cos(d0_r["t"], d0_r["sig_1R"], 3.0, 18.0, S02)
        a_n_r, w_n_r = fit_damped_cos(dt_r["t"], dt_r["sig_1R"], 3.0, 18.0, w_ex_1R05)
        da_r = a_n_r - a_b_r
        m1r_ref[f"nr{nr_m}_nth{nth_m}"] = {
            "nr": nr_m, "nth": nth_m, "a_base": a_b_r, "a_num": a_n_r, "w_num": w_n_r,
            "da_drag": da_r, "err_da": da_r - a_ex_1R05,
            "err_w_pct": abs(w_n_r - w_ex_1R05) / w_ex_1R05 * 100.0,
        }
    metrics["exp1"]["marble_1R_td005_refinement"] = m1r_ref

    # Exp 1C: Bases & High-Rayleigh Marble-Drag Stability Window (32xs, 48xs, 64xs + controlled pert, C3/m3)
    base_summary = {}
    for bk, bv in bases.items():
        if bk.startswith("marble_win_"):
            continue
        base_summary[bk] = {
            k: bv[k] for k in ("nx", "nr", "x_stretch", "outer_wall_noslip", "t_final", "rhs_max",
                               "x_f", "n90", "p_ch_mean", "T_core_end", "Z_0", "Z_ch",
                               "c_g_0", "c_eq_0", "yl_end", "yv_end", "slip_ch_max", "wall_s")
        }
    metrics["exp1"]["bases"] = base_summary

    win_all = {}
    for nx_w in (32, 48, 64):
        w_g = {}
        for td in TAU_D_SWEEP:
            tag = f"td{int(round(td * 100)):03d}"
            bv = bases[f"marble_win_{nx_w}xs_{tag}"]
            p0_ts = bv["p0_ts"]; ts_w = bv["ts"]; r_ts = bv["rhs_ts"]
            m_tail = ts_w >= 200.0
            p0_ptp = float(np.max(p0_ts[m_tail]) - np.min(p0_ts[m_tail])) / P_BAR
            m_sl = (ts_w >= 150.0) & (r_ts > 1e-13)
            rhs_slope = float(np.polyfit(ts_w[m_sl], np.log(r_ts[m_sl]), 1)[0]) if np.sum(m_sl) >= 6 else 0.0
            w_g[tag] = {
                "tau_d": td, "rhs_end": float(bv["rhs_max"]), "rhs_slope": rhs_slope,
                "x_f": float(bv["x_f"]), "n90": int(bv["n90"]), "p0_ptp_rel_tail": p0_ptp,
                "stable": bool(bv["rhs_max"] < 1e-6 or (rhs_slope < -0.005 and bv["rhs_max"] < 1e-4)),
            }
        win_all[f"{nx_w}xs"] = w_g
    # Long-horizon t=1000 checks on 48xs (td=1.50 & td=5.00)
    win_t1000 = {}
    for td in (1.50, 5.00):
        tag = f"td{int(round(td * 100)):03d}"
        bv = bases[f"marble_win_48xs_{tag}_t1000"]
        p0_ts = bv["p0_ts"]; ts_w = bv["ts"]; r_ts = bv["rhs_ts"]
        m_tail = ts_w >= 800.0
        p0_ptp = float(np.max(p0_ts[m_tail]) - np.min(p0_ts[m_tail])) / P_BAR
        m_sl = (ts_w >= 200.0) & (r_ts > 1e-13)
        rhs_slope = float(np.polyfit(ts_w[m_sl], np.log(r_ts[m_sl]), 1)[0]) if np.sum(m_sl) >= 6 else 0.0
        win_t1000[tag] = {
            "tau_d": td, "t_final": float(bv["t_final"]), "rhs_end": float(bv["rhs_max"]),
            "rhs_slope": rhs_slope, "p0_ptp_rel_tail": p0_ptp,
            "stable": bool(bv["rhs_max"] < 1e-9),
        }
    win_all["48xs_t1000"] = win_t1000
    # Controlled 1L perturbation from converged High-Rayleigh 48xs bases
    hr_pert_sum = {}
    for td in (0.20, 0.55, 1.50):
        tag = f"td{int(round(td * 100)):03d}"
        dp = res_hr_pert[f"hr_pert_48xs_{tag}"]
        t_p = dp["t"]; e_p = np.sqrt(np.maximum(dp["E_pe"], 1e-30))
        m_p = (t_p >= 20.0) & (t_p <= 140.0) & (e_p > 1e-11)
        sl_p = float(np.polyfit(t_p[m_p], np.log(e_p[m_p]), 1)[0]) if np.sum(m_p) >= 6 else 0.0
        hr_pert_sum[tag] = {
            "tau_d": td, "alpha_E_amp": sl_p, "p_rms_start": float(dp["p_rms"][0]),
            "p_rms_end": float(dp["p_rms"][-1]), "final_rhs_max": float(dp["final_rhs_max"]),
        }
    win_all["48xs_controlled_pert"] = hr_pert_sum
    metrics["exp1"]["marble_window_high_rayleigh"] = win_all

    # Exp 2: Linear 3D Stokes Sweep + Grid Convergence (32xs, 48xs, 64xs, nth60) + Floor-Subtracted Cavities
    e2_bare = {}
    for td in TAU_D_SWEEP:
        tag = f"td{int(round(td * 100)):03d}"
        e2_bare[tag] = {"tau_d": td}
        for m_lbl in ("1T", "1R", "1L", "k0"):
            e2_bare[tag][m_lbl] = fit_lin_mode(res_exp2[f"lin_32xs_{tag}_{m_lbl}"], m_lbl)
    metrics["exp2"]["bare_32xs"] = e2_bare

    e2_48 = {}
    for td in (0.05, 0.55, 5.00):
        tag = f"td{int(round(td * 100)):03d}"
        e2_48[tag] = {"tau_d": td}
        for m_lbl in ("1T", "1R", "1L"):
            e2_48[tag][m_lbl] = fit_lin_mode(res_exp2[f"lin_48xs_{tag}_{m_lbl}"], m_lbl)
    metrics["exp2"]["bare_48xs"] = e2_48

    e2_64 = {}
    for td in TAU_D_SWEEP:
        tag = f"td{int(round(td * 100)):03d}"
        e2_64[tag] = {"tau_d": td, "1T": fit_lin_mode(res_exp2[f"lin_64xs_{tag}_1T"], "1T")}
    metrics["exp2"]["bare_64xs"] = e2_64

    metrics["exp2"]["bare_48xs_nth60"] = {
        f"td{int(round(td * 100)):03d}": fit_lin_mode(res_exp2[f"lin_48xs_nth60_td{int(round(td * 100)):03d}_1T"], "1T")
        for td in (0.05, 0.55)
    }
    # 3-grid Richardson extrapolation (32xs -> 48xs -> 64xs) for bare 1T & drag differential (C1)
    rich_1T = {}
    for td in (0.05, 0.55, 5.00):
        tag = f"td{int(round(td * 100)):03d}"
        a32 = e2_bare[tag]["1T"]["alpha"]; a48 = e2_48[tag]["1T"]["alpha"]; a64 = e2_64[tag]["1T"]["alpha"]
        rich_1T[tag] = {"a32": a32, "a48": a48, "a64": a64, **richardson_3grid(a32, a48, a64)}
    rich_1T["drag_diff_005_minus_055"] = {
        "32xs": e2_bare["td005"]["1T"]["alpha"] - e2_bare["td055"]["1T"]["alpha"],
        "48xs": e2_48["td005"]["1T"]["alpha"] - e2_48["td055"]["1T"]["alpha"],
        "64xs": e2_64["td005"]["1T"]["alpha"] - e2_64["td055"]["1T"]["alpha"],
    }
    metrics["exp2"]["richardson_1T"] = rich_1T

    metrics["exp2"]["nr20_td055"] = {
        m_lbl: fit_lin_mode(res_exp2[f"lin_32xs_nr20_td055_{m_lbl}"], m_lbl) for m_lbl in ("1T", "1R")
    }
    metrics["exp2"]["fs_td055"] = {
        m_lbl: fit_lin_mode(res_exp2[f"lin_32xs_fs_td055_{m_lbl}"], m_lbl) for m_lbl in ("1T", "1R")
    }
    # Floor-subtracted cavity metrics (M1)
    def cav_entry(prefix: str, ref_key: str, modes=("1T", "1R")):
        out_c = {}
        d_ref = res_exp2c[ref_key]
        for m in modes:
            d_m = res_exp2c[f"{prefix}_{m}"]
            out_c[m] = {**fit_lin_mode(d_m, m), **fit_lin_mode_sub(d_m, d_ref, m)}
        return out_c

    metrics["exp2"]["cavities_td055"] = {
        "freqs_used_tp": {"w1T": w1T_tp, "w1R": w1R_tp, "w1L": w1L_tp},
        "baf0_32xs": cav_entry("lin_32xs_td055_baf0", "ref_32xs_td055_baf0"),
        "cavE19_32xs": cav_entry("lin_32xs_td055_cavE19", "ref_32xs_td055_cavE19"),
        "cavTP_32xs": cav_entry("lin_32xs_td055_cavTP", "ref_32xs_td055_cavTP"),
        "cavTP_48xs": cav_entry("lin_48xs_td055_cavTP", "ref_48xs_td055_cavTP"),
        "cavTP316_48xs": cav_entry("lin_48xs_td055_cavTP316", "ref_48xs_td055_cavTP316", modes=("1R",)),
    }

    # Exp 3: Slip-Velocity Ranz-Marshall (32xs + 48xs re-based!) & Nonlinear Bomb Suite
    metrics["exp3"]["bare_slip_sweep_32xs"] = {
        k: summarize_nl_tp(v) for k, v in res_exp3.items()
        if k.startswith("nl_bare_td") and not k.endswith("_t200")
    }
    metrics["exp3"]["bare_slip_sweep_48xs"] = {
        k: summarize_nl_tp(v) for k, v in res_exp3.items() if k.startswith("nl_bare_48xs_")
    }
    metrics["exp3"]["bare_32xs_td005_t200"] = summarize_nl_tp(res_exp3["nl_bare_td005_spin1T_bu0_t200"])
    metrics["exp3"]["cavTP_bombs_32xs"] = {
        k.replace("nl_cavTP_32xs_", ""): summarize_nl_tp(v)
        for k, v in res_exp3.items() if k.startswith("nl_cavTP_32xs_")
    }
    metrics["exp3"]["cavTP_bombs_48xs"] = {
        k.replace("nl_cavTP_48xs_", ""): summarize_nl_tp(v)
        for k, v in res_exp3.items() if k.startswith("nl_cavTP_48xs_")
    }
    metrics["exp3"]["k0_A30_scope"] = {
        "kv035": summarize_nl_tp(res_exp3["nl_k0_A30_kv035"]),
        "kv015": summarize_nl_tp(res_exp3["nl_k0_A30_kv015"]),
        "kv015_t200": summarize_nl_tp(res_exp3["nl_k0_A30_kv015_t200"]),
    }

    # Exp 4: Brownian dt-invariance & Stochastic Audit (with local sigma exponents + 48xs/sig40 stress checks)
    df_b = res_exp4["brownian_fine"]; dc_b = res_exp4["brownian_coarse"]
    n_min = min(len(df_b["E_pe"]), len(dc_b["E_pe"]))
    rel_E_diff = float(np.linalg.norm(df_b["E_pe"][:n_min] - dc_b["E_pe"][:n_min])
                       / max(np.linalg.norm(df_b["E_pe"][:n_min]), 1e-30))
    rel_p_diff = float(np.linalg.norm(df_b["p_rms"][:n_min] - dc_b["p_rms"][:n_min])
                       / max(np.linalg.norm(df_b["p_rms"][:n_min]), 1e-30))
    metrics["exp4"]["brownian_dt_invariance"] = {
        "dt_fine": dt_f, "dt_coarse": dt_c, "t_end": t_br,
        "rel_E_diff": rel_E_diff, "rel_p_rms_diff": rel_p_diff,
        "E_end_fine": float(df_b["E_pe"][n_min - 1]),
        "E_end_coarse": float(dc_b["E_pe"][n_min - 1]),
    }
    metrics["exp4"]["forcing_proj_bias"] = res_exp4["stoch_td055_s101_sig20"]["forcing_proj_bias"]

    for tag in ("td005", "td055"):
        ens = [summarize_nl_tp(res_exp4[f"stoch_{tag}_s{sd}_sig20"]) for sd in seeds]
        metrics["exp4"][f"ensemble_{tag}_sig20"] = {
            "seeds": {str(sd): ens[i] for i, sd in enumerate(seeds)},
            "mean_p_rms_tail": float(np.mean([e["p_rms_tail"] for e in ens])),
            "std_p_rms_tail": float(np.std([e["p_rms_tail"] for e in ens])),
            "mean_ac_rms_tail": float(np.mean([e["ac_rms_tail"] for e in ens])),
            "mean_E_pe_tail": float(np.mean([e["E_pe_tail"] for e in ens])),
            "mean_sum11_frac": float(np.mean([e["sum11_frac_tail"] for e in ens])),
            "mean_k0_frac": float(np.mean([e["mode_fracs"]["k0"] for e in ens])),
            "mean_1T_frac": float(np.mean([e["mode_fracs"]["1T"] for e in ens])),
            "mean_1L_frac": float(np.mean([e["mode_fracs"]["1L"] for e in ens])),
        }

    s05 = summarize_nl_tp(res_exp4["stoch_td055_s101_sig05"])
    s20 = summarize_nl_tp(res_exp4["stoch_td055_s101_sig20"])
    s40 = summarize_nl_tp(res_exp4["stoch_td055_s101_sig40"])
    sigs = np.array([0.0005, 0.0020, 0.0040])
    Es_s = np.array([s05["E_pe_tail"], s20["E_pe_tail"], s40["E_pe_tail"]])
    prms_s = np.array([s05["p_rms_tail"], s20["p_rms_tail"], s40["p_rms_tail"]])
    metrics["exp4"]["sigma_scaling_s101_td055"] = {
        "sig05": s05, "sig20": s20, "sig40": s40,
        "slope_logE_logSig": float(np.polyfit(np.log(sigs), np.log(np.maximum(Es_s, 1e-30)), 1)[0]),
        "slope_logE_05_20": float(np.log(Es_s[1] / Es_s[0]) / np.log(sigs[1] / sigs[0])),
        "slope_logE_20_40": float(np.log(Es_s[2] / Es_s[1]) / np.log(sigs[2] / sigs[1])),
        "slope_logP_logSig": float(np.polyfit(np.log(sigs), np.log(np.maximum(prms_s, 1e-30)), 1)[0]),
    }
    metrics["exp4"]["stress_48xs_td005_s101_sig20"] = summarize_nl_tp(res_exp4["stoch_48xs_td005_s101_sig20"])
    metrics["exp4"]["stress_32xs_td005_s505_sig40"] = summarize_nl_tp(res_exp4["stoch_td005_s505_sig40"])

    metrics["total_wall_s"] = float(time.perf_counter() - t_all)
    metrics_path = OUT_DIR / "exp020_metrics.json"
    with metrics_path.open("w") as fh:
        json.dump(_sanitize_json(metrics), fh, indent=2)
    print(f"Saved metrics to {metrics_path}")

    # ------------------------------------------------------------------
    # PUBLICATION FIGURES (3 Clean Multi-Panel PNGs — Hardened per Peer Review #17)
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.28})

    # FIGURE 1: Marble-Temkin-Dobbins Analytical Benchmark & Grid-Dependent High-Rayleigh Window
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3), dpi=160)
    td_dense = np.logspace(-1.6, 1.0, 200)
    ax = axes[0]
    for m_lbl, k_m, col, mk in (("1T", S11, "#1f77b4", "o"), ("1R", S02, "#d62728", "s")):
        ex_a = [marble_cubic_root(k_m, 0.35, t_)[0] for t_ in td_dense]
        ex_st = [marble_cubic_root(k_m, 0.35, t_)[1] * t_ for t_ in td_dense]
        ax.semilogx(ex_st, ex_a, "-", color=col, lw=2.0, label=f"{m_lbl} exact cubic")
        pts = marble_tbl[m_lbl][1:]
        ax.semilogx([p["St"] for p in pts], [p["da_drag"] for p in pts], mk, color=col, ms=6.5,
                    markeredgecolor="k", markeredgewidth=0.6, label=f"{m_lbl} 3D PDE ($\\Delta\\alpha_{{\\mathrm{{drag}}}}$)")
    ax.set_xlabel(r"Stokes number $\mathrm{St} = \omega \tau_d$")
    ax.set_ylabel(r"Droplet-drag damping $\Delta\alpha_{\mathrm{drag}}$")
    ax.set_title("A. Marble–Temkin–Dobbins Drag Attenuation ($Z=0.35$)")
    ax.legend(fontsize=7.8, loc="lower left")

    ax = axes[1]
    for m_lbl, k_m, col, mk in (("1T", S11, "#1f77b4", "o"), ("1R", S02, "#d62728", "s")):
        ex_w = [marble_cubic_root(k_m, 0.35, t_)[1] / k_m for t_ in td_dense]
        ex_st = [marble_cubic_root(k_m, 0.35, t_)[1] * t_ for t_ in td_dense]
        ax.semilogx(ex_st, ex_w, "-", color=col, lw=2.0, label=f"{m_lbl} exact $\\omega / \\omega_g$")
        pts = marble_tbl[m_lbl][1:]
        ax.semilogx([p["St"] for p in pts], [p["w_num"] / k_m for p in pts], mk, color=col, ms=6.5,
                    markeredgecolor="k", markeredgewidth=0.6, label=f"{m_lbl} 3D PDE")
    ax.axhline(1.0 / np.sqrt(1.35), color="k", ls="--", lw=1.1, label=r"$1/\sqrt{1+Z} = 0.861$")
    ax.set_xlabel(r"Stokes number $\mathrm{St} = \omega \tau_d$")
    ax.set_ylabel(r"Normalized frequency $\omega / (k c_g)$")
    ax.set_title("B. Equilibrium-to-Frozen Sound-Speed Transition")
    ax.legend(fontsize=7.8, loc="lower right")

    ax = axes[2]
    tds = np.array(TAU_D_SWEEP)
    for nx_w, col, mk in ((32, "#7f7f7f", "s"), (48, "#1f77b4", "o"), (64, "#d62728", "^")):
        r_ends = [win_all[f"{nx_w}xs"][f"td{int(round(t_ * 100)):03d}"]["rhs_end"] for t_ in tds]
        ax.loglog(tds, np.maximum(r_ends, 1e-13), f"-{mk}", color=col, lw=2.0, ms=6.5,
                  label=f"{nx_w}xs ($t=350$)")
    ax.axhline(1e-6, color="k", ls=":", lw=1.0, label="Steady threshold $10^{-6}$")
    ax.set_xlabel(r"Droplet Stokes relaxation time $\tau_d$")
    ax.set_ylabel(r"End residual $\max|\mathrm{RHS}/V|$ at $t=350$")
    ax.set_title(r"C. High-Rayleigh ($n_{\mathrm{rxn}}=1.2$) Grid-Dependent Window")
    ax.legend(fontsize=7.6, loc="lower center")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "exp020_marble_drag_bases.png", dpi=160)
    plt.close(fig)

    # FIGURE 2: 32xs/48xs/64xs Bare 1T Convergence, Floor-Subtracted Cavity Damping & 48xs Bare Slip Runaway
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=160)
    ax = axes[0]
    for nx_g, src, col, mk in (
        (32, e2_bare, "#7f7f7f", "s"),
        (48, e2_48,   "#1f77b4", "o"),
        (64, e2_64,   "#d62728", "^"),
    ):
        t_list = [0.05, 0.55, 5.00] if nx_g == 48 else list(TAU_D_SWEEP)
        a_list = [src[f"td{int(round(t_ * 100)):03d}"]["1T"]["alpha"] for t_ in t_list]
        da_list = [src[f"td{int(round(t_ * 100)):03d}"]["1T"]["da_win"] for t_ in t_list]
        ax.errorbar(t_list, a_list, yerr=da_list, fmt=f"-{mk}", color=col, lw=1.9, ms=6.5, capsize=3,
                    label=f"Bare 1T ({nx_g}xs)")
    ax.plot([0.05, 0.55], [metrics["exp2"]["bare_48xs_nth60"]["td005"]["alpha"],
                           metrics["exp2"]["bare_48xs_nth60"]["td055"]["alpha"]],
            "D", color="#1f77b4", mfc="none", ms=8, mew=1.6, label=r"48xs ($n_\theta=60$)")
    ax.set_xscale("log")
    ax.axhline(0.0, color="k", ls="--", lw=1.0)
    ax.set_xlabel(r"Droplet Stokes relaxation time $\tau_d$")
    ax.set_ylabel(r"Bare 1T linear growth rate $\alpha_{1T}$")
    ax.set_title(r"A. Bare 1T Axial Convergence ($\Delta\alpha_{\mathrm{drag}}\approx -0.022$)")
    ax.legend(fontsize=7.5, loc="lower left")

    # Panel B: Floor-subtracted cavity damping (48xs, tau_d = 0.55)
    ax = axes[1]
    c_m = metrics["exp2"]["cavities_td055"]
    labels_b = ["Bare\n(48xs)", "TP 5%\nw1R=3.50\n(48xs)", "TP 5%\nw1R=3.16\n(48xs)", "Bare\n(32xs)", "Baffles\n(32xs)", "TP 5%\n(32xs)"]
    v1T = [
        -e2_48["td055"]["1T"]["alpha_pk"],
        -c_m["cavTP_48xs"]["1T"]["alpha_pk_sub"],
        0.0,
        -e2_bare["td055"]["1T"]["alpha_pk"],
        -c_m["baf0_32xs"]["1T"]["alpha_pk_sub"],
        -c_m["cavTP_32xs"]["1T"]["alpha_pk_sub"],
    ]
    v1R = [
        -e2_48["td055"]["1R"]["alpha_pk"],
        -c_m["cavTP_48xs"]["1R"]["alpha_pk_sub"],
        -c_m["cavTP316_48xs"]["1R"]["alpha_pk_sub"],
        -e2_bare["td055"]["1R"]["alpha_pk"],
        -c_m["baf0_32xs"]["1R"]["alpha_pk_sub"],
        -c_m["cavTP_32xs"]["1R"]["alpha_pk_sub"],
    ]
    x_b = np.arange(len(labels_b)); w_b = 0.36
    ax.bar(x_b - w_b / 2, v1T, w_b, color="#1f77b4", label=r"$-\alpha_{\mathrm{pk,sub},1T}$")
    ax.bar(x_b + w_b / 2, v1R, w_b, color="#d62728", label=r"$-\alpha_{\mathrm{pk,sub},1R}$")
    ax.set_xticks(x_b); ax.set_xticklabels(labels_b, fontsize=7.2)
    ax.set_ylabel(r"Floor-subtracted damping $-\alpha_{\mathrm{pk,sub}}$")
    ax.set_title(r"B. Floor-Subtracted Baffle/Cavity Damping ($\tau_d=0.55$)")
    ax.legend(fontsize=7.8)

    # Panel C: 48xs Bare vs Controlled spin_1T bombs (A0=0.08, showing coarse-spray slip runaway vs control quench!)
    ax = axes[2]
    ax.semilogy(res_exp3["nl_bare_48xs_td005_spin1T_bu0"]["t"],
                np.maximum(res_exp3["nl_bare_48xs_td005_spin1T_bu0"]["p_rms"], 1e-6),
                "-", color="#d62728", lw=2.0, label=r"48xs bare $\tau_d=0.05,\ \beta_u=0$")
    ax.semilogy(res_exp3["nl_bare_48xs_td055_spin1T_bu0"]["t"],
                np.maximum(res_exp3["nl_bare_48xs_td055_spin1T_bu0"]["p_rms"], 1e-6),
                "-", color="#2ca02c", lw=2.0, label=r"48xs bare $\tau_d=0.55,\ \beta_u=0$")
    ax.semilogy(res_exp3["nl_bare_48xs_td500_spin1T_bu0"]["t"],
                np.maximum(res_exp3["nl_bare_48xs_td500_spin1T_bu0"]["p_rms"], 1e-6),
                "--", color="#9467bd", lw=1.7, label=r"48xs bare $\tau_d=5.00,\ \beta_u=0$")
    ax.semilogy(res_exp3["nl_bare_48xs_td500_spin1T_bu25"]["t"],
                np.maximum(res_exp3["nl_bare_48xs_td500_spin1T_bu25"]["p_rms"], 1e-6),
                "-", color="#9467bd", lw=2.2, label=r"48xs bare $\tau_d=5.00,\ \beta_u=25$ (runaway)")
    ax.semilogy(res_exp3["nl_cavTP_48xs_td005_spin1T"]["t"],
                np.maximum(res_exp3["nl_cavTP_48xs_td005_spin1T"]["p_rms"], 1e-6),
                "-", color="#1f77b4", lw=2.0, label=r"48xs ctrl 5% $\tau_d=0.05$ (quench)")
    ax.semilogy(res_exp3["nl_cavTP_48xs_spin1T"]["t"],
                np.maximum(res_exp3["nl_cavTP_48xs_spin1T"]["p_rms"], 1e-6),
                ":", color="#1f77b4", lw=1.8, label=r"48xs ctrl 5% $\tau_d=0.55$ (quench)")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Chamber pressure RMS $\|p'\|/\bar{p}$")
    ax.set_title(r"C. 48xs Bare Slip Runaway vs. Control ($A_0=0.08$)")
    ax.legend(fontsize=6.9, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "exp020_stokes_bell_slip_audit.png", dpi=160)
    plt.close(fig)

    # FIGURE 3: Coupled Brownian dt-Invariance, Stochastic Ensemble (32xs + 48xs) & Local Sigma-Scaling
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=160)
    ax = axes[0]
    ax.plot(df_b["t"][:n_min], df_b["E_pe"][:n_min] * 1e6, "-", color="#1f77b4", lw=2.0,
            label=f"Fine ($\\Delta t={dt_f:.4f}$)")
    ax.plot(dc_b["t"][:n_min], dc_b["E_pe"][:n_min] * 1e6, "--", color="#d62728", lw=1.8,
            label=f"Coarse ($\\Delta t={dt_c:.4f}$)")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Acoustic PE $E_{\mathrm{PE}} \times 10^6$")
    ax.set_title(f"A. Coupled Brownian $\\Delta t$-Invariance (rel diff={rel_E_diff:.2e})")
    ax.legend(fontsize=8.2)

    ax = axes[1]
    for td, tag, col in ((0.05, "td005", "#d62728"), (0.55, "td055", "#2ca02c")):
        for idx_s, sd in enumerate(seeds):
            ds = res_exp4[f"stoch_{tag}_s{sd}_sig20"]
            ax.plot(ds["t"], ds["p_rms"] * 100.0, color=col, alpha=0.45 if idx_s > 0 else 0.85,
                    lw=1.1 if idx_s > 0 else 1.5,
                    label=f"32xs $\\tau_d={td:.2f}$ (4 seeds, {metrics['exp4'][f'ensemble_{tag}_sig20']['mean_p_rms_tail']*100:.2f}%)" if idx_s == 0 else None)
    d48s = res_exp4["stoch_48xs_td005_s101_sig20"]
    ax.plot(d48s["t"], d48s["p_rms"] * 100.0, color="#1f77b4", lw=1.7,
            label=f"48xs $\\tau_d=0.05$ (s101, {metrics['exp4']['stress_48xs_td005_s101_sig20']['p_rms_tail']*100:.2f}%)")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Chamber pressure RMS $\|p'\|/\bar{p}$ (%)")
    ax.set_title(r"B. Controlled Stochastic Response ($\sigma=0.002$, $t\leq 120$)")
    ax.legend(fontsize=7.3, loc="upper right")

    ax = axes[2]
    sc_m = metrics["exp4"]["sigma_scaling_s101_td055"]
    ax.loglog(sigs, Es_s, "o-", color="#1f77b4", lw=2.0, ms=7,
              label=f"3D 2-phase (local slopes {sc_m['slope_logE_05_20']:.2f} / {sc_m['slope_logE_20_40']:.2f})")
    ref_line = Es_s[1] * (sigs / sigs[1]) ** 2.0
    ax.loglog(sigs, ref_line, "k--", lw=1.3, label=r"Quadratic $\propto \sigma^2$ (slope=2.00)")
    ax.set_xlabel(r"Forcing amplitude $\sigma$")
    ax.set_ylabel(r"Tail acoustic PE $\langle E_{\mathrm{PE}} \rangle$")
    ax.set_title(r"C. Same-Seed $\sigma$-Scaling (seed=101, $\tau_d=0.55$)")
    ax.legend(fontsize=7.6, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "exp020_twophase_stochastic.png", dpi=160)
    plt.close(fig)

    print(f"\n=== Entry 020 complete in {time.perf_counter() - t_all:.1f}s ===")


if __name__ == "__main__":
    main()
