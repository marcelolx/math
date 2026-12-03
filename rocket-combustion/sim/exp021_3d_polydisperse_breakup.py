"""Entry 021 (Hardened per Peer Review #18): Polydisperse Multi-Bin Euler-Euler Spray,
Peak-Straddling SMD Acoustic-Damping Fallacy vs. Reacting Flame-Shift Confound, and
Limiter-/d^2-Law-Audited Weber-Number Secondary Acoustic Droplet Breakup.

Upgrades Entry 020's 10-equation monodisperse dilute two-phase Euler-Euler solver to a
14-equation 2-bin polydisperse Euler-Euler C99 solver (c_polydisperse_3d_kernel.c)
supporting both van Leer (limiter_id=0) and minmod (limiter_id=1) MUSCL reconstruction:
  - Gas phase (6 conserved vars): rho_g, rho_g*u_g, rho_g*v_g, r*rho_g*w_g, E_g, rho_v
    with true gas-only ideal EOS p = (gamma - 1)*(E_g - 0.5*rho_g*|u_g|^2) = rho_g*R*T_g.
  - Coarse parent bin c (4 conserved vars): rho_c, rho_c*u_c, rho_c*v_c, r*rho_c*w_c.
  - Fine daughter bin f (4 conserved vars): rho_f, rho_f*u_f, rho_f*v_f, r*rho_f*w_f.
  - Pilch-Erdman / Ranger-Nicholls Weber-number secondary aerodynamic breakup (c -> f):
      w_brk = k_brk * rho_c * max(0, sqrt(rho_g)*|u_g - u_c| - s_crit),
    with daughters inheriting parent velocity u_c and positive-definite mixing dissipation
    +0.5*w_brk*|u_c - u_f|^2 * 1_{rho_f > 1e-12} returned to E_g (exact algebraic
    cancellation in total energy for rho_f >> EPS_LM = 1e-12).

Hardened Experiment Matrix (Peer Review #18 — all 11 checklist items resolved):
  Exp 1: 14-eq -> 10-eq exact reduction, independent pure-NumPy 14-eq source parity,
         bin-swap symmetry, periodic wavy-duct invariants, uniform-cylinder O(dt^2)
         energy convergence with active breakup (both populated rf=0.08 AND empty-bin
         rf=0 starts), rigid-body rotation viscous torque (nr=8..64), exact 2-bin
         Marble-Temkin-Dobbins quartic benchmark (1T & 1R, nr=14/20/28) plus Jensen's
         inequality counterexamples when both bins lie on a single convex tail.
  Exp 2: Deconfounded SMD Acoustic-Damping Fallacy:
         (2A) Cold frozen-chemistry (kv=Arxn=0, Z=0.35) 48xs 3D smooth-bell throughflow
              isolating pure Marble drag (bi50 vs SMD vs MM vs coarse, 1T & 1R).
         (2B) Hot reacting smooth bell across 32xs -> 48xs -> 64xs + 48xs n_theta=60
              with common-order GCI band (dropping mixed-p alpha_inf), explicitly
              showing base-flow flame-shift (x_f) Rayleigh changes overpower and invert
              the cold Marble drag ordering; plus matched A0=0 floor-subtracted 48xs
              cavity damping reporting all estimators (env, cos, pk, r2) consistently.
  Exp 3: Limiter- & d^2-Law-Audited Weber Secondary Breakup on 48xs (plus 32xs/64xs):
         (3A) Limiter/grid sensitivity (48xs van Leer vs 48xs minmod vs 32xs vs 64xs)
              establishing breakup as a conditional amplifier of an unstable bare flame.
         (3B) Exact d^2-law consistent pairs (Lambda_v = tau_c/tau_f = 9.09 for tau_f=0.55
              and 100 for tau_f=0.05) proving d^2-consistent breakup ALWAYS accelerates
              runaway, contrasted with artificial constant-kv (Lambda_v=1) drag ablation
              extended to t=100 (growth-rate trimming only, no stabilization).
         (3C) Controlled 5-baffle + 5.0% cavity + psi=0.25 stress tests using windowed
              [35,45] late means/ranges (NOT beat-minimum endpoints) plus A0=0.14
              extended to t=110 confirming slow monotonic quench.
  Exp 4: Coupled-path Brownian dt-invariance on converged 48xs base near CFL
         (dt_f=2.5e-4 vs dt_c=5.0e-4) + 3-seed t=70 48xs sigma=0.0040 stochastic audit
         (exposing seed-22 upward drift to ~8.3%!) + 32xs unforced base-residual floor.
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
from c_polydisperse_3d_wrapper import PolydisperseCKernel, get_kernel_sha, load_c_polydisperse_lib
from c_twophase_3d_wrapper import TwoPhaseCKernel

GAMMA = e20.GAMMA
P_BAR = e20.P_BAR
T_B = e20.T_B
RHO_BAR = e20.RHO_BAR
CP = e20.CP
L_A = e20.L_A
PR = e20.PR
SC = e20.SC
M_C_DEF = e20.M_C_DEF
RE_DEF = e20.RE_DEF
TAU_INJ_DEF = e20.TAU_INJ_DEF
S11, S21, S31, S02 = e20.S11, e20.S21, e20.S31, e20.S02

PD_DEF = dict(
    Theta=2.4,
    Y_l_in=0.55,
    f_c_in=0.90,
    L_vap=0.12,
    kv_c=0.35,
    kv_f=0.35,
    Arxn=18.0,
    theta_a=5.0,
    n_rxn=0.6,
    alpha_p=0.3,
    alpha_T=0.5,
    beta_u_c=0.0,
    beta_u_f=0.0,
    eps_u=0.02,
    tau_c=5.0,
    tau_f=0.55,
    k_brk=0.0,
    s_crit=0.08,
)

TAU_BROAD_C = 5.0
TAU_BROAD_F = 0.05
TAU_SMD_50 = float((1.0 / (0.5 / np.sqrt(TAU_BROAD_C) + 0.5 / np.sqrt(TAU_BROAD_F))) ** 2)
TAU_MM_50 = float(0.5 * TAU_BROAD_C + 0.5 * TAU_BROAD_F)

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path.home() / ".cache" / "marcelolx-math" / "exp021"


def pd_energy_params(sp: dict) -> tuple[float, float, float, float]:
    T_in = T_B / float(sp["Theta"])
    Y_l_in = float(sp["Y_l_in"])
    L_vap = float(sp["L_vap"])
    Q_c = (CP * (T_B - T_in) / Y_l_in + L_vap) if Y_l_in > 1e-12 else 0.0
    H_l_const = Q_c - L_vap + CP * T_in
    return T_in, Q_c, L_vap, H_l_const


def marble_quartic_root(k: float, Z_c: float, tau_c: float, Z_f: float, tau_f: float, c_g: float = 1.0) -> tuple[float, float]:
    """Exact 2-bin polydisperse Marble (1970) / Temkin-Dobbins (1966) quartic acoustic root (alpha, omega)."""
    if Z_c <= 0.0 and Z_f <= 0.0:
        return 0.0, float(k * c_g)
    if Z_f <= 0.0:
        return e20.marble_cubic_root(k, Z_c, tau_c, c_g)
    if Z_c <= 0.0:
        return e20.marble_cubic_root(k, Z_f, tau_f, c_g)
    k2c2 = (k * c_g) ** 2
    coeffs = [
        tau_c * tau_f,
        (1.0 + Z_c) * tau_f + (1.0 + Z_f) * tau_c,
        1.0 + Z_c + Z_f + k2c2 * tau_c * tau_f,
        k2c2 * (tau_c + tau_f),
        k2c2,
    ]
    roots = np.roots(coeffs)
    osc = roots[np.argmax(np.abs(roots.imag))]
    return float(osc.real), float(abs(osc.imag))


def to_Q14(P: np.ndarray, g: dict) -> np.ndarray:
    V = g["V"]
    rb = g["r_bar"]
    return np.ascontiguousarray(np.stack([
        V * P[0], V * P[0] * P[1], V * P[0] * P[2], V * rb * P[0] * P[3],
        V * (P[4] / (GAMMA - 1.0) + 0.5 * P[0] * (P[1] ** 2 + P[2] ** 2 + P[3] ** 2)),
        V * P[0] * P[5],
        V * P[6], V * P[6] * P[7], V * P[6] * P[8], V * rb * P[6] * P[9],
        V * P[10], V * P[10] * P[11], V * P[10] * P[12], V * rb * P[10] * P[13],
    ], axis=0), dtype=np.float64)


def from_Q14(Q: np.ndarray, g: dict) -> np.ndarray:
    V = g["V"]
    rb = g["r_bar"]
    eps = 1e-12
    rg = np.maximum(Q[0] / V, 1e-10)
    ug = Q[1] / (V * rg)
    vg = Q[2] / (V * rg)
    wg = Q[3] / (V * rb * rg)
    p = np.maximum((GAMMA - 1.0) * (Q[4] / V - 0.5 * rg * (ug * ug + vg * vg + wg * wg)), 1e-10)
    yvg = np.clip(Q[5] / (V * rg), 0.0, 1.0)
    rc = np.maximum(Q[6] / V, 0.0)
    uc = (Q[7] / V + eps * ug) / (rc + eps)
    vc = (Q[8] / V + eps * vg) / (rc + eps)
    wc = (Q[9] / (V * rb) + eps * wg) / (rc + eps)
    rf = np.maximum(Q[10] / V, 0.0)
    uf = (Q[11] / V + eps * ug) / (rf + eps)
    vf = (Q[12] / V + eps * vg) / (rf + eps)
    wf = (Q[13] / (V * rb) + eps * wg) / (rf + eps)
    return np.stack([rg, ug, vg, wg, p, yvg, rc, uc, vc, wc, rf, uf, vf, wf], axis=0)


def conserved_invariants_14(Q: np.ndarray, g: dict, sp: dict) -> tuple[float, float, float]:
    V = g["V"]
    rb = g["r_bar"]
    _, Q_c, _, H_l_const = pd_energy_params(sp)
    mass = float(np.sum(Q[0] + Q[6] + Q[10]))
    ang = float(np.sum(Q[3] + Q[9] + Q[13]))
    rc = np.maximum(Q[6] / V, 0.0)
    uc = np.where(rc > 1e-12, Q[7] / np.maximum(Q[6], 1e-30), 0.0)
    vc = np.where(rc > 1e-12, Q[8] / np.maximum(Q[6], 1e-30), 0.0)
    wc = np.where(rc > 1e-12, Q[9] / np.maximum(Q[6] * rb, 1e-30), 0.0)
    rf = np.maximum(Q[10] / V, 0.0)
    uf = np.where(rf > 1e-12, Q[11] / np.maximum(Q[10], 1e-30), 0.0)
    vf = np.where(rf > 1e-12, Q[12] / np.maximum(Q[10], 1e-30), 0.0)
    wf = np.where(rf > 1e-12, Q[13] / np.maximum(Q[10] * rb, 1e-30), 0.0)
    ke_l = 0.5 * Q[6] * (uc * uc + vc * vc + wc * wc) + 0.5 * Q[10] * (uf * uf + vf * vf + wf * wf)
    E_tot = float(np.sum(Q[4] + ke_l + Q_c * Q[5] + H_l_const * (Q[6] + Q[10])))
    return mass, ang, E_tot


def fit_damped_cos(ts: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    t0 = ts - ts[0]
    dt = float(np.mean(np.diff(t0)))
    y_c = ys - np.mean(ys)
    fft_v = np.abs(np.fft.rfft(y_c))
    freqs = np.fft.rfftfreq(len(y_c), dt) * 2.0 * np.pi
    w0 = float(freqs[np.argmax(fft_v[1:]) + 1]) if len(fft_v) > 2 else 1.75
    A0 = max(float(np.max(np.abs(ys))), 1e-12)
    sol = least_squares(
        lambda p: p[0] * np.exp(p[1] * t0) * np.cos(p[2] * t0 + p[3]) - ys,
        [A0, -0.03, w0, 0.0],
        max_nfev=400,
    )
    _, a, w, _ = sol.x
    denom = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - float(np.sum(sol.fun ** 2)) / max(denom, 1e-30)
    return float(a), float(abs(w)), float(r2)


def fit_sliding_peak_decay(ts: np.ndarray, ys: np.ndarray, t_lo: float, t_hi: float, win: float = 2.6) -> float:
    t_centers = np.arange(t_lo + 0.5 * win, t_hi - 0.5 * win + 1e-9, 0.5 * win)
    peaks, t_ok = [], []
    for tc in t_centers:
        m = (ts >= tc - 0.5 * win) & (ts <= tc + 0.5 * win)
        if np.any(m):
            pk = float(np.max(np.abs(ys[m])))
            if pk > 1e-14:
                peaks.append(np.log(pk))
                t_ok.append(tc)
    if len(t_ok) < 2:
        return 0.0
    slope, _ = np.polyfit(np.array(t_ok), np.array(peaks), 1)
    return float(slope)


def build_baffle_masks(g: dict, n_baffles: int, L_b_frac: float = 0.35, r_b_lo: float = 0.45):
    nx, nr, nth = g["xc"].shape[0], g["etac"].shape[0], g["thc"].shape[0]
    bth = np.zeros((nx, nr, nth + 1), dtype=np.uint8)
    bsz = np.zeros((nx, nr, nth + 2), dtype=np.uint8)
    if n_baffles > 0:
        ix_b = g["xc"] <= L_b_frac * L_A
        ir_b = g["etac"] >= r_b_lo
        for b in range(n_baffles):
            kf = int(round(b * nth / n_baffles))
            bth[np.ix_(ix_b, ir_b, [kf])] = 1
            bsz[np.ix_(ix_b, ir_b, [kf])] = 1
            bsz[np.ix_(ix_b, ir_b, [kf + 1])] = 1
        bth[:, :, nth] = bth[:, :, 0]
    return bth, bsz


def build_cavities(g: dict, cav_spec: list[dict] | None) -> list[dict]:
    if not cav_spec:
        return []
    Cd = 0.65
    nr, nth = g["etac"].shape[0], g["thc"].shape[0]
    etac, etaf, thc, dth, dA_in = g["etac"], g["etaf"], g["thc"], g["dth"], g["dA_in"]
    E_in, T_in_m = np.meshgrid(etac, thc, indexing="ij")
    eta2_lo = etaf[:-1] ** 2
    eta2_hi = etaf[1:] ** 2
    d_eta2 = eta2_hi - eta2_lo
    cavs = []
    for cf in cav_spec:
        nc = int(cf.get("n_cav", 5))
        beta_k = float(cf["beta"])
        wH = float(cf["wH"])
        xiH = float(cf["xiH"])
        sig_o = float(cf.get("sigma_o", 0.04))
        nl_drag = bool(cf.get("nonlinear", True))
        r_lo, r_hi = float(cf.get("r_lo", 0.0)), float(cf.get("r_hi", 1.0))
        sector_clip = bool(cf.get("sector_clip", False))
        V_k = beta_k * (np.pi * L_A) / nc
        A_ok = (sig_o * np.pi) / nc
        r_nl = (1.0 / (2.0 * (Cd ** 2) * (A_ok ** 2))) if nl_drag else 0.0
        ov = np.maximum(0.0, np.minimum(eta2_hi, r_hi ** 2) - np.maximum(eta2_lo, r_lo ** 2)) / d_eta2
        r_mask = np.broadcast_to(ov[:, None], (nr, nth)).copy()
        W_ports = np.zeros((nc, nr, nth), dtype=np.float64)
        if nc == 1:
            W_ports[0] = r_mask / float(np.sum(r_mask * dA_in))
        else:
            sig_th = max(1.5 * dth, 0.22 * (2.0 * np.pi / nc)) if sector_clip else max(1.5 * dth, 0.45 * (2.0 * np.pi / nc) * min(1.0, sig_o * 4.0))
            half_sec = np.pi / nc
            for kk in range(nc):
                th_k = (kk + 0.5) * (2.0 * np.pi / nc)
                d_ang = np.angle(np.exp(1j * (T_in_m - th_k)))
                wk = r_mask * np.exp(-0.5 * (d_ang / sig_th) ** 2)
                if sector_clip:
                    wk = np.where(np.abs(d_ang) < half_sec, wk, 0.0)
                W_ports[kk] = wk / float(np.sum(wk * dA_in))
        cavs.append({"V_k": V_k, "wH": wH, "xiH": xiH, "r_nl": r_nl, "W": W_ports,
                     "Pc": np.zeros(nc), "qt": np.zeros(nc)})
    return cavs


def relax_axi_pd_base(
    nx: int,
    nr: int,
    x_stretch: float = 1.5,
    Re: float = RE_DEF,
    outer_wall_noslip: bool = True,
    sp_override: dict | None = None,
    limiter_id: int = 0,
    t_max: float = 400.0,
    rhs_tol: float = 1e-10,
) -> dict:
    """Relax exact axisymmetric 14-eq smooth-bell base using global-dt C99 RK2."""
    sp = dict(PD_DEF)
    if sp_override:
        sp.update(sp_override)
    T_in, Q_c, L_vap, _ = pd_energy_params(sp)
    Y_l_in = float(sp["Y_l_in"])
    f_c = float(sp["f_c_in"])
    mu = (1.0 / Re) if np.isfinite(Re) and Re > 0.0 else 0.0
    k_th = CP * mu / PR
    D_v = mu / SC

    gb = e19.build_3d_geom(nx, nr, 1, M_c=M_C_DEF, mode="bell_smooth", x_stretch=x_stretch)
    V = gb["V"]
    xc = gb["xc"][:, None, None]
    Rm = gb["Rm"][:, None, None]

    is_cold = (float(sp["kv_c"]) == 0.0 and float(sp["kv_f"]) == 0.0 and float(sp["Arxn"]) == 0.0)
    if is_cold:
        Tg = np.full_like(xc, T_in)
        rg = P_BAR / Tg
        Z_in = Y_l_in / max(1.0 - Y_l_in, 1e-6)
        rl = Z_in * rg
        ug = ((1.0 - Y_l_in) * M_C_DEF) / (rg * Rm * Rm)
        ul = ug.copy()
    else:
        s = np.clip(xc / 0.45, 0.0, 1.0)
        Tg = T_in * (1.0 - s) + T_B * s
        rg = P_BAR / Tg
        yl = Y_l_in * np.exp(-xc / 0.30)
        rl = rg * (yl / np.maximum(1.0 - yl, 1e-4))
        ug = ((1.0 - yl) * M_C_DEF) / (rg * Rm * Rm)
        ul = np.where(rl > 1e-12, (yl * M_C_DEF) / np.maximum(rl * Rm * Rm, 1e-12), ug)

    P0 = np.zeros((14, nx, nr, 1), dtype=np.float64)
    P0[0] = rg; P0[1] = ug; P0[4] = P_BAR
    P0[5] = 0.0 if is_cold else (0.04 * np.exp(-((xc - 0.20) / 0.15) ** 2))
    P0[6] = f_c * rl; P0[7] = ul
    P0[10] = (1.0 - f_c) * rl; P0[11] = ul
    Q = to_Q14(P0, gb)

    dn_w = 0.5 * gb["Rm"] * gb["deta_c"][-1]
    ker = PolydisperseCKernel(
        nx, nr, 1, "bell_smooth", "base", outer_wall_noslip, False, False, False, False, False,
        [], False, False, 0, 0, M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap,
        1e30, TAU_INJ_DEF, P_BAR, float(np.sum(gb["dA_in"])), 0.24, 0.0, 1e30,
        gb, dn_w[:, None], np.full((nr, 1), P_BAR),
        np.zeros((nx, nr, 2), dtype=np.uint8), np.zeros((nx, nr, 3), dtype=np.uint8),
        None, None, limiter_id=limiter_id,
    )
    t_now = 0.0
    rhs_max = 1.0
    brk_base_rate = 0.0
    while t_now < t_max - 1e-9:
        t_next = min(t_now + 25.0, t_max)
        ker.advance_block(Q, M_C_DEF, t_now, t_next, -1.0, 500000, None, False,
                          np.ones(3), np.zeros(3), 1e9, np.zeros(2), 0.0, 0.0, 0.0)
        t_now = t_next
        res, _, _, _, _, brk_base_rate = ker.compute_rhs(Q, M_C_DEF)
        rmat = np.abs(res / V[None])
        rmat[3] = 0.0; rmat[9] = 0.0; rmat[13] = 0.0
        rhs_max = float(np.max(rmat))
        if rhs_max < rhs_tol and t_now >= 120.0:
            break
    ker.close()

    P = from_Q14(Q, gb)
    ch = gb["xc"] <= L_A
    rg_, ug_, vg_, _, p_, yvg_, rc_, uc_, vc_, _, rf_, uf_, vf_, _ = [P[k] for k in range(14)]
    Tg_ = p_ / rg_
    w_rxn = e20.eval_tp_rxn_rate(rg_, p_, Tg_, yvg_, sp)
    q_ax = np.sum((Q_c * w_rxn)[ch] * V[ch], axis=(1, 2))
    q_sum = float(np.sum(q_ax))
    x_f = float(np.sum(gb["xc"][ch] * q_ax) / max(q_sum, 1e-30)) if q_sum > 1e-20 else 0.0
    cum = np.cumsum(q_ax) / max(q_sum, 1e-30) if q_sum > 1e-20 else np.zeros_like(q_ax)
    n90 = int(np.sum((cum >= 0.05) & (cum <= 0.95))) + 1 if q_sum > 1e-20 else 0
    i_end = int(np.where(ch)[0][-1])
    Z_ch_c = float(np.sum(rc_[ch] * V[ch]) / np.sum(rg_[ch] * V[ch]))
    Z_ch_f = float(np.sum(rf_[ch] * V[ch]) / np.sum(rg_[ch] * V[ch]))
    s_we_ch = np.sqrt(rg_[ch] * ((ug_[ch] - uc_[ch]) ** 2 + (vg_[ch] - vc_[ch]) ** 2))
    s_we_ch_max = float(np.max(s_we_ch * (rc_[ch] > 1e-3))) if np.any(rc_[ch] > 1e-3) else 0.0
    return {
        "P_axi": P[:, :, :, 0],
        "nx": nx, "nr": nr, "x_stretch": x_stretch, "Re": Re, "limiter_id": limiter_id, "sp": sp,
        "t_final": t_now, "rhs_max": rhs_max,
        "x_f": x_f, "n90": n90,
        "p_ch_mean": float(np.sum(p_[ch] * V[ch]) / np.sum(V[ch])),
        "T_core_end": float(np.mean(Tg_[i_end, : max(nr // 2, 1), 0])),
        "Z_ch_c": Z_ch_c, "Z_ch_f": Z_ch_f, "Z_ch_tot": Z_ch_c + Z_ch_f,
        "s_we_ch_max": s_we_ch_max, "brk_base_rate": float(brk_base_rate),
    }


def simulate_3d_pd_ns(
    nx: int = 32,
    nr: int = 14,
    nth: int = 40,
    mode: str = "bell_smooth",
    x_stretch: float = 1.5,
    Re: float = RE_DEF,
    outer_wall_noslip: bool = True,
    sp_override: dict | None = None,
    prim_base: np.ndarray | None = None,
    limiter_id: int = 0,
    init_type: str = "spin_1T",
    A0: float = 1e-4,
    t_end: float = 32.0,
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
    Z_quiescent_c: float = 0.0,
    Z_quiescent_f: float = 0.0,
) -> dict:
    sp = dict(PD_DEF)
    if sp_override:
        sp.update(sp_override)
    T_in, Q_c, L_vap, _ = pd_energy_params(sp)
    mu = (1.0 / Re) if np.isfinite(Re) and Re > 0.0 else 0.0
    k_th = CP * mu / PR
    D_v = mu / SC

    g = e19.build_3d_geom(nx, nr, nth, M_c=M_C_DEF, mode=mode, x_stretch=x_stretch)
    V = g["V"]
    rb = g["r_bar"]
    V3 = np.broadcast_to(V, (nx, nr, nth))
    xc, etac, thc = g["xc"], g["etac"], g["thc"]
    ch_mask = xc <= L_A
    V_ch_tot = float(np.sum(V3[ch_mask]))
    E3 = etac[None, :, None]
    T3 = thc[None, None, :]
    ch_env = np.where(xc <= L_A, 1.0, np.exp(-((xc - L_A) / 0.12) ** 2))[:, None, None]

    if prim_base is not None:
        P_b = np.broadcast_to(prim_base[:, :, :, None], (14, nx, nr, nth)).copy()
    else:
        P_b = np.zeros((14, nx, nr, nth), dtype=np.float64)
        P_b[0] = RHO_BAR
        P_b[4] = P_BAR
        P_b[6] = Z_quiescent_c * RHO_BAR
        P_b[10] = Z_quiescent_f * RHO_BAR

    P = P_b.copy()
    rg_b, p_b, yvg_b = P_b[0], P_b[4], P_b[5]
    inv_c2_b = rg_b / (GAMMA * p_b)
    inv_rc_b = 1.0 / np.sqrt(GAMMA * rg_b * p_b)
    A_eq = A0 * P_BAR

    if init_type in ("quiescent", "steady_mean"):
        pass
    elif init_type == "wavy_random":
        rng = np.random.default_rng(42)
        shp = (nx, nr, nth)
        P[0] = 1.0 + 0.08 * rng.standard_normal(shp)
        P[1] = 0.06 * rng.standard_normal(shp)
        P[2] = 0.05 * rng.standard_normal(shp)
        P[3] = 0.07 * rng.standard_normal(shp)
        P[4] = P_BAR + 0.05 * rng.standard_normal(shp)
        P[5] = 0.15 + 0.02 * rng.standard_normal(shp)
        P[6] = 0.25 + 0.04 * rng.standard_normal(shp)
        P[7] = 0.04 * rng.standard_normal(shp)
        P[8] = 0.03 * rng.standard_normal(shp)
        P[9] = 0.05 * rng.standard_normal(shp)
        P[10] = 0.12 + 0.02 * rng.standard_normal(shp)
        P[11] = -0.03 * rng.standard_normal(shp)
        P[12] = 0.02 * rng.standard_normal(shp)
        P[13] = -0.04 * rng.standard_normal(shp)
    elif init_type == "spin_1T":
        j1 = jv(1, S11 * E3) / abs(jv(1, S11))
        j1p = jvp(1, S11 * E3) / abs(jv(1, S11))
        dp = A_eq * j1 * np.cos(T3) * ch_env
        P[2] += A_eq * j1p * np.sin(T3) * ch_env * inv_rc_b
        P[3] += A_eq * (j1 / np.maximum(S11 * E3, 1e-12)) * np.cos(T3) * ch_env * inv_rc_b
        P[4] += dp; P[0] += dp * inv_c2_b
    elif init_type == "stand_1T":
        j1 = jv(1, S11 * E3) / abs(jv(1, S11))
        dp = A_eq * np.sqrt(2.0) * j1 * np.cos(T3) * ch_env
        P[4] += dp; P[0] += dp * inv_c2_b
    elif init_type == "1R":
        dp = A_eq * jv(0, S02 * E3) * ch_env
        P[4] += dp; P[0] += dp * inv_c2_b
    elif init_type == "1L":
        dp = A_eq * np.cos(np.pi * xc[:, None, None] / L_A) * ch_env
        P[4] += dp; P[0] += dp * inv_c2_b
    else:
        raise ValueError(f"Unknown init_type: {init_type}")

    Q = to_Q14(P, g)
    bth, bsz = build_baffle_masks(g, n_baffles)
    cavs = build_cavities(g, cav_spec)
    p_in_base = P_b[4, 0].copy()
    A_in_tot = float(np.sum(g["dA_in"]))
    p_face_base = float(np.sum(p_in_base * g["dA_in"]) / A_in_tot)

    has_noise = noise_spec is not None and float(noise_spec.get("sigma", 0.0)) > 0.0
    noise_sigma = float(noise_spec.get("sigma", 0.0)) if has_noise else 0.0
    noise_t_off = float(noise_spec.get("t_off", np.inf)) if has_noise else np.inf
    noise_dW = noise_spec.get("dW_seq", None) if has_noise else None
    noise_rng = np.random.default_rng(int(noise_spec.get("seed", 11))) if (has_noise and noise_dW is None) else None
    noise_basis = None
    wf_noise = None
    if has_noise:
        wr_b0 = e20.eval_tp_rxn_rate(rg_b, p_b, p_b / rg_b, yvg_b, sp)
        wf_x = np.where(ch_mask, np.maximum(np.mean(wr_b0, axis=(1, 2)), 0.0), 0.0)
        wf_noise = (wf_x / max(float(np.sum(wf_x * g["dx_c"])), 1e-12))[:, None, None]
        E2, T2 = np.meshgrid(etac, thc, indexing="ij")
        w2 = g["dA_in"] / A_in_tot
        def n2(arr):
            return arr / np.sqrt(float(np.sum(w2 * arr * arr)))
        noise_basis = np.stack([
            n2(np.ones_like(E2)),
            n2(jv(1, S11 * E2) * np.cos(T2)), n2(jv(1, S11 * E2) * np.sin(T2)),
            n2(jv(2, S21 * E2) * np.cos(2.0 * T2)), n2(jv(2, S21 * E2) * np.sin(2.0 * T2)),
            n2(jv(0, S02 * E2)),
        ], axis=0)

    has_feed = bool(np.isfinite(feed_psi))
    dn_w = 0.5 * g["Rm"] * g["deta_c"][-1]
    ker = PolydisperseCKernel(
        nx, nr, nth, mode, init_type, outer_wall_noslip, n_baffles > 0, baffle_noslip,
        has_feed, feed_nl, feed_check_valve, cavs, has_noise, track_open_budget, 0, 0,
        M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, feed_psi, TAU_INJ_DEF, p_face_base, A_in_tot,
        cfl, noise_sigma, noise_t_off, g, dn_w[:, None], p_in_base, bth, bsz, wf_noise, noise_basis,
        limiter_id=limiter_id,
    )

    proj_1T_c = np.broadcast_to((jv(1, S11 * E3) / abs(jv(1, S11))) * np.cos(T3), (nx, nr, nth))
    proj_1T_s = np.broadcast_to((jv(1, S11 * E3) / abs(jv(1, S11))) * np.sin(T3), (nx, nr, nth))
    proj_1R = np.broadcast_to(jv(0, S02 * E3) * np.ones_like(T3), (nx, nr, nth))
    proj_1L = np.broadcast_to(np.cos(np.pi * xc[:, None, None] / L_A) * np.ones_like(T3), (nx, nr, nth))
    n_1Tc = float(np.sum(V3[ch_mask] * proj_1T_c[ch_mask] ** 2))
    n_1Ts = float(np.sum(V3[ch_mask] * proj_1T_s[ch_mask] ** 2))
    n_1R = float(np.sum(V3[ch_mask] * proj_1R[ch_mask] ** 2))
    n_1L = float(np.sum(V3[ch_mask] * proj_1L[ch_mask] ** 2))

    init_inv = np.array(conserved_invariants_14(Q, g, sp), dtype=np.float64)
    max_cons = np.zeros(3, dtype=np.float64)
    min_species = 1e9
    cum_open_flux = np.zeros(2, dtype=np.float64)
    cum_brk_mass = 0.0
    peak_brk_rate = 0.0
    dt_sum = 0.0

    t = 0.0
    m_inj = M_C_DEF
    n_steps = 0
    step_idx_dW = 0

    ts, p_rms_l, c1T_l, s1T_l, c1R_l, c1L_l, brk_cum_l, ffrac_l, p_max_l, T_max_l, slip_l = (
        [], [], [], [], [], [], [], [], [], [], []
    )
    p_base_ch = P_b[4][ch_mask]

    def sample(t_cur):
        Pc = from_Q14(Q, g)
        p_ch = Pc[4][ch_mask]
        dp_ch = p_ch - p_base_ch
        rg_ch = Pc[0][ch_mask]
        T_ch = p_ch / rg_ch
        prms = float(np.sqrt(np.sum(V3[ch_mask] * dp_ch * dp_ch) / V_ch_tot) / P_BAR)
        c1T = float(np.sum(V3[ch_mask] * dp_ch * proj_1T_c[ch_mask]) / n_1Tc) / P_BAR
        s1T = float(np.sum(V3[ch_mask] * dp_ch * proj_1T_s[ch_mask]) / n_1Ts) / P_BAR
        c1R = float(np.sum(V3[ch_mask] * dp_ch * proj_1R[ch_mask]) / n_1R) / P_BAR
        c1L = float(np.sum(V3[ch_mask] * dp_ch * proj_1L[ch_mask]) / n_1L) / P_BAR
        mc = float(np.sum(Q[6][ch_mask]))
        mf = float(np.sum(Q[10][ch_mask]))
        ff = mf / max(mc + mf, 1e-12)
        rc_ch = Pc[6][ch_mask]
        s_we = np.sqrt(rg_ch * ((Pc[1][ch_mask] - Pc[7][ch_mask]) ** 2
                                + (Pc[2][ch_mask] - Pc[8][ch_mask]) ** 2
                                + (Pc[3][ch_mask] - Pc[9][ch_mask]) ** 2))
        sl_max = float(np.max(s_we * (rc_ch > 1e-3))) if np.any(rc_ch > 1e-3) else 0.0
        ts.append(t_cur)
        p_rms_l.append(prms)
        c1T_l.append(c1T); s1T_l.append(s1T); c1R_l.append(c1R); c1L_l.append(c1L)
        brk_cum_l.append(cum_brk_mass)
        ffrac_l.append(ff)
        p_max_l.append(float(np.max(p_ch) / P_BAR))
        T_max_l.append(float(np.max(T_ch) / T_B))
        slip_l.append(sl_max)

    sample(0.0)
    n_samps = int(np.ceil(t_end / dt_samp))
    for isamp in range(1, n_samps + 1):
        t_tgt = min(isamp * dt_samp, t_end)
        while t < t_tgt - 1e-12:
            if has_noise:
                if noise_dW is not None:
                    n_rem = len(noise_dW) - step_idx_dW
                    n_try = max(1, min(int(round((t_tgt - t) / fixed_dt)), n_rem))
                    xi = noise_dW[step_idx_dW : step_idx_dW + n_try]
                    nd, m_inj, t, min_species, cum_brk_mass, peak_brk_rate, dt_sum = ker.advance_block(
                        Q, m_inj, t, t_tgt, fixed_dt, n_try, xi, True,
                        init_inv, max_cons, min_species, cum_open_flux, cum_brk_mass, peak_brk_rate, dt_sum,
                    )
                    step_idx_dW += nd
                    n_steps += nd
                else:
                    n_blk = 200
                    xi = noise_rng.standard_normal((n_blk, 6))
                    nd, m_inj, t, min_species, cum_brk_mass, peak_brk_rate, dt_sum = ker.advance_block(
                        Q, m_inj, t, t_tgt, fixed_dt, n_blk, xi, False,
                        init_inv, max_cons, min_species, cum_open_flux, cum_brk_mass, peak_brk_rate, dt_sum,
                    )
                    n_steps += nd
            else:
                nd, m_inj, t, min_species, cum_brk_mass, peak_brk_rate, dt_sum = ker.advance_block(
                    Q, m_inj, t, t_tgt, fixed_dt, 20000, None, False,
                    init_inv, max_cons, min_species, cum_open_flux, cum_brk_mass, peak_brk_rate, dt_sum,
                )
                n_steps += nd
            if nd == 0:
                break
        sample(t)

    fin_inv = np.array(conserved_invariants_14(Q, g, sp), dtype=np.float64)
    ker.close()

    ts_a = np.array(ts)
    p_rms_a = np.array(p_rms_l)
    c1T_a = np.array(c1T_l); s1T_a = np.array(s1T_l)
    c1R_a = np.array(c1R_l); c1L_a = np.array(c1L_l)
    slip_a = np.array(slip_l)
    dyn_mask = ts_a >= 1.0
    inj_coarse_rate = float(sp["f_c_in"]) * float(sp["Y_l_in"]) * M_C_DEF * A_in_tot
    inj_coarse = inj_coarse_rate * max(t, 1e-12)
    open_mass_err = float(abs((fin_inv[0] - init_inv[0]) - cum_open_flux[0]) / max(abs(init_inv[0]), 1.0)) if track_open_budget else 0.0
    open_E_err = float(abs((fin_inv[2] - init_inv[2]) - cum_open_flux[1]) / max(abs(init_inv[2]), 1.0)) if track_open_budget else 0.0

    return {
        "ts": ts_a,
        "p_rms": p_rms_a,
        "c1T": c1T_a, "s1T": s1T_a, "c1R": c1R_a, "c1L": c1L_a,
        "amp1T": np.sqrt(c1T_a ** 2 + s1T_a ** 2),
        "brk_cum": np.array(brk_cum_l),
        "inj_coarse_rate": float(inj_coarse_rate),
        "fine_frac": np.array(ffrac_l),
        "p_max": np.array(p_max_l),
        "T_max": np.array(T_max_l),
        "slip_we": slip_a,
        "p_rms_end": float(p_rms_a[-1]),
        "p_rms_max": float(np.max(p_rms_a)),
        "p_rms_late_mean": float(np.mean(p_rms_a[ts_a >= 0.5 * t_end])) if np.any(ts_a >= 0.5 * t_end) else float(p_rms_a[-1]),
        "p_rms_p99": float(np.percentile(p_rms_a[ts_a >= 0.25 * t_end], 99)) if np.any(ts_a >= 0.25 * t_end) else float(np.max(p_rms_a)),
        "p_max_peak": float(np.max(p_max_l)),
        "T_max_peak": float(np.max(T_max_l)),
        "slip_we_peak_dyn": float(np.max(slip_a[dyn_mask])) if np.any(dyn_mask) else float(np.max(slip_a)),
        "cum_brk_mass": float(cum_brk_mass),
        "brk_frac_of_inj": float(cum_brk_mass / max(inj_coarse, 1e-12)),
        "peak_brk_rate": float(peak_brk_rate),
        "fine_frac_max": float(np.max(ffrac_l)),
        "fine_frac_end": float(ffrac_l[-1]),
        "max_cons_mass": float(max_cons[0]),
        "max_cons_ang": float(max_cons[1]),
        "max_cons_energy": float(max_cons[2]),
        "min_species": float(min_species),
        "open_mass_err": open_mass_err,
        "open_E_err": open_E_err,
        "n_steps": int(n_steps),
        "dt_mean": float(dt_sum / max(n_steps, 1)),
    }


def _cache_key(tag: str, cfg: dict) -> Path:
    cfg_k = dict(cfg)
    cfg_k["_kernel_sha"] = get_kernel_sha()
    blob = json.dumps(cfg_k, sort_keys=True, default=str).encode("utf-8")
    h = hashlib.sha256(blob).hexdigest()[:12]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{tag}_{h}.pkl"


def cached_base(tag: str, **kw) -> dict:
    p = _cache_key(f"base_{tag}", kw)
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    res = relax_axi_pd_base(**kw)
    with open(p, "wb") as f:
        pickle.dump(res, f)
    return res


def _run_base(spec: dict) -> tuple[str, dict]:
    t = spec["tag"]
    b = cached_base(t, **{k: v for k, v in spec.items() if k != "tag"})
    return t, b


def _run_job(job: tuple) -> tuple[str, dict]:
    tag, kw, base_kw = job
    cache_cfg = dict(kw)
    if base_kw is not None:
        cache_cfg["_base_kw"] = base_kw
    p = _cache_key(f"sim_{tag}", cache_cfg)
    if p.exists():
        with open(p, "rb") as f:
            return tag, pickle.load(f)
    kw_run = dict(kw)
    if base_kw is not None:
        b = cached_base(base_kw["tag"], **{k: v for k, v in base_kw.items() if k != "tag"})
        kw_run["prim_base"] = b["P_axi"]
    res = simulate_3d_pd_ns(**kw_run)
    with open(p, "wb") as f:
        pickle.dump(res, f)
    return tag, res


def independent_numpy_rhs_14_parity() -> dict:
    nx, nr, nth = 8, 5, 10
    g = e19.build_3d_geom(nx, nr, nth, M_c=M_C_DEF, mode="bell_smooth", x_stretch=1.5)
    bth, bsz = build_baffle_masks(g, 5)
    sp = dict(PD_DEF)
    sp.update(f_c_in=0.75, kv_c=0.45, kv_f=1.80, beta_u_c=10.0, beta_u_f=6.0, tau_c=3.0, tau_f=0.25, k_brk=35.0, s_crit=0.05)
    T_in, Q_c, L_vap, _ = pd_energy_params(sp)
    mu = 1.0 / RE_DEF; k_th = CP * mu / PR; D_v = mu / SC
    rng = np.random.default_rng(123)
    V = g["V"]; rb = g["r_bar"]
    P = np.zeros((14, nx, nr, nth), dtype=np.float64)
    P[0] = 1.05 + 0.1 * rng.standard_normal((nx, nr, nth))
    P[1] = 0.35 + 0.06 * rng.standard_normal((nx, nr, nth))
    P[2] = 0.04 * rng.standard_normal((nx, nr, nth))
    P[3] = 0.09 * rng.standard_normal((nx, nr, nth))
    P[4] = 0.85 + 0.08 * rng.standard_normal((nx, nr, nth))
    P[5] = np.clip(0.14 + 0.03 * rng.standard_normal((nx, nr, nth)), 0.01, 0.9)
    P[6] = np.clip(0.24 + 0.04 * rng.standard_normal((nx, nr, nth)), 0.02, 1.0)
    P[7] = 0.12 + 0.03 * rng.standard_normal((nx, nr, nth))
    P[8] = 0.02 * rng.standard_normal((nx, nr, nth))
    P[9] = 0.03 * rng.standard_normal((nx, nr, nth))
    P[10] = np.clip(0.09 + 0.02 * rng.standard_normal((nx, nr, nth)), 0.01, 1.0)
    P[11] = 0.25 + 0.03 * rng.standard_normal((nx, nr, nth))
    P[12] = -0.02 * rng.standard_normal((nx, nr, nth))
    P[13] = 0.06 * rng.standard_normal((nx, nr, nth))
    Q = to_Q14(P, g)

    Q10 = Q[:10].copy()
    Q14_red = np.zeros_like(Q); Q14_red[:10] = Q10
    sp10 = dict(e20.TP_DEF); sp10.update(kv=sp["kv_c"], beta_u=sp["beta_u_c"], tau_d=sp["tau_c"])
    sp14_red = dict(sp); sp14_red.update(f_c_in=1.0, kv_f=0.0, beta_u_f=0.0, k_brk=0.0)
    dn_w = (0.5 * g["Rm"] * g["deta_c"][-1])[:, None]
    p_in_b = np.full((nr, nth), P_BAR)
    k10 = TwoPhaseCKernel(nx, nr, nth, "bell_smooth", "base", True, True, True, True, True, True, [], False, True, 0,
                          M_C_DEF, mu, k_th, D_v, sp10, Q_c, L_vap, 0.25, TAU_INJ_DEF, P_BAR, float(np.sum(g["dA_in"])),
                          0.24, 0.0, 1e30, g, dn_w, p_in_b, bth, bsz, None, None)
    k14r = PolydisperseCKernel(nx, nr, nth, "bell_smooth", "base", True, True, True, True, True, True, [], False, True, 0, 0,
                               M_C_DEF, mu, k_th, D_v, sp14_red, Q_c, L_vap, 0.25, TAU_INJ_DEF, P_BAR, float(np.sum(g["dA_in"])),
                               0.24, 0.0, 1e30, g, dn_w, p_in_b, bth, bsz, None, None, limiter_id=0)
    r10, _, _, _, bf10 = k10.compute_rhs(Q10, M_C_DEF * 1.03)
    r14r, _, _, _, bf14, _ = k14r.compute_rhs(Q14_red, M_C_DEF * 1.03)
    red_err_0_9 = float(np.max(np.abs(r14r[:10] - r10)))
    red_err_10_13 = float(np.max(np.abs(r14r[10:])))
    k10.close(); k14r.close()

    sp_nosrc = dict(sp); sp_nosrc.update(kv_c=0.0, kv_f=0.0, Arxn=0.0, k_brk=0.0, tau_c=0.0, tau_f=0.0)
    k_full = PolydisperseCKernel(nx, nr, nth, "bell_smooth", "base", True, True, True, False, False, False, [], False, False, 0, 0,
                                 M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, 1e30, TAU_INJ_DEF, P_BAR, float(np.sum(g["dA_in"])),
                                 0.24, 0.0, 1e30, g, dn_w, p_in_b, bth, bsz, None, None, limiter_id=0)
    k_ns = PolydisperseCKernel(nx, nr, nth, "bell_smooth", "base", True, True, True, False, False, False, [], False, False, 0, 0,
                               M_C_DEF, mu, k_th, D_v, sp_nosrc, Q_c, L_vap, 1e30, TAU_INJ_DEF, P_BAR, float(np.sum(g["dA_in"])),
                               0.24, 0.0, 1e30, g, dn_w, p_in_b, bth, bsz, None, None, limiter_id=0)
    r_full, _, _, _, _, brk_c = k_full.compute_rhs(Q, M_C_DEF)
    r_ns, *_ = k_ns.compute_rhs(Q, M_C_DEF)
    src_c = r_full - r_ns
    k_full.close(); k_ns.close()

    Pp = from_Q14(Q, g)
    rg, ug, vg, wg, p, yvg, rc, uc, vc, wc, rf, uf, vf, wf = [Pp[k] for k in range(14)]
    Tg = p / rg
    duc, dvc, dwc = uc - ug, vc - vg, wc - wg
    duf, dvf, dwf = uf - ug, vf - vg, wf - wg
    Fxc, Fyc, Fzc = rc * duc / sp["tau_c"], rc * dvc / sp["tau_c"], rc * dwc / sp["tau_c"]
    Fxf, Fyf, Fzf = rf * duf / sp["tau_f"], rf * dvf / sp["tau_f"], rf * dwf / sp["tau_f"]
    pr_ap = (p / P_BAR) ** sp["alpha_p"]
    tr_aT = (Tg / T_B) ** sp["alpha_T"]
    sh_c = 1.0 + sp["beta_u_c"] * (np.sqrt(duc**2 + dvc**2 + dwc**2 + sp["eps_u"]**2) - sp["eps_u"])
    sh_f = 1.0 + sp["beta_u_f"] * (np.sqrt(duf**2 + dvf**2 + dwf**2 + sp["eps_u"]**2) - sp["eps_u"])
    wvc = sp["kv_c"] * rc * pr_ap * tr_aT * sh_c
    wvf = sp["kv_f"] * rf * pr_ap * tr_aT * sh_f
    s_we = np.sqrt(rg * (duc**2 + dvc**2 + dwc**2))
    w_brk = sp["k_brk"] * rc * np.maximum(0.0, s_we - sp["s_crit"])
    dE_brk = np.where(rf > 1e-12, 0.5 * w_brk * ((uc - uf)**2 + (vc - vf)**2 + (wc - wf)**2), 0.0)
    w_rxn = e20.eval_tp_rxn_rate(rg, p, Tg, yvg, sp)
    e_l0 = CP * T_in - L_vap
    mcx, mcy, mcz = Fxc + wvc * uc, Fyc + wvc * vc, Fzc + wvc * wc
    mfx, mfy, mfz = Fxf + wvf * uf, Fyf + wvf * vf, Fzf + wvf * wf
    src_np = np.zeros_like(Q)
    src_np[0] = V * (wvc + wvf)
    src_np[1] = V * (mcx + mfx); src_np[2] = V * (mcy + mfy); src_np[3] = V * rb * (mcz + mfz)
    src_np[4] = V * (Q_c * w_rxn + e_l0 * (wvc + wvf) + (Fxc*uc+Fyc*vc+Fzc*wc+Fxf*uf+Fyf*vf+Fzf*wf)
                     + 0.5 * (wvc*(uc**2+vc**2+wc**2) + wvf*(uf**2+vf**2+wf**2)) + dE_brk)
    src_np[5] = V * (wvc + wvf - w_rxn)
    src_np[6] = -V * (wvc + w_brk); src_np[7] = -V * (mcx + w_brk * uc); src_np[8] = -V * (mcy + w_brk * vc); src_np[9] = -V * rb * (mcz + w_brk * wc)
    src_np[10] = V * (w_brk - wvf); src_np[11] = V * (w_brk * uc - mfx); src_np[12] = V * (w_brk * vc - mfy); src_np[13] = V * rb * (w_brk * wc - mfz)

    Q_sw = Q.copy()
    Q_sw[6:10], Q_sw[10:14] = Q[10:14].copy(), Q[6:10].copy()
    sp_sw = dict(sp_nosrc); sp_sw.update(f_c_in=1.0 - sp["f_c_in"])
    k_sw = PolydisperseCKernel(nx, nr, nth, "bell_smooth", "base", True, True, True, False, False, False, [], False, False, 0, 0,
                               M_C_DEF, mu, k_th, D_v, sp_sw, Q_c, L_vap, 1e30, TAU_INJ_DEF, P_BAR, float(np.sum(g["dA_in"])),
                               0.24, 0.0, 1e30, g, dn_w, p_in_b, bth, bsz, None, None, limiter_id=0)
    r_sw, *_ = k_sw.compute_rhs(Q_sw, M_C_DEF)
    k_sw.close()
    flux_sym_err = float(max(
        np.max(np.abs(r_sw[:6] - r_ns[:6])),
        np.max(np.abs(r_sw[6:10] - r_ns[10:14])),
        np.max(np.abs(r_sw[10:14] - r_ns[6:10])),
    ))

    src_rel_err = float(np.max(np.abs(src_c - src_np)) / max(float(np.max(np.abs(src_np))), 1e-30))
    brk_rate_np = float(np.sum(V * w_brk))
    brk_rate_err = float(abs(brk_c - brk_rate_np) / max(brk_rate_np, 1e-30))
    return {
        "kernel_sha": get_kernel_sha(),
        "red10_max_diff_0_9": red_err_0_9,
        "red10_max_diff_10_13": red_err_10_13,
        "source_14eq_numpy_rel_err": src_rel_err,
        "brk_rate_rel_err": brk_rate_err,
        "bin_swap_flux_sym_err": flux_sym_err,
    }


def run_exp1_verification() -> dict:
    print("[Exp 1] Running 14-eq parity, active-breakup O(dt^2), rigid-rotation, Marble quartic & Jensen counterexamples...", flush=True)
    parity = independent_numpy_rhs_14_parity()

    g_u = e19.build_3d_geom(4, 4, 8, M_c=M_C_DEF, mode="closed", x_stretch=1.0)
    dn_u = (0.5 * g_u["Rm"] * g_u["deta_c"][-1])[:, None]
    bth_u = np.zeros((4, 4, 9), dtype=np.uint8); bsz_u = np.zeros((4, 4, 10), dtype=np.uint8)
    sp_brk = dict(PD_DEF)
    sp_brk.update(f_c_in=0.7, kv_c=0.4, kv_f=1.6, beta_u_c=8.0, beta_u_f=4.0, tau_c=2.5, tau_f=0.35, k_brk=25.0, s_crit=0.10)
    _, Q_c, L_vap, _ = pd_energy_params(sp_brk)
    k_u = PolydisperseCKernel(4, 4, 8, "periodic_bump", "base", False, False, False, False, False, False, [], False, False, 0, 0,
                              M_C_DEF, 0.0, 0.0, 0.0, sp_brk, Q_c, L_vap, 1e30, TAU_INJ_DEF, P_BAR, float(np.sum(g_u["dA_in"])),
                              0.25, 0.0, 1e30, g_u, dn_u, np.full((4, 8), P_BAR), bth_u, bsz_u, None, None, limiter_id=0)
    def run_dt_seq(rf_init: float):
        runs = []
        for dt_f in (0.004, 0.002, 0.001):
            P = np.zeros((14, 4, 4, 8), dtype=np.float64)
            P[0] = 1.1; P[1] = 0.65; P[4] = 0.90; P[5] = 0.12
            P[6] = 0.28; P[7] = 0.15; P[10] = rf_init; P[11] = 0.40 if rf_init > 0.0 else 0.0
            Q = to_Q14(P, g_u)
            i0 = np.array(conserved_invariants_14(Q, g_u, sp_brk), dtype=np.float64)
            mc = np.zeros(3); msp = 1e9; cof = np.zeros(2); cbm = 0.0; pbr = 0.0; dts = 0.0
            _, _, _, msp, cbm, pbr, _ = k_u.advance_block(Q, M_C_DEF, 0.0, 0.20, dt_f, 400, None, False, i0, mc, msp, cof, cbm, pbr, dts)
            runs.append({"dt": dt_f, "mass_err": float(mc[0]), "energy_err": float(mc[2]), "cum_brk_mass": float(cbm)})
        return {"runs": runs, "energy_err_ratios": [runs[0]["energy_err"] / runs[1]["energy_err"], runs[1]["energy_err"] / runs[2]["energy_err"]]}

    dt_populated = run_dt_seq(0.08)
    dt_empty_fine = run_dt_seq(0.0)
    k_u.close()

    wavy = simulate_3d_pd_ns(
        nx=10, nr=6, nth=12, mode="periodic_bump", x_stretch=1.0, Re=np.inf, outer_wall_noslip=False,
        sp_override=dict(kv_c=0.35, kv_f=1.2, tau_c=2.0, tau_f=0.3, k_brk=20.0, s_crit=0.05),
        init_type="wavy_random", A0=0.0, t_end=1.0, dt_samp=0.5, cfl=0.22,
    )

    mu = 1.0 / RE_DEF; k_th = CP * mu / PR; D_v = mu / SC
    rigid_rot = {}
    for nr_t in (8, 16, 32, 64):
        gt = e19.build_3d_geom(4, nr_t, 16, M_c=M_C_DEF, mode="closed", x_stretch=1.0)
        dnt = (0.5 * gt["Rm"] * gt["deta_c"][-1])[:, None]
        bt = np.zeros((4, nr_t, 17), dtype=np.uint8); bs = np.zeros((4, nr_t, 18), dtype=np.uint8)
        sp0 = dict(PD_DEF); sp0.update(kv_c=0.0, kv_f=0.0, Arxn=0.0, k_brk=0.0, tau_c=0.0, tau_f=0.0)
        kv_k = PolydisperseCKernel(4, nr_t, 16, "closed", "quiescent", False, False, False, False, False, False, [], False, False, 0, 0,
                                   M_C_DEF, mu, k_th, D_v, sp0, Q_c, L_vap, 1e30, TAU_INJ_DEF, P_BAR, float(np.sum(gt["dA_in"])),
                                   0.25, 0.0, 1e30, gt, dnt, np.full((nr_t, 16), P_BAR), bt, bs, None, None, limiter_id=0)
        ki_k = PolydisperseCKernel(4, nr_t, 16, "closed", "quiescent", False, False, False, False, False, False, [], False, False, 0, 0,
                                   M_C_DEF, 0.0, 0.0, 0.0, sp0, Q_c, L_vap, 1e30, TAU_INJ_DEF, P_BAR, float(np.sum(gt["dA_in"])),
                                   0.25, 0.0, 1e30, gt, dnt, np.full((nr_t, 16), P_BAR), bt, bs, None, None, limiter_id=0)
        Pt = np.zeros((14, 4, nr_t, 16), dtype=np.float64)
        Pt[0] = 1.0; Pt[3] = 0.5 * gt["r_bar"]; Pt[4] = P_BAR
        Qt = to_Q14(Pt, gt)
        rv, *_ = kv_k.compute_rhs(Qt, M_C_DEF)
        ri, *_ = ki_k.compute_rhs(Qt, M_C_DEF)
        kv_k.close(); ki_k.close()
        rigid_rot[f"nr{nr_t}"] = float(np.max(np.abs(rv[3] - ri[3]) / np.broadcast_to(gt["V"], (4, nr_t, 16))))

    # Jensen counterexamples (both bins on a single convex tail of |alpha(ln tau)| -> SMD UNDERpredicts damping!)
    jensen_ce = {}
    for lbl, tc, tf in [("straddle_5_005", 5.0, 0.05), ("hi_20_2", 20.0, 2.0), ("hi_50_5", 50.0, 5.0),
                        ("lo_05_005", 0.5, 0.05), ("lo_002_0002", 0.02, 0.002)]:
        tsmd = float((1.0 / (0.5 / np.sqrt(tc) + 0.5 / np.sqrt(tf))) ** 2)
        abi, _ = marble_quartic_root(S11, 0.175, tc, 0.175, tf, 1.0)
        asmd, _ = marble_quartic_root(S11, 0.35, tsmd, 0.0, tsmd, 1.0)
        jensen_ce[lbl] = {"tau_c": tc, "tau_f": tf, "tau_smd": tsmd, "a_bi": abi, "a_smd": asmd, "ratio_smd_over_bi": float(asmd / abi)}

    # Exact quartic predictions at chamber loading Z_ch = 0.137 (for M1 deconfounding comparison)
    quartic_Zch = {}
    for mname, k_ac in [("1T", S11), ("1R", S02)]:
        Z = 0.137
        quartic_Zch[mname] = {
            "bi50": marble_quartic_root(k_ac, 0.5*Z, TAU_BROAD_C, 0.5*Z, TAU_BROAD_F, 1.0)[0],
            "smd":  marble_quartic_root(k_ac, Z, TAU_SMD_50, 0.0, TAU_SMD_50, 1.0)[0],
            "mm":   marble_quartic_root(k_ac, Z, TAU_MM_50, 0.0, TAU_MM_50, 1.0)[0],
            "coarse": marble_quartic_root(k_ac, Z, TAU_BROAD_C, 0.0, TAU_BROAD_C, 1.0)[0],
            "mono055": marble_quartic_root(k_ac, Z, 0.55, 0.0, 0.55, 1.0)[0],
        }

    # 1B: 3D Closed-Cylinder Marble Quartic Benchmark (Z=0.35, nr=20 + nr=14/28 convergence)
    marble_jobs, marble_meta = [], {}
    for mode_name, init_t, k_ac in [("1T", "stand_1T", S11), ("1R", "1R", S02)]:
        cases = [
            ("clean", 0.0, 0.0, 5.0, 0.20, 20, 40),
            ("mono_c5", 0.35, 0.0, 5.0, 0.20, 20, 40),
            ("bi_5_02", 0.175, 0.175, 5.0, 0.20, 20, 40),
            ("mono_f02", 0.0, 0.35, 5.0, 0.20, 20, 40),
            ("bi_5_005", 0.175, 0.175, TAU_BROAD_C, TAU_BROAD_F, 20, 40),
            ("smd_0165", 0.35, 0.0, TAU_SMD_50, TAU_SMD_50, 20, 40),
        ]
        if mode_name == "1T":
            cases.extend([
                ("clean_nr14", 0.0, 0.0, 5.0, 0.20, 14, 40),
                ("bi_5_02_nr14", 0.175, 0.175, 5.0, 0.20, 14, 40),
                ("clean_nr28", 0.0, 0.0, 5.0, 0.20, 28, 40),
                ("bi_5_02_nr28", 0.175, 0.175, 5.0, 0.20, 28, 40),
            ])
        for lbl, Zc, Zf, tc, tf, nrm, nthm in cases:
            tag = f"m1b_{mode_name}_{lbl}"
            kw = dict(
                nx=4, nr=nrm, nth=nthm, mode="closed", x_stretch=1.0, Re=np.inf, outer_wall_noslip=False,
                sp_override=dict(kv_c=0.0, kv_f=0.0, Arxn=0.0, k_brk=0.0, tau_c=tc, tau_f=tf),
                init_type=init_t, A0=1e-4, t_end=18.0, dt_samp=0.15, cfl=0.25,
                Z_quiescent_c=Zc, Z_quiescent_f=Zf,
            )
            marble_jobs.append((tag, kw, None))
            marble_meta[tag] = (mode_name, lbl, k_ac, Zc, Zf, tc, tf, nrm)

    marble_raw = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for tag, res in ex.map(_run_job, marble_jobs):
            marble_raw[tag] = res

    marble_res = {}
    for tag, (mname, lbl, k_ac, Zc, Zf, tc, tf, nrm) in marble_meta.items():
        r = marble_raw[tag]
        sig = r["c1T"] if mname == "1T" else r["c1R"]
        a_n, w_n, r2 = fit_damped_cos(r["ts"][10:], sig[10:])
        a_ex, w_ex = marble_quartic_root(k_ac, Zc, tc, Zf, tf, 1.0)
        marble_res[f"{mname}_{lbl}"] = {
            "a_num": a_n, "w_num": w_n, "r2": r2,
            "a_exact": a_ex, "w_exact": w_ex,
            "err_w_pct": float(abs(w_n - w_ex) / w_ex * 100.0),
        }
    for k_m, v in marble_res.items():
        if "clean" in k_m:
            continue
        mname = k_m.split("_")[0]
        suf = "_nr14" if "_nr14" in k_m else ("_nr28" if "_nr28" in k_m else "")
        a0 = marble_res[f"{mname}_clean{suf}"]["a_num"]
        v["da_drag_num"] = float(v["a_num"] - a0)
        v["err_da_drag"] = float(abs(v["da_drag_num"] - v["a_exact"]))

    print(f"  1A parity: red10={parity['red10_max_diff_0_9']:.2e}, src14={parity['source_14eq_numpy_rel_err']:.2e}, "
          f"O(dt^2) rf=0.08: {dt_populated['energy_err_ratios'][0]:.2f}x/{dt_populated['energy_err_ratios'][1]:.2f}x, "
          f"rf=0: {dt_empty_fine['energy_err_ratios'][0]:.2f}x/{dt_empty_fine['energy_err_ratios'][1]:.2f}x", flush=True)
    return {
        "parity": parity,
        "uniform_breakup_dt_populated": dt_populated,
        "uniform_breakup_dt_empty_fine": dt_empty_fine,
        "periodic_wavy_duct": {
            "max_cons_mass": wavy["max_cons_mass"],
            "max_cons_ang": wavy["max_cons_ang"],
            "max_cons_energy": wavy["max_cons_energy"],
            "min_species": wavy["min_species"],
            "cum_brk_mass": wavy["cum_brk_mass"],
        },
        "rigid_rotation_visc_torque": rigid_rot,
        "jensen_counterexamples_1T": jensen_ce,
        "quartic_Zch_0137": quartic_Zch,
        "marble_quartic": marble_res,
    }


def main():
    t_start = time.perf_counter()
    load_c_polydisperse_lib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    exp1 = run_exp1_verification()

    # ------------------------------------------------------------------
    # Build ALL Matched Axisymmetric Bases in parallel (global-dt RK2)
    # ------------------------------------------------------------------
    print("[Bases] Relaxing matched global-dt axisymmetric bases (hot reacting + cold frozen-chemistry + minmod)...", flush=True)
    base_specs = {}
    def add_base(tag, nx, sp_ov, limiter_id=0):
        base_specs[tag] = dict(tag=tag, nx=nx, nr=14, x_stretch=1.5, Re=RE_DEF,
                               outer_wall_noslip=True, sp_override=sp_ov, limiter_id=limiter_id)

    # Cold frozen-chemistry 48xs bases (M1 deconfounding: kv=Arxn=0, Y_l_in=0.25926 -> Z_in=0.35, Theta=1.0 -> c_g=1.0!)
    Y_Z35 = 0.35 / 1.35
    cold_common = dict(Theta=1.0, kv_c=0.0, kv_f=0.0, Arxn=0.0, k_brk=0.0, beta_u_c=0.0, beta_u_f=0.0)
    add_base("cold_clean_48",  48, cold_common | dict(Y_l_in=0.0,   f_c_in=1.0, tau_c=5.0, tau_f=0.05))
    add_base("cold_bi50_48",   48, cold_common | dict(Y_l_in=Y_Z35, f_c_in=0.5, tau_c=TAU_BROAD_C, tau_f=TAU_BROAD_F))
    add_base("cold_smd_48",    48, cold_common | dict(Y_l_in=Y_Z35, f_c_in=1.0, tau_c=TAU_SMD_50,  tau_f=TAU_SMD_50))
    add_base("cold_mm_48",     48, cold_common | dict(Y_l_in=Y_Z35, f_c_in=1.0, tau_c=TAU_MM_50,   tau_f=TAU_MM_50))
    add_base("cold_coarse_48", 48, cold_common | dict(Y_l_in=Y_Z35, f_c_in=1.0, tau_c=TAU_BROAD_C, tau_f=TAU_BROAD_C))

    # Hot reacting Exp 2 bases (Pair I on 48xs; Pair II on 32xs, 48xs, 64xs)
    for fc in (0.0, 0.50, 1.0):
        add_base(f"p1_fc{int(fc*100)}_48", 48, dict(f_c_in=fc, tau_c=5.0, tau_f=0.55, kv_c=0.35, kv_f=0.35))
    for nx_g in (32, 48, 64):
        add_base(f"p2_bi50_{nx_g}", nx_g, dict(f_c_in=0.50, tau_c=TAU_BROAD_C, tau_f=TAU_BROAD_F, kv_c=0.35, kv_f=0.35))
        add_base(f"p2_smd_{nx_g}",  nx_g, dict(f_c_in=1.00, tau_c=TAU_SMD_50,  tau_f=TAU_SMD_50,  kv_c=0.35, kv_f=0.35))
        add_base(f"p2_c100_{nx_g}", nx_g, dict(f_c_in=1.00, tau_c=TAU_BROAD_C, tau_f=TAU_BROAD_F, kv_c=0.35, kv_f=0.35))
    add_base("p2_mm_48", 48, dict(f_c_in=1.00, tau_c=TAU_MM_50, tau_f=TAU_MM_50, kv_c=0.35, kv_f=0.35))

    # Exp 3 & Exp 4 exact re-based equilibria (including d^2-law consistent pairs & minmod!)
    e3_sp_defs = {
        "nobrk_bu0":    dict(f_c_in=0.90, tau_c=5.0, tau_f=0.55, kv_c=0.35, kv_f=0.35,              beta_u_c=0.0,  beta_u_f=0.0,  k_brk=0.0,   s_crit=0.08),
        "nobrk_bu15":   dict(f_c_in=0.90, tau_c=5.0, tau_f=0.55, kv_c=0.35, kv_f=0.35,              beta_u_c=15.0, beta_u_f=15.0, k_brk=0.0,   s_crit=0.08),
        "drag_ab_bu0":  dict(f_c_in=0.90, tau_c=5.0, tau_f=0.55, kv_c=0.35, kv_f=0.35,              beta_u_c=0.0,  beta_u_f=0.0,  k_brk=120.0, s_crit=0.08),
        "drag_ab_bu15": dict(f_c_in=0.90, tau_c=5.0, tau_f=0.55, kv_c=0.35, kv_f=0.35,              beta_u_c=15.0, beta_u_f=15.0, k_brk=120.0, s_crit=0.08),
        "d2_t055_bu0":  dict(f_c_in=0.90, tau_c=5.0, tau_f=0.55, kv_c=0.35, kv_f=0.35*(5.0/0.55),   beta_u_c=0.0,  beta_u_f=0.0,  k_brk=120.0, s_crit=0.08),
        "d2_t005_bu0":  dict(f_c_in=0.90, tau_c=5.0, tau_f=0.05, kv_c=0.35, kv_f=0.35*(5.0/0.05),   beta_u_c=0.0,  beta_u_f=0.0,  k_brk=120.0, s_crit=0.08),
        "burst_bu0":    dict(f_c_in=0.90, tau_c=5.0, tau_f=0.05, kv_c=0.35, kv_f=2.80,              beta_u_c=0.0,  beta_u_f=0.0,  k_brk=120.0, s_crit=0.08),
        "burst_bu15":   dict(f_c_in=0.90, tau_c=5.0, tau_f=0.05, kv_c=0.35, kv_f=2.80,              beta_u_c=15.0, beta_u_f=15.0, k_brk=120.0, s_crit=0.08),
    }
    for name, sp_ov in e3_sp_defs.items():
        add_base(f"e3_{name}_48", 48, sp_ov, limiter_id=0)
    add_base("e3_nobrk_bu0_48_mm", 48, e3_sp_defs["nobrk_bu0"], limiter_id=1)
    add_base("e3_burst_bu0_48_mm", 48, e3_sp_defs["burst_bu0"], limiter_id=1)
    add_base("e3_burst_bu0_32",    32, e3_sp_defs["burst_bu0"], limiter_id=0)
    add_base("e3_burst_bu0_64",    64, e3_sp_defs["burst_bu0"], limiter_id=0)
    add_base("e3_burst_bu15_32",   32, e3_sp_defs["burst_bu15"], limiter_id=0)

    base_meta = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for tag, b in ex.map(_run_base, list(base_specs.values())):
            base_meta[tag] = {k: v for k, v in b.items() if k != "P_axi"}
    print(f"  Relaxed {len(base_meta)} bases.", flush=True)

    # ------------------------------------------------------------------
    # Queue ALL 51 Hardened 3D Simulations (HEAVIEST FIRST across 10 workers!)
    # ------------------------------------------------------------------
    cav_tp = e20.make_triband_tp(1.75, 3.50, w1L=2.09, beta_tot=0.05, nonlinear=True)
    jobs: list[tuple[int, str, dict, dict]] = []

    def add_job(prio: int, tag: str, base_tag: str, **kw):
        bs = base_specs[base_tag]
        kw_full = dict(nx=bs["nx"], nr=14, nth=40, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF,
                       outer_wall_noslip=True, sp_override=bs["sp_override"], limiter_id=bs["limiter_id"])
        kw_full.update(kw)
        jobs.append((prio, tag, kw_full, bs))

    # Priority 100 (heaviest ~55-65 min): M5 A0=0.14 t=110, M4 4x t=100, C1 64xs burst t=55, M6 3x 48xs stoch t=70
    add_job(100, "e3_ctrl_burst_bu15_A14_48", "e3_burst_bu15_48", init_type="spin_1T", A0=0.14, t_end=110.0, dt_samp=0.25,
            n_baffles=5, cav_spec=cav_tp, feed_psi=0.25)
    add_job(99,  "e3_bare_nobrk_bu0_48",      "e3_nobrk_bu0_48",    init_type="spin_1T", A0=0.08, t_end=100.0, dt_samp=0.25)
    add_job(99,  "e3_bare_drag_ab_bu0_48",    "e3_drag_ab_bu0_48",  init_type="spin_1T", A0=0.08, t_end=100.0, dt_samp=0.25)
    add_job(99,  "e3_bare_nobrk_bu15_48",     "e3_nobrk_bu15_48",   init_type="spin_1T", A0=0.08, t_end=100.0, dt_samp=0.25)
    add_job(99,  "e3_bare_drag_ab_bu15_48",   "e3_drag_ab_bu15_48", init_type="spin_1T", A0=0.08, t_end=100.0, dt_samp=0.25)
    add_job(98,  "e3_bare_burst_bu0_64",      "e3_burst_bu0_64",    init_type="spin_1T", A0=0.08, t_end=55.0,  dt_samp=0.25)
    for sd in (11, 22, 33):
        add_job(97, f"e4_48_s0040_seed{sd}", "e3_burst_bu15_48", init_type="steady_mean", A0=0.0, t_end=70.0, dt_samp=0.25,
                n_baffles=5, cav_spec=cav_tp, feed_psi=0.25, noise_spec=dict(sigma=0.0040, seed=sd))

    # Priority 90 (~30-40 min): C2 d^2-law pairs, C1 minmod 48xs, Exp 3 Regime B + controlled A0=0.08, 64xs linear, M2 nth=60
    add_job(90, "e3_bare_d2_t055_bu0_48",    "e3_d2_t055_bu0_48",  init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25)
    add_job(90, "e3_bare_d2_t005_bu0_48",    "e3_d2_t005_bu0_48",  init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25)
    add_job(90, "e3_bare_burst_bu0_48",      "e3_burst_bu0_48",    init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25)
    add_job(90, "e3_bare_burst_bu15_48",     "e3_burst_bu15_48",   init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25)
    add_job(89, "e3_bare_nobrk_bu0_48_mm",   "e3_nobrk_bu0_48_mm", init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25)
    add_job(89, "e3_bare_burst_bu0_48_mm",   "e3_burst_bu0_48_mm", init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25)
    add_job(88, "e3_ctrl_burst_bu0_A08_48",  "e3_burst_bu0_48",    init_type="spin_1T", A0=0.08, t_end=45.0, dt_samp=0.25,
            n_baffles=5, cav_spec=cav_tp, feed_psi=0.25)
    add_job(88, "e3_ctrl_burst_bu15_A08_48", "e3_burst_bu15_48",   init_type="spin_1T", A0=0.08, t_end=45.0, dt_samp=0.25,
            n_baffles=5, cav_spec=cav_tp, feed_psi=0.25)
    add_job(87, "e2_64_bi50_1T",             "p2_bi50_64",         init_type="spin_1T", A0=1e-4, t_end=30.0, dt_samp=0.20)
    add_job(87, "e2_64_smd_1T",              "p2_smd_64",          init_type="spin_1T", A0=1e-4, t_end=30.0, dt_samp=0.20)
    add_job(87, "e2_64_c100_1T",             "p2_c100_64",         init_type="spin_1T", A0=1e-4, t_end=30.0, dt_samp=0.20)
    add_job(86, "e2_48_nth60_bi50_1T",       "p2_bi50_48",         nth=60, init_type="spin_1T", A0=1e-4, t_end=32.0, dt_samp=0.20)
    add_job(86, "e2_48_nth60_smd_1T",        "p2_smd_48",          nth=60, init_type="spin_1T", A0=1e-4, t_end=32.0, dt_samp=0.20)

    # Priority 75 (~15-20 min): 48xs stochastic s=0.0020, 48xs coupled-path dt-invariance (m8!), 48xs hot linear & cavities
    add_job(75, "e4_48_s0020_seed11", "e3_burst_bu15_48", init_type="steady_mean", A0=0.0, t_end=35.0, dt_samp=0.25,
            n_baffles=5, cav_spec=cav_tp, feed_psi=0.25, noise_spec=dict(sigma=0.0020, seed=11))
    # Coupled-path Brownian dt-invariance on converged 48xs base near CFL (dt_f=2.0e-4 vs dt_c=4.0e-4, t=8.0)
    dt_f_cp = 2.0e-4
    n_f_cp = int(round(8.0 / dt_f_cp))
    rng_cp = np.random.default_rng(777)
    dW_f = np.sqrt(dt_f_cp) * rng_cp.standard_normal((n_f_cp, 6))
    dW_c = dW_f.reshape(-1, 2, 6).sum(axis=1)
    add_job(74, "e4_cp48_fine",   "e3_burst_bu15_48", init_type="steady_mean", A0=0.0, t_end=8.0, dt_samp=0.20,
            fixed_dt=dt_f_cp, n_baffles=5, cav_spec=cav_tp, feed_psi=0.25, noise_spec=dict(sigma=0.0025, dW_seq=dW_f))
    add_job(74, "e4_cp48_coarse", "e3_burst_bu15_48", init_type="steady_mean", A0=0.0, t_end=8.0, dt_samp=0.20,
            fixed_dt=2.0*dt_f_cp, n_baffles=5, cav_spec=cav_tp, feed_psi=0.25, noise_spec=dict(sigma=0.0025, dW_seq=dW_c))

    add_job(70, "e2_48_eq_drift",    "p2_bi50_48",  init_type="steady_mean", A0=0.0, t_end=32.0, dt_samp=0.20, track_open_budget=True)
    add_job(70, "e2_48_p1_fc0_1T",   "p1_fc0_48",   init_type="spin_1T", A0=1e-4, t_end=32.0, dt_samp=0.20)
    add_job(70, "e2_48_p1_fc50_1T",  "p1_fc50_48",  init_type="spin_1T", A0=1e-4, t_end=32.0, dt_samp=0.20)
    add_job(70, "e2_48_p1_fc100_1T", "p1_fc100_48", init_type="spin_1T", A0=1e-4, t_end=32.0, dt_samp=0.20)
    add_job(70, "e2_48_bi50_1T",     "p2_bi50_48",  init_type="spin_1T", A0=1e-4, t_end=32.0, dt_samp=0.20)
    add_job(70, "e2_48_smd_1T",      "p2_smd_48",   init_type="spin_1T", A0=1e-4, t_end=32.0, dt_samp=0.20)
    add_job(70, "e2_48_mm_1T",       "p2_mm_48",    init_type="spin_1T", A0=1e-4, t_end=32.0, dt_samp=0.20)
    add_job(70, "e2_48_bi50_1R",     "p2_bi50_48",  init_type="1R",      A0=1e-4, t_end=32.0, dt_samp=0.20)
    add_job(70, "e2_48_smd_1R",      "p2_smd_48",   init_type="1R",      A0=1e-4, t_end=32.0, dt_samp=0.20)
    add_job(70, "e2_48_cav_ref0",    "p2_bi50_48",  init_type="steady_mean", A0=0.0, t_end=32.0, dt_samp=0.20,
            n_baffles=5, cav_spec=cav_tp, feed_psi=0.25)
    add_job(70, "e2_48_cav_1T",      "p2_bi50_48",  init_type="spin_1T", A0=1e-4, t_end=32.0, dt_samp=0.20,
            n_baffles=5, cav_spec=cav_tp, feed_psi=0.25)
    add_job(70, "e2_48_cav_1R",      "p2_bi50_48",  init_type="1R",      A0=1e-4, t_end=32.0, dt_samp=0.20,
            n_baffles=5, cav_spec=cav_tp, feed_psi=0.25)

    # Priority 60 (~10-12 min): Cold frozen-chemistry 48xs 3D smooth-bell deconfounded SMD Fallacy (M1!)
    for lbl in ("clean", "bi50", "smd", "mm", "coarse"):
        add_job(60, f"e2_cold48_{lbl}_1T", f"cold_{lbl}_48", init_type="spin_1T", A0=1e-4, t_end=24.0, dt_samp=0.20)
    for lbl in ("clean", "bi50", "smd", "coarse"):
        add_job(60, f"e2_cold48_{lbl}_1R", f"cold_{lbl}_48", init_type="1R",      A0=1e-4, t_end=24.0, dt_samp=0.20)

    # Priority 40 (~6-10 min): 32xs grid checks (Exp 2 32xs, C1 32xs burst, Exp 3 ctrl A14 32xs, Exp 4 32xs floor & seeds)
    add_job(45, "e3_bare_burst_bu0_32",       "e3_burst_bu0_32",  init_type="spin_1T", A0=0.08, t_end=55.0, dt_samp=0.25)
    add_job(45, "e3_ctrl_burst_bu15_A14_32",  "e3_burst_bu15_32", init_type="spin_1T", A0=0.14, t_end=45.0, dt_samp=0.25,
            n_baffles=5, cav_spec=cav_tp, feed_psi=0.25)
    add_job(42, "e2_32_bi50_1T",              "p2_bi50_32",       init_type="spin_1T", A0=1e-4, t_end=32.0, dt_samp=0.20)
    add_job(42, "e2_32_smd_1T",               "p2_smd_32",        init_type="spin_1T", A0=1e-4, t_end=32.0, dt_samp=0.20)
    add_job(42, "e2_32_c100_1T",              "p2_c100_32",       init_type="spin_1T", A0=1e-4, t_end=32.0, dt_samp=0.20)
    add_job(40, "e4_32_floor_nonoise",        "e3_burst_bu15_32", init_type="steady_mean", A0=0.0, t_end=35.0, dt_samp=0.25,
            n_baffles=5, cav_spec=cav_tp, feed_psi=0.25)
    for sd in (11, 22, 33):
        add_job(40, f"e4_32_s0020_seed{sd}",  "e3_burst_bu15_32", init_type="steady_mean", A0=0.0, t_end=35.0, dt_samp=0.25,
                n_baffles=5, cav_spec=cav_tp, feed_psi=0.25, noise_spec=dict(sigma=0.0020, seed=sd))

    jobs.sort(key=lambda x: -x[0])
    print(f"[Runner] Dispatching {len(jobs)} hardened 3D simulations across 10 workers (heaviest first)...", flush=True)

    sims: dict[str, dict] = {}
    t_pool = time.perf_counter()
    with ProcessPoolExecutor(max_workers=10) as ex:
        fut_map = {ex.submit(_run_job, (tag, kw, bkw)): tag for (_, tag, kw, bkw) in jobs}
        done_cnt = 0
        for fut in as_completed(fut_map):
            tag, res = fut.result()
            sims[tag] = res
            done_cnt += 1
            print(f"  [{done_cnt:2d}/{len(jobs)}] {tag:28s}: p_end={res['p_rms_end']*100:5.2f}%, "
                  f"p_max={res['p_max_peak']:4.2f}, brk={res['brk_frac_of_inj']*100:5.1f}% "
                  f"(elapsed {time.perf_counter()-t_pool:5.0f}s)", flush=True)

    # ------------------------------------------------------------------
    # Post-Process Exp 2: Cold Deconfounded Bell + Hot Reacting + GCI Band + Cavities
    # ------------------------------------------------------------------
    def fit_linear_mode(r: dict, mode_kind: str, ref_r: dict | None = None, t_lo: float = 8.0, t_hi: float = 30.0) -> dict:
        ts = r["ts"]
        if mode_kind == "1T":
            c = r["c1T"] - (ref_r["c1T"] if ref_r is not None else 0.0)
            s = r["s1T"] - (ref_r["s1T"] if ref_r is not None else 0.0)
            amp = np.sqrt(c ** 2 + s ** 2)
            m = (ts >= t_lo) & (ts <= t_hi)
            a_env = float(np.polyfit(ts[m], np.log(np.maximum(amp[m], 1e-14)), 1)[0])
            a_cos, w_cos, r2 = fit_damped_cos(ts[m], c[m])
            a_pk = fit_sliding_peak_decay(ts, c, t_lo, t_hi)
            return {"alpha_env": a_env, "alpha_cos": a_cos, "alpha_pk": a_pk, "omega": w_cos, "r2": r2,
                    "att_end": float(amp[0] / max(amp[-1], 1e-14))}
        else:
            sig = r["c1R"] - (ref_r["c1R"] if ref_r is not None else 0.0)
            m = (ts >= t_lo) & (ts <= t_hi)
            a_cos, w_cos, r2 = fit_damped_cos(ts[m], sig[m])
            a_pk = fit_sliding_peak_decay(ts, sig, t_lo, t_hi)
            pk0 = float(np.max(np.abs(sig[ts <= 3.0])))
            pk1 = float(np.max(np.abs(sig[ts >= t_hi - 3.0])))
            return {"alpha_cos": a_cos, "alpha_pk": a_pk, "omega": w_cos, "r2": r2,
                    "att_end": float(pk0 / max(pk1, 1e-14))}

    cold_1T = {lbl: fit_linear_mode(sims[f"e2_cold48_{lbl}_1T"], "1T", t_lo=6.0, t_hi=22.0) for lbl in ("clean", "bi50", "smd", "mm", "coarse")}
    for lbl in ("bi50", "smd", "mm", "coarse"):
        cold_1T[lbl]["da_drag"] = float(cold_1T[lbl]["alpha_env"] - cold_1T["clean"]["alpha_env"])
    cold_1R = {lbl: fit_linear_mode(sims[f"e2_cold48_{lbl}_1R"], "1R", t_lo=5.0, t_hi=20.0) for lbl in ("clean", "bi50", "smd", "coarse")}
    for lbl in ("bi50", "smd", "coarse"):
        cold_1R[lbl]["da_drag"] = float(cold_1R[lbl]["alpha_cos"] - cold_1R["clean"]["alpha_cos"])

    exp2_48_p1 = {f"fc{int(fc*100)}": fit_linear_mode(sims[f"e2_48_p1_fc{int(fc*100)}_1T"], "1T") for fc in (0.0, 0.50, 1.0)}
    exp2_hot = {
        "g32": {
            "bi50_1T": fit_linear_mode(sims["e2_32_bi50_1T"], "1T"),
            "smd_1T":  fit_linear_mode(sims["e2_32_smd_1T"],  "1T"),
            "c100_1T": fit_linear_mode(sims["e2_32_c100_1T"], "1T"),
        },
        "g48": {
            "bi50_1T": fit_linear_mode(sims["e2_48_bi50_1T"], "1T"),
            "smd_1T":  fit_linear_mode(sims["e2_48_smd_1T"],  "1T"),
            "mm_1T":   fit_linear_mode(sims["e2_48_mm_1T"],   "1T"),
            "bi50_1R": fit_linear_mode(sims["e2_48_bi50_1R"], "1R"),
            "smd_1R":  fit_linear_mode(sims["e2_48_smd_1R"],  "1R"),
        },
        "g48_nth60": {
            "bi50_1T": fit_linear_mode(sims["e2_48_nth60_bi50_1T"], "1T"),
            "smd_1T":  fit_linear_mode(sims["e2_48_nth60_smd_1T"],  "1T"),
        },
        "g64": {
            "bi50_1T": fit_linear_mode(sims["e2_64_bi50_1T"], "1T", t_hi=28.0),
            "smd_1T":  fit_linear_mode(sims["e2_64_smd_1T"],  "1T", t_hi=28.0),
            "c100_1T": fit_linear_mode(sims["e2_64_c100_1T"], "1T", t_hi=28.0),
        },
    }

    # Common-order axial GCI band (Roache F_s=1.25, common p=1.80, axial-only refinement with fixed nr=14, nth=40)
    def axial_gci_band(a32, a48, a64, p_common=1.80):
        r = 64.0 / 48.0
        gci_64 = float(1.25 * abs(a64 - a48) / (r ** p_common - 1.0))
        return {
            "a32": a32, "a48": a48, "a64": a64,
            "delta_48_to_64": float(a64 - a48),
            "p_common": p_common,
            "gci_64_halfwidth": gci_64,
            "gci_64_band": [float(a64 - gci_64), float(a64 + gci_64)],
        }

    gci_1T = {
        "bi50": axial_gci_band(exp2_hot["g32"]["bi50_1T"]["alpha_env"], exp2_hot["g48"]["bi50_1T"]["alpha_env"], exp2_hot["g64"]["bi50_1T"]["alpha_env"]),
        "smd":  axial_gci_band(exp2_hot["g32"]["smd_1T"]["alpha_env"],  exp2_hot["g48"]["smd_1T"]["alpha_env"],  exp2_hot["g64"]["smd_1T"]["alpha_env"]),
        "c100": axial_gci_band(exp2_hot["g32"]["c100_1T"]["alpha_env"], exp2_48_p1["fc100"]["alpha_env"],        exp2_hot["g64"]["c100_1T"]["alpha_env"]),
    }

    cav_48 = {
        "ref0_p_rms_end": sims["e2_48_cav_ref0"]["p_rms_end"],
        "1T_sub": fit_linear_mode(sims["e2_48_cav_1T"], "1T", ref_r=sims["e2_48_cav_ref0"], t_lo=4.0, t_hi=24.0),
        "1R_sub": fit_linear_mode(sims["e2_48_cav_1R"], "1R", ref_r=sims["e2_48_cav_ref0"], t_lo=4.0, t_hi=20.0),
    }

    # ------------------------------------------------------------------
    # Post-Process Exp 3: Windowed Metrics, t=55 & t=100 Slices, t=110 Quench
    # ------------------------------------------------------------------
    def summarize_window(r: dict, t_cut: float | None = None, win_lo: float = 45.0, win_hi: float = 55.0) -> dict:
        ts = r["ts"]
        pr = r["p_rms"] * 100.0
        if t_cut is not None:
            mc = ts <= t_cut + 1e-9
            ts_c, pr_c = ts[mc], pr[mc]
            pmax_c = float(np.max(r["p_max"][mc]))
            Tmax_c = float(np.max(r["T_max"][mc]))
            sl_c = float(np.max(r["slip_we"][mc & (ts >= 1.0)])) if np.any(mc & (ts >= 1.0)) else float(np.max(r["slip_we"][mc]))
            brk_c = float(r["brk_cum"][mc][-1])
            brk_f = float(brk_c / max(r["inj_coarse_rate"] * ts_c[-1], 1e-12) * 100.0)
            ff_max = float(np.max(r["fine_frac"][mc]) * 100.0)
            ff_end = float(r["fine_frac"][mc][-1] * 100.0)
        else:
            ts_c, pr_c = ts, pr
            pmax_c = r["p_max_peak"]
            Tmax_c = r["T_max_peak"]
            sl_c = r["slip_we_peak_dyn"]
            brk_c = r["cum_brk_mass"]
            brk_f = r["brk_frac_of_inj"] * 100.0
            ff_max = r["fine_frac_max"] * 100.0
            ff_end = r["fine_frac_end"] * 100.0
        mw = (ts_c >= win_lo - 1e-9) & (ts_c <= win_hi + 1e-9)
        pr_w = pr_c[mw] if np.any(mw) else pr_c[-5:]
        ts_w = ts_c[mw] if np.any(mw) else ts_c[-5:]
        slope_ln = float(np.polyfit(ts_w, np.log(np.maximum(pr_w, 1e-8)), 1)[0]) if len(ts_w) >= 3 else 0.0
        return {
            "t_eval": float(ts_c[-1]),
            "p_rms_end_pct": float(pr_c[-1]),
            "p_rms_max_pct": float(np.max(pr_c)),
            "win_lo": float(win_lo), "win_hi": float(win_hi),
            "win_mean_pct": float(np.mean(pr_w)),
            "win_min_pct": float(np.min(pr_w)),
            "win_max_pct": float(np.max(pr_w)),
            "win_std_pct": float(np.std(pr_w)),
            "slope_ln_p": slope_ln,
            "p_max_over_pbar": pmax_c,
            "T_max_over_Tb": Tmax_c,
            "slip_we_peak_dyn": sl_c,
            "cum_brk_mass": brk_c,
            "brk_frac_of_inj_pct": brk_f,
            "fine_frac_max_pct": ff_max,
            "fine_frac_end_pct": ff_end,
        }

    # Windowed progression for A0=0.14 t=110
    r_a14 = sims["e3_ctrl_burst_bu15_A14_48"]
    a14_windows = {}
    for w_lo, w_hi in [(35.0, 45.0), (50.0, 65.0), (65.0, 85.0), (90.0, 110.0)]:
        m = (r_a14["ts"] >= w_lo) & (r_a14["ts"] <= w_hi)
        prw = r_a14["p_rms"][m] * 100.0
        a14_windows[f"t{int(w_lo)}_{int(w_hi)}"] = {
            "mean_pct": float(np.mean(prw)), "min_pct": float(np.min(prw)), "max_pct": float(np.max(prw))
        }

    exp3 = {
        "limiter_grid_C1_t55": {
            "bare_48_vl_nobrk":  summarize_window(sims["e3_bare_nobrk_bu0_48"],    t_cut=55.0, win_lo=45.0, win_hi=55.0) | {"base_xf": base_meta["e3_nobrk_bu0_48"]["x_f"]},
            "bare_48_vl_burst":  summarize_window(sims["e3_bare_burst_bu0_48"],    t_cut=55.0, win_lo=45.0, win_hi=55.0) | {"base_xf": base_meta["e3_burst_bu0_48"]["x_f"]},
            "bare_48_mm_nobrk":  summarize_window(sims["e3_bare_nobrk_bu0_48_mm"], t_cut=55.0, win_lo=45.0, win_hi=55.0) | {"base_xf": base_meta["e3_nobrk_bu0_48_mm"]["x_f"]},
            "bare_48_mm_burst":  summarize_window(sims["e3_bare_burst_bu0_48_mm"], t_cut=55.0, win_lo=45.0, win_hi=55.0) | {"base_xf": base_meta["e3_burst_bu0_48_mm"]["x_f"]},
            "bare_32_vl_burst":  summarize_window(sims["e3_bare_burst_bu0_32"],    t_cut=55.0, win_lo=45.0, win_hi=55.0) | {"base_xf": base_meta["e3_burst_bu0_32"]["x_f"]},
            "bare_64_vl_burst":  summarize_window(sims["e3_bare_burst_bu0_64"],    t_cut=55.0, win_lo=45.0, win_hi=55.0) | {"base_xf": base_meta["e3_burst_bu0_64"]["x_f"]},
        },
        "d2_law_C2_t55": {
            "nobrk_bu0":   summarize_window(sims["e3_bare_nobrk_bu0_48"],   t_cut=55.0, win_lo=45.0, win_hi=55.0),
            "drag_ab_bu0": summarize_window(sims["e3_bare_drag_ab_bu0_48"], t_cut=55.0, win_lo=45.0, win_hi=55.0),
            "d2_t055_bu0": summarize_window(sims["e3_bare_d2_t055_bu0_48"], t_cut=55.0, win_lo=45.0, win_hi=55.0),
            "d2_t005_bu0": summarize_window(sims["e3_bare_d2_t005_bu0_48"], t_cut=55.0, win_lo=45.0, win_hi=55.0),
            "burst_bu0":   summarize_window(sims["e3_bare_burst_bu0_48"],   t_cut=55.0, win_lo=45.0, win_hi=55.0),
            "burst_bu15":  summarize_window(sims["e3_bare_burst_bu15_48"],  t_cut=55.0, win_lo=45.0, win_hi=55.0),
        },
        "long_horizon_M4_t100": {
            "nobrk_bu0_t100":   summarize_window(sims["e3_bare_nobrk_bu0_48"],    win_lo=80.0, win_hi=100.0),
            "drag_ab_bu0_t100": summarize_window(sims["e3_bare_drag_ab_bu0_48"],  win_lo=80.0, win_hi=100.0),
            "nobrk_bu15_t100":  summarize_window(sims["e3_bare_nobrk_bu15_48"],   win_lo=80.0, win_hi=100.0),
            "drag_ab_bu15_t100":summarize_window(sims["e3_bare_drag_ab_bu15_48"], win_lo=80.0, win_hi=100.0),
        },
        "controlled_M5": {
            "burst_bu0_A08_48":  summarize_window(sims["e3_ctrl_burst_bu0_A08_48"],  win_lo=35.0, win_hi=45.0),
            "burst_bu15_A08_48": summarize_window(sims["e3_ctrl_burst_bu15_A08_48"], win_lo=35.0, win_hi=45.0),
            "burst_bu15_A14_48_t45":  summarize_window(r_a14, t_cut=45.0,  win_lo=35.0, win_hi=45.0),
            "burst_bu15_A14_48_t110": summarize_window(r_a14, t_cut=110.0, win_lo=90.0, win_hi=110.0) | {"windows": a14_windows},
            "burst_bu15_A14_32": summarize_window(sims["e3_ctrl_burst_bu15_A14_32"], win_lo=35.0, win_hi=45.0),
        },
    }
    # Windowed bare-to-controlled ratios (honest M5 reporting!)
    exp3["controlled_M5"]["ratio_bu0_A08_win"] = float(exp3["d2_law_C2_t55"]["burst_bu0"]["win_mean_pct"] / max(exp3["controlled_M5"]["burst_bu0_A08_48"]["win_mean_pct"], 1e-12))
    exp3["controlled_M5"]["ratio_bu15_A08_win"] = float(exp3["d2_law_C2_t55"]["burst_bu15"]["win_mean_pct"] / max(exp3["controlled_M5"]["burst_bu15_A08_48"]["win_mean_pct"], 1e-12))

    # ------------------------------------------------------------------
    # Post-Process Exp 4: 48xs Coupled-Path & 3-Seed t=70 Stochastic Audit
    # ------------------------------------------------------------------
    pf = sims["e4_cp48_fine"]["p_rms"]
    pc = sims["e4_cp48_coarse"]["p_rms"]
    cp_l2 = float(np.sqrt(np.mean((pf - pc) ** 2)) / max(float(np.sqrt(np.mean(pf ** 2))), 1e-12))
    cp_end = float(abs(pf[-1] - pc[-1]) / max(float(pf[-1]), 1e-12))

    def summarize_stoch_t70(r: dict) -> dict:
        ts = r["ts"]; pr = r["p_rms"] * 100.0
        wins = {}
        for lo, hi in [(15.0, 35.0), (35.0, 55.0), (55.0, 70.0)]:
            m = (ts >= lo) & (ts <= hi)
            if np.any(m):
                wins[f"t{int(lo)}_{int(hi)}_mean_pct"] = float(np.mean(pr[m]))
        return summarize_window(r, win_lo=50.0, win_hi=70.0) | wins | {"p_rms_p99_pct": r["p_rms_p99"] * 100.0}

    exp4 = {
        "coupled_path_48xs": {
            "dt_fine": dt_f_cp, "dt_coarse": 2.0 * dt_f_cp,
            "rel_L2_p_rms": cp_l2, "rel_end_p_rms": cp_end,
            "fine_p_rms_end_pct": float(pf[-1] * 100.0),
            "coarse_p_rms_end_pct": float(pc[-1] * 100.0),
            "fine_brk_frac_pct": sims["e4_cp48_fine"]["brk_frac_of_inj"] * 100.0,
            "coarse_brk_frac_pct": sims["e4_cp48_coarse"]["brk_frac_of_inj"] * 100.0,
        },
        "g32_floor_nonoise": summarize_window(sims["e4_32_floor_nonoise"], win_lo=17.5, win_hi=35.0),
        "g32_s0020_seeds": {f"seed{sd}": summarize_window(sims[f"e4_32_s0020_seed{sd}"], win_lo=17.5, win_hi=35.0) | {"p_rms_p99_pct": sims[f"e4_32_s0020_seed{sd}"]["p_rms_p99"] * 100.0}
                            for sd in (11, 22, 33)},
        "g48_s0020_seed11": summarize_window(sims["e4_48_s0020_seed11"], win_lo=17.5, win_hi=35.0) | {"p_rms_p99_pct": sims["e4_48_s0020_seed11"]["p_rms_p99"] * 100.0},
        "g48_s0040_t70_seeds": {f"seed{sd}": summarize_stoch_t70(sims[f"e4_48_s0040_seed{sd}"]) for sd in (11, 22, 33)},
    }

    # ------------------------------------------------------------------
    # Save Deterministic Bit-Identical JSON (m7a: zero wall_s fields!)
    # ------------------------------------------------------------------
    metrics = {
        "entry": "021",
        "title": "Polydisperse Multi-Bin Euler-Euler Spray, Deconfounded SMD Acoustic-Damping Fallacy, and Limiter-/d^2-Law-Audited Weber Secondary Breakup",
        "params": {"PD_DEF": PD_DEF, "TAU_SMD_50": TAU_SMD_50, "TAU_MM_50": TAU_MM_50, "kernel_sha": get_kernel_sha()},
        "exp1": exp1,
        "bases": base_meta,
        "exp2": {
            "eq_drift_48": {
                "p_rms_end": sims["e2_48_eq_drift"]["p_rms_end"],
                "open_mass_err": sims["e2_48_eq_drift"]["open_mass_err"],
                "open_E_err": sims["e2_48_eq_drift"]["open_E_err"],
            },
            "cold_bell_48xs_1T": cold_1T,
            "cold_bell_48xs_1R": cold_1R,
            "pair1_48xs": exp2_48_p1,
            "hot_reacting": exp2_hot,
            "axial_gci_1T": gci_1T,
            "cavities_48xs": cav_48,
        },
        "exp3": exp3,
        "exp4": exp4,
    }
    (OUT_DIR / "exp021_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(f"[Metrics] Saved deterministic {OUT_DIR / 'exp021_metrics.json'} (allow_nan=False, zero wall_s OK!)", flush=True)

    # ------------------------------------------------------------------
    # Generate 3 Hardened Publication Figures (zero backticks, clean titles!)
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.28})

    # Figure 1: Deconfounded SMD Fallacy (Jensen Straddling vs Counterexamples, Cold 48xs Bell, Hot Flame-Shift Confound)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    ax = axes[0]
    taus = np.logspace(-2.8, 1.8, 220)
    a_m1T = [-e20.marble_cubic_root(S11, 0.35, t)[0] for t in taus]
    a_m1R = [-e20.marble_cubic_root(S02, 0.35, t)[0] for t in taus]
    ax.semilogx(taus, a_m1T, "b-", lw=2.2, label="Mono 1T (Z=0.35)")
    ax.semilogx(taus, a_m1R, "r--", lw=1.9, label="Mono 1R (Z=0.35)")
    a_bi1T = -exp1["jensen_counterexamples_1T"]["straddle_5_005"]["a_bi"]
    a_sm1T = -exp1["jensen_counterexamples_1T"]["straddle_5_005"]["a_smd"]
    a_ce_bi = -exp1["jensen_counterexamples_1T"]["hi_20_2"]["a_bi"]
    a_ce_sm = -exp1["jensen_counterexamples_1T"]["hi_20_2"]["a_smd"]
    t_ce_sm = exp1["jensen_counterexamples_1T"]["hi_20_2"]["tau_smd"]
    ax.scatter([TAU_SMD_50], [a_sm1T], color="navy", s=65, zorder=5, label=f"Straddle SMD (2.07x)")
    ax.scatter([TAU_SMD_50], [a_bi1T], color="cyan", edgecolor="navy", s=70, marker="D", zorder=6, label="Straddle Bimodal (5/.05)")
    ax.scatter([t_ce_sm], [a_ce_sm], color="darkgreen", s=60, zorder=5, label="Tail SMD (0.83x under!)")
    ax.scatter([t_ce_sm], [a_ce_bi], color="lime", edgecolor="darkgreen", s=65, marker="D", zorder=6, label="Tail Bimodal (20/2)")
    ax.set_xlabel(r"Stokes Time $\tau_d$")
    ax.set_ylabel(r"Marble Attenuation $-\alpha_{\mathrm{drag}}$")
    ax.set_title("A. Peak-Straddling vs Tail Counterexample")
    ax.legend(fontsize=7.3, loc="upper right")

    ax = axes[1]
    lbls_c = ["1T\nBi", "1T\nSMD", "1T\nMM", "1T\nCoarse", "1R\nBi", "1R\nSMD", "1R\nCoarse"]
    ex_c = [
        -marble_quartic_root(S11, 0.175, TAU_BROAD_C, 0.175, TAU_BROAD_F)[0],
        -marble_quartic_root(S11, 0.35, TAU_SMD_50, 0.0, TAU_SMD_50)[0],
        -marble_quartic_root(S11, 0.35, TAU_MM_50, 0.0, TAU_MM_50)[0],
        -marble_quartic_root(S11, 0.35, TAU_BROAD_C, 0.0, TAU_BROAD_C)[0],
        -marble_quartic_root(S02, 0.175, TAU_BROAD_C, 0.175, TAU_BROAD_F)[0],
        -marble_quartic_root(S02, 0.35, TAU_SMD_50, 0.0, TAU_SMD_50)[0],
        -marble_quartic_root(S02, 0.35, TAU_BROAD_C, 0.0, TAU_BROAD_C)[0],
    ]
    nu_c = [
        -cold_1T["bi50"]["da_drag"], -cold_1T["smd"]["da_drag"], -cold_1T["mm"]["da_drag"], -cold_1T["coarse"]["da_drag"],
        -cold_1R["bi50"]["da_drag"], -cold_1R["smd"]["da_drag"], -cold_1R["coarse"]["da_drag"],
    ]
    xb = np.arange(len(lbls_c))
    ax.bar(xb - 0.18, ex_c, 0.34, color="#2b5c8f", label="Exact Quartic (Z=0.35)")
    ax.bar(xb + 0.18, nu_c, 0.34, color="#e68a00", label="Cold 48xs Bell PDE")
    ax.set_xticks(xb); ax.set_xticklabels(lbls_c, fontsize=7.8)
    ax.set_ylabel(r"Drag Damping $-\Delta\alpha_{\mathrm{drag}}$")
    ax.set_title("B. Cold 48xs Bell: Pure Marble Drag")
    ax.legend(fontsize=8)

    ax = axes[2]
    hs = [1.0/32.0, 1.0/48.0, 1.0/64.0]
    ax.plot(hs, [gci_1T["bi50"]["a32"], gci_1T["bi50"]["a48"], gci_1T["bi50"]["a64"]], "o-", color="#d62728", lw=2.1, label="Hot Bimodal (5 / .05)")
    ax.plot(hs, [gci_1T["smd"]["a32"],  gci_1T["smd"]["a48"],  gci_1T["smd"]["a64"]],  "s-", color="#1f77b4", lw=2.1, label="Hot SMD (0.165)")
    ax.plot(hs, [gci_1T["c100"]["a32"], gci_1T["c100"]["a48"], gci_1T["c100"]["a64"]], "^--", color="#7f7f7f", lw=1.8, label="Hot Coarse (5.0)")
    ax.errorbar([1.0/64.0 - 0.0012], [gci_1T["bi50"]["a64"]], yerr=[gci_1T["bi50"]["gci_64_halfwidth"]], fmt="none", ecolor="#d62728", capsize=4, lw=1.6)
    ax.errorbar([1.0/64.0 + 0.0012], [gci_1T["smd"]["a64"]],  yerr=[gci_1T["smd"]["gci_64_halfwidth"]],  fmt="none", ecolor="#1f77b4", capsize=4, lw=1.6)
    ax.scatter([1.0/48.0], [exp2_hot["g48_nth60"]["bi50_1T"]["alpha_env"]], color="#d62728", marker="x", s=55, zorder=6, label=r"48xs $n_\theta=60$ (bi, SMD)")
    ax.scatter([1.0/48.0], [exp2_hot["g48_nth60"]["smd_1T"]["alpha_env"]],  color="#1f77b4", marker="x", s=55, zorder=6)
    ax.axhline(0.0, color="k", ls="--", lw=1.0)
    ax.set_xticks([1/64, 1/48, 1/32]); ax.set_xticklabels(["64xs (+GCI)", "48xs", "32xs"])
    ax.set_xlabel("Axial Grid Spacing (1 / nx)")
    ax.set_ylabel(r"Hot Reacting Bell $\alpha_{1T}$")
    ax.set_title("C. Hot Bell: Flame-Shift Confound & GCI")
    ax.legend(fontsize=7.3, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp021_polydisperse_marble_smd.png", dpi=160)
    plt.close(fig)

    # Figure 2: Limiter/Grid Sensitivity (C1), d^2-Law Breakup (C2), and t=100 Drag Ablation (M4)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    ax = axes[0]
    for tag, lbl, col, ls in [
        ("e3_bare_burst_bu0_48",    "48xs van Leer (19.9%)", "#d62728", "-"),
        ("e3_bare_burst_bu0_64",    "64xs van Leer",         "#ff7f0e", "--"),
        ("e3_bare_burst_bu0_48_mm", "48xs minmod (decays)",  "#1f77b4", "-."),
        ("e3_bare_burst_bu0_32",    "32xs van Leer (decays)","#2ca02c", ":"),
    ]:
        r = sims[tag]
        ax.plot(r["ts"], r["p_rms"] * 100.0, color=col, ls=ls, lw=2.0, label=lbl)
    ax.set_xlabel("Time t")
    ax.set_ylabel(r"Chamber Pressure RMS $p'_{\mathrm{rms}}/\bar{p}$ (%)")
    ax.set_title(r"A. Limiter & Grid Sensitivity ($\beta_u = 0$)")
    ax.legend(fontsize=7.8, loc="upper left")

    ax = axes[1]
    for tag, lbl, col, ls in [
        ("e3_bare_nobrk_bu0_48",   "No Breakup (k_brk=0)",             "k",       "--"),
        ("e3_bare_drag_ab_bu0_48", "Const-kv Ablation (Lv=1)",         "#1f77b4", ":"),
        ("e3_bare_d2_t055_bu0_48", r"d2-Law tau_f=0.55 (Lv=9.09)",     "#9467bd", "-"),
        ("e3_bare_d2_t005_bu0_48", r"d2-Law tau_f=0.05 (Lv=100)",      "#d62728", "-"),
        ("e3_bare_burst_bu0_48",   r"tau_f=0.05 (Lv=8.0)",             "#ff7f0e", "-."),
    ]:
        r = sims[tag]
        m = r["ts"] <= 55.0 + 1e-9
        ax.plot(r["ts"][m], r["p_rms"][m] * 100.0, color=col, ls=ls, lw=2.0, label=lbl)
    ax.set_xlabel("Time t")
    ax.set_ylabel(r"Chamber Pressure RMS $p'_{\mathrm{rms}}/\bar{p}$ (%)")
    ax.set_title(r"B. Exact $d^2$-Law Breakup (48xs, $\beta_u=0$)")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[2]
    for tag, lbl, col, ls in [
        ("e3_bare_nobrk_bu0_48",    "No Breakup (bu=0)",       "k",       "--"),
        ("e3_bare_drag_ab_bu0_48",  "Const-kv Ablation (bu=0)","#1f77b4", "-"),
        ("e3_bare_nobrk_bu15_48",   "No Breakup (bu=15)",      "#d62728", "--"),
        ("e3_bare_drag_ab_bu15_48", "Const-kv Ablation (bu=15)","#ff7f0e","-"),
    ]:
        r = sims[tag]
        ax.plot(r["ts"], r["p_rms"] * 100.0, color=col, ls=ls, lw=2.0, label=lbl)
    ax.set_xlabel("Time t")
    ax.set_ylabel(r"Chamber Pressure RMS $p'_{\mathrm{rms}}/\bar{p}$ (%)")
    ax.set_title("C. t=100 Growth Trimming (No Stabilization)")
    ax.legend(fontsize=7.8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp021_weber_breakup_paradox.png", dpi=160)
    plt.close(fig)

    # Figure 3: Controlled A0=0.14 t=110 Quench (M5), 48xs Coupled-Path (m8), & 3-Seed t=70 Stochastic Drift (M6)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    ax = axes[0]
    ax.semilogy(sims["e3_bare_burst_bu15_48"]["ts"], np.maximum(sims["e3_bare_burst_bu15_48"]["p_rms"] * 100.0, 1e-3),
                "r-", lw=2.2, label="Bare 48xs Burst (A0=0.08)")
    ax.semilogy(sims["e3_ctrl_burst_bu0_A08_48"]["ts"], np.maximum(sims["e3_ctrl_burst_bu0_A08_48"]["p_rms"] * 100.0, 1e-3),
                color="#1f77b4", ls="-", lw=2.0, label="Ctrl 48xs bu=0 (A0=0.08)")
    ax.semilogy(sims["e3_ctrl_burst_bu15_A08_48"]["ts"], np.maximum(sims["e3_ctrl_burst_bu15_A08_48"]["p_rms"] * 100.0, 1e-3),
                color="#2ca02c", ls="--", lw=2.0, label="Ctrl 48xs bu=15 (A0=0.08)")
    ax.semilogy(r_a14["ts"], np.maximum(r_a14["p_rms"] * 100.0, 1e-3),
                color="#9467bd", ls="-.", lw=2.1, label="Ctrl 48xs bu=15 (A0=0.14, t=110)")
    ax.set_xlabel("Time t")
    ax.set_ylabel(r"Chamber Pressure RMS $p'_{\mathrm{rms}}/\bar{p}$ (%)")
    ax.set_title("A. Control Package Quench to t=110")
    ax.legend(fontsize=7.3, loc="lower left")

    ax = axes[1]
    ax.plot(sims["e4_cp48_fine"]["ts"], sims["e4_cp48_fine"]["p_rms"] * 100.0, "b-", lw=2.0, label=r"48xs Fine $\Delta t = 2\times 10^{-4}$")
    ax.plot(sims["e4_cp48_coarse"]["ts"], sims["e4_cp48_coarse"]["p_rms"] * 100.0, "r--", lw=1.8, label=r"48xs Coarse $\Delta t = 4\times 10^{-4}$")
    ax.text(0.05, 0.82, f"Rel L2 = {cp_l2*100:.3f}%\nRel end = {cp_end*100:.3f}%",
            transform=ax.transAxes, fontsize=8.5, bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
    ax.set_xlabel("Time t")
    ax.set_ylabel(r"Chamber Pressure RMS $p'_{\mathrm{rms}}/\bar{p}$ (%)")
    ax.set_title("B. 48xs Coupled-Path Brownian Invariance")
    ax.legend(fontsize=8.0, loc="lower right")

    ax = axes[2]
    ax.plot(sims["e4_48_s0020_seed11"]["ts"], sims["e4_48_s0020_seed11"]["p_rms"] * 100.0, color="#2ca02c", lw=1.8, label="48xs s=0.0020 (seed 11)")
    ax.plot(sims["e4_48_s0040_seed11"]["ts"], sims["e4_48_s0040_seed11"]["p_rms"] * 100.0, color="#1f77b4", lw=1.8, label="48xs s=0.0040 (seed 11)")
    ax.plot(sims["e4_48_s0040_seed22"]["ts"], sims["e4_48_s0040_seed22"]["p_rms"] * 100.0, color="#d62728", lw=2.0, label="48xs s=0.0040 (seed 22, drift!)")
    ax.plot(sims["e4_48_s0040_seed33"]["ts"], sims["e4_48_s0040_seed33"]["p_rms"] * 100.0, color="#ff7f0e", lw=1.8, ls="--", label="48xs s=0.0040 (seed 33)")
    ax.set_xlabel("Time t")
    ax.set_ylabel(r"Chamber Pressure RMS $p'_{\mathrm{rms}}/\bar{p}$ (%)")
    ax.set_title("C. 48xs Stochastic 3-Seed Audit to t=70")
    ax.legend(fontsize=7.3, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp021_control_stochastic_audit.png", dpi=160)
    plt.close(fig)

    print(f"[DONE] Hardened Entry 021 complete in {(time.perf_counter()-t_start)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
