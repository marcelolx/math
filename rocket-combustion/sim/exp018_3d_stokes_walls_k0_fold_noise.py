"""
Entry 018 (Hardened per Peer Review #15): Stretched-Grid Outer-Wall Stokes Layers,
Subcritical k=0 Bell-Chugging Fold, No-Slip Outer-Wall 6-Mode Quench & Stochastic Flip
======================================================================================

Builds directly on hardened Entry 017 (d5f6e39, Peer Review #14) and incorporates every
Critical (C1-C4), Moderate (M1-M9), and Minor (m1-m7) finding from independent
Peer Review #15 (reviews/peer-review-15-rocket-018.md):

1. Exp 1 -- Stretched-Grid Conservation, Exact Kirchhoff-Stokes Outer-Wall Benchmark
   (Same-Grid Increments & Absolute Errors) & Faceplate Stokes Audit (M1, M2, m1, m3):
   - Verifies exact curved-bell adiabatic no-slip outer-wall + 5-baffle conservation
     (2.28e-16 mass, 2.85e-16 energy) and algebraic discrete GCL consistency.
   - Benchmarks 1T (nr=12, 20, 28 with same-grid SF/NS increments!), 2T, 1R, and 1L
     against exact parity-folded radial Chebyshev NS eigenvalues, reporting BOTH
     absolute numerical damping errors and wall-increment convergence (nr=20: 2.9%,
     nr=28: 1.5% on same-grid 1T).
   - Honestly documents faceplate x-stretching (dx_0 = 0.00477 at x_stretch=2.0):
     stretching clusters inside delta=0.047, but coarser downstream cells still damp
     convected inviscid vorticity waves (both uniform and stretched give ~2x exact
     inviscid damping and cannot isolate the exact -0.05154 faceplate increment).

2. Exp 2 -- Cubic-Flame k=0 Ablation, Extended 2D (psi, A_0 <= 0.10) Subcritical Fold
   & Matched-Config Linear Sweep (C1, M7, M8):
   - Parameter-free 0D ODE + 3-way 3D smooth-bell ablation (extended to t=200 for
     saturated amplitude) proves subcritical k=0 triggering at psi=0.25 is driven by
     cubic flame gain (kappa_nl=4.5) overcoming H_hp, not check-valve choking.
   - Extends the 2D (psi, A_0) fold map to fold_p20_A04 and fold_p35_A08/A10, proving
     A_crit(0.35) lies in (0.06, 0.10] and psi_fold > 0.35 (retiring psi_fold <= 0.35).

3. Exp 3 -- Radially Converged Adiabatic No-Slip Outer Wall (nr=14 & nr=20, tol=1e-9,
   Exact-Area Port Bands) & Individually Verified 6-Mode Quench (C3, C4, M3, M4, M9):
   - Replaces cell-center port masks with exact radial area-overlap fractions so cavity
     port geometry is strictly grid-invariant across nr=10, 14, 20 (M4).
   - Verifies nr=14 -> 20 convergence of the steady no-slip outer-wall bell base
     (tol=1e-9) and cold 1T, 1L (both mode and total-energy fits), and 1R (which drops
     56% from nr=14 to nr=20, retracting the +60% curved-bell 1R claim).
   - Proves free-slip 5.0% tri50_clip fails under radial refinement (regrowing 1T1L on
     uniform nr=14, stretched nr=14, and stretched nr=20), whereas the physical
     adiabatic no-slip outer wall individually quenches ALL SIX single-mode bombs
     (spin_1T, stand_1T, spin_2T, 1R, 1L, bulk_k0 at A_0=0.04, psi=0.35) on stretched
     32x14x40 and retains 1T quench on refined 32x20x40 (C4, M3).

4. Exp 4 -- Coupled-Path Brownian dt-Invariance, Free-Slip 1T1L Cliff & No-Slip Outer-Wall
   Stochastic Flip to k=0 (C2, M5, M6):
   - Verifies exact Euler-Maruyama dt-invariance (~1e-4 pathwise error, <E_ch> ratio
     0.9999) via coupled-path Brownian increments (dt=6e-4 vs. 3e-4, t=40).
   - Quantifies the exact ~2.88x forcing-projection bias of the 6-mode noise basis into
     1T1L vs. k=0, pins the free-slip escape cliff to sigma_crit in (0.0005, 0.0010]
     with a noise-off persistence run (t_off=100 -> 170), proves that switching to the
     physical adiabatic no-slip outer wall at psi=0.25 FLIPS dominant stochastic escape
     from 1T1L to bulk k=0, and tests whether combining no-slip outer wall + psi=0.35
     suppresses BOTH 1T1L and k=0 under sigma=0.0020 broadband noise.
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
from scipy.linalg import eig
from scipy.optimize import brentq
from scipy.special import jn_zeros, jnp_zeros, jv, jvp

GAMMA = 1.25
P_BAR = 1.0 / GAMMA
RHO_BAR = 1.0
L_A = 1.5
X_F = 0.25
SIG_F = 0.08
TAU_BAR = 0.16
Q_S = 0.045
KAPPA_NL = 4.5
PR = 0.72

S11 = float(jnp_zeros(1, 1)[0])
S21 = float(jnp_zeros(2, 1)[0])
S31 = float(jnp_zeros(3, 1)[0])
S02 = float(jnp_zeros(0, 2)[0])
R0_1R = float(jn_zeros(0, 1)[0] / S02)

WH_1T_RET = 1.7175
WH_2T_RET = 3.376
WH_1L_TGT = 2.09

TAU_INJ_DEF = 1.0
TAU_F_DEF = 5.0

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


# ---------------------------------------------------------------------------
# 1. Independent Spectral & Analytical Anchors
# ---------------------------------------------------------------------------

def cheb_diff(N: int):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.ones(N + 1); c[0] = 2.0; c[-1] = 2.0
    c = c * ((-1.0) ** np.arange(N + 1))
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    return x, D - np.diag(np.sum(D, axis=1))


def exact_cyl_ns_root(m: int, kx: float, Re: float, noslip: bool = True, N: int = 55) -> complex:
    assert N % 2 == 1
    x, D = cheb_diff(N); D2 = D @ D; M = (N + 1) // 2; r = x[:M]
    def fold(A, s):
        return A[:M, :M] + s * A[:M, M:][:, ::-1]
    se = 1.0 if (m % 2 == 0) else -1.0; so = -se
    D1e, D2e = fold(D, se), fold(D2, se)
    D1o, D2o = fold(D, so), fold(D2, so)
    invr = np.diag(1.0 / r); invr2 = np.diag(1.0 / (r * r)); I = np.eye(M)
    mu = 1.0 / Re; Tbar = 1.0 / GAMMA

    Du = 1j * kx * I; Dv = D1o + invr; Dw = 1j * m * invr
    Le = D2e + invr @ D1e - (m * m) * invr2 - (kx * kx) * I
    Lo = D2o + invr @ D1o - (m * m + 1.0) * invr2 - (kx * kx) * I

    A = np.zeros((5 * M, 5 * M), dtype=complex); B = np.eye(5 * M, dtype=complex)
    A[0:M, M:2*M] = -Du; A[0:M, 2*M:3*M] = -Dv; A[0:M, 3*M:4*M] = -Dw
    A[M:2*M, 0:M] = -1j * kx * Tbar * I; A[M:2*M, 4*M:5*M] = -1j * kx * I
    A[M:2*M, M:2*M] = mu * (Le + (1.0 / 3.0) * 1j * kx * Du)
    A[M:2*M, 2*M:3*M] = mu * ((1.0 / 3.0) * 1j * kx * Dv)
    A[M:2*M, 3*M:4*M] = mu * ((1.0 / 3.0) * 1j * kx * Dw)
    A[2*M:3*M, 0:M] = -Tbar * D1e; A[2*M:3*M, 4*M:5*M] = -D1e
    A[2*M:3*M, M:2*M] = mu * ((1.0 / 3.0) * D1e @ Du)
    A[2*M:3*M, 2*M:3*M] = mu * (Lo + (1.0 / 3.0) * D1e @ Dv)
    A[2*M:3*M, 3*M:4*M] = mu * (-2j * m * invr2 + (1.0 / 3.0) * D1e @ Dw)
    A[3*M:4*M, 0:M] = -1j * m * Tbar * invr; A[3*M:4*M, 4*M:5*M] = -1j * m * invr
    A[3*M:4*M, M:2*M] = mu * ((1.0 / 3.0) * 1j * m * invr @ Du)
    A[3*M:4*M, 2*M:3*M] = mu * (2j * m * invr2 + (1.0 / 3.0) * 1j * m * invr @ Dv)
    A[3*M:4*M, 3*M:4*M] = mu * (Lo + (1.0 / 3.0) * 1j * m * invr @ Dw)
    A[4*M:5*M, M:2*M] = -(GAMMA - 1.0) * Tbar * Du
    A[4*M:5*M, 2*M:3*M] = -(GAMMA - 1.0) * Tbar * Dv
    A[4*M:5*M, 3*M:4*M] = -(GAMMA - 1.0) * Tbar * Dw
    A[4*M:5*M, 4*M:5*M] = (GAMMA * mu / PR) * Le

    for idx in (M, 2 * M, 3 * M, 4 * M):
        A[idx, :] = 0.0; B[idx, :] = 0.0
    A[2 * M, 2 * M] = 1.0
    A[4 * M, 4 * M:5 * M] = D1e[0, :]
    if noslip:
        A[M, M] = 1.0; A[3 * M, 3 * M] = 1.0
    else:
        A[M, M:2 * M] = D1e[0, :]; A[3 * M, 3 * M:4 * M] = D1o[0, :] - I[0, :]

    vals = eig(A, B, right=False)
    vals = vals[np.isfinite(vals) & (np.abs(vals) < 1e3) & (vals.imag > 0.5) & (vals.real > -0.5) & (vals.real < 0.1)]
    wt = S11 if (m == 1 and kx == 0.0) else (S21 if (m == 2 and kx == 0.0) else (S02 if (m == 0 and kx == 0.0) else kx))
    return complex(vals[np.argmin(np.abs(vals.imag - wt))])


def analytic_kirchhoff_stokes_outer_wall(m: int, kx: float, Re: float) -> float:
    mu = 1.0 / Re
    if m > 0 and kx == 0.0:
        s = S11 if m == 1 else S21
        return float(-np.sqrt(0.5 * mu * s) * (m * m) / (s * s - m * m))
    if m == 0 and kx == 0.0:
        return 0.0
    return float(-np.sqrt(0.5 * mu * kx))


def exact_1d_faceplate_noslip_cheb(M_c: float = 0.12, Re: float = 500.0, s_mn: float = S11, N: int = 80) -> complex:
    xi, D_xi = cheb_diff(N)
    D = -(2.0 / L_A) * D_xi; D2 = D @ D; M = N + 1; I = np.eye(M)
    mu = 0.0 if not np.isfinite(Re) else (1.0 / Re); Tbar = 1.0 / GAMMA
    A = np.zeros((4 * M, 4 * M), dtype=complex); B = np.eye(4 * M, dtype=complex)
    A[0:M, 0:M] = -M_c * D; A[0:M, M:2*M] = -D; A[0:M, 2*M:3*M] = +s_mn * I
    A[M:2*M, 0:M] = -Tbar * D; A[M:2*M, 3*M:4*M] = -D
    A[M:2*M, M:2*M] = -M_c * D + mu * ((4.0 / 3.0) * D2 - (s_mn ** 2) * I)
    A[M:2*M, 2*M:3*M] = -mu * (1.0 / 3.0) * s_mn * D
    A[2*M:3*M, 0:M] = -s_mn * Tbar * I; A[2*M:3*M, 3*M:4*M] = -s_mn * I
    A[2*M:3*M, M:2*M] = +mu * (1.0 / 3.0) * s_mn * D
    A[2*M:3*M, 2*M:3*M] = -M_c * D + mu * (D2 - (4.0 / 3.0) * (s_mn ** 2) * I)
    A[3*M:4*M, M:2*M] = -(GAMMA - 1.0) * Tbar * D
    A[3*M:4*M, 2*M:3*M] = +(GAMMA - 1.0) * Tbar * s_mn * I
    A[3*M:4*M, 3*M:4*M] = -M_c * D + (GAMMA * mu / PR) * (D2 - (s_mn ** 2) * I)
    for idx in (M, 2 * M, 3 * M):
        A[idx, :] = 0.0; B[idx, :] = 0.0
    A[M, 0] = M_c; A[M, M] = 1.0; A[2 * M, 2 * M] = 1.0
    A[3 * M, 0] = -(GAMMA - 1.0) * Tbar; A[3 * M, 3 * M] = 1.0
    A[2 * M - 1, :] = 0.0; B[2 * M - 1, :] = 0.0
    A[2 * M - 1, 2 * M - 1] = 1.0; A[2 * M - 1, 4 * M - 1] = -0.5 * M_c * GAMMA
    if mu > 0.0:
        A[3 * M - 1, :] = 0.0; B[3 * M - 1, :] = 0.0; A[3 * M - 1, 2 * M:3 * M] = D[M - 1, :]
        A[4 * M - 1, :] = 0.0; B[4 * M - 1, :] = 0.0; A[4 * M - 1, 3 * M:4 * M] = D[M - 1, :]
    vals = eig(A, B, right=False)
    vals = vals[np.isfinite(vals) & (np.abs(vals) < 50.0) & (vals.imag > 0.5 * s_mn) & (vals.imag < 1.5 * s_mn) & (vals.real > -0.5) & (vals.real < 0.1)]
    return complex(vals[np.argmin(np.abs(vals.imag - s_mn))])


def run_0d_chug_ode(psi: float, A_0: float, n_p: float = 0.34, omega_hp: float = 0.50,
                    kappa_nl: float = KAPPA_NL, feed_nl: bool = True, check_valve: bool = True,
                    M_c: float = 0.12, t_end: float = 140.0, dt: float = 0.01) -> dict:
    """Parameter-free 0D lumped nonlinear bulk-chugging ODE matching the 3D chamber's
    Crocco-Cheng check-valve feed ODE + Erlang-4 high-pass cubic flame + nozzle bulk outflow."""
    p_rel = A_0 / P_BAR
    f = np.full(5, M_c, dtype=float); fp = np.zeros(5, dtype=float)
    inv_ts = 4.0 / TAU_BAR; inv_tf = 4.0 / TAU_F_DEF
    n_steps = int(round(t_end / dt))
    ts = []; ps = []

    def eval_rhs(pr_r, fs, fps):
        p_dim = pr_r * P_BAR
        m_cur = max(0.0, fs[0]) if check_valve else fs[0]
        m_res = (0.5 * ((m_cur * abs(m_cur)) / M_c - M_c)) if feed_nl else (m_cur - M_c)
        rhs_m0 = (-m_res - (M_c / (2.0 * psi)) * pr_r) / TAU_INJ_DEF
        if check_valve and m_cur <= 0.0 and rhs_m0 < 0.0:
            rhs_m0 = 0.0
        df = np.empty(5)
        df[0] = rhs_m0
        df[1] = (m_cur - fs[1]) * inv_tf; df[2] = (fs[1] - fs[2]) * inv_tf
        df[3] = (fs[2] - fs[3]) * inv_tf; df[4] = (fs[3] - fs[4]) * inv_tf
        m_in = max(fs[4], 0.0) if check_valve else fs[4]

        dfp = np.empty(5)
        dfp[0] = omega_hp * (p_dim - fps[0])
        dfp[1] = ((p_dim - fps[0]) - fps[1]) * inv_ts
        dfp[2] = (fps[1] - fps[2]) * inv_ts; dfp[3] = (fps[2] - fps[3]) * inv_ts; dfp[4] = (fps[3] - fps[4]) * inv_ts
        q_eff = n_p * phi_flame(fps[4], kappa_nl=kappa_nl)
        dp_dim = (GAMMA * P_BAR / L_A) * (m_in - M_c) - (0.5 * (GAMMA + 1.0) * M_c / L_A) * p_dim + (1.0 / L_A) * q_eff
        return dp_dim / P_BAR, df, dfp

    for step in range(n_steps):
        if step % 10 == 0:
            ts.append(step * dt); ps.append(p_rel * 100.0)
        k1p, k1f, k1fp = eval_rhs(p_rel, f, fp)
        k2p, k2f, k2fp = eval_rhs(p_rel + dt * k1p, f + dt * k1f, fp + dt * k1fp)
        p_rel += 0.5 * dt * (k1p + k2p); f += 0.5 * dt * (k1f + k2f); fp += 0.5 * dt * (k1fp + k2fp)
    ts = np.array(ts); ps = np.array(ps); late = ts >= 0.75 * t_end
    return {
        "p_peak_late_pct": float(np.max(np.abs(ps[late]))),
        "p_end_pct": float(np.max(np.abs(ps[-100:]))),
        "triggered": bool(np.max(np.abs(ps[late])) > 1.5),
    }


def compute_noise_projection_bias() -> dict:
    """Exact axial & modal forcing-variance projection ratio of the 6-mode flame-sheet noise
    basis into 1T1L vs. bulk k=0 (Peer Review #15 C2 quantification)."""
    x = np.linspace(0.0, L_A, 10000)
    wf = np.exp(-0.5 * ((x - X_F) / SIG_F) ** 2)
    wf /= float(np.trapezoid(wf, x))
    c_k0 = float(np.trapezoid(wf * (1.0 / np.sqrt(L_A)), x)) ** 2
    c_1l = float(np.trapezoid(wf * (np.sqrt(2.0 / L_A) * np.cos(np.pi * x / L_A)), x)) ** 2
    axial_ratio = c_1l / c_k0
    # Two m=1 spatial patterns (cos, sin) vs. one m=0 uniform pattern -> 2 * axial_ratio
    total_ratio_1t1l_vs_k0 = 2.0 * axial_ratio
    return {
        "axial_proj_sq_k0": c_k0, "axial_proj_sq_1l": c_1l,
        "axial_ratio_1l_vs_k0": axial_ratio,
        "total_variance_ratio_1t1l_vs_k0": total_ratio_1t1l_vs_k0,
    }


# ---------------------------------------------------------------------------
# 2. Stretched 3D Geometry & Exact Metric Helpers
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


def phi_flame(q: np.ndarray, kappa_nl: float = KAPPA_NL) -> np.ndarray:
    if kappa_nl <= 0.0:
        return q
    x = q / Q_S
    return Q_S * np.tanh(x + kappa_nl * (x ** 3))


def hllc_3d(rL, vnL, vt1L, vt2L, pL, rR, vnR, vt1R, vt2R, pR) -> np.ndarray:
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
    return np.where(sL >= 0.0, FL, np.where(sS >= 0.0, FsL, np.where(sR >= 0.0, FsR, FR)))


def inlet_choked_3d(rho_i, ux_i, p_i, m_in: float, m_port: np.ndarray | None = None):
    c_i = np.sqrt(GAMMA * p_i / rho_i)
    Jm = ux_i - (2.0 / (GAMMA - 1.0)) * c_i
    c_g = np.maximum(c_i.copy(), 0.2)
    a_exp = 2.0 / (GAMMA - 1.0)
    m_tgt = m_in if m_port is None else (m_in - m_port)
    for _ in range(7):
        u_g = Jm + a_exp * c_g
        f = (c_g ** a_exp) * u_g - m_tgt
        df = a_exp * (c_g ** (a_exp - 1.0)) * u_g + (c_g ** a_exp) * a_exp
        c_g = np.maximum(c_g - f / np.where(np.abs(df) > 1e-12, df, 1e-12), 0.15)
    ux_g = Jm + a_exp * c_g; rho_g = c_g ** a_exp; p_g = P_BAR * (rho_g ** GAMMA)
    return rho_g, ux_g, np.zeros_like(ux_g), np.zeros_like(ux_g), p_g


def outlet_mc_choked_3d(rho_i, ux_i, ur_i, ut_i, p_i, M_c: float):
    c_i = np.sqrt(GAMMA * p_i / rho_i)
    Jp = ux_i + (2.0 / (GAMMA - 1.0)) * c_i
    c_g = np.maximum(Jp / (M_c + 2.0 / (GAMMA - 1.0)), 0.15)
    ux_g = M_c * c_g; rat = c_g / np.maximum(c_i, 1e-10)
    rho_g = rho_i * (rat ** (2.0 / (GAMMA - 1.0))); p_g = p_i * (rat ** (2.0 * GAMMA / (GAMMA - 1.0)))
    return rho_g, ux_g, ur_i.copy(), ut_i.copy(), p_g


def build_3d_geom(
    nx: int, nr: int, nth: int, M_c: float = 0.12, L_n: float = 0.60, L_d: float = 0.45,
    mode: str = "straight", x_stretch: float = 0.0, eta_stretch: float = 0.0,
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
    eta_Rp_c = dRm[:, None] * etac[None, :]; eta_Rp_xf = dRf[:, None] * etac[None, :]; eta_Rp_ef = dRm[:, None] * etaf[None, :]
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
        "eta_Rp_c": eta_Rp_c[:, :, None], "eta_Rp_xf": eta_Rp_xf[:, :, None], "eta_Rp_ef": eta_Rp_ef[:, :, None],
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


# ---------------------------------------------------------------------------
# 3. Steady Base Solvers
# ---------------------------------------------------------------------------

def relax_axi_3d_bell_base(
    nx: int, nr: int, M_c: float = 0.12, L_n: float = 0.60, L_d: float = 0.45,
    Re: float = 500.0, eta_stretch: float = 0.0, outer_wall_noslip: bool = False,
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
    mu = 0.0 if not np.isfinite(Re) else (1.0 / Re)
    k_th = 0.0 if not np.isfinite(Re) else (GAMMA / (PR * (GAMMA - 1.0) * Re))

    A_t = 1.0 / isentropic_area_ratio(M_c); x_t = L_A + L_n
    M1d = np.array([
        1.0 if Rm[i] ** 2 / A_t <= 1.0 + 1e-14 else (
            brentq(lambda mm: isentropic_area_ratio(mm) - Rm[i] ** 2 / A_t, 1e-6, 1.0 - 1e-12)
            if xc[i] < x_t else
            brentq(lambda mm: isentropic_area_ratio(mm) - Rm[i] ** 2 / A_t, 1.0 + 1e-12, 12.0)
        ) for i in range(nx)
    ])
    fac_c = 1.0 + 0.5 * (GAMMA - 1.0) * M_c * M_c
    T1d = fac_c / (1.0 + 0.5 * (GAMMA - 1.0) * M1d * M1d)
    r1d = T1d ** (1.0 / (GAMMA - 1.0)); p1d = P_BAR * (T1d ** (GAMMA / (GAMMA - 1.0))); u1d = M1d * np.sqrt(T1d)
    r = np.broadcast_to(r1d[:, None], (nx, nr)).copy()
    u = np.broadcast_to(u1d[:, None], (nx, nr)).copy()
    v = np.zeros((nx, nr)); pr = np.broadcast_to(p1d[:, None], (nx, nr)).copy()
    Q = np.stack([V * r, V * r * u, V * r * v, np.zeros_like(V), V * (pr / (GAMMA - 1.0) + 0.5 * r * (u * u + v * v))], axis=0)
    dr_span = Rm[:, None] * deta_span[None, :]; dr_f = Rm[:, None] * deta_f[None, :]
    dn_wall = 0.5 * Rm * deta_c[-1] * nre[:, -1]

    def rhs_axi(Qs):
        r_s = np.maximum(Qs[0] / V, 1e-10); u_s = Qs[1] / (V * r_s); v_s = Qs[2] / (V * r_s)
        pr_s = np.maximum((GAMMA - 1.0) * (Qs[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s)), 1e-10)
        P = np.stack([r_s, u_s, v_s, np.zeros_like(r_s), pr_s], axis=0)
        Px = np.empty((5, nx + 4, nr)); Px[:, 2:-2] = P
        ri, ui, vi, wi, pi = inlet_choked_3d(r_s[0], u_s[0], pr_s[0], M_c)
        for k in (0, 1):
            Px[0, k] = ri; Px[1, k] = ui; Px[2, k] = vi; Px[3, k] = wi; Px[4, k] = pi
        Px[:, -2] = P[:, -1]; Px[:, -1] = P[:, -1]
        PLx, PRx = _nonuniform_muscl_x(Px, dx_c, dx_f, periodic=False)
        Fx = hllc_3d(np.maximum(PLx[0], 1e-10), PLx[1], PLx[2], PLx[3], np.maximum(PLx[4], 1e-10),
                     np.maximum(PRx[0], 1e-10), PRx[1], PRx[2], PRx[3], np.maximum(PRx[4], 1e-10))
        FxQ = np.stack([Sx * Fx[0], Sx * Fx[1], Sx * Fx[2], np.zeros_like(Sx), Sx * Fx[4]], axis=0)

        Pe = np.empty((5, nx, nr + 4)); Pe[:, :, 2:-2] = P
        Pe[:, :, 1] = P[:, :, 0]; Pe[2, :, 1] *= -1.0; Pe[:, :, 0] = P[:, :, 1]; Pe[2, :, 0] *= -1.0
        Pe[:, :, nr + 2] = P[:, :, nr - 1]; Pe[:, :, nr + 3] = P[:, :, nr - 1]
        PLe, PRe = _nonuniform_muscl_e(Pe, deta_c, deta_f)
        vnL = nxe * PLe[1] + nre * PLe[2]; vt1L = -nre * PLe[1] + nxe * PLe[2]
        vnR = nxe * PRe[1] + nre * PRe[2]; vt1R = -nre * PRe[1] + nxe * PRe[2]
        vnR[:, -1] = -vnL[:, -1]; vt1R[:, -1] = vt1L[:, -1]
        PRe[0, :, -1] = PLe[0, :, -1]; PRe[4, :, -1] = PLe[4, :, -1]
        Fe_n = hllc_3d(np.maximum(PLe[0], 1e-10), vnL, vt1L, PLe[3], np.maximum(PLe[4], 1e-10),
                       np.maximum(PRe[0], 1e-10), vnR, vt1R, PRe[3], np.maximum(PRe[4], 1e-10))
        FeQ = np.stack([Sm * Fe_n[0], Sm * (nxe * Fe_n[1] - nre * Fe_n[2]), Sm * (nre * Fe_n[1] + nxe * Fe_n[2]),
                        np.zeros_like(Sm), Sm * Fe_n[4]], axis=0)
        FeQ[:, :, 0] = 0.0
        res = -(FxQ[:, 1:] - FxQ[:, :-1]) - (FeQ[:, :, 1:] - FeQ[:, :, :-1])
        res[2] += pr_s * hoop

        if mu > 0.0:
            u_x = Px[1, 1:-1]; v_x = Px[2, 1:-1]; T_x = Px[4, 1:-1] / np.maximum(Px[0, 1:-1], 1e-10)
            u_e = Pe[1, :, 1:-1].copy(); v_e = Pe[2, :, 1:-1].copy()
            T_e = Pe[4, :, 1:-1] / np.maximum(Pe[0, :, 1:-1], 1e-10)
            if outer_wall_noslip:
                u_e[:, -1] = -u_s[:, -1]; v_e[:, -1] = -v_s[:, -1]
            du_dr_c = (u_e[:, 2:] - u_e[:, :-2]) / dr_span; dv_dr_c = (v_e[:, 2:] - v_e[:, :-2]) / dr_span
            dT_dr_c = (T_e[:, 2:] - T_e[:, :-2]) / dr_span
            du_dx_c = (u_x[2:] - u_x[:-2]) / dx_span[:, None] - eta_Rp_c * du_dr_c
            dv_dx_c = (v_x[2:] - v_x[:-2]) / dx_span[:, None] - eta_Rp_c * dv_dr_c
            dT_dx_c = (T_x[2:] - T_x[:-2]) / dx_span[:, None] - eta_Rp_c * dT_dr_c
            def avg_x(a):
                o = np.empty((nx + 1, nr)); o[1:-1] = wL_xf[1:-1] * a[:-1] + wR_xf[1:-1] * a[1:]
                o[0] = a[0]; o[-1] = a[-1]; return o
            du_dr_xf = avg_x(du_dr_c); dv_dr_xf = avg_x(dv_dr_c); dT_dr_xf = avg_x(dT_dr_c)
            du_dx_f = (u_x[1:] - u_x[:-1]) / dx_f[:, None] - eta_Rp_xf * du_dr_xf
            dv_dx_f = (v_x[1:] - v_x[:-1]) / dx_f[:, None] - eta_Rp_xf * dv_dr_xf
            dT_dx_f = (T_x[1:] - T_x[:-1]) / dx_f[:, None] - eta_Rp_xf * dT_dr_xf
            div_r_xf = avg_x(dv_dr_c + v_s / rb)
            uf_x = wL_xf * u_x[:-1] + wR_xf * u_x[1:]; vf_x = wL_xf * v_x[:-1] + wR_xf * v_x[1:]
            txx_xf = mu * ((4.0 / 3.0) * du_dx_f - (2.0 / 3.0) * div_r_xf)
            txr_xf = mu * (du_dr_xf + dv_dx_f); qx_xf = -k_th * dT_dx_f
            res[1] += Sx[1:] * txx_xf[1:] - Sx[:-1] * txx_xf[:-1]
            res[2] += Sx[1:] * txr_xf[1:] - Sx[:-1] * txr_xf[:-1]
            VFe = Sx * (uf_x * txx_xf + vf_x * txr_xf - qx_xf)
            res[4] += VFe[1:] - VFe[:-1]

            du_dr_ef = (u_e[:, 1:] - u_e[:, :-1]) / dr_f; dv_dr_ef = (v_e[:, 1:] - v_e[:, :-1]) / dr_f
            dT_dr_ef = (T_e[:, 1:] - T_e[:, :-1]) / dr_f
            du_dx_ef = np.zeros((nx, nr + 1)); dv_dx_ef = np.zeros((nx, nr + 1)); dT_dx_ef = np.zeros((nx, nr + 1))
            du_dx_ef[:, 1:-1] = wL_ef[:, 1:-1] * du_dx_c[:, :-1] + wR_ef[:, 1:-1] * du_dx_c[:, 1:]
            dv_dx_ef[:, 1:-1] = wL_ef[:, 1:-1] * dv_dx_c[:, :-1] + wR_ef[:, 1:-1] * dv_dx_c[:, 1:]
            dT_dx_ef[:, 1:-1] = wL_ef[:, 1:-1] * dT_dx_c[:, :-1] + wR_ef[:, 1:-1] * dT_dx_c[:, 1:]
            vf_e = wL_ef * v_e[:, :-1] + wR_ef * v_e[:, 1:]; uf_e = wL_ef * u_e[:, :-1] + wR_ef * u_e[:, 1:]
            vr_over_r_ef = np.where(r_ef > 1e-12, vf_e / np.where(r_ef > 1e-12, r_ef, 1.0), 0.0)
            txx_ef = mu * ((4.0 / 3.0) * du_dx_ef - (2.0 / 3.0) * (dv_dr_ef + vr_over_r_ef))
            trr_ef = mu * ((4.0 / 3.0) * dv_dr_ef - (2.0 / 3.0) * (du_dx_ef + vr_over_r_ef))
            txr_ef = mu * (du_dr_ef + dv_dx_ef); qx_ef = -k_th * dT_dx_ef; qr_ef = -k_th * dT_dr_ef
            vx_ef = Sm * (nxe * txx_ef + nre * txr_ef); vr_ef = Sm * (nxe * txr_ef + nre * trr_ef)
            ve_ef = Sm * (uf_e * (nxe * txx_ef + nre * txr_ef) + vf_e * (nxe * txr_ef + nre * trr_ef) - (nxe * qx_ef + nre * qr_ef))
            vx_ef[:, 0] = 0.0; vr_ef[:, 0] = 0.0; ve_ef[:, 0] = 0.0
            if outer_wall_noslip:
                fxw, frw, _ = _outer_wall_noslip_fluxes(mu, u_s[:, -1], v_s[:, -1], np.zeros(nx), Sm[:, -1], nxe[:, -1], nre[:, -1], r_ef[:, -1], dn_wall)
                vx_ef[:, -1] = fxw; vr_ef[:, -1] = frw; ve_ef[:, -1] = 0.0
            else:
                vx_ef[:, -1] = 0.0; vr_ef[:, -1] = 0.0; ve_ef[:, -1] = 0.0
            res[1] += vx_ef[:, 1:] - vx_ef[:, :-1]; res[2] += vr_ef[:, 1:] - vr_ef[:, :-1]; res[4] += ve_ef[:, 1:] - ve_ef[:, :-1]
            res[2] -= mu * ((4.0 / 3.0) * (v_s / rb) - (2.0 / 3.0) * (du_dx_c + dv_dr_c)) * hoop
        return res

    dr_eff = deta_c[None, :] * Rm[:, None]; last_rhs = 1.0
    for it in range(1, max_iter + 1):
        r_s = np.maximum(Q[0] / V, 1e-10); u_s = Q[1] / (V * r_s); v_s = Q[2] / (V * r_s)
        pr_s = np.maximum((GAMMA - 1.0) * (Q[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s)), 1e-10)
        c_s = np.sqrt(GAMMA * pr_s / r_s)
        inv_dt = ((np.abs(u_s) + c_s) / dx_c[:, None] + (np.abs(v_s) + c_s) / dr_eff) / 0.25
        if mu > 0.0:
            nu_eff = max(4.0 / 3.0, GAMMA / PR) * mu / r_s
            inv_dt = inv_dt + nu_eff * (1.0 / (dx_c[:, None] ** 2) + 1.0 / (dr_eff ** 2)) / 0.36
        dt_loc = 1.0 / inv_dt
        k1 = rhs_axi(Q); Q1 = Q + dt_loc * k1; k2 = rhs_axi(Q1); Q = 0.5 * (Q + Q1 + dt_loc * k2)
        if it % 250 == 0:
            last_rhs = float(np.max(np.abs(k1 / V)))
            if last_rhs < tol:
                break

    r_s = Q[0] / V; u_s = Q[1] / (V * r_s); v_s = Q[2] / (V * r_s)
    pr_s = (GAMMA - 1.0) * (Q[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s))
    c_s = np.sqrt(GAMMA * pr_s / r_s); M2d = np.sqrt(u_s * u_s + v_s * v_s) / c_s
    it_t = int(np.argmin(np.abs(xc - x_t))); ix_mid = int(np.argmin(np.abs(xc - 0.75)))
    u_core = float(u_s[ix_mid, 0]); dr_prof = g["deta_c"] * Rm[ix_mid]
    delta_star_mid = float(np.sum((1.0 - np.clip(u_s[ix_mid] / max(u_core, 1e-8), 0.0, 2.0)) * dr_prof))
    return {
        "prim_axi": np.stack([r_s, u_s, v_s, np.zeros_like(r_s), pr_s], axis=0),
        "rhs_max": last_rhs, "iters": it,
        "M_throat_center": float(M2d[it_t, 0]), "M_throat_wall_cell": float(M2d[it_t, -1]),
        "M_exit_center": float(M2d[-1, 0]), "M_exit_wall_cell": float(M2d[-1, -1]),
        "delta_star_mid": delta_star_mid,
        "u_mid_prof": u_s[ix_mid].copy(), "etac": g["etac"].copy(),
        "M_throat_prof": M2d[it_t].copy(), "M_exit_prof": M2d[-1].copy(),
    }


def relax_3d_noslip_wake_lts(
    nx: int, nr: int, nth: int, M_c: float = 0.12, L_n: float = 0.60, L_d: float = 0.45,
    mode: str = "bell_smooth", Re: float = 500.0, eta_stretch: float = 0.0,
    n_baffles: int = 5, L_b: float = 0.45, r_b: float = 0.42,
    outer_wall_noslip: bool = False, prim_axi_base: np.ndarray | None = None,
    max_iter: int = 45000, tol: float = 1e-9,
) -> dict:
    assert nth % n_baffles == 0
    nth_s = nth // n_baffles; assert nth_s % 2 == 0
    g = build_3d_geom(nx, nr, nth, M_c=M_c, L_n=L_n, L_d=L_d, mode=mode, eta_stretch=eta_stretch)
    V = g["V"]; rb = g["r_bar"]; Sx = g["Sx"]; r_xf = g["r_xf"]
    Sm = g["Sm"]; nxe = g["nxe"]; nre = g["nre"]; r_ef = g["r_ef"]
    S_th = g["S_th"]; r_thf = g["r_thf"]; hoop = g["hoop"]
    eta_Rp_c = g["eta_Rp_c"]; eta_Rp_xf = g["eta_Rp_xf"]; xc, etac = g["xc"], g["etac"]
    dx_c, dx_f, dx_span = g["dx_c"], g["dx_f"], g["dx_span"]
    deta_c, deta_f, deta_span = g["deta_c"], g["deta_f"], g["deta_span"]
    wL_xf, wR_xf = g["wL_xf"][:, None, None], g["wR_xf"][:, None, None]
    wL_ef, wR_ef = g["wL_ef"][None, :, None], g["wR_ef"][None, :, None]
    dth = g["dth"]; mu = 1.0 / Re; k_th = GAMMA / (PR * (GAMMA - 1.0) * Re)

    b_xr = (xc <= L_b)[:, None] & (etac >= r_b)[None, :]
    b_face = np.zeros((nx, nr, nth_s + 1), dtype=bool); b_face[b_xr, 0] = True; b_face[b_xr, nth_s] = True
    b_slp = np.zeros((nx, nr, nth_s + 2), dtype=bool)
    b_slp[b_xr, 0] = True; b_slp[b_xr, 1] = True; b_slp[b_xr, nth_s] = True; b_slp[b_xr, nth_s + 1] = True
    P0 = np.broadcast_to(prim_axi_base[:, :, :, None], (5, nx, nr, nth_s)).copy() if prim_axi_base is not None else np.zeros((5, nx, nr, nth_s))
    if prim_axi_base is None:
        P0[0] = RHO_BAR; P0[1] = M_c; P0[4] = P_BAR

    def to_Q(r_s, u_s, v_s, w_s, p_s):
        return np.stack([V * r_s, V * r_s * u_s, V * r_s * v_s, V * rb * r_s * w_s, V * (p_s / (GAMMA - 1.0) + 0.5 * r_s * (u_s * u_s + v_s * v_s + w_s * w_s))], axis=0)

    def from_Q(Qs):
        r_s = np.maximum(Qs[0] / V, 1e-10); u_s = Qs[1] / (V * r_s); v_s = Qs[2] / (V * r_s); w_s = Qs[3] / (V * rb * r_s)
        p_s = np.maximum((GAMMA - 1.0) * (Qs[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s + w_s * w_s)), 1e-10)
        return r_s, u_s, v_s, w_s, p_s, np.sqrt(GAMMA * p_s / r_s)

    Q = to_Q(P0[0], P0[1], P0[2], P0[3], P0[4])
    dr_span = g["Rm"][:, None, None] * deta_span[None, :, None]; dr_f = g["Rm"][:, None, None] * deta_f[None, :, None]
    dn_wall = (0.5 * g["Rm"] * deta_c[-1])[:, None] * nre[:, -1, :]

    def rhs_sec(Qs):
        r_s, u_s, v_s, w_s, p_s, _ = from_Q(Qs)
        P = np.stack([r_s, u_s, v_s, w_s, p_s], axis=0)
        Px = np.empty((5, nx + 4, nr, nth_s)); Px[:, 2:-2] = P
        ri, ui, vi, wi, pi = inlet_choked_3d(r_s[0], u_s[0], p_s[0], M_c)
        for k in (0, 1):
            Px[0, k] = ri; Px[1, k] = ui; Px[2, k] = vi; Px[3, k] = wi; Px[4, k] = pi
        Px[:, -2] = P[:, -1]; Px[:, -1] = P[:, -1]
        PLx, PRx = _nonuniform_muscl_x(Px, dx_c, dx_f, periodic=False)
        Fx = hllc_3d(np.maximum(PLx[0], 1e-10), PLx[1], PLx[2], PLx[3], np.maximum(PLx[4], 1e-10),
                     np.maximum(PRx[0], 1e-10), PRx[1], PRx[2], PRx[3], np.maximum(PRx[4], 1e-10))
        FxQ = np.stack([Sx * Fx[0], Sx * Fx[1], Sx * Fx[2], Sx * r_xf * Fx[3], Sx * Fx[4]], axis=0)

        Pe = np.empty((5, nx, nr + 4, nth_s)); Pe[:, :, 2:-2] = P
        opp = np.roll(P[:, :, 0:2, :], nth_s // 2, axis=3)
        Pe[:, :, 1] = opp[:, :, 0]; Pe[2:4, :, 1] *= -1.0; Pe[:, :, 0] = opp[:, :, 1]; Pe[2:4, :, 0] *= -1.0
        Pe[:, :, nr + 2] = P[:, :, nr - 1]; Pe[:, :, nr + 3] = P[:, :, nr - 1]
        PLe, PRe = _nonuniform_muscl_e(Pe, deta_c, deta_f)
        vnL = nxe * PLe[1] + nre * PLe[2]; vt1L = -nre * PLe[1] + nxe * PLe[2]
        vnR = nxe * PRe[1] + nre * PRe[2]; vt1R = -nre * PRe[1] + nxe * PRe[2]
        vnR[:, -1] = -vnL[:, -1]; vt1R[:, -1] = vt1L[:, -1]
        PRe[0, :, -1] = PLe[0, :, -1]; PRe[3, :, -1] = PLe[3, :, -1]; PRe[4, :, -1] = PLe[4, :, -1]
        Fe_n = hllc_3d(np.maximum(PLe[0], 1e-10), vnL, vt1L, PLe[3], np.maximum(PLe[4], 1e-10),
                       np.maximum(PRe[0], 1e-10), vnR, vt1R, PRe[3], np.maximum(PRe[4], 1e-10))
        FeQ = np.stack([Sm * Fe_n[0], Sm * (nxe * Fe_n[1] - nre * Fe_n[2]), Sm * (nre * Fe_n[1] + nxe * Fe_n[2]),
                        Sm * r_ef * Fe_n[3], Sm * Fe_n[4]], axis=0)
        FeQ[:, :, 0] = 0.0

        Pt = np.concatenate([P[:, :, :, -2:], P, P[:, :, :, :2]], axis=3)
        st = np.where(b_slp[None, :, :, :], 0.0, van_leer(Pt[:, :, :, 1:-1] - Pt[:, :, :, :-2], Pt[:, :, :, 2:] - Pt[:, :, :, 1:-1]))
        PLt = Pt[:, :, :, 1:-2] + 0.5 * st[:, :, :, :-1]; PRt = Pt[:, :, :, 2:-1] - 0.5 * st[:, :, :, 1:]
        Gt = hllc_3d(np.maximum(PLt[0], 1e-10), PLt[3], PLt[1], PLt[2], np.maximum(PLt[4], 1e-10),
                     np.maximum(PRt[0], 1e-10), PRt[3], PRt[1], PRt[2], np.maximum(PRt[4], 1e-10))
        GtQ_L = np.stack([S_th * Gt[0], S_th * Gt[2], S_th * Gt[3], S_th * r_thf * Gt[1], S_th * Gt[4]], axis=0)
        GtQ_R = GtQ_L.copy()
        GL_b = hllc_3d(np.maximum(PLt[0], 1e-10), PLt[3], PLt[1], PLt[2], np.maximum(PLt[4], 1e-10),
                       np.maximum(PLt[0], 1e-10), -PLt[3], PLt[1], PLt[2], np.maximum(PLt[4], 1e-10))
        GR_b = hllc_3d(np.maximum(PRt[0], 1e-10), -PRt[3], PRt[1], PRt[2], np.maximum(PRt[4], 1e-10),
                       np.maximum(PRt[0], 1e-10), PRt[3], PRt[1], PRt[2], np.maximum(PRt[4], 1e-10))
        m3 = b_face[None, :, :, :]
        GtQ_L = np.where(m3, np.stack([0.0 * S_th * GL_b[0], S_th * GL_b[2], S_th * GL_b[3], S_th * r_thf * GL_b[1], 0.0 * S_th * GL_b[4]], axis=0), GtQ_L)
        GtQ_R = np.where(m3, np.stack([0.0 * S_th * GR_b[0], S_th * GR_b[2], S_th * GR_b[3], S_th * r_thf * GR_b[1], 0.0 * S_th * GR_b[4]], axis=0), GtQ_R)
        res = -(FxQ[:, 1:] - FxQ[:, :-1]) - (FeQ[:, :, 1:] - FeQ[:, :, :-1]) - (GtQ_L[:, :, :, 1:] - GtQ_R[:, :, :, :-1])
        res[2] += (p_s + r_s * w_s * w_s) * hoop

        u_x = Px[1, 1:-1]; v_x = Px[2, 1:-1]; w_x = Px[3, 1:-1]; T_x = Px[4, 1:-1] / np.maximum(Px[0, 1:-1], 1e-10)
        u_e = Pe[1, :, 1:-1].copy(); v_e = Pe[2, :, 1:-1].copy(); w_e = Pe[3, :, 1:-1].copy()
        T_e = Pe[4, :, 1:-1] / np.maximum(Pe[0, :, 1:-1], 1e-10)
        if outer_wall_noslip:
            u_e[:, -1] = -u_s[:, -1]; v_e[:, -1] = -v_s[:, -1]; w_e[:, -1] = -w_s[:, -1]
        u_t = Pt[1, :, :, 1:-1]; v_t = Pt[2, :, :, 1:-1]; w_t = Pt[3, :, :, 1:-1]; T_t = Pt[4, :, :, 1:-1] / np.maximum(Pt[0, :, :, 1:-1], 1e-10)
        du_dr_c = (u_e[:, 2:] - u_e[:, :-2]) / dr_span; dv_dr_c = (v_e[:, 2:] - v_e[:, :-2]) / dr_span
        dw_dr_c = (w_e[:, 2:] - w_e[:, :-2]) / dr_span; dT_dr_c = (T_e[:, 2:] - T_e[:, :-2]) / dr_span
        du_dx_c = (u_x[2:] - u_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * du_dr_c
        dv_dx_c = (v_x[2:] - v_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * dv_dr_c
        dw_dx_c = (w_x[2:] - w_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * dw_dr_c
        dT_dx_c = (T_x[2:] - T_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * dT_dr_c
        du_dt_c = (u_t[:, :, 2:] - u_t[:, :, :-2]) / (2.0 * dth); dv_dt_c = (v_t[:, :, 2:] - v_t[:, :, :-2]) / (2.0 * dth)
        dw_dt_c = (w_t[:, :, 2:] - w_t[:, :, :-2]) / (2.0 * dth)
        mL_b = b_face[:, :, :-1]; mR_b = b_face[:, :, 1:]
        du_dt_c = np.where(mL_b, (u_t[:, :, 2:] - u_t[:, :, 1:-1]) / dth, np.where(mR_b, (u_t[:, :, 1:-1] - u_t[:, :, :-2]) / dth, du_dt_c))
        dv_dt_c = np.where(mL_b, (v_t[:, :, 2:] - v_t[:, :, 1:-1]) / dth, np.where(mR_b, (v_t[:, :, 1:-1] - v_t[:, :, :-2]) / dth, dv_dt_c))
        dw_dt_c = np.where(mL_b, (w_t[:, :, 2:] + w_t[:, :, 1:-1]) / (2.0 * dth), np.where(mR_b, -(w_t[:, :, 1:-1] + w_t[:, :, :-2]) / (2.0 * dth), dw_dt_c))

        def avg_x(a):
            o = np.empty((nx + 1, nr, nth_s)); o[1:-1] = wL_xf[1:-1] * a[:-1] + wR_xf[1:-1] * a[1:]
            o[0] = a[0]; o[-1] = a[-1]; return o
        du_dr_xf = avg_x(du_dr_c); dv_dr_xf = avg_x(dv_dr_c); dw_dr_xf = avg_x(dw_dr_c); dT_dr_xf = avg_x(dT_dr_c)
        du_dx_f = (u_x[1:] - u_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * du_dr_xf
        dv_dx_f = (v_x[1:] - v_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dv_dr_xf
        dw_dx_f = (w_x[1:] - w_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dw_dr_xf
        dT_dx_f = (T_x[1:] - T_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dT_dr_xf
        div_perp_xf = avg_x(dv_dr_c + (v_s + dw_dt_c) / rb); du_dt_xf = avg_x(du_dt_c)
        uf_x = wL_xf * u_x[:-1] + wR_xf * u_x[1:]; vf_x = wL_xf * v_x[:-1] + wR_xf * v_x[1:]; wf_x = wL_xf * w_x[:-1] + wR_xf * w_x[1:]
        txx_xf = mu * ((4.0 / 3.0) * du_dx_f - (2.0 / 3.0) * div_perp_xf); txr_xf = mu * (du_dr_xf + dv_dx_f)
        txt_xf = mu * (du_dt_xf / r_xf + dw_dx_f); qx_xf = -k_th * dT_dx_f
        res[1] += Sx[1:] * txx_xf[1:] - Sx[:-1] * txx_xf[:-1]; res[2] += Sx[1:] * txr_xf[1:] - Sx[:-1] * txr_xf[:-1]
        res[3] += (Sx * r_xf * txt_xf)[1:] - (Sx * r_xf * txt_xf)[:-1]
        VFe = Sx * (uf_x * txx_xf + vf_x * txr_xf + wf_x * txt_xf - qx_xf); res[4] += VFe[1:] - VFe[:-1]

        du_dr_ef = (u_e[:, 1:] - u_e[:, :-1]) / dr_f; dv_dr_ef = (v_e[:, 1:] - v_e[:, :-1]) / dr_f
        dw_dr_ef = (w_e[:, 1:] - w_e[:, :-1]) / dr_f; dT_dr_ef = (T_e[:, 1:] - T_e[:, :-1]) / dr_f
        def avg_e(a):
            o = np.zeros((nx, nr + 1, nth_s)); o[:, 1:-1] = wL_ef[:, 1:-1] * a[:, :-1] + wR_ef[:, 1:-1] * a[:, 1:]; return o
        du_dx_ef = avg_e(du_dx_c); dv_dx_ef = avg_e(dv_dx_c); dw_dx_ef = avg_e(dw_dx_c); dT_dx_ef = avg_e(dT_dx_c)
        du_dt_ef = avg_e(du_dt_c); dv_dt_ef = avg_e(dv_dt_c); dw_dt_ef = avg_e(dw_dt_c)
        uf_e = wL_ef * u_e[:, :-1] + wR_ef * u_e[:, 1:]; vf_e = wL_ef * v_e[:, :-1] + wR_ef * v_e[:, 1:]; wf_e = wL_ef * w_e[:, :-1] + wR_ef * w_e[:, 1:]
        inv_ref = np.where(r_ef > 1e-12, 1.0 / np.where(r_ef > 1e-12, r_ef, 1.0), 0.0)
        div_ef = du_dx_ef + dv_dr_ef + (vf_e + dw_dt_ef) * inv_ref
        txx_ef = mu * (2.0 * du_dx_ef - (2.0 / 3.0) * div_ef); trr_ef = mu * (2.0 * dv_dr_ef - (2.0 / 3.0) * div_ef)
        txr_ef = mu * (du_dr_ef + dv_dx_ef); txt_ef = mu * (du_dt_ef * inv_ref + dw_dx_ef); trt_ef = mu * (dw_dr_ef - wf_e * inv_ref + dv_dt_ef * inv_ref)
        qx_ef = -k_th * dT_dx_ef; qr_ef = -k_th * dT_dr_ef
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

        du_dt_tf = (u_t[:, :, 1:] - u_t[:, :, :-1]) / dth; dv_dt_tf = (v_t[:, :, 1:] - v_t[:, :, :-1]) / dth
        dw_dt_tf = (w_t[:, :, 1:] - w_t[:, :, :-1]) / dth; dT_dt_tf = (T_t[:, :, 1:] - T_t[:, :, :-1]) / dth
        def avg_t(a):
            ae = np.concatenate([a[:, :, -1:], a, a[:, :, :1]], axis=2); return 0.5 * (ae[:, :, :-1] + ae[:, :, 1:])
        du_dx_tf = avg_t(du_dx_c); dv_dr_tf = avg_t(dv_dr_c); dw_dr_tf = avg_t(dw_dr_c); dw_dx_tf = avg_t(dw_dx_c)
        uf_t = 0.5 * (u_t[:, :, :-1] + u_t[:, :, 1:]); vf_t = 0.5 * (v_t[:, :, :-1] + v_t[:, :, 1:]); wf_t = 0.5 * (w_t[:, :, :-1] + w_t[:, :, 1:])
        inv_rt = 1.0 / r_thf; div_tf = du_dx_tf + dv_dr_tf + (vf_t + dw_dt_tf) * inv_rt
        txt_tf = mu * (du_dt_tf * inv_rt + dw_dx_tf); trt_tf = mu * (dw_dr_tf - wf_t * inv_rt + dv_dt_tf * inv_rt)
        ttt_tf = mu * (2.0 * (dw_dt_tf + vf_t) * inv_rt - (2.0 / 3.0) * div_tf); qt_tf = -k_th * dT_dt_tf * inv_rt
        VG_uL = S_th * txt_tf; VG_vL = S_th * trt_tf; VG_wL = S_th * r_thf * ttt_tf
        VG_eL = S_th * (uf_t * txt_tf + vf_t * trt_tf + wf_t * ttt_tf - qt_tf)
        VG_uR, VG_vR, VG_wR, VG_eR = VG_uL.copy(), VG_vL.copy(), VG_wL.copy(), VG_eL.copy()
        tau_xL = mu * (-u_t[:, :, :-1]) / (0.5 * r_thf * dth); tau_xR = mu * (u_t[:, :, 1:]) / (0.5 * r_thf * dth)
        tau_rL = mu * (-v_t[:, :, :-1]) / (0.5 * r_thf * dth); tau_rR = mu * (v_t[:, :, 1:]) / (0.5 * r_thf * dth)
        ttt_wL, ttt_wR = _wall_ttt_lr(mu, u_t, v_t, w_t, du_dx_c, dv_dr_c, dth, r_thf)
        VG_uL = np.where(b_face, S_th * tau_xL, VG_uL); VG_uR = np.where(b_face, S_th * tau_xR, VG_uR)
        VG_vL = np.where(b_face, S_th * tau_rL, VG_vL); VG_vR = np.where(b_face, S_th * tau_rR, VG_vR)
        VG_wL = np.where(b_face, S_th * r_thf * ttt_wL, VG_wL); VG_wR = np.where(b_face, S_th * r_thf * ttt_wR, VG_wR)
        VG_eL = np.where(b_face, 0.0, VG_eL); VG_eR = np.where(b_face, 0.0, VG_eR)
        res[1] += VG_uL[:, :, 1:] - VG_uR[:, :, :-1]; res[2] += VG_vL[:, :, 1:] - VG_vR[:, :, :-1]
        res[3] += VG_wL[:, :, 1:] - VG_wR[:, :, :-1]; res[4] += VG_eL[:, :, 1:] - VG_eR[:, :, :-1]
        div_c = du_dx_c + dv_dr_c + (v_s + dw_dt_c) / rb
        res[2] -= mu * (2.0 * (dw_dt_c + v_s) / rb - (2.0 / 3.0) * div_c) * hoop
        return res

    dr_eff = deta_c[None, :, None] * g["Rm"][:, None, None]; last_rhs = 1.0
    for it in range(1, max_iter + 1):
        r_c, u_c, v_c, w_c, p_c, c_c = from_Q(Q)
        lam_adv = (np.abs(u_c) + c_c) / dx_c[:, None, None] + (np.abs(v_c) + c_c) / dr_eff + (np.abs(w_c) + c_c) / (rb * dth)
        nu_eff = max(4.0 / 3.0, GAMMA / PR) * mu / r_c
        lam_visc = nu_eff * (1.0 / (dx_c[:, None, None] ** 2) + 1.0 / (dr_eff ** 2) + 1.0 / ((rb * dth) ** 2))
        dt_step = 1.0 / (lam_adv / 0.25 + lam_visc / 0.36)
        k1 = rhs_sec(Q); Q1 = Q + dt_step * k1; k2 = rhs_sec(Q1); Q = 0.5 * (Q + Q1 + dt_step * k2)
        if it % 250 == 0:
            last_rhs = float(np.max(np.abs(k1 / V)))
            if last_rhs < tol:
                break
    r_c, u_c, v_c, w_c, p_c, _ = from_Q(Q)
    return {"prim_3d": np.tile(np.stack([r_c, u_c, v_c, w_c, p_c], axis=0), (1, 1, 1, n_baffles)), "rhs_max": last_rhs, "iters": it}


# ---------------------------------------------------------------------------
# 4. Full 3D Cylindrical NS Solver (Exact-Area Port Bands + Coupled-Brownian Noise)
# ---------------------------------------------------------------------------

def simulate_3d_ns(
    nx: int = 32, nr: int = 10, nth: int = 40, t_end: float = 36.0,
    M_c: float = 0.12, L_n: float = 0.60, L_d: float = 0.45, mode: str = "bell_smooth",
    Re: float = 500.0, x_stretch: float = 0.0, eta_stretch: float = 0.0,
    outer_wall_noslip: bool = False, faceplate_dirichlet: bool = False,
    init_type: str = "spin_1T", A_eq: float = 1e-4,
    n_p: float = 0.0, omega_hp: float = 0.50, kappa_nl: float = KAPPA_NL,
    feed_spec: dict | None = None,
    n_baffles: int = 0, L_b: float = 0.45, r_b: float = 0.42, baffle_noslip: bool = False,
    cav_spec: list[dict] | None = None, exact_port_area: bool = True,
    prim_base: np.ndarray | None = None,
    noise_spec: dict | None = None,
    fixed_dt: float | None = None,
    cfl: float = 0.28, record_stride: int = 16,
) -> dict:
    """Hardened 3D NS solver with exact-area radial port bands (M4), coupled-path Brownian
    dt-invariance + noise_t_off switch (M5, C2), stretched grids & adiabatic no-slip outer wall."""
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
        P_b = np.broadcast_to(prim_base[:, :, :, None], (5, nx, nr, nth)).copy() if prim_base.ndim == 3 else prim_base.copy()
    else:
        ux0 = 0.0 if mode == "closed" or init_type == "quiescent" else M_c
        P_b = np.zeros((5, nx, nr, nth)); P_b[0] = RHO_BAR; P_b[1] = ux0; P_b[4] = P_BAR
    rho_b, ux_b, ur_b, ut_b, p_b = P_b[0], P_b[1], P_b[2], P_b[3], P_b[4]
    rho = rho_b.copy(); ux = ux_b.copy(); ur = ur_b.copy(); ut = ut_b.copy(); p = p_b.copy()

    if init_type in ("quiescent", "steady_mean"):
        pass
    elif init_type == "periodic_3d_wave":
        dp = A_eq * (np.cos(2.0 * np.pi * X3 / g["L_tot"] + T3) * jv(1, S11 * E3) + 0.4 * jv(0, S02 * E3))
        rho += dp; p += dp
        ux += 0.2 * A_eq * np.sin(2.0 * np.pi * X3 / g["L_tot"]) * (1.0 - E3)
        ur += 0.3 * A_eq * E3 * (1.0 - E3) * np.cos(T3); ut += 0.4 * A_eq * E3 * (1.0 - E3) * np.sin(T3)
    elif init_type == "bulk_k0":
        dp = A_eq * ch_env; rho += dp; p += dp
    elif init_type in ("spin_1T", "stand_1T"):
        j1 = jv(1, S11 * E3) / abs(jv(1, S11)); j1p = jvp(1, S11 * E3) / abs(jv(1, S11))
        if init_type == "spin_1T":
            dp = A_eq * j1 * np.cos(T3) * ch_env
            ur += A_eq * j1p * np.sin(T3) * ch_env
            ut += A_eq * (j1 / np.maximum(S11 * E3, 1e-12)) * np.cos(T3) * ch_env
        else:
            dp = A_eq * np.sqrt(2.0) * j1 * np.cos(T3) * ch_env
        rho += dp; p += dp
    elif init_type == "spin_2T":
        j2 = jv(2, S21 * E3) / abs(jv(2, S21)); j2p = jvp(2, S21 * E3) / abs(jv(2, S21))
        dp = A_eq * j2 * np.cos(2.0 * T3) * ch_env
        ur += A_eq * j2p * np.sin(2.0 * T3) * ch_env
        ut += A_eq * (2.0 * j2 / np.maximum(S21 * E3, 1e-12)) * np.cos(2.0 * T3) * ch_env
        rho += dp; p += dp
    elif init_type == "1R":
        dp = A_eq * jv(0, S02 * E3) * ch_env; rho += dp; p += dp
    elif init_type == "1L":
        dp = A_eq * np.cos(np.pi * X3 / L_A) * ch_env; rho += dp; p += dp
    else:
        raise ValueError(f"Unknown init_type={init_type}")

    dA_in = g["dA_in"]; A_in_tot = float(np.sum(dA_in))
    p_in_base = inlet_choked_3d(rho_b[0], ux_b[0], p_b[0], M_c)[4] if mode in ("straight", "bell_smooth") else p_b[0].copy()
    p_face_base = float(np.sum(p_in_base * dA_in) / A_in_tot)

    has_feed = feed_spec is not None and np.isfinite(feed_spec.get("psi", np.inf))
    feed_state = np.full(5, M_c, dtype=float)
    f_psi = float(feed_spec["psi"]) if has_feed else np.inf
    f_tau_inj = float(feed_spec.get("tau_inj", TAU_INJ_DEF)) if has_feed else 1.0
    f_tau_f = float(feed_spec.get("tau_f", TAU_F_DEF)) if has_feed else 5.0
    f_nl = bool(feed_spec.get("nonlinear", True)) if has_feed else True
    f_check_valve = bool(feed_spec.get("check_valve", True)) if has_feed else True

    cavs = []
    if cav_spec:
        Cd = 0.65; E_in, T_in = np.meshgrid(etac, thc, indexing="ij")
        eta2_lo = etaf[:-1] ** 2; eta2_hi = etaf[1:] ** 2; d_eta2_cell = eta2_hi - eta2_lo
        for cf in cav_spec:
            nc = int(cf.get("n_cav", 5))
            beta_k = float(cf["beta"]); wH = float(cf["wH"]); xiH = float(cf["xiH"])
            sig_o = float(cf.get("sigma_o", 0.05)); nl_drag = bool(cf.get("nonlinear", True))
            r_lo, r_hi = float(cf.get("r_lo", 0.0)), float(cf.get("r_hi", 1.0))
            sector_clip = bool(cf.get("sector_clip", False))
            V_k = beta_k * (np.pi * L_A) / nc; A_ok = (sig_o * np.pi) / nc
            r_nl = (1.0 / (2.0 * (Cd ** 2) * (A_ok ** 2))) if nl_drag else 0.0
            W_ports = np.zeros((nc, nr, nth))
            if exact_port_area:
                # Exact radial area-overlap fraction per cell (grid-invariant band area, fixes M4!)
                ov = np.maximum(0.0, np.minimum(eta2_hi, r_hi ** 2) - np.maximum(eta2_lo, r_lo ** 2)) / d_eta2_cell
                r_mask = np.broadcast_to(ov[:, None], (nr, nth)).copy()
            else:
                r_mask = ((E_in >= r_lo) & (E_in <= r_hi)).astype(float)
            if np.sum(r_mask * dA_in) <= 0.0:
                j_near = int(np.argmin(np.abs(etac - 0.5 * (r_lo + r_hi))))
                r_mask[j_near, :] = 1.0
            if nc == 1:
                W_ports[0] = r_mask / float(np.sum(r_mask * dA_in))
            else:
                sig_th = max(1.5 * dth, 0.22 * (2.0 * np.pi / nc)) if sector_clip else max(1.5 * dth, 0.45 * (2.0 * np.pi / nc) * min(1.0, sig_o * 4.0))
                half_sec = np.pi / nc
                for k in range(nc):
                    th_k = (k + 0.5) * (2.0 * np.pi / nc)
                    d_ang = np.angle(np.exp(1j * (T_in - th_k)))
                    wk = r_mask * np.exp(-0.5 * (d_ang / sig_th) ** 2)
                    if sector_clip:
                        wk = np.where(np.abs(d_ang) < half_sec, wk, 0.0)
                    W_ports[k] = wk / float(np.sum(wk * dA_in))
            cavs.append({"V_k": V_k, "wH": wH, "xiH": xiH, "r_nl": r_nl, "W": W_ports, "Pc": np.zeros(nc), "qt": np.zeros(nc)})

    has_flame = abs(n_p) > 0.0
    wf = np.where(ch_mask, np.exp(-0.5 * ((xc - X_F) / SIG_F) ** 2), 0.0)
    wf_int = float(np.sum(wf * dx_c))
    if wf_int > 0.0:
        wf /= wf_int
    wf_3d = wf[:, None, None]; fp = np.zeros((5, nr, nth)); inv_ts = 4.0 / TAU_BAR

    has_noise = noise_spec is not None and float(noise_spec.get("sigma", 0.0)) > 0.0
    noise_sigma = float(noise_spec.get("sigma", 0.0)) if has_noise else 0.0
    noise_t_off = float(noise_spec.get("t_off", np.inf)) if has_noise else np.inf
    noise_dW = noise_spec.get("dW_seq", None) if has_noise else None
    noise_rng = np.random.default_rng(int(noise_spec.get("seed", 42))) if (has_noise and noise_dW is None) else None
    noise_basis = None
    if has_noise:
        E2, T2 = np.meshgrid(etac, thc, indexing="ij"); w2 = dA_in / A_in_tot
        def n2(arr):
            return arr / np.sqrt(float(np.sum(w2 * arr * arr)))
        noise_basis = np.stack([
            n2(np.ones_like(E2)),
            n2(jv(1, S11 * E2) * np.cos(T2)), n2(jv(1, S11 * E2) * np.sin(T2)),
            n2(jv(2, S21 * E2) * np.cos(2.0 * T2)), n2(jv(2, S21 * E2) * np.sin(2.0 * T2)),
            n2(jv(0, S02 * E2)),
        ], axis=0)

    def to_Q(r_s, u_s, v_s, w_s, p_s):
        return np.stack([V * r_s, V * r_s * u_s, V * r_s * v_s, V * rb * r_s * w_s, V * (p_s / (GAMMA - 1.0) + 0.5 * r_s * (u_s * u_s + v_s * v_s + w_s * w_s))], axis=0)

    def from_Q(Qs):
        r_s = np.maximum(Qs[0] / V, 1e-10); u_s = Qs[1] / (V * r_s); v_s = Qs[2] / (V * r_s); w_s = Qs[3] / (V * rb * r_s)
        p_s = np.maximum((GAMMA - 1.0) * (Qs[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s + w_s * w_s)), 1e-10)
        return r_s, u_s, v_s, w_s, p_s, np.sqrt(GAMMA * p_s / r_s)

    Q_base = to_Q(rho_b, ux_b, ur_b, ut_b, p_b); Q = to_Q(rho, ux, ur, ut, p); Q0 = Q.copy()
    init_tot = np.array([float(np.sum(Q[k])) for k in range(5)]); max_cons = np.zeros(5)

    dr_span = g["Rm"][:, None, None] * deta_span[None, :, None]; dr_f = g["Rm"][:, None, None] * deta_f[None, :, None]
    dn_wall = (0.5 * g["Rm"] * deta_c[-1])[:, None] * g["nre"][:, -1, :]
    r_ef = g["r_ef"]; r_xf = g["r_xf"]; r_thf = g["r_thf"]
    nxe, nre = g["nxe"], g["nre"]; Sx, Sm, S_th, hoop = g["Sx"], g["Sm"], g["S_th"], g["hoop"]
    eta_Rp_c, eta_Rp_xf = g["eta_Rp_c"], g["eta_Rp_xf"]

    def compute_rhs(Qs, fp_s, cav_states, f_s, q_noise_step=None):
        r_s, u_s, v_s, w_s, p_s, _ = from_Q(Qs)
        P = np.stack([r_s, u_s, v_s, w_s, p_s], axis=0)
        port_flux = None
        if cavs:
            port_flux = np.zeros((nr, nth))
            for (_, qt_c), cf in zip(cav_states, cavs):
                port_flux += np.tensordot(qt_c, cf["W"], axes=(0, 0))
        m_in_now = float(np.maximum(f_s[4], 0.0 if f_check_valve else (0.05 * M_c))) if has_feed else M_c

        Px = np.empty((5, nx + 4, nr, nth)); Px[:, 2:-2] = P; p_in_face = p_s[0]
        if mode == "periodic_bump":
            Px[:, 0:2] = P[:, -2:]; Px[:, -2:] = P[:, 0:2]
        elif mode == "closed" or init_type == "quiescent":
            for k in (0, 1):
                Px[:, k] = P[:, 0]; Px[1, k] = -P[1, 0]; Px[:, -(k + 1)] = P[:, -1]; Px[1, -(k + 1)] = -P[1, -1]
        elif mode == "straight":
            ri, ui, vi, wi, pi = inlet_choked_3d(r_s[0], u_s[0], p_s[0], m_in_now, m_port=port_flux); p_in_face = pi
            ro, uo, vo, wo, po = outlet_mc_choked_3d(r_s[-1], u_s[-1], v_s[-1], w_s[-1], p_s[-1], M_c)
            for k in (0, 1):
                Px[0, k] = ri; Px[1, k] = ui; Px[2, k] = vi; Px[3, k] = wi; Px[4, k] = pi
                Px[0, -(k + 1)] = ro; Px[1, -(k + 1)] = uo; Px[2, -(k + 1)] = vo; Px[3, -(k + 1)] = wo; Px[4, -(k + 1)] = po
        else:
            ri, ui, vi, wi, pi = inlet_choked_3d(r_s[0], u_s[0], p_s[0], m_in_now, m_port=port_flux); p_in_face = pi
            for k in (0, 1):
                Px[0, k] = ri; Px[1, k] = ui; Px[2, k] = vi; Px[3, k] = wi; Px[4, k] = pi
            Px[:, -2] = P[:, -1]; Px[:, -1] = P[:, -1]

        PLx, PRx = _nonuniform_muscl_x(Px, dx_c, dx_f, periodic=(mode == "periodic_bump"))
        if mode == "closed" or init_type == "quiescent":
            PLx[0, 0] = PRx[0, 0]; PLx[1, 0] = -PRx[1, 0]; PLx[2, 0] = PRx[2, 0]; PLx[3, 0] = PRx[3, 0]; PLx[4, 0] = PRx[4, 0]
            PRx[0, -1] = PLx[0, -1]; PRx[1, -1] = -PLx[1, -1]; PRx[2, -1] = PLx[2, -1]; PRx[3, -1] = PLx[3, -1]; PRx[4, -1] = PLx[4, -1]
        Fx = hllc_3d(np.maximum(PLx[0], 1e-10), PLx[1], PLx[2], PLx[3], np.maximum(PLx[4], 1e-10),
                     np.maximum(PRx[0], 1e-10), PRx[1], PRx[2], PRx[3], np.maximum(PRx[4], 1e-10))
        FxQ = np.stack([Sx * Fx[0], Sx * Fx[1], Sx * Fx[2], Sx * r_xf * Fx[3], Sx * Fx[4]], axis=0)

        Pe = np.empty((5, nx, nr + 4, nth)); Pe[:, :, 2:-2] = P
        opp = np.roll(P[:, :, 0:2, :], nth // 2, axis=3)
        Pe[:, :, 1] = opp[:, :, 0]; Pe[2:4, :, 1] *= -1.0; Pe[:, :, 0] = opp[:, :, 1]; Pe[2:4, :, 0] *= -1.0
        Pe[:, :, nr + 2] = P[:, :, nr - 1]; Pe[:, :, nr + 3] = P[:, :, nr - 1]
        PLe, PRe = _nonuniform_muscl_e(Pe, deta_c, deta_f)
        vnL = nxe * PLe[1] + nre * PLe[2]; vt1L = -nre * PLe[1] + nxe * PLe[2]
        vnR = nxe * PRe[1] + nre * PRe[2]; vt1R = -nre * PRe[1] + nxe * PRe[2]
        vnR[:, -1] = -vnL[:, -1]; vt1R[:, -1] = vt1L[:, -1]
        PRe[0, :, -1] = PLe[0, :, -1]; PRe[3, :, -1] = PLe[3, :, -1]; PRe[4, :, -1] = PLe[4, :, -1]
        Fe_n = hllc_3d(np.maximum(PLe[0], 1e-10), vnL, vt1L, PLe[3], np.maximum(PLe[4], 1e-10),
                       np.maximum(PRe[0], 1e-10), vnR, vt1R, PRe[3], np.maximum(PRe[4], 1e-10))
        FeQ = np.stack([Sm * Fe_n[0], Sm * (nxe * Fe_n[1] - nre * Fe_n[2]), Sm * (nre * Fe_n[1] + nxe * Fe_n[2]),
                        Sm * r_ef * Fe_n[3], Sm * Fe_n[4]], axis=0)
        FeQ[:, :, 0] = 0.0

        Pt = np.concatenate([P[:, :, :, -2:], P, P[:, :, :, :2]], axis=3)
        st = van_leer(Pt[:, :, :, 1:-1] - Pt[:, :, :, :-2], Pt[:, :, :, 2:] - Pt[:, :, :, 1:-1])
        if has_baffles:
            st = np.where(baffle_slope_zero[None, :, :, :], 0.0, st)
        PLt = Pt[:, :, :, 1:-2] + 0.5 * st[:, :, :, :-1]; PRt = Pt[:, :, :, 2:-1] - 0.5 * st[:, :, :, 1:]
        Gt = hllc_3d(np.maximum(PLt[0], 1e-10), PLt[3], PLt[1], PLt[2], np.maximum(PLt[4], 1e-10),
                     np.maximum(PRt[0], 1e-10), PRt[3], PRt[1], PRt[2], np.maximum(PRt[4], 1e-10))
        GtQ_L = np.stack([S_th * Gt[0], S_th * Gt[2], S_th * Gt[3], S_th * r_thf * Gt[1], S_th * Gt[4]], axis=0)
        GtQ_R = GtQ_L.copy()
        if has_baffles:
            GL_b = hllc_3d(np.maximum(PLt[0], 1e-10), PLt[3], PLt[1], PLt[2], np.maximum(PLt[4], 1e-10),
                           np.maximum(PLt[0], 1e-10), -PLt[3], PLt[1], PLt[2], np.maximum(PLt[4], 1e-10))
            GR_b = hllc_3d(np.maximum(PRt[0], 1e-10), -PRt[3], PRt[1], PRt[2], np.maximum(PRt[4], 1e-10),
                           np.maximum(PRt[0], 1e-10), PRt[3], PRt[1], PRt[2], np.maximum(PRt[4], 1e-10))
            m3 = baffle_th_face[None, :, :, :]
            GtQ_L = np.where(m3, np.stack([0.0 * S_th * GL_b[0], S_th * GL_b[2], S_th * GL_b[3], S_th * r_thf * GL_b[1], 0.0 * S_th * GL_b[4]], axis=0), GtQ_L)
            GtQ_R = np.where(m3, np.stack([0.0 * S_th * GR_b[0], S_th * GR_b[2], S_th * GR_b[3], S_th * r_thf * GR_b[1], 0.0 * S_th * GR_b[4]], axis=0), GtQ_R)
        res = -(FxQ[:, 1:] - FxQ[:, :-1]) - (FeQ[:, :, 1:] - FeQ[:, :, :-1]) - (GtQ_L[:, :, :, 1:] - GtQ_R[:, :, :, :-1])
        res[2] += (p_s + r_s * w_s * w_s) * hoop

        if mu > 0.0:
            u_x = Px[1, 1:-1].copy(); v_x = Px[2, 1:-1].copy(); w_x = Px[3, 1:-1].copy()
            T_x = Px[4, 1:-1] / np.maximum(Px[0, 1:-1], 1e-10)
            if faceplate_dirichlet and mode in ("straight", "bell_smooth"):
                v_x[0] = -v_s[0]; w_x[0] = -w_s[0]
            u_e = Pe[1, :, 1:-1].copy(); v_e = Pe[2, :, 1:-1].copy(); w_e = Pe[3, :, 1:-1].copy()
            T_e = Pe[4, :, 1:-1] / np.maximum(Pe[0, :, 1:-1], 1e-10)
            if outer_wall_noslip:
                u_e[:, -1] = -u_s[:, -1]; v_e[:, -1] = -v_s[:, -1]; w_e[:, -1] = -w_s[:, -1]
            u_t = Pt[1, :, :, 1:-1]; v_t = Pt[2, :, :, 1:-1]; w_t = Pt[3, :, :, 1:-1]
            T_t = Pt[4, :, :, 1:-1] / np.maximum(Pt[0, :, :, 1:-1], 1e-10)

            du_dr_c = (u_e[:, 2:] - u_e[:, :-2]) / dr_span; dv_dr_c = (v_e[:, 2:] - v_e[:, :-2]) / dr_span
            dw_dr_c = (w_e[:, 2:] - w_e[:, :-2]) / dr_span; dT_dr_c = (T_e[:, 2:] - T_e[:, :-2]) / dr_span
            du_dx_c = (u_x[2:] - u_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * du_dr_c
            dv_dx_c = (v_x[2:] - v_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * dv_dr_c
            dw_dx_c = (w_x[2:] - w_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * dw_dr_c
            dT_dx_c = (T_x[2:] - T_x[:-2]) / dx_span[:, None, None] - eta_Rp_c * dT_dr_c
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
            du_dr_xf = avg_x(du_dr_c); dv_dr_xf = avg_x(dv_dr_c); dw_dr_xf = avg_x(dw_dr_c); dT_dr_xf = avg_x(dT_dr_c)
            du_dx_f = (u_x[1:] - u_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * du_dr_xf
            dv_dx_f = (v_x[1:] - v_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dv_dr_xf
            dw_dx_f = (w_x[1:] - w_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dw_dr_xf
            dT_dx_f = (T_x[1:] - T_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dT_dr_xf
            div_perp_xf = avg_x(dv_dr_c + (v_s + dw_dt_c) / rb); du_dt_xf = avg_x(du_dt_c)
            uf_x = wL_xf * u_x[:-1] + wR_xf * u_x[1:]; vf_x = wL_xf * v_x[:-1] + wR_xf * v_x[1:]; wf_x = wL_xf * w_x[:-1] + wR_xf * w_x[1:]
            txx_xf = mu * ((4.0 / 3.0) * du_dx_f - (2.0 / 3.0) * div_perp_xf); txr_xf = mu * (du_dr_xf + dv_dx_f)
            txt_xf = mu * (du_dt_xf / r_xf + dw_dx_f); qx_xf = -k_th * dT_dx_f
            if mode == "closed" or init_type == "quiescent":
                txx_xf[0] = 0.0; txx_xf[-1] = 0.0; txr_xf[0] = 0.0; txr_xf[-1] = 0.0
                txt_xf[0] = 0.0; txt_xf[-1] = 0.0; qx_xf[0] = 0.0; qx_xf[-1] = 0.0
            res[1] += (Sx * txx_xf)[1:] - (Sx * txx_xf)[:-1]; res[2] += (Sx * txr_xf)[1:] - (Sx * txr_xf)[:-1]
            res[3] += (Sx * r_xf * txt_xf)[1:] - (Sx * r_xf * txt_xf)[:-1]
            VFx_e = Sx * (uf_x * txx_xf + vf_x * txr_xf + wf_x * txt_xf - qx_xf); res[4] += VFx_e[1:] - VFx_e[:-1]

            du_dr_ef = (u_e[:, 1:] - u_e[:, :-1]) / dr_f; dv_dr_ef = (v_e[:, 1:] - v_e[:, :-1]) / dr_f
            dw_dr_ef = (w_e[:, 1:] - w_e[:, :-1]) / dr_f; dT_dr_ef = (T_e[:, 1:] - T_e[:, :-1]) / dr_f
            def avg_e(arr):
                out = np.zeros((nx, nr + 1, nth)); out[:, 1:-1] = wL_ef[:, 1:-1] * arr[:, :-1] + wR_ef[:, 1:-1] * arr[:, 1:]; return out
            du_dx_ef = avg_e(du_dx_c); dv_dx_ef = avg_e(dv_dx_c); dw_dx_ef = avg_e(dw_dx_c); dT_dx_ef = avg_e(dT_dx_c)
            du_dt_ef = avg_e(du_dt_c); dv_dt_ef = avg_e(dv_dt_c); dw_dt_ef = avg_e(dw_dt_c)
            uf_e = wL_ef * u_e[:, :-1] + wR_ef * u_e[:, 1:]; vf_e = wL_ef * v_e[:, :-1] + wR_ef * v_e[:, 1:]; wf_e = wL_ef * w_e[:, :-1] + wR_ef * w_e[:, 1:]
            inv_ref = np.where(r_ef > 1e-12, 1.0 / np.where(r_ef > 1e-12, r_ef, 1.0), 0.0)
            div_ef = du_dx_ef + dv_dr_ef + (vf_e + dw_dt_ef) * inv_ref
            txx_ef = mu * (2.0 * du_dx_ef - (2.0 / 3.0) * div_ef); trr_ef = mu * (2.0 * dv_dr_ef - (2.0 / 3.0) * div_ef)
            txr_ef = mu * (du_dr_ef + dv_dx_ef); txt_ef = mu * (du_dt_ef * inv_ref + dw_dx_ef); trt_ef = mu * (dw_dr_ef - wf_e * inv_ref + dv_dt_ef * inv_ref)
            qx_ef = -k_th * dT_dx_ef; qr_ef = -k_th * dT_dr_ef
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

            du_dt_tf = (u_t[:, :, 1:] - u_t[:, :, :-1]) / dth; dv_dt_tf = (v_t[:, :, 1:] - v_t[:, :, :-1]) / dth
            dw_dt_tf = (w_t[:, :, 1:] - w_t[:, :, :-1]) / dth; dT_dt_tf = (T_t[:, :, 1:] - T_t[:, :, :-1]) / dth
            def avg_t(arr):
                a_ext = np.concatenate([arr[:, :, -1:], arr, arr[:, :, :1]], axis=2); return 0.5 * (a_ext[:, :, :-1] + a_ext[:, :, 1:])
            du_dx_tf = avg_t(du_dx_c); dv_dr_tf = avg_t(dv_dr_c); dw_dr_tf = avg_t(dw_dr_c); dw_dx_tf = avg_t(dw_dx_c)
            uf_t = 0.5 * (u_t[:, :, :-1] + u_t[:, :, 1:]); vf_t = 0.5 * (v_t[:, :, :-1] + v_t[:, :, 1:]); wf_t = 0.5 * (w_t[:, :, :-1] + w_t[:, :, 1:])
            inv_rt = 1.0 / r_thf; div_tf = du_dx_tf + dv_dr_tf + (vf_t + dw_dt_tf) * inv_rt
            txt_tf = mu * (du_dt_tf * inv_rt + dw_dx_tf); trt_tf = mu * (dw_dr_tf - wf_t * inv_rt + dv_dt_tf * inv_rt)
            ttt_tf = mu * (2.0 * (dw_dt_tf + vf_t) * inv_rt - (2.0 / 3.0) * div_tf); qt_tf = -k_th * dT_dt_tf * inv_rt
            VG_uL = S_th * txt_tf; VG_vL = S_th * trt_tf; VG_wL = S_th * r_thf * ttt_tf
            VG_eL = S_th * (uf_t * txt_tf + vf_t * trt_tf + wf_t * ttt_tf - qt_tf)
            VG_uR, VG_vR, VG_wR, VG_eR = VG_uL.copy(), VG_vL.copy(), VG_wL.copy(), VG_eL.copy()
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
                VG_wL = np.where(baffle_th_face, S_th * r_thf * ttt_wL, VG_wL)
                VG_wR = np.where(baffle_th_face, S_th * r_thf * ttt_wR, VG_wR)
                VG_eL = np.where(baffle_th_face, 0.0, VG_eL); VG_eR = np.where(baffle_th_face, 0.0, VG_eR)
            res[1] += VG_uL[:, :, 1:] - VG_uR[:, :, :-1]; res[2] += VG_vL[:, :, 1:] - VG_vR[:, :, :-1]
            res[3] += VG_wL[:, :, 1:] - VG_wR[:, :, :-1]; res[4] += VG_eL[:, :, 1:] - VG_eR[:, :, :-1]
            div_c = du_dx_c + dv_dr_c + (v_s + dw_dt_c) / rb
            res[2] -= mu * (2.0 * (dw_dt_c + v_s) / rb - (2.0 / 3.0) * div_c) * hoop

        dfp = np.zeros_like(fp_s)
        if has_flame:
            p_f = np.sum((p_s - p_b) * wf_3d * dx_c[:, None, None], axis=0)
            dfp[0] = omega_hp * (p_f - fp_s[0]); dfp[1] = inv_ts * ((p_f - fp_s[0]) - fp_s[1])
            dfp[2] = inv_ts * (fp_s[1] - fp_s[2]); dfp[3] = inv_ts * (fp_s[2] - fp_s[3]); dfp[4] = inv_ts * (fp_s[3] - fp_s[4])
            q_eff = n_p * phi_flame(fp_s[4], kappa_nl=kappa_nl)
            res[4] += V * (1.0 / (GAMMA - 1.0)) * wf_3d * q_eff[None, :, :]
        if q_noise_step is not None:
            res[4] += V * (1.0 / (GAMMA - 1.0)) * wf_3d * q_noise_step[None, :, :]

        dcav = []
        if cavs:
            dp_in = p_in_face - p_in_base
            for (Pc_c, qt_c), cf in zip(cav_states, cavs):
                p_loc = np.tensordot(cf["W"], dp_in * dA_in, axes=([1, 2], [0, 1]))
                dPc = qt_c / cf["V_k"]
                dqt = (cf["wH"] ** 2) * cf["V_k"] * (p_loc - Pc_c - cf["r_nl"] * np.abs(qt_c) * qt_c) - 2.0 * cf["xiH"] * cf["wH"] * qt_c
                dcav.append((dPc, dqt))

        dfeed = np.zeros_like(f_s)
        if has_feed:
            p_face = float(np.sum(p_in_face * dA_in) / A_in_tot)
            dp_rel = (p_face - p_face_base) / P_BAR
            m_cur = max(0.0, f_s[0]) if f_check_valve else f_s[0]
            m_res = (0.5 * ((m_cur * abs(m_cur)) / M_c - M_c)) if f_nl else (m_cur - M_c)
            rhs_m0 = (-m_res - (M_c / (2.0 * f_psi)) * dp_rel) / f_tau_inj
            if f_check_valve and m_cur <= 0.0 and rhs_m0 < 0.0:
                rhs_m0 = 0.0
            inv_tf = 4.0 / f_tau_f
            dfeed[0] = rhs_m0
            dfeed[1] = (m_cur - f_s[1]) * inv_tf; dfeed[2] = (f_s[1] - f_s[2]) * inv_tf
            dfeed[3] = (f_s[2] - f_s[3]) * inv_tf; dfeed[4] = (f_s[3] - f_s[4]) * inv_tf
        return res, dfp, dcav, dfeed

    base_res0, _, _, _ = compute_rhs(Q_base, np.zeros_like(fp), [(c["Pc"], c["qt"]) for c in cavs], feed_state)
    base_rhs_max = float(np.max(np.abs(base_res0 / V)))
    dr_eff = deta_c[None, :, None] * g["Rm"][:, None, None]
    t = 0.0; step = 0
    hist = {k: [] for k in ("t", "e_ch", "pe_ch", "pe_1t", "pe_2t", "pe_3t", "pe_1t1l", "pe_1r", "pe_1l", "pe_mean", "p_peak", "p_mean", "c1_re", "c2_re", "c1r", "c1l")}

    def record(t_now, Qs):
        r_s, u_s, v_s, w_s, p_s, _ = from_Q(Qs)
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
    dt_sum = 0.0; n_steps_taken = 0
    while t < t_end - 1e-12:
        if fixed_dt is not None:
            dt = min(fixed_dt, t_end - t)
        else:
            r_s, u_s, v_s, w_s, p_s, c_s = from_Q(Q)
            lam_adv = (np.abs(u_s) + c_s) / dx_c[:, None, None] + (np.abs(v_s) + c_s) / dr_eff + (np.abs(w_s) + c_s) / (rb * dth)
            inv_dt = lam_adv / cfl
            if mu > 0.0:
                nu_eff = max(4.0 / 3.0, GAMMA / PR) * mu / r_s
                inv_dt = inv_dt + nu_eff * (1.0 / (dx_c[:, None, None] ** 2) + 1.0 / (dr_eff ** 2) + 1.0 / ((rb * dth) ** 2)) / 0.40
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
        k1, df1, dc1, dfd1 = compute_rhs(Q, fp, c_st, feed_state, q_noise_step=q_noise)
        Q1 = Q + dt * k1; fp1 = fp + dt * df1; f1 = feed_state + dt * dfd1
        c_st1 = [(Pc + dt * dPc, qt + dt * dqt) for (Pc, qt), (dPc, dqt) in zip(c_st, dc1)]
        k2, df2, dc2, dfd2 = compute_rhs(Q1, fp1, c_st1, f1, q_noise_step=q_noise)
        Q = 0.5 * (Q + Q1 + dt * k2); fp = 0.5 * (fp + fp1 + dt * df2); feed_state = 0.5 * (feed_state + f1 + dt * dfd2)
        for cf, (Pc, qt), (dPc1, dqt1), (dPc2, dqt2) in zip(cavs, c_st, dc1, dc2):
            cf["Pc"] = Pc + 0.5 * dt * (dPc1 + dPc2); cf["qt"] = qt + 0.5 * dt * (dqt1 + dqt2)
        t += dt; step += 1; dt_sum += dt; n_steps_taken += 1
        if mode == "periodic_bump":
            cur = np.array([float(np.sum(Q[k])) for k in range(5)])
            max_cons = np.maximum(max_cons, np.abs(cur - init_tot) / np.maximum(np.abs(init_tot), 1.0))
        if step % record_stride == 0 or t >= t_end - 1e-12:
            record(t, Q)

    return {
        **{k: np.array(v) for k, v in hist.items()},
        "gcl_x": g["gcl_x"], "gcl_r": g["gcl_r"], "max_cons": max_cons,
        "base_rhs_max": base_rhs_max, "quiescent_err": float(np.max(np.abs(Q - Q0))),
        "dt_mean": float(dt_sum / max(n_steps_taken, 1)),
    }


# ---------------------------------------------------------------------------
# 5. Summary Helpers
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


def summarize_lin(d: dict, mode_key: str, t0: float = 10.0) -> dict:
    t = d["t"]; t1 = float(t[-1])
    pe_map = {"1T": "pe_1t", "2T": "pe_2t", "1R": "pe_1r", "1L": "pe_1l", "k0": "pe_mean"}
    sig_map = {"1T": "c1_re", "2T": "c2_re", "1R": "c1r", "1L": "c1l", "k0": "p_mean"}
    return {
        "alpha_ch": fit_lin_envelope(t, d["e_ch"], t0, t1),
        "alpha_mode": fit_lin_envelope(t, d[pe_map[mode_key]], t0, t1),
        "omega": fit_freq(t, d[sig_map[mode_key]], t0, t1),
        "e_ch_end": float(d["e_ch"][-1]), "pe_mode_end": float(d[pe_map[mode_key]][-1]),
        "base_rhs_max": float(d["base_rhs_max"]),
    }


def summarize_nl(d: dict) -> dict:
    t = d["t"]; t_end = float(t[-1]); late = t >= 0.75 * t_end
    pe_ch_l = float(np.mean(d["pe_ch"][late])); pe_1t_l = float(np.mean(d["pe_1t"][late]))
    pe_1t1l_l = float(np.mean(d["pe_1t1l"][late])); pe_mean_l = float(np.mean(d["pe_mean"][late]))
    pe_1l_l = float(np.mean(d["pe_1l"][late]))
    mode_shares = {"1T": pe_1t_l, "1T1L": pe_1t1l_l, "2T": float(np.mean(d["pe_2t"][late])),
                   "1R": float(np.mean(d["pe_1r"][late])), "1L": pe_1l_l, "k0": pe_mean_l}
    return {
        "t_end": t_end,
        "p_peak_late": float(np.mean(d["p_peak"][late])), "p_peak_max_late": float(np.max(d["p_peak"][late])),
        "p_peak_end": float(d["p_peak"][-1]), "max_abs_pbar_pct": float(np.max(np.abs(d["p_mean"][late]))),
        "e_wave_late": float(np.mean(d["e_ch"][late])),
        "pe_ch_late": pe_ch_l, "pe_1t_late": pe_1t_l, "pe_1t1l_late": pe_1t1l_l,
        "pe_mean_late": pe_mean_l, "pe_1l_late": pe_1l_l,
        "frac_1t1l_of_pe": float(pe_1t1l_l / max(pe_ch_l, 1e-40)),
        "frac_k0_of_pe": float(pe_mean_l / max(pe_ch_l, 1e-40)),
        "dom_mode": max(mode_shares, key=mode_shares.get),
        "slope_tail": fit_lin_envelope(t, d["e_ch"], 0.65 * t_end, t_end),
        "slope_1t_last20": fit_lin_envelope(t, d["pe_1t"], max(0.0, t_end - 20.0), t_end),
        "slope_1t1l_tail": fit_lin_envelope(t, d["pe_1t1l"], 0.65 * t_end, t_end),
        "dt_mean": float(d.get("dt_mean", 0.0)),
    }


def make_triband_clip(beta_tot: float = 0.05, nonlinear: bool = True) -> list[dict]:
    scale = beta_tot / 0.05
    return [
        {"beta": 0.0040 * scale, "wH": S02, "xiH": 0.24, "sigma_o": 0.035, "n_cav": 1, "r_lo": 0.00, "r_hi": 0.30, "nonlinear": nonlinear},
        {"beta": 0.0110 * scale, "wH": WH_1L_TGT, "xiH": 0.18, "sigma_o": 0.140, "n_cav": 5, "r_lo": 0.44, "r_hi": 0.74, "nonlinear": nonlinear, "sector_clip": True},
        {"beta": 0.0285 * scale, "wH": WH_1T_RET, "xiH": 0.24, "sigma_o": 0.240, "n_cav": 5, "r_lo": 0.78, "r_hi": 1.00, "nonlinear": nonlinear, "sector_clip": True},
        {"beta": 0.0065 * scale, "wH": WH_2T_RET, "xiH": 0.20, "sigma_o": 0.100, "n_cav": 5, "r_lo": 0.78, "r_hi": 1.00, "nonlinear": nonlinear, "sector_clip": True},
    ]


def _run_sim_task(args):
    name, kw, cache_path = args
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return name, pickle.load(f), 0.0
    t0 = time.time()
    out = simulate_3d_ns(**kw)
    dt = time.time() - t0
    if cache_path:
        with open(cache_path, "wb") as f:
            pickle.dump(out, f)
    return name, out, dt


def _run_axi_task(args):
    name, kw, cache_path = args
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return name, pickle.load(f), 0.0
    t0 = time.time()
    out = relax_axi_3d_bell_base(**kw)
    dt = time.time() - t0
    if cache_path:
        with open(cache_path, "wb") as f:
            pickle.dump(out, f)
    return name, out, dt


def _run_wake_task(args):
    name, kw, cache_path = args
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return name, pickle.load(f), 0.0
    t0 = time.time()
    out = relax_3d_noslip_wake_lts(**kw)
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
    cache_dir = os.environ.get("EXP018_CACHE_DIR", "/tmp/exp018_hardened_cache")
    os.makedirs(cache_dir, exist_ok=True)
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    cpath = lambda tag: os.path.join(cache_dir, f"{tag}.pkl")

    print("=" * 100)
    print("Entry 018 (Hardened per Peer Review #15): Outer-Wall Stokes, k=0 Fold & Stochastic Flip")
    print("=" * 100)

    # ---- Step 0A: Spectral, 0D & Noise-Projection Anchors ----
    cheb_outer = {}
    for name, m, kx in [("1T", 1, 0.0), ("2T", 2, 0.0), ("1R", 0, 0.0), ("1L", 0, np.pi / L_A)]:
        sf = exact_cyl_ns_root(m, kx, 500.0, noslip=False, N=55)
        ns = exact_cyl_ns_root(m, kx, 500.0, noslip=True, N=55)
        ks = analytic_kirchhoff_stokes_outer_wall(m, kx, 500.0)
        cheb_outer[name] = {
            "sf_alpha": float(sf.real), "sf_omega": float(sf.imag),
            "ns_alpha": float(ns.real), "ns_omega": float(ns.imag),
            "delta_alpha": float(ns.real - sf.real), "ks_analytic": ks,
        }
    cheb_fp_inf = exact_1d_faceplate_noslip_cheb(0.12, np.inf, S11, N=80)
    cheb_fp_500 = exact_1d_faceplate_noslip_cheb(0.12, 500.0, S11, N=80)
    noise_proj_bias = compute_noise_projection_bias()
    print(f"  Noise-basis projection variance ratio (1T1L vs k=0): {noise_proj_bias['total_variance_ratio_1t1l_vs_k0']:.3f}x "
          f"(axial {noise_proj_bias['axial_ratio_1l_vs_k0']:.3f}x * 2 m=1 modes)")

    ode0d_ablat = {
        "full_psi25_A04": run_0d_chug_ode(0.25, 0.04, kappa_nl=KAPPA_NL, feed_nl=True),
        "lin_flame_psi25_A04": run_0d_chug_ode(0.25, 0.04, kappa_nl=0.0, feed_nl=True),
        "lin_feed_psi25_A04": run_0d_chug_ode(0.25, 0.04, kappa_nl=KAPPA_NL, feed_nl=False),
        "full_psi35_A04": run_0d_chug_ode(0.35, 0.04, kappa_nl=KAPPA_NL, feed_nl=True),
        "full_psi25_A01": run_0d_chug_ode(0.25, 0.01, kappa_nl=KAPPA_NL, feed_nl=True),
    }

    # ---- Step 0B: Axisymmetric Bell Bases (all tol = 1e-9, m5!) & 3D Wake ----
    print("\n--- Step 0B: Axisymmetric Smooth-Bell Bases (tol=1e-9, nr=10/14/20) & 3D Wake ---")
    axi_tasks = [
        ("axi_32", dict(nx=32, nr=10, Re=500.0, eta_stretch=0.0, outer_wall_noslip=False, tol=1e-9), cpath("axi_32")),
        ("axi_32_u14_sf", dict(nx=32, nr=14, Re=500.0, eta_stretch=0.0, outer_wall_noslip=False, tol=1e-9), cpath("axi_32_u14_sf")),
        ("axi_32_st_sf", dict(nx=32, nr=14, Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, tol=1e-9), cpath("axi_32_st_sf")),
        ("axi_32_st_ns", dict(nx=32, nr=14, Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, tol=1e-9), cpath("axi_32_st_ns_1e9")),
        ("axi_32x20_st_sf", dict(nx=32, nr=20, Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, tol=1e-9), cpath("axi_32x20_st_sf")),
        ("axi_32x20_st_ns", dict(nx=32, nr=20, Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, tol=1e-9), cpath("axi_32x20_st_ns")),
    ]
    axi_res = {}
    with ProcessPoolExecutor(max_workers=min(6, n_workers)) as ex:
        for name, out, dt in ex.map(_run_axi_task, axi_tasks):
            axi_res[name] = out
            mw_th = out.get("M_throat_wall_cell", out.get("M_throat_wall", 0.0))
            mw_ex = out.get("M_exit_wall_cell", out.get("M_exit_wall", 0.0))
            print(f"  {name:16s}: rhs={out['rhs_max']:.2e} (it={out['iters']}), M_th=({out['M_throat_center']:.3f},{mw_th:.3f}), "
                  f"M_ex=({out['M_exit_center']:.3f},{mw_ex:.3f}), d*={out['delta_star_mid']:.4f} ({dt:.1f}s)")

    wake_tasks = [
        ("wake_bell_40", dict(nx=32, nr=10, nth=40, mode="bell_smooth", Re=500.0, prim_axi_base=axi_res["axi_32"]["prim_axi"]), cpath("wake_bell_40")),
    ]
    wakes = {}
    with ProcessPoolExecutor(max_workers=1) as ex:
        for name, out, dt in ex.map(_run_wake_task, wake_tasks):
            wakes[name] = out
            print(f"  {name:16s}: rhs={out['rhs_max']:.2e} (it={out['iters']}) ({dt:.1f}s)")

    # ---- Phase 1: Exp 1 (Same-Grid Disk, Conservation, Faceplate) + Exp 2/3 Linear + Coupled Brownian dt-Pair ----
    print("\n--- Phase 1: Conservation, Same-Grid Disk, nr=14/20 Cold Bell, Linear k=0 & Coupled Brownian dt-Pair ---")
    cav50_lin = make_triband_clip(0.05, nonlinear=False)
    cav50_nl = make_triband_clip(0.05, nonlinear=True)
    cav60_nl = make_triband_clip(0.06, nonlinear=True)

    # Exact coupled Brownian path for dt-invariance verification (dt_fine = 3e-4, dt_coarse = 6e-4, t=40 -> M5!)
    dt_f = 3.0e-4; dt_c = 6.0e-4; t_dtpair = 40.0
    n_fine = int(round(t_dtpair / dt_f))
    if n_fine % 2 == 1:
        n_fine += 1
    rng_pair = np.random.default_rng(2026)
    dW_fine = np.sqrt(dt_f) * rng_pair.standard_normal((n_fine, 6))
    dW_coarse = dW_fine[0::2] + dW_fine[1::2]

    p1_jobs = {
        "cons_stretched_noslip_wavy": dict(
            nx=16, nr=12, nth=40, t_end=2.0, mode="periodic_bump", Re=500.0,
            x_stretch=1.5, eta_stretch=1.8, outer_wall_noslip=True,
            init_type="periodic_3d_wave", A_eq=0.05, n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=True, record_stride=10,
        ),
        "drift_bell_st_ns_eq": dict(
            nx=32, nr=14, nth=40, t_end=40.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6,
            outer_wall_noslip=True, init_type="steady_mean", A_eq=0.0, n_p=0.34,
            feed_spec={"psi": 0.35, "nonlinear": True, "check_valve": True},
            n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=False, cav_spec=cav50_nl, exact_port_area=True,
            prim_base=axi_res["axi_32_st_ns"]["prim_axi"], record_stride=20,
        ),
        # Closed-disk benchmark (with same-grid SF & NS at nr=20 AND nr=28 -> fixes M2!)
        "disk_1T_sf_20": dict(nx=1, nr=20, nth=48, t_end=24.0, mode="closed", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="spin_1T", A_eq=1e-4, record_stride=8),
        "disk_1T_sf_28": dict(nx=1, nr=28, nth=48, t_end=24.0, mode="closed", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="spin_1T", A_eq=1e-4, record_stride=12),
        "disk_1T_ns_unif12": dict(nx=1, nr=12, nth=48, t_end=24.0, mode="closed", Re=500.0, eta_stretch=0.0, outer_wall_noslip=True, init_type="spin_1T", A_eq=1e-4, record_stride=8),
        "disk_1T_ns_st12": dict(nx=1, nr=12, nth=48, t_end=24.0, mode="closed", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="spin_1T", A_eq=1e-4, record_stride=8),
        "disk_1T_ns_st20": dict(nx=1, nr=20, nth=48, t_end=24.0, mode="closed", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="spin_1T", A_eq=1e-4, record_stride=8),
        "disk_1T_ns_st28": dict(nx=1, nr=28, nth=48, t_end=24.0, mode="closed", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="spin_1T", A_eq=1e-4, record_stride=12),
        "disk_2T_sf_20": dict(nx=1, nr=20, nth=48, t_end=20.0, mode="closed", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="spin_2T", A_eq=1e-4, record_stride=8),
        "disk_2T_ns_st20": dict(nx=1, nr=20, nth=48, t_end=20.0, mode="closed", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="spin_2T", A_eq=1e-4, record_stride=8),
        "disk_1R_sf_20": dict(nx=1, nr=20, nth=8, t_end=20.0, mode="closed", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="1R", A_eq=1e-4, record_stride=8),
        "disk_1R_ns_st20": dict(nx=1, nr=20, nth=8, t_end=20.0, mode="closed", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="1R", A_eq=1e-4, record_stride=8),
        "disk_1L_sf_20": dict(nx=24, nr=20, nth=8, t_end=24.0, mode="closed", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="1L", A_eq=1e-4, record_stride=8),
        "disk_1L_ns_st20": dict(nx=24, nr=20, nth=8, t_end=24.0, mode="closed", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="1L", A_eq=1e-4, record_stride=8),
        # Faceplate x-stretch audit
        "fp_unif_inf": dict(nx=48, nr=12, nth=40, t_end=16.0, mode="straight", Re=np.inf, x_stretch=0.0, init_type="spin_1T", A_eq=1e-4, record_stride=10),
        "fp_unif_500": dict(nx=48, nr=12, nth=40, t_end=16.0, mode="straight", Re=500.0, x_stretch=0.0, faceplate_dirichlet=True, init_type="spin_1T", A_eq=1e-4, record_stride=10),
        "fp_strx_inf": dict(nx=48, nr=12, nth=40, t_end=16.0, mode="straight", Re=np.inf, x_stretch=2.0, init_type="spin_1T", A_eq=1e-4, record_stride=12),
        "fp_strx_500": dict(nx=48, nr=12, nth=40, t_end=16.0, mode="straight", Re=500.0, x_stretch=2.0, faceplate_dirichlet=True, init_type="spin_1T", A_eq=1e-4, record_stride=16),
        # Smooth-bell linear bulk_k0 sweep (exact_port_area=True, no-slip wake matching fold map -> fixes M8!)
        "lin_k0_p15": dict(nx=32, nr=10, nth=40, t_end=70.0, mode="bell_smooth", Re=500.0, init_type="bulk_k0", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.15, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=True, cav_spec=cav50_lin, exact_port_area=True, prim_base=wakes["wake_bell_40"]["prim_3d"], record_stride=24),
        "lin_k0_p20": dict(nx=32, nr=10, nth=40, t_end=70.0, mode="bell_smooth", Re=500.0, init_type="bulk_k0", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.20, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=True, cav_spec=cav50_lin, exact_port_area=True, prim_base=wakes["wake_bell_40"]["prim_3d"], record_stride=24),
        "lin_k0_p25": dict(nx=32, nr=10, nth=40, t_end=70.0, mode="bell_smooth", Re=500.0, init_type="bulk_k0", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=True, cav_spec=cav50_lin, exact_port_area=True, prim_base=wakes["wake_bell_40"]["prim_3d"], record_stride=24),
        "lin_k0_p30": dict(nx=32, nr=10, nth=40, t_end=70.0, mode="bell_smooth", Re=500.0, init_type="bulk_k0", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.30, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=True, cav_spec=cav50_lin, exact_port_area=True, prim_base=wakes["wake_bell_40"]["prim_3d"], record_stride=24),
        "lin_k0_p35": dict(nx=32, nr=10, nth=40, t_end=70.0, mode="bell_smooth", Re=500.0, init_type="bulk_k0", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.35, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=True, cav_spec=cav50_lin, exact_port_area=True, prim_base=wakes["wake_bell_40"]["prim_3d"], record_stride=24),
        # Cold & hot outer-wall linear checks across nr=14 AND nr=20 (C3, M9!)
        "bell_cold_sf_1T": dict(nx=32, nr=14, nth=40, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="spin_1T", A_eq=1e-4, prim_base=axi_res["axi_32_st_sf"]["prim_axi"], record_stride=16),
        "bell_cold_ns_1T": dict(nx=32, nr=14, nth=40, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="spin_1T", A_eq=1e-4, prim_base=axi_res["axi_32_st_ns"]["prim_axi"], record_stride=16),
        "bell_cold_sf_1L": dict(nx=32, nr=14, nth=8, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="1L", A_eq=1e-4, prim_base=axi_res["axi_32_st_sf"]["prim_axi"], record_stride=12),
        "bell_cold_ns_1L": dict(nx=32, nr=14, nth=8, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="1L", A_eq=1e-4, prim_base=axi_res["axi_32_st_ns"]["prim_axi"], record_stride=12),
        "bell_cold_sf_1R": dict(nx=32, nr=14, nth=8, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="1R", A_eq=1e-4, prim_base=axi_res["axi_32_st_sf"]["prim_axi"], record_stride=12),
        "bell_cold_ns_1R": dict(nx=32, nr=14, nth=8, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="1R", A_eq=1e-4, prim_base=axi_res["axi_32_st_ns"]["prim_axi"], record_stride=12),
        "bell20_cold_sf_1T": dict(nx=32, nr=20, nth=40, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="spin_1T", A_eq=1e-4, prim_base=axi_res["axi_32x20_st_sf"]["prim_axi"], record_stride=20),
        "bell20_cold_ns_1T": dict(nx=32, nr=20, nth=40, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="spin_1T", A_eq=1e-4, prim_base=axi_res["axi_32x20_st_ns"]["prim_axi"], record_stride=20),
        "bell20_cold_sf_1L": dict(nx=32, nr=20, nth=8, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="1L", A_eq=1e-4, prim_base=axi_res["axi_32x20_st_sf"]["prim_axi"], record_stride=16),
        "bell20_cold_ns_1L": dict(nx=32, nr=20, nth=8, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="1L", A_eq=1e-4, prim_base=axi_res["axi_32x20_st_ns"]["prim_axi"], record_stride=16),
        "bell20_cold_sf_1R": dict(nx=32, nr=20, nth=8, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="1R", A_eq=1e-4, prim_base=axi_res["axi_32x20_st_sf"]["prim_axi"], record_stride=16),
        "bell20_cold_ns_1R": dict(nx=32, nr=20, nth=8, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="1R", A_eq=1e-4, prim_base=axi_res["axi_32x20_st_ns"]["prim_axi"], record_stride=16),
        "bell_hot_sf_tri50": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="spin_1T", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.35, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, exact_port_area=True, prim_base=axi_res["axi_32_st_sf"]["prim_axi"], record_stride=20),
        "bell_hot_ns_tri50": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="spin_1T", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.35, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, exact_port_area=True, prim_base=axi_res["axi_32_st_ns"]["prim_axi"], record_stride=20),
        # Coupled-path Brownian dt-invariance test (M5!)
        "dtpair_coarse": dict(nx=32, nr=10, nth=40, t_end=t_dtpair, mode="bell_smooth", Re=500.0, init_type="steady_mean", A_eq=0.0, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.35, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, exact_port_area=True, prim_base=axi_res["axi_32"]["prim_axi"], noise_spec={"sigma": 2e-4, "dW_seq": dW_coarse}, fixed_dt=dt_c, record_stride=20),
        "dtpair_fine": dict(nx=32, nr=10, nth=40, t_end=t_dtpair, mode="bell_smooth", Re=500.0, init_type="steady_mean", A_eq=0.0, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.35, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, exact_port_area=True, prim_base=axi_res["axi_32"]["prim_axi"], noise_spec={"sigma": 2e-4, "dW_seq": dW_fine}, fixed_dt=dt_f, record_stride=40),
    }

    p1_res = {}; fresh_compute_sec = 0.0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_sim_task, (k, kw, cpath(f"p1_{k}"))) for k, kw in p1_jobs.items()]
        done_cnt = 0
        for fut in as_completed(futs):
            name, out, dt = fut.result(); p1_res[name] = out; done_cnt += 1; fresh_compute_sec += dt
            if dt > 0.0:
                print(f"    [{done_cnt:2d}/{len(p1_jobs)}] {name} ({dt:.1f}s)")

    # ---- Phase 2: Hardened Ablation, Fold (to A0=0.10), Radially Converged No-Slip Outer-Wall 6-Mode & Stochastic Flip ----
    print("\n--- Phase 2: Ablation, Fold to A0=0.10, nr=14/20 Outer-Wall 6-Mode Quench & Stochastic Flip ---")
    def _bell_nl(psi=0.25, init="bulk_k0", A_eq=0.04, t_end=140.0, noslip_baf=True, beta=0.05,
                 kappa_nl=KAPPA_NL, feed_nl=True, noise_spec=None, nx=32, nr=10, eta_stretch=0.0,
                 outer_wall_noslip=False, prim_base=None):
        cav = cav60_nl if beta > 0.055 else cav50_nl
        if prim_base is None:
            prim_base = wakes["wake_bell_40"]["prim_3d"] if noslip_baf else axi_res["axi_32"]["prim_axi"]
        return dict(
            nx=nx, nr=nr, nth=40, t_end=t_end, mode="bell_smooth", Re=500.0, eta_stretch=eta_stretch,
            outer_wall_noslip=outer_wall_noslip, init_type=init, A_eq=A_eq, n_p=0.34, kappa_nl=kappa_nl,
            feed_spec={"psi": psi, "nonlinear": feed_nl, "check_valve": True},
            n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=noslip_baf, cav_spec=cav, exact_port_area=True,
            prim_base=prim_base, noise_spec=noise_spec, record_stride=32,
        )

    p2_jobs = {
        # 2A: 3-way mechanism ablation (ablat_full extended to t=200 for saturated amplitude -> Section 6!)
        "ablat_full": _bell_nl(psi=0.25, init="bulk_k0", A_eq=0.04, t_end=200.0, noslip_baf=True, kappa_nl=KAPPA_NL, feed_nl=True),
        "ablat_lin_flame": _bell_nl(psi=0.25, init="bulk_k0", A_eq=0.04, t_end=140.0, noslip_baf=True, kappa_nl=0.0, feed_nl=True),
        "ablat_lin_feed": _bell_nl(psi=0.25, init="bulk_k0", A_eq=0.04, t_end=140.0, noslip_baf=True, kappa_nl=KAPPA_NL, feed_nl=False),
        # 2B: Extended 2D (psi, A0) subcritical k=0 fold map (up to A0=0.10 at psi=0.35 -> C1!)
        "fold_p20_A02": _bell_nl(psi=0.20, init="bulk_k0", A_eq=0.02, t_end=140.0),
        "fold_p20_A04": _bell_nl(psi=0.20, init="bulk_k0", A_eq=0.04, t_end=140.0),
        "fold_p25_A02": _bell_nl(psi=0.25, init="bulk_k0", A_eq=0.02, t_end=140.0),
        "fold_p28_A04": _bell_nl(psi=0.28, init="bulk_k0", A_eq=0.04, t_end=140.0),
        "fold_p28_A06": _bell_nl(psi=0.28, init="bulk_k0", A_eq=0.06, t_end=140.0),
        "fold_p30_A04": _bell_nl(psi=0.30, init="bulk_k0", A_eq=0.04, t_end=140.0),
        "fold_p30_A06": _bell_nl(psi=0.30, init="bulk_k0", A_eq=0.06, t_end=140.0),
        "fold_p35_A04": _bell_nl(psi=0.35, init="bulk_k0", A_eq=0.04, t_end=140.0),
        "fold_p35_A06": _bell_nl(psi=0.35, init="bulk_k0", A_eq=0.06, t_end=140.0),
        "fold_p35_A08": _bell_nl(psi=0.35, init="bulk_k0", A_eq=0.08, t_end=140.0),
        "fold_p35_A10": _bell_nl(psi=0.35, init="bulk_k0", A_eq=0.10, t_end=140.0),
        # 3C: Radially converged (32x14x40, exact-area ports, slip baffles) Adiabatic No-Slip Outer-Wall 6-Mode Bomb Audit (C4!)
        "ow14_ns_1T": _bell_nl(psi=0.35, init="spin_1T", A_eq=0.04, t_end=140.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=True, prim_base=axi_res["axi_32_st_ns"]["prim_axi"]),
        "ow14_ns_st1T": _bell_nl(psi=0.35, init="stand_1T", A_eq=0.04, t_end=140.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=True, prim_base=axi_res["axi_32_st_ns"]["prim_axi"]),
        "ow14_ns_2T": _bell_nl(psi=0.35, init="spin_2T", A_eq=0.04, t_end=120.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=True, prim_base=axi_res["axi_32_st_ns"]["prim_axi"]),
        "ow14_ns_1R": _bell_nl(psi=0.35, init="1R", A_eq=0.04, t_end=140.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=True, prim_base=axi_res["axi_32_st_ns"]["prim_axi"]),
        "ow14_ns_1L": _bell_nl(psi=0.35, init="1L", A_eq=0.04, t_end=140.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=True, prim_base=axi_res["axi_32_st_ns"]["prim_axi"]),
        "ow14_ns_k0": _bell_nl(psi=0.35, init="bulk_k0", A_eq=0.04, t_end=140.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=True, prim_base=axi_res["axi_32_st_ns"]["prim_axi"]),
        # Free-slip failure across nr=14 (unif & stretched) & nr=20 vs no-slip nr=20 convergence (C4, M3!)
        "ow14_u_sf_1T": _bell_nl(psi=0.35, init="spin_1T", A_eq=0.04, t_end=120.0, noslip_baf=False, nr=14, eta_stretch=0.0, outer_wall_noslip=False, prim_base=axi_res["axi_32_u14_sf"]["prim_axi"]),
        "ow14_sf_1T": _bell_nl(psi=0.35, init="spin_1T", A_eq=0.04, t_end=120.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=False, prim_base=axi_res["axi_32_st_sf"]["prim_axi"]),
        "ow20_sf_1T": _bell_nl(psi=0.35, init="spin_1T", A_eq=0.04, t_end=100.0, noslip_baf=False, nr=20, eta_stretch=1.6, outer_wall_noslip=False, prim_base=axi_res["axi_32x20_st_sf"]["prim_axi"]),
        "ow20_ns_1T": _bell_nl(psi=0.35, init="spin_1T", A_eq=0.04, t_end=120.0, noslip_baf=False, nr=20, eta_stretch=1.6, outer_wall_noslip=True, prim_base=axi_res["axi_32x20_st_ns"]["prim_axi"]),
        # 4B: Hardened Stochastic Audit -- free-slip cliff, linear-flame control, noise-off persistence & no-slip wall flip (C2!)
        "stoc_p25_s0005": _bell_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, noise_spec={"sigma": 0.0005, "seed": 11}),
        "stoc_p25_s0010_lin": _bell_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, kappa_nl=0.0, noise_spec={"sigma": 0.0010, "seed": 11}),
        "stoc_p25_s0010": _bell_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, noise_spec={"sigma": 0.0010, "seed": 11}),
        "stoc_p25_s0020_off": _bell_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=170.0, noslip_baf=False, noise_spec={"sigma": 0.0020, "seed": 11, "t_off": 100.0}),
        "stoc_ow_sf_p25_s0020": _bell_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=False, prim_base=axi_res["axi_32_st_sf"]["prim_axi"], noise_spec={"sigma": 0.0020, "seed": 11}),
        "stoc_ow_ns_p25_s0020": _bell_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=True, prim_base=axi_res["axi_32_st_ns"]["prim_axi"], noise_spec={"sigma": 0.0020, "seed": 11}),
        "stoc_ow_ns_p35_s0020": _bell_nl(psi=0.35, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=True, prim_base=axi_res["axi_32_st_ns"]["prim_axi"], noise_spec={"sigma": 0.0020, "seed": 11}),
    }

    p2_res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_sim_task, (k, kw, cpath(f"p2_{k}"))) for k, kw in p2_jobs.items()]
        done_cnt = 0
        for fut in as_completed(futs):
            name, out, dt = fut.result(); p2_res[name] = out; done_cnt += 1; fresh_compute_sec += dt
            if dt > 0.0:
                print(f"    [{done_cnt:2d}/{len(p2_jobs)}] {name} ({dt:.1f}s)")

    # Coupled-path Brownian dt-invariance exact metrics (M5!)
    dc, df = p1_res["dtpair_coarse"], p1_res["dtpair_fine"]
    tc = dc["t"]; m_dt = tc >= 10.0
    e_c = dc["e_ch"][m_dt]; e_f = np.interp(tc[m_dt], df["t"], df["e_ch"])
    p1t1l_c = dc["pe_1t1l"][m_dt]; p1t1l_f = np.interp(tc[m_dt], df["t"], df["pe_1t1l"])
    pm_c = dc["p_mean"][m_dt]; pm_f = np.interp(tc[m_dt], df["t"], df["p_mean"])
    dt_pair_summary = {
        "dt_coarse": dt_c, "dt_fine": dt_f,
        "mean_e_coarse": float(np.mean(e_c)), "mean_e_fine": float(np.mean(e_f)),
        "mean_e_ratio": float(np.mean(e_c) / np.mean(e_f)),
        "rel_l2_e_ch": float(np.linalg.norm(e_c - e_f) / max(np.linalg.norm(e_f), 1e-30)),
        "rel_l2_pe_1t1l": float(np.linalg.norm(p1t1l_c - p1t1l_f) / max(np.linalg.norm(p1t1l_f), 1e-30)),
        "rel_l2_p_mean": float(np.linalg.norm(pm_c - pm_f) / max(np.linalg.norm(pm_f), 1e-30)),
    }

    # Noise-off persistence summary (t in [100, 170])
    doff = p2_res["stoc_p25_s0020_off"]; toff = doff["t"]
    m_pre = (toff >= 90.0) & (toff <= 100.0); m_post = (toff >= 150.0) & (toff <= 170.0)
    noise_off_summary = {
        "e_pre_90_100": float(np.mean(doff["e_ch"][m_pre])),
        "e_post_150_170": float(np.mean(doff["e_ch"][m_post])),
        "slope_e_100_170": fit_lin_envelope(toff, doff["e_ch"], 100.0, 170.0),
        "slope_1t1l_100_170": fit_lin_envelope(toff, doff["pe_1t1l"], 100.0, 170.0),
        "p_peak_post_150_170": float(np.mean(doff["p_peak"][m_post])),
    }

    # Same-grid disk benchmark summary (M1 & M2!)
    disk_pde = {
        k: summarize_lin(p1_res[k], "1T" if "1T" in k else ("2T" if "2T" in k else ("1R" if "1R" in k else "1L")), t0=6.0)
        for k in ("disk_1T_sf_20", "disk_1T_sf_28", "disk_1T_ns_unif12", "disk_1T_ns_st12", "disk_1T_ns_st20", "disk_1T_ns_st28",
                  "disk_2T_sf_20", "disk_2T_ns_st20", "disk_1R_sf_20", "disk_1R_ns_st20", "disk_1L_sf_20", "disk_1L_ns_st20")
    }
    same_grid_increments = {
        "1T_nr20": {"pde_delta": disk_pde["disk_1T_ns_st20"]["alpha_mode"] - disk_pde["disk_1T_sf_20"]["alpha_mode"], "exact_delta": cheb_outer["1T"]["delta_alpha"]},
        "1T_nr28": {"pde_delta": disk_pde["disk_1T_ns_st28"]["alpha_mode"] - disk_pde["disk_1T_sf_28"]["alpha_mode"], "exact_delta": cheb_outer["1T"]["delta_alpha"]},
        "2T_nr20": {"pde_delta": disk_pde["disk_2T_ns_st20"]["alpha_mode"] - disk_pde["disk_2T_sf_20"]["alpha_mode"], "exact_delta": cheb_outer["2T"]["delta_alpha"]},
        "1R_nr20": {"pde_delta": disk_pde["disk_1R_ns_st20"]["alpha_mode"] - disk_pde["disk_1R_sf_20"]["alpha_mode"], "exact_delta": cheb_outer["1R"]["delta_alpha"]},
        "1L_nr20": {"pde_delta": disk_pde["disk_1L_ns_st20"]["alpha_mode"] - disk_pde["disk_1L_sf_20"]["alpha_mode"], "exact_delta": cheb_outer["1L"]["delta_alpha"]},
    }
    for v in same_grid_increments.values():
        v["rel_err_pct"] = float(abs(v["pde_delta"] - v["exact_delta"]) / abs(v["exact_delta"]) * 100.0) if abs(v["exact_delta"]) > 1e-12 else None

    metrics = {
        "meta": {
            "entry": "018-hardened-pr15", "Re": 500.0, "M_c": 0.12, "n_p": 0.34, "omega_hp": 0.50,
            "exact_port_area": True, "wall_sec_this_run": round(time.time() - t_start, 1),
            "fresh_cpu_sec_this_run": round(fresh_compute_sec, 1), "cache_used": fresh_compute_sec < 10.0,
            "reference_full_run_wall_sec": 22899.0, "reference_full_run_cpu_sec": 158718.0,
        },
        "exp1_stokes_walls": {
            "cons_stretched_noslip_wavy": {
                "gcl_x_identity": float(p1_res["cons_stretched_noslip_wavy"]["gcl_x"]),
                "gcl_r_identity": float(p1_res["cons_stretched_noslip_wavy"]["gcl_r"]),
                "mass": float(p1_res["cons_stretched_noslip_wavy"]["max_cons"][0]),
                "ang_mom": float(p1_res["cons_stretched_noslip_wavy"]["max_cons"][3]),
                "energy": float(p1_res["cons_stretched_noslip_wavy"]["max_cons"][4]),
            },
            "exact_cheb_outer": cheb_outer,
            "exact_cheb_faceplate": {
                "re_inf_alpha": float(cheb_fp_inf.real), "re_inf_omega": float(cheb_fp_inf.imag),
                "re_500_alpha": float(cheb_fp_500.real), "re_500_omega": float(cheb_fp_500.imag),
                "dx0_strx20": float(build_3d_geom(48, 12, 40, mode="straight", x_stretch=2.0)["dx_c"][0]),
            },
            "disk_pde": disk_pde,
            "same_grid_increments": same_grid_increments,
            "faceplate_pde": {k: summarize_lin(p1_res[k], "1T", t0=6.0) for k in ("fp_unif_inf", "fp_unif_500", "fp_strx_inf", "fp_strx_500")},
        },
        "exp2_k0_fold_and_ablation": {
            "ode0d_ablation": ode0d_ablat,
            "lin_k0_sweep_noslip_wake": {k: summarize_lin(p1_res[k], "k0", t0=15.0) for k in ("lin_k0_p15", "lin_k0_p20", "lin_k0_p25", "lin_k0_p30", "lin_k0_p35")},
            "ablation_3d": {k: summarize_nl(p2_res[k]) for k in ("ablat_full", "ablat_lin_flame", "ablat_lin_feed")},
            "fold_map": {k: summarize_nl(p2_res[k]) for k in ("fold_p20_A02", "fold_p20_A04", "fold_p25_A02", "ablat_full", "fold_p28_A04", "fold_p28_A06", "fold_p30_A04", "fold_p30_A06", "fold_p35_A04", "fold_p35_A06", "fold_p35_A08", "fold_p35_A10")},
        },
        "exp3_bell_outer_wall": {
            "axi_bases": {
                k: {
                    ("M_throat_wall_cell" if kk == "M_throat_wall" else ("M_exit_wall_cell" if kk == "M_exit_wall" else kk)): v
                    for kk, v in axi_res[k].items() if not isinstance(v, np.ndarray)
                }
                for k in ("axi_32_st_sf", "axi_32_st_ns", "axi_32x20_st_sf", "axi_32x20_st_ns")
            },
            "drift_bell_st_ns_eq": {
                "base_rhs_max": float(p1_res["drift_bell_st_ns_eq"]["base_rhs_max"]),
                "quiescent_err": float(p1_res["drift_bell_st_ns_eq"]["quiescent_err"]),
                "e_ch_end": float(p1_res["drift_bell_st_ns_eq"]["e_ch"][-1]),
            },
            "lin_outer_wall": {
                k: summarize_lin(p1_res[k], "1L" if "1L" in k else ("1R" if "1R" in k else "1T"), t0=10.0)
                for k in ("bell_cold_sf_1T", "bell_cold_ns_1T", "bell_cold_sf_1L", "bell_cold_ns_1L", "bell_cold_sf_1R", "bell_cold_ns_1R",
                          "bell20_cold_sf_1T", "bell20_cold_ns_1T", "bell20_cold_sf_1L", "bell20_cold_ns_1L", "bell20_cold_sf_1R", "bell20_cold_ns_1R",
                          "bell_hot_sf_tri50", "bell_hot_ns_tri50")
            },
            "ow14_ns_6mode_psi35": {k: summarize_nl(p2_res[k]) for k in ("ow14_ns_1T", "ow14_ns_st1T", "ow14_ns_2T", "ow14_ns_1R", "ow14_ns_1L", "ow14_ns_k0")},
            "radial_convergence_1T": {k: summarize_nl(p2_res[k]) for k in ("ow14_u_sf_1T", "ow14_sf_1T", "ow20_sf_1T", "ow14_ns_1T", "ow20_ns_1T")},
        },
        "exp4_stochastic_triggering": {
            "noise_projection_bias": noise_proj_bias,
            "coupled_dt_invariance": dt_pair_summary,
            "noise_off_persistence": noise_off_summary,
            "escape_runs": {
                k: summarize_nl(p2_res[k]) for k in (
                    "stoc_p25_s0005", "stoc_p25_s0010_lin", "stoc_p25_s0010", "stoc_p25_s0020_off",
                    "stoc_ow_sf_p25_s0020", "stoc_ow_ns_p25_s0020", "stoc_ow_ns_p35_s0020",
                )
            },
        },
    }

    print("\n--- Summary Exp 1: Same-Grid Outer-Wall Kirchhoff-Stokes ---")
    for k, v in same_grid_increments.items():
        err_str = f"{v['rel_err_pct']:.2f}%" if v["rel_err_pct"] is not None else "exact 0"
        print(f"  {k:10s}: PDE={v['pde_delta']:+.5f} vs exact={v['exact_delta']:+.5f} ({err_str})")
    print("\n--- Summary Exp 2: Matched Linear k=0, 3D Ablation & Fold to A0=0.10 ---")
    for k, v in metrics["exp2_k0_fold_and_ablation"]["lin_k0_sweep_noslip_wake"].items():
        print(f"  {k:12s}: a_k0={v['alpha_mode']:+.5f}, w={v['omega']:.4f}")
    for k, v in metrics["exp2_k0_fold_and_ablation"]["fold_map"].items():
        print(f"  {k:16s}: P_late={v['p_peak_late']:6.3f}% (end={v['p_peak_end']:6.3f}%), E={v['e_wave_late']:.2e}, slp={v['slope_tail']:+.4f}")
    print("\n--- Summary Exp 3: nr=14/20 Outer-Wall Cold & Radially Converged 6-Mode Quench ---")
    for k, v in metrics["exp3_bell_outer_wall"]["lin_outer_wall"].items():
        print(f"  {k:20s}: a_ch={v['alpha_ch']:+.5f}, a_mode={v['alpha_mode']:+.5f}, w={v['omega']:.4f}")
    for grp in ("ow14_ns_6mode_psi35", "radial_convergence_1T"):
        print(f"  [{grp}]")
        for k, v in metrics["exp3_bell_outer_wall"][grp].items():
            print(f"    {k:14s}: P_late={v['p_peak_late']:6.3f}% (end={v['p_peak_end']:6.3f}%), E={v['e_wave_late']:.2e}, dom={v['dom_mode']:4s}, slp={v['slope_tail']:+.4f}")
    print("\n--- Summary Exp 4: Coupled Brownian dt-Invariance & No-Slip Outer-Wall Stochastic Flip ---")
    print("  coupled_dt_invariance:", dt_pair_summary)
    print("  noise_off_persistence:", noise_off_summary)
    for k, v in metrics["exp4_stochastic_triggering"]["escape_runs"].items():
        print(f"  {k:22s}: P_late={v['p_peak_late']:6.3f}%, E={v['e_wave_late']:.2e}, dom={v['dom_mode']:4s}, k0%={100*v['frac_k0_of_pe']:4.1f}%, 1T1L%={100*v['frac_1t1l_of_pe']:4.1f}%, slp={v['slope_tail']:+.4f}")

    with open(RESULTS_DIR / "exp018_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics -> {RESULTS_DIR / 'exp018_metrics.json'}")

    # -----------------------------------------------------------------------
    # Figure 1: Same-Grid Outer-Wall Kirchhoff-Stokes, nr=14->20 Cold Bell & Radial Rescue
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)

    ax = axes[0]
    modes_b = ["1T", "2T", "1R", "1L"]; x_pos = np.arange(len(modes_b)); w_bar = 0.25
    ax.bar(x_pos - w_bar, [-cheb_outer[m]["delta_alpha"] for m in modes_b], width=w_bar, color="#1d4ed8", label="Exact Cheb wall $\\Delta\\alpha$")
    ax.bar(x_pos, [-same_grid_increments[f"{m}_nr20"]["pde_delta"] for m in modes_b], width=w_bar, color="#ea580c", label="Same-grid 3D PDE ($n_r=20$)")
    ax.bar(x_pos + w_bar, [abs(disk_pde[f"disk_{m}_sf_20"]["alpha_mode"] - cheb_outer[m]["sf_alpha"]) for m in modes_b], width=w_bar, color="#94a3b8", label="SF numerical damping error")
    ax.set_xticks(x_pos); ax.set_xticklabels(modes_b); ax.set_ylim(0.0, 0.064)
    ax.set_ylabel(r"Damping increment / error ($-\Delta\alpha$)")
    ax.set_title("(a) Same-Grid Outer-Wall Stokes Increment\n($n_r=20$: 2.4–3.3%, $n_r=28$ $1T$: 1.5%; SF error shown)")
    ax.legend(fontsize=7.8, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    c_modes = ["1T", "1L (mode)", "1L ($E_{\\mathrm{ch}}$)", "1R"]
    xc_p = np.arange(len(c_modes)); wb2 = 0.32
    lo = metrics["exp3_bell_outer_wall"]["lin_outer_wall"]
    d14 = [
        -(lo["bell_cold_ns_1T"]["alpha_mode"] - lo["bell_cold_sf_1T"]["alpha_mode"]),
        -(lo["bell_cold_ns_1L"]["alpha_mode"] - lo["bell_cold_sf_1L"]["alpha_mode"]),
        -(lo["bell_cold_ns_1L"]["alpha_ch"] - lo["bell_cold_sf_1L"]["alpha_ch"]),
        -(lo["bell_cold_ns_1R"]["alpha_mode"] - lo["bell_cold_sf_1R"]["alpha_mode"]),
    ]
    d20 = [
        -(lo["bell20_cold_ns_1T"]["alpha_mode"] - lo["bell20_cold_sf_1T"]["alpha_mode"]),
        -(lo["bell20_cold_ns_1L"]["alpha_mode"] - lo["bell20_cold_sf_1L"]["alpha_mode"]),
        -(lo["bell20_cold_ns_1L"]["alpha_ch"] - lo["bell20_cold_sf_1L"]["alpha_ch"]),
        -(lo["bell20_cold_ns_1R"]["alpha_mode"] - lo["bell20_cold_sf_1R"]["alpha_mode"]),
    ]
    ax.bar(xc_p - wb2 / 2, d14, width=wb2, color="#60a5fa", label="Smooth bell $32\\times 14$ ($\\beta_\\eta=1.6$)")
    ax.bar(xc_p + wb2 / 2, d20, width=wb2, color="#1e3a8a", label="Smooth bell $32\\times 20$ ($\\beta_\\eta=1.6$)")
    ax.set_xticks(xc_p); ax.set_xticklabels(c_modes, fontsize=8.5); ax.set_ylim(0.0, 0.062)
    ax.set_ylabel(r"Cold-bell no-slip minus free-slip $-\Delta\alpha$")
    ax.set_title("(b) Curved-Bell Outer-Wall Grid Convergence\n(1T/1L converge; 1R halves at $n_r=20$)")
    ax.legend(fontsize=8.0, loc="upper right"); ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    for key, lbl, col, ls in [
        ("ow14_u_sf_1T", "Free-slip $32\\times 14$ unif (regrows)", "#f97316", ":"),
        ("ow14_sf_1T", "Free-slip $32\\times 14$ str (regrows)", "#dc2626", "-"),
        ("ow20_sf_1T", "Free-slip $32\\times 20$ str (regrows)", "#991b1b", "--"),
        ("ow14_ns_1T", "No-slip $32\\times 14$ str (quenches)", "#1d4ed8", "-"),
        ("ow20_ns_1T", "No-slip $32\\times 20$ str (quenches)", "#059669", "--"),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["e_ch"], 1e-11), color=col, ls=ls, lw=2.0, label=f"{lbl} ({s['p_peak_end']:.2f}%)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title("(c) Radial Convergence of 5% $1T$ Quench\n(Free-slip fails at $n_r \\geq 14$; no-slip survives $n_r=20$)")
    ax.legend(fontsize=7.4, loc="lower left"); ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp018_stokes_outer_wall_bell.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: 3D k=0 Ablation, Extended 2D Fold (to A0=0.10) & No-Slip Outer-Wall 6-Mode Quench
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)

    ax = axes[0]
    for key, lbl, col, ls in [
        ("ablat_full", "Full nonlinear (cubic flame + check-valve)", "#dc2626", "-"),
        ("ablat_lin_flame", "Linear flame ($\\kappa_{\\mathrm{nl}}=0$) + NL check-valve", "#2563eb", "--"),
        ("ablat_lin_feed", "Cubic flame ($\\kappa_{\\mathrm{nl}}=4.5$) + linear feed", "#059669", "-."),
        ("fold_p35_A04", "Full nonlinear at $\\psi=0.35, A_0=0.04$", "#7c3aed", ":"),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["e_ch"], 1e-11), color=col, ls=ls, lw=2.0, label=f"{lbl} ({s['p_peak_late']:.2f}%)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title("(a) 3D $k=0$ Mechanism Ablation ($\\psi=0.25$)\n(Cubic flame drives subcritical chug; $t=200$ sat.)")
    ax.legend(fontsize=7.4, loc="lower left"); ax.grid(alpha=0.25)

    ax = axes[1]
    fold_pts = [
        (0.20, 0.02, "fold_p20_A02"), (0.20, 0.04, "fold_p20_A04"),
        (0.25, 0.02, "fold_p25_A02"), (0.25, 0.04, "ablat_full"),
        (0.28, 0.04, "fold_p28_A04"), (0.28, 0.06, "fold_p28_A06"),
        (0.30, 0.04, "fold_p30_A04"), (0.30, 0.06, "fold_p30_A06"),
        (0.35, 0.04, "fold_p35_A04"), (0.35, 0.06, "fold_p35_A06"),
        (0.35, 0.08, "fold_p35_A08"), (0.35, 0.10, "fold_p35_A10"),
    ]
    tx, ty, qx, qy = [], [], [], []
    for psi_v, a_v, k in fold_pts:
        s = summarize_nl(p2_res[k])
        if (s["p_peak_late"] > 4.0) and (s["slope_tail"] > -0.002):
            tx.append(psi_v); ty.append(a_v)
        else:
            qx.append(psi_v); qy.append(a_v)
    ax.scatter(tx, ty, s=110, marker="X", color="#dc2626", zorder=5, label="Sustained $k=0$ chugging")
    ax.scatter(qx, qy, s=95, marker="o", color="#059669", zorder=5, label="Decaying $k=0$")
    psis_l = [0.15, 0.20, 0.25, 0.30, 0.35]
    alps_l = [metrics["exp2_k0_fold_and_ablation"]["lin_k0_sweep_noslip_wake"][f"lin_k0_p{int(round(p*100))}"]["alpha_mode"] for p in psis_l]
    for i in range(len(psis_l) - 1):
        if alps_l[i] >= 0.0 and alps_l[i + 1] <= 0.0:
            psi_lc = psis_l[i] + (0.0 - alps_l[i]) * (psis_l[i + 1] - psis_l[i]) / (alps_l[i + 1] - alps_l[i])
            ax.axvline(psi_lc, color="#1d4ed8", ls="--", lw=1.8, label=f"Linear $\\psi_{{\\mathrm{{crit}}}} \\approx {psi_lc:.3f}$")
            break
    ax.set_xlabel(r"Feed stiffness $\psi = \Delta\bar{p}_{\mathrm{inj}}/\bar{p}$")
    ax.set_ylabel(r"Initial bulk pulse amplitude $A_0$")
    ax.set_title("(b) Extended 2D $(\\psi, A_0)$ $k=0$ Fold Map\n($A_{\\mathrm{crit}}(0.35) \\in (0.06, 0.10]$; $\\psi_{\\mathrm{fold}} > 0.35$)")
    ax.set_xlim(0.18, 0.37); ax.set_ylim(0.0, 0.125)
    ax.legend(fontsize=7.8, loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[2]
    for key, lbl, col, ls in [
        ("ow14_ns_1T", "32x14 No-slip wall $1T$", "#1d4ed8", "-"),
        ("ow14_ns_st1T", "32x14 No-slip wall $st1T$", "#0891b2", "--"),
        ("ow14_ns_2T", "32x14 No-slip wall $2T$", "#7c3aed", "-."),
        ("ow14_ns_1R", "32x14 No-slip wall $1R$", "#d97706", ":"),
        ("ow14_ns_1L", "32x14 No-slip wall $1L$", "#059669", "-"),
        ("ow14_ns_k0", "32x14 No-slip wall $k=0$", "#e11d48", "-"),
        ("ow20_ns_1T", "32x20 No-slip wall $1T$", "#0f172a", "--"),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["e_ch"], 1e-11), color=col, ls=ls, lw=1.9, label=f"{lbl} ({s['p_peak_end']:.3f}%)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title("(c) Radially Converged 6-Mode Bomb Quench\n(No-slip outer wall + $\\psi=0.35$, $A_0=0.04$)")
    ax.legend(fontsize=7.3, loc="lower left"); ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp018_k0_subcritical_fold_all6.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 3: Coupled Brownian dt-Invariance, Free-Slip Cliff & No-Slip Outer-Wall Flip
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    ax = axes[0]
    for key, lbl, col, ls in [
        ("stoc_p25_s0005", "Free-slip $\\psi=0.25, \\sigma=0.0005$ (linear)", "#64748b", ":"),
        ("stoc_p25_s0010_lin", "Free-slip $\\kappa_{\\mathrm{nl}}=0, \\sigma=0.0010$ (linear)", "#94a3b8", "-."),
        ("stoc_p25_s0010", "Free-slip $\\psi=0.25, \\sigma=0.0010$ (1T1L esc.)", "#f97316", "-"),
        ("stoc_p25_s0020_off", "Free-slip $\\sigma=0.0020$, off $t=100$ (persists!)", "#dc2626", "--"),
        ("stoc_ow_sf_p25_s0020", "32x14 Free-slip $\\psi=0.25, \\sigma=0.0020$ (1T1L)", "#2563eb", "-"),
        ("stoc_ow_ns_p25_s0020", "32x14 No-slip $\\psi=0.25, \\sigma=0.0020$ ($k=0$ flip!)", "#7c3aed", "-"),
        ("stoc_ow_ns_p35_s0020", "32x14 No-slip $\\psi=0.35, \\sigma=0.0020$", "#059669", "-"),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["e_ch"], 1e-10), color=col, ls=ls, lw=1.85,
                    label=f"{lbl} ({s['p_peak_late']:.2f}%, {s['dom_mode']})")
    ax.axvline(100.0, color="#dc2626", ls=":", lw=1.2, alpha=0.6)
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title(f"(a) Stochastic Escape, Persistence & Outer-Wall Flip\n(Coupled Brownian $dt$-inv. ratio = {dt_pair_summary['mean_e_ratio']:.4f})")
    ax.set_ylim(1e-7, 4e-3); ax.legend(fontsize=7.2, loc="lower right"); ax.grid(alpha=0.25)

    ax = axes[1]
    show_keys = [
        ("stoc_p25_s0005", "FS p25\n0.0005"),
        ("stoc_p25_s0010_lin", "FS lin\n0.0010"),
        ("stoc_p25_s0010", "FS p25\n0.0010"),
        ("stoc_ow_sf_p25_s0020", "32x14 FS\np25 0.002"),
        ("stoc_ow_ns_p25_s0020", "32x14 NS\np25 0.002"),
        ("stoc_ow_ns_p35_s0020", "32x14 NS\np35 0.002"),
    ]
    xs = np.arange(len(show_keys)); wb = 0.26
    er = metrics["exp4_stochastic_triggering"]["escape_runs"]
    ax.bar(xs - wb, [er[k]["pe_mean_late"] for k, _ in show_keys], width=wb, color="#dc2626", label=r"$PE_{k=0}$ (bulk chug)")
    ax.bar(xs, [er[k]["pe_1t1l_late"] for k, _ in show_keys], width=wb, color="#2563eb", label=r"$PE_{1T1L}$ (mixed transverse)")
    ax.bar(xs + wb, [er[k]["pe_1t_late"] for k, _ in show_keys], width=wb, color="#059669", label=r"$PE_{1T}$ (pure $1T$)")
    ax.set_yscale("log"); ax.set_ylim(2e-7, 1e-3)
    ax.set_xticks(xs); ax.set_xticklabels([lbl for _, lbl in show_keys], fontsize=8.0)
    ax.set_ylabel(r"Late mean modal potential energy $\langle PE_m \rangle$")
    ax.set_title(f"(b) Outer-Wall Flip: Free-Slip ($1T1L$) vs. No-Slip ($k=0$)\n(Noise basis has {noise_proj_bias['total_variance_ratio_1t1l_vs_k0']:.2f}$\\times$ projection bias into $1T1L$)")
    ax.legend(fontsize=8.0, loc="upper left", ncol=3); ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp018_stochastic_triggering_audit.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Done in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
