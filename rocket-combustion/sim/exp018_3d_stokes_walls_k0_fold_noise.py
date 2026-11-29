"""
Entry 018: Stretched-Grid Outer-Wall & Faceplate Stokes Layers, Subcritical k=0
Bell-Chugging Fold, Simultaneous All-6-Mode Quench & Stochastic Turbulence Triggering
=====================================================================================

Builds directly on hardened Entry 017 (commit d5f6e39, Peer Review #14) and closes
four concrete 3D thermoacoustic open problems from Entries 015-017:

1. Exp 1 -- Stretched-Grid 3D NS Conservation, Exact Kirchhoff-Stokes Outer-Wall
   Benchmark & Faceplate Stokes-Layer Resolution (Resolves Review #12 C1):
   - Generalizes the metric-corrected 3D cylindrical FV solver to arbitrary smooth
     stretched axial (x) and radial (eta) grids while preserving exact discrete GCL
     (~1e-17) and curved-bell adiabatic no-slip mass/energy conservation (~1e-16).
   - Implements an exact curved-wall adiabatic no-slip outer wall (u=v=w=0, q_n=0,
     zero wall work) and benchmarks 1T, 2T, 1R, and 1L against an independent exact
     parity-folded radial Chebyshev linearized cylindrical NS eigen-solver
     (1T: -0.02453, 2T: -0.05972, 1R: 0.0000 wall increment, 1L: -0.05619 at Re=500).
   - Clusters axial cells near the x=0 injector faceplate (dx_0 ~ 0.005 << delta=0.047)
     to resolve Entry 015 Peer Review #12's faceplate Stokes layer with the correct
     physical viscous sign (Re=inf -> Re=500) matching no-slip Chebyshev (-0.09392).

2. Exp 2 -- Mechanism Ablation, Exact 2D (psi, A_0) Subcritical k=0 Bell-Chugging
   Fold & Verified Simultaneous All-6-Mode Smooth-Bell Quench at psi = 0.35:
   - Pairs a 0D lumped nonlinear bulk-chugging ODE with a 3-way full-3D smooth-bell
     ablation (full nonlinear vs. linear flame kappa_nl=0 vs. linearized feed) to
     isolate whether cubic flame amplification or square-root check-valve choking
     drives Entry 017's subcritical k=0 triggering at psi = 0.25.
   - Maps linear bulk_k0 eigenvalues across psi in [0.15, 0.35] and the 2D (psi, A_0)
     nonlinear triggering fold, locating the exact saddle-node fold psi_fold.
   - Verifies simultaneous all-6-mode quench (spin_1T, stand_1T, spin_2T, 1R, 1L,
     bulk_k0) at psi = 0.35 (5.0% tri50_clip, slip & no-slip, plus 36x12x40 audit).

3. Exp 3 -- Adiabatic No-Slip Outer Chamber/Nozzle Wall in the True-3D Smooth Bell:
   - Relaxes a stretched-eta (32x14, deta_wall << delta) adiabatic no-slip outer-wall
     transonic smooth bell steady base (Re=500, rhs < 1e-8), verifies zero quiescent
     drift, demonstrates selective Kirchhoff-Stokes cold-bell damping (boosting 1T & 1L
     while leaving 1R nearly untouched), and audits hot linear/nonlinear impact.

4. Exp 4 -- Noiray-Schuermans Stochastic Turbulence Triggering Audit:
   - Adds exact dt-invariant Euler-Maruyama/Heun broadband turbulent combustion noise
     (verified across cfl=0.28 vs. 0.14 and against the linear fluctuation-dissipation
     law <PE_m> ~ sigma^2 / (2 |alpha_m|)) exciting all 6 modes simultaneously.
   - Measures stochastic noise-escape thresholds and first-escaping modes across
     (5.0%, psi=0.25), (5.0%, psi=0.35), and (6.0%, psi=0.35) ensembles.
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
    """Exact parity-folded radial Chebyshev linearized cylindrical NS eigen-solver
    for adiabatic stress-free or adiabatic no-slip outer wall at r = 1."""
    assert N % 2 == 1
    x, D = cheb_diff(N); D2 = D @ D; M = (N + 1) // 2; r = x[:M]
    def fold(A, s):
        return A[:M, :M] + s * A[:M, M:][:, ::-1]
    se = 1.0 if (m % 2 == 0) else -1.0
    so = -se
    D1e, D2e = fold(D, se), fold(D2, se)
    D1o, D2o = fold(D, so), fold(D2, so)
    invr = np.diag(1.0 / r); invr2 = np.diag(1.0 / (r * r)); I = np.eye(M)
    mu = 1.0 / Re; Tbar = 1.0 / GAMMA

    Du = 1j * kx * I; Dv = D1o + invr; Dw = 1j * m * invr
    Le = D2e + invr @ D1e - (m * m) * invr2 - (kx * kx) * I
    Lo = D2o + invr @ D1o - (m * m + 1.0) * invr2 - (kx * kx) * I

    A = np.zeros((5 * M, 5 * M), dtype=complex)
    B = np.eye(5 * M, dtype=complex)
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
    A[2 * M, 2 * M] = 1.0                  # ur(1) = 0
    A[4 * M, 4 * M:5 * M] = D1e[0, :]      # dT/dr(1) = 0 (adiabatic)
    if noslip:
        A[M, M] = 1.0                      # ux(1) = 0
        A[3 * M, 3 * M] = 1.0              # ut(1) = 0
    else:
        A[M, M:2 * M] = D1e[0, :]          # dux/dr(1) = 0
        A[3 * M, 3 * M:4 * M] = D1o[0, :] - I[0, :]  # tau_rt(1) = 0

    vals = eig(A, B, right=False)
    vals = vals[np.isfinite(vals) & (np.abs(vals) < 1e3) & (vals.imag > 0.5) & (vals.real > -0.5) & (vals.real < 0.1)]
    if m == 1 and kx == 0.0:
        wt = S11
    elif m == 2 and kx == 0.0:
        wt = S21
    elif m == 0 and kx == 0.0:
        wt = S02
    else:
        wt = kx
    return complex(vals[np.argmin(np.abs(vals.imag - wt))])


def analytic_kirchhoff_stokes_outer_wall(m: int, kx: float, Re: float) -> float:
    """Leading-order adiabatic no-slip outer-wall Kirchhoff-Stokes damping increment."""
    mu = 1.0 / Re
    if m > 0 and kx == 0.0:
        s = S11 if m == 1 else S21
        return float(-np.sqrt(0.5 * mu * s) * (m * m) / (s * s - m * m))
    if m == 0 and kx == 0.0:
        return 0.0
    return float(-np.sqrt(0.5 * mu * kx))


def exact_1d_faceplate_noslip_cheb(M_c: float = 0.12, Re: float = 500.0, s_mn: float = S11, N: int = 80) -> complex:
    """Exact 1D axial Chebyshev linearized cylindrical-duct NS solver for a transverse mode
    (s_mn) with choked zero-swirl/no-slip faceplate (u_t'(0)=0, m_in'=0, s'=0) and compact MC outlet.
    Reproduces Peer Review #12's exact -0.09392 benchmark."""
    xi, D_xi = cheb_diff(N)
    # map xi in [-1, 1] (top +1 to bottom -1) -> x = 0.5*L_A*(1 - xi) so index 0 is x=0, index N is x=L_A
    x = 0.5 * L_A * (1.0 - xi)
    D = -(2.0 / L_A) * D_xi
    D2 = D @ D
    M = N + 1
    I = np.eye(M)
    mu = 0.0 if not np.isfinite(Re) else (1.0 / Re)
    Tbar = 1.0 / GAMMA
    # Perturbations [rho', ux', ut_perp', T'] where div_perp(u_perp) = -s_mn * ut_perp (normal mode J_m)
    # Wait: for pure transverse potential/vortical decomposition: div = dux/dx - s_mn * up,
    # pressure grad in perp direction = +s_mn * p', perp Laplacian = D2 - s_mn^2.
    # Let up represent the transverse velocity amplitude (u_perp = grad_perp phi / s_mn -> div_perp u_perp = -s_mn up).
    A = np.zeros((4 * M, 4 * M), dtype=complex)
    B = np.eye(4 * M, dtype=complex)
    # Continuity: (lam + M_c d/dx) rho + d/dx ux - s_mn up = 0
    A[0:M, 0:M] = -M_c * D
    A[0:M, M:2*M] = -D
    A[0:M, 2*M:3*M] = +s_mn * I
    # Axial mom: (lam + M_c d/dx) ux + d/dx(Tbar rho + T) = mu*((4/3)D2 - s^2) ux - mu*(1/3)*s*D up
    A[M:2*M, 0:M] = -Tbar * D
    A[M:2*M, 3*M:4*M] = -D
    A[M:2*M, M:2*M] = -M_c * D + mu * ((4.0 / 3.0) * D2 - (s_mn ** 2) * I)
    A[M:2*M, 2*M:3*M] = -mu * (1.0 / 3.0) * s_mn * D
    # Transverse mom: (lam + M_c d/dx) up + s_mn (Tbar rho + T) = mu*(D2 - (4/3)s^2) up + mu*(1/3)*s*D ux
    A[2*M:3*M, 0:M] = -s_mn * Tbar * I
    A[2*M:3*M, 3*M:4*M] = -s_mn * I
    A[2*M:3*M, M:2*M] = +mu * (1.0 / 3.0) * s_mn * D
    A[2*M:3*M, 2*M:3*M] = -M_c * D + mu * (D2 - (4.0 / 3.0) * (s_mn ** 2) * I)
    # Energy/T: (lam + M_c d/dx) T + (gamma-1)Tbar (D ux - s_mn up) = (gamma*mu/Pr)*(D2 - s^2) T
    A[3*M:4*M, M:2*M] = -(GAMMA - 1.0) * Tbar * D
    A[3*M:4*M, 2*M:3*M] = +(GAMMA - 1.0) * Tbar * s_mn * I
    A[3*M:4*M, 3*M:4*M] = -M_c * D + (GAMMA * mu / PR) * (D2 - (s_mn ** 2) * I)

    # Inlet BCs at x = 0 (index 0):
    # 1) choked constant mass flux: ux'(0) + M_c * rho'(0) = 0
    # 2) isentropic inflow: T'(0) - (gamma-1)*Tbar * rho'(0) = 0
    # 3) zero transverse velocity (no-slip / zero-swirl faceplate): up'(0) = 0
    for idx in (M, 2 * M, 3 * M):
        A[idx, :] = 0.0; B[idx, :] = 0.0
    A[M, 0] = M_c; A[M, M] = 1.0
    A[2 * M, 2 * M] = 1.0
    A[3 * M, 0] = -(GAMMA - 1.0) * Tbar; A[3 * M, 3 * M] = 1.0

    # Outlet BCs at x = L_A (index N = M-1):
    # Compact Marble-Candel choked outlet: ux'(L_A) = 0.5 * M_c * (gamma * p' - rho') = 0.5*M_c*((gamma-1)*rho' + gamma*T')
    # Wait: p' = Tbar*rho' + T' -> gamma*p' - rho' = rho' + gamma*T' - rho' = gamma*T'!!
    # So ux'(L_A) - 0.5 * M_c * GAMMA * T'(L_A) = 0!
    A[2 * M - 1, :] = 0.0; B[2 * M - 1, :] = 0.0
    A[2 * M - 1, 2 * M - 1] = 1.0
    A[2 * M - 1, 4 * M - 1] = -0.5 * M_c * GAMMA
    if mu > 0.0:
        # Stress-free / zero axial gradient at outlet for up' and T'
        A[3 * M - 1, :] = 0.0; B[3 * M - 1, :] = 0.0; A[3 * M - 1, 2 * M:3 * M] = D[M - 1, :]
        A[4 * M - 1, :] = 0.0; B[4 * M - 1, :] = 0.0; A[4 * M - 1, 3 * M:4 * M] = D[M - 1, :]

    vals = eig(A, B, right=False)
    vals = vals[np.isfinite(vals) & (np.abs(vals) < 50.0) & (vals.imag > 0.5 * s_mn) & (vals.imag < 1.5 * s_mn) & (vals.real > -0.5) & (vals.real < 0.1)]
    return complex(vals[np.argmin(np.abs(vals.imag - s_mn))])


def run_0d_chug_ode(psi: float, A_0: float, n_p: float = 0.34, omega_hp: float = 0.50,
                    kappa_nl: float = KAPPA_NL, feed_nl: bool = True, check_valve: bool = True,
                    M_c: float = 0.12, c_ent: float = 0.0, tau_ent: float = 10.4,
                    t_end: float = 140.0, dt: float = 0.01) -> dict:
    """Parameter-free 0D lumped nonlinear bulk-chugging ODE directly matching the 3D chamber's
    Crocco-Cheng check-valve feed ODE + Erlang-4 high-pass cubic flame + nozzle bulk outflow."""
    p_rel = A_0 / P_BAR
    f = np.full(5, M_c, dtype=float)
    fp = np.zeros(5, dtype=float)
    inv_ts = 4.0 / TAU_BAR
    inv_tf = 4.0 / TAU_F_DEF
    n_steps = int(round(t_end / dt))
    n_delay = max(1, int(round(tau_ent / dt)))
    q_hist = np.zeros(n_steps + n_delay + 2, dtype=float)
    ts = []; ps = []

    def eval_rhs(pr_r, fs, fps, q_delayed):
        p_dim = pr_r * P_BAR
        m_cur = max(0.0, fs[0]) if check_valve else fs[0]
        m_res = (0.5 * ((m_cur * abs(m_cur)) / M_c - M_c)) if feed_nl else (m_cur - M_c)
        rhs_m0 = (-m_res - (M_c / (2.0 * psi)) * pr_r) / TAU_INJ_DEF
        if check_valve and m_cur <= 0.0 and rhs_m0 < 0.0:
            rhs_m0 = 0.0
        df = np.empty(5)
        df[0] = rhs_m0
        df[1] = (m_cur - fs[1]) * inv_tf
        df[2] = (fs[1] - fs[2]) * inv_tf
        df[3] = (fs[2] - fs[3]) * inv_tf
        df[4] = (fs[3] - fs[4]) * inv_tf
        m_in = max(fs[4], 0.0) if check_valve else fs[4]

        dfp = np.empty(5)
        dfp[0] = omega_hp * (p_dim - fps[0])
        dfp[1] = ((p_dim - fps[0]) - fps[1]) * inv_ts
        dfp[2] = (fps[1] - fps[2]) * inv_ts
        dfp[3] = (fps[2] - fps[3]) * inv_ts
        dfp[4] = (fps[3] - fps[4]) * inv_ts
        q_eff = n_p * phi_flame(fps[4], kappa_nl=kappa_nl)

        # Bulk pressure balance + convected indirect entropy echo at nozzle throat
        dp_dim = (GAMMA * P_BAR / L_A) * (m_in - M_c) - (0.5 * (GAMMA + 1.0) * M_c / L_A) * p_dim + (1.0 / L_A) * (q_eff + c_ent * q_delayed)
        return dp_dim / P_BAR, df, dfp, q_eff

    for step in range(n_steps):
        if step % 10 == 0:
            ts.append(step * dt); ps.append(p_rel * 100.0)
        qd = q_hist[step]
        k1p, k1f, k1fp, q1 = eval_rhs(p_rel, f, fp, qd)
        k2p, k2f, k2fp, q2 = eval_rhs(p_rel + dt * k1p, f + dt * k1f, fp + dt * k1fp, q_hist[step + 1])
        p_rel += 0.5 * dt * (k1p + k2p)
        f += 0.5 * dt * (k1f + k2f)
        fp += 0.5 * dt * (k1fp + k2fp)
        q_hist[step + n_delay] = 0.5 * (q1 + q2)
    ts = np.array(ts); ps = np.array(ps)
    late = ts >= 0.75 * t_end
    return {
        "p_peak_late_pct": float(np.max(np.abs(ps[late]))),
        "p_end_pct": float(np.max(np.abs(ps[-100:]))),
        "triggered": bool(np.max(np.abs(ps[late])) > 1.5),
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
    m1 = (x > L_A) & (x <= x_t)
    s1 = (x[m1] - L_A) / L_n
    R[m1] = R_t + 0.5 * (1.0 - R_t) * (1.0 + np.cos(np.pi * s1))
    dR[m1] = -0.5 * np.pi * (1.0 - R_t) * np.sin(np.pi * s1) / L_n
    m2 = x > x_t
    y = x[m2] - x_t; u = k_t * y / s_max
    R[m2] = R_t + (s_max * s_max / k_t) * (np.logaddexp(u, -u) - np.log(2.0))
    dR[m2] = s_max * np.tanh(u)
    return R, dR


def stretched_faces_left(n: int, L: float, beta: float) -> np.ndarray:
    """Cluster faces smoothly near 0 (x=0 faceplate) when beta > 0; uniform when beta == 0."""
    s = np.linspace(0.0, 1.0, n + 1)
    if beta <= 1e-9:
        return L * s
    return L * (1.0 - np.tanh(beta * (1.0 - s)) / np.tanh(beta))


def stretched_faces_right(n: int, L: float, beta: float) -> np.ndarray:
    """Cluster faces smoothly near L (eta=1 outer wall) when beta > 0; uniform when beta == 0."""
    s = np.linspace(0.0, 1.0, n + 1)
    if beta <= 1e-9:
        return L * s
    return L * (np.tanh(beta * s) / np.tanh(beta))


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
    ux_g = Jm + a_exp * c_g
    rho_g = c_g ** a_exp
    p_g = P_BAR * (rho_g ** GAMMA)
    return rho_g, ux_g, np.zeros_like(ux_g), np.zeros_like(ux_g), p_g


def outlet_mc_choked_3d(rho_i, ux_i, ur_i, ut_i, p_i, M_c: float):
    c_i = np.sqrt(GAMMA * p_i / rho_i)
    Jp = ux_i + (2.0 / (GAMMA - 1.0)) * c_i
    c_g = np.maximum(Jp / (M_c + 2.0 / (GAMMA - 1.0)), 0.15)
    ux_g = M_c * c_g
    rat = c_g / np.maximum(c_i, 1e-10)
    rho_g = rho_i * (rat ** (2.0 / (GAMMA - 1.0)))
    p_g = p_i * (rat ** (2.0 * GAMMA / (GAMMA - 1.0)))
    return rho_g, ux_g, ur_i.copy(), ut_i.copy(), p_g


def build_3d_geom(
    nx: int, nr: int, nth: int, M_c: float = 0.12, L_n: float = 0.60, L_d: float = 0.45,
    mode: str = "straight", x_stretch: float = 0.0, eta_stretch: float = 0.0,
):
    """Exact discrete-GCL 3D cylindrical geometry supporting arbitrary smooth x and eta stretching."""
    L_tot = L_A if mode in ("straight", "periodic_bump", "closed") else (L_A + L_n + L_d)
    dth = 2.0 * np.pi / nth
    xf = stretched_faces_left(nx, L_tot, x_stretch)
    dx_c = np.diff(xf)
    xc = 0.5 * (xf[:-1] + xf[1:])
    etaf = stretched_faces_right(nr, 1.0, eta_stretch)
    deta_c = np.diff(etaf)
    etac = 0.5 * (etaf[:-1] + etaf[1:])
    thc = (np.arange(nth) + 0.5) * dth

    # Extended cell-center coordinates for exact non-uniform finite differences
    dx_f = np.empty(nx + 1)
    dx_f[1:-1] = xc[1:] - xc[:-1]
    if mode == "periodic_bump":
        dx_f[0] = 0.5 * (dx_c[-1] + dx_c[0])
        dx_f[-1] = dx_f[0]
    else:
        dx_f[0] = dx_c[0]
        dx_f[-1] = dx_c[-1]
    dx_span = dx_f[:-1] + dx_f[1:]  # x_{i+1} - x_{i-1}

    deta_f = np.empty(nr + 1)
    deta_f[1:-1] = etac[1:] - etac[:-1]
    deta_f[0] = deta_c[0]           # mirror across r=0
    deta_f[-1] = deta_c[-1]         # mirror across r=R
    deta_span = deta_f[:-1] + deta_f[1:]

    # Linear interpolation weights onto interior faces (w_xf: weight of right cell)
    wR_xf = np.full(nx + 1, 0.5)
    wR_xf[1:-1] = (xf[1:-1] - xc[:-1]) / dx_f[1:-1]
    if mode == "periodic_bump":
        wR_xf[0] = (0.5 * dx_c[-1]) / dx_f[0]
        wR_xf[-1] = wR_xf[0]
    wL_xf = 1.0 - wR_xf

    wR_ef = np.full(nr + 1, 0.5)
    wR_ef[1:-1] = (etaf[1:-1] - etac[:-1]) / deta_f[1:-1]
    wL_ef = 1.0 - wR_ef

    def R_and_dR(xv):
        if mode in ("straight", "closed"):
            return np.ones_like(xv), np.zeros_like(xv)
        if mode == "periodic_bump":
            s = np.sin(np.pi * xv / L_tot); c = np.cos(np.pi * xv / L_tot)
            R = np.sqrt(1.0 - 0.35 * s * s)
            dR = -0.35 * (np.pi / L_tot) * s * c / R
            return R, dR
        return nozzle_R_smooth_3d(xv, M_c, L_n)

    Rf, dRf = R_and_dR(xf)
    Rm, dRm = R_and_dR(xc)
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
    eta_Rp_c = dRm[:, None] * etac[None, :]
    eta_Rp_xf = dRf[:, None] * etac[None, :]
    eta_Rp_ef = dRm[:, None] * etaf[None, :]

    # Verify discrete Geometric Conservation Law (GCL)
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
    """Exact curved-wall adiabatic no-slip viscous momentum fluxes on the outer wall r = R(x).
    Enforces u = v = w = 0 and q_n = 0 -> zero total-energy flux (exact 1e-16 conservation)."""
    u_n = nxe_w * u_last + nre_w * v_last
    u_t1 = -nre_w * u_last + nxe_w * v_last
    tau_nn = -(4.0 / 3.0) * mu * u_n / dn_wall
    tau_nt1 = -mu * u_t1 / dn_wall
    tau_nt2 = -mu * w_last / dn_wall
    fx = nxe_w * tau_nn - nre_w * tau_nt1
    fr = nre_w * tau_nn + nxe_w * tau_nt1
    ft = tau_nt2
    return Sm_w * fx, Sm_w * fr, Sm_w * r_ef_w * ft


def _nonuniform_muscl_x(Px, dx_c, dx_f, periodic: bool = False):
    """Second-order non-uniform van Leer MUSCL reconstruction along x (axis=1)."""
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
    PL = Px[:, 1:-2] + 0.5 * dx_ext[:, :-1] * s[:, :-1]
    PR = Px[:, 2:-1] - 0.5 * dx_ext[:, 1:] * s[:, 1:]
    return PL, PR


def _nonuniform_muscl_e(Pe, deta_c, deta_f):
    """Second-order non-uniform van Leer MUSCL reconstruction along eta (axis=2)."""
    d_all = np.concatenate([[deta_f[0]], deta_f, [deta_f[-1]]])
    dL = d_all[:-1]; dR = d_all[1:]
    sh = (1, 1, -1) + (1,) * (Pe.ndim - 3)
    slope_L = (Pe[:, :, 1:-1] - Pe[:, :, :-2]) / dL.reshape(sh)
    slope_R = (Pe[:, :, 2:] - Pe[:, :, 1:-1]) / dR.reshape(sh)
    s = van_leer(slope_L, slope_R)
    de_ext = np.concatenate([[deta_c[0]], deta_c, [deta_c[-1]]]).reshape(sh)
    PL = Pe[:, :, 1:-2] + 0.5 * de_ext[:, :, :-1] * s[:, :, :-1]
    PR = Pe[:, :, 2:-1] - 0.5 * de_ext[:, :, 1:] * s[:, :, 1:]
    return PL, PR


# ---------------------------------------------------------------------------
# 3. Steady Base Solvers: Axisymmetric Smooth Bell (Slip/No-Slip Outer Wall) & 5-Fold Wake
# ---------------------------------------------------------------------------

def relax_axi_3d_bell_base(
    nx: int, nr: int, M_c: float = 0.12, L_n: float = 0.60, L_d: float = 0.45,
    Re: float = 500.0, eta_stretch: float = 0.0, outer_wall_noslip: bool = False,
    max_iter: int = 80000, tol: float = 1e-8,
) -> dict:
    """Relax 2D axisymmetric transonic 3D smooth bell steady base using LTS, supporting
    stretched eta grids and adiabatic no-slip outer chamber/nozzle wall."""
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

    dr_span = Rm[:, None] * deta_span[None, :]
    dr_f = Rm[:, None] * deta_f[None, :]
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
        Pe[:, :, 1] = P[:, :, 0]; Pe[2, :, 1] *= -1.0
        Pe[:, :, 0] = P[:, :, 1]; Pe[2, :, 0] *= -1.0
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
            du_dr_c = (u_e[:, 2:] - u_e[:, :-2]) / dr_span
            dv_dr_c = (v_e[:, 2:] - v_e[:, :-2]) / dr_span
            dT_dr_c = (T_e[:, 2:] - T_e[:, :-2]) / dr_span
            du_dx_c = (u_x[2:] - u_x[:-2]) / dx_span[:, None] - eta_Rp_c * du_dr_c
            dv_dx_c = (v_x[2:] - v_x[:-2]) / dx_span[:, None] - eta_Rp_c * dv_dr_c
            dT_dx_c = (T_x[2:] - T_x[:-2]) / dx_span[:, None] - eta_Rp_c * dT_dr_c

            def avg_x(a):
                o = np.empty((nx + 1, nr))
                o[1:-1] = wL_xf[1:-1] * a[:-1] + wR_xf[1:-1] * a[1:]
                o[0] = a[0]; o[-1] = a[-1]
                return o
            du_dr_xf = avg_x(du_dr_c); dv_dr_xf = avg_x(dv_dr_c); dT_dr_xf = avg_x(dT_dr_c)
            du_dx_f = (u_x[1:] - u_x[:-1]) / dx_f[:, None] - eta_Rp_xf * du_dr_xf
            dv_dx_f = (v_x[1:] - v_x[:-1]) / dx_f[:, None] - eta_Rp_xf * dv_dr_xf
            dT_dx_f = (T_x[1:] - T_x[:-1]) / dx_f[:, None] - eta_Rp_xf * dT_dr_xf
            div_r_xf = avg_x(dv_dr_c + v_s / rb)
            uf_x = wL_xf * u_x[:-1] + wR_xf * u_x[1:]; vf_x = wL_xf * v_x[:-1] + wR_xf * v_x[1:]
            txx_xf = mu * ((4.0 / 3.0) * du_dx_f - (2.0 / 3.0) * div_r_xf)
            txr_xf = mu * (du_dr_xf + dv_dx_f)
            qx_xf = -k_th * dT_dx_f
            res[1] += Sx[1:] * txx_xf[1:] - Sx[:-1] * txx_xf[:-1]
            res[2] += Sx[1:] * txr_xf[1:] - Sx[:-1] * txr_xf[:-1]
            VFe = Sx * (uf_x * txx_xf + vf_x * txr_xf - qx_xf)
            res[4] += VFe[1:] - VFe[:-1]

            du_dr_ef = (u_e[:, 1:] - u_e[:, :-1]) / dr_f
            dv_dr_ef = (v_e[:, 1:] - v_e[:, :-1]) / dr_f
            dT_dr_ef = (T_e[:, 1:] - T_e[:, :-1]) / dr_f
            du_dx_ef = np.zeros((nx, nr + 1)); dv_dx_ef = np.zeros((nx, nr + 1)); dT_dx_ef = np.zeros((nx, nr + 1))
            du_dx_ef[:, 1:-1] = wL_ef[:, 1:-1] * du_dx_c[:, :-1] + wR_ef[:, 1:-1] * du_dx_c[:, 1:]
            dv_dx_ef[:, 1:-1] = wL_ef[:, 1:-1] * dv_dx_c[:, :-1] + wR_ef[:, 1:-1] * dv_dx_c[:, 1:]
            dT_dx_ef[:, 1:-1] = wL_ef[:, 1:-1] * dT_dx_c[:, :-1] + wR_ef[:, 1:-1] * dT_dx_c[:, 1:]
            vf_e = wL_ef * v_e[:, :-1] + wR_ef * v_e[:, 1:]
            uf_e = wL_ef * u_e[:, :-1] + wR_ef * u_e[:, 1:]
            vr_over_r_ef = np.where(r_ef > 1e-12, vf_e / np.where(r_ef > 1e-12, r_ef, 1.0), 0.0)
            txx_ef = mu * ((4.0 / 3.0) * du_dx_ef - (2.0 / 3.0) * (dv_dr_ef + vr_over_r_ef))
            trr_ef = mu * ((4.0 / 3.0) * dv_dr_ef - (2.0 / 3.0) * (du_dx_ef + vr_over_r_ef))
            txr_ef = mu * (du_dr_ef + dv_dx_ef)
            qx_ef = -k_th * dT_dx_ef; qr_ef = -k_th * dT_dr_ef
            vx_ef = Sm * (nxe * txx_ef + nre * txr_ef)
            vr_ef = Sm * (nxe * txr_ef + nre * trr_ef)
            ve_ef = Sm * (uf_e * (nxe * txx_ef + nre * txr_ef) + vf_e * (nxe * txr_ef + nre * trr_ef) - (nxe * qx_ef + nre * qr_ef))
            vx_ef[:, 0] = 0.0; vr_ef[:, 0] = 0.0; ve_ef[:, 0] = 0.0
            if outer_wall_noslip:
                fxw, frw, _ = _outer_wall_noslip_fluxes(mu, u_s[:, -1], v_s[:, -1], np.zeros(nx), Sm[:, -1], nxe[:, -1], nre[:, -1], r_ef[:, -1], dn_wall)
                vx_ef[:, -1] = fxw; vr_ef[:, -1] = frw; ve_ef[:, -1] = 0.0
            else:
                vx_ef[:, -1] = 0.0; vr_ef[:, -1] = 0.0; ve_ef[:, -1] = 0.0
            res[1] += vx_ef[:, 1:] - vx_ef[:, :-1]; res[2] += vr_ef[:, 1:] - vr_ef[:, :-1]
            res[4] += ve_ef[:, 1:] - ve_ef[:, :-1]
            ttt_c = mu * ((4.0 / 3.0) * (v_s / rb) - (2.0 / 3.0) * (du_dx_c + dv_dr_c))
            res[2] -= ttt_c * hoop
        return res

    dr_eff = deta_c[None, :] * Rm[:, None]
    last_rhs = 1.0
    for it in range(1, max_iter + 1):
        r_s = np.maximum(Q[0] / V, 1e-10); u_s = Q[1] / (V * r_s); v_s = Q[2] / (V * r_s)
        pr_s = np.maximum((GAMMA - 1.0) * (Q[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s)), 1e-10)
        c_s = np.sqrt(GAMMA * pr_s / r_s)
        inv_dt = ((np.abs(u_s) + c_s) / dx_c[:, None] + (np.abs(v_s) + c_s) / dr_eff) / 0.25
        if mu > 0.0:
            nu_eff = max(4.0 / 3.0, GAMMA / PR) * mu / r_s
            inv_dt = inv_dt + nu_eff * (1.0 / (dx_c[:, None] ** 2) + 1.0 / (dr_eff ** 2)) / 0.36
        dt_loc = 1.0 / inv_dt
        k1 = rhs_axi(Q); Q1 = Q + dt_loc * k1
        k2 = rhs_axi(Q1); Q = 0.5 * (Q + Q1 + dt_loc * k2)
        if it % 250 == 0:
            last_rhs = float(np.max(np.abs(k1 / V)))
            if last_rhs < tol:
                break

    r_s = Q[0] / V; u_s = Q[1] / (V * r_s); v_s = Q[2] / (V * r_s)
    pr_s = (GAMMA - 1.0) * (Q[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s))
    c_s = np.sqrt(GAMMA * pr_s / r_s); M2d = np.sqrt(u_s * u_s + v_s * v_s) / c_s
    it_t = int(np.argmin(np.abs(xc - x_t)))
    ix_mid = int(np.argmin(np.abs(xc - 0.75)))
    # Boundary-layer displacement thickness at x=0.75 (mid-chamber)
    u_core = float(u_s[ix_mid, 0])
    r_prof = g["etac"] * Rm[ix_mid]
    dr_prof = g["deta_c"] * Rm[ix_mid]
    delta_star_mid = float(np.sum((1.0 - np.clip(u_s[ix_mid] / max(u_core, 1e-8), 0.0, 2.0)) * dr_prof))
    return {
        "prim_axi": np.stack([r_s, u_s, v_s, np.zeros_like(r_s), pr_s], axis=0),
        "rhs_max": last_rhs, "iters": it,
        "M_throat_center": float(M2d[it_t, 0]), "M_throat_wall": float(M2d[it_t, -1]),
        "M_exit_center": float(M2d[-1, 0]), "M_exit_wall": float(M2d[-1, -1]),
        "u_wall_min_ch": float(np.min(u_s[xc <= L_A, -1])),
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
    """Exact 5-fold sector-symmetric LTS steady-wake relaxer (with exact wall tau_tt & optional no-slip outer wall)."""
    assert nth % n_baffles == 0
    nth_s = nth // n_baffles
    assert nth_s % 2 == 0
    g = build_3d_geom(nx, nr, nth, M_c=M_c, L_n=L_n, L_d=L_d, mode=mode, eta_stretch=eta_stretch)
    V = g["V"]; rb = g["r_bar"]; Sx = g["Sx"]; r_xf = g["r_xf"]
    Sm = g["Sm"]; nxe = g["nxe"]; nre = g["nre"]; r_ef = g["r_ef"]
    S_th = g["S_th"]; r_thf = g["r_thf"]; hoop = g["hoop"]
    eta_Rp_c = g["eta_Rp_c"]; eta_Rp_xf = g["eta_Rp_xf"]
    xc, etac = g["xc"], g["etac"]
    dx_c, dx_f, dx_span = g["dx_c"], g["dx_f"], g["dx_span"]
    deta_c, deta_f, deta_span = g["deta_c"], g["deta_f"], g["deta_span"]
    wL_xf, wR_xf = g["wL_xf"][:, None, None], g["wR_xf"][:, None, None]
    wL_ef, wR_ef = g["wL_ef"][None, :, None], g["wR_ef"][None, :, None]
    dth = g["dth"]
    mu = 1.0 / Re; k_th = GAMMA / (PR * (GAMMA - 1.0) * Re)

    b_xr = (xc <= L_b)[:, None] & (etac >= r_b)[None, :]
    b_face = np.zeros((nx, nr, nth_s + 1), dtype=bool)
    b_face[b_xr, 0] = True; b_face[b_xr, nth_s] = True
    b_slp = np.zeros((nx, nr, nth_s + 2), dtype=bool)
    b_slp[b_xr, 0] = True; b_slp[b_xr, 1] = True; b_slp[b_xr, nth_s] = True; b_slp[b_xr, nth_s + 1] = True

    if prim_axi_base is not None:
        P0 = np.broadcast_to(prim_axi_base[:, :, :, None], (5, nx, nr, nth_s)).copy()
    else:
        P0 = np.zeros((5, nx, nr, nth_s))
        P0[0] = RHO_BAR; P0[1] = M_c; P0[4] = P_BAR

    def to_Q(r_s, u_s, v_s, w_s, p_s):
        E_s = p_s / (GAMMA - 1.0) + 0.5 * r_s * (u_s * u_s + v_s * v_s + w_s * w_s)
        return np.stack([V * r_s, V * r_s * u_s, V * r_s * v_s, V * rb * r_s * w_s, V * E_s], axis=0)

    def from_Q(Qs):
        r_s = np.maximum(Qs[0] / V, 1e-10)
        u_s = Qs[1] / (V * r_s); v_s = Qs[2] / (V * r_s); w_s = Qs[3] / (V * rb * r_s)
        p_s = np.maximum((GAMMA - 1.0) * (Qs[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s + w_s * w_s)), 1e-10)
        return r_s, u_s, v_s, w_s, p_s, np.sqrt(GAMMA * p_s / r_s)

    Q = to_Q(P0[0], P0[1], P0[2], P0[3], P0[4])
    dr_span = g["Rm"][:, None, None] * deta_span[None, :, None]
    dr_f = g["Rm"][:, None, None] * deta_f[None, :, None]
    dn_wall = (0.5 * g["Rm"] * deta_c[-1])[:, None] * nre[:, -1, :]

    def rhs_sec(Qs):
        r_s, u_s, v_s, w_s, p_s, _ = from_Q(Qs)
        P = np.stack([r_s, u_s, v_s, w_s, p_s], axis=0)
        Px = np.empty((5, nx + 4, nr, nth_s)); Px[:, 2:-2] = P
        ri, ui, vi, wi, pi = inlet_choked_3d(r_s[0], u_s[0], p_s[0], M_c)
        for k in (0, 1):
            Px[0, k] = ri; Px[1, k] = ui; Px[2, k] = vi; Px[3, k] = wi; Px[4, k] = pi
        if mode == "straight":
            ro, uo, vo, wo, po = outlet_mc_choked_3d(r_s[-1], u_s[-1], v_s[-1], w_s[-1], p_s[-1], M_c)
            for k in (0, 1):
                Px[0, -(k + 1)] = ro; Px[1, -(k + 1)] = uo; Px[2, -(k + 1)] = vo; Px[3, -(k + 1)] = wo; Px[4, -(k + 1)] = po
        else:
            Px[:, -2] = P[:, -1]; Px[:, -1] = P[:, -1]
        PLx, PRx = _nonuniform_muscl_x(Px, dx_c, dx_f, periodic=False)
        Fx = hllc_3d(np.maximum(PLx[0], 1e-10), PLx[1], PLx[2], PLx[3], np.maximum(PLx[4], 1e-10),
                     np.maximum(PRx[0], 1e-10), PRx[1], PRx[2], PRx[3], np.maximum(PRx[4], 1e-10))
        FxQ = np.stack([Sx * Fx[0], Sx * Fx[1], Sx * Fx[2], Sx * r_xf * Fx[3], Sx * Fx[4]], axis=0)

        Pe = np.empty((5, nx, nr + 4, nth_s)); Pe[:, :, 2:-2] = P
        opp = np.roll(P[:, :, 0:2, :], nth_s // 2, axis=3)
        Pe[:, :, 1] = opp[:, :, 0]; Pe[2:4, :, 1] *= -1.0
        Pe[:, :, 0] = opp[:, :, 1]; Pe[2:4, :, 0] *= -1.0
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
        st = np.where(b_slp[None, :, :, :], 0.0, st)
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

        # Viscous fluxes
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
        du_dt_c = (u_t[:, :, 2:] - u_t[:, :, :-2]) / (2.0 * dth)
        dv_dt_c = (v_t[:, :, 2:] - v_t[:, :, :-2]) / (2.0 * dth)
        dw_dt_c = (w_t[:, :, 2:] - w_t[:, :, :-2]) / (2.0 * dth)
        mL_b = b_face[:, :, :-1]; mR_b = b_face[:, :, 1:]
        du_dt_c = np.where(mL_b, (u_t[:, :, 2:] - u_t[:, :, 1:-1]) / dth, np.where(mR_b, (u_t[:, :, 1:-1] - u_t[:, :, :-2]) / dth, du_dt_c))
        dv_dt_c = np.where(mL_b, (v_t[:, :, 2:] - v_t[:, :, 1:-1]) / dth, np.where(mR_b, (v_t[:, :, 1:-1] - v_t[:, :, :-2]) / dth, dv_dt_c))
        dw_dt_c = np.where(mL_b, (w_t[:, :, 2:] + w_t[:, :, 1:-1]) / (2.0 * dth),
                           np.where(mR_b, -(w_t[:, :, 1:-1] + w_t[:, :, :-2]) / (2.0 * dth), dw_dt_c))

        def avg_x(a):
            o = np.empty((nx + 1, nr, nth_s))
            o[1:-1] = wL_xf[1:-1] * a[:-1] + wR_xf[1:-1] * a[1:]
            o[0] = a[0]; o[-1] = a[-1]; return o
        du_dr_xf = avg_x(du_dr_c); dv_dr_xf = avg_x(dv_dr_c); dw_dr_xf = avg_x(dw_dr_c); dT_dr_xf = avg_x(dT_dr_c)
        du_dx_f = (u_x[1:] - u_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * du_dr_xf
        dv_dx_f = (v_x[1:] - v_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dv_dr_xf
        dw_dx_f = (w_x[1:] - w_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dw_dr_xf
        dT_dx_f = (T_x[1:] - T_x[:-1]) / dx_f[:, None, None] - eta_Rp_xf * dT_dr_xf
        div_perp_xf = avg_x(dv_dr_c + (v_s + dw_dt_c) / rb); du_dt_xf = avg_x(du_dt_c)
        uf_x = wL_xf * u_x[:-1] + wR_xf * u_x[1:]; vf_x = wL_xf * v_x[:-1] + wR_xf * v_x[1:]; wf_x = wL_xf * w_x[:-1] + wR_xf * w_x[1:]
        txx_xf = mu * ((4.0 / 3.0) * du_dx_f - (2.0 / 3.0) * div_perp_xf)
        txr_xf = mu * (du_dr_xf + dv_dx_f); txt_xf = mu * (du_dt_xf / r_xf + dw_dx_f); qx_xf = -k_th * dT_dx_f
        res[1] += Sx[1:] * txx_xf[1:] - Sx[:-1] * txx_xf[:-1]
        res[2] += Sx[1:] * txr_xf[1:] - Sx[:-1] * txr_xf[:-1]
        res[3] += (Sx * r_xf * txt_xf)[1:] - (Sx * r_xf * txt_xf)[:-1]
        VFe = Sx * (uf_x * txx_xf + vf_x * txr_xf + wf_x * txt_xf - qx_xf)
        res[4] += VFe[1:] - VFe[:-1]

        du_dr_ef = (u_e[:, 1:] - u_e[:, :-1]) / dr_f; dv_dr_ef = (v_e[:, 1:] - v_e[:, :-1]) / dr_f
        dw_dr_ef = (w_e[:, 1:] - w_e[:, :-1]) / dr_f; dT_dr_ef = (T_e[:, 1:] - T_e[:, :-1]) / dr_f
        def avg_e(a):
            o = np.zeros((nx, nr + 1, nth_s))
            o[:, 1:-1] = wL_ef[:, 1:-1] * a[:, :-1] + wR_ef[:, 1:-1] * a[:, 1:]
            return o
        du_dx_ef = avg_e(du_dx_c); dv_dx_ef = avg_e(dv_dx_c); dw_dx_ef = avg_e(dw_dx_c); dT_dx_ef = avg_e(dT_dx_c)
        du_dt_ef = avg_e(du_dt_c); dv_dt_ef = avg_e(dv_dt_c); dw_dt_ef = avg_e(dw_dt_c)
        uf_e = wL_ef * u_e[:, :-1] + wR_ef * u_e[:, 1:]; vf_e = wL_ef * v_e[:, :-1] + wR_ef * v_e[:, 1:]; wf_e = wL_ef * w_e[:, :-1] + wR_ef * w_e[:, 1:]
        inv_ref = np.where(r_ef > 1e-12, 1.0 / np.where(r_ef > 1e-12, r_ef, 1.0), 0.0)
        div_ef = du_dx_ef + dv_dr_ef + (vf_e + dw_dt_ef) * inv_ref
        txx_ef = mu * (2.0 * du_dx_ef - (2.0 / 3.0) * div_ef)
        trr_ef = mu * (2.0 * dv_dr_ef - (2.0 / 3.0) * div_ef)
        txr_ef = mu * (du_dr_ef + dv_dx_ef); txt_ef = mu * (du_dt_ef * inv_ref + dw_dx_ef)
        trt_ef = mu * (dw_dr_ef - wf_e * inv_ref + dv_dt_ef * inv_ref)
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
            ae = np.concatenate([a[:, :, -1:], a, a[:, :, :1]], axis=2)
            return 0.5 * (ae[:, :, :-1] + ae[:, :, 1:])
        du_dx_tf = avg_t(du_dx_c); dv_dr_tf = avg_t(dv_dr_c); dw_dr_tf = avg_t(dw_dr_c); dw_dx_tf = avg_t(dw_dx_c)
        uf_t = 0.5 * (u_t[:, :, :-1] + u_t[:, :, 1:]); vf_t = 0.5 * (v_t[:, :, :-1] + v_t[:, :, 1:]); wf_t = 0.5 * (w_t[:, :, :-1] + w_t[:, :, 1:])
        inv_rt = 1.0 / r_thf
        div_tf = du_dx_tf + dv_dr_tf + (vf_t + dw_dt_tf) * inv_rt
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

    dr_eff = deta_c[None, :, None] * g["Rm"][:, None, None]
    last_rhs = 1.0
    for it in range(1, max_iter + 1):
        r_c, u_c, v_c, w_c, p_c, c_c = from_Q(Q)
        lam_adv = (np.abs(u_c) + c_c) / dx_c[:, None, None] + (np.abs(v_c) + c_c) / dr_eff + (np.abs(w_c) + c_c) / (rb * dth)
        nu_eff = max(4.0 / 3.0, GAMMA / PR) * mu / r_c
        lam_visc = nu_eff * (1.0 / (dx_c[:, None, None] ** 2) + 1.0 / (dr_eff ** 2) + 1.0 / ((rb * dth) ** 2))
        dt_step = 1.0 / (lam_adv / 0.25 + lam_visc / 0.36)
        k1 = rhs_sec(Q); Q1 = Q + dt_step * k1
        k2 = rhs_sec(Q1); Q = 0.5 * (Q + Q1 + dt_step * k2)
        if it % 250 == 0:
            last_rhs = float(np.max(np.abs(k1 / V)))
            if last_rhs < tol:
                break

    r_c, u_c, v_c, w_c, p_c, _ = from_Q(Q)
    P_full = np.tile(np.stack([r_c, u_c, v_c, w_c, p_c], axis=0), (1, 1, 1, n_baffles))
    return {"prim_3d": P_full, "rhs_max": last_rhs, "iters": it}


# ---------------------------------------------------------------------------
# 4. Full 3D Cylindrical NS Solver (Stretched Grids + No-Slip Outer Wall + Stochastic Noise)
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
    cav_spec: list[dict] | None = None,
    prim_base: np.ndarray | None = None,
    noise_spec: dict | None = None,
    cfl: float = 0.28, record_stride: int = 16,
) -> dict:
    """Metric-corrected 3D cylindrical NS solver with stretched x/eta grids, adiabatic no-slip
    outer chamber/nozzle wall, exact wall tau_tt, Parseval modal energies, and dt-invariant
    Noiray-Schuermans broadband turbulent combustion noise."""
    g = build_3d_geom(nx, nr, nth, M_c=M_c, L_n=L_n, L_d=L_d, mode=mode, x_stretch=x_stretch, eta_stretch=eta_stretch)
    V, rb = g["V"], g["r_bar"]
    xc, etac, thc, dth = g["xc"], g["etac"], g["thc"], g["dth"]
    dx_c, dx_f, dx_span = g["dx_c"], g["dx_f"], g["dx_span"]
    deta_c, deta_f, deta_span = g["deta_c"], g["deta_f"], g["deta_span"]
    wL_xf, wR_xf = g["wL_xf"][:, None, None], g["wR_xf"][:, None, None]
    wL_ef, wR_ef = g["wL_ef"][None, :, None], g["wR_ef"][None, :, None]
    X3, E3, T3 = np.meshgrid(xc, etac, thc, indexing="ij")
    ch_mask = xc <= L_A
    ch_env = np.where(X3 <= L_A, 1.0, 0.0)
    mu = 0.0 if not np.isfinite(Re) else (1.0 / Re)
    k_th = 0.0 if not np.isfinite(Re) else (GAMMA / (PR * (GAMMA - 1.0) * Re))

    V_full = np.broadcast_to(V, (nx, nr, nth))
    V_ch = V_full[ch_mask]
    w_ch = V_ch / float(np.sum(V_ch))
    X_ch, E_ch, T_ch = X3[ch_mask], E3[ch_mask], T3[ch_mask]

    def norm_phi(arr):
        nrm = np.sqrt(float(np.sum(w_ch * arr * arr)))
        return arr / max(nrm, 1e-15)

    phi_1T = norm_phi(jv(1, S11 * E_ch))
    phi_2T = norm_phi(jv(2, S21 * E_ch))
    phi_3T = norm_phi(jv(3, S31 * E_ch))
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
        P_b = np.zeros((5, nx, nr, nth))
        P_b[0] = RHO_BAR; P_b[1] = ux0; P_b[4] = P_BAR
    rho_b, ux_b, ur_b, ut_b, p_b = P_b[0], P_b[1], P_b[2], P_b[3], P_b[4]
    rho = rho_b.copy(); ux = ux_b.copy(); ur = ur_b.copy(); ut = ut_b.copy(); p = p_b.copy()

    if init_type in ("quiescent", "steady_mean"):
        pass
    elif init_type == "periodic_3d_wave":
        dp = A_eq * (np.cos(2.0 * np.pi * X3 / g["L_tot"] + T3) * jv(1, S11 * E3) + 0.4 * jv(0, S02 * E3))
        rho += dp; p += dp
        ux += 0.2 * A_eq * np.sin(2.0 * np.pi * X3 / g["L_tot"]) * (1.0 - E3)
        ur += 0.3 * A_eq * E3 * (1.0 - E3) * np.cos(T3)
        ut += 0.4 * A_eq * E3 * (1.0 - E3) * np.sin(T3)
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
    if mode in ("straight", "bell_smooth"):
        _, _, _, _, p_in_base = inlet_choked_3d(rho_b[0], ux_b[0], p_b[0], M_c)
    else:
        p_in_base = p_b[0].copy()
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
        Cd = 0.65
        E_in, T_in = np.meshgrid(etac, thc, indexing="ij")
        for cf in cav_spec:
            nc = int(cf.get("n_cav", 5))
            beta_k = float(cf["beta"]); wH = float(cf["wH"]); xiH = float(cf["xiH"])
            sig_o = float(cf.get("sigma_o", 0.05)); nl_drag = bool(cf.get("nonlinear", True))
            r_lo, r_hi = float(cf.get("r_lo", 0.0)), float(cf.get("r_hi", 1.0))
            sector_clip = bool(cf.get("sector_clip", False))
            V_k = beta_k * (np.pi * L_A) / nc
            A_ok = (sig_o * np.pi) / nc
            r_nl = (1.0 / (2.0 * (Cd ** 2) * (A_ok ** 2))) if nl_drag else 0.0
            W_ports = np.zeros((nc, nr, nth))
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
    wf_3d = wf[:, None, None]
    fp = np.zeros((5, nr, nth))
    inv_ts = 4.0 / TAU_BAR

    # Noiray-Schuermans dt-invariant broadband turbulent noise basis in the flame sheet:
    # 6 orthonormal (r, theta) spatial patterns exciting k=0/1L, 1T/1T1L (cos, sin), 2T (cos, sin), and 1R simultaneously!
    has_noise = noise_spec is not None and float(noise_spec.get("sigma", 0.0)) > 0.0
    noise_sigma = float(noise_spec.get("sigma", 0.0)) if has_noise else 0.0
    noise_rng = np.random.default_rng(int(noise_spec.get("seed", 42))) if has_noise else None
    noise_basis = None
    if has_noise:
        E2, T2 = np.meshgrid(etac, thc, indexing="ij")
        w2 = dA_in / A_in_tot
        def n2(arr):
            return arr / np.sqrt(float(np.sum(w2 * arr * arr)))
        noise_basis = np.stack([
            n2(np.ones_like(E2)),                             # bulk k=0 & 1L
            n2(jv(1, S11 * E2) * np.cos(T2)),                 # 1T / 1T1L cos
            n2(jv(1, S11 * E2) * np.sin(T2)),                 # 1T / 1T1L sin
            n2(jv(2, S21 * E2) * np.cos(2.0 * T2)),           # 2T cos
            n2(jv(2, S21 * E2) * np.sin(2.0 * T2)),           # 2T sin
            n2(jv(0, S02 * E2)),                              # 1R
        ], axis=0)  # shape (6, nr, nth)

    def to_Q(r_s, u_s, v_s, w_s, p_s):
        E_s = p_s / (GAMMA - 1.0) + 0.5 * r_s * (u_s * u_s + v_s * v_s + w_s * w_s)
        return np.stack([V * r_s, V * r_s * u_s, V * r_s * v_s, V * rb * r_s * w_s, V * E_s], axis=0)

    def from_Q(Qs):
        r_s = np.maximum(Qs[0] / V, 1e-10)
        u_s = Qs[1] / (V * r_s); v_s = Qs[2] / (V * r_s); w_s = Qs[3] / (V * rb * r_s)
        p_s = np.maximum((GAMMA - 1.0) * (Qs[4] / V - 0.5 * r_s * (u_s * u_s + v_s * v_s + w_s * w_s)), 1e-10)
        return r_s, u_s, v_s, w_s, p_s, np.sqrt(GAMMA * p_s / r_s)

    Q_base = to_Q(rho_b, ux_b, ur_b, ut_b, p_b)
    Q = to_Q(rho, ux, ur, ut, p); Q0 = Q.copy()
    init_tot = np.array([float(np.sum(Q[k])) for k in range(5)])
    max_cons = np.zeros(5)

    dr_span = g["Rm"][:, None, None] * deta_span[None, :, None]
    dr_f = g["Rm"][:, None, None] * deta_f[None, :, None]
    dn_wall = (0.5 * g["Rm"] * deta_c[-1])[:, None] * g["nre"][:, -1, :]
    r_ef = g["r_ef"]; r_xf = g["r_xf"]; r_thf = g["r_thf"]
    nxe, nre = g["nxe"], g["nre"]
    Sx, Sm, S_th, hoop = g["Sx"], g["Sm"], g["S_th"], g["hoop"]
    eta_Rp_c, eta_Rp_xf = g["eta_Rp_c"], g["eta_Rp_xf"]

    def compute_rhs(Qs, fp_s, cav_states, f_s, q_noise_step=None):
        r_s, u_s, v_s, w_s, p_s, _ = from_Q(Qs)
        P = np.stack([r_s, u_s, v_s, w_s, p_s], axis=0)

        port_flux = None
        if cavs:
            port_flux = np.zeros((nr, nth))
            for (_, qt_c), cf in zip(cav_states, cavs):
                port_flux += np.tensordot(qt_c, cf["W"], axes=(0, 0))

        if has_feed:
            floor_val = 0.0 if f_check_valve else (0.05 * M_c)
            m_in_now = float(np.maximum(f_s[4], floor_val))
        else:
            m_in_now = M_c

        Px = np.empty((5, nx + 4, nr, nth)); Px[:, 2:-2] = P
        p_in_face = p_s[0]
        if mode == "periodic_bump":
            Px[:, 0:2] = P[:, -2:]; Px[:, -2:] = P[:, 0:2]
        elif mode == "closed" or init_type == "quiescent":
            for k in (0, 1):
                Px[:, k] = P[:, 0]; Px[1, k] = -P[1, 0]
                Px[:, -(k + 1)] = P[:, -1]; Px[1, -(k + 1)] = -P[1, -1]
        elif mode == "straight":
            ri, ui, vi, wi, pi = inlet_choked_3d(r_s[0], u_s[0], p_s[0], m_in_now, m_port=port_flux)
            p_in_face = pi
            ro, uo, vo, wo, po = outlet_mc_choked_3d(r_s[-1], u_s[-1], v_s[-1], w_s[-1], p_s[-1], M_c)
            for k in (0, 1):
                Px[0, k] = ri; Px[1, k] = ui; Px[2, k] = vi; Px[3, k] = wi; Px[4, k] = pi
                Px[0, -(k + 1)] = ro; Px[1, -(k + 1)] = uo; Px[2, -(k + 1)] = vo; Px[3, -(k + 1)] = wo; Px[4, -(k + 1)] = po
        else:
            ri, ui, vi, wi, pi = inlet_choked_3d(r_s[0], u_s[0], p_s[0], m_in_now, m_port=port_flux)
            p_in_face = pi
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
        Pe[:, :, 1] = opp[:, :, 0]; Pe[2:4, :, 1] *= -1.0
        Pe[:, :, 0] = opp[:, :, 1]; Pe[2:4, :, 0] *= -1.0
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
                # Exact Dirichlet mirror for v(0)=w(0)=0 on faceplate x=0 (resolves delta~0.047 Stokes layer!)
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
            du_dt_c = (u_t[:, :, 2:] - u_t[:, :, :-2]) / (2.0 * dth)
            dv_dt_c = (v_t[:, :, 2:] - v_t[:, :, :-2]) / (2.0 * dth)
            dw_dt_c = (w_t[:, :, 2:] - w_t[:, :, :-2]) / (2.0 * dth)
            if has_baffles:
                mL_b = baffle_th_face[:, :, :-1]; mR_b = baffle_th_face[:, :, 1:]
                du_dt_c = np.where(mL_b, (u_t[:, :, 2:] - u_t[:, :, 1:-1]) / dth, np.where(mR_b, (u_t[:, :, 1:-1] - u_t[:, :, :-2]) / dth, du_dt_c))
                dv_dt_c = np.where(mL_b, (v_t[:, :, 2:] - v_t[:, :, 1:-1]) / dth, np.where(mR_b, (v_t[:, :, 1:-1] - v_t[:, :, :-2]) / dth, dv_dt_c))
                dw_dt_c = np.where(mL_b, (w_t[:, :, 2:] + w_t[:, :, 1:-1]) / (2.0 * dth),
                                   np.where(mR_b, -(w_t[:, :, 1:-1] + w_t[:, :, :-2]) / (2.0 * dth), dw_dt_c))

            def avg_x(arr):
                out = np.empty((nx + 1, nr, nth))
                out[1:-1] = wL_xf[1:-1] * arr[:-1] + wR_xf[1:-1] * arr[1:]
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
            txx_xf = mu * ((4.0 / 3.0) * du_dx_f - (2.0 / 3.0) * div_perp_xf)
            txr_xf = mu * (du_dr_xf + dv_dx_f); txt_xf = mu * (du_dt_xf / r_xf + dw_dx_f); qx_xf = -k_th * dT_dx_f
            if mode == "closed" or init_type == "quiescent":
                txx_xf[0] = 0.0; txx_xf[-1] = 0.0; txr_xf[0] = 0.0; txr_xf[-1] = 0.0
                txt_xf[0] = 0.0; txt_xf[-1] = 0.0; qx_xf[0] = 0.0; qx_xf[-1] = 0.0
            VFx_u = Sx * txx_xf; VFx_v = Sx * txr_xf; VFx_w = Sx * r_xf * txt_xf
            VFx_e = Sx * (uf_x * txx_xf + vf_x * txr_xf + wf_x * txt_xf - qx_xf)
            res[1] += VFx_u[1:] - VFx_u[:-1]; res[2] += VFx_v[1:] - VFx_v[:-1]
            res[3] += VFx_w[1:] - VFx_w[:-1]; res[4] += VFx_e[1:] - VFx_e[:-1]

            du_dr_ef = (u_e[:, 1:] - u_e[:, :-1]) / dr_f; dv_dr_ef = (v_e[:, 1:] - v_e[:, :-1]) / dr_f
            dw_dr_ef = (w_e[:, 1:] - w_e[:, :-1]) / dr_f; dT_dr_ef = (T_e[:, 1:] - T_e[:, :-1]) / dr_f
            def avg_e(arr):
                out = np.zeros((nx, nr + 1, nth))
                out[:, 1:-1] = wL_ef[:, 1:-1] * arr[:, :-1] + wR_ef[:, 1:-1] * arr[:, 1:]
                return out
            du_dx_ef = avg_e(du_dx_c); dv_dx_ef = avg_e(dv_dx_c); dw_dx_ef = avg_e(dw_dx_c); dT_dx_ef = avg_e(dT_dx_c)
            du_dt_ef = avg_e(du_dt_c); dv_dt_ef = avg_e(dv_dt_c); dw_dt_ef = avg_e(dw_dt_c)
            uf_e = wL_ef * u_e[:, :-1] + wR_ef * u_e[:, 1:]; vf_e = wL_ef * v_e[:, :-1] + wR_ef * v_e[:, 1:]; wf_e = wL_ef * w_e[:, :-1] + wR_ef * w_e[:, 1:]
            inv_ref = np.where(r_ef > 1e-12, 1.0 / np.where(r_ef > 1e-12, r_ef, 1.0), 0.0)
            div_ef = du_dx_ef + dv_dr_ef + (vf_e + dw_dt_ef) * inv_ref
            txx_ef = mu * (2.0 * du_dx_ef - (2.0 / 3.0) * div_ef)
            trr_ef = mu * (2.0 * dv_dr_ef - (2.0 / 3.0) * div_ef)
            txr_ef = mu * (du_dr_ef + dv_dx_ef); txt_ef = mu * (du_dt_ef * inv_ref + dw_dx_ef)
            trt_ef = mu * (dw_dr_ef - wf_e * inv_ref + dv_dt_ef * inv_ref)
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
                a_ext = np.concatenate([arr[:, :, -1:], arr, arr[:, :, :1]], axis=2)
                return 0.5 * (a_ext[:, :, :-1] + a_ext[:, :, 1:])
            du_dx_tf = avg_t(du_dx_c); dv_dr_tf = avg_t(dv_dr_c); dw_dr_tf = avg_t(dw_dr_c); dw_dx_tf = avg_t(dw_dx_c)
            uf_t = 0.5 * (u_t[:, :, :-1] + u_t[:, :, 1:]); vf_t = 0.5 * (v_t[:, :, :-1] + v_t[:, :, 1:]); wf_t = 0.5 * (w_t[:, :, :-1] + w_t[:, :, 1:])
            inv_rt = 1.0 / r_thf
            div_tf = du_dx_tf + dv_dr_tf + (vf_t + dw_dt_tf) * inv_rt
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
            dfp[0] = omega_hp * (p_f - fp_s[0])
            dfp[1] = inv_ts * ((p_f - fp_s[0]) - fp_s[1])
            dfp[2] = inv_ts * (fp_s[1] - fp_s[2])
            dfp[3] = inv_ts * (fp_s[2] - fp_s[3])
            dfp[4] = inv_ts * (fp_s[3] - fp_s[4])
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
            dfeed[1] = (m_cur - f_s[1]) * inv_tf
            dfeed[2] = (f_s[1] - f_s[2]) * inv_tf
            dfeed[3] = (f_s[2] - f_s[3]) * inv_tf
            dfeed[4] = (f_s[3] - f_s[4]) * inv_tf

        return res, dfp, dcav, dfeed

    base_res0, _, _, _ = compute_rhs(Q_base, np.zeros_like(fp), [(c["Pc"], c["qt"]) for c in cavs], feed_state)
    base_rhs_max = float(np.max(np.abs(base_res0 / V)))

    dr_eff = deta_c[None, :, None] * g["Rm"][:, None, None]
    t = 0.0; step = 0
    hist = {k: [] for k in ("t", "e_ch", "pe_ch", "pe_1t", "pe_2t", "pe_3t", "pe_1t1l", "pe_1r", "pe_1l", "pe_mean", "p_peak", "p_mean", "c1_re", "c2_re", "c1r", "c1l")}

    def record(t_now, Qs):
        r_s, u_s, v_s, w_s, p_s, _ = from_Q(Qs)
        dp_c = (p_s - p_b)[ch_mask]
        du_c = (u_s - ux_b)[ch_mask]; dv_c = (v_s - ur_b)[ch_mask]; dw_c = (w_s - ut_b)[ch_mask]
        e_ch = float(0.5 * np.sum(w_ch * (dp_c ** 2 + du_c ** 2 + dv_c ** 2 + dw_c ** 2)))
        pe_ch = float(0.5 * np.sum(w_ch * (dp_c ** 2)))
        c1 = complex(np.sum(w_ch * dp_c * phi_1T * np.exp(-1j * T_ch)))
        c2 = complex(np.sum(w_ch * dp_c * phi_2T * np.exp(-2j * T_ch)))
        c3 = complex(np.sum(w_ch * dp_c * phi_3T * np.exp(-3j * T_ch)))
        c1t1l = complex(np.sum(w_ch * dp_c * phi_1T1L * np.exp(-1j * T_ch)))
        c1r = float(np.sum(w_ch * dp_c * phi_1R))
        c1l = float(np.sum(w_ch * dp_c * phi_1L))
        c_m = float(np.sum(w_ch * dp_c))
        hist["t"].append(t_now); hist["e_ch"].append(e_ch); hist["pe_ch"].append(pe_ch)
        hist["pe_1t"].append(float(abs(c1) ** 2)); hist["pe_2t"].append(float(abs(c2) ** 2))
        hist["pe_3t"].append(float(abs(c3) ** 2)); hist["pe_1t1l"].append(float(abs(c1t1l) ** 2))
        hist["pe_1r"].append(float(0.5 * c1r * c1r)); hist["pe_1l"].append(float(0.5 * c1l * c1l))
        hist["pe_mean"].append(float(0.5 * c_m * c_m))
        hist["p_peak"].append(float(np.max(np.abs(dp_c)) / P_BAR * 100.0))
        hist["p_mean"].append(float(c_m / P_BAR * 100.0))
        hist["c1_re"].append(float(c1.real)); hist["c2_re"].append(float(c2.real))
        hist["c1r"].append(c1r); hist["c1l"].append(c1l)

    record(0.0, Q)
    dt_sum = 0.0; n_steps_taken = 0
    while t < t_end - 1e-12:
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
        if has_noise:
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
            err = np.abs(cur - init_tot) / np.maximum(np.abs(init_tot), 1.0)
            max_cons = np.maximum(max_cons, err)
        if step % record_stride == 0 or t >= t_end - 1e-12:
            record(t, Q)

    return {
        **{k: np.array(v) for k, v in hist.items()},
        "gcl_x": g["gcl_x"], "gcl_r": g["gcl_r"],
        "max_cons": max_cons, "base_rhs_max": base_rhs_max,
        "quiescent_err": float(np.max(np.abs(Q - Q0))),
        "dt_mean": float(dt_sum / max(n_steps_taken, 1)),
    }


# ---------------------------------------------------------------------------
# 5. Fitting & Summary Helpers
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
    m = (t >= t0) & (t <= t1)
    tm, sm = t[m], sig[m] - np.mean(sig[m])
    tu = np.linspace(tm[0], tm[-1], max(512, 4 * len(tm)))
    su = np.interp(tu, tm, sm) * np.hanning(len(tu))
    dtu = tu[1] - tu[0]
    spec = np.abs(np.fft.rfft(su, n=16 * len(tu)))
    freqs = 2.0 * np.pi * np.fft.rfftfreq(16 * len(tu), d=dtu)
    spec[freqs < 0.05] = 0.0
    return float(freqs[int(np.argmax(spec))])


def summarize_lin(d: dict, mode_key: str, t0: float = 10.0) -> dict:
    t = d["t"]; t1 = float(t[-1])
    pe_map = {"1T": "pe_1t", "2T": "pe_2t", "1R": "pe_1r", "1L": "pe_1l", "k0": "pe_mean"}
    sig_map = {"1T": "c1_re", "2T": "c2_re", "1R": "c1r", "1L": "c1l", "k0": "p_mean"}
    a_ch = fit_lin_envelope(t, d["e_ch"], t0, t1)
    a_m = fit_lin_envelope(t, d[pe_map[mode_key]], t0, t1)
    w = fit_freq(t, d[sig_map[mode_key]], t0, t1)
    return {
        "alpha_ch": a_ch, "alpha_mode": a_m, "omega": w,
        "e_ch_end": float(d["e_ch"][-1]), "pe_mode_end": float(d[pe_map[mode_key]][-1]),
        "base_rhs_max": float(d["base_rhs_max"]),
    }


def summarize_nl(d: dict) -> dict:
    t = d["t"]; t_end = float(t[-1])
    late = t >= 0.75 * t_end
    slp = fit_lin_envelope(t, d["e_ch"], 0.65 * t_end, t_end)
    slp_1t_20 = fit_lin_envelope(t, d["pe_1t"], max(0.0, t_end - 20.0), t_end)
    slp_1t1l = fit_lin_envelope(t, d["pe_1t1l"], 0.65 * t_end, t_end)
    pe_ch_l = float(np.mean(d["pe_ch"][late]))
    pe_1t_l = float(np.mean(d["pe_1t"][late]))
    pe_1t1l_l = float(np.mean(d["pe_1t1l"][late]))
    pe_mean_l = float(np.mean(d["pe_mean"][late]))
    pe_1l_l = float(np.mean(d["pe_1l"][late]))
    # Identify dominant late mode
    mode_shares = {
        "1T": pe_1t_l, "1T1L": pe_1t1l_l, "2T": float(np.mean(d["pe_2t"][late])),
        "1R": float(np.mean(d["pe_1r"][late])), "1L": pe_1l_l, "k0": pe_mean_l,
    }
    dom_mode = max(mode_shares, key=mode_shares.get)
    return {
        "t_end": t_end,
        "p_peak_late": float(np.mean(d["p_peak"][late])),
        "p_peak_max_late": float(np.max(d["p_peak"][late])),
        "p_peak_end": float(d["p_peak"][-1]),
        "max_abs_pbar_pct": float(np.max(np.abs(d["p_mean"][late]))),
        "e_wave_late": float(np.mean(d["e_ch"][late])),
        "pe_ch_late": pe_ch_l, "pe_1t_late": pe_1t_l, "pe_1t1l_late": pe_1t1l_l,
        "pe_mean_late": pe_mean_l, "pe_1l_late": pe_1l_l,
        "frac_1t1l_of_pe": float(pe_1t1l_l / max(pe_ch_l, 1e-40)),
        "frac_k0_of_pe": float(pe_mean_l / max(pe_ch_l, 1e-40)),
        "dom_mode": dom_mode,
        "slope_tail": slp, "slope_1t_last20": slp_1t_20, "slope_1t1l_tail": slp_1t1l,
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
    cache_dir = os.environ.get("EXP018_CACHE_DIR", "/tmp/exp018_cache")
    os.makedirs(cache_dir, exist_ok=True)
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    cpath = lambda tag: os.path.join(cache_dir, f"{tag}.pkl")

    print("=" * 100)
    print("Entry 018: Stretched-Grid Outer-Wall Stokes Layers, Subcritical k=0 Fold & Stochastic Triggering")
    print("=" * 100)

    # ---- Step 0A: Exact Spectral & 0D Anchors ----
    print("\n--- Step 0A: Exact Radial Chebyshev Outer-Wall NS & Faceplate Stokes Anchors ---")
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
        print(f"  Exact Cheb {name:2s}: SF={sf.real:+.5f}{sf.imag:+.4f}i | NS={ns.real:+.5f}{ns.imag:+.4f}i | d_a={ns.real-sf.real:+.5f} (KS={ks:+.5f})")

    cheb_fp_inf = exact_1d_faceplate_noslip_cheb(0.12, np.inf, S11, N=80)
    cheb_fp_500 = exact_1d_faceplate_noslip_cheb(0.12, 500.0, S11, N=80)
    print(f"  Exact Faceplate Cheb 1T (M_c=0.12): Re=inf {cheb_fp_inf.real:+.5f}{cheb_fp_inf.imag:+.4f}i | Re=500 {cheb_fp_500.real:+.5f}{cheb_fp_500.imag:+.4f}i")

    ode0d_ablat = {
        "full_psi25_A04": run_0d_chug_ode(0.25, 0.04, kappa_nl=KAPPA_NL, feed_nl=True),
        "lin_flame_psi25_A04": run_0d_chug_ode(0.25, 0.04, kappa_nl=0.0, feed_nl=True),
        "lin_feed_psi25_A04": run_0d_chug_ode(0.25, 0.04, kappa_nl=KAPPA_NL, feed_nl=False),
        "full_psi35_A04": run_0d_chug_ode(0.35, 0.04, kappa_nl=KAPPA_NL, feed_nl=True),
        "full_psi25_A01": run_0d_chug_ode(0.25, 0.01, kappa_nl=KAPPA_NL, feed_nl=True),
    }
    print("  0D Lumped Chug Ablation (psi=0.25, A0=0.04):")
    for k, v in ode0d_ablat.items():
        print(f"    {k:22s}: p_late={v['p_peak_late_pct']:6.2f}%, triggered={v['triggered']}")

    # ---- Step 0B: Axisymmetric Bell Bases & 3D No-Slip Wakes ----
    print("\n--- Step 0B: Axisymmetric Smooth-Bell Bases (Slip & No-Slip Outer Wall) & 3D Wakes ---")
    axi_tasks = [
        ("axi_32", dict(nx=32, nr=10, Re=500.0, eta_stretch=0.0, outer_wall_noslip=False, tol=1e-9), cpath("axi_32")),
        ("axi_36", dict(nx=36, nr=12, Re=500.0, eta_stretch=0.0, outer_wall_noslip=False, tol=1e-9), cpath("axi_36")),
        ("axi_32_st_sf", dict(nx=32, nr=14, Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, tol=1e-9), cpath("axi_32_st_sf")),
        ("axi_32_st_ns", dict(nx=32, nr=14, Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, tol=1e-8), cpath("axi_32_st_ns")),
    ]
    axi_res = {}
    with ProcessPoolExecutor(max_workers=min(4, n_workers)) as ex:
        for name, out, dt in ex.map(_run_axi_task, axi_tasks):
            axi_res[name] = out
            print(f"  {name:14s}: rhs={out['rhs_max']:.2e} (it={out['iters']}), M_th=({out['M_throat_center']:.3f},{out['M_throat_wall']:.3f}), "
                  f"M_ex=({out['M_exit_center']:.3f},{out['M_exit_wall']:.3f}), d*={out['delta_star_mid']:.4f} ({dt:.1f}s)")

    wake_tasks = [
        ("wake_bell_40", dict(nx=32, nr=10, nth=40, mode="bell_smooth", Re=500.0, prim_axi_base=axi_res["axi_32"]["prim_axi"]), cpath("wake_bell_40")),
        ("wake_bell_36", dict(nx=36, nr=12, nth=40, mode="bell_smooth", Re=500.0, prim_axi_base=axi_res["axi_36"]["prim_axi"]), cpath("wake_bell_36")),
    ]
    wakes = {}
    with ProcessPoolExecutor(max_workers=min(2, n_workers)) as ex:
        for name, out, dt in ex.map(_run_wake_task, wake_tasks):
            wakes[name] = out
            print(f"  {name:14s}: rhs={out['rhs_max']:.2e} (it={out['iters']}) ({dt:.1f}s)")

    # ---- Phase 1: Exp 1 (Conservation, Outer-Wall Kirchhoff-Stokes, Faceplate Stokes) + Exp 2 & 3 Linear ----
    print("\n--- Phase 1: Conservation, Outer-Wall Kirchhoff-Stokes, Faceplate Stokes & Linear Sweeps ---")
    cav50_lin = make_triband_clip(0.05, nonlinear=False)
    cav50_nl = make_triband_clip(0.05, nonlinear=True)
    cav60_nl = make_triband_clip(0.06, nonlinear=True)

    p1_jobs = {
        # 1A: Stretched curved-bell conservation (no-slip outer wall + 5 no-slip baffles!)
        "cons_stretched_noslip_wavy": dict(
            nx=16, nr=12, nth=40, t_end=2.0, mode="periodic_bump", Re=500.0,
            x_stretch=1.5, eta_stretch=1.8, outer_wall_noslip=True,
            init_type="periodic_3d_wave", A_eq=0.05, n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=True, record_stride=10,
        ),
        # 3A: Zero-drift equilibrium floor with no-slip outer wall + coupled cavities/feed/flame
        "drift_bell_st_ns_eq": dict(
            nx=32, nr=14, nth=40, t_end=40.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6,
            outer_wall_noslip=True, init_type="steady_mean", A_eq=0.0, n_p=0.34,
            feed_spec={"psi": 0.35, "nonlinear": True, "check_valve": True},
            n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=False, cav_spec=cav50_nl,
            prim_base=axi_res["axi_32_st_ns"]["prim_axi"], record_stride=20,
        ),
        # 1B: Closed-cylinder outer-wall Kirchhoff-Stokes benchmark vs exact radial Chebyshev (Re=500)
        "disk_1T_sf_20": dict(nx=1, nr=20, nth=48, t_end=24.0, mode="closed", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="spin_1T", A_eq=1e-4, record_stride=8),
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
        # 1C: Resolving Peer Review #12's faceplate Stokes layer (x-stretched straight duct, M_c=0.12)
        "fp_unif_inf": dict(nx=48, nr=12, nth=40, t_end=16.0, mode="straight", Re=np.inf, x_stretch=0.0, init_type="spin_1T", A_eq=1e-4, record_stride=10),
        "fp_unif_500": dict(nx=48, nr=12, nth=40, t_end=16.0, mode="straight", Re=500.0, x_stretch=0.0, faceplate_dirichlet=True, init_type="spin_1T", A_eq=1e-4, record_stride=10),
        "fp_strx_inf": dict(nx=48, nr=12, nth=40, t_end=16.0, mode="straight", Re=np.inf, x_stretch=2.0, init_type="spin_1T", A_eq=1e-4, record_stride=12),
        "fp_strx_500": dict(nx=48, nr=12, nth=40, t_end=16.0, mode="straight", Re=500.0, x_stretch=2.0, faceplate_dirichlet=True, init_type="spin_1T", A_eq=1e-4, record_stride=16),
        # 2B: Smooth-bell linear bulk_k0 sweep across psi = 0.15..0.35 (pins down linear psi_crit_bell!)
        "lin_k0_p15": dict(nx=32, nr=10, nth=40, t_end=70.0, mode="bell_smooth", Re=500.0, init_type="bulk_k0", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.15, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, prim_base=axi_res["axi_32"]["prim_axi"], record_stride=24),
        "lin_k0_p20": dict(nx=32, nr=10, nth=40, t_end=70.0, mode="bell_smooth", Re=500.0, init_type="bulk_k0", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.20, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, prim_base=axi_res["axi_32"]["prim_axi"], record_stride=24),
        "lin_k0_p25": dict(nx=32, nr=10, nth=40, t_end=70.0, mode="bell_smooth", Re=500.0, init_type="bulk_k0", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.25, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, prim_base=axi_res["axi_32"]["prim_axi"], record_stride=24),
        "lin_k0_p30": dict(nx=32, nr=10, nth=40, t_end=70.0, mode="bell_smooth", Re=500.0, init_type="bulk_k0", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.30, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, prim_base=axi_res["axi_32"]["prim_axi"], record_stride=24),
        "lin_k0_p35": dict(nx=32, nr=10, nth=40, t_end=70.0, mode="bell_smooth", Re=500.0, init_type="bulk_k0", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.35, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, prim_base=axi_res["axi_32"]["prim_axi"], record_stride=24),
        # 3B: Smooth-bell stretched-eta outer-wall free-slip vs no-slip (cold 1T, 1L, 1R + hot tri50 1T)
        "bell_cold_sf_1T": dict(nx=32, nr=14, nth=40, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="spin_1T", A_eq=1e-4, prim_base=axi_res["axi_32_st_sf"]["prim_axi"], record_stride=16),
        "bell_cold_ns_1T": dict(nx=32, nr=14, nth=40, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="spin_1T", A_eq=1e-4, prim_base=axi_res["axi_32_st_ns"]["prim_axi"], record_stride=16),
        "bell_cold_sf_1L": dict(nx=32, nr=14, nth=8, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="1L", A_eq=1e-4, prim_base=axi_res["axi_32_st_sf"]["prim_axi"], record_stride=12),
        "bell_cold_ns_1L": dict(nx=32, nr=14, nth=8, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="1L", A_eq=1e-4, prim_base=axi_res["axi_32_st_ns"]["prim_axi"], record_stride=12),
        "bell_cold_sf_1R": dict(nx=32, nr=14, nth=8, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="1R", A_eq=1e-4, prim_base=axi_res["axi_32_st_sf"]["prim_axi"], record_stride=12),
        "bell_cold_ns_1R": dict(nx=32, nr=14, nth=8, t_end=30.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="1R", A_eq=1e-4, prim_base=axi_res["axi_32_st_ns"]["prim_axi"], record_stride=12),
        "bell_hot_sf_tri50": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=False, init_type="spin_1T", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.35, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, prim_base=axi_res["axi_32_st_sf"]["prim_axi"], record_stride=20),
        "bell_hot_ns_tri50": dict(nx=32, nr=14, nth=40, t_end=36.0, mode="bell_smooth", Re=500.0, eta_stretch=1.6, outer_wall_noslip=True, init_type="spin_1T", A_eq=1e-4, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.35, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, prim_base=axi_res["axi_32_st_ns"]["prim_axi"], record_stride=20),
        # 4A: dt-invariance & Noiray-Schuermans fluctuation-dissipation linear check (cfl=0.28 vs 0.14)
        "noise_lin_cfl28": dict(nx=32, nr=10, nth=40, t_end=70.0, mode="bell_smooth", Re=500.0, init_type="steady_mean", A_eq=0.0, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.35, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, prim_base=axi_res["axi_32"]["prim_axi"], noise_spec={"sigma": 2e-4, "seed": 101}, cfl=0.28, record_stride=24),
        "noise_lin_cfl14": dict(nx=32, nr=10, nth=40, t_end=70.0, mode="bell_smooth", Re=500.0, init_type="steady_mean", A_eq=0.0, n_p=0.34, kappa_nl=0.0, feed_spec={"psi": 0.35, "nonlinear": False}, n_baffles=5, L_b=0.45, r_b=0.42, cav_spec=cav50_lin, prim_base=axi_res["axi_32"]["prim_axi"], noise_spec={"sigma": 2e-4, "seed": 202}, cfl=0.14, record_stride=48),
    }

    p1_res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_sim_task, (k, kw, cpath(f"p1_{k}"))) for k, kw in p1_jobs.items()]
        done_cnt = 0
        for fut in as_completed(futs):
            name, out, dt = fut.result(); p1_res[name] = out; done_cnt += 1
            if dt > 0.0:
                print(f"    [{done_cnt:2d}/{len(p1_jobs)}] {name} ({dt:.1f}s)")

    # ---- Phase 2: Exp 2 (3-Way Ablation, (psi, A0) Fold, All-6-Mode psi=0.35) + Exp 3 NL + Exp 4 Stochastic ----
    print("\n--- Phase 2: 3D k=0 Ablation, (psi, A0) Fold, All-6-Mode psi=0.35, Outer-Wall NL & Stochastic Escape ---")
    def _bell_nl(psi=0.25, init="bulk_k0", A_eq=0.04, t_end=140.0, noslip_baf=True, beta=0.05,
                 kappa_nl=KAPPA_NL, feed_nl=True, noise_spec=None, nx=32, nr=10, eta_stretch=0.0,
                 outer_wall_noslip=False, prim_base=None):
        cav = cav60_nl if beta > 0.055 else cav50_nl
        if prim_base is None:
            if nx == 36:
                prim_base = wakes["wake_bell_36"]["prim_3d"] if noslip_baf else axi_res["axi_36"]["prim_axi"]
            else:
                prim_base = wakes["wake_bell_40"]["prim_3d"] if noslip_baf else axi_res["axi_32"]["prim_axi"]
        return dict(
            nx=nx, nr=nr, nth=40, t_end=t_end, mode="bell_smooth", Re=500.0, eta_stretch=eta_stretch,
            outer_wall_noslip=outer_wall_noslip, init_type=init, A_eq=A_eq, n_p=0.34, kappa_nl=kappa_nl,
            feed_spec={"psi": psi, "nonlinear": feed_nl, "check_valve": True},
            n_baffles=5, L_b=0.45, r_b=0.42, baffle_noslip=noslip_baf, cav_spec=cav,
            prim_base=prim_base, noise_spec=noise_spec, record_stride=32,
        )

    p2_jobs = {
        # 2A: 3-way physical mechanism ablation at psi=0.25, A0=0.04
        "ablat_full": _bell_nl(psi=0.25, init="bulk_k0", A_eq=0.04, t_end=140.0, noslip_baf=True, kappa_nl=KAPPA_NL, feed_nl=True),
        "ablat_lin_flame": _bell_nl(psi=0.25, init="bulk_k0", A_eq=0.04, t_end=140.0, noslip_baf=True, kappa_nl=0.0, feed_nl=True),
        "ablat_lin_feed": _bell_nl(psi=0.25, init="bulk_k0", A_eq=0.04, t_end=140.0, noslip_baf=True, kappa_nl=KAPPA_NL, feed_nl=False),
        # 2B: 2D (psi, A0) subcritical k=0 fold map (no-slip wake, 5.0% tri50_clip)
        "fold_p20_A01": _bell_nl(psi=0.20, init="bulk_k0", A_eq=0.01, t_end=140.0),
        "fold_p20_A02": _bell_nl(psi=0.20, init="bulk_k0", A_eq=0.02, t_end=140.0),
        "fold_p25_A01": _bell_nl(psi=0.25, init="bulk_k0", A_eq=0.01, t_end=140.0),
        "fold_p25_A02": _bell_nl(psi=0.25, init="bulk_k0", A_eq=0.02, t_end=140.0),
        "fold_p28_A04": _bell_nl(psi=0.28, init="bulk_k0", A_eq=0.04, t_end=140.0),
        "fold_p28_A06": _bell_nl(psi=0.28, init="bulk_k0", A_eq=0.06, t_end=140.0),
        "fold_p30_A04": _bell_nl(psi=0.30, init="bulk_k0", A_eq=0.04, t_end=140.0),
        "fold_p30_A06": _bell_nl(psi=0.30, init="bulk_k0", A_eq=0.06, t_end=140.0),
        "fold_p35_A06": _bell_nl(psi=0.35, init="bulk_k0", A_eq=0.06, t_end=140.0),
        # 2C: Simultaneous ALL-6-MODE quench verification at psi = 0.35 (5.0% tri50_clip, A0=0.04)
        "all6_p35_1T": _bell_nl(psi=0.35, init="spin_1T", A_eq=0.04, t_end=150.0),
        "all6_p35_st1T": _bell_nl(psi=0.35, init="stand_1T", A_eq=0.04, t_end=140.0),
        "all6_p35_2T": _bell_nl(psi=0.35, init="spin_2T", A_eq=0.04, t_end=120.0),
        "all6_p35_1R": _bell_nl(psi=0.35, init="1R", A_eq=0.04, t_end=140.0),
        "all6_p35_1L": _bell_nl(psi=0.35, init="1L", A_eq=0.04, t_end=140.0),
        "all6_p35_k0": _bell_nl(psi=0.35, init="bulk_k0", A_eq=0.04, t_end=140.0),
        "all6_p35_slip_1T": _bell_nl(psi=0.35, init="spin_1T", A_eq=0.04, t_end=150.0, noslip_baf=False),
        "all6_36_p35_1T": _bell_nl(psi=0.35, init="spin_1T", A_eq=0.04, t_end=140.0, nx=36, nr=12),
        "all6_36_p35_k0": _bell_nl(psi=0.35, init="bulk_k0", A_eq=0.04, t_end=140.0, nx=36, nr=12),
        # 3C: Nonlinear outer-wall no-slip vs free-slip (32x14x40 stretched-eta, psi=0.35, slip baffles)
        "nl_ow_sf_1T": _bell_nl(psi=0.35, init="spin_1T", A_eq=0.04, t_end=120.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=False, prim_base=axi_res["axi_32_st_sf"]["prim_axi"]),
        "nl_ow_ns_1T": _bell_nl(psi=0.35, init="spin_1T", A_eq=0.04, t_end=120.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=True, prim_base=axi_res["axi_32_st_ns"]["prim_axi"]),
        "nl_ow_ns_k0": _bell_nl(psi=0.35, init="bulk_k0", A_eq=0.04, t_end=120.0, noslip_baf=False, nr=14, eta_stretch=1.6, outer_wall_noslip=True, prim_base=axi_res["axi_32_st_ns"]["prim_axi"]),
        # 4B: Noiray-Schuermans broadband 3D stochastic turbulence triggering (A0=0, t=150, calibrated sigma)
        "stoc_50_p25_s0010": _bell_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, beta=0.05, noise_spec={"sigma": 0.0010, "seed": 11}),
        "stoc_50_p25_s0020": _bell_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, beta=0.05, noise_spec={"sigma": 0.0020, "seed": 11}),
        "stoc_50_p25_s0020_b": _bell_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, beta=0.05, noise_spec={"sigma": 0.0020, "seed": 22}),
        "stoc_50_p25_s0035": _bell_nl(psi=0.25, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, beta=0.05, noise_spec={"sigma": 0.0035, "seed": 11}),
        "stoc_50_p35_s0020": _bell_nl(psi=0.35, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, beta=0.05, noise_spec={"sigma": 0.0020, "seed": 11}),
        "stoc_50_p35_s0035": _bell_nl(psi=0.35, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, beta=0.05, noise_spec={"sigma": 0.0035, "seed": 11}),
        "stoc_50_p35_s0035_b": _bell_nl(psi=0.35, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, beta=0.05, noise_spec={"sigma": 0.0035, "seed": 22}),
        "stoc_50_p35_s0055": _bell_nl(psi=0.35, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, beta=0.05, noise_spec={"sigma": 0.0055, "seed": 11}),
        "stoc_60_p35_s0035": _bell_nl(psi=0.35, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, beta=0.06, noise_spec={"sigma": 0.0035, "seed": 11}),
        "stoc_60_p35_s0055": _bell_nl(psi=0.35, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, beta=0.06, noise_spec={"sigma": 0.0055, "seed": 11}),
        "stoc_60_p35_s0055_b": _bell_nl(psi=0.35, init="steady_mean", A_eq=0.0, t_end=150.0, noslip_baf=False, beta=0.06, noise_spec={"sigma": 0.0055, "seed": 22}),
    }

    p2_res = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_run_sim_task, (k, kw, cpath(f"p2_{k}"))) for k, kw in p2_jobs.items()]
        done_cnt = 0
        for fut in as_completed(futs):
            name, out, dt = fut.result(); p2_res[name] = out; done_cnt += 1
            if dt > 0.0:
                print(f"    [{done_cnt:2d}/{len(p2_jobs)}] {name} ({dt:.1f}s)")

    # ---- Assemble Metrics ----
    metrics = {
        "meta": {"entry": "018", "Re": 500.0, "M_c": 0.12, "n_p": 0.34, "omega_hp": 0.50, "runtime_sec": round(time.time() - t_start, 1)},
        "exp1_stokes_walls": {
            "cons_stretched_noslip_wavy": {
                "gcl_x": float(p1_res["cons_stretched_noslip_wavy"]["gcl_x"]),
                "gcl_r": float(p1_res["cons_stretched_noslip_wavy"]["gcl_r"]),
                "mass": float(p1_res["cons_stretched_noslip_wavy"]["max_cons"][0]),
                "ang_mom": float(p1_res["cons_stretched_noslip_wavy"]["max_cons"][3]),
                "energy": float(p1_res["cons_stretched_noslip_wavy"]["max_cons"][4]),
            },
            "exact_cheb_outer": cheb_outer,
            "exact_cheb_faceplate": {
                "re_inf_alpha": float(cheb_fp_inf.real), "re_inf_omega": float(cheb_fp_inf.imag),
                "re_500_alpha": float(cheb_fp_500.real), "re_500_omega": float(cheb_fp_500.imag),
            },
            "disk_pde": {
                k: summarize_lin(p1_res[k], "1T" if "1T" in k else ("2T" if "2T" in k else ("1R" if "1R" in k else "1L")), t0=6.0)
                for k in ("disk_1T_sf_20", "disk_1T_ns_unif12", "disk_1T_ns_st12", "disk_1T_ns_st20", "disk_1T_ns_st28",
                          "disk_2T_sf_20", "disk_2T_ns_st20", "disk_1R_sf_20", "disk_1R_ns_st20", "disk_1L_sf_20", "disk_1L_ns_st20")
            },
            "faceplate_pde": {
                k: summarize_lin(p1_res[k], "1T", t0=6.0)
                for k in ("fp_unif_inf", "fp_unif_500", "fp_strx_inf", "fp_strx_500")
            },
        },
        "exp2_k0_fold_and_all6": {
            "ode0d_ablation": ode0d_ablat,
            "lin_k0_sweep": {k: summarize_lin(p1_res[k], "k0", t0=15.0) for k in ("lin_k0_p15", "lin_k0_p20", "lin_k0_p25", "lin_k0_p30", "lin_k0_p35")},
            "ablation_3d": {k: summarize_nl(p2_res[k]) for k in ("ablat_full", "ablat_lin_flame", "ablat_lin_feed")},
            "fold_map": {k: summarize_nl(p2_res[k]) for k in ("fold_p20_A01", "fold_p20_A02", "fold_p25_A01", "fold_p25_A02", "ablat_full", "fold_p28_A04", "fold_p28_A06", "fold_p30_A04", "fold_p30_A06", "all6_p35_k0", "fold_p35_A06")},
            "all6_psi35": {k: summarize_nl(p2_res[k]) for k in ("all6_p35_1T", "all6_p35_st1T", "all6_p35_2T", "all6_p35_1R", "all6_p35_1L", "all6_p35_k0", "all6_p35_slip_1T", "all6_36_p35_1T", "all6_36_p35_k0")},
        },
        "exp3_bell_outer_wall": {
            "axi_bases": {
                k: {kk: v for kk, v in axi_res[k].items() if not isinstance(v, np.ndarray)}
                for k in ("axi_32_st_sf", "axi_32_st_ns")
            },
            "drift_bell_st_ns_eq": {
                "base_rhs_max": float(p1_res["drift_bell_st_ns_eq"]["base_rhs_max"]),
                "quiescent_err": float(p1_res["drift_bell_st_ns_eq"]["quiescent_err"]),
                "e_ch_end": float(p1_res["drift_bell_st_ns_eq"]["e_ch"][-1]),
            },
            "lin_outer_wall": {
                k: summarize_lin(p1_res[k], "1L" if "1L" in k else ("1R" if "1R" in k else "1T"), t0=10.0)
                for k in ("bell_cold_sf_1T", "bell_cold_ns_1T", "bell_cold_sf_1L", "bell_cold_ns_1L", "bell_cold_sf_1R", "bell_cold_ns_1R", "bell_hot_sf_tri50", "bell_hot_ns_tri50")
            },
            "nl_outer_wall": {k: summarize_nl(p2_res[k]) for k in ("nl_ow_sf_1T", "nl_ow_ns_1T", "nl_ow_ns_k0")},
        },
        "exp4_stochastic_triggering": {
            "dt_invariance": {
                k: summarize_nl(p1_res[k]) for k in ("noise_lin_cfl28", "noise_lin_cfl14")
            },
            "escape_runs": {
                k: summarize_nl(p2_res[k]) for k in (
                    "stoc_50_p25_s0010", "stoc_50_p25_s0020", "stoc_50_p25_s0020_b", "stoc_50_p25_s0035",
                    "stoc_50_p35_s0020", "stoc_50_p35_s0035", "stoc_50_p35_s0035_b", "stoc_50_p35_s0055",
                    "stoc_60_p35_s0035", "stoc_60_p35_s0055", "stoc_60_p35_s0055_b",
                )
            },
        },
    }

    # Print comprehensive summaries
    print("\n--- Summary Exp 1: Stretched-Grid Outer-Wall Kirchhoff-Stokes & Faceplate Stokes ---")
    print("  cons_stretched_noslip_wavy:", metrics["exp1_stokes_walls"]["cons_stretched_noslip_wavy"])
    for k, v in metrics["exp1_stokes_walls"]["disk_pde"].items():
        print(f"  {k:20s}: a_ch={v['alpha_ch']:+.5f}, a_mode={v['alpha_mode']:+.5f}, w={v['omega']:.4f}")
    for k, v in metrics["exp1_stokes_walls"]["faceplate_pde"].items():
        print(f"  {k:20s}: a_ch={v['alpha_ch']:+.5f}, a_mode={v['alpha_mode']:+.5f}, w={v['omega']:.4f}")

    print("\n--- Summary Exp 2: Linear k=0 Sweep, 3D Ablation, Fold & All-6-Mode psi=0.35 ---")
    for k, v in metrics["exp2_k0_fold_and_all6"]["lin_k0_sweep"].items():
        print(f"  {k:12s}: a_ch={v['alpha_ch']:+.5f}, a_k0={v['alpha_mode']:+.5f}, w={v['omega']:.4f}")
    for grp in ("ablation_3d", "fold_map", "all6_psi35"):
        print(f"  [{grp}]")
        for k, v in metrics["exp2_k0_fold_and_all6"][grp].items():
            print(f"    {k:18s}: P_late={v['p_peak_late']:6.3f}% (end={v['p_peak_end']:6.3f}%), E={v['e_wave_late']:.2e}, dom={v['dom_mode']:4s}, slp={v['slope_tail']:+.4f}")

    print("\n--- Summary Exp 3: No-Slip Outer Wall in Smooth Bell ---")
    print("  drift_bell_st_ns_eq:", metrics["exp3_bell_outer_wall"]["drift_bell_st_ns_eq"])
    for k, v in metrics["exp3_bell_outer_wall"]["lin_outer_wall"].items():
        print(f"  {k:20s}: a_ch={v['alpha_ch']:+.5f}, a_mode={v['alpha_mode']:+.5f}, w={v['omega']:.4f}")
    for k, v in metrics["exp3_bell_outer_wall"]["nl_outer_wall"].items():
        print(f"  {k:20s}: P_late={v['p_peak_late']:6.3f}% (end={v['p_peak_end']:6.3f}%), dom={v['dom_mode']:4s}, slp={v['slope_tail']:+.4f}")

    print("\n--- Summary Exp 4: Noiray-Schuermans Stochastic Triggering ---")
    for k, v in metrics["exp4_stochastic_triggering"]["dt_invariance"].items():
        print(f"  {k:18s}: dt={v['dt_mean']:.5f}, E_late={v['e_wave_late']:.3e}, PE_k0={v['pe_mean_late']:.3e}, PE_1T={v['pe_1t_late']:.3e}")
    for k, v in metrics["exp4_stochastic_triggering"]["escape_runs"].items():
        print(f"  {k:20s}: P_late={v['p_peak_late']:6.3f}% (max={v['p_peak_max_late']:6.3f}%), E={v['e_wave_late']:.2e}, dom={v['dom_mode']:4s}, k0%={100*v['frac_k0_of_pe']:4.1f}%, 1T1L%={100*v['frac_1t1l_of_pe']:4.1f}%, slp={v['slope_tail']:+.4f}")

    with open(RESULTS_DIR / "exp018_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics -> {RESULTS_DIR / 'exp018_metrics.json'}")

    # -----------------------------------------------------------------------
    # Figure 1: Outer-Wall Kirchhoff-Stokes Benchmark & Faceplate Stokes Layer
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)

    # (a) Exact Radial Chebyshev vs Stretched 3D PDE across 1T, 2T, 1R, 1L
    ax = axes[0]
    modes_b = ["1T", "2T", "1R", "1L"]
    x_pos = np.arange(len(modes_b))
    w_bar = 0.24
    cheb_sf_v = [-cheb_outer[m]["sf_alpha"] for m in modes_b]
    cheb_ns_v = [-cheb_outer[m]["ns_alpha"] for m in modes_b]
    pde_ns_v = [-metrics["exp1_stokes_walls"]["disk_pde"][f"disk_{m}_ns_st20"]["alpha_mode"] for m in modes_b]
    ax.bar(x_pos - w_bar, cheb_sf_v, width=w_bar, color="#94a3b8", label="Exact Cheb Stress-Free")
    ax.bar(x_pos, cheb_ns_v, width=w_bar, color="#1d4ed8", label="Exact Cheb No-Slip Wall")
    ax.bar(x_pos + w_bar, pde_ns_v, width=w_bar, color="#ea580c", label="Stretched 3D NS PDE ($n_r=20$)")
    ax.set_xticks(x_pos); ax.set_xticklabels(modes_b)
    ax.set_ylim(0.0, 0.092)
    ax.set_ylabel(r"Cold damping rate $-\alpha$ ($\mathrm{Re}=500$)")
    ax.set_title("(a) Exact Kirchhoff–Stokes Outer Wall\n(Adiabatic wall: 1T/2T/1L jump; 1R = 0.000)")
    ax.legend(fontsize=8.0, loc="upper left"); ax.grid(axis="y", alpha=0.25)

    # (b) Radial convergence on 1T + Faceplate Stokes Layer resolution (Exp 1C)
    ax = axes[1]
    nrs = [12, 20, 28]
    a_st = [-metrics["exp1_stokes_walls"]["disk_pde"][f"disk_1T_ns_st{n}"]["alpha_mode"] for n in nrs]
    a_un = -metrics["exp1_stokes_walls"]["disk_pde"]["disk_1T_ns_unif12"]["alpha_mode"]
    ax.plot(nrs, a_st, "o-", color="#1d4ed8", lw=2.2, ms=7, label="Stretched $\\eta$ ($\\beta=1.6$) 3D PDE")
    ax.plot([12], [a_un], "s", color="#dc2626", ms=8, label=f"Uniform $n_r=12$ ({a_un:.4f})")
    ax.axhline(-cheb_outer["1T"]["ns_alpha"], color="#059669", ls="--", lw=1.8, label=f"Exact Cheb NS ({-cheb_outer['1T']['ns_alpha']:.4f})")
    ax.axhline(-cheb_outer["1T"]["sf_alpha"], color="#64748b", ls=":", lw=1.5, label=f"Exact Cheb SF ({-cheb_outer['1T']['sf_alpha']:.4f})")
    ax.set_xlabel(r"Radial cells $n_r$"); ax.set_ylabel(r"Closed-disk $1T$ damping $-\alpha_{1T}$")
    ax.set_title("(b) Outer-Wall Radial Convergence (1T)\n(Stretched grid resolves $\\delta=0.043$)")
    ax.set_xticks(nrs); ax.legend(fontsize=8.0, loc="center right"); ax.grid(alpha=0.25)

    # (c) Smooth-bell no-slip outer wall boundary layer & cold-mode selectivity (Exp 3)
    ax = axes[2]
    etac_st = axi_res["axi_32_st_ns"]["etac"]
    ax.plot(axi_res["axi_32_st_sf"]["u_mid_prof"], etac_st, "--", color="#64748b", lw=2.0, label="Free-slip outer wall ($x=0.75$)")
    ax.plot(axi_res["axi_32_st_ns"]["u_mid_prof"], etac_st, "-", color="#1d4ed8", lw=2.4, label=f"No-slip outer wall ($\\delta^*={axi_res['axi_32_st_ns']['delta_star_mid']:.3f}$)")
    ax.plot(axi_res["axi_32_st_ns"]["M_exit_prof"] * 0.1, etac_st, ":", color="#ea580c", lw=2.0, label=f"No-slip $0.1 M_{{\\mathrm{{exit}}}}$ (core {axi_res['axi_32_st_ns']['M_exit_center']:.2f})")
    ax.set_xlabel(r"Axial speed $u_x$ (or $0.1\,M_{\mathrm{exit}}$)"); ax.set_ylabel(r"Normalized radius $\eta = r/R(x)$")
    ax.set_title("(c) Smooth-Bell Outer-Wall Boundary Layer\n(Supersonic core preserved; 1T/1L boosted)")
    ax.legend(fontsize=8.0, loc="lower left"); ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp018_stokes_outer_wall_bell.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: Subcritical k=0 Mechanism Ablation, (psi, A0) Fold & All-6-Mode Quench
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)

    # (a) 3-Way Mechanism Ablation at psi=0.25, A0=0.04
    ax = axes[0]
    for key, lbl, col, ls in [
        ("ablat_full", "Full nonlinear (cubic flame + check-valve)", "#dc2626", "-"),
        ("ablat_lin_flame", "Linear flame ($\\kappa_{\\mathrm{nl}}=0$) + NL check-valve", "#2563eb", "--"),
        ("ablat_lin_feed", "Cubic flame ($\\kappa_{\\mathrm{nl}}=4.5$) + linear feed", "#059669", "-."),
        ("all6_p35_k0", "Full nonlinear at stiff $\\psi=0.35$", "#7c3aed", ":"),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["e_ch"], 1e-12), color=col, ls=ls, lw=2.1, label=f"{lbl} ({s['p_peak_end']:.2f}%)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title("(a) 3D Mechanism Ablation ($\\psi=0.25, A_0=0.04$)\n(Isolating cubic flame vs. check-valve choking)")
    ax.legend(fontsize=7.6, loc="lower left"); ax.grid(alpha=0.25)

    # (b) 2D (psi, A0) Subcritical k=0 Fold Phase Diagram + Linear alpha_k0(psi)
    ax = axes[1]
    fold_pts = [
        (0.20, 0.01, "fold_p20_A01"), (0.20, 0.02, "fold_p20_A02"),
        (0.25, 0.01, "fold_p25_A01"), (0.25, 0.02, "fold_p25_A02"), (0.25, 0.04, "ablat_full"),
        (0.28, 0.04, "fold_p28_A04"), (0.28, 0.06, "fold_p28_A06"),
        (0.30, 0.04, "fold_p30_A04"), (0.30, 0.06, "fold_p30_A06"),
        (0.35, 0.04, "all6_p35_k0"), (0.35, 0.06, "fold_p35_A06"),
    ]
    trig_x, trig_y, q_x, q_y = [], [], [], []
    for psi_v, a_v, k in fold_pts:
        s = summarize_nl(p2_res[k])
        is_trig = (s["p_peak_late"] > 1.5) or (s["slope_tail"] > 0.0)
        if is_trig:
            trig_x.append(psi_v); trig_y.append(a_v)
        else:
            q_x.append(psi_v); q_y.append(a_v)
    ax.scatter(trig_x, trig_y, s=110, marker="X", color="#dc2626", zorder=5, label="Triggered $k=0$ chugging")
    ax.scatter(q_x, q_y, s=95, marker="o", color="#059669", zorder=5, label="Quenched $k=0$ decay")
    # Annotate linear stability boundary
    psis_l = [0.15, 0.20, 0.25, 0.30, 0.35]
    alps_l = [metrics["exp2_k0_fold_and_all6"]["lin_k0_sweep"][f"lin_k0_p{int(round(p*100))}"]["alpha_mode"] for p in psis_l]
    # interpolate linear psi_crit
    psi_lin_crit = None
    for i in range(len(psis_l) - 1):
        if alps_l[i] >= 0.0 and alps_l[i + 1] <= 0.0:
            psi_lin_crit = psis_l[i] + (0.0 - alps_l[i]) * (psis_l[i + 1] - psis_l[i]) / (alps_l[i + 1] - alps_l[i])
            ax.axvline(psi_lin_crit, color="#1d4ed8", ls="--", lw=1.8, label=f"Linear $\\psi_{{\\mathrm{{crit,bell}}}} \\approx {psi_lin_crit:.3f}$")
            break
    ax.set_xlabel(r"Feed stiffness $\psi = \Delta \bar{p}_{\mathrm{inj}} / \bar{p}$")
    ax.set_ylabel(r"Initial bulk pulse amplitude $A_0$")
    ax.set_title("(b) 2D $(\\psi, A_0)$ Subcritical $k=0$ Fold Map\n(Subcritical region persists past linear $\\psi_{\\mathrm{crit}}$)")
    ax.set_xlim(0.18, 0.37); ax.set_ylim(0.0, 0.084)
    ax.legend(fontsize=7.8, loc="upper right"); ax.grid(alpha=0.25)

    # (c) Simultaneous All-6-Mode Smooth-Bell Quench at psi = 0.35 (32x10x40 + 36x12x40)
    ax = axes[2]
    for key, lbl, col, ls in [
        ("all6_p35_1T", "5% No-slip $1T$", "#1d4ed8", "-"),
        ("all6_p35_st1T", "5% No-slip $st1T$", "#0891b2", "--"),
        ("all6_p35_2T", "5% No-slip $2T$", "#7c3aed", "-."),
        ("all6_p35_1R", "5% No-slip $1R$", "#d97706", ":"),
        ("all6_p35_1L", "5% No-slip $1L$", "#059669", "-"),
        ("all6_p35_k0", "5% No-slip $k=0$", "#e11d48", "-"),
        ("all6_36_p35_1T", "36x12x40 No-slip $1T$", "#0f172a", "--"),
        ("all6_36_p35_k0", "36x12x40 No-slip $k=0$", "#9f1239", ":"),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["e_ch"], 1e-11), color=col, ls=ls, lw=1.9, label=f"{lbl} ({s['p_peak_end']:.3f}%)")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title("(c) Verified Simultaneous All-6-Mode Quench\n(5.0% Tri-Band + $\\psi=0.35$; 32x10x40 & 36x12x40)")
    ax.legend(fontsize=7.3, loc="lower left"); ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp018_k0_subcritical_fold_all6.png", bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 3: Noiray-Schuermans Stochastic Turbulence Triggering Audit
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # (a) Time series of broadband noise-driven escape: quiet linear baseline vs nonlinear escape
    ax = axes[0]
    d_q = p1_res["noise_lin_cfl28"]; s_q = summarize_nl(d_q)
    ax.semilogy(d_q["t"], np.maximum(d_q["e_ch"], 1e-10), color="#64748b", ls=":", lw=1.8,
                label=f"5% $\\psi=0.35$, $\\sigma=0.0002$ lin ({s_q['p_peak_late']:.2f}%, {s_q['dom_mode']})")
    for key, lbl, col, ls in [
        ("stoc_50_p25_s0010", "5% $\\psi=0.25$, $\\sigma=0.0010$", "#f97316", "-."),
        ("stoc_50_p25_s0020", "5% $\\psi=0.25$, $\\sigma=0.0020$", "#dc2626", "-"),
        ("stoc_50_p25_s0035", "5% $\\psi=0.25$, $\\sigma=0.0035$", "#991b1b", "--"),
        ("stoc_50_p35_s0020", "5% $\\psi=0.35$, $\\sigma=0.0020$", "#2563eb", "-"),
        ("stoc_50_p35_s0035", "5% $\\psi=0.35$, $\\sigma=0.0035$", "#1d4ed8", "--"),
        ("stoc_50_p35_s0055", "5% $\\psi=0.35$, $\\sigma=0.0055$", "#7c3aed", "-."),
        ("stoc_60_p35_s0035", "6% $\\psi=0.35$, $\\sigma=0.0035$", "#059669", "-"),
    ]:
        d = p2_res[key]; s = summarize_nl(d)
        ax.semilogy(d["t"], np.maximum(d["e_ch"], 1e-10), color=col, ls=ls, lw=1.85,
                    label=f"{lbl} ({s['p_peak_late']:.2f}%, {s['dom_mode']})")
    ax.set_xlabel("Time $t$"); ax.set_ylabel(r"Chamber wave energy $E_{\mathrm{wave}}(t)$")
    ax.set_title("(a) Broadband 3D Stochastic Noise Escape ($A_0=0$)\n(1T1L escapes first for $\\sigma \\geq 0.001$; 6% cuts 1T1L)")
    ax.set_ylim(1e-8, 3e-3)
    ax.legend(fontsize=7.3, loc="lower right"); ax.grid(alpha=0.25)

    # (b) Late modal energy breakdown (k=0 vs 1T1L vs 1T)
    ax = axes[1]
    show_keys = [
        ("stoc_50_p25_s0010", "5% p25\n0.0010"),
        ("stoc_50_p25_s0020", "5% p25\n0.0020"),
        ("stoc_50_p25_s0035", "5% p25\n0.0035"),
        ("stoc_50_p35_s0020", "5% p35\n0.0020"),
        ("stoc_50_p35_s0035", "5% p35\n0.0035"),
        ("stoc_50_p35_s0055", "5% p35\n0.0055"),
        ("stoc_60_p35_s0035", "6% p35\n0.0035"),
        ("stoc_60_p35_s0055", "6% p35\n0.0055"),
    ]
    xs = np.arange(len(show_keys)); wb = 0.26
    pe_k0s = [metrics["exp4_stochastic_triggering"]["escape_runs"][k]["pe_mean_late"] for k, _ in show_keys]
    pe_1t1ls = [metrics["exp4_stochastic_triggering"]["escape_runs"][k]["pe_1t1l_late"] for k, _ in show_keys]
    pe_1ts = [metrics["exp4_stochastic_triggering"]["escape_runs"][k]["pe_1t_late"] for k, _ in show_keys]
    ax.bar(xs - wb, pe_k0s, width=wb, color="#dc2626", label=r"$PE_{k=0}$ (bulk chug)")
    ax.bar(xs, pe_1t1ls, width=wb, color="#2563eb", label=r"$PE_{1T1L}$ (mixed transverse)")
    ax.bar(xs + wb, pe_1ts, width=wb, color="#059669", label=r"$PE_{1T}$ (pure $1T$)")
    ax.set_yscale("log"); ax.set_ylim(2e-6, 5e-4)
    ax.set_xticks(xs); ax.set_xticklabels([lbl for _, lbl in show_keys], fontsize=8.0)
    ax.set_ylabel(r"Late mean modal potential energy $\langle PE_m \rangle$")
    ax.set_title("(b) Mode-Selective Stochastic Escape Competition\n(5% slip: 1T1L dominates; 6% cuts $PE_{1T1L}$ 2.5$\\times$)")
    ax.legend(fontsize=8.0, loc="upper left", ncol=3); ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp018_stochastic_triggering_audit.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Done in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
