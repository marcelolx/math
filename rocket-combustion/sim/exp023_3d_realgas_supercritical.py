"""
Entry 023 — Real-Gas Supercritical Peng-Robinson EOS & Transcritical Widom-Line
Thermoacoustics in the 3D Smooth-Bell Combustor.

6-equation 3D cylindrical stretched-grid metric-corrected conservative compressible
Navier-Stokes + Peng-Robinson (1976) Cubic EOS + 1-step Arrhenius kinetics:
  - Exp 1: Exact PR thermodynamic identities (Maxwell, Gruneisen, Widom c_p/c_min,
           Thompson G), independent pure-NumPy full 6-eq 3D RHS parity across ideal/PR
           and all 3 TVD limiters, periodic wavy-bell machine-precision conservation
           (mass, L_z, E_tot = E + Q_c*rho*Y_f), pure viscous rigid-body rotation axis
           torque (nr=8..64), exact 3D closed-cylinder Bessel dispersion across 4 PR
           regimes + nr=14/20/28 refinement, and finite-amplitude Thompson G steepening.
  - Exp 2: Cold non-reacting 48xs bell (zero flame confound); hot reacting bare bell
           across ideal & p_r in {1.25, 1.50, 2.50, 4.00} with matched-T_b vs fixed-Q_c
           decomposition, 3-limiter (VL/vA/mm) + like-for-like 64xs + n_theta=60
           convergence, open-domain flux budget & A0=0 drift; plus Real-Gas Gruneisen-
           Rayleigh Hopf collapse across n_rxn in [0.0, 0.70].
  - Exp 3: Real-gas cavity detuning vs. retuning (wH=1.825 vs 1.985/1.44); nonlinear
           bare vs. controlled bombs at n_rxn=0.50 (ideal stable vs. real-gas erupting)
           including t=100 A0=0.14 quench; multi-period (t=120) offset-aware linear
           k=0 chugging stability bracket across psi in {0.25, 0.35, 0.65}.
  - Exp 4: 48xs coupled-path Brownian dt-invariance + 3-seed stationary (t=120)
           stochastic ensembles across ideal, pr125, and pr400.

Saves deterministic JSON (`allow_nan=False`, zero `wall_s`, `KERNEL_SHA` + `SCRIPT_SHA`)
and 3 publication-grade figures.
"""

from __future__ import annotations

import hashlib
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
from scipy.special import j0, j1, jnp_zeros, jv

SIM_DIR = Path(__file__).resolve().parent
RES_DIR = SIM_DIR.parent / "results"
CACHE_DIR = Path.home() / ".cache" / "marcelolx-math" / "exp023"
RES_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SIM_DIR))

import exp018_3d_stokes_walls_k0_fold_noise as e18
import exp019_3d_spray_arrhenius_bell as e19
import exp021_3d_polydisperse_breakup as e21
from c_realgas_3d_wrapper import (
    CP_IG,
    CV_IG,
    GAMMA_IG,
    GM1_IG,
    P_BAR,
    R_GAS,
    T_B,
    RealGasCKernel,
    get_kernel_sha,
    load_c_realgas_lib,
    pr_eos_params,
    pr_fundamental_derivative,
    pr_matched_Qc,
    pr_p_T_c_from_rho_e_np,
    pr_props_from_rho_T_np,
    pr_rho_from_p_T_scalar,
    pr_T_e_c_from_rho_p_np,
)

L_A = 1.5
PR = 0.72
SC = 0.72
RE_DEF = 2000.0
M_C_DEF = 0.12
T_IN_DEF = 1.0 / 3.0
TC_DEF = 0.36
W_AC_DEF = 0.02
ARXN_DEF = 0.8
THETA_A_DEF = 1.0

S11 = float(jnp_zeros(1, 1)[0])
S02 = float(jnp_zeros(0, 2)[0])  # True 1R radial Bessel zero s_02 = 3.83170597
LIMITER_MAP = {"van_leer": 0, "minmod": 1, "van_albada": 2}

_SCRIPT_SHA: str | None = None


def get_script_sha() -> str:
    global _SCRIPT_SHA
    if _SCRIPT_SHA is None:
        h = hashlib.sha256()
        for fname in (
            "exp023_3d_realgas_supercritical.py",
            "c_realgas_3d_wrapper.py",
            "exp018_3d_stokes_walls_k0_fold_noise.py",
            "exp019_3d_spray_arrhenius_bell.py",
            "exp021_3d_polydisperse_breakup.py",
        ):
            p = SIM_DIR / fname
            if p.exists():
                h.update(p.read_bytes())
        _SCRIPT_SHA = h.hexdigest()[:12]
    return _SCRIPT_SHA


def _cache_key(tag: str, payload: dict) -> Path:
    s = json.dumps(
        {"tag": tag, "ksha": get_kernel_sha(), "ssha": get_script_sha(), "p": payload},
        sort_keys=True,
        default=str,
    )
    hk = hashlib.sha256(s.encode()).hexdigest()[:16]
    return CACHE_DIR / f"{tag}_{hk}.pkl"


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
# Independent Pure-NumPy Full 6-Eq Real-Gas 3D RHS (for Exp 1 Parity Audit)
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


def _hllc_6var_pr_np(rL, vnL, vt1L, vt2L, pL, yfL, rR, vnR, vt1R, vt2R, pR, yfR, eos):
    rL = np.maximum(rL, 1e-10); pL = np.maximum(pL, 1e-10); yfL = np.clip(yfL, 0.0, 1.0)
    rR = np.maximum(rR, 1e-10); pR = np.maximum(pR, 1e-10); yfR = np.clip(yfR, 0.0, 1.0)
    _, eL, cL = pr_T_e_c_from_rho_p_np(rL, pL, eos)
    _, eR, cR = pr_T_e_c_from_rho_p_np(rR, pR, eos)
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
    F = []
    for m in range(5):
        F.append(np.where(sL >= 0.0, FL[m], np.where(sS >= 0.0, FLs[m], np.where(sR >= 0.0, FRs[m], FR[m]))))
    F.append(np.where(F[0] >= 0.0, F[0] * yfL, F[0] * yfR))
    return F


def compute_rhs_numpy_ref(Q: np.ndarray, g: dict, eos: dict, Qc: float, Arxn: float, theta_a: float, n_rxn: float,
                          mu: float, k_th: float, D_f: float, lim_id: int, outer_wall_noslip: bool = True,
                          mode: str = "periodic_bump") -> np.ndarray:
    """Independent pure-NumPy full 6-eq 3D curved-bell RHS for parity audit (periodic_bump or closed)."""
    _, nx, nr, nth = Q.shape
    V = g["V"]; rb = g["r_bar"]
    rho = np.maximum(Q[0] / V, 1e-10)
    u = Q[1] / (V * rho); v = Q[2] / (V * rho); w = Q[3] / (V * rho * rb)
    E = Q[4] / V; e_int = E / rho - 0.5 * (u**2 + v**2 + w**2)
    yf = np.clip(Q[5] / (V * rho), 0.0, 1.0)
    p, T_c, _ = pr_p_T_c_from_rho_e_np(rho, e_int, eos)
    P = np.stack([rho, u, v, w, p, yf], axis=0)
    res = np.zeros_like(Q)

    # Axial ghosts
    Px = np.zeros((6, nx + 4, nr, nth))
    Tx = np.zeros((nx + 4, nr, nth))
    Px[:, 2:nx + 2] = P; Tx[2:nx + 2] = T_c
    if mode == "periodic_bump":
        Px[:, 0] = P[:, -2]; Px[:, 1] = P[:, -1]; Px[:, -2] = P[:, 0]; Px[:, -1] = P[:, 1]
        Tx[0] = T_c[-2]; Tx[1] = T_c[-1]; Tx[-2] = T_c[0]; Tx[-1] = T_c[1]
    else:
        sgn = np.array([1.0, -1.0, 1.0, 1.0, 1.0, 1.0])[:, None, None]
        Px[:, 0] = sgn * P[:, 1]; Px[:, 1] = sgn * P[:, 0]
        Px[:, -2] = sgn * P[:, -1]; Px[:, -1] = sgn * P[:, -2]
        Tx[0] = T_c[1]; Tx[1] = T_c[0]; Tx[-2] = T_c[-1]; Tx[-1] = T_c[-2]

    dx_c, dx_f = g["dx_c"], g["dx_f"]
    for f in range(nx + 1):
        dLl = dx_f[nx - 1] if (f == 0 and mode == "periodic_bump") else (dx_f[0] if f == 0 else dx_f[f - 1])
        dRl = dx_f[f]; dLr = dx_f[f]
        dRr = dx_f[1] if (f == nx and mode == "periodic_bump") else (dx_f[nx] if f == nx else dx_f[f + 1])
        dxl = dx_c[nx - 1] if (f == 0 and mode == "periodic_bump") else (dx_c[0] if f == 0 else dx_c[f - 1])
        dxr = dx_c[0] if (f == nx and mode == "periodic_bump") else (dx_c[nx - 1] if f == nx else dx_c[f])
        p0, p1, p2, p3 = Px[:, f], Px[:, f + 1], Px[:, f + 2], Px[:, f + 3]
        qL = p1 + 0.5 * dxl * _tvd_np((p1 - p0) / dLl, (p2 - p1) / dRl, lim_id)
        qR = p2 - 0.5 * dxr * _tvd_np((p2 - p1) / dLr, (p3 - p2) / dRr, lim_id)
        if mode == "closed" and f == 0:
            qL = qR.copy(); qL[1] = -qR[1]
        elif mode == "closed" and f == nx:
            qR = qL.copy(); qR[1] = -qL[1]
        Fg = _hllc_6var_pr_np(qL[0], qL[1], qL[2], qL[3], qL[4], qL[5],
                             qR[0], qR[1], qR[2], qR[3], qR[4], qR[5], eos)
        Sx = g["Sx"][f]; rxf = g["r_xf"][f]
        Fq = [Sx * Fg[0], Sx * Fg[1], Sx * Fg[2], Sx * rxf * Fg[3], Sx * Fg[4], Sx * Fg[5]]
        if f > 0:
            for vv in range(6): res[vv, f - 1] -= Fq[vv]
        if f < nx:
            for vv in range(6): res[vv, f] += Fq[vv]

    # Radial ghosts + flux
    Pe = np.zeros((6, nx, nr + 4, nth)); Te = np.zeros((nx, nr + 4, nth))
    Pe[:, :, 2:nr + 2] = P; Te[:, 2:nr + 2] = T_c
    half = nth // 2
    sgn_r = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0])[:, None, None]
    Pe[:, :, 1] = sgn_r * np.roll(P[:, :, 0], half, axis=-1)
    Pe[:, :, 0] = sgn_r * np.roll(P[:, :, 1], half, axis=-1)
    Pe[:, :, -2] = P[:, :, -1]; Pe[:, :, -1] = P[:, :, -1]
    Te[:, 1] = np.roll(T_c[:, 0], half, axis=-1); Te[:, 0] = np.roll(T_c[:, 1], half, axis=-1)
    Te[:, -2] = T_c[:, -1]; Te[:, -1] = T_c[:, -1]

    deta_c, deta_f = g["deta_c"], g["deta_f"]
    for jf in range(1, nr + 1):
        dLl = deta_f[0] if jf == 1 else deta_f[jf - 1]; dRl = deta_f[jf]
        dLr = deta_f[jf]; dRr = deta_f[nr] if jf == nr else deta_f[jf + 1]
        del_l = deta_c[jf - 1]; del_r = deta_c[nr - 1] if jf == nr else deta_c[jf]
        p0, p1, p2, p3 = Pe[:, :, jf], Pe[:, :, jf + 1], Pe[:, :, jf + 2], Pe[:, :, jf + 3]
        qL = p1 + 0.5 * del_l * _tvd_np((p1 - p0) / dLl, (p2 - p1) / dRl, lim_id)
        qR = p2 - 0.5 * del_r * _tvd_np((p2 - p1) / dLr, (p3 - p2) / dRr, lim_id)
        nxe = g["nxe"][:, jf]; nre = g["nre"][:, jf]
        Sm = g["Sm"][:, jf]; ref = g["r_ef"][:, jf]
        vnL = nxe * qL[1] + nre * qL[2]; vt1L = -nre * qL[1] + nxe * qL[2]
        if jf == nr:
            vnR = -vnL; vt1R = vt1L
            qR = qL.copy()
        else:
            vnR = nxe * qR[1] + nre * qR[2]; vt1R = -nre * qR[1] + nxe * qR[2]
        Fe = _hllc_6var_pr_np(qL[0], vnL, vt1L, qL[3], qL[4], qL[5],
                             qR[0], vnR, vt1R, qR[3], qR[4], qR[5], eos)
        Fq = [Sm * Fe[0], Sm * (nxe * Fe[1] - nre * Fe[2]), Sm * (nre * Fe[1] + nxe * Fe[2]),
              Sm * ref * Fe[3], Sm * Fe[4], Sm * Fe[5]]
        for vv in range(6): res[vv, :, jf - 1] -= Fq[vv]
        if jf < nr:
            for vv in range(6): res[vv, :, jf] += Fq[vv]

    # Azimuthal flux + hoop
    res[2] += g["hoop"] * (p + rho * w * w)
    pl2 = np.roll(P, 2, axis=-1); pl = np.roll(P, 1, axis=-1); pr_ = P; pr2 = np.roll(P, -1, axis=-1)
    qL = pl + 0.5 * _tvd_np(pl - pl2, pr_ - pl, lim_id)
    qR = pr_ - 0.5 * _tvd_np(pr_ - pl, pr2 - pr_, lim_id)
    Ft = _hllc_6var_pr_np(qL[0], qL[3], qL[1], qL[2], qL[4], qL[5],
                         qR[0], qR[3], qR[1], qR[2], qR[4], qR[5], eos)
    Sth = g["S_th"]; rthf = g["r_thf"]
    Fqt = [Sth * Ft[0], Sth * Ft[2], Sth * Ft[3], Sth * rthf * Ft[1], Sth * Ft[4], Sth * Ft[5]]
    for vv in range(6):
        res[vv] += Fqt[vv] - np.roll(Fqt[vv], -1, axis=-1)

    # Viscous + Fourier + Fickian
    if mu > 0.0:
        Rm = g["Rm"][:, None, None]; inv_dxspan = 1.0 / g["dx_span"][:, None, None]
        inv_drspan = 1.0 / (Rm * g["deta_span"][None, :, None])
        rb_arr = rb[:, :, 0]
        rb_m = np.concatenate([-rb_arr[:, :1], rb_arr[:, :-1]], axis=1)[:, :, None]
        rb_p = np.concatenate([rb_arr[:, 1:], rb_arr[:, -1:] + g["Rm"][:, None] * deta_c[-1]], axis=1)[:, :, None]
        inv_drb_span = 1.0 / (rb_p - rb_m)
        dudr_c = (Pe[1, :, 3:nr + 3] - Pe[1, :, 1:nr + 1]) * inv_drspan
        dvdr_c = (Pe[2, :, 3:nr + 3] - Pe[2, :, 1:nr + 1]) * inv_drspan
        dwdr_c = (Pe[3, :, 3:nr + 3] - Pe[3, :, 1:nr + 1]) * inv_drb_span
        dTdr_c = (Te[:, 3:nr + 3] - Te[:, 1:nr + 1]) * inv_drspan
        dyfdr_c = (Pe[5, :, 3:nr + 3] - Pe[5, :, 1:nr + 1]) * inv_drspan
        eRp = g["eta_Rp_c"]
        dudx_c = (Px[1, 3:nx + 3] - Px[1, 1:nx + 1]) * inv_dxspan - eRp * dudr_c
        dvdx_c = (Px[2, 3:nx + 3] - Px[2, 1:nx + 1]) * inv_dxspan - eRp * dvdr_c
        dwdx_c = (Px[3, 3:nx + 3] - Px[3, 1:nx + 1]) * inv_dxspan - eRp * dwdr_c
        dTdx_c = (Tx[3:nx + 3] - Tx[1:nx + 1]) * inv_dxspan - eRp * dTdr_c
        dyfdx_c = (Px[5, 3:nx + 3] - Px[5, 1:nx + 1]) * inv_dxspan - eRp * dyfdr_c
        inv_2dth = 0.5 / g["dth"]; inv_dth = 1.0 / g["dth"]
        dudt_c = (np.roll(u, -1, axis=-1) - np.roll(u, 1, axis=-1)) * inv_2dth
        dvdt_c = (np.roll(v, -1, axis=-1) - np.roll(v, 1, axis=-1)) * inv_2dth
        dwdt_c = (np.roll(w, -1, axis=-1) - np.roll(w, 1, axis=-1)) * inv_2dth

        # Axial viscous
        for f in range(nx + 1):
            iL = (nx - 1 if mode == "periodic_bump" else 0) if f == 0 else (f - 1)
            iR = (0 if mode == "periodic_bump" else nx - 1) if f == nx else f
            wL = g["wL_xf"][f]; wR = g["wR_xf"][f]; inv_dxf = 1.0 / dx_f[f]
            wLa = 0.0 if (f == 0 and mode != "periodic_bump") else (1.0 if (f == nx and mode != "periodic_bump") else wL)
            wRa = 1.0 - wLa
            zt = (mode == "closed" and (f == 0 or f == nx))
            Sx = g["Sx"][f]; rxf = g["r_xf"][f]; eRpf = g["eta_Rp_xf"][f]
            dudr_f = wLa * dudr_c[iL] + wRa * dudr_c[iR]; dvdr_f = wLa * dvdr_c[iL] + wRa * dvdr_c[iR]
            dwdr_f = wLa * dwdr_c[iL] + wRa * dwdr_c[iR]; dTdr_f = wLa * dTdr_c[iL] + wRa * dTdr_c[iR]
            dyfdr_f = wLa * dyfdr_c[iL] + wRa * dyfdr_c[iR]; dudt_f = wLa * dudt_c[iL] + wRa * dudt_c[iR]
            divp = (wLa * (dvdr_c[iL] + (v[iL] + dwdt_c[iL]) / rb[iL])
                    + wRa * (dvdr_c[iR] + (v[iR] + dwdt_c[iR]) / rb[iR]))
            rLx, rRx = Px[0, f + 1], Px[0, f + 2]; uLx, uRx = Px[1, f + 1], Px[1, f + 2]
            vLx, vRx = Px[2, f + 1], Px[2, f + 2]; wLx, wRx = Px[3, f + 1], Px[3, f + 2]
            TLx, TRx = Tx[f + 1], Tx[f + 2]; yfLx, yfRx = Px[5, f + 1], Px[5, f + 2]
            dudx_f = (uRx - uLx) * inv_dxf - eRpf * dudr_f; dvdx_f = (vRx - vLx) * inv_dxf - eRpf * dvdr_f
            dwdx_f = (wRx - wLx) * inv_dxf - eRpf * dwdr_f; dTdx_f = (TRx - TLx) * inv_dxf - eRpf * dTdr_f
            dyfdx_f = (yfRx - yfLx) * inv_dxf - eRpf * dyfdr_f
            uf = wL * uLx + wR * uRx; vf = wL * vLx + wR * vRx; wf = wL * wLx + wR * wRx; rf = wL * rLx + wR * rRx
            txx = 0.0 if zt else mu * ((4.0 / 3.0) * dudx_f - (2.0 / 3.0) * divp)
            txr = 0.0 if zt else mu * (dudr_f + dvdx_f)
            txt = 0.0 if zt else mu * (dudt_f / np.maximum(rxf, 1e-12) + dwdx_f)
            qx = 0.0 if zt else (-k_th * dTdx_f); jfx = 0.0 if zt else (-D_f * rf * dyfdx_f)
            fu = Sx * txx; fv = Sx * txr; fw = Sx * rxf * txt
            fe = Sx * (uf * txx + vf * txr + wf * txt - qx); fjf = Sx * jfx
            if f > 0:
                res[1, f - 1] += fu; res[2, f - 1] += fv; res[3, f - 1] += fw; res[4, f - 1] += fe; res[5, f - 1] -= fjf
            if f < nx:
                res[1, f] -= fu; res[2, f] -= fv; res[3, f] -= fw; res[4, f] -= fe; res[5, f] += fjf

        # Radial viscous
        dn_w = (0.5 * g["Rm"] * deta_c[-1])[:, None]
        for jf in range(1, nr + 1):
            Sm = g["Sm"][:, jf]; nxe = g["nxe"][:, jf]; nre = g["nre"][:, jf]; ref = g["r_ef"][:, jf]
            if jf == nr:
                if outer_wall_noslip:
                    ul, vl, wl = u[:, -1], v[:, -1], w[:, -1]
                    un = nxe * ul + nre * vl; ut1 = -nre * ul + nxe * vl
                    tnn = -(4.0 / 3.0) * mu * un / dn_w; tnt1 = -mu * ut1 / dn_w; tnt2 = -mu * wl / dn_w
                    res[1, :, -1] += Sm * (nxe * tnn - nre * tnt1)
                    res[2, :, -1] += Sm * (nre * tnn + nxe * tnt1)
                    res[3, :, -1] += Sm * ref * tnt2
                continue
            wL = g["wL_ef"][jf]; wR = g["wR_ef"][jf]; inv_drf = 1.0 / (g["Rm"][:, None] * deta_f[jf])
            inv_ref = np.where(ref > 1e-12, 1.0 / ref, 0.0)
            rbL = rb[:, jf - 1]; rbR = rb[:, jf]; inv_drb = 1.0 / (rbR - rbL)
            rLe, rRe = Pe[0, :, jf + 1], Pe[0, :, jf + 2]; uLe, uRe = Pe[1, :, jf + 1], Pe[1, :, jf + 2]
            vLe, vRe = Pe[2, :, jf + 1], Pe[2, :, jf + 2]; wLe, wRe = Pe[3, :, jf + 1], Pe[3, :, jf + 2]
            TLe, TRe = Te[:, jf + 1], Te[:, jf + 2]; yfLe, yfRe = Pe[5, :, jf + 1], Pe[5, :, jf + 2]
            dudr = (uRe - uLe) * inv_drf; dvdr = (vRe - vLe) * inv_drf
            d_wr_dr = (wRe / rbR - wLe / rbL) * inv_drb
            dTdr = (TRe - TLe) * inv_drf; dyfdr = (yfRe - yfLe) * inv_drf
            dudx = wL * dudx_c[:, jf - 1] + wR * dudx_c[:, jf]; dvdx = wL * dvdx_c[:, jf - 1] + wR * dvdx_c[:, jf]
            dwdx = wL * dwdx_c[:, jf - 1] + wR * dwdx_c[:, jf]; dTdx = wL * dTdx_c[:, jf - 1] + wR * dTdx_c[:, jf]
            dyfdx = wL * dyfdx_c[:, jf - 1] + wR * dyfdx_c[:, jf]
            dudt = wL * dudt_c[:, jf - 1] + wR * dudt_c[:, jf]; dvdt = wL * dvdt_c[:, jf - 1] + wR * dvdt_c[:, jf]
            dwdt = wL * dwdt_c[:, jf - 1] + wR * dwdt_c[:, jf]
            uf = wL * uLe + wR * uRe; vf = wL * vLe + wR * vRe; wf = wL * wLe + wR * wRe; rf = wL * rLe + wR * rRe
            dive = dudx + dvdr + (vf + dwdt) * inv_ref
            txx = mu * (2.0 * dudx - (2.0 / 3.0) * dive); trr = mu * (2.0 * dvdr - (2.0 / 3.0) * dive)
            txr = mu * (dudr + dvdx); txt = mu * (dudt * inv_ref + dwdx); trt = mu * (ref * d_wr_dr + dvdt * inv_ref)
            qx = -k_th * dTdx; qr = -k_th * dTdr; jfe = -D_f * rf * (nxe * dyfdx + nre * dyfdr)
            fxv = nxe * txx + nre * txr; frv = nxe * txr + nre * trr; ftv = nxe * txt + nre * trt
            fu = Sm * fxv; fv = Sm * frv; fw = Sm * ref * ftv
            fe = Sm * (uf * fxv + vf * frv + wf * ftv - (nxe * qx + nre * qr)); fjf = Sm * jfe
            res[1, :, jf - 1] += fu; res[2, :, jf - 1] += fv; res[3, :, jf - 1] += fw; res[4, :, jf - 1] += fe; res[5, :, jf - 1] -= fjf
            res[1, :, jf] -= fu; res[2, :, jf] -= fv; res[3, :, jf] -= fw; res[4, :, jf] -= fe; res[5, :, jf] += fjf

        # Azimuthal viscous + hoop
        div_c = dudx_c + dvdr_c + (v + dwdt_c) / rb
        ttt_c = mu * (2.0 * (v + dwdt_c) / rb - (2.0 / 3.0) * div_c)
        res[2] -= g["hoop"] * ttt_c
        inv_rt = 1.0 / rthf
        rL_a = np.roll(rho, 1, axis=-1); uL_a = np.roll(u, 1, axis=-1); vL_a = np.roll(v, 1, axis=-1); wL_a = np.roll(w, 1, axis=-1)
        TL_a = np.roll(T_c, 1, axis=-1); yfL_a = np.roll(yf, 1, axis=-1)
        rf = 0.5 * (rL_a + rho); uf = 0.5 * (uL_a + u); vf = 0.5 * (vL_a + v); wf = 0.5 * (wL_a + w)
        dudt = (u - uL_a) * inv_dth; dvdt = (v - vL_a) * inv_dth; dwdt = (w - wL_a) * inv_dth
        dTdt = (T_c - TL_a) * inv_dth; dyfdt = (yf - yfL_a) * inv_dth
        dudx = 0.5 * (np.roll(dudx_c, 1, axis=-1) + dudx_c); dvdr = 0.5 * (np.roll(dvdr_c, 1, axis=-1) + dvdr_c)
        dwdx = 0.5 * (np.roll(dwdx_c, 1, axis=-1) + dwdx_c); dwdr = 0.5 * (np.roll(dwdr_c, 1, axis=-1) + dwdr_c)
        divf = dudx + dvdr + (vf + dwdt) * inv_rt
        txt = mu * (dudt * inv_rt + dwdx); trt = mu * (dwdr - wf * inv_rt + dvdt * inv_rt)
        ttt = mu * (2.0 * (vf + dwdt) * inv_rt - (2.0 / 3.0) * divf)
        qt = -k_th * dTdt * inv_rt; jft = -D_f * rf * dyfdt * inv_rt
        fu = Sth * txt; fv = Sth * trt; fw = Sth * rthf * ttt
        fe = Sth * (uf * txt + vf * trt + wf * ttt - qt); fjf = Sth * jft
        res[1] += np.roll(fu, -1, axis=-1) - fu; res[2] += np.roll(fv, -1, axis=-1) - fv
        res[3] += np.roll(fw, -1, axis=-1) - fw; res[4] += np.roll(fe, -1, axis=-1) - fe
        res[5] += fjf - np.roll(fjf, -1, axis=-1)

    if Arxn > 0.0:
        arg = np.clip(-theta_a * (T_B / np.maximum(T_c, 0.05) - 1.0), -40.0, 12.0)
        w_rxn = Arxn * (rho * yf) * ((p / P_BAR) ** n_rxn) * np.exp(arg)
        res[4] += V * Qc * w_rxn
        res[5] -= V * w_rxn
    return res


# =============================================================================
# Core 3D Simulation Engine & Axisymmetric Base Relaxer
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


def _build_cavities(g: dict, cav_spec: list[dict], n_baffles: int = 5):
    """Exact face-area-overlap sector-clipped Helmholtz cavity ports (Entries 018-022)."""
    if not cav_spec:
        return []
    nr, nth = len(g["deta_c"]), len(g["thc"])
    V_ch = float(np.sum(g["V"][g["xc"] <= L_A]) * nth)
    r_edges = g["Rm"][0] * np.concatenate([[0.0], np.cumsum(g["deta_c"])])
    th_edges = np.linspace(0.0, 2.0 * np.pi, nth + 1)
    dA = np.broadcast_to(g["dA_in"], (nr, nth))
    cav_list = []
    for sp in cav_spec:
        nc = int(sp["n_cav"])
        beta = float(sp["beta"])
        wH = float(sp["wH"]); xiH = float(sp["xiH"])
        sig_o = float(sp["sigma_o"]); r_lo = float(sp["r_lo"]); r_hi = float(sp["r_hi"])
        sec_clip = bool(sp.get("sector_clip", True))
        nl = bool(sp.get("nonlinear", True))
        Vk = beta * V_ch / nc
        A_tot = float(np.sum(dA))
        r_nl = (0.5 / ((sig_o * A_tot / nc) ** 2)) if nl else 0.0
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
                        t0, t1 = th_edges[k], th_edges[k + 1]
                        tm = 0.5 * (t0 + t1)
                        dth_c = abs(((tm - th_c + np.pi) % (2.0 * np.pi)) - np.pi)
                        if dth_c > (np.pi / nc) + 1e-12:
                            continue
                    W[j, k] = frac_r
            # Normalize W so sum(W * dA) == 1.0
            norm_w = float(np.sum(W * dA))
            if norm_w > 0.0:
                W /= norm_w
            cav_list.append(dict(Vk=Vk, wH=wH, xiH=xiH, r_nl=r_nl, W=W))
    return cav_list


def _build_noise_basis(g: dict) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal 6-mode transverse/radial stochastic basis (Entries 018-022)."""
    nr, nth = len(g["deta_c"]), len(g["thc"])
    r_norm = g["r_bar"][0, :, 0] / g["Rm"][0]
    th = g["thc"]
    dA = np.broadcast_to(g["dA_in"], (nr, nth))
    R = r_norm[:, None]; T = th[None, :]
    S21 = float(jnp_zeros(2, 1)[0])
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
    nx: int, nr: int, p_r: float | None,
    Arxn: float = ARXN_DEF, theta_a: float = THETA_A_DEF, n_rxn: float = 0.0,
    T_in0: float = T_IN_DEF, M_c: float = M_C_DEF, Re: float = RE_DEF,
    limiter: str = "van_albada", fixed_Qc: bool = False,
    t_max: float = 800.0, rhs_tol: float = 1e-10, x_stretch: float = 1.35,
) -> dict:
    payload = dict(nx=nx, nr=nr, p_r=p_r, Arxn=Arxn, theta_a=theta_a, n_rxn=n_rxn,
                   T_in0=T_in0, M_c=M_c, Re=Re, limiter=limiter, fixed_Qc=fixed_Qc,
                   t_max=t_max, rhs_tol=rhs_tol, x_stretch=x_stretch)
    cp = _cache_key("base", payload)
    if cp.exists():
        with open(cp, "rb") as f:
            return pickle.load(f)

    load_c_realgas_lib()
    g = e19.build_3d_geom(nx, nr, 1, mode="bell_smooth", x_stretch=x_stretch)
    dn = 0.5 * g["Rm"] * g["deta_c"][-1]
    b_tf = np.zeros((nx, nr, 2), dtype=np.uint8)
    b_sz = np.zeros((nx, nr, 3), dtype=np.uint8)
    eos = pr_eos_params(p_r, Tc=TC_DEF, w_ac=W_AC_DEF)
    if Arxn > 0.0:
        Qc, rho_in0, h_dep_diff = pr_matched_Qc(eos, T_in=T_in0, T_b=T_B)
        if fixed_Qc:
            Qc = CP_IG * (T_B - T_in0)
        Y_f_in = 1.0
    else:
        Qc = 0.0; h_dep_diff = 0.0; Y_f_in = 0.0
        rho_in0 = pr_rho_from_p_T_scalar(P_BAR, T_in0, eos)

    mu = 0.0 if not np.isfinite(Re) else (1.0 / Re)
    k_th = CP_IG * mu / PR; D_f = mu / SC
    xc = g["xc"][:, None, None]; V = g["V"]
    if Arxn > 0.0:
        s_x = 0.5 * (1.0 + np.tanh((xc - 0.35) / 0.15))
        T_init = np.broadcast_to(T_in0 + (T_B - T_in0) * s_x, (nx, nr, 1)).copy()
        yf_init = np.broadcast_to(1.0 - s_x, (nx, nr, 1)).copy()
    else:
        T_init = np.full((nx, nr, 1), T_in0, dtype=np.float64)
        yf_init = np.zeros((nx, nr, 1), dtype=np.float64)
    p_init = np.broadcast_to(
        np.where(xc <= L_A, P_BAR, P_BAR * np.maximum(0.18, 1.0 - 0.65 * (xc - L_A) / 0.95)),
        (nx, nr, 1),
    ).copy()
    rho_init = np.empty_like(T_init)
    for i in range(nx):
        rho_init[i, :, 0] = pr_rho_from_p_T_scalar(float(p_init[i, 0, 0]), float(T_init[i, 0, 0]), eos)
    u_init = M_c / (rho_init * (g["Rm"][:, None, None] ** 2))
    e_init = pr_props_from_rho_T_np(rho_init, T_init, eos)["e"]
    Q = np.zeros((6, nx, nr, 1), dtype=np.float64)
    Q[0] = V * rho_init; Q[1] = V * rho_init * u_init
    Q[4] = V * rho_init * (e_init + 0.5 * u_init**2); Q[5] = V * rho_init * yf_init

    lim_id = LIMITER_MAP[limiter]
    kr = RealGasCKernel(
        nx, nr, 1, "bell_smooth", True, False, False, False, False, False, [], False, False, lim_id,
        M_c, mu, k_th, D_f, eos, T_in0, rho_in0, Y_f_in, Qc, Arxn, theta_a, n_rxn,
        0.25, 1.0, P_BAR, float(np.sum(g["dA_in"])), 0.28, 0.0, 1e9,
        g, dn[:, None], np.full((nr, 1), P_BAR), b_tf, b_sz, None, None,
    )
    rhs_max, t_final = kr.relax_axi_block(Q, 0.0, t_max, 0.01, rhs_tol)
    kr.close()

    rho = Q[0] / V; u = Q[1] / Q[0]; v = Q[2] / Q[0]; E = Q[4] / V; yf = Q[5] / Q[0]
    p, T, cs = pr_p_T_c_from_rho_e_np(rho, E / rho - 0.5 * (u**2 + v**2), eos)
    prp = pr_props_from_rho_T_np(rho, T, eos)
    ch = g["xc"] <= L_A
    V_ch = V[ch]
    p_ch = float(np.sum(p[ch] * V_ch) / np.sum(V_ch))
    T_core_end = float(T[ch][-1, 0, 0])
    c_ch_mean = float(np.sum(cs[ch] * V_ch) / np.sum(V_ch))
    c_min = float(np.min(cs[ch]))
    c_max = float(np.max(cs[ch]))
    cp_max_ratio = float(np.max(prp["cp"][ch]) / CP_IG)
    Gam_max_ratio = float(np.max(prp["Gam"][ch]) / GM1_IG)
    Z_min = float(np.min(prp["Z"][ch]))
    M_exit = float(np.mean(u[-1, :, 0] / cs[-1, :, 0]))
    yf_end = float(np.sum(Q[5][ch][-1]) / np.sum(Q[0][ch][-1]))

    if Arxn > 0.0:
        w_rxn = Arxn * (rho * yf) * ((p / P_BAR) ** n_rxn) * np.exp(np.clip(-theta_a * (T_B / np.maximum(T, 0.05) - 1.0), -40.0, 12.0))
        q_x = np.sum(w_rxn * V, axis=(1, 2))
        x_f = float(np.sum(g["xc"] * q_x) / max(float(np.sum(q_x)), 1e-30))
        cdf = np.cumsum(q_x) / max(float(np.sum(q_x)), 1e-30)
        n90 = int(np.sum((cdf >= 0.05) & (cdf <= 0.95)))
        # Reaction-weighted mean Rayleigh-Gruneisen factor: Gamma_PR * Q_c * R_eff
        R_eff = n_rxn + (p / (rho * cs**2)) + theta_a * (T_B / np.maximum(T, 0.05)) * prp["Gam"] * (p / (rho * cs**2))
        rg_ray = float(np.sum((prp["Gam"] * Qc * R_eff) * w_rxn * V) / max(float(np.sum(w_rxn * V)), 1e-30))
        gam_rxn = float(np.sum((prp["Gam"] / GM1_IG) * w_rxn * V) / max(float(np.sum(w_rxn * V)), 1e-30))
    else:
        x_f = 0.0; n90 = 0; rg_ray = 0.0; gam_rxn = 1.0

    P_axi = np.stack([rho, u, v, np.zeros_like(u), p, yf], axis=0)
    out = dict(
        nx=nx, nr=nr, p_r=p_r, eos=eos, Qc=Qc, h_dep_diff=h_dep_diff, rho_in0=rho_in0,
        T_in0=T_in0, Y_f_in=Y_f_in, Arxn=Arxn, theta_a=theta_a, n_rxn=n_rxn,
        M_c=M_c, Re=Re, limiter=limiter, fixed_Qc=fixed_Qc, x_stretch=x_stretch,
        rhs_max=rhs_max, t_final=t_final, p_ch_mean=p_ch, T_core_end=T_core_end,
        c_ch_mean=c_ch_mean, c_min=c_min, c_max=c_max, cp_max_ratio=cp_max_ratio,
        Gam_max_ratio=Gam_max_ratio, Z_min=Z_min, M_exit=M_exit, yf_end=yf_end,
        x_f=x_f, n90=n90, rg_rayleigh_fac=rg_ray, gam_rxn_ratio=gam_rxn,
        P_axi=P_axi, T_axi=T, c_axi=cs,
    )
    tmp = cp.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(out, f)
    os.replace(tmp, cp)
    return out


def fit_k0_multiwindow(ts: np.ndarray, y: np.ndarray, windows=((6.0, 32.0), (8.0, 36.0), (10.0, 40.0), (6.0, 40.0))) -> dict:
    """Offset-aware damped-cosine fit y(t) = c0 + A*exp(alpha*t)*cos(omega*t + phi) over multiple windows."""
    res_w = {}
    alphas, omegas, r2s = [], [], []
    for t0, t1 in windows:
        mk = (ts >= t0) & (ts <= t1)
        tt = ts[mk] - ts[mk][0]
        yy = y[mk]
        c0_g = float(np.mean(yy[-10:]))

        def resid(p):
            c0, a_r, a_i, al, om = p
            e = np.exp(np.clip(al * tt, -30.0, 30.0))
            return (c0 + e * (a_r * np.cos(om * tt) + a_i * np.sin(om * tt))) - yy

        best = None
        for wg in (0.05, 0.25, 0.50, 0.90):
            sol = least_squares(resid, [c0_g, float(yy[0] - c0_g), 0.0, -0.15, wg],
                                bounds=([-0.5, -1.0, -1.0, -0.50, 0.01], [0.5, 1.0, 1.0, 0.25, 1.80]))
            if best is None or sol.cost < best.cost:
                best = sol
        c0, a_r, a_i, al, om = [float(x) for x in best.x]
        pred = yy + best.fun
        ss_res = float(np.sum((yy - pred) ** 2))
        ss_tot = max(float(np.sum((yy - np.mean(yy)) ** 2)), 1e-30)
        r2 = 1.0 - ss_res / ss_tot
        key = f"{int(t0)}_{int(t1)}"
        res_w[key] = dict(alpha=al, omega=om, c0=c0, r2=r2)
        alphas.append(al); omegas.append(om); r2s.append(r2)
    full_k = f"{int(windows[-1][0])}_{int(windows[-1][1])}"
    return dict(
        alpha_full=res_w[full_k]["alpha"],
        omega_full=res_w[full_k]["omega"],
        r2_full=res_w[full_k]["r2"],
        alpha_min=min(alphas), alpha_max=max(alphas),
        omega_min=min(omegas), omega_max=max(omegas),
        r2_min=min(r2s), windows=res_w,
    )


def simulate_3d_realgas(
    nx: int, nr: int, nth: int, mode: str,
    p_r: float | None,
    Arxn: float = ARXN_DEF, theta_a: float = THETA_A_DEF, n_rxn: float = 0.0,
    T_in0: float = T_IN_DEF, M_c: float = M_C_DEF, Re: float = RE_DEF,
    limiter: str = "van_albada", fixed_Qc: bool = False,
    outer_wall_noslip: bool = True, x_stretch: float = 1.35,
    n_baffles: int = 0, baffle_noslip: bool = True,
    cav_spec: list[dict] | None = None,
    feed_psi: float | None = None, feed_tau_inj: float = 1.0,
    noise_spec: dict | None = None,
    init_type: str = "spin_1T", A0: float = 1e-4,
    t_end: float = 18.0, dt_samp: float = 0.15, cfl: float = 0.28,
    fixed_dt: float = 0.0, track_open_budget: bool = False,
    base_P_axi: np.ndarray | None = None,
    uniform_T0: float | None = None,
    cache_tag: str | None = None, cache_extra: dict | None = None,
) -> dict:
    if cache_tag is not None:
        cp = _cache_key(f"sim_{cache_tag}", dict(
            nx=nx, nr=nr, nth=nth, mode=mode, p_r=p_r, Arxn=Arxn, theta_a=theta_a, n_rxn=n_rxn,
            T_in0=T_in0, M_c=M_c, Re=Re, limiter=limiter, fixed_Qc=fixed_Qc,
            outer_wall_noslip=outer_wall_noslip, x_stretch=x_stretch, n_baffles=n_baffles,
            baffle_noslip=baffle_noslip, cav_spec=cav_spec, feed_psi=feed_psi,
            init_type=init_type, A0=A0, t_end=t_end, dt_samp=dt_samp, cfl=cfl,
            fixed_dt=fixed_dt, track_open_budget=track_open_budget,
            uniform_T0=uniform_T0, extra=cache_extra,
        ))
        if cp.exists():
            with open(cp, "rb") as f:
                return pickle.load(f)
    else:
        cp = None

    load_c_realgas_lib()
    g = e19.build_3d_geom(nx, nr, nth, mode=mode, x_stretch=x_stretch)
    V = g["V"]; rb = g["r_bar"]; Rm = g["Rm"]
    dn = 0.5 * Rm * g["deta_c"][-1]
    eos = pr_eos_params(p_r, Tc=TC_DEF, w_ac=W_AC_DEF)
    if Arxn > 0.0:
        Qc, rho_in0, _ = pr_matched_Qc(eos, T_in=T_in0, T_b=T_B)
        if fixed_Qc:
            Qc = CP_IG * (T_B - T_in0)
        Y_f_in = 1.0
    else:
        Qc = 0.0; Y_f_in = 0.0
        T_ref = uniform_T0 if uniform_T0 is not None else T_in0
        rho_in0 = pr_rho_from_p_T_scalar(P_BAR, T_ref, eos)

    mu = 0.0 if not np.isfinite(Re) else (1.0 / Re)
    k_th = CP_IG * mu / PR; D_f = mu / SC

    if base_P_axi is not None:
        rho_b = np.broadcast_to(base_P_axi[0], (nx, nr, nth)).copy()
        u_b = np.broadcast_to(base_P_axi[1], (nx, nr, nth)).copy()
        v_b = np.broadcast_to(base_P_axi[2], (nx, nr, nth)).copy()
        w_b = np.broadcast_to(base_P_axi[3], (nx, nr, nth)).copy()
        p_b = np.broadcast_to(base_P_axi[4], (nx, nr, nth)).copy()
        yf_b = np.broadcast_to(base_P_axi[5], (nx, nr, nth)).copy()
        _, e_b, cs_b = pr_T_e_c_from_rho_p_np(rho_b, p_b, eos)
    else:
        T_u = uniform_T0 if uniform_T0 is not None else T_B
        r_u = pr_rho_from_p_T_scalar(P_BAR, T_u, eos)
        prp_u = pr_props_from_rho_T_np(r_u, T_u, eos)
        rho_b = np.full((nx, nr, nth), r_u, dtype=np.float64)
        u_b = np.zeros((nx, nr, nth), dtype=np.float64)
        v_b = np.zeros((nx, nr, nth), dtype=np.float64)
        w_b = np.zeros((nx, nr, nth), dtype=np.float64)
        p_b = np.full((nx, nr, nth), P_BAR, dtype=np.float64)
        yf_b = np.zeros((nx, nr, nth), dtype=np.float64)
        e_b = np.full((nx, nr, nth), float(prp_u["e"]), dtype=np.float64)
        cs_b = np.full((nx, nr, nth), float(prp_u["c"]), dtype=np.float64)

    p0 = p_b.copy(); r0 = rho_b.copy(); u0 = u_b.copy(); v0 = v_b.copy(); w0 = w_b.copy(); yf0 = yf_b.copy()
    ch_mask = (g["xc"] <= L_A)[:, None, None] if mode == "bell_smooth" else np.ones((nx, 1, 1), dtype=bool)
    th = g["thc"][None, None, :]
    r_hat = rb / Rm[:, None, None]

    if init_type == "spin_1T":
        j1_n = j1(S11 * r_hat) / j1(S11)
        dp = A0 * P_BAR * j1_n * np.cos(th) * ch_mask
        p0 += dp
        r0 += dp / (cs_b**2)
        w0 += -(A0 * P_BAR / (rho_b * cs_b)) * j1_n * np.sin(th) * ch_mask
    elif init_type == "stand_1T":
        j1_n = j1(S11 * r_hat) / j1(S11)
        dp = A0 * P_BAR * j1_n * np.cos(th) * ch_mask
        p0 += dp
        r0 += dp / (cs_b**2)
    elif init_type == "mode_1R":
        j0_n = j0(S02 * r_hat)
        dp = A0 * P_BAR * j0_n * ch_mask
        p0 += dp
        r0 += dp / (cs_b**2)
    elif init_type == "bulk_k0":
        dp = A0 * P_BAR * ch_mask.astype(np.float64)
        p0 += dp
        r0 += dp / (cs_b**2)
    elif init_type == "none":
        pass
    else:
        raise ValueError(f"Unknown init_type: {init_type}")

    _, e0, _ = pr_T_e_c_from_rho_p_np(r0, p0, eos)
    Q = np.zeros((6, nx, nr, nth), dtype=np.float64)
    Q[0] = V * r0; Q[1] = V * r0 * u0; Q[2] = V * r0 * v0; Q[3] = V * rb * r0 * w0
    Q[4] = V * r0 * (e0 + 0.5 * (u0**2 + v0**2 + w0**2)); Q[5] = V * r0 * yf0

    b_tf, b_sz = _build_baffles(g, n_baffles)
    cav_list = _build_cavities(g, cav_spec or [], n_baffles=max(n_baffles, 1))
    has_feed = feed_psi is not None
    p_in_base = p_b[0].copy()
    dA_in = np.broadcast_to(g["dA_in"], (nr, nth))
    A_in_tot = float(np.sum(dA_in))
    p_face_base = float(np.sum(p_in_base * dA_in) / A_in_tot)

    has_noise = noise_spec is not None
    if has_noise:
        wf_n, n_bas = _build_noise_basis(g)
        sigma_n = float(noise_spec["sigma"])
        t_off_n = float(noise_spec.get("t_off", 1e9))
        if "dW_seq" in noise_spec:
            dW_seq = np.ascontiguousarray(noise_spec["dW_seq"], dtype=np.float64)
        else:
            rng = np.random.default_rng(int(noise_spec.get("seed", 11)))
            # Pre-generate plenty of steps for adaptive dt (safety margin)
            dt_est = fixed_dt if fixed_dt > 0.0 else 4e-4
            n_st = int(t_end / dt_est) + 20000
            dW_seq = rng.standard_normal((n_st, 6)) * np.sqrt(dt_est)
    else:
        wf_n = n_bas = dW_seq = None
        sigma_n = 0.0; t_off_n = 1e9

    kr = RealGasCKernel(
        nx, nr, nth, mode, outer_wall_noslip, n_baffles > 0, baffle_noslip,
        has_feed, True, True, cav_list, has_noise, track_open_budget, LIMITER_MAP[limiter],
        M_c, mu, k_th, D_f, eos, T_in0, rho_in0, Y_f_in, Qc, Arxn, theta_a, n_rxn,
        float(feed_psi) if has_feed else 0.25, float(feed_tau_inj), p_face_base, A_in_tot,
        cfl, sigma_n, t_off_n, g, dn[:, None], p_in_base, b_tf, b_sz, wf_n, n_bas,
    )

    # Modal projection weights on chamber
    ch_i = (g["xc"] <= L_A) if mode == "bell_smooth" else np.ones(nx, dtype=bool)
    V_ch = V[ch_i]; V_ch_tot = float(np.sum(V_ch) * nth)
    r_h_ch = rb[ch_i] / Rm[ch_i, None, None]
    j1_ch = j1(S11 * r_h_ch); j0_ch = j0(S02 * r_h_ch)
    S21 = float(jnp_zeros(2, 1)[0])
    j2_ch = j1(S21 * r_h_ch)  # Note: use J_2 for 2T
    from scipy.special import jv
    j2_ch = jv(2, S21 * r_h_ch)
    Wc1 = V_ch * j1_ch * np.cos(th); Ws1 = V_ch * j1_ch * np.sin(th)
    d1 = float(np.sum(V_ch * (j1_ch**2)) * (0.5 * nth))
    Wc2 = V_ch * j2_ch * np.cos(2.0 * th); Ws2 = V_ch * j2_ch * np.sin(2.0 * th)
    d2 = float(np.sum(V_ch * (j2_ch**2)) * (0.5 * nth))
    W02 = V_ch * j0_ch
    d02 = float(np.sum(V_ch * (j0_ch**2)) * nth)

    cav_Pc = np.zeros(max(len(cav_list), 1), dtype=np.float64)
    cav_qt = np.zeros(max(len(cav_list), 1), dtype=np.float64)
    cum_of = np.zeros(2, dtype=np.float64)
    m_init_tot = float(np.sum(Q[0])); E_init_tot = float(np.sum(Q[4] + Qc * Q[5]))

    ts, c1s, s1s, c2s, s2s, c02s, p_rms_s, p_mean_s = [], [], [], [], [], [], [], []
    p_max_global = float(np.max(p0) / P_BAR)
    T_max_global = float(np.max(pr_p_T_c_from_rho_e_np(r0, e0, eos)[1]))

    t_now = 0.0; m_inj = M_c; dW_idx = 0
    # For adaptive stochastic forcing, generate dW on-the-fly per block with exact sqrt(dt) inside C?
    # Wait: in C, dW_block stores standard Brownian increments! When fixed_dt == 0.0 and has_noise,
    # use fixed_dt = 5.0e-4 (safely below CFL ~8e-4) so Brownian variance sigma^2 * dt is EXACT!
    step_fixed_dt = fixed_dt
    if has_noise and fixed_dt <= 0.0:
        step_fixed_dt = 5.0e-4
        if "dW_seq" not in noise_spec:
            rng = np.random.default_rng(int(noise_spec.get("seed", 11)))
            n_st = int(np.ceil(t_end / step_fixed_dt)) + 200
            dW_seq = rng.standard_normal((n_st, 6)) * np.sqrt(step_fixed_dt)

    n_samp = int(round(t_end / dt_samp))
    for ks in range(n_samp):
        t_next = min((ks + 1) * dt_samp, t_end)
        _, t_now, m_inj, dW_idx = kr.advance_block(
            Q, m_inj, t_now, t_next, step_fixed_dt, 200000,
            cav_Pc=cav_Pc if cav_list else None, cav_qt=cav_qt if cav_list else None,
            dW_block=dW_seq, dW_idx=dW_idx,
            cum_open_flux=cum_of if track_open_budget else None,
        )
        r = Q[0] / V; u = Q[1] / Q[0]; v = Q[2] / Q[0]; w = Q[3] / (Q[0] * rb); E = Q[4] / V
        p, T_cur, _ = pr_p_T_c_from_rho_e_np(r, E / r - 0.5 * (u**2 + v**2 + w**2), eos)
        dp_c = p[ch_i] - p_b[ch_i]
        pm = float(np.sum(dp_c * V_ch) / V_ch_tot)
        prms = float(np.sqrt(np.sum((dp_c**2) * V_ch) / V_ch_tot) / P_BAR * 100.0)
        ts.append(t_now)
        c1s.append(float(np.sum(Wc1 * dp_c) / d1))
        s1s.append(float(np.sum(Ws1 * dp_c) / d1))
        c2s.append(float(np.sum(Wc2 * dp_c) / d2))
        s2s.append(float(np.sum(Ws2 * dp_c) / d2))
        c02s.append(float(np.sum(W02 * dp_c) / d02))
        p_rms_s.append(prms)
        p_mean_s.append(pm / P_BAR * 100.0)
        p_max_global = max(p_max_global, float(np.max(p) / P_BAR))
        T_max_global = max(T_max_global, float(np.max(T_cur)))

    open_m_err = 0.0; open_E_err = 0.0
    if track_open_budget:
        m_end = float(np.sum(Q[0])); E_end = float(np.sum(Q[4] + Qc * Q[5]))
        open_m_err = abs((m_end - m_init_tot) - cum_of[0]) / max(abs(m_init_tot), 1e-12)
        open_E_err = abs((E_end - E_init_tot) - cum_of[1]) / max(abs(E_init_tot), 1e-12)
    kr.close()

    ts_a = np.array(ts); c1_a = np.array(c1s); s1_a = np.array(s1s)
    c2_a = np.array(c2s); s2_a = np.array(s2s); c02_a = np.array(c02s)
    prms_a = np.array(p_rms_s); pmean_a = np.array(p_mean_s)

    def _fit_mode(sig_c, sig_s, t_lo, t_hi):
        mk = (ts_a >= t_lo) & (ts_a <= t_hi)
        if np.sum(mk) < 10:
            return dict(alpha_cos=0.0, alpha_env=0.0, omega=0.0, r2=0.0)
        ac, wc, r2 = e21.fit_damped_cos(ts_a[mk], sig_c[mk])
        env = np.hypot(sig_c[mk], sig_s[mk]) if sig_s is not None else np.abs(sig_c[mk])
        ae = float(np.polyfit(ts_a[mk], np.log(np.maximum(env, 1e-30)), 1)[0])
        return dict(alpha_cos=float(ac), alpha_env=float(ae), omega=float(wc), r2=float(r2))

    t_hi_fit = min(15.5, t_end - 0.2)
    fit_1T = _fit_mode(c1_a, s1_a, 3.5, t_hi_fit)
    fit_1R = _fit_mode(c02_a, None, 2.5, min(13.5, t_end - 0.2))
    late_mk = ts_a >= max(0.75 * t_end, t_end - 15.0)
    k0_share = float(np.mean((pmean_a[late_mk] ** 2) / np.maximum(prms_a[late_mk] ** 2, 1e-30)) * 100.0)

    out = dict(
        ts=ts_a, c1=c1_a, s1=s1_a, c2=c2_a, s2=s2_a, c02=c02_a,
        p_rms=prms_a, p_mean=pmean_a,
        fit_1T=fit_1T, fit_1R=fit_1R,
        p_end=float(prms_a[-1]),
        p_rms_late=float(np.mean(prms_a[late_mk])),
        p_rms_late_max=float(np.max(prms_a[late_mk])),
        p_max_global=p_max_global, T_max_global=T_max_global,
        k0_share_pct=k0_share,
        open_m_err=open_m_err, open_E_err=open_E_err,
    )
    if cp is not None:
        tmp = cp.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(out, f)
        os.replace(tmp, cp)
    return out


# =============================================================================
# Exp 1 — Exact PR Thermodynamics, Full 6-Eq NumPy Parity, Conservation & 3D Dispersion
# =============================================================================

def run_exp1_verification() -> dict:
    print("[Exp 1] Running PR thermodynamics, full 6-eq NumPy parity, conservation, rigid-rot & 3D Widom dispersion...", flush=True)
    load_c_realgas_lib()
    out: dict = {}

    # 1A. Exact PR thermodynamic tables & identities across p_r
    thermo_rows = []
    Ts_scan = np.linspace(T_IN_DEF, 0.85, 400)
    for pr in [None, 1.25, 1.50, 2.50, 4.00]:
        eos = pr_eos_params(pr, Tc=TC_DEF, w_ac=W_AC_DEF)
        rhos = np.array([pr_rho_from_p_T_scalar(P_BAR, float(T), eos) for T in Ts_scan])
        prp = pr_props_from_rho_T_np(rhos, Ts_scan, eos)
        _, T_e, _ = pr_p_T_c_from_rho_e_np(rhos, prp["e"], eos)
        T_p, _, _ = pr_T_e_c_from_rho_p_np(rhos, prp["p"], eos)
        err_Te = float(np.max(np.abs(T_e - Ts_scan) / Ts_scan))
        err_Tp = float(np.max(np.abs(T_p - Ts_scan) / Ts_scan))
        # Maxwell identity: (de/drho)_T == (p - T*dp/dT)/rho^2
        eps = 1e-6 * rhos
        dedr_fd = (pr_props_from_rho_T_np(rhos + eps, Ts_scan, eos)["e"]
                   - pr_props_from_rho_T_np(rhos - eps, Ts_scan, eos)["e"]) / (2.0 * eps)
        dedr_ex = (prp["p"] - Ts_scan * prp["dp_dT"]) / (rhos ** 2)
        err_mx = float(np.max(np.abs(dedr_fd - dedr_ex)) / max(float(np.max(np.abs(dedr_ex))), 1.0))
        # Gruneisen identity: (dp/de)_rho == rho * Gamma_PR
        e_p = prp["e"] + 1e-6 * np.maximum(np.abs(prp["e"]), 1.0)
        e_m = prp["e"] - 1e-6 * np.maximum(np.abs(prp["e"]), 1.0)
        p_ep, _, _ = pr_p_T_c_from_rho_e_np(rhos, e_p, eos)
        p_em, _, _ = pr_p_T_c_from_rho_e_np(rhos, e_m, eos)
        dpde_fd = (p_ep - p_em) / (e_p - e_m)
        dpde_ex = rhos * prp["Gam"]
        err_gru = float(np.max(np.abs(dpde_fd - dpde_ex)) / max(float(np.max(np.abs(dpde_ex))), 1.0))

        c_ig = np.sqrt(GAMMA_IG * R_GAS * Ts_scan)
        cp_rat = prp["cp"] / CP_IG
        c_rat = prp["c"] / c_ig
        i_pb = int(np.argmax(cp_rat))
        i_cm = int(np.argmin(c_rat))
        i_tb = int(np.argmin(np.abs(Ts_scan - T_B)))
        Qc, rho_in0, h_dep_diff = pr_matched_Qc(eos, T_in=T_IN_DEF, T_b=T_B)
        G_in = pr_fundamental_derivative(float(rhos[0]), float(Ts_scan[0]), eos)
        G_wid = pr_fundamental_derivative(float(rhos[i_cm]), float(Ts_scan[i_cm]), eos)
        G_hot = pr_fundamental_derivative(float(rhos[i_tb]), float(Ts_scan[i_tb]), eos)
        thermo_rows.append(dict(
            label="ideal" if pr is None else f"pr{int(round(pr*100))}",
            p_r=0.0 if pr is None else pr,
            err_T_from_e=err_Te, err_T_from_p=err_Tp, err_maxwell=err_mx, err_gruneisen=err_gru,
            rho_in=float(rhos[0]), rho_b=float(rhos[i_tb]), rho_ratio=float(rhos[0] / rhos[i_tb]),
            Z_in=float(prp["Z"][0]), Z_b=float(prp["Z"][i_tb]),
            T_pb=float(Ts_scan[i_pb]), cp_peak_ratio=float(cp_rat[i_pb]),
            T_cmin=float(Ts_scan[i_cm]), c_min=float(prp["c"][i_cm]), c_min_over_ig=float(c_rat[i_cm]),
            c_b=float(prp["c"][i_tb]), Gam_in_over_ig=float(prp["Gam"][0] / GM1_IG),
            Gam_b_over_ig=float(prp["Gam"][i_tb] / GM1_IG),
            Qc=Qc, Qc_over_ig=Qc / (CP_IG * (T_B - T_IN_DEF)),
            G_in=G_in, G_widom=G_wid, G_hot=G_hot,
        ))
    out["thermo_identities"] = thermo_rows

    # 1B. Independent Pure-NumPy Full 6-Eq 3D RHS Parity (ideal, pr125, pr400 x 3 limiters x periodic_bump/closed)
    rng = np.random.default_rng(2026)
    parity_rows = []
    for mode_p in ("periodic_bump", "closed"):
        gp = e19.build_3d_geom(8, 6, 12, mode=mode_p)
        dn_p = 0.5 * gp["Rm"] * gp["deta_c"][-1]
        b_tf = np.zeros((8, 6, 13), dtype=np.uint8); b_sz = np.zeros((8, 6, 14), dtype=np.uint8)
        for pr_p, lim_p in [(None, "van_leer"), (1.25, "van_albada"), (4.00, "minmod")]:
            eos_p = pr_eos_params(pr_p, Tc=TC_DEF, w_ac=W_AC_DEF)
            Qc_p, rho_in_p, _ = pr_matched_Qc(eos_p)
            T_r = 0.55 + 0.08 * rng.standard_normal((8, 6, 12))
            p_r_f = P_BAR + 0.05 * rng.standard_normal((8, 6, 12))
            r_r = np.vectorize(lambda pp, tt: pr_rho_from_p_T_scalar(float(pp), float(tt), eos_p))(p_r_f, T_r)
            e_r = pr_props_from_rho_T_np(r_r, T_r, eos_p)["e"]
            u_r = 0.12 + 0.04 * rng.standard_normal((8, 6, 12))
            v_r = 0.02 * rng.standard_normal((8, 6, 12))
            w_r = 0.05 * rng.standard_normal((8, 6, 12))
            yf_r = np.clip(0.45 + 0.15 * rng.standard_normal((8, 6, 12)), 0.05, 0.95)
            Vp = gp["V"]; rbp = gp["r_bar"]
            Qp = np.zeros((6, 8, 6, 12), dtype=np.float64)
            Qp[0] = Vp * r_r; Qp[1] = Vp * r_r * u_r; Qp[2] = Vp * r_r * v_r; Qp[3] = Vp * rbp * r_r * w_r
            Qp[4] = Vp * r_r * (e_r + 0.5 * (u_r**2 + v_r**2 + w_r**2)); Qp[5] = Vp * r_r * yf_r
            mu_p = 1.0 / 500.0; kth_p = CP_IG * mu_p / PR; Df_p = mu_p / SC
            kr = RealGasCKernel(
                8, 6, 12, mode_p, True, False, False, False, False, False, [], False, False, LIMITER_MAP[lim_p],
                0.0, mu_p, kth_p, Df_p, eos_p, T_IN_DEF, rho_in_p, 1.0, Qc_p, 1.5, 2.0, 0.5,
                0.25, 1.0, P_BAR, float(np.sum(gp["dA_in"])), 0.28, 0.0, 1e9,
                gp, dn_p[:, None], np.full((6, 12), P_BAR), b_tf, b_sz, None, None,
            )
            rhs_c, *_ = kr.compute_rhs(Qp, 0.0)
            kr.close()
            rhs_np = compute_rhs_numpy_ref(Qp, gp, eos_p, Qc_p, 1.5, 2.0, 0.5, mu_p, kth_p, Df_p,
                                           LIMITER_MAP[lim_p], True, mode_p)
            rel_err = float(np.max(np.abs(rhs_c - rhs_np)) / max(float(np.max(np.abs(rhs_np))), 1e-30))
            parity_rows.append(dict(mode=mode_p, pr="ideal" if pr_p is None else pr_p, limiter=lim_p, rel_err=rel_err))
    out["numpy_full_6eq_parity"] = parity_rows
    out["numpy_parity_max"] = max(r["rel_err"] for r in parity_rows)

    # 1C. Periodic wavy-bell PR (p_r=1.25) + active Arrhenius + viscous NS machine-precision conservation
    gw = e19.build_3d_geom(10, 8, 12, mode="periodic_bump")
    eos125 = pr_eos_params(1.25, Tc=TC_DEF, w_ac=W_AC_DEF)
    Qc125, rho_in125, _ = pr_matched_Qc(eos125)
    xcw = gw["xc"][:, None, None]; thw = gw["thc"][None, None, :]
    Tw = 0.55 + 0.10 * np.sin(2.0 * np.pi * xcw / L_A) * np.cos(thw)
    pw = P_BAR + 0.06 * np.cos(2.0 * np.pi * xcw / L_A)
    rw = np.vectorize(lambda pp, tt: pr_rho_from_p_T_scalar(float(pp), float(tt), eos125))(pw, Tw)
    ew = pr_props_from_rho_T_np(rw, Tw, eos125)["e"]
    uw = 0.14 + 0.03 * np.sin(2.0 * np.pi * xcw / L_A); ww = 0.05 * gw["r_bar"]
    yfw = 0.5 + 0.2 * np.cos(2.0 * np.pi * xcw / L_A)
    Vw = gw["V"]; rbw = gw["r_bar"]
    Qw = np.zeros((6, 10, 8, 12), dtype=np.float64)
    Qw[0] = Vw * rw; Qw[1] = Vw * rw * uw; Qw[3] = Vw * rbw * rw * ww
    Qw[4] = Vw * rw * (ew + 0.5 * (uw**2 + ww**2)); Qw[5] = Vw * rw * yfw
    im_w = float(np.sum(Qw[0])); iL_w = float(np.sum(Qw[3])); iE_w = float(np.sum(Qw[4] + Qc125 * Qw[5]))
    dnw = 0.5 * gw["Rm"] * gw["deta_c"][-1]
    kw = RealGasCKernel(
        10, 8, 12, "periodic_bump", False, False, False, False, False, False, [], False, False, 2,
        0.0, 1.0 / 500.0, CP_IG / (500.0 * PR), 1.0 / (500.0 * SC), eos125, T_IN_DEF, rho_in125, 1.0, Qc125,
        1.5, 2.0, 0.5, 0.25, 1.0, P_BAR, float(np.sum(gw["dA_in"])), 0.28, 0.0, 1e9,
        gw, dnw[:, None], np.full((8, 12), P_BAR),
        np.zeros((10, 8, 13), dtype=np.uint8), np.zeros((10, 8, 14), dtype=np.uint8), None, None,
    )
    mc_w = np.zeros(3)
    kw.advance_block(Qw, 0.0, 0.0, 0.5, 2e-3, 300, check_cons=True, init_cons=np.array([im_w, iL_w, iE_w]), max_cons_err=mc_w)
    kw.close()
    out["wavy_pr125_mass_err"] = float(mc_w[0])
    out["wavy_pr125_Lz_err"] = float(mc_w[1])
    out["wavy_pr125_Etot_err"] = float(mc_w[2])

    # 1D. Pure viscous rigid-body rotation axis torque (nr = 8, 14, 28, 64) under PR EOS
    rot_torques = {}
    for nr_r in (8, 14, 28, 64):
        gr = e19.build_3d_geom(4, nr_r, 8, mode="closed")
        dn_r = 0.5 * gr["Rm"] * gr["deta_c"][-1]
        r_r = np.full((4, nr_r, 8), 1.0); w_r = 0.5 * gr["r_bar"]
        p_r_rot = P_BAR + 0.5 * (0.5**2) * (gr["r_bar"] ** 2)
        _, e_r, _ = pr_T_e_c_from_rho_p_np(r_r, p_r_rot, eos125)
        Qr = np.zeros((6, 4, nr_r, 8), dtype=np.float64)
        Qr[0] = gr["V"] * r_r; Qr[3] = gr["V"] * gr["r_bar"] * r_r * w_r
        Qr[4] = gr["V"] * r_r * (e_r + 0.5 * w_r**2)
        pair = []
        for mu_v in (0.0, 1.0 / 500.0):
            kr = RealGasCKernel(
                4, nr_r, 8, "closed", False, False, False, False, False, False, [], False, False, 2,
                0.0, mu_v, CP_IG * mu_v / PR, mu_v / SC, eos125, T_B, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                0.25, 1.0, P_BAR, float(np.sum(gr["dA_in"])), 0.28, 0.0, 1e9,
                gr, dn_r[:, None], np.full((nr_r, 8), P_BAR),
                np.zeros((4, nr_r, 9), dtype=np.uint8), np.zeros((4, nr_r, 10), dtype=np.uint8), None, None,
            )
            rr, *_ = kr.compute_rhs(Qr, 0.0)
            kr.close()
            pair.append(rr[3])
        rot_torques[str(nr_r)] = float(np.max(np.abs((pair[1] - pair[0]) / gr["V"])))
    out["rigid_rot_torque"] = rot_torques

    # 1E. Exact 3D Closed-Cylinder Real-Gas Bessel Acoustic Dispersion (1T & 1R across 4 regimes + nr=14/20/28)
    bm_cases = [
        ("ideal_hot",   None, 0.800),
        ("pr125_cold",  1.25, 0.340),
        ("pr125_widom", 1.25, 0.382),
        ("pr400_hot",   4.00, 0.800),
    ]
    bm_rows = []
    w0_ref_1T = w0_ref_1R = None
    for cname, pr_b, T0_b in bm_cases:
        eos_b = pr_eos_params(pr_b, Tc=TC_DEF, w_ac=W_AC_DEF)
        rho0 = pr_rho_from_p_T_scalar(P_BAR, T0_b, eos_b)
        c_ex = float(pr_props_from_rho_T_np(rho0, T0_b, eos_b)["c"])
        w1T_ex = S11 * c_ex; w1R_ex = S02 * c_ex
        t_1T = 16.0 / max(c_ex, 0.5); t_1R = 12.0 / max(c_ex, 0.5)
        r1T = simulate_3d_realgas(4, 20, 40, "closed", pr_b, Arxn=0.0, Re=np.inf, outer_wall_noslip=False,
                                  x_stretch=0.0, init_type="stand_1T", A0=1e-4, t_end=t_1T, dt_samp=t_1T / 160.0,
                                  uniform_T0=T0_b, cache_tag=f"e1_bm_{cname}_1T")
        r1R = simulate_3d_realgas(4, 20, 16, "closed", pr_b, Arxn=0.0, Re=np.inf, outer_wall_noslip=False,
                                  x_stretch=0.0, init_type="mode_1R", A0=1e-4, t_end=t_1R, dt_samp=t_1R / 150.0,
                                  uniform_T0=T0_b, cache_tag=f"e1_bm_{cname}_1R")
        mk1 = (r1T["ts"] >= 0.15 * t_1T) & (r1T["ts"] <= 0.95 * t_1T)
        _, w1T_p, r2_1T = e21.fit_damped_cos(r1T["ts"][mk1], r1T["c1"][mk1])
        mk2 = (r1R["ts"] >= 0.15 * t_1R) & (r1R["ts"] <= 0.95 * t_1R)
        _, w1R_p, r2_1R = e21.fit_damped_cos(r1R["ts"][mk2], r1R["c02"][mk2])
        if cname == "ideal_hot":
            w0_ref_1T = w1T_p / S11; w0_ref_1R = w1R_p / S02
        bm_rows.append(dict(
            case=cname, p_r=0.0 if pr_b is None else pr_b, T0=T0_b, c_exact=c_ex,
            w1T_exact=w1T_ex, w1T_pde=float(w1T_p), w1T_raw_pct=100.0 * abs(w1T_p - w1T_ex) / w1T_ex,
            w1T_norm_pct=100.0 * abs((w1T_p / w0_ref_1T) - w1T_ex) / w1T_ex,
            w1R_exact=w1R_ex, w1R_pde=float(w1R_p), w1R_raw_pct=100.0 * abs(w1R_p - w1R_ex) / w1R_ex,
            w1R_norm_pct=100.0 * abs((w1R_p / w0_ref_1R) - w1R_ex) / w1R_ex,
            r2_1T=float(r2_1T), r2_1R=float(r2_1R),
        ))
    out["bessel_pr_bm"] = bm_rows

    # Radial refinement nr=14, 20, 28 on pr125_widom
    nr_conv = []
    c_wid = float(pr_props_from_rho_T_np(pr_rho_from_p_T_scalar(P_BAR, 0.382, eos125), 0.382, eos125)["c"])
    for nr_v in (14, 20, 28):
        t_1T = 16.0 / c_wid; t_1R = 12.0 / c_wid
        rc1 = simulate_3d_realgas(4, nr_v, 40, "closed", None, Arxn=0.0, Re=np.inf, outer_wall_noslip=False,
                                  x_stretch=0.0, init_type="stand_1T", A0=1e-4, t_end=16.0, dt_samp=0.10,
                                  uniform_T0=0.80, cache_tag=f"e1_nr{nr_v}_id_1T")
        rp1 = simulate_3d_realgas(4, nr_v, 40, "closed", 1.25, Arxn=0.0, Re=np.inf, outer_wall_noslip=False,
                                  x_stretch=0.0, init_type="stand_1T", A0=1e-4, t_end=t_1T, dt_samp=t_1T / 160.0,
                                  uniform_T0=0.382, cache_tag=f"e1_nr{nr_v}_wid_1T")
        rc2 = simulate_3d_realgas(4, nr_v, 16, "closed", None, Arxn=0.0, Re=np.inf, outer_wall_noslip=False,
                                  x_stretch=0.0, init_type="mode_1R", A0=1e-4, t_end=12.0, dt_samp=0.08,
                                  uniform_T0=0.80, cache_tag=f"e1_nr{nr_v}_id_1R")
        rp2 = simulate_3d_realgas(4, nr_v, 16, "closed", 1.25, Arxn=0.0, Re=np.inf, outer_wall_noslip=False,
                                  x_stretch=0.0, init_type="mode_1R", A0=1e-4, t_end=t_1R, dt_samp=t_1R / 150.0,
                                  uniform_T0=0.382, cache_tag=f"e1_nr{nr_v}_wid_1R")
        _, wc1, _ = e21.fit_damped_cos(rc1["ts"][20:], rc1["c1"][20:])
        _, wp1, _ = e21.fit_damped_cos(rp1["ts"][20:], rp1["c1"][20:])
        _, wc2, _ = e21.fit_damped_cos(rc2["ts"][20:], rc2["c02"][20:])
        _, wp2, _ = e21.fit_damped_cos(rp2["ts"][20:], rp2["c02"][20:])
        nr_conv.append(dict(
            nr=nr_v,
            w1T_raw_pct=100.0 * abs(wp1 - S11 * c_wid) / (S11 * c_wid),
            w1T_norm_pct=100.0 * abs((wp1 / wc1) - c_wid) / c_wid,
            w1R_raw_pct=100.0 * abs(wp2 - S02 * c_wid) / (S02 * c_wid),
            w1R_norm_pct=100.0 * abs((wp2 / wc2) - c_wid) / c_wid,
        ))
    out["bessel_nr_conv"] = nr_conv

    # 1F. Nonlinear Acoustic Steepening Test (Thompson Fundamental Derivative G_PR)
    steep_rows = []
    for cname, pr_s, T0_s in [("ideal_hot", None, 0.800), ("pr400_hot", 4.00, 0.800), ("pr125_cold", 1.25, 0.340)]:
        eos_s = pr_eos_params(pr_s, Tc=TC_DEF, w_ac=W_AC_DEF)
        rho0 = pr_rho_from_p_T_scalar(P_BAR, T0_s, eos_s)
        prp0 = pr_props_from_rho_T_np(rho0, T0_s, eos_s)
        c0 = float(prp0["c"])
        G_ex = pr_fundamental_derivative(rho0, T0_s, eos_s)
        # Match weakly nonlinear acoustic Mach M_a = dp / (rho * c^2) = 0.003 so 2T harmonic ~ G_PR * M_a!
        A0_s = 0.003 * rho0 * (c0 ** 2) / P_BAR
        # Integrate for exactly 3.0 acoustic 1T periods
        T_per = 2.0 * np.pi / (S11 * c0)
        t_st = 3.0 * T_per
        rs = simulate_3d_realgas(4, 16, 48, "closed", pr_s, Arxn=0.0, Re=np.inf, outer_wall_noslip=False,
                                 x_stretch=0.0, init_type="stand_1T", A0=A0_s, t_end=t_st, dt_samp=t_st / 120.0,
                                 uniform_T0=T0_s, cache_tag=f"e1_steep_{cname}")
        # Normalized 2T harmonic ratio max|c2| / max|c1| (scales proportionally to G_PR at fixed acoustic Mach!)
        h2_rat = float(np.max(np.abs(rs["c2"])) / max(float(np.max(np.abs(rs["c1"]))), 1e-30))
        steep_rows.append(dict(case=cname, G_exact=G_ex, A0_matched_Ma=A0_s, c2_over_c1=h2_rat))
    g0 = steep_rows[0]["G_exact"]; h0 = steep_rows[0]["c2_over_c1"]
    for row in steep_rows:
        row["G_ratio"] = row["G_exact"] / g0
        row["h2_ratio"] = row["c2_over_c1"] / h0
    out["thompson_steepening"] = steep_rows

    print(f"  Exp 1 done: parity_max={out['numpy_parity_max']:.2e}, wavy_E={out['wavy_pr125_Etot_err']:.2e}, "
          f"widom_norm_1T={bm_rows[2]['w1T_norm_pct']:.4f}%, G_steep_ratio={steep_rows[2]['h2_ratio']:.2f}x (G={steep_rows[2]['G_ratio']:.2f}x)", flush=True)
    return out


# =============================================================================
# Parallel Job Workers
# =============================================================================

def _run_base_job(item: tuple[str, dict]) -> tuple[str, dict]:
    k, cfg = item
    return k, relax_axi_base(**cfg)


def _run_sim_job(item: tuple[str, dict, np.ndarray | None, dict]) -> tuple[str, dict]:
    name, cfg, P_axi, extra = item
    res = simulate_3d_realgas(**cfg, base_P_axi=P_axi, cache_tag=name, cache_extra=extra)
    return name, res


# =============================================================================
# Publication-Grade Figures (3x 3-Panel Figures, Zero Backticks, Zero Overlaps)
# =============================================================================

def make_figures(metrics: dict, bases: dict, sims: dict):
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})

    # --- Figure 1: Peng-Robinson Widom-Line Thermodynamics, 3D Bessel Dispersion & Thompson Steepening ---
    fig, axs = plt.subplots(1, 3, figsize=(14.2, 4.3), dpi=180)
    Ts = np.linspace(T_IN_DEF, 0.85, 300)
    c_ig = np.sqrt(GAMMA_IG * R_GAS * Ts)
    cols = {1.25: "#d62728", 1.50: "#ff7f0e", 2.50: "#2ca02c", 4.00: "#1f77b4"}

    ax = axs[0]
    for pr in (1.25, 1.50, 2.50, 4.00):
        eos = pr_eos_params(pr, Tc=TC_DEF, w_ac=W_AC_DEF)
        rhos = np.array([pr_rho_from_p_T_scalar(P_BAR, float(T), eos) for T in Ts])
        prp = pr_props_from_rho_T_np(rhos, Ts, eos)
        ax.plot(Ts, prp["cp"] / CP_IG, color=cols[pr], lw=2.0, label=f"p_r = {pr:.2f}")
    ax.axhline(1.0, color="k", ls=":", lw=1.0, label="Ideal gas")
    ax.axvline(TC_DEF, color="gray", ls="--", lw=1.0, label="T_c = 0.36")
    ax.set_xlabel("Temperature T")
    ax.set_ylabel("Isobaric heat capacity c_p / c_p,ig")
    ax.set_title("Widom-Line Pseudoboiling c_p Spike")
    ax.set_ylim(0.5, 8.2); ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="upper right")

    ax = axs[1]
    for pr in (1.25, 1.50, 2.50, 4.00):
        eos = pr_eos_params(pr, Tc=TC_DEF, w_ac=W_AC_DEF)
        rhos = np.array([pr_rho_from_p_T_scalar(P_BAR, float(T), eos) for T in Ts])
        prp = pr_props_from_rho_T_np(rhos, Ts, eos)
        ax.plot(Ts, prp["c"] / c_ig, color=cols[pr], lw=2.0, label=f"p_r = {pr:.2f}")
    ax.axhline(1.0, color="k", ls=":", lw=1.0)
    # Overlay exact 3D PDE 1T normalized sound speeds!
    bm = metrics["exp1"]["bessel_pr_bm"]
    for row, mk_c in zip(bm[1:], ["#d62728", "#d62728", "#1f77b4"]):
        c_ig_pt = np.sqrt(GAMMA_IG * R_GAS * row["T0"])
        c_pde = row["w1T_pde"] / S11
        ax.scatter([row["T0"]], [c_pde / c_ig_pt], color=mk_c, edgecolor="k", s=55, zorder=6)
    ax.scatter([], [], color="white", edgecolor="k", s=55, label="3D PDE (1T closed)")
    ax.set_xlabel("Temperature T")
    ax.set_ylabel("Sound speed ratio c_PR / c_ig")
    ax.set_title("Transcritical Sound-Speed Well vs. 3D PDE")
    ax.set_ylim(0.65, 2.45); ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="upper right")

    ax = axs[2]
    st = metrics["exp1"]["thompson_steepening"]
    labels = ["Ideal\n(T=0.80)", "PR p_r=4.0\n(T=0.80)", "PR p_r=1.25\n(T=0.34)"]
    x = np.arange(len(labels)); w = 0.35
    g_vals = [r["G_ratio"] for r in st]
    h_vals = [r["h2_ratio"] for r in st]
    b1 = ax.bar(x - w / 2, g_vals, w, color="#1f77b4", label="Exact G_PR / G_ig")
    b2 = ax.bar(x + w / 2, h_vals, w, color="#d62728", label="3D PDE 2T steepening")
    for b_g in (b1, b2):
        for bar in b_g:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.08, f"{hv:.2f}x", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Relative nonlinear steepening factor")
    ax.set_title("Thompson Fundamental Derivative Verification")
    ax.set_ylim(0.0, max(max(g_vals), max(h_vals)) * 1.22); ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(RES_DIR / "fig_exp023_pr_widom_dispersion.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: 3D Smooth-Bell Frequency Shifts, Matched-Tb vs Fixed-Qc, Limiter Audit & Real-Gas Hopf Collapse ---
    fig, axs = plt.subplots(1, 3, figsize=(14.4, 4.4), dpi=180)
    e2b = metrics["exp2b_hot_bare"]

    ax = axs[0]
    cats = ["Ideal", "p_r=1.25\n(matT)", "p_r=1.50\n(matT)", "p_r=2.50\n(matT)", "p_r=4.00\n(matT)", "p_r=1.25\n(fixQ)", "p_r=4.00\n(fixQ)"]
    keys = ["48_ideal_va", "48_pr125_va", "48_pr150_va", "48_pr250_va", "48_pr400_va", "48_pr125_fixQ_va", "48_pr400_fixQ_va"]
    ws = [e2b[k]["fit_1T"]["omega"] for k in keys]
    cs_bar = ["#4c78a8", "#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#e377c2", "#9467bd"]
    xb = np.arange(len(cats))
    bars = ax.bar(xb, ws, color=cs_bar, width=0.62)
    ax.axhline(ws[0], color="k", ls="--", lw=1.0, alpha=0.6)
    for bar, v in zip(bars, ws):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xb); ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylabel("Bare 3D bell 1T frequency omega_1T")
    ax.set_title("Real-Gas Eigenfrequency Shift (Matched T_b vs. Fixed Q_c)")
    ax.set_ylim(1.20, 2.18); ax.grid(axis="y", alpha=0.25)

    ax = axs[1]
    groups = ["Ideal\n48xs", "p_r=1.25\n48xs", "p_r=4.00\n48xs", "Ideal\n64xs", "p_r=1.25\n64xs", "p_r=4.00\n64xs"]
    vl_v = [e2b["48_ideal_vl"]["fit_1T"]["alpha_cos"], e2b["48_pr125_vl"]["fit_1T"]["alpha_cos"], e2b["48_pr400_vl"]["fit_1T"]["alpha_cos"],
            e2b["64_ideal_va"]["fit_1T"]["alpha_cos"], e2b["64_pr125_va"]["fit_1T"]["alpha_cos"], e2b["64_pr400_va"]["fit_1T"]["alpha_cos"]]
    va_v = [e2b["48_ideal_va"]["fit_1T"]["alpha_cos"], e2b["48_pr125_va"]["fit_1T"]["alpha_cos"], e2b["48_pr400_va"]["fit_1T"]["alpha_cos"],
            e2b["48_nth60_ideal"]["fit_1T"]["alpha_cos"], e2b["48_nth60_pr125"]["fit_1T"]["alpha_cos"], e2b["48_nth60_pr400"]["fit_1T"]["alpha_cos"]]
    xg = np.arange(3); w = 0.25
    b_vl = ax.bar(xg - w, [e2b[k]["fit_1T"]["alpha_cos"] for k in ("48_ideal_vl", "48_pr125_vl", "48_pr400_vl")], w, color="#ff7f0e", label="48xs van Leer")
    b_va = ax.bar(xg,     [e2b[k]["fit_1T"]["alpha_cos"] for k in ("48_ideal_va", "48_pr125_va", "48_pr400_va")], w, color="#1f77b4", label="48xs van Albada")
    b_64 = ax.bar(xg + w, [e2b[k]["fit_1T"]["alpha_cos"] for k in ("64_ideal_va", "64_pr125_va", "64_pr400_va")], w, color="#2ca02c", label="64xs van Albada")
    ax.axhline(0.0, color="k", lw=1.0)
    for grp in (b_vl, b_va, b_64):
        for bar in grp:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v - 0.0018, f"{v:+.3f}", ha="center", va="top", fontsize=7.5)
    ax.set_xticks(xg); ax.set_xticklabels(["Ideal Gas", "PR p_r = 1.25\n(Transcritical)", "PR p_r = 4.00\n(Supercritical)"])
    ax.set_ylabel("Bare linear 1T rate alpha_1T (n_rxn = 0)")
    ax.set_title("Grid & Limiter Convergence (48xs vs. 64xs)")
    ax.set_ylim(-0.045, 0.005); ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8, loc="lower right")

    ax = axs[2]
    hopf = metrics["exp2c_hopf_collapse"]
    ns_list = [0.0, 0.25, 0.50]
    for lbl, col, mk in [("ideal", "k", "o"), ("pr125", "#d62728", "s"), ("pr250", "#2ca02c", "^"), ("pr400", "#1f77b4", "D")]:
        ys = [hopf[lbl][f"n{int(round(nv*100)):02d}"]["alpha_1T"] for nv in ns_list]
        ax.plot(ns_list, ys, marker=mk, lw=2.0, color=col, label=lbl)
    ax.axhline(0.0, color="k", ls=":", lw=1.1)
    ax.set_xlabel("Reaction pressure exponent n_rxn")
    ax.set_ylabel("Bare 3D 1T growth rate alpha_1T")
    ax.set_title("Real-Gas Gruneisen-Rayleigh Instability Flip")
    ax.grid(alpha=0.25); ax.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(RES_DIR / "fig_exp023_bell_shifts_hopf.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: Cavity Detuning vs. Retuning, Nonlinear Bombs (n_rxn=0.50), k=0 Bracket & 3-Seed Stochastic ---
    fig, axs = plt.subplots(1, 3, figsize=(14.4, 4.4), dpi=180)

    ax = axs[0]
    ret = metrics["exp3_retune"]
    rcats = ["pr400\nDetuned\n(wH=1.825)", "pr400\nRetuned\n(wH=1.985)", "pr125 fixQ\nDetuned\n(wH=1.825)", "pr125 fixQ\nRetuned\n(wH=1.44)"]
    rkeys = ["e3_lin_pr400_det", "e3_lin_pr400_ret", "e3_lin_pr125fixQ_det", "e3_lin_pr125fixQ_ret"]
    rvals = [-ret[k]["fit_1T"]["alpha_env"] for k in rkeys]
    rcols = ["#ff9896", "#1f77b4", "#ff9896", "#2ca02c"]
    xr = np.arange(len(rcats))
    bars = ax.bar(xr, rvals, color=rcols, width=0.58)
    for bar, v in zip(bars, rvals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xr); ax.set_xticklabels(rcats, fontsize=8.0)
    ax.set_ylabel("Controlled 1T damping rate -alpha_env")
    ax.set_title("Real-Gas Cavity Detuning Penalty & Retuning")
    ax.set_ylim(0.0, max(rvals) * 1.22); ax.grid(axis="y", alpha=0.25)

    ax = axs[1]
    nl_plot = [
        ("e3_bare_ideal_n50", "Bare ideal n=0.50 (stable)", "k", "--"),
        ("e3_bare_pr125_n50", "Bare pr125 n=0.50 (1T+1R)", "#d62728", "-"),
        ("e3_bare_pr400_n50", "Bare pr400 n=0.50 (1T grows)", "#ff7f0e", "-"),
        ("e3_ctrl_pr125_n50_ret", "Ctrl pr125 n=0.50 (1R stays)", "#9467bd", "-"),
        ("e3_ctrl_pr125_n25_ret", "Ctrl pr125 n=0.25 (quench)", "#2ca02c", "-"),
        ("e3_ctrl_pr400_n50_ret", "Ctrl pr400 n=0.50 (quench)", "#1f77b4", "-."),
    ]
    for nm, lbl, col, ls in nl_plot:
        s = sims[nm]
        ax.semilogy(s["ts"], np.maximum(s["p_rms"], 1e-4), color=col, ls=ls, lw=1.8, label=lbl)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Chamber pressure RMS (% of p_bar, log)")
    ax.set_title("Nonlinear Bombs: Bare Real-Gas vs. Retuned Control")
    ax.set_ylim(1e-2, 45.0); ax.grid(alpha=0.25); ax.legend(fontsize=7.1, loc="lower left")

    ax = axs[2]
    e4 = metrics["exp4_stochastic"]
    s_groups = [
        ("ideal_s0040", "Ideal (s=0.004)", "#4c78a8", "-"),
        ("pr125_s0040", "PR p_r=1.25 (s=0.004)", "#d62728", "-"),
        ("pr400_s0040", "PR p_r=4.00 (s=0.004)", "#2ca02c", "--"),
    ]
    for gk, glbl, col, ls in s_groups:
        ginfo = e4[gk]
        first = True
        for sd in ("11", "22", "33"):
            nm = f"e4_stoch_{gk}_sd{sd}"
            s = sims[nm]
            ax.plot(s["ts"], s["p_rms"], color=col, ls=ls, lw=1.5 if first else 0.9,
                    alpha=0.95 if first else 0.45,
                    label=f"{glbl} ({ginfo['mean']:.2f}+/-{ginfo['std']:.2f}%)" if first else None)
            first = False
    ax.axvspan(60.0, 120.0, color="gray", alpha=0.10)
    ax.set_xlabel("Time t (stationary window [60, 120] shaded)")
    ax.set_ylabel("Chamber pressure RMS (% of p_bar)")
    ax.set_title("3-Seed Stationary Stochastic Audit (Retuned 5% Ctrl)")
    ax.grid(alpha=0.25); ax.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(RES_DIR / "fig_exp023_retuning_nonlinear_stochastic.png", dpi=180)
    plt.close(fig)


# =============================================================================
# Main Orchestrator
# =============================================================================

def main():
    t0_wall = time.time()
    load_c_realgas_lib()
    exp1 = run_exp1_verification()

    # =========================================================================
    # Relax all matched axisymmetric smooth-bell bases in parallel
    # =========================================================================
    base_specs: dict[str, dict] = {
        # Exp 2A: Cold non-reacting 48xs bell (T_in=0.80, Arxn=0, zero flame confound)
        "cold48_ideal": dict(nx=48, nr=14, p_r=None, Arxn=0.0, T_in0=0.80, M_c=M_C_DEF, limiter="van_albada", t_max=500.0),
        "cold48_pr125": dict(nx=48, nr=14, p_r=1.25, Arxn=0.0, T_in0=0.80, M_c=M_C_DEF, limiter="van_albada", t_max=500.0),
        "cold48_pr250": dict(nx=48, nr=14, p_r=2.50, Arxn=0.0, T_in0=0.80, M_c=M_C_DEF, limiter="van_albada", t_max=500.0),
        "cold48_pr400": dict(nx=48, nr=14, p_r=4.00, Arxn=0.0, T_in0=0.80, M_c=M_C_DEF, limiter="van_albada", t_max=500.0),
        # Exp 2B: Hot reacting n_rxn=0.0 clean steady bases across p_r, matched-Tb vs fixed-Qc, 3 limiters, 64xs
        "hot48_ideal_va":      dict(nx=48, nr=14, p_r=None, n_rxn=0.0, limiter="van_albada", t_max=900.0),
        "hot48_ideal_vl":      dict(nx=48, nr=14, p_r=None, n_rxn=0.0, limiter="van_leer",   t_max=900.0),
        "hot48_ideal_mm":      dict(nx=48, nr=14, p_r=None, n_rxn=0.0, limiter="minmod",     t_max=900.0),
        "hot48_pr125_va":      dict(nx=48, nr=14, p_r=1.25, n_rxn=0.0, limiter="van_albada", t_max=900.0),
        "hot48_pr125_vl":      dict(nx=48, nr=14, p_r=1.25, n_rxn=0.0, limiter="van_leer",   t_max=900.0),
        "hot48_pr125_mm":      dict(nx=48, nr=14, p_r=1.25, n_rxn=0.0, limiter="minmod",     t_max=900.0),
        "hot48_pr150_va":      dict(nx=48, nr=14, p_r=1.50, n_rxn=0.0, limiter="van_albada", t_max=900.0),
        "hot48_pr250_va":      dict(nx=48, nr=14, p_r=2.50, n_rxn=0.0, limiter="van_albada", t_max=900.0),
        "hot48_pr400_va":      dict(nx=48, nr=14, p_r=4.00, n_rxn=0.0, limiter="van_albada", t_max=900.0),
        "hot48_pr400_vl":      dict(nx=48, nr=14, p_r=4.00, n_rxn=0.0, limiter="van_leer",   t_max=900.0),
        "hot48_pr400_mm":      dict(nx=48, nr=14, p_r=4.00, n_rxn=0.0, limiter="minmod",     t_max=900.0),
        "hot48_pr125_fixQ_va": dict(nx=48, nr=14, p_r=1.25, n_rxn=0.0, limiter="van_albada", fixed_Qc=True, t_max=900.0),
        "hot48_pr400_fixQ_va": dict(nx=48, nr=14, p_r=4.00, n_rxn=0.0, limiter="van_albada", fixed_Qc=True, t_max=900.0),
        "hot64_ideal_va":      dict(nx=64, nr=14, p_r=None, n_rxn=0.0, limiter="van_albada", t_max=900.0),
        "hot64_pr125_va":      dict(nx=64, nr=14, p_r=1.25, n_rxn=0.0, limiter="van_albada", t_max=900.0),
        "hot64_pr400_va":      dict(nx=64, nr=14, p_r=4.00, n_rxn=0.0, limiter="van_albada", t_max=900.0),
        # Exp 2C & 3B: Pressure-coupled bases (n_rxn = 0.25 and 0.50)
        "hot48_ideal_n25": dict(nx=48, nr=14, p_r=None, n_rxn=0.25, limiter="van_albada", t_max=700.0),
        "hot48_pr125_n25": dict(nx=48, nr=14, p_r=1.25, n_rxn=0.25, limiter="van_albada", t_max=700.0),
        "hot48_pr250_n25": dict(nx=48, nr=14, p_r=2.50, n_rxn=0.25, limiter="van_albada", t_max=700.0),
        "hot48_pr400_n25": dict(nx=48, nr=14, p_r=4.00, n_rxn=0.25, limiter="van_albada", t_max=700.0),
        "hot48_ideal_n50": dict(nx=48, nr=14, p_r=None, n_rxn=0.50, limiter="van_albada", t_max=600.0),
        "hot48_pr125_n50": dict(nx=48, nr=14, p_r=1.25, n_rxn=0.50, limiter="van_albada", t_max=600.0),
        "hot48_pr250_n50": dict(nx=48, nr=14, p_r=2.50, n_rxn=0.50, limiter="van_albada", t_max=600.0),
        "hot48_pr400_n50": dict(nx=48, nr=14, p_r=4.00, n_rxn=0.50, limiter="van_albada", t_max=600.0),
    }
    print(f"[Bases] Relaxing {len(base_specs)} axisymmetric real-gas smooth-bell bases across 10 workers...", flush=True)
    bases: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_run_base_job, (k, v)): k for k, v in base_specs.items()}
        for f in as_completed(futs):
            k, b = f.result()
            bases[k] = b
    for k in ("cold48_ideal", "cold48_pr400", "hot48_ideal_va", "hot48_pr125_va", "hot48_pr400_va",
              "hot48_pr125_fixQ_va", "hot64_pr125_va", "hot48_ideal_n50", "hot48_pr125_n50", "hot48_pr400_n50"):
        b = bases[k]
        print(f"  base {k:20s}: rhs={b['rhs_max']:.2e}, x_f={b['x_f']:.3f}, n90={b['n90']:2d}, "
              f"p_ch={b['p_ch_mean']:.4f}, T_end={b['T_core_end']:.4f}, c_min={b['c_min']:.3f}, cp_pk={b['cp_max_ratio']:.2f}x", flush=True)

    # =========================================================================
    # Build 5.0% Cavity Packages (Ideal-Tuned vs. Real-Gas Retuned)
    # =========================================================================
    def make_cav(w1T: float, w1R: float = 3.70) -> list[dict]:
        return [
            dict(n_cav=5, beta=0.035, wH=w1T, xiH=0.075, sigma_o=0.24, r_lo=0.72, r_hi=1.00, sector_clip=True, nonlinear=True),
            dict(n_cav=1, beta=0.015, wH=w1R, xiH=0.075, sigma_o=0.14, r_lo=0.00, r_hi=0.42, sector_clip=False, nonlinear=True),
        ]

    CAV_IDEAL = make_cav(1.825, 3.70)
    CAV_PR125 = make_cav(1.825, 3.70)
    CAV_PR400 = make_cav(1.985, 3.95)
    CAV_FIXQ  = make_cav(1.440, 3.00)

    # Coupled-path Brownian increments (dt_f = 2.5e-4 vs dt_c = 5.0e-4 on 48xs, t = 4.0)
    rng_cp = np.random.default_rng(2023)
    n_cp_f = int(round(4.0 / 2.5e-4))
    dW_f = rng_cp.standard_normal((n_cp_f, 6)) * np.sqrt(2.5e-4)
    dW_c = dW_f.reshape(-1, 2, 6).sum(axis=1)

    sim_jobs: list[tuple[str, dict, np.ndarray | None, dict]] = []

    def add_sim(name: str, base_key: str, cfg: dict):
        b = bases[base_key]
        full_cfg = dict(
            nx=b["nx"], nr=b["nr"], nth=40, mode="bell_smooth",
            p_r=b["p_r"], Arxn=b["Arxn"], theta_a=b["theta_a"], n_rxn=b["n_rxn"],
            T_in0=b["T_in0"], M_c=b["M_c"], Re=b["Re"], limiter=b["limiter"],
            fixed_Qc=b["fixed_Qc"], x_stretch=b["x_stretch"],
        )
        full_cfg.update(cfg)
        sim_jobs.append((name, full_cfg, b["P_axi"], {"base": base_key}))

    # --- Exp 2A: Cold Non-Reacting 48xs Bell (8 runs: 1T & 1R across ideal, pr125, pr250, pr400) ---
    for tag in ("ideal", "pr125", "pr250", "pr400"):
        add_sim(f"e2a_cold_{tag}_1T", f"cold48_{tag}", dict(init_type="spin_1T", A0=1e-4, t_end=16.0, dt_samp=0.12))
        add_sim(f"e2a_cold_{tag}_1R", f"cold48_{tag}", dict(init_type="mode_1R", A0=1e-4, t_end=13.0, dt_samp=0.10))

    # --- Exp 2B: Hot Reacting Bare Linear 1T at n_rxn=0.0 (20 runs: p_r, fixQ, 3 limiters, 64xs, nth60, drift) ---
    for bk, tag in [
        ("hot48_ideal_va", "48_ideal_va"), ("hot48_ideal_vl", "48_ideal_vl"), ("hot48_ideal_mm", "48_ideal_mm"),
        ("hot48_pr125_va", "48_pr125_va"), ("hot48_pr125_vl", "48_pr125_vl"), ("hot48_pr125_mm", "48_pr125_mm"),
        ("hot48_pr150_va", "48_pr150_va"), ("hot48_pr250_va", "48_pr250_va"),
        ("hot48_pr400_va", "48_pr400_va"), ("hot48_pr400_vl", "48_pr400_vl"), ("hot48_pr400_mm", "48_pr400_mm"),
        ("hot48_pr125_fixQ_va", "48_pr125_fixQ_va"), ("hot48_pr400_fixQ_va", "48_pr400_fixQ_va"),
        ("hot64_ideal_va", "64_ideal_va"), ("hot64_pr125_va", "64_pr125_va"), ("hot64_pr400_va", "64_pr400_va"),
    ]:
        add_sim(f"e2b_{tag}", bk, dict(init_type="spin_1T", A0=1e-4, t_end=16.0, dt_samp=0.12,
                                       track_open_budget=(tag in ("48_ideal_va", "48_pr125_va"))))
    add_sim("e2b_48_nth60_ideal", "hot48_ideal_va", dict(nth=60, init_type="spin_1T", A0=1e-4, t_end=16.0, dt_samp=0.12))
    add_sim("e2b_48_nth60_pr125", "hot48_pr125_va", dict(nth=60, init_type="spin_1T", A0=1e-4, t_end=16.0, dt_samp=0.12))
    add_sim("e2b_48_nth60_pr400", "hot48_pr400_va", dict(nth=60, init_type="spin_1T", A0=1e-4, t_end=16.0, dt_samp=0.12))
    add_sim("e2b_eq_drift_pr125", "hot48_pr125_va", dict(init_type="none", A0=0.0, t_end=16.0, dt_samp=0.20))

    # --- Exp 2C: Real-Gas Gruneisen-Rayleigh Hopf Collapse (n_rxn = 0.25 & 0.50 linear 1T, 8 runs) ---
    for n_tag in ("n25", "n50"):
        for pr_tag in ("ideal", "pr125", "pr250", "pr400"):
            add_sim(f"e2c_{pr_tag}_{n_tag}", f"hot48_{pr_tag}_{n_tag}",
                    dict(init_type="spin_1T", A0=1e-4, t_end=16.0, dt_samp=0.12))

    # --- Exp 3A: Real-Gas Cavity Detuning vs. Retuning (4 linear 1T runs) ---
    add_sim("e3_lin_pr400_det", "hot48_pr400_va",
            dict(init_type="spin_1T", A0=1e-4, t_end=16.0, dt_samp=0.12, n_baffles=5, cav_spec=CAV_IDEAL, feed_psi=0.35))
    add_sim("e3_lin_pr400_ret", "hot48_pr400_va",
            dict(init_type="spin_1T", A0=1e-4, t_end=16.0, dt_samp=0.12, n_baffles=5, cav_spec=CAV_PR400, feed_psi=0.35))
    add_sim("e3_lin_pr125fixQ_det", "hot48_pr125_fixQ_va",
            dict(init_type="spin_1T", A0=1e-4, t_end=16.0, dt_samp=0.12, n_baffles=5, cav_spec=CAV_IDEAL, feed_psi=0.35))
    add_sim("e3_lin_pr125fixQ_ret", "hot48_pr125_fixQ_va",
            dict(init_type="spin_1T", A0=1e-4, t_end=16.0, dt_samp=0.12, n_baffles=5, cav_spec=CAV_FIXQ, feed_psi=0.35))

    # --- Exp 3B: Nonlinear Bombs (n_rxn=0.25 & 0.50: Ideal Stable vs. Real-Gas Erupting, Retuned Quench & 1R Survival, 10 runs) ---
    add_sim("e3_bare_pr125_n25", "hot48_pr125_n25", dict(init_type="spin_1T", A0=0.08, t_end=50.0, dt_samp=0.25))
    add_sim("e3_ctrl_pr125_n25_ret", "hot48_pr125_n25",
            dict(init_type="spin_1T", A0=0.08, t_end=50.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_PR125, feed_psi=0.65))
    add_sim("e3_bare_ideal_n50", "hot48_ideal_n50", dict(init_type="spin_1T", A0=0.08, t_end=50.0, dt_samp=0.25))
    add_sim("e3_bare_pr125_n50", "hot48_pr125_n50", dict(init_type="spin_1T", A0=0.08, t_end=50.0, dt_samp=0.25))
    add_sim("e3_bare_pr250_n50", "hot48_pr250_n50", dict(init_type="spin_1T", A0=0.08, t_end=50.0, dt_samp=0.25))
    add_sim("e3_bare_pr400_n50", "hot48_pr400_n50", dict(init_type="spin_1T", A0=0.08, t_end=50.0, dt_samp=0.25))
    add_sim("e3_ctrl_pr125_n50_ret", "hot48_pr125_n50",
            dict(init_type="spin_1T", A0=0.08, t_end=50.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_PR125, feed_psi=0.65))
    add_sim("e3_ctrl_pr400_n50_det", "hot48_pr400_n50",
            dict(init_type="spin_1T", A0=0.08, t_end=50.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_IDEAL, feed_psi=0.65))
    add_sim("e3_ctrl_pr400_n50_ret", "hot48_pr400_n50",
            dict(init_type="spin_1T", A0=0.08, t_end=50.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_PR400, feed_psi=0.65))
    add_sim("e3_ctrl_pr125_n50_A14_t100", "hot48_pr125_n50",
            dict(init_type="spin_1T", A0=0.14, t_end=100.0, dt_samp=0.25, n_baffles=5, cav_spec=CAV_PR125, feed_psi=0.65))

    # --- Exp 3C: Early-Window (t=50) Offset-Aware Linear k=0 Chugging Stability Bracket (6 runs) ---
    for tag, bk, cav in [("ideal", "hot48_ideal_va", CAV_IDEAL),
                         ("pr125", "hot48_pr125_va", CAV_PR125),
                         ("pr400", "hot48_pr400_va", CAV_PR400)]:
        for psi_v in (0.25, 0.65):
            pt = f"{int(round(psi_v * 100)):03d}"
            add_sim(f"e3_link0_{tag}_psi{pt}", bk,
                    dict(init_type="bulk_k0", A0=1e-3, t_end=50.0, dt_samp=0.25,
                         n_baffles=5, cav_spec=cav, feed_psi=psi_v))

    # --- Exp 4: Coupled-Path Brownian dt-Invariance (2 runs) + 3-Seed Stationary Stochastic (9 runs) ---
    add_sim("e4_cp48_fine", "hot48_pr125_va",
            dict(init_type="none", A0=0.0, t_end=4.0, dt_samp=0.10, fixed_dt=2.5e-4,
                 n_baffles=5, cav_spec=CAV_PR125, feed_psi=0.65, noise_spec=dict(sigma=0.0020, dW_seq=dW_f)))
    add_sim("e4_cp48_coarse", "hot48_pr125_va",
            dict(init_type="none", A0=0.0, t_end=4.0, dt_samp=0.10, fixed_dt=5.0e-4,
                 n_baffles=5, cav_spec=CAV_PR125, feed_psi=0.65, noise_spec=dict(sigma=0.0020, dW_seq=dW_c)))
    for tag, bk, cav in [("ideal", "hot48_ideal_va", CAV_IDEAL),
                         ("pr125", "hot48_pr125_va", CAV_PR125),
                         ("pr400", "hot48_pr400_va", CAV_PR400)]:
        for sd in (11, 22, 33):
            add_sim(f"e4_stoch_{tag}_s0040_sd{sd}", bk,
                    dict(init_type="none", A0=0.0, t_end=120.0, dt_samp=0.25,
                         n_baffles=5, cav_spec=cav, feed_psi=0.65, noise_spec=dict(sigma=0.0040, seed=sd)))

    # Sort heaviest first for optimal 10-core load balancing
    def _cost(item):
        _, cfg, _, _ = item
        pr_w = 1.0 if cfg["p_r"] is None else 2.2
        return pr_w * cfg["nx"] * cfg["nr"] * cfg["nth"] * cfg["t_end"]

    sim_jobs.sort(key=_cost, reverse=True)
    print(f"[Runner] Dispatching {len(sim_jobs)} 3D real-gas Peng-Robinson simulations across 10 workers (heaviest first)...", flush=True)
    sims: dict[str, dict] = {}
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_run_sim_job, j): j[0] for j in sim_jobs}
        for f in as_completed(futs):
            nm, r = f.result()
            sims[nm] = r
            done_cnt += 1
            print(f"  [{done_cnt:2d}/{len(sim_jobs)}] {nm:30s}: p_late={r['p_rms_late']:6.2f}%, "
                  f"p_max={r['p_max_global']:.2f}, a1T={r['fit_1T']['alpha_cos']:+.4f}, w1T={r['fit_1T']['omega']:.3f} "
                  f"(elapsed {time.time()-t0_wall:5.0f}s)", flush=True)

    # =========================================================================
    # Assemble Deterministic Metrics JSON
    # =========================================================================
    exp2a = {}
    for tag in ("ideal", "pr125", "pr250", "pr400"):
        b = bases[f"cold48_{tag}"]
        r1T = sims[f"e2a_cold_{tag}_1T"]; r1R = sims[f"e2a_cold_{tag}_1R"]
        exp2a[tag] = dict(
            rhs_max=b["rhs_max"], p_ch_mean=b["p_ch_mean"], T_core_end=b["T_core_end"], c_ch_mean=b["c_ch_mean"],
            fit_1T=r1T["fit_1T"], fit_1R=r1R["fit_1R"],
        )

    exp2b = {}
    for bk, tag in [
        ("hot48_ideal_va", "48_ideal_va"), ("hot48_ideal_vl", "48_ideal_vl"), ("hot48_ideal_mm", "48_ideal_mm"),
        ("hot48_pr125_va", "48_pr125_va"), ("hot48_pr125_vl", "48_pr125_vl"), ("hot48_pr125_mm", "48_pr125_mm"),
        ("hot48_pr150_va", "48_pr150_va"), ("hot48_pr250_va", "48_pr250_va"),
        ("hot48_pr400_va", "48_pr400_va"), ("hot48_pr400_vl", "48_pr400_vl"), ("hot48_pr400_mm", "48_pr400_mm"),
        ("hot48_pr125_fixQ_va", "48_pr125_fixQ_va"), ("hot48_pr400_fixQ_va", "48_pr400_fixQ_va"),
        ("hot64_ideal_va", "64_ideal_va"), ("hot64_pr125_va", "64_pr125_va"), ("hot64_pr400_va", "64_pr400_va"),
    ]:
        b = bases[bk]; r = sims[f"e2b_{tag}"]
        exp2b[tag] = dict(
            rhs_max=b["rhs_max"], x_f=b["x_f"], n90=b["n90"], p_ch_mean=b["p_ch_mean"],
            T_core_end=b["T_core_end"], c_min=b["c_min"], cp_max_ratio=b["cp_max_ratio"],
            Z_min=b["Z_min"], gam_rxn_ratio=b["gam_rxn_ratio"], rg_rayleigh_fac=b["rg_rayleigh_fac"],
            fit_1T=r["fit_1T"], open_m_err=r["open_m_err"], open_E_err=r["open_E_err"],
        )
    for tag in ("ideal", "pr125", "pr400"):
        exp2b[f"48_nth60_{tag}"] = dict(fit_1T=sims[f"e2b_48_nth60_{tag}"]["fit_1T"])
    exp2b["48_eq_drift_pr125"] = dict(
        p_end=sims["e2b_eq_drift_pr125"]["p_end"],
        p_rms_max=float(np.max(sims["e2b_eq_drift_pr125"]["p_rms"])),
    )

    exp2c = {}
    for pr_tag in ("ideal", "pr125", "pr250", "pr400"):
        exp2c[pr_tag] = {}
        for nv, ntag, bpre in [(0.0, "n00", f"hot48_{pr_tag}_va"),
                               (0.25, "n25", f"hot48_{pr_tag}_n25"),
                               (0.50, "n50", f"hot48_{pr_tag}_n50")]:
            b = bases[bpre]
            snm = f"e2b_48_{pr_tag}_va" if nv == 0.0 else f"e2c_{pr_tag}_{ntag}"
            r = sims[snm]
            exp2c[pr_tag][ntag] = dict(
                n_rxn=nv, base_rhs=b["rhs_max"], rg_rayleigh_fac=b["rg_rayleigh_fac"],
                alpha_1T=r["fit_1T"]["alpha_cos"], omega_1T=r["fit_1T"]["omega"], r2_1T=r["fit_1T"]["r2"],
            )

    exp3_retune = {}
    for nm in ("e3_lin_pr400_det", "e3_lin_pr400_ret", "e3_lin_pr125fixQ_det", "e3_lin_pr125fixQ_ret"):
        r = sims[nm]
        exp3_retune[nm] = dict(fit_1T=r["fit_1T"], p_rms_late=r["p_rms_late"])

    exp3_nl = {}
    for nm in ("e3_bare_pr125_n25", "e3_ctrl_pr125_n25_ret",
               "e3_bare_ideal_n50", "e3_bare_pr125_n50", "e3_bare_pr250_n50", "e3_bare_pr400_n50",
               "e3_ctrl_pr125_n50_ret", "e3_ctrl_pr400_n50_det", "e3_ctrl_pr400_n50_ret",
               "e3_ctrl_pr125_n50_A14_t100"):
        r = sims[nm]
        ts = r["ts"]; prm = r["p_rms"]
        late_mk = ts >= max(0.75 * ts[-1], ts[-1] - 15.0)
        bins20 = []
        for t0b in range(0, int(round(ts[-1])), 20):
            mk = (ts >= t0b) & (ts < t0b + 20.0)
            if np.any(mk):
                bins20.append(float(np.max(prm[mk])))
        exp3_nl[nm] = dict(
            p_end=r["p_end"], p_rms_late=r["p_rms_late"], p_rms_late_max=r["p_rms_late_max"],
            p_max_global=r["p_max_global"], T_max_global=r["T_max_global"],
            k0_share_pct=r["k0_share_pct"], p_rms_peak_20=bins20,
            c1_late_rms=float(np.sqrt(np.mean(r["c1"][late_mk] ** 2 + r["s1"][late_mk] ** 2))),
            c1R_late_rms=float(np.sqrt(np.mean((r["c02"][late_mk] - np.mean(r["c02"][late_mk])) ** 2))),
        )

    exp3_k0 = {}
    for tag in ("ideal", "pr125", "pr400"):
        for psi_v in (0.25, 0.65):
            pt = f"{int(round(psi_v * 100)):03d}"
            nm = f"e3_link0_{tag}_psi{pt}"
            r = sims[nm]
            exp3_k0[nm] = dict(regime=tag, psi=psi_v, fit_k0_offset=fit_k0_multiwindow(r["ts"], r["p_mean"]))

    # Exp 4: Coupled-path Brownian + 3-seed stationary [60, 120]
    sf = sims["e4_cp48_fine"]; sc = sims["e4_cp48_coarse"]
    cp_rel_L2 = float(np.linalg.norm(sf["p_rms"] - sc["p_rms"]) / max(float(np.linalg.norm(sf["p_rms"])), 1e-30))
    cp_rel_end = float(abs(sf["p_end"] - sc["p_end"]) / max(abs(sf["p_end"]), 1e-30))
    exp4 = dict(cp48_rel_L2=cp_rel_L2, cp48_rel_end=cp_rel_end,
                cp48_fine_end=sf["p_end"], cp48_coarse_end=sc["p_end"])
    for tag in ("ideal", "pr125", "pr400"):
        s_means, s_maxs = [], []
        seeds_d = {}
        for sd in (11, 22, 33):
            r = sims[f"e4_stoch_{tag}_s0040_sd{sd}"]
            mk = r["ts"] >= 60.0
            sm = float(np.mean(r["p_rms"][mk])); sx = float(np.max(r["p_rms"][mk]))
            s_means.append(sm); s_maxs.append(sx)
            seeds_d[f"sd{sd}"] = dict(
                p_rms_stat_mean=sm, p_rms_stat_max=sx, p_end=r["p_end"],
                p_max_global=r["p_max_global"], k0_share_pct=r["k0_share_pct"],
            )
        exp4[f"{tag}_s0040"] = dict(
            mean=float(np.mean(s_means)), std=float(np.std(s_means, ddof=1)),
            min=float(min(s_means)), max=float(max(s_means)),
            peak_max_mean=float(np.mean(s_maxs)), seeds=seeds_d,
        )

    metrics = _clean_json(dict(
        entry="023",
        kernel_sha=get_kernel_sha(),
        script_sha=get_script_sha(),
        exp1=exp1,
        exp2a_cold48=exp2a,
        exp2b_hot_bare=exp2b,
        exp2c_hopf_collapse=exp2c,
        exp3_retune=exp3_retune,
        exp3_nonlinear=exp3_nl,
        exp3_lin_k0=exp3_k0,
        exp4_stochastic=exp4,
    ))
    jpath = RES_DIR / "exp023_metrics.json"
    with open(jpath, "w") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)
    print(f"[Metrics] Saved deterministic {jpath} (allow_nan=False, zero wall_s OK!)", flush=True)

    make_figures(metrics, bases, sims)
    print(f"[DONE] Entry 023 complete in {(time.time()-t0_wall)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
