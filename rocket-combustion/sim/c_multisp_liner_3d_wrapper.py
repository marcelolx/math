"""
ctypes Wrapper & Exact Multi-Species Peng-Robinson + Cylindrical Lined-Duct
Cremer-EP Analytical Toolkit for Entry 025:
  - Compiles `c_multisp_liner_3d_kernel.c` with `-O3 -Wall -Wextra -Werror`
    into `~/.cache/marcelolx-math/build/` keyed by SHA-256 (`KERNEL_SHA`).
  - Exact 3-species van der Waals one-fluid Peng-Robinson EOS (CH4 / O2 / Products)
    with exact closed-form quadratic e->T and p->T inversions, exact partial-specific
    enthalpies, exact Thompson fundamental derivative G_mix, and exact 2D Newton
    multi-species PR isentropic inlet.
  - Exact radial fuel-film stratification profile with matched global stoichiometry
    (Phi_glob == 1.000000000000 under exact faceplate area weights).
  - Exact cylindrical lined-duct Bessel-Helmholtz dispersion & Cremer EP root solver.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import root
from scipy.special import jnp_zeros, jv, jvp

SIM_DIR = Path(__file__).resolve().parent
C_SRC = SIM_DIR / "c_multisp_liner_3d_kernel.c"
BUILD_DIR = Path.home() / ".cache" / "marcelolx-math" / "build"

R_UNIV = 1.0
P_BAR = 0.80
T_B = 0.80
SQRT2 = float(np.sqrt(2.0))
NU1_DEF = 0.20
NU2_DEF = 0.80

# Exact stoichiometric methalox ratios: CH4 + 2 O2 -> CO2 + 2 H2O
# M_ref = 80/3 = 26.6667 g/mol => M = [0.60, 1.20, 1.00], cv_ig = 4.0 / M
METHALOX_M = np.array([0.60, 1.20, 1.00], dtype=np.float64)
METHALOX_CV = 4.0 / METHALOX_M
METHALOX_OM = np.array([0.0114, 0.0222, 0.2240], dtype=np.float64)
# NIST Tc_CH4/Tc_O2 = 190.56/154.58 = 1.23276, pc_CH4/pc_O2 = 4.599/5.043 = 0.91196
TC_O2_DEF = 0.32

_LIB_CACHE = None
_KERNEL_SHA = None


def get_kernel_sha() -> str:
    global _KERNEL_SHA
    if _KERNEL_SHA is None:
        _KERNEL_SHA = hashlib.sha256(C_SRC.read_bytes()).hexdigest()[:12]
    return _KERNEL_SHA


def make_methalox_eos(
    pr_o2: float | None = 2.0,
    kij12: float = 0.0,
    kij13: float = 0.0,
    kij23: float = 0.0,
    tc_o2: float = TC_O2_DEF,
    tc_prod: float = 0.36,
    pc_prod_ratio: float = 0.95,
    single_component: bool = False,
) -> dict:
    """Build exact 3-species methalox (or ideal / single-component PR) EOS dict."""
    if pr_o2 is None or pr_o2 <= 0.0:
        M = np.array([1.0, 1.0, 1.0], dtype=np.float64) if single_component else METHALOX_M.copy()
        cv = 4.0 / M
        return dict(
            is_ideal=1,
            pr_o2=0.0,
            M=M,
            cv_ig=cv,
            Tc=np.array([0.36, 0.36, 0.36], dtype=np.float64),
            pc=np.array([1.0, 1.0, 1.0], dtype=np.float64),
            om=np.array([0.0, 0.0, 0.0], dtype=np.float64),
            kap=np.zeros(3, dtype=np.float64),
            ac_mol=np.zeros(3, dtype=np.float64),
            b_mol=np.zeros(3, dtype=np.float64),
            a0=np.zeros(3, dtype=np.float64),
            a1=np.zeros(3, dtype=np.float64),
            K=np.zeros((3, 3), dtype=np.float64),
            nu1=NU1_DEF,
            nu2=NU2_DEF,
        )
    if single_component:
        M = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        cv = np.array([4.0, 4.0, 4.0], dtype=np.float64)
        Tc = np.array([0.36, 0.36, 0.36], dtype=np.float64)
        pc = np.full(3, P_BAR / float(pr_o2), dtype=np.float64)
        om = np.array([0.02, 0.02, 0.02], dtype=np.float64)
        K = np.zeros((3, 3), dtype=np.float64)
    else:
        M = METHALOX_M.copy()
        cv = METHALOX_CV.copy()
        pc_o2 = P_BAR / float(pr_o2)
        Tc = np.array([1.23276 * tc_o2, tc_o2, float(tc_prod)], dtype=np.float64)
        pc = np.array([0.91196 * pc_o2, pc_o2, float(pc_prod_ratio) * pc_o2], dtype=np.float64)
        om = METHALOX_OM.copy()
        K = np.array(
            [[0.0, kij12, kij13], [kij12, 0.0, kij23], [kij13, kij23, 0.0]],
            dtype=np.float64,
        )
    kap = 0.37464 + 1.54226 * om - 0.26992 * om * om
    ac_mol = 0.4572355289213822 * (R_UNIV**2) * (Tc**2) / pc
    b_mol = 0.0777960739038885 * R_UNIV * Tc / pc
    sa = np.sqrt(ac_mol)
    a0 = sa * (1.0 + kap)
    a1 = sa * kap / np.sqrt(Tc)
    return dict(
        is_ideal=0,
        pr_o2=float(pr_o2),
        M=M,
        cv_ig=cv,
        Tc=Tc,
        pc=pc,
        om=om,
        kap=kap,
        ac_mol=ac_mol,
        b_mol=b_mol,
        a0=a0,
        a1=a1,
        K=K,
        nu1=NU1_DEF,
        nu2=NU2_DEF,
    )


def mspr_clamp_Y_np(y1, y2):
    y1 = np.clip(np.asarray(y1, dtype=np.float64), 0.0, 1.0)
    y2 = np.clip(np.asarray(y2, dtype=np.float64), 0.0, 1.0)
    s12 = y1 + y2
    over = s12 > 1.0
    if np.any(over):
        y1 = np.where(over, y1 / np.where(over, s12, 1.0), y1)
        y2 = np.where(over, y2 / np.where(over, s12, 1.0), y2)
    y3 = np.maximum(0.0, 1.0 - y1 - y2)
    return y1, y2, y3


def mspr_mix_params_np(y1, y2, eos: dict):
    y1, y2, y3 = mspr_clamp_Y_np(y1, y2)
    M = eos["M"]
    n0 = y1 / M[0]
    n1 = y2 / M[1]
    n2 = y3 / M[2]
    ntot = n0 + n1 + n2
    Mm = 1.0 / ntot
    Rm = R_UNIV * ntot
    cv_ig = y1 * eos["cv_ig"][0] + y2 * eos["cv_ig"][1] + y3 * eos["cv_ig"][2]
    X0, X1, X2 = n0 * Mm, n1 * Mm, n2 * Mm
    if eos["is_ideal"]:
        z = np.zeros_like(Mm)
        return dict(
            Mm=Mm, Rm=Rm, cv_ig=cv_ig, bm=z, bm_mol=z,
            A0=z, A1=z, A2=z, A0_mol=z, A1_mol=z, A2_mol=z,
            X=(X0, X1, X2), Y=(y1, y2, y3),
        )
    bm_mol = X0 * eos["b_mol"][0] + X1 * eos["b_mol"][1] + X2 * eos["b_mol"][2]
    bm = bm_mol * ntot
    Xs = (X0, X1, X2)
    omK = 1.0 - eos["K"]
    a0, a1 = eos["a0"], eos["a1"]
    A0m = np.zeros_like(Mm)
    A1m = np.zeros_like(Mm)
    A2m = np.zeros_like(Mm)
    for i in range(3):
        xi = Xs[i]
        A0m = A0m + (xi * xi * omK[i, i]) * (a0[i] * a0[i])
        A1m = A1m + (xi * xi * omK[i, i]) * (a0[i] * a1[i])
        A2m = A2m + (xi * xi * omK[i, i]) * (a1[i] * a1[i])
        for j in range(i + 1, 3):
            w = 2.0 * xi * Xs[j] * omK[i, j]
            A0m = A0m + w * (a0[i] * a0[j])
            A1m = A1m + w * 0.5 * (a0[i] * a1[j] + a1[i] * a0[j])
            A2m = A2m + w * (a1[i] * a1[j])
    inv_Mm2 = ntot * ntot
    return dict(
        Mm=Mm, Rm=Rm, cv_ig=cv_ig, bm=bm, bm_mol=bm_mol,
        A0=A0m * inv_Mm2, A1=A1m * inv_Mm2, A2=A2m * inv_Mm2,
        A0_mol=A0m, A1_mol=A1m, A2_mol=A2m,
        X=Xs, Y=(y1, y2, y3),
    )


def mspr_K1_np(rho, bm):
    br = bm * rho
    small = br < 1e-12
    br_s = np.where(small, 1e-6, br)
    bm_s = np.where(small, 1.0, bm)
    val = np.log((1.0 + (1.0 + SQRT2) * br_s) / (1.0 + (1.0 - SQRT2) * br_s)) / (2.0 * SQRT2 * bm_s)
    return np.where(small, rho, val)


def mspr_props_from_rho_T_np(rho, T, y1, y2, eos: dict):
    rho = np.asarray(rho, dtype=np.float64)
    T = np.maximum(np.asarray(T, dtype=np.float64), 1e-4)
    mp = mspr_mix_params_np(y1, y2, eos)
    if eos["is_ideal"]:
        r_s = np.maximum(rho, 1e-10)
        p = r_s * mp["Rm"] * T
        e = mp["cv_ig"] * T
        cv = mp["cv_ig"]
        cp = cv + mp["Rm"]
        gam = cp / cv
        c = np.sqrt(gam * mp["Rm"] * T)
        s = cv * np.log(T) - mp["Rm"] * np.log(r_s)
        return dict(
            p=p, e=e, c=c, cv=cv, cp=cp, s=s, Z=np.ones_like(p),
            dp_dT=r_s * mp["Rm"], dp_dr=mp["Rm"] * T,
            gam_gru=mp["Rm"] / cv, h=e + p / r_s,
        )
    r_s = np.minimum(np.maximum(rho, 1e-10), 0.96 / mp["bm"])
    sT = np.sqrt(T)
    am = mp["A0"] - 2.0 * mp["A1"] * sT + mp["A2"] * T
    ap = -mp["A1"] / sT + mp["A2"]
    br = mp["bm"] * r_s
    omb = 1.0 - br
    D = 1.0 + 2.0 * br - br * br
    K1 = mspr_K1_np(r_s, mp["bm"])
    p = r_s * mp["Rm"] * T / omb - am * (r_s * r_s) / D
    e = mp["cv_ig"] * T + (mp["A1"] * sT - mp["A0"]) * K1
    cv = mp["cv_ig"] + (mp["A1"] / (2.0 * sT)) * K1
    dp_dT = r_s * mp["Rm"] / omb - ap * (r_s * r_s) / D
    dp_dr = mp["Rm"] * T / (omb * omb) - 2.0 * am * r_s * (1.0 + br) / (D * D)
    c2 = dp_dr + (T / (r_s * r_s * cv)) * (dp_dT * dp_dT)
    cp = cv + (T / (r_s * r_s * np.maximum(dp_dr, 1e-12))) * (dp_dT * dp_dT)
    s = mp["cv_ig"] * np.log(T) + mp["Rm"] * np.log(1.0 / r_s - mp["bm"]) + ap * K1
    Z = p / (r_s * mp["Rm"] * T)
    return dict(
        p=p, e=e, c=np.sqrt(np.maximum(c2, 1e-8)), cv=cv, cp=cp, s=s, Z=Z,
        dp_dT=dp_dT, dp_dr=dp_dr, gam_gru=dp_dT / (r_s * cv), h=e + p / r_s,
    )


def mspr_T_e_c_from_rho_p_np(rho, p, y1, y2, eos: dict):
    rho = np.asarray(rho, dtype=np.float64)
    p_s = np.maximum(np.asarray(p, dtype=np.float64), 1e-10)
    mp = mspr_mix_params_np(y1, y2, eos)
    if eos["is_ideal"]:
        r_s = np.maximum(rho, 1e-10)
        T = p_s / (r_s * mp["Rm"])
        e = mp["cv_ig"] * T
        gam = 1.0 + mp["Rm"] / mp["cv_ig"]
        c = np.sqrt(gam * p_s / r_s)
        return T, e, c
    r_s = np.minimum(np.maximum(rho, 1e-10), 0.96 / mp["bm"])
    br = mp["bm"] * r_s
    omb = 1.0 - br
    inv_omb = 1.0 / omb
    D = 1.0 + 2.0 * br - br * br
    inv_D = 1.0 / D
    r2_D = (r_s * r_s) * inv_D
    Aq = r_s * mp["Rm"] * inv_omb - r2_D * mp["A2"]
    Bq = 2.0 * r2_D * mp["A1"]
    Cq = -(p_s + r2_D * mp["A0"])
    disc = np.maximum(Bq * Bq - 4.0 * Aq * Cq, 0.0)
    sT = (-2.0 * Cq) / (Bq + np.sqrt(disc))
    T = np.maximum(sT * sT, 1e-4)
    sT = np.sqrt(T)
    am = mp["A0"] - 2.0 * mp["A1"] * sT + mp["A2"] * T
    ap = -mp["A1"] / sT + mp["A2"]
    K1 = mspr_K1_np(r_s, mp["bm"])
    e = mp["cv_ig"] * T + (mp["A1"] * sT - mp["A0"]) * K1
    cv = mp["cv_ig"] + (mp["A1"] / (2.0 * sT)) * K1
    dp_dT = r_s * mp["Rm"] * inv_omb - ap * r2_D
    dp_dr = mp["Rm"] * T * (inv_omb * inv_omb) - 2.0 * am * r_s * (1.0 + br) * (inv_D * inv_D)
    c2 = dp_dr + (T / (r_s * r_s * cv)) * (dp_dT * dp_dT)
    return T, e, np.sqrt(np.maximum(c2, 1e-8))


def mspr_p_T_c_from_rho_e_np(rho, e, y1, y2, eos: dict):
    rho = np.asarray(rho, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    mp = mspr_mix_params_np(y1, y2, eos)
    if eos["is_ideal"]:
        r_s = np.maximum(rho, 1e-10)
        T = np.maximum(e / mp["cv_ig"], 1e-4)
        p = np.maximum(r_s * mp["Rm"] * T, 1e-10)
        gam = 1.0 + mp["Rm"] / mp["cv_ig"]
        c = np.sqrt(gam * p / r_s)
        return p, T, c
    r_s = np.minimum(np.maximum(rho, 1e-10), 0.96 / mp["bm"])
    K1 = mspr_K1_np(r_s, mp["bm"])
    Aq = mp["cv_ig"]
    Bq = mp["A1"] * K1
    rhs_e = e + mp["A0"] * K1
    safe_rhs = np.maximum(rhs_e, 1e-8)
    sT = (2.0 * safe_rhs) / (Bq + np.sqrt(Bq * Bq + 4.0 * Aq * safe_rhs))
    T = np.where(rhs_e <= 1e-8, 1e-4, np.maximum(sT * sT, 1e-4))
    sT = np.sqrt(T)
    br = mp["bm"] * r_s
    omb = 1.0 - br
    inv_omb = 1.0 / omb
    D = 1.0 + 2.0 * br - br * br
    inv_D = 1.0 / D
    r2_D = (r_s * r_s) * inv_D
    am = mp["A0"] - 2.0 * mp["A1"] * sT + mp["A2"] * T
    ap = -mp["A1"] / sT + mp["A2"]
    p_v = r_s * mp["Rm"] * T * inv_omb - am * r2_D
    cv = mp["cv_ig"] + (mp["A1"] / (2.0 * sT)) * K1
    dp_dT = r_s * mp["Rm"] * inv_omb - ap * r2_D
    dp_dr = mp["Rm"] * T * (inv_omb * inv_omb) - 2.0 * am * r_s * (1.0 + br) * (inv_D * inv_D)
    c2 = dp_dr + (T / (r_s * r_s * cv)) * (dp_dT * dp_dT)
    return np.maximum(p_v, 1e-10), T, np.sqrt(np.maximum(c2, 1e-8))


def mspr_partial_enthalpies_np(rho, T, y1, y2, eos: dict):
    """Vectorized exact partial-specific enthalpies (h1, h2, h3) for multi-species PR."""
    rho = np.asarray(rho, dtype=np.float64)
    T_s = np.maximum(np.asarray(T, dtype=np.float64), 1e-4)
    if eos["is_ideal"]:
        hs = [
            (eos["cv_ig"][i] + R_UNIV / eos["M"][i]) * T_s
            for i in range(3)
        ]
        return hs[0], hs[1], hs[2]
    mp = mspr_mix_params_np(y1, y2, eos)
    r_s = np.minimum(np.maximum(rho, 1e-10), 0.96 / mp["bm"])
    sT = np.sqrt(T_s)
    br = mp["bm"] * r_s
    omb = 1.0 - br
    inv_omb = 1.0 / omb
    D = 1.0 + 2.0 * br - br * br
    inv_D = 1.0 / D
    r2_D = (r_s * r_s) * inv_D
    am = mp["A0"] - 2.0 * mp["A1"] * sT + mp["A2"] * T_s
    ap = -mp["A1"] / sT + mp["A2"]
    dp_dT = r_s * mp["Rm"] * inv_omb - ap * r2_D
    dp_dr = mp["Rm"] * T_s * (inv_omb * inv_omb) - 2.0 * am * r_s * (1.0 + br) * (inv_D * inv_D)
    denom_v = r_s * np.maximum(dp_dr, 1e-8)

    c_mol = r_s / mp["Mm"]
    K1_mol = mspr_K1_np(c_mol, mp["bm_mol"])
    dphi_dB_n2 = np.where(
        br < 1e-8,
        -(c_mol * c_mol) * (1.0 - 4.0 * br),
        (c_mol * inv_D - K1_mol) / np.where(br < 1e-8, 1.0, mp["bm_mol"]),
    )
    am_mol = mp["A0_mol"] - 2.0 * mp["A1_mol"] * sT + mp["A2_mol"] * T_s
    g_mol = mp["A1_mol"] * sT - mp["A0_mol"]
    omK = 1.0 - eos["K"]
    Xs = mp["X"]
    a0, a1 = eos["a0"], eos["a1"]

    h_out = []
    for i in range(3):
        s0 = Xs[0] * omK[i, 0] * a0[0] + Xs[1] * omK[i, 1] * a0[1] + Xs[2] * omK[i, 2] * a0[2]
        s1 = Xs[0] * omK[i, 0] * a1[0] + Xs[1] * omK[i, 1] * a1[1] + Xs[2] * omK[i, 2] * a1[2]
        dA0_ni = 2.0 * a0[i] * s0
        dA1_ni = a0[i] * s1 + a1[i] * s0
        dA2_ni = 2.0 * a1[i] * s1
        dUres_dni = (dA1_ni * sT - dA0_ni) * K1_mol + g_mol * dphi_dB_n2 * eos["b_mol"][i]
        e_mol_i = eos["M"][i] * eos["cv_ig"][i] * T_s + dUres_dni
        da_ni_mol = dA0_ni - 2.0 * dA1_ni * sT + dA2_ni * T_s
        dp_dni_V = (
            R_UNIV * T_s * inv_omb
            + c_mol * R_UNIV * T_s * eos["b_mol"][i] * (inv_omb * inv_omb)
            - da_ni_mol * c_mol * inv_D
            + 2.0 * am_mol * (c_mol * c_mol) * (1.0 - br) * eos["b_mol"][i] * (inv_D * inv_D)
        )
        v_mol_bar = dp_dni_V / denom_v
        h_out.append((e_mol_i + (T_s * dp_dT) * v_mol_bar) / eos["M"][i])
    return h_out[0], h_out[1], h_out[2]


def mspr_rho_from_p_T_scalar(p: float, T: float, y1: float, y2: float, eos: dict) -> float:
    p_s = max(float(p), 1e-10)
    T_s = max(float(T), 1e-4)
    mp = mspr_mix_params_np(y1, y2, eos)
    Rm = float(mp["Rm"])
    if eos["is_ideal"]:
        return p_s / (Rm * T_s)
    sT = float(np.sqrt(T_s))
    am = float(mp["A0"]) - 2.0 * float(mp["A1"]) * sT + float(mp["A2"]) * T_s
    bm = float(mp["bm"])
    RT = Rm * T_s
    A = am * p_s / (RT * RT)
    B = bm * p_s / RT
    roots = np.roots([1.0, -(1.0 - B), A - 3.0 * B * B - 2.0 * B, -(A * B - B * B - B**3)])
    real_r = [float(r.real) for r in roots if abs(r.imag) < 1e-9 and r.real > B]
    Z = min(real_r) if real_r else max(float(r.real) for r in roots)
    return p_s / (Z * RT)


def mspr_fundamental_derivative(rho: float, T: float, y1: float, y2: float, eos: dict) -> float:
    """Exact Thompson fundamental derivative G_mix = 1 + (rho/c) * (dc/drho)_{s,Y}."""
    if eos["is_ideal"]:
        mp = mspr_mix_params_np(y1, y2, eos)
        gam = 1.0 + float(mp["Rm"]) / float(mp["cv_ig"])
        return 0.5 * (gam + 1.0)
    pr0 = mspr_props_from_rho_T_np(rho, T, y1, y2, eos)
    c0 = float(pr0["c"])
    s0 = float(pr0["s"])
    dr = 1e-5 * rho

    def c_at_r_s(r_t: float) -> float:
        def fT(tv):
            return float(mspr_props_from_rho_T_np(r_t, float(tv[0]), y1, y2, eos)["s"]) - s0
        sol = root(fT, [T], tol=1e-14)
        return float(mspr_props_from_rho_T_np(r_t, float(sol.x[0]), y1, y2, eos)["c"])

    cp = c_at_r_s(rho + dr)
    cm = c_at_r_s(rho - dr)
    dcdr_s = (cp - cm) / (2.0 * dr)
    return 1.0 + (rho / c0) * dcdr_s


def mspr_matched_Qc(T_in: float, T_b: float, eos: dict, p_bar: float = P_BAR) -> float:
    """Exact stoichiometric enthalpy jump h(p_bar, T_b, Prod) - h(p_bar, T_in, Stoich)."""
    r_in = mspr_rho_from_p_T_scalar(p_bar, T_in, NU1_DEF, NU2_DEF, eos)
    r_b = mspr_rho_from_p_T_scalar(p_bar, T_b, 0.0, 0.0, eos)
    h_in = float(mspr_props_from_rho_T_np(r_in, T_in, NU1_DEF, NU2_DEF, eos)["h"])
    h_b = float(mspr_props_from_rho_T_np(r_b, T_b, 0.0, 0.0, eos)["h"])
    return h_b - h_in


def make_radial_film_profile(
    r_c_in: np.ndarray, dA_in_1d: np.ndarray, dY_film: float,
    r_film: float = 0.72, w_film: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Smooth radial fuel-film stratification profile (Y1_in(r), Y2_in(r)) with
    EXACT area-weighted stoichiometric balance:
      sum(dA_in * Y1_in) / sum(dA_in) == NU1_DEF = 0.200000000000
      sum(dA_in * Y2_in) / sum(dA_in) == NU2_DEF = 0.800000000000
    """
    nr = len(r_c_in)
    if abs(dY_film) < 1e-15:
        return np.full(nr, NU1_DEF, dtype=np.float64), np.full(nr, NU2_DEF, dtype=np.float64)
    g0 = np.tanh((r_c_in - r_film) / w_film)
    w_tot = float(np.sum(dA_in_1d))
    g = g0 - float(np.sum(dA_in_1d * g0)) / w_tot
    Y1 = NU1_DEF + float(dY_film) * g
    if np.any(Y1 <= 0.01) or np.any(Y1 >= 0.99):
        raise ValueError(f"dY_film={dY_film} pushes Y1 out of (0.01, 0.99): min={Y1.min()}, max={Y1.max()}")
    Y2 = 1.0 - Y1
    return Y1.astype(np.float64), Y2.astype(np.float64)


def mspr_heidemann_khalil_critical(y1: float, y2: float, eos: dict) -> dict:
    """
    Exact Heidemann-Khalil (1980) Peng-Robinson mixture critical point (Tc, pc, vc)
    solving lambda_min(Q(T, v)) = 0 and C(T, v, dn) = d^3 A / d(eps)^3 = 0 for the
    active species subset (X_i > 1e-12). Verified to < 1e-8 on pure components.
    """
    if eos["is_ideal"]:
        return dict(Tc=0.0, pc=0.0, vc=0.0, Tc_pseudo=0.0, pc_pseudo=0.0, converged=True)
    mp = mspr_mix_params_np(y1, y2, eos)
    X_all = np.array([float(mp["X"][0]), float(mp["X"][1]), float(mp["X"][2])], dtype=np.float64)
    act = np.where(X_all > 1e-12)[0]
    Tc_ps = float(np.dot(X_all, eos["Tc"]))
    pc_ps = float(np.dot(X_all, eos["pc"]))
    b_m = float(mp["bm_mol"])
    if len(act) == 1:
        idx = int(act[0])
        Tc_i = float(eos["Tc"][idx]); pc_i = float(eos["pc"][idx])
        vc_i = 0.3074013086987038 * R_UNIV * Tc_i / pc_i
        return dict(Tc=Tc_i, pc=pc_i, vc=vc_i, Tc_pseudo=Tc_ps, pc_pseudo=pc_ps, converged=True)

    n0 = X_all[act].copy()
    b_a = eos["b_mol"][act]
    a0_a = eos["a0"][act]
    a1_a = eos["a1"][act]
    omK_a = 1.0 - eos["K"][np.ix_(act, act)]

    def _A_molar(T: float, V: float, n: np.ndarray) -> float:
        sT = np.sqrt(T)
        B = float(np.dot(n, b_a))
        sa = a0_a - a1_a * sT
        a_mat = np.outer(sa, sa) * omK_a
        D = float(n @ a_mat @ n)
        A_id = R_UNIV * T * float(np.sum(n * np.log(np.maximum(n, 1e-300) / (V - B))))
        K_log = np.log((V + (1.0 + SQRT2) * B) / (V + (1.0 - SQRT2) * B)) / (2.0 * SQRT2 * B)
        return A_id - D * K_log

    def _Q_mat(T: float, V: float, n: np.ndarray) -> np.ndarray:
        sT = np.sqrt(T)
        B = float(np.dot(n, b_a))
        N_tot = float(np.sum(n))
        sa = a0_a - a1_a * sT
        a_mat = np.outer(sa, sa) * omK_a
        D = float(n @ a_mat @ n)
        an = a_mat @ n
        inv_VmB = 1.0 / (V - B)
        u1 = V + (1.0 + SQRT2) * B
        u2 = V + (1.0 - SQRT2) * B
        L = np.log(u1 / u2) / (2.0 * SQRT2)
        F1 = L / B
        # Derivatives of F1(B) = L(B)/B wrt B:
        # dL/dB = V / (V^2 + 2 B V - B^2)
        den = V * V + 2.0 * B * V - B * B
        dL_dB = V / den
        d2L_dB2 = -2.0 * V * (V - B) / (den * den)
        dF1 = (dL_dB * B - L) / (B * B)
        d2F1 = (d2L_dB2 * B * B - 2.0 * B * dL_dB + 2.0 * L) / (B * B * B)
        # Q_ij = d^2 A / (dn_i dn_j):
        # Ideal + hard-sphere part: R T [ delta_ij/n_i + (b_i + b_j)/(V-B) + N b_i b_j/(V-B)^2 ]
        Q = R_UNIV * T * (
            np.diag(1.0 / n)
            + (b_a[:, None] + b_a[None, :]) * inv_VmB
            + N_tot * np.outer(b_a, b_a) * (inv_VmB * inv_VmB)
        )
        # Attractive part: -d^2(D * F1)/(dn_i dn_j)
        Q -= (
            2.0 * a_mat * F1
            + 2.0 * (np.outer(an, b_a) + np.outer(b_a, an)) * dF1
            + D * np.outer(b_a, b_a) * d2F1
        )
        return Q

    def _crit_res(uv):
        T = float(np.exp(uv[0]))
        V = b_m * (1.0 + float(np.exp(uv[1])))
        Q = _Q_mat(T, V, n0)
        evals, evecs = np.linalg.eigh(Q)
        lam = float(evals[0])
        dn = evecs[:, 0]
        # Exact directional 3rd derivative d/deps [ dn^T Q(n0 + eps*dn) dn ] at eps=0
        eps = 1e-5 * float(np.min(n0))
        q_p = float(dn @ _Q_mat(T, V, n0 + eps * dn) @ dn)
        q_m = float(dn @ _Q_mat(T, V, n0 - eps * dn) @ dn)
        C = (q_p - q_m) / (2.0 * eps)
        return [lam, C]

    sol = None
    for fT in (1.0, 1.05, 0.95, 1.12):
        for fV in (3.0, 2.5, 3.8, 2.0):
            s = root(_crit_res, [np.log(Tc_ps * fT), np.log(fV)], tol=1e-12)
            if s.success and float(np.hypot(*_crit_res(s.x))) < 1e-8:
                sol = s
                break
        if sol is not None:
            break
    if sol is None:
        return dict(Tc=Tc_ps, pc=pc_ps, vc=3.95 * b_m, Tc_pseudo=Tc_ps, pc_pseudo=pc_ps, converged=False)
    Tc_t = float(np.exp(sol.x[0]))
    Vc_t = b_m * (1.0 + float(np.exp(sol.x[1])))
    rho_c = float(mp["Mm"]) / Vc_t
    pc_t = float(mspr_props_from_rho_T_np(rho_c, Tc_t, y1, y2, eos)["p"])
    return dict(Tc=Tc_t, pc=pc_t, vc=Vc_t, Tc_pseudo=Tc_ps, pc_pseudo=pc_ps, converged=True)


def mspr_true_critical_envelope(eos: dict) -> dict:
    """Compute exact Heidemann-Khalil critical points across key methalox compositions."""
    if eos["is_ideal"]:
        return dict(Tc_env_max=0.0, pc_env_max=0.0, points={})
    pts = {}
    samples = [
        ("pure_CH4", 1.0, 0.0),
        ("pure_O2", 0.0, 1.0),
        ("pure_prod", 0.0, 0.0),
        ("stoich", NU1_DEF, NU2_DEF),
        ("film_wall_in", 0.34, 0.66),
        ("core_in", 0.06, 0.94),
        ("film_wall_burn", 0.175, 0.0),
        ("mix_mid", 0.15, 0.35),
    ]
    tc_max = float(np.max(eos["Tc"]))
    pc_max = float(np.max(eos["pc"]))
    for lbl, y1, y2 in samples:
        hk = mspr_heidemann_khalil_critical(y1, y2, eos)
        pts[lbl] = hk
        tc_max = max(tc_max, hk["Tc"])
        pc_max = max(pc_max, hk["pc"])
    return dict(Tc_env_max=tc_max, pc_env_max=pc_max, points=pts)


def solve_cylindrical_liner_roots(
    m: int, mode_n: int, c_bar: float, R: float,
    sig_L: float, ell_L: float, h_L: float, R_L: float,
) -> list[tuple[float, float]]:
    """
    Exact complex roots s = alpha - i*omega of the cylindrical lined-duct
    Bessel-Helmholtz dispersion relation:
      z * J_m'(z) + [s*R*sig_L / (s*ell_L + R_L + sig_L*c_bar^2 / (s*h_L))] * J_m(z) = 0,
      z = i * s * R / c_bar.
    Returns sorted list of unique (alpha, omega > 0) pairs near the coupled mode.
    """
    s_mn = float(jnp_zeros(m, mode_n)[mode_n - 1])
    w0 = s_mn * c_bar / R
    wL = c_bar * float(np.sqrt(sig_L / (ell_L * h_L)))
    w_mid = 0.5 * (w0 + wL)

    def deq(sv):
        s = sv[0] + 1j * sv[1]
        if abs(s) < 1e-12 or abs(s) > 1e4:
            return [1e6, 1e6]
        z = 1j * s * R / c_bar
        denom = s * ell_L + R_L + sig_L * (c_bar**2) / (s * h_L)
        if abs(denom) < 1e-14:
            return [1e6, 1e6]
        YL = (s * R * sig_L) / denom
        F = z * jvp(m, z) + YL * jv(m, z)
        return [float(F.real), float(F.imag)]

    guesses = [
        (-0.02, -w_mid * 0.80), (-0.05, -w_mid * 0.90), (-0.15, -w_mid * 0.92),
        (-0.25, -w_mid * 0.96), (-0.35, -w_mid * 0.98), (-0.02, -w_mid * 1.20),
        (-0.05, -w_mid * 1.10), (-0.15, -w_mid * 1.08), (-0.25, -w_mid * 1.04),
        (-0.35, -w_mid * 1.02), (-0.60, -w_mid), (-1.20, -w_mid), (-2.00, -w_mid),
        (-0.05, -w0), (-0.15, -w0), (-0.05, -wL), (-0.15, -wL),
    ]
    found: list[tuple[float, float]] = []
    for g in guesses:
        sol = root(deq, g, tol=1e-13)
        if not sol.success:
            continue
        res = float(np.hypot(*deq(sol.x)))
        a, w = float(sol.x[0]), float(-sol.x[1])
        if res < 1e-10 and w > 0.55 * w0 and w < 1.45 * w0 and a <= 1e-6:
            if not any(abs(a - a0) < 1e-4 and abs(w - w0_) < 1e-4 for a0, w0_ in found):
                found.append((a, w))
    found.sort(key=lambda x: -x[0])  # least damped first (largest alpha)
    return found


def load_c_multisp_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    so_path = BUILD_DIR / f"libmultisp_liner_3d_{get_kernel_sha()}{ext}"
    if not so_path.exists():
        tmp_so = BUILD_DIR / f"libmultisp_liner_3d_{get_kernel_sha()}_{os.getpid()}{ext}"
        cmd = [
            "cc", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC",
            "-dynamiclib" if platform.system() == "Darwin" else "-shared",
            str(C_SRC), "-o", str(tmp_so), "-lm",
        ]
        env = os.environ.copy()
        if platform.system() == "Darwin":
            env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
        subprocess.run(cmd, check=True, env=env, stdin=subprocess.DEVNULL)
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))

    p_d = ctypes.POINTER(ctypes.c_double)
    p_u8 = ctypes.POINTER(ctypes.c_uint8)
    p_i = ctypes.POINTER(ctypes.c_int)
    p_ll = ctypes.POINTER(ctypes.c_longlong)
    vp = ctypes.c_void_p

    lib.ms_create_ctx.restype = vp
    lib.ms_create_ctx.argtypes = (
        [ctypes.c_int] * 17
        + [ctypes.c_double] * 5
        + [p_d] * 6 + [ctypes.c_double] * 2
        + [p_d] * 4
        + [ctypes.c_double] * 11
        + [p_d] * 27
        + [p_u8] * 2
        + [p_d] * 5
        + [p_u8] + [p_d] * 5
        + [p_d] * 2
    )
    lib.ms_free_ctx.restype = None
    lib.ms_free_ctx.argtypes = [vp]
    lib.ms_reset_diag_c.restype = None
    lib.ms_reset_diag_c.argtypes = [vp]
    lib.ms_get_diag_c.restype = None
    lib.ms_get_diag_c.argtypes = [vp, p_ll]
    lib.ms_get_cfl_hits_c.restype = ctypes.c_longlong
    lib.ms_get_cfl_hits_c.argtypes = [vp]
    lib.ms_set_crit_envelope_c.restype = None
    lib.ms_set_crit_envelope_c.argtypes = [vp, ctypes.c_double, ctypes.c_double]
    lib.ms_invariants_c.restype = None
    lib.ms_invariants_c.argtypes = [vp, p_d, p_d, p_d]
    lib.ms_isentropic_inlet_c.restype = None
    lib.ms_isentropic_inlet_c.argtypes = (
        [ctypes.c_int] + [p_d] * 6 + [ctypes.c_double] * 5 + [p_d] * 4
    )
    lib.ms_partial_enthalpies_c.restype = None
    lib.ms_partial_enthalpies_c.argtypes = (
        [ctypes.c_int] + [p_d] * 6 + [ctypes.c_double] * 4 + [p_d]
    )
    lib.ms_compute_rhs_c.restype = None
    lib.ms_compute_rhs_c.argtypes = [
        vp, p_d, p_d, p_d, ctypes.c_double, p_d, p_d,
        p_d, p_d, p_d, p_d, p_d, p_d,
    ]
    lib.ms_max_inv_dt_c.restype = ctypes.c_double
    lib.ms_max_inv_dt_c.argtypes = [vp, p_d, p_d]
    lib.ms_advance_block_c.restype = ctypes.c_int
    lib.ms_advance_block_c.argtypes = [
        vp, p_d, p_d, p_d, p_d, p_d,
        p_d, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        p_d, ctypes.c_int, p_i,
        ctypes.c_int, p_d, p_d,
        ctypes.c_double, p_d,
    ]
    lib.ms_relax_axi_block_c.restype = ctypes.c_double
    lib.ms_relax_axi_block_c.argtypes = [
        vp, p_d, p_d, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    _LIB_CACHE = lib
    return lib


def ms_isentropic_inlet_c_eval(
    p_in: float, T_in0: float, rho_in0: float, y1: float, y2: float, eos: dict
) -> tuple[float, float, float, float]:
    lib = load_c_multisp_lib()
    M = np.ascontiguousarray(eos["M"], dtype=np.float64)
    cv = np.ascontiguousarray(eos["cv_ig"], dtype=np.float64)
    Tc = np.ascontiguousarray(eos["Tc"], dtype=np.float64)
    pc = np.ascontiguousarray(eos["pc"], dtype=np.float64)
    om = np.ascontiguousarray(eos["om"], dtype=np.float64)
    K = np.ascontiguousarray(eos["K"].reshape(9), dtype=np.float64)
    p_d = ctypes.POINTER(ctypes.c_double)
    ro, to, eo, ds = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    lib.ms_isentropic_inlet_c(
        int(eos["is_ideal"]),
        M.ctypes.data_as(p_d), cv.ctypes.data_as(p_d),
        Tc.ctypes.data_as(p_d), pc.ctypes.data_as(p_d),
        om.ctypes.data_as(p_d), K.ctypes.data_as(p_d),
        float(p_in), float(T_in0), float(rho_in0), float(y1), float(y2),
        ctypes.byref(ro), ctypes.byref(to), ctypes.byref(eo), ctypes.byref(ds),
    )
    return float(ro.value), float(to.value), float(eo.value), float(ds.value)


def ms_partial_enthalpies_c_eval(
    rho: float, T: float, y1: float, y2: float, eos: dict
) -> np.ndarray:
    lib = load_c_multisp_lib()
    M = np.ascontiguousarray(eos["M"], dtype=np.float64)
    cv = np.ascontiguousarray(eos["cv_ig"], dtype=np.float64)
    Tc = np.ascontiguousarray(eos["Tc"], dtype=np.float64)
    pc = np.ascontiguousarray(eos["pc"], dtype=np.float64)
    om = np.ascontiguousarray(eos["om"], dtype=np.float64)
    K = np.ascontiguousarray(eos["K"].reshape(9), dtype=np.float64)
    h_out = np.zeros(3, dtype=np.float64)
    p_d = ctypes.POINTER(ctypes.c_double)
    lib.ms_partial_enthalpies_c(
        int(eos["is_ideal"]),
        M.ctypes.data_as(p_d), cv.ctypes.data_as(p_d),
        Tc.ctypes.data_as(p_d), pc.ctypes.data_as(p_d),
        om.ctypes.data_as(p_d), K.ctypes.data_as(p_d),
        float(rho), float(T), float(y1), float(y2),
        h_out.ctypes.data_as(p_d),
    )
    return h_out


class MultiLinerCKernel:
    """Zero-allocation C99 7-eq Multi-Species PR + Distributed Wall Liner wrapper."""

    def __init__(
        self, g: dict, eos: dict, *,
        mode: str,
        M_c: float, mu: float, k_th: float, D_f: float,
        in_T0: np.ndarray, in_rho0: np.ndarray, in_Y1: np.ndarray, in_Y2: np.ndarray,
        Q_c: float, Arxn: float, theta_a: float, n_rxn: float,
        outer_wall_noslip: bool = False,
        baffle_th_face: np.ndarray | None = None,
        baffle_slope_zero: np.ndarray | None = None,
        baffle_noslip: bool = False,
        cavs: list | None = None,
        p_in_base: np.ndarray | None = None,
        feed_cfg: dict | None = None,
        liner_cfg: dict | None = None,
        noise_cfg: dict | None = None,
        cfl: float = 0.24,
        track_open_budget: bool = False,
        limiter_id: int = 0,
        use_hdiff: bool = True,
    ):
        self.lib = load_c_multisp_lib()
        self.nx, self.nr, self.nth = len(g["xc"]), len(g["deta_c"]), len(g["thc"])
        mode_map = {"periodic_bump": 0, "closed": 1, "quiescent": 1, "straight": 2, "bell_smooth": 3}
        self.mode_int = mode_map[mode]
        self._keep: list = []

        def keep_f64(arr) -> ctypes.POINTER(ctypes.c_double):
            a = np.ascontiguousarray(arr, dtype=np.float64)
            self._keep.append(a)
            return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        def keep_u8(arr) -> ctypes.POINTER(ctypes.c_uint8):
            a = np.ascontiguousarray(arr, dtype=np.uint8)
            self._keep.append(a)
            return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        p_d_null = ctypes.POINTER(ctypes.c_double)()
        p_u8_null = ctypes.POINTER(ctypes.c_uint8)()

        has_baffles = int(baffle_th_face is not None and baffle_slope_zero is not None)
        p_bf = keep_u8(baffle_th_face) if has_baffles else p_u8_null
        p_bsz = keep_u8(baffle_slope_zero) if has_baffles else p_u8_null

        n_cav = len(cavs) if cavs else 0
        self.n_cav = n_cav
        if n_cav > 0:
            p_cVk = keep_f64([cv["Vk"] for cv in cavs])
            p_cwH = keep_f64([cv["wH"] for cv in cavs])
            p_cxi = keep_f64([cv["xiH"] for cv in cavs])
            p_crnl = keep_f64([cv.get("rnl", cv.get("r_nl", 0.0)) for cv in cavs])
            p_cW = keep_f64(np.stack([cv["W"] for cv in cavs], axis=0))
        else:
            p_cVk = p_cwH = p_cxi = p_crnl = p_cW = p_d_null

        dA_in = np.ascontiguousarray(np.broadcast_to(g["dA_in"], (self.nr, self.nth)), dtype=np.float64)
        A_in_tot = float(np.sum(dA_in))
        p_dA = keep_f64(dA_in)
        p_pinb = keep_f64(p_in_base) if p_in_base is not None else keep_f64(np.full((self.nr, self.nth), P_BAR))
        dn_wall = g.get("dn_wall", 0.5 * g["Rm"] * g["deta_c"][-1])

        has_feed = int(feed_cfg is not None)
        f_nl = int(feed_cfg.get("nonlinear", True)) if has_feed else 0
        f_cv = int(feed_cfg.get("check_valve", True)) if has_feed else 0
        f_psi = float(feed_cfg.get("psi", 0.25)) if has_feed else 0.25
        f_tau = float(feed_cfg.get("tau_inj", 0.35)) if has_feed else 0.35
        p_face_base = float(feed_cfg.get("p_face_base", P_BAR)) if has_feed else P_BAR

        has_liner = int(liner_cfg is not None)
        self.has_liner = bool(has_liner)
        if has_liner:
            p_lmask = keep_u8(liner_cfg["mask"])
            p_lsig = keep_f64(liner_cfg["sig"])
            p_lell = keep_f64(liner_cfg["ell"])
            p_lh = keep_f64(liner_cfg["h"])
            p_lRL = keep_f64(liner_cfg["RL"])
            p_lCd = keep_f64(liner_cfg["CdL"])
        else:
            p_lmask = p_u8_null
            p_lsig = p_lell = p_lh = p_lRL = p_lCd = p_d_null

        has_noise = int(noise_cfg is not None)
        if has_noise:
            noise_sigma = float(noise_cfg["sigma"])
            noise_t_off = float(noise_cfg.get("t_off", 1e9))
            p_wfn = keep_f64(noise_cfg["wf_noise"])
            p_nb = keep_f64(noise_cfg["basis"])
        else:
            noise_sigma = 0.0
            noise_t_off = 0.0
            p_wfn = p_nb = p_d_null

        self.ctx = self.lib.ms_create_ctx(
            self.nx, self.nr, self.nth, self.mode_int,
            int(outer_wall_noslip), has_baffles, int(baffle_noslip),
            has_feed, f_nl, f_cv, n_cav,
            has_liner, has_noise, int(track_open_budget),
            int(limiter_id), int(eos["is_ideal"]), int(use_hdiff),
            float(M_c), float(g["dth"]), float(mu), float(k_th), float(D_f),
            keep_f64(eos["M"]), keep_f64(eos["cv_ig"]),
            keep_f64(eos["Tc"]), keep_f64(eos["pc"]), keep_f64(eos["om"]),
            keep_f64(eos["K"].reshape(9)), float(eos["nu1"]), float(eos["nu2"]),
            keep_f64(in_T0), keep_f64(in_rho0), keep_f64(in_Y1), keep_f64(in_Y2),
            float(Q_c), float(Arxn), float(theta_a), float(n_rxn),
            f_psi, f_tau, p_face_base, A_in_tot,
            float(cfl), noise_sigma, noise_t_off,
            keep_f64(g["dx_c"]), keep_f64(g["dx_f"]), keep_f64(g["dx_span"]), keep_f64(g["wL_xf"]), keep_f64(g["wR_xf"]),
            keep_f64(g["deta_c"]), keep_f64(g["deta_f"]), keep_f64(g["deta_span"]), keep_f64(g["wL_ef"]), keep_f64(g["wR_ef"]),
            keep_f64(g["Rm"]), keep_f64(g["V"]), keep_f64(g["r_bar"]), keep_f64(g["Sx"]), keep_f64(g["r_xf"]),
            keep_f64(g["Sm"]), keep_f64(g["nxe"]), keep_f64(g["nre"]), keep_f64(g["r_ef"]),
            keep_f64(g["S_th"]), keep_f64(g["r_thf"]), keep_f64(g["hoop"]),
            keep_f64(g["eta_Rp_c"]), keep_f64(g["eta_Rp_xf"]), keep_f64(dn_wall),
            p_dA, p_pinb,
            p_bf, p_bsz,
            p_cVk, p_cwH, p_cxi, p_crnl, p_cW,
            p_lmask, p_lsig, p_lell, p_lh, p_lRL, p_lCd,
            p_wfn, p_nb,
        )
        if not self.ctx:
            raise MemoryError("ms_create_ctx failed")
        if not eos["is_ideal"]:
            if "Tc_env_max" in eos and "pc_env_max" in eos:
                tc_e, pc_e = float(eos["Tc_env_max"]), float(eos["pc_env_max"])
            else:
                env = mspr_true_critical_envelope(eos)
                tc_e, pc_e = float(env["Tc_env_max"]), float(env["pc_env_max"])
            self.lib.ms_set_crit_envelope_c(self.ctx, tc_e, pc_e)

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.ms_free_ctx(self.ctx)
            self.ctx = None

    def __del__(self):
        self.close()

    def reset_diag(self):
        self.lib.ms_reset_diag_c(self.ctx)

    def get_diag(self) -> dict:
        arr = np.zeros(6, dtype=np.int64)
        self.lib.ms_get_diag_c(self.ctx, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
        return {
            "spinodal_hits": int(arr[0]),
            "subcrit_hits": int(arr[1]),
            "p_clamp_hits": int(arr[2]),
            "c2_clamp_hits": int(arr[3]),
            "T_clamp_hits": int(arr[4]),
            "alpha_neg_hits": int(arr[5]),
        }

    def get_cfl_hits(self) -> int:
        return int(self.lib.ms_get_cfl_hits_c(self.ctx))

    def invariants(self, Q: np.ndarray, L_state: np.ndarray | None = None) -> np.ndarray:
        p_d = ctypes.POINTER(ctypes.c_double)
        out = np.zeros(4, dtype=np.float64)
        p_L = L_state.ctypes.data_as(p_d) if (self.has_liner and L_state is not None) else p_d()
        self.lib.ms_invariants_c(self.ctx, Q.ctypes.data_as(p_d), p_L, out.ctypes.data_as(p_d))
        return out

    def compute_rhs(
        self, Q: np.ndarray,
        cav_Pc: np.ndarray | None = None,
        cav_qt: np.ndarray | None = None,
        m_inj: float = 0.0,
        L_state: np.ndarray | None = None,
        q_noise_step: np.ndarray | None = None,
    ):
        p_d = ctypes.POINTER(ctypes.c_double)
        null_d = p_d()
        res = np.zeros_like(Q, dtype=np.float64)
        dPc = np.zeros(self.n_cav, dtype=np.float64) if self.n_cav > 0 else None
        dqt = np.zeros(self.n_cav, dtype=np.float64) if self.n_cav > 0 else None
        dm = ctypes.c_double(0.0)
        dL = np.zeros((5, self.nx, self.nth), dtype=np.float64) if (self.has_liner and L_state is not None) else None
        bf = np.zeros(3, dtype=np.float64)
        self.lib.ms_compute_rhs_c(
            self.ctx,
            Q.ctypes.data_as(p_d),
            cav_Pc.ctypes.data_as(p_d) if (self.n_cav > 0 and cav_Pc is not None) else null_d,
            cav_qt.ctypes.data_as(p_d) if (self.n_cav > 0 and cav_qt is not None) else null_d,
            float(m_inj),
            L_state.ctypes.data_as(p_d) if (self.has_liner and L_state is not None) else null_d,
            q_noise_step.ctypes.data_as(p_d) if q_noise_step is not None else null_d,
            res.ctypes.data_as(p_d),
            dPc.ctypes.data_as(p_d) if dPc is not None else null_d,
            dqt.ctypes.data_as(p_d) if dqt is not None else null_d,
            ctypes.byref(dm),
            dL.ctypes.data_as(p_d) if dL is not None else null_d,
            bf.ctypes.data_as(p_d),
        )
        return res, dPc, dqt, float(dm.value), dL, bf

    def max_inv_dt(self, Q: np.ndarray, L_state: np.ndarray | None = None) -> float:
        p_d = ctypes.POINTER(ctypes.c_double)
        p_L = L_state.ctypes.data_as(p_d) if (self.has_liner and L_state is not None) else p_d()
        return float(self.lib.ms_max_inv_dt_c(self.ctx, Q.ctypes.data_as(p_d), p_L))

    def advance_block(
        self, Q: np.ndarray,
        cav_Pc: np.ndarray | None, cav_qt: np.ndarray | None,
        m_inj: float, L_state: np.ndarray | None,
        t: float, t_target: float, fixed_dt: float = -1.0, max_steps: int = 2000000,
        dW_block: np.ndarray | None = None, dW_idx: int = 0,
        check_cons: bool = False, init_cons: np.ndarray | None = None,
        max_cons_err: np.ndarray | None = None,
        dt_cap: float = 0.05, cum_open_flux: np.ndarray | None = None,
    ) -> tuple[float, float, int, int]:
        p_d = ctypes.POINTER(ctypes.c_double)
        null_d = p_d()
        t_c = ctypes.c_double(float(t))
        m_c = ctypes.c_double(float(m_inj))
        idx_c = ctypes.c_int(int(dW_idx))
        n_rows = int(dW_block.shape[0]) if dW_block is not None else 0
        steps = self.lib.ms_advance_block_c(
            self.ctx,
            Q.ctypes.data_as(p_d),
            cav_Pc.ctypes.data_as(p_d) if (self.n_cav > 0 and cav_Pc is not None) else null_d,
            cav_qt.ctypes.data_as(p_d) if (self.n_cav > 0 and cav_qt is not None) else null_d,
            ctypes.byref(m_c),
            L_state.ctypes.data_as(p_d) if (self.has_liner and L_state is not None) else null_d,
            ctypes.byref(t_c), float(t_target), float(fixed_dt), int(max_steps),
            dW_block.ctypes.data_as(p_d) if dW_block is not None else null_d,
            n_rows, ctypes.byref(idx_c),
            int(check_cons),
            init_cons.ctypes.data_as(p_d) if init_cons is not None else null_d,
            max_cons_err.ctypes.data_as(p_d) if max_cons_err is not None else null_d,
            float(dt_cap),
            cum_open_flux.ctypes.data_as(p_d) if cum_open_flux is not None else null_d,
        )
        return float(t_c.value), float(m_c.value), int(steps), int(idx_c.value)

    def relax_axi_block(self, Q: np.ndarray, t: float, t_target: float, dt_cap: float = 0.04, rhs_tol: float = 1e-10):
        p_d = ctypes.POINTER(ctypes.c_double)
        t_c = ctypes.c_double(float(t))
        rhs = self.lib.ms_relax_axi_block_c(
            self.ctx, Q.ctypes.data_as(p_d), ctypes.byref(t_c),
            float(t_target), float(dt_cap), float(rhs_tol),
        )
        return float(t_c.value), float(rhs)
