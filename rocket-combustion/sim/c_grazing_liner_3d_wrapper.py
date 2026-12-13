"""
ctypes wrapper & analytical/spectral anchors for the 7-Equation 3D Multi-Species
Peng-Robinson + Grazing-Flow Distributed Outer-Wall Acoustic Liner C99 Kernel
(Entry 026).

Provides:
  - Zero-warning (-O3 -Wall -Wextra -Werror) compilation of c_grazing_liner_3d_kernel.c
    with content-hashed shared library and KERNEL_SHA tracking.
  - GrazingLinerCKernel: bit-exact reduction to Entry 025 when graz_cr = graz_beta_l = 0,
    plus nr-invariant outer-band grazing-flow sampling (eta in [0.72, 0.94]) driving
    Guess bias resistance (dR_L = graz_cr * u_g) and Rice/Guess end-correction washout
    (ell_eff = ell_plate + ell_end / (1 + graz_beta_l * M_g^2)).
  - Exact analytical cylindrical Ingard-Myers / no-vortex-sheet dispersion root solver
    (solve_exact_ingard_myers) and exact 1D radial Chebyshev parity-folded Pridmore-Brown
    eigen-solver (solve_cheb_pridmore_brown) for arbitrary radial u(r), c(r), rho(r).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.linalg import eig
from scipy.optimize import root
from scipy.special import jv, jvp

from c_multisp_liner_3d_wrapper import (
    METHALOX_CV,
    METHALOX_M,
    METHALOX_OM,
    NU1_DEF,
    NU2_DEF,
    P_BAR,
    R_UNIV,
    SQRT2,
    T_B,
    TC_O2_DEF,
    make_methalox_eos,
    make_radial_film_profile,
    mspr_clamp_Y_np,
    mspr_fundamental_derivative,
    mspr_heidemann_khalil_critical,
    mspr_K1_np,
    mspr_matched_Qc,
    mspr_mix_params_np,
    mspr_p_T_c_from_rho_e_np,
    mspr_partial_enthalpies_np,
    mspr_props_from_rho_T_np,
    mspr_rho_from_p_T_scalar,
    mspr_T_e_c_from_rho_p_np,
    mspr_true_critical_envelope,
    solve_cylindrical_liner_roots,
)

__all__ = [
    "METHALOX_CV", "METHALOX_M", "METHALOX_OM", "NU1_DEF", "NU2_DEF",
    "P_BAR", "R_UNIV", "SQRT2", "T_B", "TC_O2_DEF",
    "make_methalox_eos", "make_radial_film_profile", "mspr_clamp_Y_np",
    "mspr_fundamental_derivative", "mspr_heidemann_khalil_critical", "mspr_K1_np",
    "mspr_matched_Qc", "mspr_mix_params_np", "mspr_p_T_c_from_rho_e_np",
    "mspr_partial_enthalpies_np", "mspr_props_from_rho_T_np", "mspr_rho_from_p_T_scalar",
    "mspr_T_e_c_from_rho_p_np", "mspr_true_critical_envelope", "solve_cylindrical_liner_roots",
    "get_kernel_sha", "load_c_grazing_lib", "compute_grazing_weights",
    "solve_exact_ingard_myers", "solve_cheb_pridmore_brown", "GrazingLinerCKernel",
]

_HERE = Path(__file__).resolve().parent
_C_SRC = _HERE / "c_grazing_liner_3d_kernel.c"
_BUILD_DIR = Path.home() / ".cache" / "marcelolx-math" / "build"
_LIB_CACHE: ctypes.CDLL | None = None
_KERNEL_SHA: str | None = None


def get_kernel_sha() -> str:
    global _KERNEL_SHA
    if _KERNEL_SHA is None:
        _KERNEL_SHA = hashlib.sha256(_C_SRC.read_bytes()).hexdigest()[:12]
    return _KERNEL_SHA


def compute_grazing_weights(
    etac: np.ndarray,
    deta_c: np.ndarray,
    eta_lo: float = 0.72,
    eta_hi: float = 0.94,
) -> tuple[int, int, np.ndarray]:
    """
    Grid-invariant (nr-independent) cylindrical radial area weights for sampling
    outer-film grazing velocity u_g and sound speed c_g in eta in [eta_lo, eta_hi].
    Guaranteed non-empty for any nr >= 2.
    """
    etac = np.asarray(etac, dtype=np.float64)
    deta_c = np.asarray(deta_c, dtype=np.float64)
    idx = np.where((etac >= eta_lo) & (etac <= eta_hi))[0]
    if len(idx) == 0:
        j_best = int(np.argmin(np.abs(etac - 0.5 * (eta_lo + eta_hi))))
        idx = np.array([j_best], dtype=int)
    j_lo, j_hi = int(idx[0]), int(idx[-1])
    w = etac[j_lo : j_hi + 1] * deta_c[j_lo : j_hi + 1]
    w = w / float(np.sum(w))
    return j_lo, j_hi, np.ascontiguousarray(w, dtype=np.float64)


def solve_exact_ingard_myers(
    m: int,
    kx: float,
    u_bar: float,
    c_bar: float,
    R: float,
    sig_L: float,
    ell_L: float,
    h_L: float,
    R_L: float,
    im_mode: str = "ingard_myers",
    s_guesses: list[complex] | None = None,
) -> list[complex]:
    """
    Exact cylindrical lined-duct dispersion with uniform axial flow u_bar:
      im_mode == "ingard_myers"    : v_gas = (Omega_s / s) * v_pore  (factor Omega_s^2 / s)
      im_mode == "no_vortex_sheet" : v_gas = v_pore                  (factor Omega_s)
    Laplace convention: exp(s*t - i*kx*x - i*m*theta), Omega_s = s - i*kx*u_bar.
    """
    def F(s: complex) -> complex:
        Om = s - 1j * kx * u_bar
        kr2 = -(Om / c_bar) ** 2 - kx * kx
        kr = np.sqrt(kr2 + 0j)
        if np.real(kr) < 0.0:
            kr = -kr
        z = kr * R
        Z_over_rho = s * ell_L + R_L + (sig_L * c_bar * c_bar) / (s * h_L)
        if im_mode == "ingard_myers":
            adm = (Om * Om * R * sig_L) / (s * Z_over_rho)
        else:
            adm = (Om * R * sig_L) / Z_over_rho
        return z * jvp(m, z, 1) + adm * jv(m, z)

    if s_guesses is None:
        s_mn = 1.84118378 if m == 1 else (3.83170597 if m == 0 else 3.05423693)
        w0 = np.sqrt((s_mn * c_bar / R) ** 2 + (kx * c_bar) ** 2) + kx * u_bar
        s_guesses = [
            -0.02 + 1j * w0,
            -0.08 + 1j * w0,
            -0.18 + 1j * (w0 * 0.88),
            -0.18 + 1j * (w0 * 1.12),
            -0.04 + 1j * (w0 * 1.08),
            -0.04 + 1j * (w0 * 0.92),
        ]
    roots: list[complex] = []
    for g in s_guesses:
        sol = root(
            lambda xy: [F(xy[0] + 1j * xy[1]).real, F(xy[0] + 1j * xy[1]).imag],
            [g.real, g.imag],
            tol=1e-13,
        )
        if sol.success:
            sr = complex(sol.x[0], sol.x[1])
            if abs(F(sr)) < 1e-10 and sr.imag > 0.1:
                if all(abs(sr - r0) > 1e-4 for r0 in roots):
                    roots.append(sr)
    roots.sort(key=lambda z: -z.real)
    return roots


def solve_cheb_pridmore_brown(
    N: int,
    m: int,
    kx: float,
    u_func,
    c_func,
    rho_func,
    R: float,
    sig_L: float,
    ell_L: float,
    h_L: float,
    R_L: float,
    im_mode: str = "ingard_myers",
) -> np.ndarray:
    """
    Exact 1D radial Chebyshev parity-folded linear generalized eigen-solver
    for cylindrical Pridmore-Brown shear flow + radial sound-speed/density
    stratification + outer-wall acoustic liner.
    """
    M = 2 * N - 1
    idx = np.arange(M + 1)
    x = np.cos(np.pi * idx / M)  # x[0]=+1 (r=+R), x[N-1]>0, no node at r=0
    c_w = np.ones(M + 1)
    c_w[0] = 2.0
    c_w[-1] = 2.0
    c_w = c_w * ((-1.0) ** idx)
    X = np.tile(x[:, None], (1, M + 1))
    dX = X - X.T
    D = (np.outer(c_w, 1.0 / c_w)) / (dX + np.eye(M + 1))
    D = D - np.diag(np.sum(D, axis=1))
    D = D / R

    s_s = (-1.0) ** m
    s_v = (-1.0) ** (m + 1)
    D1 = D[:N, :N]
    D2 = D[:N, M : N - 1 : -1]
    Ds = D1 + s_s * D2
    Dv = D1 + s_v * D2
    Deven = D1 + D2

    r = R * x[:N]
    ub = np.asarray(u_func(r), dtype=np.float64)
    cb = np.asarray(c_func(r), dtype=np.float64)
    rb = np.asarray(rho_func(r), dtype=np.float64)
    dub = Deven @ ub

    use_eta = (im_mode == "ingard_myers") and (abs(ub[0]) > 1e-14)
    n_tot = 4 * N + 2 + (1 if use_eta else 0)
    A = np.zeros((n_tot, n_tot), dtype=np.complex128)
    B = np.eye(n_tot, dtype=np.complex128)

    iu = slice(0, N)
    iv = slice(N, 2 * N)
    iw = slice(2 * N, 3 * N)
    ip = slice(3 * N, 4 * N)
    iq = 4 * N
    ir = 4 * N + 1
    ie = 4 * N + 2

    A[iu, iu] = np.diag(1j * kx * ub)
    A[iu, iv] = np.diag(-dub)
    A[iu, ip] = np.diag(1j * kx / rb)

    A[iv, iv] = np.diag(1j * kx * ub)
    A[iv, ip] = -np.diag(1.0 / rb) @ Ds

    A[iw, iw] = np.diag(1j * kx * ub)
    A[iw, ip] = np.diag(1j * m / (rb * r))

    rc2 = rb * cb * cb
    A[ip, iu] = np.diag(1j * kx * rc2)
    A[ip, iv] = -np.diag(rc2) @ (Dv + np.diag(1.0 / r))
    A[ip, iw] = np.diag(1j * m * rc2 / r)
    A[ip, ip] = np.diag(1j * kx * ub)

    A[iq, 3 * N] = 1.0 / ell_L
    A[iq, ir] = -(cb[0] ** 2) / ell_L
    A[iq, iq] = -R_L / ell_L
    A[ir, iq] = sig_L / h_L

    row_v0 = N
    B[row_v0, :] = 0.0
    A[row_v0, :] = 0.0
    if use_eta:
        A[ie, iq] = sig_L / rb[0]
        A[row_v0, row_v0] = 1.0
        A[row_v0, iq] = -sig_L / rb[0]
        A[row_v0, ie] = 1j * kx * ub[0]
    else:
        A[row_v0, row_v0] = 1.0
        A[row_v0, iq] = -sig_L / rb[0]

    vals = eig(A, B, right=False)
    return vals[np.isfinite(vals) & (np.abs(vals) < 60.0) & (vals.imag > 0.15)]


def load_c_grazing_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    sha = get_kernel_sha()
    so_path = _BUILD_DIR / f"libgrazing_liner_3d_{sha}.so"
    if not so_path.exists():
        tmp_so = _BUILD_DIR / f"libgrazing_liner_3d_{sha}.{os.getpid()}.tmp.so"
        cmd = [
            "cc", "-O3", "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Werror",
            "-o", str(tmp_so), str(_C_SRC), "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"C99 grazing kernel compile failed:\n{res.stderr}\n{res.stdout}")
        try:
            os.replace(tmp_so, so_path)
        except OSError:
            if not so_path.exists():
                raise
            tmp_so.unlink(missing_ok=True)

    lib = ctypes.CDLL(str(so_path))
    p_d = ctypes.POINTER(ctypes.c_double)
    p_u8 = ctypes.POINTER(ctypes.c_uint8)
    p_i = ctypes.POINTER(ctypes.c_int)
    p_ll = ctypes.POINTER(ctypes.c_longlong)
    p_v = ctypes.c_void_p

    lib.ms_create_ctx.restype = p_v
    lib.ms_create_ctx.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        p_d, p_d, p_d, p_d, p_d, p_d, ctypes.c_double, ctypes.c_double,
        p_d, p_d, p_d, p_d,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        p_d, p_d, p_d, p_d, p_d,
        p_d, p_d, p_d, p_d, p_d,
        p_d, p_d, p_d, p_d, p_d,
        p_d, p_d, p_d, p_d,
        p_d, p_d, p_d, p_d, p_d, p_d,
        p_d, p_d,
        p_u8, p_u8,
        p_d, p_d, p_d, p_d, p_d,
        p_u8, p_d, p_d, p_d, p_d, p_d,
        p_d, p_d,
    ]
    lib.ms_free_ctx.restype = None
    lib.ms_free_ctx.argtypes = [p_v]
    lib.ms_reset_diag_c.restype = None
    lib.ms_reset_diag_c.argtypes = [p_v]
    lib.ms_get_diag_c.restype = None
    lib.ms_get_diag_c.argtypes = [p_v, p_ll]
    lib.ms_get_cfl_hits_c.restype = ctypes.c_longlong
    lib.ms_get_cfl_hits_c.argtypes = [p_v]
    lib.ms_set_crit_envelope_c.restype = None
    lib.ms_set_crit_envelope_c.argtypes = [p_v, ctypes.c_double, ctypes.c_double]
    lib.ms_set_grazing_c.restype = None
    lib.ms_set_grazing_c.argtypes = [
        p_v, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, p_d, p_d,
    ]
    lib.ms_compute_rhs_c.restype = None
    lib.ms_compute_rhs_c.argtypes = [
        p_v, p_d, p_d, p_d, ctypes.c_double, p_d, p_d,
        p_d, p_d, p_d, p_d, p_d, p_d,
    ]
    lib.ms_max_inv_dt_c.restype = ctypes.c_double
    lib.ms_max_inv_dt_c.argtypes = [p_v, p_d, p_d]
    lib.ms_invariants_c.restype = None
    lib.ms_invariants_c.argtypes = [p_v, p_d, p_d, p_d]
    lib.ms_advance_block_c.restype = ctypes.c_int
    lib.ms_advance_block_c.argtypes = [
        p_v, p_d, p_d, p_d, p_d, p_d,
        p_d, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        p_d, ctypes.c_int, p_i,
        ctypes.c_int, p_d, p_d,
        ctypes.c_double, p_d,
    ]
    lib.ms_relax_axi_block_c.restype = ctypes.c_double
    lib.ms_relax_axi_block_c.argtypes = [
        p_v, p_d, p_d, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    _LIB_CACHE = lib
    return lib


class GrazingLinerCKernel:
    """Zero-allocation C99 7-eq Multi-Species PR + Grazing-Flow Wall Liner wrapper."""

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
        self.lib = load_c_grazing_lib()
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

        # Configure grazing-flow liner impedance if present in liner_cfg
        if has_liner:
            g_cr = float(liner_cfg.get("graz_cr", 0.0))
            g_bl = float(liner_cfg.get("graz_beta_l", 0.0))
            ell_end = liner_cfg.get("ell_end", None)
            p_lend = keep_f64(ell_end) if ell_end is not None else p_d_null
            if g_cr > 0.0 or g_bl > 0.0 or ell_end is not None:
                if "graz_j_lo" in liner_cfg and "graz_j_hi" in liner_cfg and "graz_w" in liner_cfg:
                    j_lo = int(liner_cfg["graz_j_lo"])
                    j_hi = int(liner_cfg["graz_j_hi"])
                    gw = np.asarray(liner_cfg["graz_w"], dtype=np.float64)
                else:
                    j_lo, j_hi, gw = compute_grazing_weights(
                        g["etac"], g["deta_c"],
                        eta_lo=float(liner_cfg.get("graz_eta_lo", 0.72)),
                        eta_hi=float(liner_cfg.get("graz_eta_hi", 0.94)),
                    )
                p_gw = keep_f64(gw)
                self.lib.ms_set_grazing_c(self.ctx, g_cr, g_bl, j_lo, j_hi, p_gw, p_lend)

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
