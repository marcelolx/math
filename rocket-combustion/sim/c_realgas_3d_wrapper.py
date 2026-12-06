"""
Ctypes wrapper and exact Peng-Robinson (1976) real-gas thermodynamics helper
for the 6-equation 3D cylindrical compressible NS + Peng-Robinson EOS C99 kernel
(`c_realgas_3d_kernel.c`).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parent
C_SRC = SIM_DIR / "c_realgas_3d_kernel.c"
BUILD_DIR = Path.home() / ".cache" / "marcelolx-math" / "build"

GAMMA_IG = 1.25
GM1_IG = 0.25
CV_IG = 4.0
CP_IG = 5.0
R_GAS = 1.0
P_BAR = 0.80
T_B = 0.80
SQRT2 = float(np.sqrt(2.0))

_LIB: ctypes.CDLL | None = None
_KERNEL_SHA: str | None = None


def get_kernel_sha() -> str:
    global _KERNEL_SHA
    if _KERNEL_SHA is None:
        _KERNEL_SHA = hashlib.sha256(C_SRC.read_bytes()).hexdigest()[:12]
    return _KERNEL_SHA


def load_c_realgas_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    h = get_kernel_sha()
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    so_path = BUILD_DIR / f"librealgas3d_{h}{ext}"
    if not so_path.exists():
        tmp = BUILD_DIR / f"librealgas3d_{h}_{os.getpid()}{ext}"
        cmd = [
            "cc", "-O3", "-mcpu=native", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
            str(C_SRC), "-o", str(tmp), "-lm",
        ]
        env = dict(os.environ)
        if sys.platform == "darwin" and "DEVELOPER_DIR" not in env and Path("/Library/Developer/CommandLineTools").exists():
            env["DEVELOPER_DIR"] = "/Library/Developer/CommandLineTools"
        subprocess.run(cmd, check=True, env=env)
        os.replace(tmp, so_path)
    lib = ctypes.CDLL(str(so_path))

    c_d = ctypes.c_double
    c_i = ctypes.c_int
    c_vp = ctypes.c_void_p
    c_dp = ctypes.POINTER(c_d)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_ip = ctypes.POINTER(c_i)

    lib.rg_create_ctx.restype = c_vp
    lib.rg_create_ctx.argtypes = (
        [c_i] * 14
        + [c_d] * 23
        + [c_dp] * 27
        + [c_u8p] * 2
        + [c_dp] * 7
    )
    lib.rg_free_ctx.restype = None
    lib.rg_free_ctx.argtypes = [c_vp]

    lib.rg_compute_rhs_c.restype = None
    lib.rg_compute_rhs_c.argtypes = [
        c_vp, c_dp, c_dp, c_dp, c_d, c_dp,
        c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.rg_max_inv_dt_c.restype = c_d
    lib.rg_max_inv_dt_c.argtypes = [c_vp, c_dp]

    lib.rg_advance_block_c.restype = c_i
    lib.rg_advance_block_c.argtypes = [
        c_vp, c_dp, c_dp, c_dp, c_dp,
        c_dp, c_d, c_d, c_i,
        c_dp, c_i, c_ip,
        c_i, c_dp, c_dp,
        c_d, c_dp,
    ]
    lib.rg_relax_axi_block_c.restype = c_d
    lib.rg_relax_axi_block_c.argtypes = [c_vp, c_dp, c_dp, c_d, c_d, c_d]

    c_llp = ctypes.POINTER(ctypes.c_longlong)
    lib.rg_reset_diag_c.restype = None
    lib.rg_reset_diag_c.argtypes = [c_vp]
    lib.rg_get_diag_c.restype = None
    lib.rg_get_diag_c.argtypes = [c_vp, c_llp]
    lib.rg_isentropic_inlet_c.restype = None
    lib.rg_isentropic_inlet_c.argtypes = [
        c_d, c_d, c_d, c_d, c_d, c_d, c_d,
        c_dp, c_dp, c_dp, c_dp,
    ]

    _LIB = lib
    return lib


# =============================================================================
# Exact Analytical Peng-Robinson (1976) Thermodynamics (NumPy Vectorized)
# =============================================================================

def pr_eos_params(p_r: float | None, Tc: float = 0.36, w_ac: float = 0.02, p_ref: float = P_BAR) -> dict:
    """Return exact Peng-Robinson parameters (ac=b=0 for ideal gas when p_r is None or <=0)."""
    if p_r is None or p_r <= 0.0:
        return dict(realgas=False, p_r=0.0, p_c=0.0, Tc=Tc, w_ac=w_ac, ac=0.0, b=0.0, kap=0.0)
    p_c = p_ref / float(p_r)
    ac = 0.457235529 * (R_GAS ** 2) * (Tc ** 2) / p_c
    b = 0.0777960739 * R_GAS * Tc / p_c
    kap = 0.37464 + 1.54226 * w_ac - 0.26992 * (w_ac ** 2)
    return dict(realgas=True, p_r=float(p_r), p_c=p_c, Tc=float(Tc), w_ac=float(w_ac), ac=ac, b=b, kap=kap)


def pr_K1_np(rho: np.ndarray | float, b: float):
    if b == 0.0:
        return rho
    br = b * np.asarray(rho, dtype=np.float64)
    return np.log((1.0 + (1.0 + SQRT2) * br) / (1.0 + (1.0 - SQRT2) * br)) / (2.0 * SQRT2 * b)


def pr_a_derivs_np(T: np.ndarray | float, eos: dict):
    T_s = np.maximum(np.asarray(T, dtype=np.float64), 1e-4)
    ac, Tc, kap = eos["ac"], eos["Tc"], eos["kap"]
    s = np.sqrt(T_s / Tc)
    g = 1.0 + kap * (1.0 - s)
    a = ac * g * g
    ap = -ac * kap * g / np.sqrt(T_s * Tc)
    app = ac * kap * (1.0 + kap) / (2.0 * T_s * np.sqrt(T_s * Tc))
    return a, ap, app


def pr_props_from_rho_T_np(rho: np.ndarray | float, T: np.ndarray | float, eos: dict) -> dict:
    r = np.asarray(rho, dtype=np.float64)
    Ts = np.maximum(np.asarray(T, dtype=np.float64), 1e-4)
    if not eos["realgas"]:
        p = r * R_GAS * Ts
        e = CV_IG * Ts
        c = np.sqrt(GAMMA_IG * R_GAS * Ts)
        cv = np.full_like(p, CV_IG, dtype=np.float64)
        cp = np.full_like(p, CP_IG, dtype=np.float64)
        Gam = np.full_like(p, GM1_IG, dtype=np.float64)
        Z = np.ones_like(p, dtype=np.float64)
        return dict(p=p, e=e, h=e + p / r, c=c, cv=cv, cp=cp, Gam=Gam, Z=Z,
                    dp_dT=r * R_GAS, dp_dr=R_GAS * Ts)
    b = eos["b"]
    a, ap, app = pr_a_derivs_np(Ts, eos)
    br = b * r
    omb = 1.0 - br
    D = 1.0 + 2.0 * br - br * br
    K1 = pr_K1_np(r, b)
    p = r * R_GAS * Ts / omb - a * r * r / D
    e = CV_IG * Ts + (Ts * ap - a) * K1
    cv = CV_IG + Ts * app * K1
    dp_dT = r * R_GAS / omb - ap * r * r / D
    dp_dr = R_GAS * Ts / (omb * omb) - 2.0 * a * r * (1.0 + br) / (D * D)
    cp = cv + (Ts / (r * r)) * (dp_dT ** 2) / dp_dr
    c2 = dp_dr + (Ts / (r * r * cv)) * (dp_dT ** 2)
    c = np.sqrt(np.maximum(c2, 1e-10))
    Gam = dp_dT / (r * cv)
    Z = p / (r * R_GAS * Ts)
    return dict(p=p, e=e, h=e + p / r, c=c, cv=cv, cp=cp, Gam=Gam, Z=Z, dp_dT=dp_dT, dp_dr=dp_dr)


def pr_rho_from_p_T_scalar(p: float, T: float, eos: dict) -> float:
    if not eos["realgas"]:
        return float(p / (R_GAS * T))
    ac, b, Tc, kap = eos["ac"], eos["b"], eos["Tc"], eos["kap"]
    a, _, _ = pr_a_derivs_np(T, eos)
    RT = R_GAS * T
    A = float(a) * p / (RT * RT)
    B = b * p / RT
    roots = np.roots([1.0, -(1.0 - B), A - 3.0 * B * B - 2.0 * B, -(A * B - B * B - B * B * B)])
    reals = np.sort(roots[np.abs(roots.imag) < 1e-9].real)
    phys = reals[reals > B]
    Z = float(phys[0]) if len(phys) > 0 else float(reals[-1])
    return float(p / (Z * RT))


def pr_T_e_c_from_rho_p_np(rho: np.ndarray, p: np.ndarray, eos: dict):
    r = np.maximum(np.asarray(rho, dtype=np.float64), 1e-10)
    ps = np.maximum(np.asarray(p, dtype=np.float64), 1e-10)
    if not eos["realgas"]:
        T = ps / (r * R_GAS)
        return T, ps * (1.0 / GM1_IG) / r, np.sqrt(GAMMA_IG * ps / r)
    ac, b, Tc, kap = eos["ac"], eos["b"], eos["Tc"], eos["kap"]
    r = np.minimum(r, 0.96 / b)
    br = b * r
    omb = 1.0 - br
    D = 1.0 + 2.0 * br - br * br
    r2_D = (r * r) / D
    opk = 1.0 + kap
    Aq = (r * R_GAS * Tc) / omb - ac * kap * kap * r2_D
    Bq = 2.0 * ac * kap * opk * r2_D
    Cq = -ps - ac * opk * opk * r2_D
    disc = np.maximum(Bq * Bq - 4.0 * Aq * Cq, 0.0)
    s = (-2.0 * Cq) / (Bq + np.sqrt(disc))
    T = np.maximum(Tc * s * s, 1e-4)
    prp = pr_props_from_rho_T_np(r, T, eos)
    return T, prp["e"], prp["c"]


def pr_p_T_c_from_rho_e_np(rho: np.ndarray, e: np.ndarray, eos: dict):
    r = np.maximum(np.asarray(rho, dtype=np.float64), 1e-10)
    es = np.asarray(e, dtype=np.float64)
    if not eos["realgas"]:
        T = np.maximum(es * GM1_IG, 1e-4)
        p = np.maximum(r * R_GAS * T, 1e-10)
        return p, T, np.sqrt(GAMMA_IG * p / r)
    ac, b, Tc, kap = eos["ac"], eos["b"], eos["Tc"], eos["kap"]
    r = np.minimum(r, 0.96 / b)
    K1 = pr_K1_np(r, b)
    opk = 1.0 + kap
    T = np.maximum((es + ac * opk * opk * K1) / CV_IG, 0.05)
    for _ in range(12):
        a, ap, app = pr_a_derivs_np(T, eos)
        f = CV_IG * T + (T * ap - a) * K1 - es
        df = CV_IG + T * app * K1
        dT = -f / df
        T = np.maximum(T + dT, 1e-4)
        if np.max(np.abs(dT / T)) <= 1e-13:
            break
    prp = pr_props_from_rho_T_np(r, T, eos)
    return np.maximum(prp["p"], 1e-10), T, prp["c"]


def pr_fundamental_derivative(rho: float, T: float, eos: dict) -> float:
    """Thompson's fundamental derivative of gasdynamics G = 1 + (rho/c)*(dc/drho)_s (exact centered isentropic FD)."""
    if not eos["realgas"]:
        return 0.5 * (GAMMA_IG + 1.0)
    pr0 = pr_props_from_rho_T_np(rho, T, eos)
    c0 = float(pr0["c"])
    Gam0 = float(pr0["Gam"])
    eps = 1e-5 * rho
    # Along constant entropy: (dT/drho)_s = T * Gam / rho
    dT_s = (T * Gam0 / rho) * eps
    c_p = float(pr_props_from_rho_T_np(rho + eps, T + dT_s, eos)["c"])
    c_m = float(pr_props_from_rho_T_np(rho - eps, T - dT_s, eos)["c"])
    dcdr_s = (c_p - c_m) / (2.0 * eps)
    return float(1.0 + (rho / c0) * dcdr_s)


def pr_isentropic_inlet_c_eval(p_in: float, T_in0: float, rho_in0: float, eos: dict) -> tuple[float, float, float, float]:
    """Call C99 exact Newton isentropic inlet; returns (rho, T, e, ds)."""
    lib = load_c_realgas_lib()
    ro, To, eo, dso = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    lib.rg_isentropic_inlet_c(
        float(p_in), float(T_in0), float(rho_in0),
        float(eos["ac"]), float(eos["b"]), float(eos["Tc"]), float(eos["kap"]),
        ctypes.byref(ro), ctypes.byref(To), ctypes.byref(eo), ctypes.byref(dso),
    )
    return float(ro.value), float(To.value), float(eo.value), float(dso.value)


def pr_matched_Qc(eos: dict, T_in: float = 1.0 / 3.0, T_b: float = T_B, p_ref: float = P_BAR) -> tuple[float, float, float]:
    """Return (Q_c, rho_in0, h_dep_diff) matching exact adiabatic burned temperature T_b at p_ref."""
    rho_in = pr_rho_from_p_T_scalar(p_ref, T_in, eos)
    rho_b = pr_rho_from_p_T_scalar(p_ref, T_b, eos)
    h_in = float(pr_props_from_rho_T_np(rho_in, T_in, eos)["h"])
    h_b = float(pr_props_from_rho_T_np(rho_b, T_b, eos)["h"])
    Qc_ig = CP_IG * (T_b - T_in)
    return float(h_b - h_in), float(rho_in), float((h_b - h_in) - Qc_ig)


def _c_dp(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _c_u8p(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_uint8)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


class RealGasCKernel:
    """Managed C99 6-equation 3D Peng-Robinson NS + Arrhenius kernel context."""

    def __init__(
        self,
        nx: int, nr: int, nth: int, mode_str: str,
        outer_wall_noslip: bool, has_baffles: bool, baffle_noslip: bool,
        has_feed: bool, f_nl: bool, f_check_valve: bool,
        cav_list: list[dict], has_noise: bool, track_open_budget: bool,
        limiter_id: int,
        M_c: float, mu: float, k_th: float, D_f: float,
        eos: dict, T_in0: float, rho_in0: float, Y_f_in: float, Q_c: float,
        Arxn: float, theta_a: float, n_rxn: float,
        f_psi: float, f_tau_inj: float, p_face_base: float, A_in_tot: float,
        cfl: float, noise_sigma: float, noise_t_off: float,
        g: dict, dn_wall: np.ndarray, p_in_base: np.ndarray,
        baffle_th_face: np.ndarray, baffle_slope_zero: np.ndarray,
        wf_noise: np.ndarray | None, noise_basis: np.ndarray | None,
    ):
        self.lib = load_c_realgas_lib()
        self.nx, self.nr, self.nth = nx, nr, nth
        self.n_cav = len(cav_list)
        mode_map = {"periodic_bump": 0, "closed": 1, "straight": 2, "bell_smooth": 3}
        mode_id = mode_map[mode_str]

        self._keep: list[np.ndarray] = []

        def keep_f(a):
            arr = np.ascontiguousarray(a, dtype=np.float64)
            self._keep.append(arr)
            return arr

        def keep_u8(a):
            arr = np.ascontiguousarray(a, dtype=np.uint8)
            self._keep.append(arr)
            return arr

        dx_c = keep_f(g["dx_c"]); dx_f = keep_f(g["dx_f"]); dx_span = keep_f(g["dx_span"])
        wL_xf = keep_f(g["wL_xf"]); wR_xf = keep_f(g["wR_xf"])
        deta_c = keep_f(g["deta_c"]); deta_f = keep_f(g["deta_f"]); deta_span = keep_f(g["deta_span"])
        wL_ef = keep_f(g["wL_ef"]); wR_ef = keep_f(g["wR_ef"])
        Rm = keep_f(g["Rm"]); V = keep_f(g["V"]); r_bar = keep_f(g["r_bar"])
        Sx = keep_f(g["Sx"]); r_xf = keep_f(g["r_xf"])
        Sm = keep_f(g["Sm"]); nxe = keep_f(g["nxe"]); nre = keep_f(g["nre"]); r_ef = keep_f(g["r_ef"])
        S_th = keep_f(g["S_th"]); r_thf = keep_f(g["r_thf"]); hoop = keep_f(g["hoop"])
        eta_Rp_c = keep_f(g["eta_Rp_c"]); eta_Rp_xf = keep_f(g["eta_Rp_xf"])
        dn_w = keep_f(dn_wall.reshape(-1))
        dA_in = keep_f(np.broadcast_to(g["dA_in"], (nr, nth)).copy())
        p_in_b = keep_f(np.broadcast_to(p_in_base, (nr, nth)).copy())
        b_tf = keep_u8(baffle_th_face); b_sz = keep_u8(baffle_slope_zero)

        if self.n_cav > 0:
            cav_Vk = keep_f([cv["Vk"] for cv in cav_list])
            cav_wH = keep_f([cv["wH"] for cv in cav_list])
            cav_xiH = keep_f([cv["xiH"] for cv in cav_list])
            cav_rnl = keep_f([cv["r_nl"] for cv in cav_list])
            cav_W = keep_f(np.stack([np.broadcast_to(cv["W"], (nr, nth)) for cv in cav_list], axis=0))
        else:
            cav_Vk = cav_wH = cav_xiH = cav_rnl = cav_W = None

        wfn = keep_f(wf_noise) if wf_noise is not None else None
        nbas = keep_f(noise_basis) if noise_basis is not None else None

        self.ctx = self.lib.rg_create_ctx(
            nx, nr, nth, mode_id,
            int(outer_wall_noslip), int(has_baffles), int(baffle_noslip),
            int(has_feed), int(f_nl), int(f_check_valve), self.n_cav,
            int(has_noise), int(track_open_budget), int(limiter_id),
            float(M_c), float(g["dth"]), float(mu), float(k_th), float(D_f),
            float(eos["ac"]), float(eos["b"]), float(eos["Tc"]), float(eos["kap"]),
            float(T_in0), float(rho_in0), float(Y_f_in), float(Q_c),
            float(Arxn), float(theta_a), float(n_rxn),
            float(f_psi), float(f_tau_inj), float(p_face_base), float(A_in_tot),
            float(cfl), float(noise_sigma), float(noise_t_off),
            _c_dp(dx_c), _c_dp(dx_f), _c_dp(dx_span), _c_dp(wL_xf), _c_dp(wR_xf),
            _c_dp(deta_c), _c_dp(deta_f), _c_dp(deta_span), _c_dp(wL_ef), _c_dp(wR_ef),
            _c_dp(Rm), _c_dp(V), _c_dp(r_bar), _c_dp(Sx), _c_dp(r_xf),
            _c_dp(Sm), _c_dp(nxe), _c_dp(nre), _c_dp(r_ef),
            _c_dp(S_th), _c_dp(r_thf), _c_dp(hoop), _c_dp(eta_Rp_c), _c_dp(eta_Rp_xf), _c_dp(dn_w),
            _c_dp(dA_in), _c_dp(p_in_b),
            _c_u8p(b_tf), _c_u8p(b_sz),
            _c_dp(cav_Vk), _c_dp(cav_wH), _c_dp(cav_xiH), _c_dp(cav_rnl), _c_dp(cav_W),
            _c_dp(wfn), _c_dp(nbas),
        )
        if not self.ctx:
            raise RuntimeError("rg_create_ctx failed")

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.rg_free_ctx(self.ctx)
            self.ctx = None

    def __del__(self):
        self.close()

    def compute_rhs(self, Q: np.ndarray, m_inj: float,
                    cav_Pc: np.ndarray | None = None, cav_qt: np.ndarray | None = None,
                    q_noise: np.ndarray | None = None):
        Q_c = np.ascontiguousarray(Q, dtype=np.float64)
        res = np.zeros_like(Q_c)
        dPc = np.zeros(max(self.n_cav, 1), dtype=np.float64)
        dqt = np.zeros(max(self.n_cav, 1), dtype=np.float64)
        dm = ctypes.c_double(0.0)
        bf = np.zeros(2, dtype=np.float64)
        Pc_c = np.ascontiguousarray(cav_Pc, dtype=np.float64) if cav_Pc is not None else None
        qt_c = np.ascontiguousarray(cav_qt, dtype=np.float64) if cav_qt is not None else None
        qn_c = np.ascontiguousarray(q_noise, dtype=np.float64) if q_noise is not None else None
        self.lib.rg_compute_rhs_c(
            self.ctx, _c_dp(Q_c), _c_dp(Pc_c), _c_dp(qt_c), float(m_inj), _c_dp(qn_c),
            _c_dp(res), _c_dp(dPc), _c_dp(dqt), ctypes.byref(dm), _c_dp(bf),
        )
        return res, dPc[:self.n_cav], dqt[:self.n_cav], float(dm.value), bf

    def advance_block(
        self, Q: np.ndarray, m_inj: float, t_now: float, t_target: float,
        fixed_dt: float, max_steps: int,
        cav_Pc: np.ndarray | None = None, cav_qt: np.ndarray | None = None,
        dW_block: np.ndarray | None = None, dW_idx: int = 0,
        check_cons: bool = False, init_cons: np.ndarray | None = None,
        max_cons_err: np.ndarray | None = None, dt_cap: float = 1e9,
        cum_open_flux: np.ndarray | None = None,
    ):
        assert Q.flags["C_CONTIGUOUS"] and Q.dtype == np.float64
        m_io = ctypes.c_double(float(m_inj))
        t_io = ctypes.c_double(float(t_now))
        idx_io = ctypes.c_int(int(dW_idx))
        n_dW = int(dW_block.shape[0]) if dW_block is not None else 0
        steps = self.lib.rg_advance_block_c(
            self.ctx, _c_dp(Q), _c_dp(cav_Pc), _c_dp(cav_qt), ctypes.byref(m_io),
            ctypes.byref(t_io), float(t_target), float(fixed_dt), int(max_steps),
            _c_dp(dW_block), n_dW, ctypes.byref(idx_io),
            int(check_cons), _c_dp(init_cons), _c_dp(max_cons_err),
            float(dt_cap), _c_dp(cum_open_flux),
        )
        return steps, float(t_io.value), float(m_io.value), int(idx_io.value)

    def reset_diag(self):
        self.lib.rg_reset_diag_c(self.ctx)

    def get_diag(self) -> dict[str, int]:
        arr = (ctypes.c_longlong * 5)()
        self.lib.rg_get_diag_c(self.ctx, arr)
        return dict(
            spinodal=int(arr[0]),
            subcrit_dome=int(arr[1]),
            p_clamp=int(arr[2]),
            c2_clamp=int(arr[3]),
            T_clamp=int(arr[4]),
        )

    def relax_axi_block(self, Q: np.ndarray, t_now: float, t_target: float, dt_cap: float, rhs_tol: float):
        assert Q.flags["C_CONTIGUOUS"] and Q.dtype == np.float64
        t_io = ctypes.c_double(float(t_now))
        rhs_max = self.lib.rg_relax_axi_block_c(
            self.ctx, _c_dp(Q), ctypes.byref(t_io), float(t_target), float(dt_cap), float(rhs_tol)
        )
        return float(rhs_max), float(t_io.value)
