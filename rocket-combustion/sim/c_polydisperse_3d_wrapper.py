"""Auto-compiling ctypes wrapper for c_polydisperse_3d_kernel.c (14-eq Polydisperse + Breakup)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

CACHE_BUILD_DIR = Path.home() / ".cache" / "marcelolx-math" / "build"
C_SRC_PATH = Path(__file__).resolve().parent / "c_polydisperse_3d_kernel.c"

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_TRIED: bool = False

_c_dbl_p = ctypes.POINTER(ctypes.c_double)
_c_u8_p = ctypes.POINTER(ctypes.c_uint8)
_c_void_p = ctypes.c_void_p
_c_int = ctypes.c_int
_c_dbl = ctypes.c_double


def _ptr_f64(arr: np.ndarray | None):
    return _c_dbl_p() if arr is None else arr.ctypes.data_as(_c_dbl_p)


def _ptr_u8(arr: np.ndarray | None):
    return _c_u8_p() if arr is None else arr.ctypes.data_as(_c_u8_p)


def get_kernel_sha() -> str:
    return hashlib.sha256(C_SRC_PATH.read_bytes()).hexdigest()[:12]


def load_c_polydisperse_lib() -> ctypes.CDLL:
    global _LIB_CACHE, _LIB_TRIED
    if _LIB_TRIED and _LIB_CACHE is not None:
        return _LIB_CACHE
    _LIB_TRIED = True
    h = get_kernel_sha()
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    CACHE_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    lib_path = CACHE_BUILD_DIR / f"libpolydisperse3d_{h}{ext}"
    if not lib_path.exists():
        tmp_path = CACHE_BUILD_DIR / f"libpolydisperse3d_{h}_{os.getpid()}{ext}"
        cmd = [
            "cc", "-O3", "-mcpu=native", "-ffp-contract=off", "-Wall", "-Wextra",
            "-shared", "-fPIC", str(C_SRC_PATH), "-lm", "-o", str(tmp_path),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_path, lib_path)
    lib = ctypes.CDLL(str(lib_path))

    lib.pd_ctx_create.restype = _c_void_p
    lib.pd_ctx_create.argtypes = [
        _c_int, _c_int, _c_int, _c_int, _c_int,
        _c_int, _c_int, _c_int, _c_int, _c_int,
        _c_int, _c_int, _c_int, _c_int, _c_int, _c_int,
        _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl,
        _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl,
        _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl,
        _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl,
        _c_dbl, _c_dbl,
        _c_dbl, _c_dbl, _c_dbl, _c_dbl,
        _c_dbl, _c_dbl, _c_dbl,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl_p, _c_dbl_p,
        _c_u8_p, _c_u8_p,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl_p, _c_dbl_p,
    ]
    lib.pd_ctx_destroy.restype = None
    lib.pd_ctx_destroy.argtypes = [_c_void_p]

    lib.pd_compute_rhs_c.restype = None
    lib.pd_compute_rhs_c.argtypes = [
        _c_void_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl, _c_dbl_p,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
    ]
    lib.pd_max_inv_dt_c.restype = _c_dbl
    lib.pd_max_inv_dt_c.argtypes = [_c_void_p, _c_dbl_p]

    lib.pd_advance_rk2_block_c.restype = _c_int
    lib.pd_advance_rk2_block_c.argtypes = [
        _c_void_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl, _c_dbl, _c_int, _c_dbl_p, _c_int,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
    ]
    _LIB_CACHE = lib
    return lib


class PolydisperseCKernel:
    """Contiguous ctypes bridge for the 14-equation polydisperse + secondary breakup C99 kernel."""

    def __init__(
        self,
        nx: int, nr: int, nth: int, mode_str: str, init_type: str,
        outer_wall_noslip: bool, has_baffles: bool, baffle_noslip: bool,
        has_feed: bool, f_nl: bool, f_check_valve: bool,
        cavs: list[dict], has_noise: bool, track_open_budget: bool,
        slip_mode: int, brk_mode: int,
        M_c: float, mu: float, k_th: float, D_v: float,
        sp: dict, Q_c: float, L_vap: float,
        f_psi: float, f_tau_inj: float, p_face_base: float, A_in_tot: float,
        cfl: float, noise_sigma: float, noise_t_off: float,
        g: dict, dn_wall: np.ndarray, p_in_base: np.ndarray,
        baffle_th_face: np.ndarray, baffle_slope_zero: np.ndarray,
        wf_noise: np.ndarray | None, noise_basis: np.ndarray | None,
        limiter_id: int = 0,
    ):
        self.lib = load_c_polydisperse_lib()
        self.nx, self.nr, self.nth = int(nx), int(nr), int(nth)
        if mode_str == "periodic_bump":
            mode_id = 0
        elif mode_str == "closed" or init_type == "quiescent":
            mode_id = 1
        elif mode_str == "straight":
            mode_id = 2
        else:
            mode_id = 3

        def f64(a):
            return np.ascontiguousarray(a, dtype=np.float64)

        self._bufs = {
            "dx_c": f64(g["dx_c"]), "dx_f": f64(g["dx_f"]), "dx_span": f64(g["dx_span"]),
            "wL_xf": f64(g["wL_xf"]), "wR_xf": f64(g["wR_xf"]),
            "deta_c": f64(g["deta_c"]), "deta_f": f64(g["deta_f"]), "deta_span": f64(g["deta_span"]),
            "wL_ef": f64(g["wL_ef"]), "wR_ef": f64(g["wR_ef"]),
            "Rm": f64(g["Rm"]),
            "V": f64(g["V"][:, :, 0]), "r_bar": f64(g["r_bar"][:, :, 0]),
            "Sx": f64(g["Sx"][:, :, 0]), "r_xf": f64(g["r_xf"][:, :, 0]),
            "Sm": f64(g["Sm"][:, :, 0]), "nxe": f64(g["nxe"][:, :, 0]),
            "nre": f64(g["nre"][:, :, 0]), "r_ef": f64(g["r_ef"][:, :, 0]),
            "S_th": f64(g["S_th"][:, :, 0]), "r_thf": f64(g["r_thf"][:, :, 0]),
            "hoop": f64(g["hoop"][:, :, 0]), "eta_Rp_c": f64(g["eta_Rp_c"][:, :, 0]),
            "eta_Rp_xf": f64(g["eta_Rp_xf"][:, :, 0]),
            "dn_wall": f64(dn_wall[:, 0] if dn_wall.ndim > 1 else dn_wall),
            "dA_in": f64(g["dA_in"]), "p_in_base": f64(p_in_base),
            "baffle_th_face": np.ascontiguousarray(baffle_th_face, dtype=np.uint8),
            "baffle_slope_zero": np.ascontiguousarray(baffle_slope_zero, dtype=np.uint8),
        }

        if cavs:
            Vk_l, wH_l, xiH_l, rnl_l, W_l, Pc_l, qt_l = [], [], [], [], [], [], []
            for cf in cavs:
                nc = len(cf["Pc"])
                Vk_l.extend([cf["V_k"]] * nc); wH_l.extend([cf["wH"]] * nc)
                xiH_l.extend([cf["xiH"]] * nc); rnl_l.extend([cf["r_nl"]] * nc)
                W_l.append(cf["W"]); Pc_l.append(cf["Pc"]); qt_l.append(cf["qt"])
            self.n_cav = len(Vk_l)
            self._bufs["cav_Vk"] = f64(Vk_l); self._bufs["cav_wH"] = f64(wH_l)
            self._bufs["cav_xiH"] = f64(xiH_l); self._bufs["cav_rnl"] = f64(rnl_l)
            self._bufs["cav_W"] = f64(np.concatenate(W_l, axis=0))
            self.cav_Pc = f64(np.concatenate(Pc_l, axis=0))
            self.cav_qt = f64(np.concatenate(qt_l, axis=0))
        else:
            self.n_cav = 0
            for k in ("cav_Vk", "cav_wH", "cav_xiH", "cav_rnl", "cav_W"):
                self._bufs[k] = None
            self.cav_Pc = f64(np.zeros(1)); self.cav_qt = f64(np.zeros(1))

        self._bufs["wf_noise"] = f64(wf_noise[:, 0, 0]) if wf_noise is not None else None
        self._bufs["noise_basis"] = f64(noise_basis) if noise_basis is not None else None

        b = self._bufs
        self.ctx = self.lib.pd_ctx_create(
            nx, nr, nth, mode_id, int(outer_wall_noslip),
            int(has_baffles), int(baffle_noslip), int(has_feed), int(f_nl), int(f_check_valve),
            self.n_cav, int(has_noise), int(track_open_budget), int(slip_mode), int(brk_mode), int(limiter_id),
            float(M_c), float(g["dth"]), float(mu), float(k_th), float(D_v),
            float(sp["Theta"]), float(sp["Y_l_in"]), float(sp.get("f_c_in", 1.0)), float(Q_c), float(L_vap),
            float(sp["kv_c"]), float(sp["kv_f"]), float(sp["Arxn"]), float(sp["theta_a"]), float(sp["n_rxn"]),
            float(sp["alpha_p"]), float(sp["alpha_T"]),
            float(sp.get("beta_u_c", 0.0)), float(sp.get("beta_u_f", 0.0)),
            float(sp.get("eps_u", 0.02)), float(sp.get("tau_c", 5.0)), float(sp.get("tau_f", 0.55)),
            float(sp.get("k_brk", 0.0)), float(sp.get("s_crit", 0.25)),
            float(f_psi) if np.isfinite(f_psi) else 1e30, float(f_tau_inj), float(p_face_base), float(A_in_tot),
            float(cfl), float(noise_sigma), float(noise_t_off) if np.isfinite(noise_t_off) else 1e30,
            _ptr_f64(b["dx_c"]), _ptr_f64(b["dx_f"]), _ptr_f64(b["dx_span"]), _ptr_f64(b["wL_xf"]), _ptr_f64(b["wR_xf"]),
            _ptr_f64(b["deta_c"]), _ptr_f64(b["deta_f"]), _ptr_f64(b["deta_span"]), _ptr_f64(b["wL_ef"]), _ptr_f64(b["wR_ef"]),
            _ptr_f64(b["Rm"]), _ptr_f64(b["V"]), _ptr_f64(b["r_bar"]), _ptr_f64(b["Sx"]), _ptr_f64(b["r_xf"]),
            _ptr_f64(b["Sm"]), _ptr_f64(b["nxe"]), _ptr_f64(b["nre"]), _ptr_f64(b["r_ef"]),
            _ptr_f64(b["S_th"]), _ptr_f64(b["r_thf"]), _ptr_f64(b["hoop"]),
            _ptr_f64(b["eta_Rp_c"]), _ptr_f64(b["eta_Rp_xf"]), _ptr_f64(b["dn_wall"]),
            _ptr_f64(b["dA_in"]), _ptr_f64(b["p_in_base"]),
            _ptr_u8(b["baffle_th_face"]), _ptr_u8(b["baffle_slope_zero"]),
            _ptr_f64(b["cav_Vk"]), _ptr_f64(b["cav_wH"]), _ptr_f64(b["cav_xiH"]), _ptr_f64(b["cav_rnl"]), _ptr_f64(b["cav_W"]),
            _ptr_f64(b["wf_noise"]), _ptr_f64(b["noise_basis"]),
        )
        if not self.ctx:
            raise RuntimeError("pd_ctx_create failed")

    def compute_rhs(self, Q: np.ndarray, m_inj_now: float, q_noise_step: np.ndarray | None = None):
        if Q.shape != (14, self.nx, self.nr, self.nth):
            raise ValueError(f"Q shape {Q.shape} != {(14, self.nx, self.nr, self.nth)}")
        Q_c = np.ascontiguousarray(Q, dtype=np.float64)
        res = np.empty_like(Q_c)
        dPc = np.zeros(max(self.n_cav, 1), dtype=np.float64)
        dqt = np.zeros(max(self.n_cav, 1), dtype=np.float64)
        dm = ctypes.c_double(0.0)
        bf = np.zeros(2, dtype=np.float64)
        brk = ctypes.c_double(0.0)
        qn = np.ascontiguousarray(q_noise_step, dtype=np.float64) if q_noise_step is not None else None
        self.lib.pd_compute_rhs_c(
            self.ctx, _ptr_f64(Q_c), _ptr_f64(self.cav_Pc), _ptr_f64(self.cav_qt),
            float(m_inj_now), _ptr_f64(qn),
            _ptr_f64(res), _ptr_f64(dPc), _ptr_f64(dqt), ctypes.byref(dm), _ptr_f64(bf), ctypes.byref(brk),
        )
        return res, dPc, dqt, dm.value, bf, brk.value

    def max_inv_dt(self, Q: np.ndarray) -> float:
        Q_c = np.ascontiguousarray(Q, dtype=np.float64)
        return float(self.lib.pd_max_inv_dt_c(self.ctx, _ptr_f64(Q_c)))

    def advance_block(
        self, Q: np.ndarray, m_inj: float, t: float, t_end: float, fixed_dt: float | None,
        n_sub: int, noise_xi: np.ndarray | None, noise_is_dW: bool,
        init_inv: np.ndarray, max_cons: np.ndarray, min_species: float,
        cum_open_flux: np.ndarray, cum_brk_mass: float, peak_brk_rate: float, dt_sum: float,
    ):
        if Q.shape != (14, self.nx, self.nr, self.nth) or not Q.flags["C_CONTIGUOUS"]:
            raise ValueError(f"Q must be C-contiguous with shape {(14, self.nx, self.nr, self.nth)}, got {Q.shape}")
        m_c = ctypes.c_double(m_inj); t_c = ctypes.c_double(t)
        msp_c = ctypes.c_double(min_species); dts_c = ctypes.c_double(dt_sum)
        cbm_c = ctypes.c_double(cum_brk_mass); pbr_c = ctypes.c_double(peak_brk_rate)
        xi_c = np.ascontiguousarray(noise_xi, dtype=np.float64) if noise_xi is not None else None
        n_done = self.lib.pd_advance_rk2_block_c(
            self.ctx, _ptr_f64(Q), _ptr_f64(self.cav_Pc), _ptr_f64(self.cav_qt),
            ctypes.byref(m_c), ctypes.byref(t_c), float(t_end),
            float(fixed_dt) if fixed_dt is not None else -1.0,
            int(n_sub), _ptr_f64(xi_c), int(noise_is_dW),
            _ptr_f64(init_inv), _ptr_f64(max_cons), ctypes.byref(msp_c),
            _ptr_f64(cum_open_flux), ctypes.byref(cbm_c), ctypes.byref(pbr_c), ctypes.byref(dts_c),
        )
        return int(n_done), m_c.value, t_c.value, msp_c.value, cbm_c.value, pbr_c.value, dts_c.value

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.pd_ctx_destroy(self.ctx)
            self.ctx = None

    def __del__(self):
        self.close()
