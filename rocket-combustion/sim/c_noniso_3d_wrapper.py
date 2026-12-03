"""Auto-compiling ctypes wrapper for c_noniso_3d_kernel.c (11-eq Non-Isothermal Euler-Euler Spray)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

CACHE_BUILD_DIR = Path.home() / ".cache" / "marcelolx-math" / "build"
C_SRC_PATH = Path(__file__).resolve().parent / "c_noniso_3d_kernel.c"

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_TRIED: bool = False
_KERNEL_SHA_CACHE: str | None = None

_c_dbl_p = ctypes.POINTER(ctypes.c_double)
_c_u8_p = ctypes.POINTER(ctypes.c_uint8)
_c_void_p = ctypes.c_void_p
_c_int = ctypes.c_int
_c_dbl = ctypes.c_double

LIMITER_MAP = {"van_leer": 0, "minmod": 1, "van_albada": 2}


def _ptr_f64(arr: np.ndarray | None):
    return _c_dbl_p() if arr is None else arr.ctypes.data_as(_c_dbl_p)


def _ptr_u8(arr: np.ndarray | None):
    return _c_u8_p() if arr is None else arr.ctypes.data_as(_c_u8_p)


def get_kernel_sha() -> str:
    global _KERNEL_SHA_CACHE
    if _KERNEL_SHA_CACHE is None:
        _KERNEL_SHA_CACHE = hashlib.sha256(C_SRC_PATH.read_bytes()).hexdigest()[:12]
    return _KERNEL_SHA_CACHE


def load_c_noniso_lib() -> ctypes.CDLL:
    global _LIB_CACHE, _LIB_TRIED
    if _LIB_TRIED and _LIB_CACHE is not None:
        return _LIB_CACHE
    _LIB_TRIED = True
    h = get_kernel_sha()
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    CACHE_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    lib_path = CACHE_BUILD_DIR / f"libnoniso3d_{h}{ext}"
    if not lib_path.exists():
        tmp_path = CACHE_BUILD_DIR / f"libnoniso3d_{h}_{os.getpid()}{ext}"
        cmd = [
            "cc", "-O3", "-mcpu=native", "-ffp-contract=off", "-Wall", "-Wextra",
            "-shared", "-fPIC", str(C_SRC_PATH), "-lm", "-o", str(tmp_path),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_path, lib_path)
    lib = ctypes.CDLL(str(lib_path))

    lib.ni_ctx_create.restype = _c_void_p
    lib.ni_ctx_create.argtypes = [
        _c_int, _c_int, _c_int, _c_int, _c_int,
        _c_int, _c_int, _c_int, _c_int, _c_int,
        _c_int, _c_int, _c_int, _c_int,
        _c_int, _c_int,
        _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl,
        _c_dbl, _c_dbl, _c_dbl, _c_dbl,
        _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl,
        _c_dbl, _c_dbl, _c_dbl,
        _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl,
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
    lib.ni_ctx_destroy.restype = None
    lib.ni_ctx_destroy.argtypes = [_c_void_p]

    lib.ni_compute_rhs_c.restype = None
    lib.ni_compute_rhs_c.argtypes = [
        _c_void_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl, _c_dbl_p,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
    ]
    lib.ni_max_inv_dt_c.restype = _c_dbl
    lib.ni_max_inv_dt_c.argtypes = [_c_void_p, _c_dbl_p]

    lib.ni_advance_rk2_block_c.restype = _c_int
    lib.ni_advance_rk2_block_c.argtypes = [
        _c_void_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl, _c_dbl, _c_int, _c_dbl_p, _c_int,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
    ]
    lib.ni_relax_axi_block_c.restype = _c_dbl
    lib.ni_relax_axi_block_c.argtypes = [
        _c_void_p, _c_dbl_p, _c_int, _c_dbl, _c_dbl, _c_dbl,
    ]
    _LIB_CACHE = lib
    return lib


class NonIsoCKernel:
    """Contiguous ctypes bridge for the 11-equation non-isothermal Euler-Euler C99 kernel."""

    def __init__(
        self,
        nx: int, nr: int, nth: int, mode_str: str, init_type: str,
        outer_wall_noslip: bool, has_baffles: bool, baffle_noslip: bool,
        has_feed: bool, f_nl: bool, f_check_valve: bool,
        cavs: list[dict], has_noise: bool, track_open_budget: bool, slip_mode: int,
        M_c: float, mu: float, k_th: float, D_v: float,
        sp: dict, Q_c: float, L_vap: float,
        f_psi: float, f_tau_inj: float, p_face_base: float, A_in_tot: float,
        cfl: float, noise_sigma: float, noise_t_off: float,
        g: dict, dn_wall: np.ndarray, p_in_base: np.ndarray,
        baffle_th_face: np.ndarray, baffle_slope_zero: np.ndarray,
        wf_noise: np.ndarray | None, noise_basis: np.ndarray | None,
    ):
        self.lib = load_c_noniso_lib()
        self.nx, self.nr, self.nth = int(nx), int(nr), int(nth)
        if mode_str == "periodic_bump":
            mode_id = 0
        elif mode_str == "closed" or init_type == "quiescent":
            mode_id = 1
        elif mode_str == "straight":
            mode_id = 2
        else:
            mode_id = 3

        lim_raw = sp.get("limiter", "van_leer")
        lim_id = int(lim_raw) if isinstance(lim_raw, int) else LIMITER_MAP[str(lim_raw)]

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
        self.ctx = self.lib.ni_ctx_create(
            nx, nr, nth, mode_id, int(outer_wall_noslip),
            int(has_baffles), int(baffle_noslip), int(has_feed), int(f_nl), int(f_check_valve),
            self.n_cav, int(has_noise), int(track_open_budget), int(slip_mode),
            lim_id, int(sp.get("heatup_gate", 0)),
            float(M_c), float(g["dth"]), float(mu), float(k_th), float(D_v),
            float(sp["Theta"]), float(sp["Y_l_in"]), float(Q_c), float(L_vap),
            float(sp["kv"]), float(sp["Arxn"]), float(sp["theta_a"]), float(sp["n_rxn"]),
            float(sp.get("alpha_p", sp.get("ap", 0.3))), float(sp.get("alpha_T", sp.get("aT", 0.5))),
            float(sp["beta_u"]), float(sp["eps_u"]), float(sp["tau_d"]),
            float(sp.get("kappa_c", 0.0)), float(sp.get("tau_T", 0.55)),
            float(sp.get("beta_T", 0.0)), float(sp.get("T_boil", 0.45)), float(sp.get("dT_boil", 0.05)),
            float(f_psi), float(f_tau_inj), float(p_face_base), float(A_in_tot),
            float(cfl), float(noise_sigma), float(noise_t_off),
            _ptr_f64(b["dx_c"]), _ptr_f64(b["dx_f"]), _ptr_f64(b["dx_span"]),
            _ptr_f64(b["wL_xf"]), _ptr_f64(b["wR_xf"]),
            _ptr_f64(b["deta_c"]), _ptr_f64(b["deta_f"]), _ptr_f64(b["deta_span"]),
            _ptr_f64(b["wL_ef"]), _ptr_f64(b["wR_ef"]),
            _ptr_f64(b["Rm"]), _ptr_f64(b["V"]), _ptr_f64(b["r_bar"]),
            _ptr_f64(b["Sx"]), _ptr_f64(b["r_xf"]),
            _ptr_f64(b["Sm"]), _ptr_f64(b["nxe"]), _ptr_f64(b["nre"]), _ptr_f64(b["r_ef"]),
            _ptr_f64(b["S_th"]), _ptr_f64(b["r_thf"]), _ptr_f64(b["hoop"]),
            _ptr_f64(b["eta_Rp_c"]), _ptr_f64(b["eta_Rp_xf"]), _ptr_f64(b["dn_wall"]),
            _ptr_f64(b["dA_in"]), _ptr_f64(b["p_in_base"]),
            _ptr_u8(b["baffle_th_face"]), _ptr_u8(b["baffle_slope_zero"]),
            _ptr_f64(b["cav_Vk"]), _ptr_f64(b["cav_wH"]), _ptr_f64(b["cav_xiH"]),
            _ptr_f64(b["cav_rnl"]), _ptr_f64(b["cav_W"]),
            _ptr_f64(b["wf_noise"]), _ptr_f64(b["noise_basis"]),
        )
        if not self.ctx:
            raise RuntimeError("ni_ctx_create failed")

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.ni_ctx_destroy(self.ctx)
            self.ctx = None

    def __del__(self):
        self.close()

    def compute_rhs(self, Q: np.ndarray, m_inj_now: float = 0.0, q_noise: np.ndarray | None = None):
        Q = np.ascontiguousarray(Q, dtype=np.float64)
        res = np.empty_like(Q)
        dPc = np.zeros(max(self.n_cav, 1), dtype=np.float64)
        dqt = np.zeros(max(self.n_cav, 1), dtype=np.float64)
        dm = ctypes.c_double(0.0)
        bf = np.zeros(2, dtype=np.float64)
        self.lib.ni_compute_rhs_c(
            self.ctx, _ptr_f64(Q),
            _ptr_f64(self.cav_Pc) if self.n_cav > 0 else _c_dbl_p(),
            _ptr_f64(self.cav_qt) if self.n_cav > 0 else _c_dbl_p(),
            float(m_inj_now), _ptr_f64(q_noise),
            _ptr_f64(res), _ptr_f64(dPc), _ptr_f64(dqt), ctypes.byref(dm), _ptr_f64(bf),
        )
        return res, dPc[:self.n_cav], dqt[:self.n_cav], dm.value, bf

    def advance_block(
        self, Q: np.ndarray, m_inj: float, t: float, t_end: float, fixed_dt: float,
        n_sub: int, noise_xi: np.ndarray | None, noise_is_dW: bool,
        init_inv: np.ndarray | None, max_cons: np.ndarray, min_species: float,
        cum_open_flux: np.ndarray,
    ):
        m_io = ctypes.c_double(m_inj)
        t_io = ctypes.c_double(t)
        msp_io = ctypes.c_double(min_species)
        dt_sum = ctypes.c_double(0.0)
        steps = self.lib.ni_advance_rk2_block_c(
            self.ctx, _ptr_f64(Q),
            _ptr_f64(self.cav_Pc) if self.n_cav > 0 else _c_dbl_p(),
            _ptr_f64(self.cav_qt) if self.n_cav > 0 else _c_dbl_p(),
            ctypes.byref(m_io), ctypes.byref(t_io),
            float(t_end), float(fixed_dt), int(n_sub),
            _ptr_f64(noise_xi), int(noise_is_dW),
            _ptr_f64(init_inv), _ptr_f64(max_cons), ctypes.byref(msp_io),
            _ptr_f64(cum_open_flux), ctypes.byref(dt_sum),
        )
        return int(steps), m_io.value, t_io.value, msp_io.value, dt_sum.value

    def relax_axi_block(self, Q: np.ndarray, n_iters: int, cfl_adv=0.38, cfl_diff=0.38, cfl_ch=0.28) -> float:
        return float(self.lib.ni_relax_axi_block_c(
            self.ctx, _ptr_f64(Q), int(n_iters), float(cfl_adv), float(cfl_diff), float(cfl_ch),
        ))
