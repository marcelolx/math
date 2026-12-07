"""Auto-compiling ctypes wrapper for c_pogo_3d_kernel.c (11-eq Non-Isothermal Spray + 6-State Feed Accumulator & Active Servo-Valve)."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

CACHE_BUILD_DIR = Path.home() / ".cache" / "marcelolx-math" / "build"
C_SRC_PATH = Path(__file__).resolve().parent / "c_pogo_3d_kernel.c"

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_TRIED: bool = False
_KERNEL_SHA_CACHE: str | None = None

_c_dbl_p = ctypes.POINTER(ctypes.c_double)
_c_u8_p = ctypes.POINTER(ctypes.c_uint8)
_c_void_p = ctypes.c_void_p
_c_int = ctypes.c_int
_c_dbl = ctypes.c_double

LIMITER_MAP = {"van_leer": 0, "minmod": 1, "van_albada": 2}
NFEED = 6


def _ptr_f64(arr: np.ndarray | None):
    return _c_dbl_p() if arr is None else arr.ctypes.data_as(_c_dbl_p)


def _ptr_u8(arr: np.ndarray | None):
    return _c_u8_p() if arr is None else arr.ctypes.data_as(_c_u8_p)


def get_kernel_sha() -> str:
    global _KERNEL_SHA_CACHE
    if _KERNEL_SHA_CACHE is None:
        _KERNEL_SHA_CACHE = hashlib.sha256(C_SRC_PATH.read_bytes()).hexdigest()[:12]
    return _KERNEL_SHA_CACHE


def load_c_pogo_lib() -> ctypes.CDLL:
    global _LIB_CACHE, _LIB_TRIED
    if _LIB_TRIED and _LIB_CACHE is not None:
        return _LIB_CACHE
    _LIB_TRIED = True
    h = get_kernel_sha()
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    CACHE_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    lib_path = CACHE_BUILD_DIR / f"libpogo3d_{h}{ext}"
    if not lib_path.exists():
        tmp_path = CACHE_BUILD_DIR / f"libpogo3d_{h}_{os.getpid()}{ext}"
        cmd = [
            "cc", "-O3", "-mcpu=native", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", str(C_SRC_PATH), "-lm", "-o", str(tmp_path),
        ]
        env = dict(os.environ)
        if sys.platform == "darwin" and Path("/Library/Developer/CommandLineTools").exists():
            env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
        subprocess.run(cmd, check=True, env=env, stdin=subprocess.DEVNULL)
        os.replace(tmp_path, lib_path)
    lib = ctypes.CDLL(str(lib_path))

    lib.pogo_ctx_create.restype = _c_void_p
    lib.pogo_ctx_create.argtypes = (
        [_c_int] * 18
        + [_c_dbl] * 44
        + [_c_dbl_p] * 27
        + [_c_u8_p] * 2
        + [_c_dbl_p] * 7
    )
    lib.pogo_ctx_destroy.restype = None
    lib.pogo_ctx_destroy.argtypes = [_c_void_p]

    lib.pogo_compute_rhs_c.restype = None
    lib.pogo_compute_rhs_c.argtypes = [
        _c_void_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
    ]
    lib.pogo_max_inv_dt_c.restype = _c_dbl
    lib.pogo_max_inv_dt_c.argtypes = [_c_void_p, _c_dbl_p, _c_dbl_p]

    lib.pogo_advance_rk2_block_c.restype = _c_int
    lib.pogo_advance_rk2_block_c.argtypes = [
        _c_void_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl, _c_dbl, _c_int, _c_dbl_p, _c_int,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
    ]
    lib.pogo_relax_axi_block_c.restype = _c_dbl
    lib.pogo_relax_axi_block_c.argtypes = [
        _c_void_p, _c_dbl_p, _c_int, _c_dbl, _c_dbl, _c_dbl,
    ]
    _LIB_CACHE = lib
    return lib


def pogo_feed_admittance(s: complex, fp: dict) -> complex:
    """Exact linearized dimensionless feed admittance Y(s) = -(m_inj_hat / M_c) / dp_face_hat."""
    mode = int(fp.get("feed_mode", 0))
    if mode == 0:
        psi = float(fp["psi"])
        tau = float(fp["tau_inj"])
        return 1.0 / (2.0 * psi * (1.0 + s * tau))

    G_act = 0.0j
    if mode in (2, 3):
        Kp = float(fp.get("Kp", 0.0))
        Kd = float(fp.get("Kd", 0.0))
        tau_df = float(fp.get("tau_df", 0.5))
        wv = float(fp.get("w_v", 0.0))
        zetav = float(fp.get("zeta_v", 0.5))
        tau_act = float(fp.get("tau_act", 0.0))
        Gc = Kp + (Kd * s / (1.0 + s * tau_df) if tau_df > 0.0 else 0.0)
        if wv > 0.0:
            Gv = (wv * wv) / (s * s + 2.0 * zetav * wv * s + wv * wv)
        elif tau_act > 0.0:
            Gv = 1.0 / (1.0 + s * tau_act)
        else:
            Gv = 1.0
        G_act = Gc * Gv

    if mode == 2:
        psi = float(fp["psi"])
        tau = float(fp["tau_inj"])
        return (1.0 - G_act) / (2.0 * psi * (1.0 + s * tau))

    # mode == 1 (passive 2-branch accumulator) or 3 (hybrid)
    psi_u = float(fp["psi_u"])
    psi_d = float(fp["psi_d"])
    tau_u = float(fp["tau_u"])
    tau_d = float(fp["tau_d"])
    Ca = float(fp.get("Ca", 0.0))
    Ra = float(fp.get("Ra", 0.0))
    Zu = 2.0 * psi_u * (1.0 + s * tau_u)
    Zd = 2.0 * psi_d * (1.0 + s * tau_d)
    if Ca <= 0.0:
        Zeff = Zu + Zd
    else:
        Za = Ra + 1.0 / (s * Ca)
        Zeff = Zd + 1.0 / (1.0 / Zu + 1.0 / Za)
    return (1.0 - G_act) / Zeff


def pogo_effective_psi(omega: float, fp: dict) -> float:
    """Equivalent AC stiffness psi_eq(omega) = 1 / (2 |Y(i*omega)|) at frequency omega."""
    Y = pogo_feed_admittance(1j * float(omega), fp)
    return float(1.0 / (2.0 * max(abs(Y), 1e-15)))


def pogo_passive_antiresonance_Ca(psi_u: float, tau_u: float, omega: float) -> float:
    """Exact parallel LC anti-resonance capacitance C_a,res = 1 / (2*psi_u*tau_u*omega^2) (undamped limit)."""
    return float(1.0 / (2.0 * psi_u * tau_u * omega * omega))


class PogoCKernel:
    """Contiguous ctypes bridge for the 11-equation non-isothermal spray + 6-state feed network C99 kernel."""

    def __init__(
        self,
        nx: int, nr: int, nth: int, mode_str: str, init_type: str,
        outer_wall_noslip: bool, has_baffles: bool, baffle_noslip: bool,
        has_feed: bool, f_nl: bool, f_check_valve: bool,
        cavs: list[dict], has_noise: bool, track_open_budget: bool, slip_mode: int,
        M_c: float, mu: float, k_th: float, D_v: float,
        sp: dict, Q_c: float, L_vap: float,
        feed_cfg: dict, p_face_base: float, A_in_tot: float,
        cfl: float, noise_sigma: float, noise_t_off: float,
        g: dict, dn_wall: np.ndarray, p_in_base: np.ndarray,
        baffle_th_face: np.ndarray, baffle_slope_zero: np.ndarray,
        wf_noise: np.ndarray | None, noise_basis: np.ndarray | None,
    ):
        self.lib = load_c_pogo_lib()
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

        fc = feed_cfg or {}
        feed_mode = int(fc.get("feed_mode", 0))
        f_hard_stop = int(fc.get("hard_stop", 0))
        f_psi = float(fc.get("psi", 0.25))
        f_tau_inj = float(fc.get("tau_inj", 1.0))
        f_psi_u = float(fc.get("psi_u", 0.15))
        f_psi_d = float(fc.get("psi_d", 0.10))
        f_tau_u = float(fc.get("tau_u", 1.0))
        f_tau_d = float(fc.get("tau_d", 1.0))
        f_Ca = float(fc.get("Ca", 0.0))
        f_Ra = float(fc.get("Ra", 0.0))
        f_Ra_nl = float(fc.get("Ra_nl", 0.0))
        f_Kp = float(fc.get("Kp", 0.0))
        f_Kd = float(fc.get("Kd", 0.0))
        f_tau_df = float(fc.get("tau_df", 0.5))
        f_wv = float(fc.get("w_v", 0.0))
        f_zetav = float(fc.get("zeta_v", 0.5))
        f_tau_act = float(fc.get("tau_act", 0.0))
        f_umax = float(fc.get("u_max", 0.0))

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
        self.ctx = self.lib.pogo_ctx_create(
            nx, nr, nth, mode_id, int(outer_wall_noslip),
            int(has_baffles), int(baffle_noslip), int(has_feed), int(f_nl), int(f_check_valve),
            self.n_cav, int(has_noise), int(track_open_budget), int(slip_mode),
            lim_id, int(sp.get("heatup_gate", 0)), feed_mode, f_hard_stop,
            float(M_c), float(g["dth"]), float(mu), float(k_th), float(D_v),
            float(sp["Theta"]), float(sp["Y_l_in"]), float(Q_c), float(L_vap),
            float(sp["kv"]), float(sp["Arxn"]), float(sp["theta_a"]), float(sp["n_rxn"]),
            float(sp.get("alpha_p", sp.get("ap", 0.3))), float(sp.get("alpha_T", sp.get("aT", 0.5))),
            float(sp["beta_u"]), float(sp["eps_u"]), float(sp["tau_d"]),
            float(sp.get("kappa_c", 0.0)), float(sp.get("tau_T", 0.55)),
            float(sp.get("beta_T", 0.0)), float(sp.get("T_boil", 0.45)), float(sp.get("dT_boil", 0.05)),
            f_psi, f_tau_inj, float(p_face_base), float(A_in_tot),
            f_psi_u, f_psi_d, f_tau_u, f_tau_d, f_Ca, f_Ra, f_Ra_nl,
            f_Kp, f_Kd, f_tau_df, f_wv, f_zetav, f_tau_act, f_umax,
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
            raise RuntimeError("pogo_ctx_create failed")

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.pogo_ctx_destroy(self.ctx)
            self.ctx = None

    def __del__(self):
        self.close()

    def compute_rhs(self, Q: np.ndarray, feed_state: np.ndarray | None = None, q_noise: np.ndarray | None = None):
        Q = np.ascontiguousarray(Q, dtype=np.float64)
        fs = np.ascontiguousarray(feed_state, dtype=np.float64) if feed_state is not None else None
        res = np.empty_like(Q)
        dPc = np.zeros(max(self.n_cav, 1), dtype=np.float64)
        dqt = np.zeros(max(self.n_cav, 1), dtype=np.float64)
        dfeed = np.zeros(NFEED, dtype=np.float64)
        bf = np.zeros(2, dtype=np.float64)
        self.lib.pogo_compute_rhs_c(
            self.ctx, _ptr_f64(Q),
            _ptr_f64(self.cav_Pc) if self.n_cav > 0 else _c_dbl_p(),
            _ptr_f64(self.cav_qt) if self.n_cav > 0 else _c_dbl_p(),
            _ptr_f64(fs), _ptr_f64(q_noise),
            _ptr_f64(res), _ptr_f64(dPc), _ptr_f64(dqt), _ptr_f64(dfeed), _ptr_f64(bf),
        )
        return res, dPc[:self.n_cav], dqt[:self.n_cav], dfeed, bf

    def advance_block(
        self, Q: np.ndarray, feed_state: np.ndarray, t: float, t_end: float, fixed_dt: float,
        n_sub: int, noise_xi: np.ndarray | None, noise_is_dW: bool,
        init_inv: np.ndarray | None, max_cons: np.ndarray, min_species: float,
        cum_open_flux: np.ndarray, feed_diag: np.ndarray | None = None,
    ):
        t_c = ctypes.c_double(t)
        msp_c = ctypes.c_double(min_species)
        dt_sum_c = ctypes.c_double(0.0)
        n_done = self.lib.pogo_advance_rk2_block_c(
            self.ctx, _ptr_f64(Q),
            _ptr_f64(self.cav_Pc) if self.n_cav > 0 else _c_dbl_p(),
            _ptr_f64(self.cav_qt) if self.n_cav > 0 else _c_dbl_p(),
            _ptr_f64(feed_state), ctypes.byref(t_c), float(t_end), float(fixed_dt), int(n_sub),
            _ptr_f64(noise_xi), int(noise_is_dW),
            _ptr_f64(init_inv), _ptr_f64(max_cons), ctypes.byref(msp_c),
            _ptr_f64(cum_open_flux), ctypes.byref(dt_sum_c),
            _ptr_f64(feed_diag),
        )
        return n_done, t_c.value, msp_c.value, dt_sum_c.value

    def relax_axi_block(self, Q: np.ndarray, n_iters: int, cfl_adv: float, cfl_diff: float, cfl_ch: float) -> float:
        return float(self.lib.pogo_relax_axi_block_c(self.ctx, _ptr_f64(Q), int(n_iters), float(cfl_adv), float(cfl_diff), float(cfl_ch)))
