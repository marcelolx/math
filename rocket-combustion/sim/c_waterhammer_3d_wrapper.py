"""Auto-compiling ctypes wrapper & exact analytical transfer-matrix helpers for c_waterhammer_3d_kernel.c
(11-eq Non-Isothermal Spray + Distributed 1D Compressible Waterhammer Feed-Pipe +
Brennen Turbopump Cavitation Compliance C_b & Mass-Flow Gain Factor M_b + Movable RLC Accumulators).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

CACHE_BUILD_DIR = Path.home() / ".cache" / "marcelolx-math" / "build"
C_SRC_PATH = Path(__file__).resolve().parent / "c_waterhammer_3d_kernel.c"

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
NDIAG = 8


def _ptr_f64(arr: np.ndarray | None):
    return _c_dbl_p() if arr is None else arr.ctypes.data_as(_c_dbl_p)


def _ptr_u8(arr: np.ndarray | None):
    return _c_u8_p() if arr is None else arr.ctypes.data_as(_c_u8_p)


def get_kernel_sha() -> str:
    global _KERNEL_SHA_CACHE
    if _KERNEL_SHA_CACHE is None:
        _KERNEL_SHA_CACHE = hashlib.sha256(C_SRC_PATH.read_bytes()).hexdigest()[:12]
    return _KERNEL_SHA_CACHE


def load_c_wh_lib() -> ctypes.CDLL:
    global _LIB_CACHE, _LIB_TRIED
    if _LIB_TRIED and _LIB_CACHE is not None:
        return _LIB_CACHE
    _LIB_TRIED = True
    h = get_kernel_sha()
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    CACHE_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    lib_path = CACHE_BUILD_DIR / f"libwaterhammer3d_{h}{ext}"
    if not lib_path.exists():
        tmp_path = CACHE_BUILD_DIR / f"libwaterhammer3d_{h}_{os.getpid()}{ext}"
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

    lib.wh_ctx_create.restype = _c_void_p
    lib.wh_ctx_create.argtypes = (
        [_c_int] * 23
        + [_c_dbl] * 59
        + [_c_dbl_p] * 27
        + [_c_u8_p] * 2
        + [_c_dbl_p] * 7
    )
    lib.wh_ctx_destroy.restype = None
    lib.wh_ctx_destroy.argtypes = [_c_void_p]

    lib.wh_get_cfl_hits_c.restype = _c_int
    lib.wh_get_cfl_hits_c.argtypes = [_c_void_p]

    lib.wh_compute_rhs_c.restype = None
    lib.wh_compute_rhs_c.argtypes = [
        _c_void_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
    ]
    lib.wh_max_inv_dt_c.restype = _c_dbl
    lib.wh_max_inv_dt_c.argtypes = [_c_void_p, _c_dbl_p, _c_dbl_p, _c_dbl_p]

    lib.wh_advance_rk2_block_c.restype = _c_int
    lib.wh_advance_rk2_block_c.argtypes = [
        _c_void_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
        _c_dbl, _c_dbl, _c_int, _c_dbl_p, _c_int,
        _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p, _c_dbl_p,
    ]
    lib.wh_relax_axi_block_c.restype = _c_dbl
    lib.wh_relax_axi_block_c.argtypes = [
        _c_void_p, _c_dbl_p, _c_int, _c_dbl, _c_dbl, _c_dbl,
    ]
    _LIB_CACHE = lib
    return lib


def brennen_passivity_omega(R_s: float, M_b: float, L_s: float) -> float:
    """Exact Brennen passivity crossover frequency omega_pass = sqrt(R_s / (M_b * L_s)).
    For omega > omega_pass, Re[Y_suc,eff(i*omega)] < 0 (non-passive acoustic amplification).
    """
    if M_b <= 0.0 or L_s <= 0.0:
        return float("inf")
    return float(np.sqrt(max(R_s, 0.0) / (M_b * L_s)))


def _active_gain(s: complex, fp: dict) -> complex:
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
    return Gc * Gv


def _acc_impedance(s: complex, Ca: float, La: float, Ra: float) -> complex:
    if Ca <= 0.0:
        return complex("inf")
    return Ra + s * La + 1.0 / (s * Ca)


def _tline_transform(Z_in: complex, Z_c: complex, gamma_s: complex, dxi: float) -> complex:
    if dxi <= 0.0:
        return Z_in
    th = np.tanh(gamma_s * dxi)
    return Z_c * (Z_in + Z_c * th) / (Z_c + Z_in * th)


def brennen_suction_admittance(s: complex, fp: dict) -> complex:
    """Exact linearized pump-suction admittance Y_suc(s) = -q_0 / p_1 (incl. any suction accumulator)."""
    Ls = float(fp.get("L_s", 0.0))
    Rs = float(fp.get("R_s", 0.0))
    Cb = float(fp.get("C_b", 0.0))
    Mb = float(fp.get("M_b", 0.0))
    Zs = Rs + s * Ls
    Y = (1.0 - s * Mb) / Zs + s * Cb
    if float(fp.get("Ca", 0.0)) > 0.0 and int(fp.get("wh_acc1_loc", 0)) < 0:
        Y += 1.0 / _acc_impedance(s, float(fp["Ca"]), float(fp.get("La1", 0.0)), float(fp.get("Ra", 0.0)))
    if float(fp.get("Ca2", 0.0)) > 0.0 and int(fp.get("wh_acc2_loc", 0)) < 0:
        Y += 1.0 / _acc_impedance(s, float(fp["Ca2"]), float(fp.get("La2", 0.0)), float(fp.get("Ra2", 0.0)))
    return complex(Y)


def wh_feed_admittance_continuous(s: complex, fp: dict) -> complex:
    """Exact continuous (N -> inf) dimensionless feed admittance Y_wh(s) = -q_N / dp_face.
    Matches Entry 024 exactly for feed_mode = 0..3 and exact hyperbolic transmission-line +
    Brennen (1978) cavitating turbopump + up to 2 movable RLC accumulators for feed_mode = 4.
    """
    mode = int(fp.get("feed_mode", 0))
    if mode == 0:
        return complex(1.0 / (2.0 * float(fp["psi"]) * (1.0 + s * float(fp["tau_inj"]))))
    if mode in (1, 2, 3):
        G_act = _active_gain(s, fp) if mode in (2, 3) else 0.0j
        if mode == 2:
            return complex((1.0 - G_act) / (2.0 * float(fp["psi"]) * (1.0 + s * float(fp["tau_inj"]))))
        Zu = 2.0 * float(fp["psi_u"]) * (1.0 + s * float(fp["tau_u"]))
        Zd = 2.0 * float(fp["psi_d"]) * (1.0 + s * float(fp["tau_d"]))
        Ca = float(fp.get("Ca", 0.0))
        if Ca <= 0.0:
            Zeff = Zu + Zd
        else:
            Za = float(fp.get("Ra", 0.0)) + 1.0 / (s * Ca)
            Zeff = Zd + 1.0 / (1.0 / Zu + 1.0 / Za)
        return complex((1.0 - G_act) / Zeff)

    # feed_mode == 4: Continuous 1D waterhammer + Brennen turbopump + movable accumulators
    Tw = float(fp["T_w"])
    Lp = float(fp["L_p"])
    Rp = float(fp.get("R_p", 0.0))
    Cp = (Tw * Tw) / Lp
    Lpump = float(fp.get("L_pump", 0.0))
    Rpump = float(fp.get("R_pump", 0.0))
    Z_up = Rpump + s * Lpump
    if int(fp.get("wh_has_pump", 0)) and float(fp.get("C_b", 0.0)) > 0.0 and float(fp.get("L_s", 0.0)) > 0.0:
        mp = float(fp.get("m_p", 0.0))
        Y_suc = brennen_suction_admittance(s, fp)
        Z_up = Z_up + (1.0 + mp) / Y_suc

    # Pipe propagation constant & characteristic impedance
    gamma_s = np.sqrt((Rp + s * Lp) * (s * Cp))
    Z_c = np.sqrt((Rp + s * Lp) / (s * Cp))

    # Collect pipe-mounted accumulators with fractional location xi in (0, 1)
    N = int(fp.get("wh_N", 32))
    taps = []
    if float(fp.get("Ca", 0.0)) > 0.0 and int(fp.get("wh_acc1_loc", 0)) >= 0:
        xi1 = float(fp.get("xi_a1", (int(fp["wh_acc1_loc"]) + 0.5) / N))
        taps.append((xi1, _acc_impedance(s, float(fp["Ca"]), float(fp.get("La1", 0.0)), float(fp.get("Ra", 0.0)))))
    if float(fp.get("Ca2", 0.0)) > 0.0 and int(fp.get("wh_acc2_loc", 0)) >= 0:
        xi2 = float(fp.get("xi_a2", (int(fp["wh_acc2_loc"]) + 0.5) / N))
        taps.append((xi2, _acc_impedance(s, float(fp["Ca2"]), float(fp.get("La2", 0.0)), float(fp.get("Ra2", 0.0)))))
    taps.sort(key=lambda item: item[0])

    Z_cur = Z_up
    xi_prev = 0.0
    for xi_tap, Z_acc in taps:
        Z_cur = _tline_transform(Z_cur, Z_c, gamma_s, xi_tap - xi_prev)
        Z_cur = 1.0 / (1.0 / Z_cur + 1.0 / Z_acc)
        xi_prev = xi_tap
    Z_cur = _tline_transform(Z_cur, Z_c, gamma_s, 1.0 - xi_prev)

    Rd = 2.0 * float(fp["psi_d"])
    Ld = 2.0 * float(fp["psi_d"]) * float(fp["tau_d"])
    Z_eff = Z_cur + (Rd + s * Ld)
    G_act = _active_gain(s, fp) if int(fp.get("wh_active", 0)) else 0.0j
    return complex((1.0 - G_act) / Z_eff)


def wh_feed_admittance_discrete(s: complex, fp: dict) -> complex:
    """Exact discrete staggered-FV (N-cell) dimensionless feed admittance Y_wh,N(s) = -q_N / dp_face.
    Matches the C99 kernel's linearized Jacobian to machine precision (~1e-15).
    """
    if int(fp.get("feed_mode", 0)) != 4:
        return wh_feed_admittance_continuous(s, fp)
    N = int(fp["wh_N"])
    dxi = 1.0 / N
    Tw = float(fp["T_w"])
    Lp = float(fp["L_p"])
    Rp = float(fp.get("R_p", 0.0))
    Cp = (Tw * Tw) / Lp
    C_cell = Cp * dxi
    L_cell = Lp * dxi
    R_cell = Rp * dxi
    Lpump = float(fp.get("L_pump", 0.0))
    Rpump = float(fp.get("R_pump", 0.0))

    Z_up = (Rpump + 0.5 * R_cell) + s * (Lpump + 0.5 * L_cell)
    if int(fp.get("wh_has_pump", 0)) and float(fp.get("C_b", 0.0)) > 0.0 and float(fp.get("L_s", 0.0)) > 0.0:
        mp = float(fp.get("m_p", 0.0))
        Y_suc = brennen_suction_admittance(s, fp)
        Z_up = Z_up + (1.0 + mp) / Y_suc

    acc1_loc = int(fp.get("wh_acc1_loc", 0))
    acc2_loc = int(fp.get("wh_acc2_loc", 0))
    Ca1 = float(fp.get("Ca", 0.0))
    Ca2 = float(fp.get("Ca2", 0.0))
    Za1 = _acc_impedance(s, Ca1, float(fp.get("La1", 0.0)), float(fp.get("Ra", 0.0))) if Ca1 > 0.0 else complex("inf")
    Za2 = _acc_impedance(s, Ca2, float(fp.get("La2", 0.0)), float(fp.get("Ra2", 0.0))) if Ca2 > 0.0 else complex("inf")

    # Ladder recursion across staggered cells i = 0 .. N-1:
    # Z_cur is impedance seen looking upstream from p_i (before cell i's shunt admittance)
    # Wait: p_0 sees q_0 = -p_0 / Z_up, then cell 0 shunt Y_0 = s*C_cell (+ Y_acc if at 0)
    Z_face = Z_up
    for i in range(N):
        Y_cell = s * C_cell
        if Ca1 > 0.0 and acc1_loc == i:
            Y_cell += 1.0 / Za1
        if Ca2 > 0.0 and acc2_loc == i:
            Y_cell += 1.0 / Za2
        # Parallel combination of upstream face Z_face and cell i shunt Y_cell gives p_i / (-q_{i+1})
        Z_node = 1.0 / (1.0 / Z_face + Y_cell)
        if i < N - 1:
            Z_face = Z_node + (R_cell + s * L_cell)
        else:
            Rd = 2.0 * float(fp["psi_d"])
            Ld = 2.0 * float(fp["psi_d"]) * float(fp["tau_d"])
            Z_eff = Z_node + (0.5 * R_cell + Rd) + s * (0.5 * L_cell + Ld)

    G_act = _active_gain(s, fp) if int(fp.get("wh_active", 0)) else 0.0j
    return complex((1.0 - G_act) / Z_eff)


def wh_network_energy_and_power(
    wh_state: np.ndarray, fp: dict, dp_face: float = 0.0, u_act: float = 0.0
) -> tuple[float, float]:
    """Exact discrete quadratic Lyapunov energy E_net and exact analytical dE/dt power balance
    for feed_mode = 4 (when q_N > -1 so check valve is open).
    """
    N = int(fp["wh_N"])
    dxi = 1.0 / N
    Tw = float(fp["T_w"])
    Lp = float(fp["L_p"])
    Rp = float(fp.get("R_p", 0.0))
    Cp = (Tw * Tw) / Lp
    C_cell = Cp * dxi
    L_cell = Lp * dxi
    R_cell = Rp * dxi
    Lpump = float(fp.get("L_pump", 0.0))
    Rpump = float(fp.get("R_pump", 0.0))
    Rd = 2.0 * float(fp["psi_d"])
    Ld = 2.0 * float(fp["psi_d"]) * float(fp["tau_d"])
    f_nl = int(fp.get("nl", 0))

    def fq(q):
        if not f_nl:
            return q
        r = 1.0 + q
        return 0.5 * (r * abs(r) - 1.0)

    p = wh_state[:N]
    q = wh_state[N:2 * N + 1]
    q_s = float(wh_state[2 * N + 1])
    p_1 = float(wh_state[2 * N + 2])
    dp_a1 = float(wh_state[2 * N + 3])
    q_a1 = float(wh_state[2 * N + 4])
    dp_a2 = float(wh_state[2 * N + 5])
    q_a2 = float(wh_state[2 * N + 6])

    L0 = Lpump + 0.5 * L_cell
    R0 = Rpump + 0.5 * R_cell
    LN = 0.5 * L_cell + Ld
    RN = 0.5 * R_cell + Rd

    E = 0.5 * C_cell * float(np.sum(p * p))
    E += 0.5 * L0 * q[0] ** 2 + 0.5 * L_cell * float(np.sum(q[1:N] ** 2)) + 0.5 * LN * q[N] ** 2

    P_rhs = (u_act - dp_face) * q[N]
    P_rhs -= R0 * q[0] * fq(q[0])
    for k in range(1, N):
        P_rhs -= R_cell * q[k] * fq(q[k])
    P_rhs -= RN * q[N] * fq(q[N])

    if int(fp.get("wh_has_pump", 0)) and float(fp.get("C_b", 0.0)) > 0.0 and float(fp.get("L_s", 0.0)) > 0.0:
        Ls = float(fp["L_s"])
        Rs = float(fp.get("R_s", 0.0))
        Cb = float(fp["C_b"])
        Mb = float(fp.get("M_b", 0.0))
        mp = float(fp.get("m_p", 0.0))
        E += 0.5 * Ls * q_s * q_s + 0.5 * Cb * p_1 * p_1
        dqs = (-p_1 - Rs * fq(q_s)) / Ls
        P_rhs -= Rs * q_s * fq(q_s)
        P_rhs += -Mb * p_1 * dqs + mp * p_1 * q[0]

    for idx, (Ca_k, La_k, Ra_k, Ranl_k, dp_a, q_a, loc_k) in enumerate([
        (float(fp.get("Ca", 0.0)), float(fp.get("La1", 0.0)), float(fp.get("Ra", 0.0)),
         float(fp.get("Ra_nl", 0.0)), dp_a1, q_a1, int(fp.get("wh_acc1_loc", 0))),
        (float(fp.get("Ca2", 0.0)), float(fp.get("La2", 0.0)), float(fp.get("Ra2", 0.0)),
         float(fp.get("Ra2_nl", 0.0)), dp_a2, q_a2, int(fp.get("wh_acc2_loc", 0))),
    ]):
        if Ca_k > 0.0:
            E += 0.5 * Ca_k * dp_a * dp_a
            if La_k > 0.0:
                E += 0.5 * La_k * q_a * q_a
                P_rhs -= Ra_k * q_a * q_a + Ranl_k * abs(q_a) ** 3
            else:
                p_tap = (p_1 if int(fp.get("wh_has_pump", 0)) else 0.0) if loc_k < 0 else float(p[min(loc_k, N - 1)])
                dp_d = p_tap - dp_a
                if Ranl_k > 0.0:
                    qa_eff = (1.0 if dp_d >= 0.0 else -1.0) * (-Ra_k + np.sqrt(Ra_k * Ra_k + 4.0 * Ranl_k * abs(dp_d))) / (2.0 * Ranl_k)
                else:
                    qa_eff = dp_d / Ra_k if Ra_k > 0.0 else 0.0
                P_rhs -= Ra_k * qa_eff * qa_eff + Ranl_k * abs(qa_eff) ** 3

    return float(E), float(P_rhs)


class WhCKernel:
    """Contiguous ctypes bridge for the 11-eq non-isothermal spray + 1D waterhammer/Brennen C99 kernel."""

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
        self.lib = load_c_wh_lib()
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
        wh_N = int(fc.get("wh_N", 32))
        wh_has_pump = int(fc.get("wh_has_pump", 0))
        wh_acc1_loc = int(fc.get("wh_acc1_loc", 0))
        wh_acc2_loc = int(fc.get("wh_acc2_loc", 0))
        wh_active = int(fc.get("wh_active", 0))
        self.feed_mode = feed_mode
        self.wh_N = wh_N
        self.wh_nstate = 2 * wh_N + 7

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

        wh_Tw = float(fc.get("T_w", 5.0))
        wh_Lp = float(fc.get("L_p", 5.0))
        wh_Rp = float(fc.get("R_p", 0.0))
        wh_Ls = float(fc.get("L_s", 1.0))
        wh_Rs = float(fc.get("R_s", 0.1))
        wh_Cb = float(fc.get("C_b", 0.0))
        wh_Mb = float(fc.get("M_b", 0.0))
        wh_mp = float(fc.get("m_p", 0.0))
        wh_Lpump = float(fc.get("L_pump", 0.0))
        wh_Rpump = float(fc.get("R_pump", 0.0))
        wh_La1 = float(fc.get("La1", 0.0))
        wh_Ca2 = float(fc.get("Ca2", 0.0))
        wh_La2 = float(fc.get("La2", 0.0))
        wh_Ra2 = float(fc.get("Ra2", 0.0))
        wh_Ra2_nl = float(fc.get("Ra2_nl", 0.0))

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
        self.ctx = self.lib.wh_ctx_create(
            nx, nr, nth, mode_id, int(outer_wall_noslip),
            int(has_baffles), int(baffle_noslip), int(has_feed), int(f_nl), int(f_check_valve),
            self.n_cav, int(has_noise), int(track_open_budget), int(slip_mode),
            lim_id, int(sp.get("heatup_gate", 0)), feed_mode, f_hard_stop,
            wh_N, wh_has_pump, wh_acc1_loc, wh_acc2_loc, wh_active,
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
            wh_Tw, wh_Lp, wh_Rp,
            wh_Ls, wh_Rs, wh_Cb, wh_Mb, wh_mp, wh_Lpump, wh_Rpump,
            wh_La1, wh_Ca2, wh_La2, wh_Ra2, wh_Ra2_nl,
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
            raise RuntimeError("wh_ctx_create failed")

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.wh_ctx_destroy(self.ctx)
            self.ctx = None

    def __del__(self):
        self.close()

    def get_cfl_hits(self) -> int:
        return int(self.lib.wh_get_cfl_hits_c(self.ctx)) if self.ctx else 0

    def max_inv_dt(
        self, Q: np.ndarray, feed_state: np.ndarray | None = None, wh_state: np.ndarray | None = None
    ) -> float:
        Q = np.ascontiguousarray(Q, dtype=np.float64)
        fs = np.ascontiguousarray(feed_state, dtype=np.float64) if feed_state is not None else None
        ws = np.ascontiguousarray(wh_state, dtype=np.float64) if wh_state is not None else None
        return float(self.lib.wh_max_inv_dt_c(self.ctx, _ptr_f64(Q), _ptr_f64(fs), _ptr_f64(ws)))

    def compute_rhs(
        self,
        Q: np.ndarray,
        feed_state: np.ndarray | None = None,
        wh_state: np.ndarray | None = None,
        q_noise: np.ndarray | None = None,
    ):
        Q = np.ascontiguousarray(Q, dtype=np.float64)
        fs = np.ascontiguousarray(feed_state, dtype=np.float64) if feed_state is not None else None
        ws = np.ascontiguousarray(wh_state, dtype=np.float64) if wh_state is not None else None
        res = np.empty_like(Q)
        dPc = np.zeros(max(self.n_cav, 1), dtype=np.float64)
        dqt = np.zeros(max(self.n_cav, 1), dtype=np.float64)
        dfeed = np.zeros(NFEED, dtype=np.float64)
        dwh = np.zeros(self.wh_nstate, dtype=np.float64)
        bf = np.zeros(2, dtype=np.float64)
        self.lib.wh_compute_rhs_c(
            self.ctx, _ptr_f64(Q),
            _ptr_f64(self.cav_Pc) if self.n_cav > 0 else _c_dbl_p(),
            _ptr_f64(self.cav_qt) if self.n_cav > 0 else _c_dbl_p(),
            _ptr_f64(fs), _ptr_f64(ws), _ptr_f64(q_noise),
            _ptr_f64(res), _ptr_f64(dPc), _ptr_f64(dqt), _ptr_f64(dfeed), _ptr_f64(dwh), _ptr_f64(bf),
        )
        return res, dPc[:self.n_cav], dqt[:self.n_cav], dfeed, dwh, bf

    def advance_block(
        self, Q: np.ndarray, feed_state: np.ndarray, wh_state: np.ndarray | None,
        t: float, t_end: float, fixed_dt: float,
        n_sub: int, noise_xi: np.ndarray | None, noise_is_dW: bool,
        init_inv: np.ndarray | None, max_cons: np.ndarray, min_species: float,
        cum_open_flux: np.ndarray, feed_diag: np.ndarray | None = None,
    ):
        t_c = ctypes.c_double(t)
        msp_c = ctypes.c_double(min_species)
        dt_sum_c = ctypes.c_double(0.0)
        n_done = self.lib.wh_advance_rk2_block_c(
            self.ctx, _ptr_f64(Q),
            _ptr_f64(self.cav_Pc) if self.n_cav > 0 else _c_dbl_p(),
            _ptr_f64(self.cav_qt) if self.n_cav > 0 else _c_dbl_p(),
            _ptr_f64(feed_state), _ptr_f64(wh_state), ctypes.byref(t_c), float(t_end), float(fixed_dt), int(n_sub),
            _ptr_f64(noise_xi), int(noise_is_dW),
            _ptr_f64(init_inv), _ptr_f64(max_cons), ctypes.byref(msp_c),
            _ptr_f64(cum_open_flux), ctypes.byref(dt_sum_c),
            _ptr_f64(feed_diag),
        )
        return n_done, t_c.value, msp_c.value, dt_sum_c.value

    def relax_axi_block(self, Q: np.ndarray, n_iters: int, cfl_adv: float, cfl_diff: float, cfl_ch: float) -> float:
        return float(self.lib.wh_relax_axi_block_c(self.ctx, _ptr_f64(Q), int(n_iters), float(cfl_adv), float(cfl_diff), float(cfl_ch)))
