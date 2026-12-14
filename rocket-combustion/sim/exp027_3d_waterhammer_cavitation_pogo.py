"""Entry 027: Distributed 1D Compressible Waterhammer Feed-Pipe, Brennen Turbopump
Cavitation (Compliance C_b & Non-Passive Mass-Flow Gain Factor M_b), and Spatial
Accumulator Placement for Multi-Harmonic 3D Pogo.

Extends Entry 024's 11-equation non-isothermal 3D Euler-Euler spray C99 kernel
(c_waterhammer_3d_kernel.c, feed_mode=4) with:
  1. Conserved staggered-grid 1D compressible waterhammer pipe (N cells, transit time
     T_w, total inertance L_p, pipe compliance C_p = T_w^2 / L_p, Darcy-Weisbach R_p).
  2. Exact Brennen (1978) cavitating turbopump at upstream suction/discharge
     (suction duct L_s, R_s, cavitation compliance C_b, non-passive mass-flow gain M_b,
     dynamic pressure gain 1 + m_p, pump inertance/resistance L_pump, R_pump).
  3. Up to two movable RLC gas-spring accumulators (loc = -1 pump suction, or
     0..N-1 along the discharge pipe at xi_a = (loc + 0.5) / N).
  4. Exact analytical continuous hyperbolic transfer-matrix admittance Y_wh(s),
     exact discrete N-cell admittance Y_wh,N(s), exact Brennen passivity crossover
     omega_pass = sqrt(R_s / (M_b * L_s)), and exact Lyapunov energy/power identity.

Runs four complete verification & discovery experiments:
  - Exp 1: Bit-exact Entry 024 parity (0.00e+00), 12-config pure-NumPy full-RHS parity,
           exact passive Lyapunov & non-passive Brennen power balance, O(1/N^2) discrete-
           to-continuous hyperbolic admittance & C99 FD-Jacobian, exact Brennen passivity
           crossover, RK2 O(dt^2) convergence, and 288-config nonlinear stiffness guard.
  - Exp 2: Lumped-line breakdown (T_w = 0 stable vs. 2nd/3rd/4th organ-pipe harmonics
           unstable at T_w = 12..36), pipe/combustor/limiter grid convergence, and full 3D
           48x14x40 confirmation.
  - Exp 3: Brennen cavitation compliance C_b vs. non-passive mass-flow gain M_b auto-
           oscillation on a strictly chug-stable stiff injector (psi_d = 0.65), m_p
           ablation, grid/limiter check, and full 3D linear + nonlinear surge confirmation.
  - Exp 4: Spatial accumulator placement — standing-wave interior node blind-spot trap
           (xi_node = pi / (omega * T_w) = 0.796) vs. antinode optimum, equal-volume
           Ca_tot = 24 pump-suction passivity restoration vs. pump-discharge destabilization,
           full 3D A0 = 14% nonlinear shocks + 1T isolation, and matched fixed-dt CRN
           stochastic ensembles (n = 8 axi + n = 4 full 3D, 0 CFL hits, Bartlett tau_int).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import jv, jvp
from scipy.stats import ttest_rel, wilcoxon

SIM_DIR = Path(__file__).resolve().parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import exp019_3d_spray_arrhenius_bell as e19
import exp021_3d_polydisperse_breakup as e21
import exp022_3d_nonisothermal_spray as e22
from c_pogo_3d_wrapper import PogoCKernel
from c_waterhammer_3d_wrapper import (
    NDIAG,
    NFEED,
    WhCKernel,
    brennen_passivity_omega,
    brennen_suction_admittance,
    get_kernel_sha,
    wh_feed_admittance_continuous,
    wh_feed_admittance_discrete,
    wh_network_energy_and_power,
)
from exp024_3d_feed_accumulator_pogo import (
    CAV_5PCT_RET,
    CAV_AXI_5PCT,
    CP,
    CV,
    GAMMA,
    L_A,
    M_C_DEF,
    NI_DEF,
    P_BAR,
    PR,
    RE_DEF,
    RHO_BAR,
    S02,
    S11,
    S21,
    S31,
    SC,
    T_B,
    _json_canon,
    build_baffle_masks,
    build_cavities,
    build_noise_basis,
)

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path.home() / ".cache" / "marcelolx-math" / "exp027"

# Default physical parameters for Exp 2 / 3 / 4
WH_EXP2_BASE = dict(
    feed_mode=4, wh_N=32, wh_has_pump=0, wh_acc1_loc=0, wh_acc2_loc=0, wh_active=0,
    T_w=22.0, L_p=6.0, R_p=0.02, L_pump=0.0, R_pump=0.0,
    psi_d=0.06, tau_d=0.5, Ca=0.0, La1=0.25, Ra=0.20, Ra_nl=0.0,
    Ca2=0.0, La2=0.25, Ra2=0.20, Ra2_nl=0.0,
)
BREN_EXP3_BASE = dict(
    feed_mode=4, wh_N=32, wh_has_pump=1, wh_acc1_loc=-1, wh_acc2_loc=0, wh_active=0,
    T_w=10.0, L_p=3.5, R_p=0.04, L_s=1.5, R_s=0.06, C_b=4.0, M_b=2.2, m_p=0.0,
    L_pump=0.3, R_pump=0.04, psi_d=0.65, tau_d=0.5,
    Ca=0.0, La1=0.25, Ra=0.15, Ra_nl=0.0, Ca2=0.0, La2=0.25, Ra2=0.15, Ra2_nl=0.0,
)
DUAL_EXP4_BASE = dict(
    feed_mode=4, wh_N=32, wh_has_pump=1, wh_acc1_loc=-1, wh_acc2_loc=16, wh_active=0,
    T_w=22.0, L_p=6.0, R_p=0.02, L_s=1.5, R_s=0.06, C_b=4.0, M_b=2.0, m_p=0.0,
    L_pump=0.3, R_pump=0.04, psi_d=0.06, tau_d=0.5,
    Ca=0.0, La1=0.25, Ra=0.15, Ra_nl=0.0, Ca2=0.0, La2=0.25, Ra2=0.30, Ra2_nl=0.0,
)


def get_script_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def simulate_3d_wh_raw(
    nx: int = 48,
    nr: int = 14,
    nth: int = 40,
    mode: str = "bell_smooth",
    x_stretch: float = 1.5,
    Re: float = RE_DEF,
    outer_wall_noslip: bool = True,
    sp_override: dict | None = None,
    prim_base: np.ndarray | None = None,
    init_type: str = "bulk_k0",
    A0: float = 2e-4,
    t_end: float = 240.0,
    dt_samp: float = 0.25,
    cfl: float = 0.24,
    fixed_dt: float | None = None,
    n_baffles: int = 0,
    baffle_noslip: bool = True,
    cav_spec: list[dict] | None = None,
    feed_cfg: dict | None = None,
    feed_nl: bool = True,
    feed_check_valve: bool = True,
    noise_spec: dict | None = None,
    stop_linear_amp: float | None = None,
) -> dict:
    """Run 3D/axi 11-eq + distributed waterhammer / Brennen turbopump simulation, returning raw traces."""
    sp = dict(NI_DEF)
    if sp_override:
        sp.update(sp_override)
    T_in, Q_c, L_vap, _ = e22.ni_energy_params(sp)
    c_l = float(sp["kappa_c"]) * CP
    mu = (1.0 / Re) if np.isfinite(Re) and Re > 0.0 else 0.0
    k_th = CP * mu / PR
    D_v = mu / SC

    g = e19.build_3d_geom(nx, nr, nth, M_c=M_C_DEF, mode=mode, x_stretch=x_stretch)
    V = g["V"]
    xc, etac, thc = g["xc"], g["etac"], g["thc"]
    ch = xc <= L_A
    V_ch = V[ch]
    V_ch_tot = float(np.sum(V_ch)) * nth

    if prim_base is not None:
        P0 = np.broadcast_to(prim_base[:, :, :, None], (11, nx, nr, nth)).copy()
    else:
        P0 = np.zeros((11, nx, nr, nth), dtype=np.float64)
        Z_q = float(sp["Y_l_in"]) / max(1.0 - float(sp["Y_l_in"]), 1e-6)
        P0[0] = RHO_BAR; P0[4] = P_BAR; P0[6] = Z_q * RHO_BAR
        if c_l > 0.0:
            P0[10] = c_l * (P_BAR / RHO_BAR - T_in)

    p_base = P0[4].copy()
    w_ch = V_ch / V_ch_tot
    p_base_mean = float(np.sum(p_base[ch] * w_ch))
    p_in_base = p_base[0].copy()
    p_face_base = float(np.sum(p_in_base * g["dA_in"]) / np.sum(g["dA_in"]))
    A_in_tot = float(np.sum(g["dA_in"]))

    j1_r = jv(1, S11 * etac)
    j02_r = jv(0, S02 * etac)
    j1_max = float(np.max(np.abs(j1_r)))
    j02_max = float(np.max(np.abs(j02_r)))
    j1_3d = (j1_r / j1_max)[None, :, None]
    j02_3d = (j02_r / j02_max)[None, :, None]
    th_3d = thc[None, None, :]
    r_3d = g["r_bar"]
    R_in = float(g["Rm"][0])

    P = P0.copy()
    if A0 != 0.0 and init_type != "none":
        c0 = np.sqrt(GAMMA * P0[4] / P0[0])
        if init_type == "bulk_k0":
            wx = np.where(xc <= L_A, 1.0, np.exp(-((xc - L_A) / 0.15) ** 2))[:, None, None]
            dp = A0 * P0[4] * wx
            P[4] += dp
            P[0] += dp / (c0 * c0)
        elif init_type == "spin_1T":
            phi = j1_3d * np.cos(th_3d)
            dp = A0 * P0[4] * phi
            P[4] += dp
            P[0] += dp / (c0 * c0)
            P[2] += A0 * (P0[4] / (P0[0] * c0)) * (-(S11 * jvp(1, S11 * etac) / (j1_max * g["Rm"][:, None]))[:, :, None] * np.sin(th_3d)) / (S11 / R_in)
            P[3] += A0 * (P0[4] / (P0[0] * c0)) * (j1_3d * np.cos(th_3d) / np.maximum(r_3d, 1e-4)) / (S11 / R_in)
        elif init_type == "mode_1R":
            phi = j02_3d * np.ones((nx, 1, nth))
            dp = A0 * P0[4] * phi
            P[4] += dp
            P[0] += dp / (c0 * c0)

    Q = e22.to_Q11(P, g)
    cavs = build_cavities(cav_spec, g)
    b_tf, b_sz = build_baffle_masks(nx, nr, nth, g, n_baffles)
    dn_w = 0.5 * g["Rm"] * g["deta_c"][-1]

    has_feed = feed_cfg is not None
    fc = dict(feed_cfg or {})
    fmode = int(fc.get("feed_mode", 0))
    wh_N = int(fc.get("wh_N", 32))
    has_noise = noise_spec is not None and float(noise_spec.get("sigma", 0.0)) > 0.0
    noise_sigma = float(noise_spec["sigma"]) if has_noise else 0.0
    noise_t_off = float(noise_spec.get("t_off", 1e9)) if has_noise else 1e9
    wf_noise, noise_basis = build_noise_basis(g) if has_noise else (None, None)

    kern = WhCKernel(
        nx, nr, nth, mode, init_type, outer_wall_noslip,
        n_baffles > 0 and nth >= 4, baffle_noslip,
        has_feed, feed_nl, feed_check_valve,
        cavs, has_noise, False, 0,
        M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap,
        fc, p_face_base, A_in_tot,
        cfl, noise_sigma, noise_t_off,
        g, dn_w[:, None], p_in_base, b_tf, b_sz,
        wf_noise[:, None, None] if wf_noise is not None else None,
        noise_basis,
    )

    feed_state = np.array([M_C_DEF, M_C_DEF, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    wh_state = np.zeros(2 * wh_N + 7, dtype=np.float64)
    if init_type == "suction_p1" and fmode == 4:
        wh_state[2 * wh_N + 2] = A0
    feed_diag = np.zeros(NDIAG, dtype=np.float64)
    max_cons = np.zeros(3, dtype=np.float64)
    cum_open_flux = np.zeros(2, dtype=np.float64)
    min_species = 1e9

    rng = np.random.default_rng(int(noise_spec.get("seed", 0))) if has_noise else None
    dW_seq = noise_spec.get("dW_seq", None) if has_noise else None
    dW_ptr = 0
    xi_buf = np.empty((0, 6), dtype=np.float64)
    xi_ptr = 0

    c1_b = j1_3d * np.cos(th_3d)
    s1_b = j1_3d * np.sin(th_3d)
    norm_1T = float(np.sum((c1_b ** 2) * w_ch))
    norm_1R = float(np.sum((j02_3d ** 2) * w_ch)) * nth

    def measure(Pp: np.ndarray, fs_now: np.ndarray, ws_now: np.ndarray):
        dp = Pp[4, ch] - p_base[ch]
        p_mean = float(np.sum(Pp[4, ch] * w_ch))
        dp_rms = float(np.sqrt(np.sum((dp ** 2) * w_ch)) / P_BAR) * 100.0
        dp_c1 = float(np.sum(dp * c1_b * w_ch) / max(norm_1T, 1e-15) / P_BAR)
        dp_s1 = float(np.sum(dp * s1_b * w_ch) / max(norm_1T, 1e-15) / P_BAR)
        dp_1R = float(np.sum(dp * j02_3d * w_ch) / max(norm_1R, 1e-15) / P_BAR)
        p_max_g = float(np.max(Pp[4, ch]))
        if fmode == 4:
            m_inj_v = M_C_DEF * (1.0 + float(ws_now[2 * wh_N]))
            p1_v = float(ws_now[2 * wh_N + 2])
            p_mid_v = float(ws_now[wh_N // 2])
            p_man_v = float(ws_now[wh_N - 1])
            dpa_v = float(ws_now[2 * wh_N + 3])
        else:
            m_inj_v = float(fs_now[1])
            p1_v = 0.0; p_mid_v = 0.0; p_man_v = 0.0
            dpa_v = float(fs_now[2])
        return p_mean, dp_rms, dp_c1, dp_s1, dp_1R, p_max_g, m_inj_v, p1_v, p_mid_v, p_man_v, dpa_v

    ts, p_means, p_rmss, c1s, s1s, a1Rs = [], [], [], [], [], []
    m_injs, p1s, p_mids, p_mans, dp_as = [], [], [], [], []
    p_max_global = float(np.max(P[4, ch]))
    m0 = measure(P, feed_state, wh_state)
    ts.append(0.0); p_means.append(m0[0]); p_rmss.append(m0[1]); c1s.append(m0[2])
    s1s.append(m0[3]); a1Rs.append(m0[4]); m_injs.append(m0[6])
    p1s.append(m0[7]); p_mids.append(m0[8]); p_mans.append(m0[9]); dp_as.append(m0[10])

    t = 0.0
    n_steps = 0
    dt_sum = 0.0
    n_out = int(round(t_end / dt_samp))
    fdt = float(fixed_dt) if fixed_dt is not None else -1.0
    ws_arg = wh_state if fmode == 4 else None

    for k_out in range(1, n_out + 1):
        te = min(k_out * dt_samp, t_end)
        while t < te - 1e-11:
            if dW_seq is not None:
                n_rem = len(dW_seq) - dW_ptr
                if n_rem <= 0:
                    break
                n_sub = min(n_rem, max(1, int(round((te - t) / fdt))))
                xi_blk = np.ascontiguousarray(dW_seq[dW_ptr:dW_ptr + n_sub], dtype=np.float64)
                n_done, t, min_species, ds = kern.advance_block(
                    Q, feed_state, ws_arg, t, te, fdt, n_sub, xi_blk, True,
                    None, max_cons, min_species, cum_open_flux, feed_diag,
                )
                dW_ptr += n_done
            elif has_noise:
                if xi_ptr >= len(xi_buf):
                    xi_buf = np.ascontiguousarray(rng.standard_normal((2048, 6)), dtype=np.float64)
                    xi_ptr = 0
                avail = len(xi_buf) - xi_ptr
                xi_blk = np.ascontiguousarray(xi_buf[xi_ptr:xi_ptr + avail], dtype=np.float64)
                n_done, t, min_species, ds = kern.advance_block(
                    Q, feed_state, ws_arg, t, te, fdt, avail, xi_blk, False,
                    None, max_cons, min_species, cum_open_flux, feed_diag,
                )
                xi_ptr += n_done
            else:
                n_done, t, min_species, ds = kern.advance_block(
                    Q, feed_state, ws_arg, t, te, fdt, 400, None, False,
                    None, max_cons, min_species, cum_open_flux, feed_diag,
                )
            n_steps += n_done
            dt_sum += ds
            if n_done == 0:
                break
        Pp = e22.from_Q11(Q, g, sp)
        mm = measure(Pp, feed_state, wh_state)
        ts.append(t); p_means.append(mm[0]); p_rmss.append(mm[1]); c1s.append(mm[2])
        s1s.append(mm[3]); a1Rs.append(mm[4]); m_injs.append(mm[6])
        p1s.append(mm[7]); p_mids.append(mm[8]); p_mans.append(mm[9]); dp_as.append(mm[10])
        if mm[5] > p_max_global:
            p_max_global = mm[5]
        if stop_linear_amp is not None and (abs(mm[0] - p_base_mean) / P_BAR > stop_linear_amp or abs(mm[7]) > 5.0 * stop_linear_amp):
            break

    cfl_hits = kern.get_cfl_hits()
    kern.close()

    return {
        "ts": np.array(ts, dtype=np.float64),
        "p_mean": np.array(p_means, dtype=np.float64),
        "p_base_mean": p_base_mean,
        "p_rms": np.array(p_rmss, dtype=np.float64),
        "c1": np.array(c1s, dtype=np.float64),
        "s1": np.array(s1s, dtype=np.float64),
        "a1R": np.array(a1Rs, dtype=np.float64),
        "m_inj": np.array(m_injs, dtype=np.float64),
        "p1": np.array(p1s, dtype=np.float64),
        "p_mid": np.array(p_mids, dtype=np.float64),
        "p_man": np.array(p_mans, dtype=np.float64),
        "dp_a": np.array(dp_as, dtype=np.float64),
        "wh_final": wh_state.copy(),
        "p_max_global": p_max_global,
        "feed_diag": feed_diag.copy(),
        "n_steps": int(n_steps),
        "dt_mean": float(dt_sum / max(n_steps, 1)),
        "t_final": float(t),
        "cfl_hits": int(cfl_hits),
    }


def get_physics_cache_sha() -> str:
    h = hashlib.sha256()
    h.update(get_kernel_sha().encode())
    for fn in (
        simulate_3d_wh_raw, build_cavities, build_baffle_masks, build_noise_basis,
        e22.relax_axi_ni_base, e22.to_Q11, e22.from_Q11,
        e21.build_cavities, e21.build_baffle_masks, e19.build_3d_geom,
    ):
        h.update(inspect.getsource(fn).encode())
    return h.hexdigest()[:16]


def _cache_key(prefix: str, spec: dict) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"psha": get_physics_cache_sha(), "spec": _json_canon(spec)}
    h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return CACHE_DIR / f"{prefix}_{h}.pkl"


def _run_base_job(job: tuple[str, dict]) -> tuple[str, dict]:
    name, spec = job
    kp = _cache_key(f"base_{name}", spec)
    if kp.exists():
        with open(kp, "rb") as f:
            return name, pickle.load(f)
    res = e22.relax_axi_ni_base(**spec)
    with open(kp, "wb") as f:
        pickle.dump(res, f)
    return name, res


def _run_sim_job(job: tuple[str, dict, np.ndarray | None, dict]) -> tuple[str, dict]:
    name, cfg, prim_base, extra = job
    kp = _cache_key(f"raw_{name}", {"cfg": cfg, "extra": extra})
    if kp.exists():
        with open(kp, "rb") as f:
            return name, pickle.load(f)
    raw = simulate_3d_wh_raw(**cfg, prim_base=prim_base)
    with open(kp, "wb") as f:
        pickle.dump(raw, f)
    return name, raw


def fit_mp_multi(
    ts: np.ndarray,
    y_rel: np.ndarray,
    t0: float = 25.0,
    t1: float | None = None,
    dt_d_target: float = 0.50,
    w_min: float = 0.025,
    w_max: float = 2.20,
) -> dict:
    """Model-order-selected multi-harmonic Matrix-Pencil extractor (dt_d=0.50 resolves omega up to 2.2)."""
    t_end = float(ts[-1])
    if t1 is None:
        t1 = min(t_end - 2.0, 235.0)
        if float(np.max(np.abs(y_rel))) > 0.025:
            idx_hi = np.where(np.abs(y_rel) > 0.018)[0]
            if len(idx_hi) > 0:
                t1 = max(55.0, float(ts[idx_hi[0]]))
    t0 = min(t0, 0.25 * t1)
    m = (ts >= t0) & (ts <= t1)
    tt = ts[m] - t0
    yy = y_rel[m].astype(np.float64)
    if len(tt) < 40 or np.std(yy) < 1e-14:
        return {"alpha": 0.0, "omega": 0.0, "r2": 0.0, "order": 0, "poles": [], "win": [float(t0), float(t1)]}

    step = max(1, int(round(dt_d_target / max(float(np.median(np.diff(tt))), 1e-6))))
    td = tt[::step]
    yd = yy[::step] - np.mean(yy[::step])
    N = len(yd)
    L = N // 3
    if L < 8:
        return {"alpha": 0.0, "omega": 0.0, "r2": 0.0, "order": 0, "poles": [], "win": [float(t0), float(t1)]}
    H = np.column_stack([yd[j:j + N - L] for j in range(L + 1)])
    Y1, Y2 = H[:, :-1], H[:, 1:]
    U, s, Vt = np.linalg.svd(Y1, full_matrices=False)
    dt_d = float(td[1] - td[0])

    cands = [o for o in (8, 6, 4, 2) if o <= len(s) and s[o - 1] / max(s[0], 1e-30) > 1e-7]
    if not cands:
        cands = [min(2, len(s))]

    best = None
    for M_ord in cands:
        Um, sm, Vm = U[:, :M_ord], s[:M_ord], Vt[:M_ord, :].T
        Z = (Um.T @ Y2 @ Vm) / sm[None, :]
        raw_p = []
        for z in np.linalg.eigvals(Z):
            if abs(z) <= 1e-8:
                continue
            lam = np.log(z) / dt_d
            if w_min <= lam.imag <= w_max and -0.25 <= lam.real <= 0.35:
                raw_p.append((float(lam.real), float(lam.imag)))
        if not raw_p:
            continue
        raw_p.sort(key=lambda p: p[1])
        poles = []
        for p in raw_p:
            if not poles or abs(p[1] - poles[-1][1]) > 1.5e-3 or abs(p[0] - poles[-1][0]) > 1.5e-3:
                poles.append(p)
        cols = []
        for al, om in poles:
            cols.append(np.exp(al * tt) * np.cos(om * tt))
            cols.append(np.exp(al * tt) * np.sin(om * tt))
        cols.append(np.ones_like(tt))
        A_mat = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(A_mat, yy, rcond=None)
        yhat = A_mat @ coef
        r2 = float(1.0 - np.sum((yy - yhat) ** 2) / (np.sum((yy - np.mean(yy)) ** 2) + 1e-30))
        info = []
        for idx, (al, om) in enumerate(poles):
            comp = coef[2 * idx] * cols[2 * idx] + coef[2 * idx + 1] * cols[2 * idx + 1]
            e_rms = float(np.sqrt(np.mean(comp ** 2)))
            amp = float(np.hypot(coef[2 * idx], coef[2 * idx + 1]))
            info.append({"alpha": al, "omega": om, "amp": amp, "e_rms": e_rms})
        max_e = max(p["e_rms"] for p in info)
        sig = [p for p in info if p["e_rms"] >= 0.025 * max_e]
        sig.sort(key=lambda p: p["alpha"], reverse=True)
        dom = sig[0]
        cand_out = {
            "alpha": dom["alpha"], "omega": dom["omega"], "r2": r2,
            "order": M_ord, "poles": sig, "win": [float(t0), float(t1)],
        }
        if best is None or r2 > best["r2"] + 5e-4:
            best = cand_out
        if r2 >= 0.9990:
            break
    if best is None:
        return {"alpha": 0.0, "omega": 0.0, "r2": 0.0, "order": 0, "poles": [], "win": [float(t0), float(t1)]}
    return best


def fit_with_win_spread(ts: np.ndarray, y_rel: np.ndarray) -> dict:
    """Run primary fit plus 3 sub-window fits to quantify window sensitivity."""
    f_main = fit_mp_multi(ts, y_rel)
    t0, t1 = f_main["win"]
    span = t1 - t0
    sub_alphas = []
    if span >= 60.0:
        for a, b in [(t0, t0 + 0.70 * span), (t0 + 0.15 * span, t1), (t0 + 0.30 * span, t1)]:
            fs = fit_mp_multi(ts, y_rel, t0=a, t1=b)
            if fs["r2"] >= 0.98 and abs(fs["omega"] - f_main["omega"]) < 0.05:
                sub_alphas.append(fs["alpha"])
    f_main["win_spread"] = float(max(sub_alphas) - min(sub_alphas)) if len(sub_alphas) >= 2 else 0.0
    return f_main


def bartlett_neff_trend(ts: np.ndarray, pr: np.ndarray, t0: float = 60.0) -> dict:
    """Bartlett autocorrelation-adjusted Neff linear trend test on instantaneous RMS (from Peer Review #23)."""
    from scipy.stats import t as student_t
    m = ts >= t0
    tt = ts[m]
    yy = pr[m]
    n = len(yy)
    if n < 30:
        return {"slope": 0.0, "tau_int": 1.0, "n_eff": float(n), "p_neff": 1.0}
    slope, intercept = np.polyfit(tt, yy, 1)
    resid = yy - (slope * tt + intercept)
    var = float(np.var(resid))
    if var < 1e-24:
        return {"slope": float(slope), "tau_int": 1.0, "n_eff": float(n), "p_neff": 1.0}
    max_lag = min(n // 4, 80)
    ac_sum = 0.0
    for k in range(1, max_lag + 1):
        rk = float(np.mean(resid[:-k] * resid[k:]) / var)
        if rk <= 0.0:
            break
        w = 1.0 - k / (max_lag + 1.0)
        ac_sum += w * rk
    tau_int = float(1.0 + 2.0 * ac_sum)
    n_eff = float(max(4.0, n / tau_int))
    sxx = float(np.sum((tt - np.mean(tt)) ** 2))
    se = float(np.sqrt(var * tau_int / max(sxx, 1e-30)))
    t_stat = float(slope / max(se, 1e-30))
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=max(2.0, n_eff - 2.0)))
    return {"slope": float(slope), "tau_int": tau_int, "n_eff": n_eff, "p_neff": p_val}


def summarize_raw_wh(raw: dict, t_late_override: float | None = None) -> dict:
    ts = raw["ts"]
    pm = raw["p_mean"]
    p_base0 = float(raw["p_base_mean"])
    pr = raw["p_rms"]
    c1, s1, a1R = raw["c1"], raw["s1"], raw["a1R"]
    mi = raw["m_inj"]
    p1 = raw["p1"]
    fd = raw["feed_diag"]
    t_end = float(raw["t_final"])

    t_late = float(t_late_override) if t_late_override is not None else max(0.55 * t_end, t_end - 80.0)
    lm = ts >= t_late
    p_rms_late = float(np.sqrt(np.mean(pr[lm] ** 2)))
    p_rms_peak = float(np.max(pr))
    dp_mean_late = (pm[lm] - p_base0) / P_BAR * 100.0
    k0_ac_rms_pct = float(np.std(dp_mean_late))
    k0_share_pct = float((k0_ac_rms_pct ** 2) / max(p_rms_late ** 2, 1e-15) * 100.0)
    a1T_late_pct = float(np.sqrt(np.mean(c1[lm] ** 2 + s1[lm] ** 2)) * 100.0)
    a1R_late_pct = float(np.sqrt(np.mean(a1R[lm] ** 2)) * 100.0)
    p1_rms_late_pct = float(np.sqrt(np.mean(p1[lm] ** 2)) * 100.0)
    p1_peak_pct = float(max(np.max(np.abs(p1)), fd[7]) * 100.0)
    p_pipe_peak_pct = float(fd[6] * 100.0)
    m_inj_rms_pct = float(np.std(mi[lm]) / M_C_DEF * 100.0)
    m_inj_max_pct = float(max(np.max(mi) / M_C_DEF, fd[5]) * 100.0)
    cv_closed_duty_pct = float(fd[4] / max(t_end, 1e-12) * 100.0)

    bins_40 = []
    n_bins = max(1, int(round(t_end / 40.0)))
    for bi in range(n_bins):
        bm = (ts >= 40.0 * bi) & (ts <= 40.0 * (bi + 1))
        if np.any(bm):
            bins_40.append(float(np.sqrt(np.mean(pr[bm] ** 2))))

    return {
        "t_final": t_end,
        "p_rms_late": p_rms_late,
        "p_rms_peak": p_rms_peak,
        "p_end": float(pr[-1]),
        "p_max_global": float(raw["p_max_global"]),
        "k0_ac_rms_pct": k0_ac_rms_pct,
        "k0_share_pct": k0_share_pct,
        "a1T_late_pct": a1T_late_pct,
        "a1R_late_pct": a1R_late_pct,
        "p1_rms_late_pct": p1_rms_late_pct,
        "p1_peak_pct": p1_peak_pct,
        "p_pipe_peak_pct": p_pipe_peak_pct,
        "m_inj_rms_pct": m_inj_rms_pct,
        "m_inj_max_pct": m_inj_max_pct,
        "cv_closed_duty_pct": cv_closed_duty_pct,
        "bins_40": bins_40,
        "cfl_hits": int(raw["cfl_hits"]),
        "n_steps": int(raw["n_steps"]),
        "dt_mean": float(raw["dt_mean"]),
    }


def pure_numpy_wh_rhs(wh_state: np.ndarray, fp: dict, dp_rel: float, u_act_eff: float = 0.0) -> np.ndarray:
    """Independent from-scratch pure-NumPy reference for feed_mode=4 waterhammer + Brennen + dual accumulators."""
    N = int(fp["wh_N"])
    dxi = 1.0 / N
    Lp = float(fp["L_p"]); Rp = float(fp.get("R_p", 0.0)); Tw = float(fp["T_w"])
    Cp = (Tw * Tw) / Lp
    C_cell = Cp * dxi; L_cell = Lp * dxi; R_cell = Rp * dxi
    f_nl = int(fp.get("nl", 0))
    f_cv = int(fp.get("check_valve", 0))

    def fq(q):
        if not f_nl:
            return q
        r = 1.0 + q
        return 0.5 * (r * abs(r) - 1.0)

    dwh = np.zeros_like(wh_state)
    p = wh_state[:N]
    q = wh_state[N:2 * N + 1]
    q_s = float(wh_state[2 * N + 1])
    p_1 = float(wh_state[2 * N + 2])
    dp_a1 = float(wh_state[2 * N + 3]); q_a1 = float(wh_state[2 * N + 4])
    dp_a2 = float(wh_state[2 * N + 5]); q_a2 = float(wh_state[2 * N + 6])

    has_pump = int(fp.get("wh_has_pump", 0))
    loc1 = int(fp.get("wh_acc1_loc", 0))
    loc2 = int(fp.get("wh_acc2_loc", 0))
    Ca1 = float(fp.get("Ca", 0.0)); La1 = float(fp.get("La1", 0.0))
    Ra1 = float(fp.get("Ra", 0.0)); Ra1_nl = float(fp.get("Ra_nl", 0.0))
    Ca2 = float(fp.get("Ca2", 0.0)); La2 = float(fp.get("La2", 0.0))
    Ra2 = float(fp.get("Ra2", 0.0)); Ra2_nl = float(fp.get("Ra2_nl", 0.0))

    def eval_acc(Ca_k, La_k, Ra_k, Ranl_k, loc_k, dp_a, q_a):
        if Ca_k <= 0.0:
            return 0.0, 0.0, 0.0
        p_tap = (p_1 if has_pump else 0.0) if loc_k < 0 else float(p[min(loc_k, N - 1)])
        if La_k > 0.0:
            return q_a, q_a / Ca_k, (p_tap - dp_a - Ra_k * q_a - Ranl_k * abs(q_a) * q_a) / La_k
        dp_d = p_tap - dp_a
        if Ranl_k > 0.0:
            qa = (1.0 if dp_d >= 0.0 else -1.0) * (-Ra_k + np.sqrt(Ra_k * Ra_k + 4.0 * Ranl_k * abs(dp_d))) / (2.0 * Ranl_k)
        else:
            qa = dp_d / Ra_k if Ra_k > 0.0 else 0.0
        return qa, qa / Ca_k, 0.0

    qa1, dwh[2 * N + 3], dwh[2 * N + 4] = eval_acc(Ca1, La1, Ra1, Ra1_nl, loc1, dp_a1, q_a1)
    qa2, dwh[2 * N + 5], dwh[2 * N + 6] = eval_acc(Ca2, La2, Ra2, Ra2_nl, loc2, dp_a2, q_a2)

    p_up = 0.0
    if has_pump and float(fp.get("C_b", 0.0)) > 0.0 and float(fp.get("L_s", 0.0)) > 0.0:
        Ls = float(fp["L_s"]); Rs = float(fp.get("R_s", 0.0))
        Cb = float(fp["C_b"]); Mb = float(fp.get("M_b", 0.0)); mp = float(fp.get("m_p", 0.0))
        dqs = (-p_1 - Rs * fq(q_s)) / Ls
        qa_suc = (qa1 if (Ca1 > 0.0 and loc1 < 0) else 0.0) + (qa2 if (Ca2 > 0.0 and loc2 < 0) else 0.0)
        dwh[2 * N + 1] = dqs
        dwh[2 * N + 2] = (q_s - q[0] - Mb * dqs - qa_suc) / Cb
        p_up = (1.0 + mp) * p_1

    L0 = float(fp.get("L_pump", 0.0)) + 0.5 * L_cell
    R0 = float(fp.get("R_pump", 0.0)) + 0.5 * R_cell
    dwh[N] = (p_up - p[0] - R0 * fq(q[0])) / L0
    for k in range(1, N):
        dwh[N + k] = (p[k - 1] - p[k] - R_cell * fq(q[k])) / L_cell
    qN_cur = max(-1.0, float(q[N])) if f_cv else float(q[N])
    Ld = 2.0 * float(fp["psi_d"]) * float(fp["tau_d"])
    Rd = 2.0 * float(fp["psi_d"])
    LN = 0.5 * L_cell + Ld
    RN = 0.5 * R_cell + Rd
    dqN = (p[N - 1] + u_act_eff - dp_rel - RN * fq(qN_cur)) / LN
    if f_cv and qN_cur <= -1.0 and dqN < 0.0:
        dqN = 0.0
    dwh[2 * N] = dqN
    for i in range(N):
        qr = qN_cur if i == N - 1 else q[i + 1]
        qac = (qa1 if (Ca1 > 0.0 and loc1 == i) else 0.0) + (qa2 if (Ca2 > 0.0 and loc2 == i) else 0.0)
        dwh[i] = (q[i] - qr - qac) / C_cell
    return dwh


def run_exp1_verification(base48: dict) -> dict:
    """Exp 1: Bit-exact Entry 024 parity, 12-config NumPy parity, Lyapunov/Brennen energy,
    O(1/N^2) discrete-vs-continuous hyperbolic TF & C99 FD-Jacobian, RK2 O(dt^2), stiffness guard.
    """
    sp = dict(NI_DEF)
    _, Q_c, L_vap, _ = e22.ni_energy_params(sp)
    mu = 1.0 / RE_DEF; k_th = CP * mu / PR; D_v = mu / SC
    nx, nr, nth = 48, 14, 1
    g = e19.build_3d_geom(nx, nr, nth, M_c=M_C_DEF, mode="bell_smooth", x_stretch=1.5)
    P0 = base48["P_axi"][:, :, :, None].copy()
    Q0 = e22.to_Q11(P0, g)
    p_in_b = P0[4, 0].copy()
    p_face_b = float(np.sum(p_in_b * g["dA_in"]) / np.sum(g["dA_in"]))
    A_in_tot = float(np.sum(g["dA_in"]))
    dn_w = 0.5 * g["Rm"] * g["deta_c"][-1]
    b_tf, b_sz = build_baffle_masks(nx, nr, nth, g, 0)
    rng = np.random.default_rng(2027)

    # 1A. Bit-exact Entry 024 parity across feed_mode 0..3
    Q_pert = Q0.copy()
    Q_pert[4] *= (1.0 + 0.03 * rng.standard_normal(Q0[4].shape))
    fs_t = np.array([0.135, 0.108, 0.042, -0.025, 0.011, 0.018], dtype=np.float64)
    e024_max_Q = 0.0; e024_max_f = 0.0
    for fm in (0, 1, 2, 3):
        fc = dict(feed_mode=fm, psi=0.25, tau_inj=1.0, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0,
                  Ca=19.8, Ra=0.08, Ra_nl=0.25, Kp=0.75, Kd=1.5, tau_df=0.5, w_v=0.4, zeta_v=0.5, u_max=0.08, hard_stop=1)
        ko = PogoCKernel(nx, nr, nth, "bell_smooth", "base", True, False, False, True, True, True, [], False, False, 0,
                         M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, fc, p_face_b, A_in_tot, 0.24, 0.0, 1e9,
                         g, dn_w[:, None], p_in_b, b_tf, b_sz, None, None)
        kn = WhCKernel(nx, nr, nth, "bell_smooth", "base", True, False, False, True, True, True, [], False, False, 0,
                       M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, fc, p_face_b, A_in_tot, 0.24, 0.0, 1e9,
                       g, dn_w[:, None], p_in_b, b_tf, b_sz, None, None)
        r1, _, _, df1, _ = ko.compute_rhs(Q_pert, fs_t)
        r2, _, _, df2, _, _ = kn.compute_rhs(Q_pert, fs_t, None)
        e024_max_Q = max(e024_max_Q, float(np.max(np.abs(r1 - r2))))
        e024_max_f = max(e024_max_f, float(np.max(np.abs(df1 - df2))))
        ko.close(); kn.close()

    # 1B. 12-config pure-NumPy full-RHS parity for feed_mode=4
    Pp_pert = e22.from_Q11(Q_pert, g, sp)
    p_face_p = float(np.sum(Pp_pert[4, 0] * g["dA_in"]) / A_in_tot)
    dp_rel_p = (p_face_p - p_face_b) / P_BAR
    cfgs_12 = [
        dict(wh_N=16, wh_has_pump=0, wh_acc1_loc=0, wh_acc2_loc=0, wh_active=0, T_w=12.0, L_p=5.0, R_p=0.04, L_pump=0.0, R_pump=0.0, psi_d=0.10, tau_d=0.5, Ca=0.0, La1=0.0, Ra=0.0, Ra_nl=0.0, Ca2=0.0, La2=0.0, Ra2=0.0, Ra2_nl=0.0, nl=0, check_valve=0),
        dict(wh_N=32, wh_has_pump=0, wh_acc1_loc=12, wh_acc2_loc=0, wh_active=0, T_w=22.0, L_p=6.0, R_p=0.02, L_pump=0.1, R_pump=0.02, psi_d=0.06, tau_d=0.5, Ca=12.0, La1=0.25, Ra=0.20, Ra_nl=0.3, Ca2=0.0, La2=0.0, Ra2=0.0, Ra2_nl=0.0, nl=1, check_valve=1),
        dict(wh_N=16, wh_has_pump=0, wh_acc1_loc=8, wh_acc2_loc=0, wh_active=0, T_w=16.0, L_p=4.0, R_p=0.05, L_pump=0.0, R_pump=0.0, psi_d=0.15, tau_d=0.5, Ca=10.0, La1=0.0, Ra=0.25, Ra_nl=0.0, Ca2=0.0, La2=0.0, Ra2=0.0, Ra2_nl=0.0, nl=0, check_valve=0),
        dict(wh_N=16, wh_has_pump=0, wh_acc1_loc=8, wh_acc2_loc=0, wh_active=0, T_w=16.0, L_p=4.0, R_p=0.05, L_pump=0.0, R_pump=0.0, psi_d=0.15, tau_d=0.5, Ca=10.0, La1=0.0, Ra=0.25, Ra_nl=0.4, Ca2=0.0, La2=0.0, Ra2=0.0, Ra2_nl=0.0, nl=1, check_valve=0),
        dict(wh_N=24, wh_has_pump=1, wh_acc1_loc=-1, wh_acc2_loc=0, wh_active=0, T_w=10.0, L_p=3.5, R_p=0.04, L_s=1.5, R_s=0.06, C_b=4.0, M_b=2.2, m_p=0.0, L_pump=0.3, R_pump=0.04, psi_d=0.65, tau_d=0.5, Ca=12.0, La1=0.25, Ra=0.15, Ra_nl=0.2, Ca2=0.0, La2=0.0, Ra2=0.0, Ra2_nl=0.0, nl=1, check_valve=1),
        dict(wh_N=24, wh_has_pump=1, wh_acc1_loc=-1, wh_acc2_loc=12, wh_active=0, T_w=22.0, L_p=6.0, R_p=0.02, L_s=1.5, R_s=0.06, C_b=4.0, M_b=2.0, m_p=0.18, L_pump=0.3, R_pump=0.04, psi_d=0.06, tau_d=0.5, Ca=12.0, La1=0.25, Ra=0.15, Ra_nl=0.25, Ca2=12.0, La2=0.20, Ra2=0.30, Ra2_nl=0.25, nl=1, check_valve=1),
        dict(wh_N=16, wh_has_pump=1, wh_acc1_loc=-1, wh_acc2_loc=15, wh_active=0, T_w=14.0, L_p=5.0, R_p=0.03, L_s=1.2, R_s=0.05, C_b=6.0, M_b=1.5, m_p=-0.15, L_pump=0.2, R_pump=0.03, psi_d=0.20, tau_d=0.4, Ca=8.0, La1=0.0, Ra=0.20, Ra_nl=0.3, Ca2=10.0, La2=0.0, Ra2=0.25, Ra2_nl=0.3, nl=1, check_valve=0),
        dict(wh_N=16, wh_has_pump=1, wh_acc1_loc=0, wh_acc2_loc=15, wh_active=0, T_w=18.0, L_p=5.0, R_p=0.03, L_s=1.5, R_s=0.06, C_b=8.0, M_b=0.0, m_p=0.0, L_pump=0.3, R_pump=0.04, psi_d=0.25, tau_d=0.5, Ca=10.0, La1=0.30, Ra=0.12, Ra_nl=0.0, Ca2=10.0, La2=0.30, Ra2=0.12, Ra2_nl=0.0, nl=0, check_valve=0),
        dict(wh_N=16, wh_has_pump=1, wh_acc1_loc=-1, wh_acc2_loc=-1, wh_active=0, T_w=10.0, L_p=4.0, R_p=0.04, L_s=1.5, R_s=0.06, C_b=4.0, M_b=1.2, m_p=0.05, L_pump=0.3, R_pump=0.04, psi_d=0.30, tau_d=0.5, Ca=6.0, La1=0.20, Ra=0.15, Ra_nl=0.1, Ca2=6.0, La2=0.25, Ra2=0.18, Ra2_nl=0.1, nl=1, check_valve=0),
        dict(wh_N=16, wh_has_pump=1, wh_acc1_loc=8, wh_acc2_loc=8, wh_active=0, T_w=12.0, L_p=4.0, R_p=0.04, L_s=1.5, R_s=0.06, C_b=4.0, M_b=0.8, m_p=0.0, L_pump=0.3, R_pump=0.04, psi_d=0.25, tau_d=0.5, Ca=6.0, La1=0.20, Ra=0.15, Ra_nl=0.0, Ca2=6.0, La2=0.25, Ra2=0.18, Ra2_nl=0.0, nl=0, check_valve=0),
        # Check-valve closed config (q_N = -1.2 clamped to -1.0)
        dict(wh_N=16, wh_has_pump=0, wh_acc1_loc=8, wh_acc2_loc=0, wh_active=0, T_w=12.0, L_p=4.0, R_p=0.04, L_pump=0.0, R_pump=0.0, psi_d=0.15, tau_d=0.5, Ca=10.0, La1=0.25, Ra=0.15, Ra_nl=0.2, Ca2=0.0, La2=0.0, Ra2=0.0, Ra2_nl=0.0, nl=1, check_valve=1, force_cv_closed=True),
        # Active servo-valve + waterhammer
        dict(wh_N=16, wh_has_pump=1, wh_acc1_loc=-1, wh_acc2_loc=0, wh_active=1, T_w=14.0, L_p=4.0, R_p=0.04, L_s=1.5, R_s=0.06, C_b=4.0, M_b=1.5, m_p=0.0, L_pump=0.3, R_pump=0.04, psi_d=0.25, tau_d=0.5, Ca=10.0, La1=0.25, Ra=0.15, Ra_nl=0.0, Ca2=0.0, La2=0.0, Ra2=0.0, Ra2_nl=0.0, Kp=0.75, Kd=1.0, tau_df=0.5, w_v=0.4, zeta_v=0.5, u_max=0.02, hard_stop=1, nl=1, check_valve=1),
    ]
    max_wh_parity = 0.0
    for idx_c, c_spec in enumerate(cfgs_12):
        fc = dict(feed_mode=4, **c_spec)
        N_c = int(fc["wh_N"])
        ws = 0.18 * rng.standard_normal(2 * N_c + 7)
        if c_spec.get("force_cv_closed"):
            ws[2 * N_c] = -1.15
            ws[N_c - 1] = -0.35
        kn = WhCKernel(nx, nr, nth, "bell_smooth", "base", True, False, False, True, bool(fc["nl"]), bool(fc["check_valve"]),
                       [], False, False, 0, M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, fc, p_face_b, A_in_tot, 0.24, 0.0, 1e9,
                       g, dn_w[:, None], p_in_b, b_tf, b_sz, None, None)
        _, _, _, _, dwh_c, _ = kn.compute_rhs(Q_pert, fs_t, ws)
        kn.close()
        u_eff = 0.0
        if fc["wh_active"]:
            u_eff = float(np.clip(fs_t[3], -fc["u_max"], fc["u_max"])) if fc.get("hard_stop") else float(fs_t[3])
        dwh_py = pure_numpy_wh_rhs(ws, fc, dp_rel_p, u_act_eff=u_eff)
        err = float(np.max(np.abs(dwh_c - dwh_py)))
        max_wh_parity = max(max_wh_parity, err)

    # 1C. Exact Lyapunov passive energy conservation (50 states), exact non-passive Brennen power balance (50 states),
    #     2000-state nonlinear strict passivity check (0/2000 violations), & positive Brennen energy injection witness
    fp_lossless = dict(
        feed_mode=4, wh_N=16, wh_has_pump=1, wh_acc1_loc=7, wh_acc2_loc=-1, wh_active=0,
        T_w=12.0, L_p=5.0, R_p=0.0, L_s=1.5, R_s=0.0, C_b=4.0, M_b=0.0, m_p=0.0,
        L_pump=0.3, R_pump=0.0, psi_d=0.0, tau_d=0.5,
        Ca=10.0, La1=0.25, Ra=0.0, Ra_nl=0.0, Ca2=8.0, La2=0.20, Ra2=0.0, Ra2_nl=0.0,
        nl=0, check_valve=0,
    )
    fp_brennen = dict(
        feed_mode=4, wh_N=16, wh_has_pump=1, wh_acc1_loc=7, wh_acc2_loc=-1, wh_active=0,
        T_w=12.0, L_p=5.0, R_p=0.04, L_s=1.5, R_s=0.06, C_b=4.0, M_b=2.0, m_p=0.15,
        L_pump=0.3, R_pump=0.04, psi_d=0.20, tau_d=0.5,
        Ca=10.0, La1=0.25, Ra=0.15, Ra_nl=0.30, Ca2=8.0, La2=0.20, Ra2=0.20, Ra2_nl=0.25,
        nl=1, check_valve=0,
    )
    fp_nl_pass = dict(fp_brennen, M_b=0.0, m_p=0.0)

    def _dEdt_from_c(fp_k, ws_vec):
        N_k = int(fp_k["wh_N"]); dxi = 1.0 / N_k
        Cp = fp_k["T_w"] ** 2 / fp_k["L_p"]; C_cell = Cp * dxi; L_cell = fp_k["L_p"] * dxi
        L0 = fp_k["L_pump"] + 0.5 * L_cell; LN = 0.5 * L_cell + 2.0 * fp_k["psi_d"] * fp_k["tau_d"]
        kn = WhCKernel(nx, nr, nth, "bell_smooth", "base", True, False, False, True, bool(fp_k["nl"]), False,
                       [], False, False, 0, M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, fp_k, p_face_b, A_in_tot, 0.24, 0.0, 1e9,
                       g, dn_w[:, None], p_in_b, b_tf, b_sz, None, None)
        _, _, _, _, dwh, _ = kn.compute_rhs(Q0, np.zeros(6), ws_vec)
        kn.close()
        dE = C_cell * float(np.dot(ws_vec[:N_k], dwh[:N_k]))
        dE += L0 * ws_vec[N_k] * dwh[N_k] + L_cell * float(np.dot(ws_vec[N_k + 1:2 * N_k], dwh[N_k + 1:2 * N_k])) + LN * ws_vec[2 * N_k] * dwh[2 * N_k]
        dE += fp_k["L_s"] * ws_vec[2 * N_k + 1] * dwh[2 * N_k + 1] + fp_k["C_b"] * ws_vec[2 * N_k + 2] * dwh[2 * N_k + 2]
        dE += fp_k["Ca"] * ws_vec[2 * N_k + 3] * dwh[2 * N_k + 3] + fp_k["La1"] * ws_vec[2 * N_k + 4] * dwh[2 * N_k + 4]
        dE += fp_k["Ca2"] * ws_vec[2 * N_k + 5] * dwh[2 * N_k + 5] + fp_k["La2"] * ws_vec[2 * N_k + 6] * dwh[2 * N_k + 6]
        return float(dE)

    lyap_lossless_max = 0.0
    lyap_brennen_max = 0.0
    brennen_pos_power_max = 0.0
    for _ in range(50):
        ws = 0.20 * rng.standard_normal(2 * 16 + 7)
        dE0 = _dEdt_from_c(fp_lossless, ws)
        _, P0_ex = wh_network_energy_and_power(ws, fp_lossless, dp_face=0.0, u_act=0.0)
        lyap_lossless_max = max(lyap_lossless_max, abs(dE0 - P0_ex))

        dEb = _dEdt_from_c(fp_brennen, ws)
        _, Pb_ex = wh_network_energy_and_power(ws, fp_brennen, dp_face=0.0, u_act=0.0)
        lyap_brennen_max = max(lyap_brennen_max, abs(dEb - Pb_ex))
        if dEb > brennen_pos_power_max:
            brennen_pos_power_max = dEb

    # Dedicated suction-dominated witness confirming positive energy injection dE/dt > 0 when M_b > 0
    ws_wit = np.zeros(2 * 16 + 7)
    ws_wit[2 * 16 + 2] = 0.25  # p_1 = 0.25 -> +M_b/L_s * p_1^2 > 0
    brennen_witness_dEdt = _dEdt_from_c(fp_brennen, ws_wit)
    brennen_pos_power_max = max(brennen_pos_power_max, brennen_witness_dEdt)

    nl_pass_violations = 0
    for _ in range(2000):
        ws = 0.8 * rng.standard_normal(2 * 16 + 7)
        _, Pn = wh_network_energy_and_power(ws, fp_nl_pass, dp_face=0.0, u_act=0.0)
        if Pn > 1e-13:
            nl_pass_violations += 1

    # 1D. C99 FD-Jacobian vs exact discrete Y_wh,N(i*w) + O(1/N^2) convergence to continuous hyperbolic Y_wh(i*w)
    fp_tf = dict(
        feed_mode=4, wh_N=32, wh_has_pump=1, wh_acc1_loc=16, wh_acc2_loc=-1, wh_active=0,
        T_w=12.0, L_p=4.0, R_p=0.06, L_s=1.2, R_s=0.08, C_b=8.0, M_b=0.6, m_p=0.1,
        L_pump=0.3, R_pump=0.04, psi_d=0.25, tau_d=0.5,
        Ca=12.0, La1=0.25, Ra=0.08, Ra_nl=0.0, Ca2=6.0, La2=0.20, Ra2=0.10, Ra2_nl=0.0,
        nl=0, check_valve=0,
    )
    N_tf = 32; nwh_tf = 2 * N_tf + 7
    kn_tf = WhCKernel(nx, nr, nth, "bell_smooth", "base", True, False, False, True, False, False,
                      [], False, False, 0, M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, fp_tf, p_face_b, A_in_tot, 0.24, 0.0, 1e9,
                      g, dn_w[:, None], p_in_b, b_tf, b_sz, None, None)
    eps_fd = 1e-6
    A_fd = np.zeros((nwh_tf, nwh_tf), dtype=np.float64)
    for j in range(nwh_tf):
        wp = np.zeros(nwh_tf); wp[j] = eps_fd
        wm = np.zeros(nwh_tf); wm[j] = -eps_fd
        _, _, _, _, dp_w, _ = kn_tf.compute_rhs(Q0, np.zeros(6), wp)
        _, _, _, _, dm_w, _ = kn_tf.compute_rhs(Q0, np.zeros(6), wm)
        A_fd[:, j] = (dp_w - dm_w) / (2.0 * eps_fd)
    # Input vector b_fd = d(dwh)/d(dp_face)
    Qp_p = P0.copy(); Qp_p[4] += eps_fd * P_BAR; Q_p_plus = e22.to_Q11(Qp_p, g)
    Qp_m = P0.copy(); Qp_m[4] -= eps_fd * P_BAR; Q_p_minus = e22.to_Q11(Qp_m, g)
    _, _, _, _, dwp, _ = kn_tf.compute_rhs(Q_p_plus, np.zeros(6), np.zeros(nwh_tf))
    _, _, _, _, dwm, _ = kn_tf.compute_rhs(Q_p_minus, np.zeros(6), np.zeros(nwh_tf))
    b_fd = (dwp - dwm) / (2.0 * eps_fd)
    kn_tf.close()

    freqs_tf = [0.06, 0.15, 0.28, 0.42, 0.60, 0.78, 0.90]
    fd_tf_max_rel = 0.0
    for w in freqs_tf:
        x_fd = np.linalg.solve(1j * w * np.eye(nwh_tf) - A_fd, b_fd)
        Y_fd = complex(-x_fd[2 * N_tf])
        Y_ex = wh_feed_admittance_discrete(1j * w, fp_tf)
        rel = abs(Y_fd - Y_ex) / abs(Y_ex)
        fd_tf_max_rel = max(fd_tf_max_rel, float(rel))

    grid_conv_tf = {}
    for w_c in [0.15, 0.42, 0.78]:
        errs_N = []
        for N_g in [16, 32, 64, 128]:
            fpN = dict(fp_tf, wh_N=N_g, wh_acc1_loc=N_g // 2, xi_a1=(N_g // 2 + 0.5) / N_g)
            Yc = wh_feed_admittance_continuous(1j * w_c, fpN)
            Yd = wh_feed_admittance_discrete(1j * w_c, fpN)
            errs_N.append(float(abs(Yd - Yc) / abs(Yc)))
        orders = [float(np.log2(errs_N[i] / errs_N[i + 1])) for i in range(3)]
        grid_conv_tf[f"w_{w_c:.2f}"] = {"N": [16, 32, 64, 128], "rel_err": errs_N, "order": orders}

    # Exact Brennen passivity crossover omega_pass
    fp_pass = dict(BREN_EXP3_BASE, Ca=0.0, Ca2=0.0)
    w_pass = brennen_passivity_omega(fp_pass["R_s"], fp_pass["M_b"], fp_pass["L_s"])
    re_at_pass = float(brennen_suction_admittance(1j * w_pass, fp_pass).real)
    re_below = float(brennen_suction_admittance(1j * 0.75 * w_pass, fp_pass).real)
    re_above = float(brennen_suction_admittance(1j * 1.25 * w_pass, fp_pass).real)

    # RK2 O(dt^2) temporal convergence on standalone coupled waterhammer+Brennen step
    ws_init = 0.08 * rng.standard_normal(2 * 16 + 7)
    fp_rk = dict(fp_brennen, wh_N=16, nl=1)
    kn_rk = WhCKernel(nx, nr, nth, "bell_smooth", "base", True, False, False, True, True, False,
                      [], False, False, 0, M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, fp_rk, p_face_b, A_in_tot, 0.24, 0.0, 1e9,
                      g, dn_w[:, None], p_in_b, b_tf, b_sz, None, None)
    rk_finals = []
    for dt_rk in [0.0020, 0.0010, 0.0005, 0.00025]:
        Qt = Q0.copy(); fst = np.zeros(6); wst = ws_init.copy()
        n_st = int(round(0.20 / dt_rk))
        kn_rk.advance_block(Qt, fst, wst, 0.0, 0.20, dt_rk, n_st, None, False, None, np.zeros(3), 1.0, np.zeros(2), np.zeros(NDIAG))
        rk_finals.append(wst.copy())
    kn_rk.close()
    e1 = float(np.linalg.norm(rk_finals[0] - rk_finals[3]))
    e2 = float(np.linalg.norm(rk_finals[1] - rk_finals[3]))
    e3 = float(np.linalg.norm(rk_finals[2] - rk_finals[3]))
    rk2_order = float(np.log2(e1 / e2))
    rk2_order_fine = float(np.log2(e2 / e3))

    # 288-config nonlinear RK2 stiffness guard stress test
    stiff_fails = 0; stiff_total = 0
    for Tw_s in [4.0, 14.0, 32.0]:
        for Cb_s in [2.0, 8.0]:
            for Mb_s in [0.0, 2.0]:
                for Ca_s in [0.0, 12.0, 24.0]:
                    for La_s in [0.0, 0.25]:
                        for Ra_s in [0.15, 0.50]:
                            for loc_s in [-1, 0, 15]:
                                if Ca_s == 0.0 and (La_s > 0.0 or Ra_s > 0.2 or loc_s != -1):
                                    continue
                                stiff_total += 1
                                fc_s = dict(
                                    feed_mode=4, wh_N=16, wh_has_pump=1, wh_acc1_loc=loc_s, wh_acc2_loc=0, wh_active=0,
                                    T_w=Tw_s, L_p=5.0, R_p=0.04, L_s=1.5, R_s=0.06, C_b=Cb_s, M_b=Mb_s, m_p=0.0,
                                    L_pump=0.3, R_pump=0.04, psi_d=0.10, tau_d=0.5,
                                    Ca=Ca_s, La1=La_s, Ra=Ra_s, Ra_nl=0.5, Ca2=0.0, nl=1, check_valve=1,
                                )
                                ks = WhCKernel(nx, nr, nth, "bell_smooth", "base", True, False, False, True, True, True,
                                               [], False, False, 0, M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, fc_s, p_face_b, A_in_tot,
                                               0.24, 0.0, 1e9, g, dn_w[:, None], p_in_b, b_tf, b_sz, None, None)
                                Qt = Q0.copy(); fst = np.zeros(6)
                                wst = 0.35 * np.ones(2 * 16 + 7)
                                dt_inv = ks.max_inv_dt(Qt, fst, wst)
                                dt_s = 1.0 / dt_inv
                                ks.advance_block(Qt, fst, wst, 0.0, 10.0 * dt_s, dt_s, 10, None, False, None, np.zeros(3), 1.0, np.zeros(2), np.zeros(NDIAG))
                                ks.close()
                                if not np.all(np.isfinite(wst)) or float(np.max(np.abs(wst))) > 1e3:
                                    stiff_fails += 1

    return {
        "e024_parity_max_dQ": e024_max_Q,
        "e024_parity_max_dfeed": e024_max_f,
        "numpy_12cfg_max_err": max_wh_parity,
        "lyap_lossless_50_max_err": lyap_lossless_max,
        "lyap_brennen_50_max_err": lyap_brennen_max,
        "brennen_pos_power_witness": float(brennen_witness_dEdt),
        "nl_passivity_2000_violations": int(nl_pass_violations),
        "fd_jacobian_7freq_max_rel_err": fd_tf_max_rel,
        "grid_conv_tf": grid_conv_tf,
        "brennen_omega_pass": w_pass,
        "brennen_reY_at_pass": re_at_pass,
        "brennen_reY_below": re_below,
        "brennen_reY_above": re_above,
        "rk2_order": rk2_order,
        "rk2_order_fine": rk2_order_fine,
        "stiffness_guard_total": int(stiff_total),
        "stiffness_guard_fails": int(stiff_fails),
    }


def _collect_jobs(jobs: list[tuple[str, dict, np.ndarray | None, dict]], max_workers: int = 12, label: str = "") -> dict[str, dict]:
    out = {}
    t0 = time.time()
    n_tot = len(jobs)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_run_sim_job, j): j[0] for j in jobs}
        done = 0
        for fut in as_completed(futs):
            name, raw = fut.result()
            out[name] = raw
            done += 1
            if done % max(1, n_tot // 4) == 0 or done == n_tot:
                print(f"  [{label}] {done}/{n_tot} done ({time.time() - t0:.1f}s)", flush=True)
    return out


def main():
    t_start = time.time()
    ksha = get_kernel_sha()
    psha = get_physics_cache_sha()
    print(f"=== Entry 027: Distributed 1D Waterhammer + Brennen Cavitation + Spatial Accumulator Placement ===")
    print(f"KERNEL_SHA = {ksha} | PHYSICS_CACHE_SHA = {psha}", flush=True)

    # 0. Relax 3 matched axisymmetric bases in parallel
    base_specs = [
        ("48xs_vl", dict(nx=48, nr=14, x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True, sp_override=dict(NI_DEF, limiter="van_leer"))),
        ("64xs_vl", dict(nx=64, nr=14, x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True, sp_override=dict(NI_DEF, limiter="van_leer"))),
        ("48xs_va", dict(nx=48, nr=14, x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True, sp_override=dict(NI_DEF, limiter="van_albada"))),
    ]
    bases = {}
    with ProcessPoolExecutor(max_workers=3) as ex:
        for name, res in ex.map(_run_base_job, base_specs):
            bases[name] = res
            print(f"  Base {name}: rhs={res['rhs_max']:.3e}, x_f={res['x_f']:.4f}, Z_ch={res['Z_ch']:.4f}", flush=True)

    P48 = bases["48xs_vl"]["P_axi"]
    P64 = bases["64xs_vl"]["P_axi"]
    Pva = bases["48xs_va"]["P_axi"]

    # 1. Exp 1: Mathematical & numerical verification
    print("\n--- Exp 1: Exact Verification ---", flush=True)
    exp1 = run_exp1_verification(bases["48xs_vl"])
    print(f"  E024 parity: dQ={exp1['e024_parity_max_dQ']:.2e}, dfeed={exp1['e024_parity_max_dfeed']:.2e}", flush=True)
    print(f"  12-cfg NumPy parity: {exp1['numpy_12cfg_max_err']:.2e}", flush=True)
    print(f"  Lyapunov: lossless={exp1['lyap_lossless_50_max_err']:.2e}, brennen={exp1['lyap_brennen_50_max_err']:.2e}, witness_dEdt={exp1['brennen_pos_power_witness']:+.4e}, nl_viol={exp1['nl_passivity_2000_violations']}/2000", flush=True)
    print(f"  FD-Jacobian TF max rel err: {exp1['fd_jacobian_7freq_max_rel_err']:.2e} | RK2 orders: {exp1['rk2_order']:.3f}, {exp1['rk2_order_fine']:.3f} | Stiffness fails: {exp1['stiffness_guard_fails']}/{exp1['stiffness_guard_total']}", flush=True)

    # 2. Build all Axisymmetric Jobs (Exp 2 + Exp 3 + Exp 4A/4B + Exp 4D axi CRN)
    print("\n--- Running Axisymmetric Campaigns (Exp 2, 3, 4A, 4B) ---", flush=True)
    axi_jobs = []

    def add_axi(name, fc, P_b=P48, nx=48, sp_ov=None, t_end=240.0, A0=2e-4, nl=False, cv=False, init_type="bulk_k0", stop_amp=0.04, cav_spec=None, noise_spec=None, fixed_dt=None):
        cfg = dict(
            nx=nx, nr=14, nth=1, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True,
            sp_override=sp_ov, init_type=init_type, A0=A0, t_end=t_end, dt_samp=0.25, cfl=0.24,
            fixed_dt=fixed_dt, n_baffles=0, baffle_noslip=False, cav_spec=cav_spec,
            feed_cfg=fc, feed_nl=nl, feed_check_valve=cv, noise_spec=noise_spec, stop_linear_amp=stop_amp,
        )
        axi_jobs.append((name, cfg, P_b, {"b": nx, "lim": (sp_ov or {}).get("limiter", "van_leer")}))

    # Exp 2: Lumped vs Distributed Waterhammer T_w sweep (psi_d=0.06, L_p=6.0, R_p=0.02)
    R_tot_e2 = WH_EXP2_BASE["R_p"] + 2.0 * WH_EXP2_BASE["psi_d"]
    L_tot_e2 = WH_EXP2_BASE["L_p"] + 2.0 * WH_EXP2_BASE["psi_d"] * WH_EXP2_BASE["tau_d"]
    fc_e2_lump = dict(feed_mode=0, psi=0.5 * R_tot_e2, tau_inj=L_tot_e2 / R_tot_e2)
    add_axi("e2_lump", fc_e2_lump)
    tw_vals = [2.0, 6.0, 10.0, 12.0, 16.0, 20.0, 22.0, 26.0, 30.0, 34.0, 36.0]
    for tw in tw_vals:
        add_axi(f"e2_Tw{int(tw)}", dict(WH_EXP2_BASE, T_w=tw))
    # Exp 2 grid & limiter audit at T_w = 22
    add_axi("e2_Tw22_N16", dict(WH_EXP2_BASE, T_w=22.0, wh_N=16))
    add_axi("e2_Tw22_N64", dict(WH_EXP2_BASE, T_w=22.0, wh_N=64))
    add_axi("e2_Tw22_64xs", dict(WH_EXP2_BASE, T_w=22.0), P_b=P64, nx=64)
    add_axi("e2_Tw22_va", dict(WH_EXP2_BASE, T_w=22.0), P_b=Pva, sp_ov=dict(NI_DEF, limiter="van_albada"))

    # Exp 3: Brennen C_b vs M_b on stiff psi_d = 0.65
    mb_vals = [0.0, 0.4, 0.8, 1.2, 1.4, 1.8, 2.2]
    for cb in [4.0, 8.0, 14.0]:
        for mb in mb_vals:
            add_axi(f"e3_Cb{int(cb)}_Mb{mb:.1f}", dict(BREN_EXP3_BASE, C_b=cb, M_b=mb))
    # Dynamic pump gain m_p ablation at C_b=4, M_b=1.4
    for mp_v in [-0.2, 0.2]:
        add_axi(f"e3_Cb4_Mb1.4_mp{mp_v:+.1f}", dict(BREN_EXP3_BASE, C_b=4.0, M_b=1.4, m_p=mp_v))
    # Exp 3 grid & limiter audit at C_b=4, M_b=2.2
    add_axi("e3_Mb2.2_N16", dict(BREN_EXP3_BASE, C_b=4.0, M_b=2.2, wh_N=16))
    add_axi("e3_Mb2.2_N64", dict(BREN_EXP3_BASE, C_b=4.0, M_b=2.2, wh_N=64))
    add_axi("e3_Mb2.2_64xs", dict(BREN_EXP3_BASE, C_b=4.0, M_b=2.2), P_b=P64, nx=64)
    add_axi("e3_Mb2.2_va", dict(BREN_EXP3_BASE, C_b=4.0, M_b=2.2), P_b=Pva, sp_ov=dict(NI_DEF, limiter="van_albada"))
    # Exp 3 nonlinear surge saturation (stiff psi_d=0.65, nl=True, cv=True)
    add_axi("e3_nl_Mb0.0", dict(BREN_EXP3_BASE, C_b=4.0, M_b=0.0), A0=0.02, nl=True, cv=True, stop_amp=None, t_end=240.0)
    add_axi("e3_nl_Mb2.2", dict(BREN_EXP3_BASE, C_b=4.0, M_b=2.2), A0=0.02, nl=True, cv=True, stop_amp=None, t_end=240.0)
    # Exp 3B: Spatial placement on stiff Brennen surge (loc = -1, 0, 10, 21, 31; Ca=12, Ra=0.15)
    for loc in [-1, 0, 10, 21, 31]:
        add_axi(f"e3_acc_loc{loc}", dict(BREN_EXP3_BASE, C_b=4.0, M_b=2.2, wh_acc1_loc=loc, Ca=12.0, La1=0.25, Ra=0.15))

    # Exp 4A: Pure waterhammer (T_w=22) dense spatial accumulator scan proving exact node trap at xi=0.796 (loc=25)
    e4a_locs = [0, 2, 4, 6, 8, 10, 12, 16, 20, 23, 25, 28, 31]
    for loc in e4a_locs:
        add_axi(f"e4a_loc{loc:02d}", dict(WH_EXP2_BASE, T_w=22.0, wh_acc1_loc=loc, Ca=12.0, La1=0.25, Ra=0.20))

    # Exp 4B: Combined Dual-Threat Engine (T_w=22, psi_d=0.06, C_b=4.0, M_b=2.0) — equal-volume Ca_tot=24 proof + Ca_suc sweep
    add_axi("e4b_bare", dict(DUAL_EXP4_BASE))
    for tag_b, upd in [
        ("e4b_suc24",        dict(wh_acc1_loc=-1, Ca=24.0, Ra=0.15)),
        ("e4b_disch24",      dict(wh_acc1_loc=0,  Ca=24.0, Ra=0.20)),
        ("e4b_anti10_24",    dict(wh_acc1_loc=10, Ca=24.0, Ra=0.25)),
        ("e4b_node25_24",    dict(wh_acc1_loc=25, Ca=24.0, Ra=0.25)),
        ("e4b_manif31_24",   dict(wh_acc1_loc=31, Ca=24.0, Ra=0.25)),
        ("e4b_dual_s12_m16", dict(wh_acc1_loc=-1, Ca=12.0, Ra=0.15, wh_acc2_loc=16, Ca2=12.0, Ra2=0.30)),
        ("e4b_dual_s12_a10", dict(wh_acc1_loc=-1, Ca=12.0, Ra=0.15, wh_acc2_loc=10, Ca2=12.0, Ra2=0.30)),
        ("e4b_dual_s12_m31", dict(wh_acc1_loc=-1, Ca=12.0, Ra=0.15, wh_acc2_loc=31, Ca2=12.0, Ra2=0.30)),
    ]:
        fc = dict(DUAL_EXP4_BASE); fc.update(upd)
        add_axi(tag_b, fc)
    for ca_s in [6.0, 12.0, 16.0, 20.0, 30.0]:
        add_axi(f"e4b_suc_Ca{int(ca_s)}", dict(DUAL_EXP4_BASE, wh_acc1_loc=-1, Ca=ca_s, Ra=0.15))

    # Exp 4D: Coupled-path Brownian dt-invariance check (dt vs 2*dt)
    rng_br = np.random.default_rng(7777)
    fdt_fine = 0.0009
    n_fine = int(round(40.0 / fdt_fine))
    dW_fine = np.sqrt(fdt_fine) * rng_br.standard_normal((n_fine, 6))
    dW_coarse = dW_fine[:2 * (n_fine // 2)].reshape(-1, 2, 6).sum(axis=1)
    fc_br = dict(DUAL_EXP4_BASE, wh_acc1_loc=-1, Ca=24.0, Ra=0.15, Ra_nl=0.25)
    add_axi("e4d_brown_fine", fc_br, A0=0.0, init_type="none", t_end=40.0, nl=True, cv=True, stop_amp=None,
            cav_spec=CAV_AXI_5PCT, fixed_dt=fdt_fine, noise_spec=dict(sigma=0.0030, seed=7777, dW_seq=dW_fine))
    add_axi("e4d_brown_coarse", fc_br, A0=0.0, init_type="none", t_end=40.0, nl=True, cv=True, stop_amp=None,
            cav_spec=CAV_AXI_5PCT, fixed_dt=2.0 * fdt_fine, noise_spec=dict(sigma=0.0030, seed=7777, dW_seq=dW_coarse))

    # Exp 4D: Axisymmetric matched fixed-dt CRN n=8 seeds (t=240, fixed_dt=0.0020, 0 CFL hits, sigma=0.0030)
    axi_stoch_seeds = [11, 22, 33, 44, 55, 66, 77, 88]
    axi_stoch_cfgs = {
        "bare":    dict(DUAL_EXP4_BASE),
        "manif24": dict(DUAL_EXP4_BASE, wh_acc1_loc=31, Ca=24.0, Ra=0.25, Ra_nl=0.25),
        "dual24":  dict(DUAL_EXP4_BASE, wh_acc1_loc=-1, Ca=12.0, Ra=0.15, Ra_nl=0.25, wh_acc2_loc=16, Ca2=12.0, Ra2=0.30, Ra2_nl=0.25),
        "suc24":   dict(DUAL_EXP4_BASE, wh_acc1_loc=-1, Ca=24.0, Ra=0.15, Ra_nl=0.25),
    }
    FDT_AXI = 0.0020
    FDT_3D = 0.00072
    for cname, fc_s in axi_stoch_cfgs.items():
        for sd in axi_stoch_seeds:
            add_axi(
                f"e4d_axi_{cname}_s{sd}", fc_s, A0=0.0, init_type="none", t_end=240.0, nl=True, cv=True,
                stop_amp=None, cav_spec=CAV_AXI_5PCT, fixed_dt=FDT_AXI, noise_spec=dict(sigma=0.0030, seed=sd),
            )

    axi_raw = _collect_jobs(axi_jobs, max_workers=12, label="AXI")

    # 3. Full 3D Confirmation Campaign (6 full 48x14x40 anchors + 20 full 3D 48x14x25 shocks/stochastic; scheduled longest-first!)
    print("\n--- Running Full 3D Campaigns (Exp 2, 3, 4A, 4C, 4D) ---", flush=True)
    jobs_3d = []

    def add_3d(name, fc, nth=40, t_end=115.0, A0=2e-4, nl=False, cv=False, init_type="bulk_k0", stop_amp=0.04, n_baf=5, cav_spec=CAV_5PCT_RET, noise_spec=None, fixed_dt=None):
        cfg = dict(
            nx=48, nr=14, nth=nth, mode="bell_smooth", x_stretch=1.5, Re=RE_DEF, outer_wall_noslip=True,
            sp_override=None, init_type=init_type, A0=A0, t_end=t_end, dt_samp=0.25, cfl=0.24,
            fixed_dt=fixed_dt, n_baffles=n_baf, baffle_noslip=True, cav_spec=cav_spec,
            feed_cfg=fc, feed_nl=nl, feed_check_valve=cv, noise_spec=noise_spec, stop_linear_amp=stop_amp,
        )
        jobs_3d.append((name, cfg, P48, {"dim": f"3d_{nth}"}))

    # 6 Full 48x14x40 linear anchors submitted FIRST so they run concurrently with 48x14x25 waves
    add_3d("3d_e2_lump",   fc_e2_lump, nth=40, t_end=115.0, A0=2e-4, nl=False, cv=False, stop_amp=0.04)
    add_3d("3d_e2_Tw22",   dict(WH_EXP2_BASE, T_w=22.0), nth=40, t_end=115.0, A0=2e-4, nl=False, cv=False, stop_amp=0.04)
    add_3d("3d_e3_Mb0.0",  dict(BREN_EXP3_BASE, C_b=4.0, M_b=0.0), nth=40, t_end=100.0, A0=2e-4, nl=False, cv=False, stop_amp=0.04)
    add_3d("3d_e3_Mb2.2",  dict(BREN_EXP3_BASE, C_b=4.0, M_b=2.2), nth=40, t_end=100.0, A0=2e-4, nl=False, cv=False, stop_amp=0.04)
    add_3d("3d_e4a_loc10", dict(WH_EXP2_BASE, T_w=22.0, wh_acc1_loc=10, Ca=12.0, La1=0.25, Ra=0.20), nth=40, t_end=115.0, A0=2e-4, nl=False, cv=False, stop_amp=0.04)
    add_3d("3d_e4a_loc25", dict(WH_EXP2_BASE, T_w=22.0, wh_acc1_loc=25, Ca=12.0, La1=0.25, Ra=0.20), nth=40, t_end=115.0, A0=2e-4, nl=False, cv=False, stop_amp=0.04)

    # Full 3D 48x14x25 (exact 5 cells per 5-baffle sector) long-horizon nonlinear & 3rd-harmonic runs
    add_3d("3d_e2_Tw30",     dict(WH_EXP2_BASE, T_w=30.0), nth=25, t_end=150.0, A0=2e-4, nl=False, cv=False, stop_amp=0.04)
    add_3d("3d_e3_nl_Mb2.2", dict(BREN_EXP3_BASE, C_b=4.0, M_b=2.2), nth=25, t_end=180.0, A0=0.02, nl=True, cv=True, stop_amp=None)

    # Exp 4C 3D nonlinear A0=14% shock quench + 1T subsystem isolation (6 runs, t=180)
    add_3d("3d_e4c_bare",     dict(DUAL_EXP4_BASE), nth=25, t_end=180.0, A0=0.14, nl=True, cv=True, stop_amp=None)
    add_3d("3d_e4c_disch24",  dict(DUAL_EXP4_BASE, wh_acc1_loc=0,  Ca=24.0, Ra=0.20, Ra_nl=0.25), nth=25, t_end=180.0, A0=0.14, nl=True, cv=True, stop_amp=None)
    add_3d("3d_e4c_manif24",  dict(DUAL_EXP4_BASE, wh_acc1_loc=31, Ca=24.0, Ra=0.25, Ra_nl=0.25), nth=25, t_end=180.0, A0=0.14, nl=True, cv=True, stop_amp=None)
    add_3d("3d_e4c_dual24",   dict(DUAL_EXP4_BASE, wh_acc1_loc=-1, Ca=12.0, Ra=0.15, Ra_nl=0.25, wh_acc2_loc=16, Ca2=12.0, Ra2=0.30, Ra2_nl=0.25), nth=25, t_end=180.0, A0=0.14, nl=True, cv=True, stop_amp=None)
    add_3d("3d_e4c_suc24",    dict(DUAL_EXP4_BASE, wh_acc1_loc=-1, Ca=24.0, Ra=0.15, Ra_nl=0.25), nth=25, t_end=180.0, A0=0.14, nl=True, cv=True, stop_amp=None)
    add_3d("3d_e4c_suc24_1T", dict(DUAL_EXP4_BASE, wh_acc1_loc=-1, Ca=24.0, Ra=0.15, Ra_nl=0.25), nth=25, t_end=140.0, A0=0.14, nl=True, cv=True, init_type="spin_1T", stop_amp=None)

    # Exp 4D Full 3D 48x14x25 matched fixed-dt CRN n=4 seeds (t=150, fixed_dt=0.00072, 0 CFL hits, sigma=0.0030) -> 12 runs
    seeds_3d = [11, 22, 33, 44]
    for cname in ("bare", "manif24", "suc24"):
        for sd in seeds_3d:
            add_3d(
                f"3d_e4d_{cname}_s{sd}", axi_stoch_cfgs[cname], nth=25, t_end=150.0, A0=0.0, nl=True, cv=True,
                init_type="none", stop_amp=None, fixed_dt=FDT_3D, noise_spec=dict(sigma=0.0030, seed=sd),
            )

    raw_3d = _collect_jobs(jobs_3d, max_workers=12, label="3D")

    # 4. Extract all derived metrics freshly from raw traces
    def fit_raw_k0(raw: dict) -> dict:
        y = (raw["p_mean"] - raw["p_base_mean"]) / P_BAR
        f = fit_with_win_spread(raw["ts"], y)
        if np.max(np.abs(raw["p1"])) > 1e-12:
            fp1 = fit_mp_multi(raw["ts"], raw["p1"])
            f["p1_alpha"] = fp1["alpha"]
            f["p1_omega"] = fp1["omega"]
            f["p1_r2"] = fp1["r2"]
        else:
            f["p1_alpha"] = 0.0; f["p1_omega"] = 0.0; f["p1_r2"] = 0.0
        f["t_final"] = float(raw["t_final"])
        return f

    # Exp 2 metrics
    exp2 = {
        "lumped": fit_raw_k0(axi_raw["e2_lump"]),
        "tw_sweep": {str(int(tw)): fit_raw_k0(axi_raw[f"e2_Tw{int(tw)}"]) for tw in tw_vals},
        "grid_audit": {
            "N16": fit_raw_k0(axi_raw["e2_Tw22_N16"]),
            "N32": fit_raw_k0(axi_raw["e2_Tw22"]),
            "N64": fit_raw_k0(axi_raw["e2_Tw22_N64"]),
            "64xs": fit_raw_k0(axi_raw["e2_Tw22_64xs"]),
            "van_albada": fit_raw_k0(axi_raw["e2_Tw22_va"]),
        },
        "full_3d": {
            "lumped": fit_raw_k0(raw_3d["3d_e2_lump"]),
            "Tw22": fit_raw_k0(raw_3d["3d_e2_Tw22"]),
            "Tw30": fit_raw_k0(raw_3d["3d_e2_Tw30"]),
        },
    }

    # Exp 3 metrics
    exp3 = {
        "cb_mb_map": {
            f"Cb{int(cb)}": {
                f"Mb{mb:.1f}": fit_raw_k0(axi_raw[f"e3_Cb{int(cb)}_Mb{mb:.1f}"])
                for mb in mb_vals
            }
            for cb in [4.0, 8.0, 14.0]
        },
        "mp_ablation": {
            "mp_-0.2": fit_raw_k0(axi_raw["e3_Cb4_Mb1.4_mp-0.2"]),
            "mp_0.0":  fit_raw_k0(axi_raw["e3_Cb4_Mb1.4"]),
            "mp_+0.2": fit_raw_k0(axi_raw["e3_Cb4_Mb1.4_mp+0.2"]),
        },
        "grid_audit": {
            "N16": fit_raw_k0(axi_raw["e3_Mb2.2_N16"]),
            "N32": fit_raw_k0(axi_raw["e3_Cb4_Mb2.2"]),
            "N64": fit_raw_k0(axi_raw["e3_Mb2.2_N64"]),
            "64xs": fit_raw_k0(axi_raw["e3_Mb2.2_64xs"]),
            "van_albada": fit_raw_k0(axi_raw["e3_Mb2.2_va"]),
        },
        "nl_axi": {
            "Mb0.0": summarize_raw_wh(axi_raw["e3_nl_Mb0.0"]),
            "Mb2.2": summarize_raw_wh(axi_raw["e3_nl_Mb2.2"]),
        },
        "stiff_placement_axi": {
            f"loc_{loc}": fit_raw_k0(axi_raw[f"e3_acc_loc{loc}"]) for loc in [-1, 0, 10, 21, 31]
        },
        "full_3d": {
            "Mb0.0": fit_raw_k0(raw_3d["3d_e3_Mb0.0"]),
            "Mb2.2": fit_raw_k0(raw_3d["3d_e3_Mb2.2"]),
            "nl_Mb2.2": summarize_raw_wh(raw_3d["3d_e3_nl_Mb2.2"]),
        },
    }
    # Compute analytical isolated vs coupled M_b,crit & omega_cav
    bren_theory = {}
    for cb in [4.0, 8.0, 14.0]:
        w_isol = float(1.0 / np.sqrt(BREN_EXP3_BASE["L_s"] * cb))
        mb_isol = float(BREN_EXP3_BASE["R_s"] * cb)
        # Linear interpolation of coupled M_b,crit from p1_alpha (or chamber alpha)
        al_list = [exp3["cb_mb_map"][f"Cb{int(cb)}"][f"Mb{mb:.1f}"]["p1_alpha"] for mb in mb_vals]
        mb_crit = None
        for i in range(len(mb_vals) - 1):
            if al_list[i] <= 0.0 < al_list[i + 1]:
                mb_crit = float(mb_vals[i] + (-al_list[i]) / (al_list[i + 1] - al_list[i]) * (mb_vals[i + 1] - mb_vals[i]))
                break
        bren_theory[f"Cb{int(cb)}"] = {"w_isol": w_isol, "Mb_isol": mb_isol, "Mb_crit_coupled": mb_crit}
    exp3["theory_vs_coupled"] = bren_theory

    # Exp 4 metrics
    w_wh22 = float(exp2["tw_sweep"]["22"]["omega"])
    xi_node_pred = float(np.pi / (w_wh22 * 22.0))
    xi_anti_pred = float(0.5 * np.pi / (w_wh22 * 22.0))
    exp4a = {
        "bare": exp2["tw_sweep"]["22"],
        "xi_node_pred": xi_node_pred,
        "xi_anti_pred": xi_anti_pred,
        "loc_scan": {
            f"loc_{loc:02d}": dict(xi=(loc + 0.5) / 32.0, **fit_raw_k0(axi_raw[f"e4a_loc{loc:02d}"]))
            for loc in e4a_locs
        },
        "full_3d": {
            "loc_10": fit_raw_k0(raw_3d["3d_e4a_loc10"]),
            "loc_25": fit_raw_k0(raw_3d["3d_e4a_loc25"]),
        },
    }
    exp4b = {
        "bare": fit_raw_k0(axi_raw["e4b_bare"]),
        "eq24": {
            k: fit_raw_k0(axi_raw[f"e4b_{k}"])
            for k in ["suc24", "disch24", "anti10_24", "node25_24", "manif31_24", "dual_s12_m16", "dual_s12_a10", "dual_s12_m31"]
        },
        "ca_suc_sweep": {
            str(int(ca_s)): fit_raw_k0(axi_raw["e4b_suc24"] if int(ca_s) == 24 else axi_raw[f"e4b_suc_Ca{int(ca_s)}"])
            for ca_s in [6.0, 12.0, 16.0, 20.0, 24.0, 30.0]
        },
    }
    exp4c = {
        k: summarize_raw_wh(raw_3d[f"3d_e4c_{k}"], t_late_override=120.0 if k != "suc24_1T" else 100.0)
        for k in ["bare", "disch24", "manif24", "dual24", "suc24", "suc24_1T"]
    }

    # Brownian dt-invariance
    rf = axi_raw["e4d_brown_fine"]
    rc = axi_raw["e4d_brown_coarse"]
    n_min = min(len(rf["p_mean"]), len(rc["p_mean"]))
    brown_diff = float(np.max(np.abs(rf["p_mean"][:n_min] - rc["p_mean"][:n_min])) / P_BAR)

    def summarize_ensemble(prefix: str, src: dict, cfgs: list[str], seeds: list[int], t_late: float) -> dict:
        ens = {}
        for cn in cfgs:
            per_seed = []
            for sd in seeds:
                raw = src[f"{prefix}_{cn}_s{sd}"]
                s_m = summarize_raw_wh(raw, t_late_override=t_late)
                s_m["seed"] = sd
                s_m["trend"] = bartlett_neff_trend(raw["ts"], raw["p_rms"], t0=60.0)
                per_seed.append(s_m)
            vals = np.array([d["p_rms_late"] for d in per_seed])
            p1s = np.array([d["p1_rms_late_pct"] for d in per_seed])
            ens[cn] = {
                "mean_rms": float(np.mean(vals)),
                "std_rms": float(np.std(vals, ddof=1)),
                "mean_p1_rms": float(np.mean(p1s)),
                "std_p1_rms": float(np.std(p1s, ddof=1)),
                "max_cfl_hits": int(max(d["cfl_hits"] for d in per_seed)),
                "n_steps_set": sorted(set(int(d["n_steps"]) for d in per_seed)),
                "per_seed": per_seed,
            }
        # Paired comparisons vs suc24
        pairs = {}
        v_suc = np.array([d["p_rms_late"] for d in ens["suc24"]["per_seed"]])
        for other in cfgs:
            if other == "suc24":
                continue
            v_oth = np.array([d["p_rms_late"] for d in ens[other]["per_seed"]])
            t_st, p_t = ttest_rel(v_oth, v_suc)
            w_st, p_w = wilcoxon(v_oth, v_suc)
            pairs[f"{other}_vs_suc24"] = {
                "ratio": float(np.mean(v_oth) / max(np.mean(v_suc), 1e-12)),
                "suc_wins": int(np.sum(v_suc < v_oth)),
                "n": int(len(seeds)),
                "paired_t_p": float(p_t),
                "wilcoxon_p": float(p_w),
            }
        ens["paired"] = pairs
        return ens

    exp4d = {
        "fixed_dt_axi": FDT_AXI,
        "fixed_dt_3d": FDT_3D,
        "grid_3d_stoch": "48x14x25",
        "sigma": 0.0030,
        "brownian_max_rel_diff": brown_diff,
        "axi_n8": summarize_ensemble("e4d_axi", axi_raw, ["bare", "manif24", "dual24", "suc24"], axi_stoch_seeds, t_late=120.0),
        "full_3d_n4": summarize_ensemble("3d_e4d", raw_3d, ["bare", "manif24", "suc24"], seeds_3d, t_late=80.0),
    }

    metrics = {
        "entry": "027",
        "kernel_sha": ksha,
        "physics_cache_sha": psha,
        "bases": {k: {"rhs_max": float(v["rhs_max"]), "x_f": float(v["x_f"]), "Z_ch": float(v["Z_ch"])} for k, v in bases.items()},
        "exp1": exp1,
        "exp2": exp2,
        "exp3": exp3,
        "exp4a": exp4a,
        "exp4b": exp4b,
        "exp4c": exp4c,
        "exp4d": exp4d,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mpath = OUT_DIR / "exp027_metrics.json"
    with open(mpath, "w") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
    jsha = hashlib.sha256(mpath.read_bytes()).hexdigest()
    print(f"\nSaved {mpath} (SHA-256: {jsha}) in {time.time() - t_start:.1f}s", flush=True)

    # 5. Generate 3 publication-grade figures
    _make_figures(metrics, axi_raw, raw_3d)
    print("All 3 figures written cleanly.", flush=True)


def _make_figures(m: dict, axi_raw: dict, raw_3d: dict):
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.28})

    # --- Figure 1: Exp 1 & Exp 2 (Verification + Lumped-Line Breakdown & Multi-Harmonic Waterhammer) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))

    # (a) O(1/N^2) discrete-to-continuous TF convergence + Brennen passivity inset
    ax = axes[0]
    for k, col, mk in [("w_0.15", "#1d4ed8", "o"), ("w_0.42", "#0f766e", "s"), ("w_0.78", "#dc2626", "^")]:
        d = m["exp1"]["grid_conv_tf"][k]
        ax.loglog(d["N"], d["rel_err"], f"-{mk}", color=col, lw=1.8, ms=6, label=rf"$\omega={k[2:]}$ ($p={d['order'][-1]:.2f}$)")
    N_ref = np.array([16.0, 128.0])
    ax.loglog(N_ref, 0.35 * (N_ref / 16.0) ** (-2), "--", color="0.35", lw=1.2, label=r"$O(1/N^2)$ ref")
    ax.set_xlabel("Pipe cells $N$")
    ax.set_ylabel(r"Rel. admittance error $|Y_N - Y_{\mathrm{cont}}|/|Y_{\mathrm{cont}}|$")
    ax.set_title("(a) Discrete-to-Continuous Waterhammer TF")
    ax.legend(fontsize=8, loc="lower left")

    # (b) Lumped-line breakdown & multi-harmonic organ-pipe lobing
    ax = axes[1]
    tw_x = [0.0] + [float(k) for k in m["exp2"]["tw_sweep"].keys()]
    al_dom = [m["exp2"]["lumped"]["alpha"]] + [m["exp2"]["tw_sweep"][k]["alpha"] for k in m["exp2"]["tw_sweep"].keys()]
    w_dom = [m["exp2"]["lumped"]["omega"]] + [m["exp2"]["tw_sweep"][k]["omega"] for k in m["exp2"]["tw_sweep"].keys()]
    ax.axhline(0.0, color="k", lw=1.0, ls="--")
    ax.plot(tw_x, al_dom, "-o", color="#b91c1c", lw=2.0, ms=5.5, label="Dominant axi mode ($N=32$)")
    # Plot 3D stars
    ax.scatter([0.0, 22.0, 30.0],
               [m["exp2"]["full_3d"]["lumped"]["alpha"], m["exp2"]["full_3d"]["Tw22"]["alpha"], m["exp2"]["full_3d"]["Tw30"]["alpha"]],
               marker="*", s=160, color="#1d4ed8", zorder=6, label=r"Full 3D $48\times 14\times 40$")
    ax.annotate("Lumped SAFE\n($T_w=0$)", xy=(0.4, m["exp2"]["lumped"]["alpha"]), xytext=(8.0, -0.0112),
                fontsize=7.8, arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.annotate("2nd harm.\n($\\omega=0.179$)", xy=(22.0, m["exp2"]["tw_sweep"]["22"]["alpha"]), xytext=(10.5, 0.0086),
                fontsize=7.8, arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.annotate("3rd harm.\n($\\omega=0.225$)", xy=(30.0, m["exp2"]["tw_sweep"]["30"]["alpha"]), xytext=(25.0, 0.0086),
                fontsize=7.8, arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.set_xlabel(r"Waterhammer wave transit time $T_w = L_p / a_{\mathrm{liq}}$")
    ax.set_ylabel(r"Dominant growth rate $\alpha$")
    ax.set_ylim(-0.0135, 0.0115)
    ax.set_title(r"(b) Lumped Breakdown ($\psi_d=0.06, L_p=6$)")
    ax.legend(fontsize=8, loc="lower right")

    # (c) Grid & limiter invariance at T_w=22 + Brennen passivity Re Y_suc(i*w)
    ax = axes[2]
    fp_p = dict(BREN_EXP3_BASE, Ca=0.0, Ca2=0.0)
    ws_p = np.linspace(0.05, 0.65, 240)
    re_bare = [brennen_suction_admittance(1j * w, fp_p).real for w in ws_p]
    fp_suc = dict(fp_p, wh_acc1_loc=-1, Ca=12.0, La1=0.25, Ra=0.15)
    re_suc = [brennen_suction_admittance(1j * w, fp_suc).real for w in ws_p]
    ax.axhline(0.0, color="k", lw=1.0, ls="--")
    ax.plot(ws_p, re_bare, "-", color="#dc2626", lw=2.0, label=r"Bare pump ($M_b=2.2$)")
    ax.plot(ws_p, re_suc, "-", color="#0f766e", lw=2.0, label=r"+ Suction acc. ($C_a=12$)")
    wp = m["exp1"]["brennen_omega_pass"]
    ax.axvline(wp, color="#dc2626", ls=":", lw=1.2, label=rf"$\omega_{{\mathrm{{pass}}}}={wp:.3f}$")
    ax.fill_between(ws_p, re_bare, 0, where=np.array(re_bare) < 0, color="#dc2626", alpha=0.12)
    ax.set_xlabel(r"Frequency $\omega$")
    ax.set_ylabel(r"Suction conductance $\mathrm{Re}\,Y_{\mathrm{suc}}(i\omega)$")
    ax.set_ylim(-2.2, 5.5)
    ax.set_title("(c) Brennen Non-Passivity & Suction Restoration")
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp027_waterhammer_verification.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: Exp 3 (Brennen Cavitation Compliance C_b vs Non-Passive Mass-Flow Gain M_b) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))

    # (a) M_b sweep across C_b=4,8,14 on strictly chug-stable stiff psi_d=0.65
    ax = axes[0]
    mbs = [0.0, 0.4, 0.8, 1.2, 1.4, 1.8, 2.2]
    ax.axhline(0.0, color="k", lw=1.0, ls="--")
    for cb, col, mk in [(4, "#dc2626", "o"), (8, "#1d4ed8", "s"), (14, "#0f766e", "^")]:
        als = [m["exp3"]["cb_mb_map"][f"Cb{cb}"][f"Mb{mb:.1f}"]["p1_alpha"] for mb in mbs]
        ax.plot(mbs, als, f"-{mk}", color=col, lw=1.9, ms=5.5, label=rf"$C_b={cb}$ ($\omega\approx{m['exp3']['cb_mb_map'][f'Cb{cb}']['Mb2.2']['p1_omega']:.2f}$)")
    ax.scatter([0.0, 2.2],
               [m["exp3"]["full_3d"]["Mb0.0"]["p1_alpha"], m["exp3"]["full_3d"]["Mb2.2"]["p1_alpha"]],
               marker="*", s=160, color="k", zorder=6, label="Full 3D ($C_b=4$)")
    ax.set_xlabel(r"Brennen mass-flow gain factor $M_b$")
    ax.set_ylabel(r"Pump-suction cavitation growth rate $\alpha_{p_1}$")
    ax.set_title(r"(a) Stiff-Injector ($\psi_d=0.65$) Cavitation Surge")
    ax.legend(fontsize=8, loc="upper left")

    # (b) Spatial accumulator placement on stiff Brennen surge (suction vs discharge amplification!)
    ax = axes[1]
    locs_lbl = ["Bare", "Suction\n($-1$)", "Pump Disch.\n($\\xi=0.02$)", "Mid-Pipe\n($\\xi=0.33$)", "Pipe 2/3\n($\\xi=0.67$)", "Manifold\n($\\xi=0.98$)"]
    vals_p1 = [
        m["exp3"]["cb_mb_map"]["Cb4"]["Mb2.2"]["p1_alpha"],
        m["exp3"]["stiff_placement_axi"]["loc_-1"]["p1_alpha"],
        m["exp3"]["stiff_placement_axi"]["loc_0"]["p1_alpha"],
        m["exp3"]["stiff_placement_axi"]["loc_10"]["p1_alpha"],
        m["exp3"]["stiff_placement_axi"]["loc_21"]["p1_alpha"],
        m["exp3"]["stiff_placement_axi"]["loc_31"]["p1_alpha"],
    ]
    cols_b = ["#6b7280", "#0f766e", "#b91c1c", "#d97706", "#dc2626", "#f59e0b"]
    xs = np.arange(len(locs_lbl))
    bars = ax.bar(xs, vals_p1, color=cols_b, alpha=0.88, edgecolor="k", lw=0.7)
    ax.axhline(0.0, color="k", lw=1.0)
    for b_i, v in zip(bars, vals_p1):
        ax.text(b_i.get_x() + b_i.get_width() / 2.0, v + (0.0022 if v >= 0 else -0.0045),
                f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(locs_lbl, fontsize=7.6)
    ax.set_ylabel(r"Suction mode growth rate $\alpha_{p_1}$")
    ax.set_ylim(-0.032, 0.056)
    ax.set_title(r"(b) Suction Quench vs. Pump-Discharge $1.7\times$ Boost")

    # (c) Full 3D & axi nonlinear stiff-injector cavitation surge traces
    ax = axes[2]
    r0 = axi_raw["e3_nl_Mb0.0"]
    r2 = axi_raw["e3_nl_Mb2.2"]
    r3 = raw_3d["3d_e3_nl_Mb2.2"]
    ax.plot(r0["ts"], r0["p_rms"], "--", color="#0f766e", lw=1.6, label=r"Axi $M_b=0$ $p_{\mathrm{ch}}$ (passive)")
    ax.plot(r2["ts"], r2["p_rms"], "-", color="#1d4ed8", lw=1.6, label=r"Axi $M_b=2.2$ $p_{\mathrm{ch}}$")
    ax.plot(r3["ts"], r3["p_rms"], "-", color="#dc2626", lw=1.8, label=r"3D $M_b=2.2$ $p_{\mathrm{ch}}$")
    ax.plot(r3["ts"], np.abs(r3["p1"]) * 100.0, ":", color="#7c3aed", lw=1.4, label=r"3D $M_b=2.2$ $|p_1|$ suction")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"Pressure amplitude (\% of $\bar{p}$)")
    ax.set_title(r"(c) Nonlinear Cavitation Surge ($\psi_d=0.65$)")
    ax.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp027_brennen_cavitation_surge.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: Exp 4 (2x2: Node Trap, Equal-Volume Dual-Threat, 3D A0=14% Shocks, CRN Stochastic) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))

    # (a) Pure waterhammer T_w=22 spatial node blind-spot trap
    ax = axes[0, 0]
    scan = m["exp4a"]["loc_scan"]
    xis = [scan[k]["xi"] for k in scan]
    als = [scan[k]["alpha"] for k in scan]
    ax.axhline(0.0, color="k", lw=1.0, ls="--")
    ax.axhline(m["exp4a"]["bare"]["alpha"], color="#6b7280", lw=1.2, ls=":", label=rf"Bare ($+0.0055$)")
    ax.plot(xis, als, "-o", color="#1d4ed8", lw=2.0, ms=5.5, label=r"Axi $C_a=12$ placement $\alpha(\xi_a)$")
    ax.scatter([(10 + 0.5) / 32.0, (25 + 0.5) / 32.0],
               [m["exp4a"]["full_3d"]["loc_10"]["alpha"], m["exp4a"]["full_3d"]["loc_25"]["alpha"]],
               marker="*", s=160, color="#dc2626", zorder=6, label=r"Full 3D ($\xi=0.33, 0.80$)")
    ax.axvline(m["exp4a"]["xi_node_pred"], color="#dc2626", ls="--", lw=1.2, label=rf"Node $\xi_{{\mathrm{{node}}}}={m['exp4a']['xi_node_pred']:.3f}$")
    ax.axvline(m["exp4a"]["xi_anti_pred"], color="#0f766e", ls="--", lw=1.2, label=rf"Antinode $\xi_{{\mathrm{{anti}}}}={m['exp4a']['xi_anti_pred']:.3f}$")
    ax.set_xlabel(r"Accumulator fractional pipe location $\xi_a = x_a / L_p$")
    ax.set_ylabel(r"2nd-harmonic growth rate $\alpha$")
    ax.set_title(r"(a) Waterhammer Interior Node Blind-Spot Trap ($T_w=22$)")
    ax.legend(fontsize=7.5, loc="lower right")

    # (b) Combined Dual-Threat equal-volume Ca_tot=24 shootout
    ax = axes[0, 1]
    keys_4b = [
        ("Bare", m["exp4b"]["bare"]["alpha"], m["exp4b"]["bare"]["p1_alpha"]),
        ("Disch.\n(24)", m["exp4b"]["eq24"]["disch24"]["alpha"], m["exp4b"]["eq24"]["disch24"]["p1_alpha"]),
        ("Anti10\n(24)", m["exp4b"]["eq24"]["anti10_24"]["alpha"], m["exp4b"]["eq24"]["anti10_24"]["p1_alpha"]),
        ("Manif.\n(24)", m["exp4b"]["eq24"]["manif31_24"]["alpha"], m["exp4b"]["eq24"]["manif31_24"]["p1_alpha"]),
        ("Dual\n12+12", m["exp4b"]["eq24"]["dual_s12_m16"]["alpha"], m["exp4b"]["eq24"]["dual_s12_m16"]["p1_alpha"]),
        ("Suction\n(24)", m["exp4b"]["eq24"]["suc24"]["alpha"], m["exp4b"]["eq24"]["suc24"]["p1_alpha"]),
    ]
    xs = np.arange(len(keys_4b))
    w_b = 0.36
    b1 = ax.bar(xs - w_b / 2, [k[1] for k in keys_4b], width=w_b, color="#1d4ed8", alpha=0.88, edgecolor="k", lw=0.6, label=r"Chamber $\alpha_{k=0}$")
    b2 = ax.bar(xs + w_b / 2, [k[2] for k in keys_4b], width=w_b, color="#dc2626", alpha=0.78, edgecolor="k", lw=0.6, label=r"Suction $\alpha_{p_1}$")
    ax.axhline(0.0, color="k", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([k[0] for k in keys_4b], fontsize=8.2)
    ax.set_ylabel(r"Dominant growth rate $\alpha$")
    ax.set_title(r"(b) Dual-Threat Equal-Volume ($C_{a,\mathrm{tot}}=24$) Proof")
    ax.legend(fontsize=8, loc="upper right")

    # (c) Full 3D A0=14% nonlinear shock quench
    ax = axes[1, 0]
    for key, lbl, col, ls in [
        ("bare", "Bare (erupts)", "#6b7280", "-"),
        ("disch24", "Pump Disch. $C_a=24$ (fails)", "#dc2626", "--"),
        ("manif24", "Manifold $C_a=24$ (fails)", "#d97706", "-."),
        ("dual24", "Dual Suc(12)+Mid(12)", "#7c3aed", "-"),
        ("suc24", "Suction $C_a=24$ (quench)", "#0f766e", "-"),
        ("suc24_1T", "Suction $C_a=24$ ($1T$ shock)", "#1d4ed8", ":"),
    ]:
        r = raw_3d[f"3d_e4c_{key}"]
        ax.semilogy(r["ts"], np.maximum(r["p_rms"], 1e-3), ls=ls, color=col, lw=1.8, label=lbl)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel(r"3D Chamber $p_{\mathrm{rms}}$ (\% of $\bar{p}$)")
    ax.set_ylim(3e-3, 120.0)
    ax.set_title(r"(c) Full 3D $48\times 14\times 25$ $A_0=14\%$ Nonlinear Shocks")
    ax.legend(fontsize=7.7, loc="lower left")

    # (d) Matched fixed-dt CRN stochastic shootout (axi n=8 + full 3D n=4)
    ax = axes[1, 1]
    ens_a = m["exp4d"]["axi_n8"]
    ens_3 = m["exp4d"]["full_3d_n4"]
    labels_d = ["Axi Bare\n($n=8$)", "Axi Manif.\n($n=8$)", "Axi Dual\n($n=8$)", "Axi Suction\n($n=8$)",
                "3D Bare\n($n=4$)", "3D Manif.\n($n=4$)", "3D Suction\n($n=4$)"]
    means_d = [ens_a["bare"]["mean_rms"], ens_a["manif24"]["mean_rms"], ens_a["dual24"]["mean_rms"], ens_a["suc24"]["mean_rms"],
               ens_3["bare"]["mean_rms"], ens_3["manif24"]["mean_rms"], ens_3["suc24"]["mean_rms"]]
    stds_d = [ens_a["bare"]["std_rms"], ens_a["manif24"]["std_rms"], ens_a["dual24"]["std_rms"], ens_a["suc24"]["std_rms"],
              ens_3["bare"]["std_rms"], ens_3["manif24"]["std_rms"], ens_3["suc24"]["std_rms"]]
    cols_d = ["#6b7280", "#d97706", "#7c3aed", "#0f766e", "#4b5563", "#b45309", "#047857"]
    xs = np.arange(len(labels_d))
    bars = ax.bar(xs, means_d, yerr=stds_d, capsize=4, color=cols_d, alpha=0.88, edgecolor="k", lw=0.7)
    ax.axvline(3.5, color="0.4", ls="--", lw=1.0)
    for b_i, mu_v, sd_v in zip(bars, means_d, stds_d):
        ax.text(b_i.get_x() + b_i.get_width() / 2.0, mu_v + sd_v + 0.6, f"{mu_v:.1f}%",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels_d, fontsize=7.7)
    ax.set_ylabel(r"Late-window chamber $p_{\mathrm{rms}}$ (\% of $\bar{p}$)")
    ax.set_ylim(0, max(mu + sd for mu, sd in zip(means_d, stds_d)) * 1.18)
    ax.set_title(r"(d) Matched Fixed-$\Delta t$ CRN Stochastic Ensembles")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_exp027_spatial_placement_3d_stoch.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
