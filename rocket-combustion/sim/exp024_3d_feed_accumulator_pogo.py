"""Entry 024: Passive & Active Feed-Line Accumulator (Pogo Suppressor) for Thermal-Preheating
k=0 Chugging & Stochastic Resonance in the 11-Equation 3D Non-Isothermal Spray Combustor.

Extends Entry 022's audited 11-equation 3D cylindrical compressible Navier-Stokes +
non-isothermal two-phase Euler-Euler spray solver (c_pogo_3d_kernel.c) with a coupled
6-state hydraulic/servo-valve feed network:
    feed_state = {m_u, m_inj, dp_a, u_act, v_act, p_filt}
supporting four nested modes at ZERO extra DC pump-head penalty:
  - feed_mode = 0: Entry 022 exact single-lump Crocco-Cheng feed (0.00e+00 parity).
  - feed_mode = 1: Two-branch feed line (psi_u + psi_d = psi, inertances tau_u, tau_d)
                   + passive RC gas-spring accumulator (C_a, R_a, optional R_a_nl).
  - feed_mode = 2: Single-lump feed + causal 2nd-order electro-hydraulic servo-valve
                   (w_v, zeta_v) with band-limited proportional-lead controller
                   (K_p, K_d, tau_df) and symmetric stroke saturation |u_cmd| <= u_max.
  - feed_mode = 3: Hybrid two-branch passive accumulator + active servo-valve.

Core scientific targets:
  - Exp 1: Bit-exact Entry 022 & rigid-tee C_a=0 parity, 10-config independent pure-NumPy
           11-eq + 6-ODE full RHS parity (<=1e-14), exact passive Lyapunov energy law,
           O(dt^2) RK2 convergence, and harmonic forced transfer-function verification.
  - Exp 2: Passive accumulator anti-resonance stability window in deep-throttle long
           downcomers (total psi=0.14, tau_u=18), interior two-branch coalescence optimum
           in orifice resistance R_a (hydraulic analogue of the Helmholtz EP), over-compliant
           short-circuiting cliff, and the Exact Passive Impedance Magnitude Ceiling on
           short-coupled injector manifolds (tau_u=1.0, psi=0.25).
  - Exp 3: Active 2nd-order servo-valve stabilization of Entry 022's exact short-coupled
           psi=0.25 combustor at zero DC pump-head penalty, the Actuator-Lag Phase-Flip
           Cliff (w_v <= w_v,crit flips damping to amplification), causal derivative-lead
           rescue, nonlinear stroke-saturation cliff (u_max), multi-mode (k=0, 1T, 1R) &
           slow-heatup (tau_T=1.50) quench, and grid/limiter invariance (64xs, van_albada).
  - Exp 4: Coupled-path Brownian dt-invariance (passive + active) and 3-seed t=200 full 3D
           stationary stochastic ensembles (sigma=0.0040, beta_T=10) comparing uncontrolled
           vs. zero-head-penalty active servo-valve (psi=0.25) and deep-throttle passive
           accumulator (psi=0.14) with mean-removed k0_ac and actuator-stroke statistics.
"""

from __future__ import annotations

import hashlib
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
from scipy.optimize import least_squares
from scipy.special import jv, jvp

SIM_DIR = Path(__file__).resolve().parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import exp019_3d_spray_arrhenius_bell as e19
import exp021_3d_polydisperse_breakup as e21
import exp022_3d_nonisothermal_spray as e22
from c_noniso_3d_wrapper import NonIsoCKernel
from c_pogo_3d_wrapper import (
    NFEED,
    PogoCKernel,
    get_kernel_sha,
    pogo_effective_psi,
    pogo_feed_admittance,
    pogo_passive_antiresonance_Ca,
)

GAMMA = e22.GAMMA
P_BAR = e22.P_BAR
T_B = e22.T_B
RHO_BAR = e22.RHO_BAR
CP = e22.CP
CV = e22.CV
L_A = e22.L_A
PR = e22.PR
SC = e22.SC
M_C_DEF = e22.M_C_DEF
RE_DEF = e22.RE_DEF
TAU_INJ_DEF = e22.TAU_INJ_DEF
S11, S21, S31, S02 = e22.S11, e22.S21, e22.S31, e22.S02
NI_DEF = e22.NI_DEF

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path.home() / ".cache" / "marcelolx-math" / "exp024"

# Entry 022 audited retuned 5.0% Helmholtz cavity package (full 3D vs exact axisymmetric equivalent)
CAV_5PCT_RET = [
    dict(n_cav=5, beta=0.035, wH=1.45, xiH=0.075, sigma_o=0.24, r_lo=0.72, r_hi=1.00, sector_clip=True, nonlinear=True),
    dict(n_cav=1, beta=0.015, wH=3.50, xiH=0.075, sigma_o=0.14, r_lo=0.00, r_hi=0.42, sector_clip=False, nonlinear=True),
]
CAV_AXI_5PCT = [
    dict(n_cav=1, beta=0.035, wH=1.45, xiH=0.075, sigma_o=0.24, r_lo=0.72, r_hi=1.00, sector_clip=False, nonlinear=True),
    dict(n_cav=1, beta=0.015, wH=3.50, xiH=0.075, sigma_o=0.14, r_lo=0.00, r_hi=0.42, sector_clip=False, nonlinear=True),
]


def get_script_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def _json_canon(obj):
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": True, "shape": list(obj.shape), "dtype": str(obj.dtype),
                "sha256": hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest()}
    if isinstance(obj, dict):
        return {str(k): _json_canon(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_json_canon(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


CACHE_SIM_TAG = "a02390d35e9a"  # hash of unchanged simulate_3d_pogo_ns & relax_axi_ni_base physics


def _cache_key(prefix: str, spec: dict) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"ksha": get_kernel_sha(), "ssha": CACHE_SIM_TAG, "spec": _json_canon(spec)}
    h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return CACHE_DIR / f"{prefix}_{h}.pkl"


def build_cavities(cav_spec: list[dict] | None, g: dict) -> list[dict]:
    return e21.build_cavities(g, cav_spec)


def build_baffle_masks(nx: int, nr: int, nth: int, g: dict, n_baffles: int) -> tuple[np.ndarray, np.ndarray]:
    if n_baffles <= 0 or nth < 4:
        return np.zeros((nx, nr, nth + 1), dtype=np.uint8), np.zeros((nx, nr, nth + 2), dtype=np.uint8)
    return e21.build_baffle_masks(g, n_baffles)


def build_noise_basis(g: dict) -> tuple[np.ndarray, np.ndarray]:
    xc = g["xc"]
    etac = g["etac"]
    thc = g["thc"]
    wf = np.exp(-0.5 * ((xc - 0.30) / 0.18) ** 2) * (xc <= L_A)
    wf_1d = wf / max(float(np.sum(wf * g["dx_c"])), 1e-12)

    nr, nth = len(etac), len(thc)
    j1_r = jv(1, S11 * etac)
    j2_r = jv(2, S21 * etac)
    j02_r = jv(0, S02 * etac)
    j1_max = float(np.max(np.abs(j1_r)))
    j2_max = float(np.max(np.abs(j2_r)))
    j02_max = float(np.max(np.abs(j02_r)))
    raw = np.stack([
        np.ones((nr, nth)),
        (j1_r / j1_max)[:, None] * np.cos(thc[None, :]),
        (j1_r / j1_max)[:, None] * np.sin(thc[None, :]),
        (j2_r / max(j2_max, 1e-12))[:, None] * np.cos(2.0 * thc[None, :]),
        (j2_r / max(j2_max, 1e-12))[:, None] * np.sin(2.0 * thc[None, :]),
        np.broadcast_to((j02_r / j02_max)[:, None], (nr, nth)),
    ], axis=0)
    dA = g["dA_in"]
    A_tot = float(np.sum(dA))
    basis = np.zeros_like(raw)
    for m_idx in range(6):
        rms = np.sqrt(float(np.sum((raw[m_idx] ** 2) * dA) / A_tot))
        basis[m_idx] = raw[m_idx] / max(rms, 1e-12)
    return wf_1d, basis


def fit_damped_cos_offset(ts: np.ndarray, ys: np.ndarray) -> tuple[float, float, float, float]:
    """Fit y(t) = A * exp(alpha*t) * cos(omega*t + phi) + c0 with multi-start FFT initialization."""
    tt = ts - ts[0]
    yy = ys.astype(np.float64)
    if len(tt) < 12 or np.std(yy) < 1e-14:
        return 0.0, 0.135, 0.0, 0.0
    dt = float(np.median(np.diff(tt)))
    fft = np.abs(np.fft.rfft(yy - np.mean(yy)))
    freqs = np.fft.rfftfreq(len(yy), d=dt) * 2.0 * np.pi
    fmask = (freqs >= 0.04) & (freqs <= 0.65)
    w0 = float(freqs[fmask][np.argmax(fft[fmask])]) if np.any(fmask) else 0.135
    a0 = float(np.std(yy)) * 1.414
    best = None
    for a_init in (-0.035, -0.010, 0.002, 0.015):
        for w_init in (w0, 0.135, 0.110):
            def resid(p):
                A, al, om, ph, c0 = p
                return A * np.exp(al * tt) * np.cos(om * tt + ph) + c0 - yy
            sol = least_squares(
                resid, [a0, a_init, w_init, 0.0, float(np.mean(yy))],
                bounds=([0.0, -0.25, 0.025, -2.0 * np.pi, -0.5], [1.0, 0.25, 0.85, 2.0 * np.pi, 0.5]),
                max_nfev=1200,
            )
            if best is None or sol.cost < best.cost:
                best = sol
    A, al, om, ph, c0 = best.x
    ss_res = float(np.sum(best.fun ** 2))
    ss_tot = float(np.sum((yy - np.mean(yy)) ** 2)) + 1e-30
    r2 = 1.0 - ss_res / ss_tot
    return float(al), float(om), float(r2), float(c0)


def fit_two_pole_mp(ts: np.ndarray, ys: np.ndarray, t0: float = 20.0, t1: float = 155.0) -> dict:
    """Two-complex-conjugate-pair (4-pole) Matrix-Pencil extractor for coupled chamber + accumulator branches."""
    m = (ts >= t0) & (ts <= t1)
    tt = ts[m] - t0
    yy = ys[m] - np.mean(ys[m])
    # Downsample by 4 (dt=1.0) so Pencil matrix is compact and well-conditioned at omega~0.1-0.2
    step = max(1, int(round(1.0 / max(float(np.median(np.diff(tt))), 1e-6))))
    td = tt[::step]
    yd = yy[::step]
    N = len(yd)
    L = N // 3
    if L < 8 or np.std(yd) < 1e-13:
        return {"poles": [], "dominant_alpha": 0.0, "dominant_omega": 0.0, "r2": 0.0}
    dt = float(td[1] - td[0])
    H = np.empty((N - L, L + 1), dtype=np.float64)
    for j in range(L + 1):
        H[:, j] = yd[j:j + N - L]
    Y1 = H[:, :-1]
    Y2 = H[:, 1:]
    U, s, Vt = np.linalg.svd(Y1, full_matrices=False)
    M = min(4, len(s))
    U_m = U[:, :M]
    s_m = s[:M]
    V_m = Vt[:M, :].T
    Zmat = (U_m.T @ Y2 @ V_m) / s_m[None, :]
    eigs = np.linalg.eigvals(Zmat)
    # Keep physical oscillatory poles with positive imag part and reasonable frequency
    poles = []
    for z in eigs:
        if abs(z) <= 1e-8:
            continue
        lam = np.log(z) / dt
        if lam.imag > 0.03 and lam.imag < 0.70 and abs(lam.real) < 0.25:
            poles.append((float(lam.real), float(lam.imag)))
    # Fit linear amplitudes to reconstruct signal and rank energy
    if not poles:
        al, om, r2, _ = fit_damped_cos_offset(ts[m], ys[m])
        return {"poles": [{"alpha": al, "omega": om, "amp": float(np.std(yy))}],
                "dominant_alpha": al, "dominant_omega": om, "r2": r2}
    cols = []
    for al, om in poles:
        cols.append(np.exp(al * tt) * np.cos(om * tt))
        cols.append(np.exp(al * tt) * np.sin(om * tt))
    cols.append(np.ones_like(tt))
    A_mat = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A_mat, ys[m], rcond=None)
    yhat = A_mat @ coef
    r2 = float(1.0 - np.sum((ys[m] - yhat) ** 2) / (np.sum((ys[m] - np.mean(ys[m])) ** 2) + 1e-30))
    p_info = []
    for idx, (al, om) in enumerate(poles):
        amp = float(np.hypot(coef[2 * idx], coef[2 * idx + 1]))
        p_info.append({"alpha": al, "omega": om, "amp": amp})
    # Sort by least-damped (largest real part) among poles with non-trivial amplitude
    max_amp = max(p["amp"] for p in p_info)
    sig_poles = [p for p in p_info if p["amp"] >= 0.03 * max_amp]
    sig_poles.sort(key=lambda p: p["alpha"], reverse=True)
    dom = sig_poles[0]
    return {"poles": sig_poles, "dominant_alpha": dom["alpha"], "dominant_omega": dom["omega"], "r2": r2}


def fit_k0_multiwindow(ts: np.ndarray, y_rel: np.ndarray) -> dict:
    """4-window drift-subtracted offset-aware k=0 cosine fit + two-pole Matrix-Pencil."""
    ymax = float(np.max(np.abs(y_rel)))
    wins = [(20.0, 80.0), (20.0, 120.0), (20.0, 155.0), (50.0, 155.0)]
    w_res = {}
    for t0, t1 in wins:
        m = (ts >= t0) & (ts <= t1)
        al, om, r2, c0 = fit_damped_cos_offset(ts[m], y_rel[m])
        w_res[f"{int(t0)}_{int(t1)}"] = {"alpha": al, "omega": om, "r2": r2, "c0": c0}
    # Primary linear window: use [20, 80] if nonlinear growth exceeds 1.5%, else [20, 155]
    primary_key = "20_80" if ymax > 0.015 else "20_155"
    p_fit = w_res[primary_key]
    mp = fit_two_pole_mp(ts, y_rel, 20.0, 80.0 if ymax > 0.015 else 155.0)
    return {
        "alpha": p_fit["alpha"],
        "omega": p_fit["omega"],
        "r2": p_fit["r2"],
        "c0": p_fit["c0"],
        "primary_win": primary_key,
        "alpha_late": w_res["50_155"]["alpha"],
        "omega_late": w_res["50_155"]["omega"],
        "r2_late": w_res["50_155"]["r2"],
        "windows": w_res,
        "mp": mp,
        "max_dp_pct": ymax * 100.0,
    }


def simulate_3d_pogo_ns(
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
    A0: float = 1e-3,
    t_end: float = 160.0,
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
    track_open_budget: bool = False,
) -> dict:
    """Run a 3D (or exact axisymmetric nth=1) 11-eq non-isothermal spray + 6-state feed simulation."""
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
    p_in_base = p_base[0].copy()
    p_face_base = float(np.sum(p_in_base * g["dA_in"]) / np.sum(g["dA_in"]))
    A_in_tot = float(np.sum(g["dA_in"]))

    # Acoustic modal basis (exact Entry 022 convention)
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
    has_noise = noise_spec is not None and float(noise_spec.get("sigma", 0.0)) > 0.0
    noise_sigma = float(noise_spec["sigma"]) if has_noise else 0.0
    noise_t_off = float(noise_spec.get("t_off", 1e9)) if has_noise else 1e9
    wf_noise, noise_basis = build_noise_basis(g) if has_noise else (None, None)

    kern = PogoCKernel(
        nx, nr, nth, mode, init_type, outer_wall_noslip,
        n_baffles > 0 and nth >= 4, baffle_noslip,
        has_feed, feed_nl, feed_check_valve,
        cavs, has_noise, track_open_budget, 0,
        M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap,
        feed_cfg or {}, p_face_base, A_in_tot,
        cfl, noise_sigma, noise_t_off,
        g, dn_w[:, None], p_in_base, b_tf, b_sz,
        wf_noise[:, None, None] if wf_noise is not None else None,
        noise_basis,
    )

    feed_state = np.array([M_C_DEF, M_C_DEF, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    feed_diag = np.zeros(4, dtype=np.float64)
    max_cons = np.zeros(3, dtype=np.float64)
    cum_open_flux = np.zeros(2, dtype=np.float64)
    min_species = 1e9

    rng = np.random.default_rng(int(noise_spec.get("seed", 0))) if has_noise else None
    dW_seq = noise_spec.get("dW_seq", None) if has_noise else None
    dW_ptr = 0

    # Modal projection weights
    w_ch = V_ch / V_ch_tot
    c1_b = j1_3d * np.cos(th_3d)
    s1_b = j1_3d * np.sin(th_3d)
    norm_1T = float(np.sum((c1_b ** 2) * w_ch))
    norm_1R = float(np.sum((j02_3d ** 2) * w_ch))

    def measure(Pp: np.ndarray, fs_now: np.ndarray):
        dp = Pp[4, ch] - p_base[ch]
        p_mean = float(np.sum(Pp[4, ch] * w_ch))
        dp_rms = float(np.sqrt(np.sum((dp ** 2) * w_ch)) / P_BAR) * 100.0
        dp_c1 = float(np.sum(dp * c1_b * w_ch) / max(norm_1T, 1e-15) / P_BAR)
        dp_s1 = float(np.sum(dp * s1_b * w_ch) / max(norm_1T, 1e-15) / P_BAR)
        dp_1R = float(np.sum(dp * j02_3d * w_ch) / max(norm_1R, 1e-15) / P_BAR)
        p_max_g = float(np.max(Pp[4, ch]))
        return p_mean, dp_rms, dp_c1, dp_s1, dp_1R, p_max_g, float(fs_now[1]), float(fs_now[2]), float(fs_now[3])

    ts, p_means, p_rmss, c1s, s1s, a1Rs, m_injs, dp_as, u_acts = [], [], [], [], [], [], [], [], []
    p_max_global = float(np.max(P[4, ch]))
    m0 = measure(P, feed_state)
    ts.append(0.0); p_means.append(m0[0]); p_rmss.append(m0[1]); c1s.append(m0[2])
    s1s.append(m0[3]); a1Rs.append(m0[4]); m_injs.append(m0[6]); dp_as.append(m0[7]); u_acts.append(m0[8])

    t = 0.0
    n_steps = 0
    dt_sum = 0.0
    n_out = int(round(t_end / dt_samp))
    fdt = float(fixed_dt) if fixed_dt is not None else -1.0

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
                    Q, feed_state, t, te, fdt, n_sub, xi_blk, True, None, max_cons, min_species, cum_open_flux, feed_diag
                )
                dW_ptr += n_done
            elif has_noise:
                n_sub = 200
                xi_blk = np.ascontiguousarray(rng.standard_normal((n_sub, 6)), dtype=np.float64)
                n_done, t, min_species, ds = kern.advance_block(
                    Q, feed_state, t, te, fdt, n_sub, xi_blk, False, None, max_cons, min_species, cum_open_flux, feed_diag
                )
            else:
                n_done, t, min_species, ds = kern.advance_block(
                    Q, feed_state, t, te, fdt, 400, None, False, None, max_cons, min_species, cum_open_flux, feed_diag
                )
            n_steps += n_done
            dt_sum += ds
            if n_done == 0:
                break
        Pp = e22.from_Q11(Q, g, sp)
        mm = measure(Pp, feed_state)
        ts.append(t); p_means.append(mm[0]); p_rmss.append(mm[1]); c1s.append(mm[2])
        s1s.append(mm[3]); a1Rs.append(mm[4]); m_injs.append(mm[6]); dp_as.append(mm[7]); u_acts.append(mm[8])
        if mm[5] > p_max_global:
            p_max_global = mm[5]

    kern.close()

    ts_a = np.array(ts, dtype=np.float64)
    pm_a = np.array(p_means, dtype=np.float64)
    pr_a = np.array(p_rmss, dtype=np.float64)
    c1_a = np.array(c1s, dtype=np.float64)
    s1_a = np.array(s1s, dtype=np.float64)
    a1R_a = np.array(a1Rs, dtype=np.float64)
    mi_a = np.array(m_injs, dtype=np.float64)
    dpa_a = np.array(dp_as, dtype=np.float64)
    ua_a = np.array(u_acts, dtype=np.float64)

    # Late-window stationary statistics (last 40% of horizon, >= last 40 time units for long runs)
    t_late = max(0.60 * t_end, t_end - 80.0)
    lm = ts_a >= t_late
    p_rms_late = float(np.sqrt(np.mean(pr_a[lm] ** 2)))
    p_rms_peak = float(np.max(pr_a))
    p_mean_base0 = float(pm_a[0])
    dp_mean_late = (pm_a[lm] - p_mean_base0) / P_BAR * 100.0
    p_mean_dc_pct = float(np.mean(dp_mean_late))
    k0_ac_rms_pct = float(np.std(dp_mean_late))
    k0_share_pct = float((k0_ac_rms_pct ** 2) / max(p_rms_late ** 2, 1e-15) * 100.0)
    a1T_late_pct = float(np.sqrt(np.mean(c1_a[lm] ** 2 + s1_a[lm] ** 2)) * 100.0)
    a1R_late_pct = float(np.sqrt(np.mean(a1R_a[lm] ** 2)) * 100.0)
    m_inj_rms_pct = float(np.std(mi_a[lm]) / M_C_DEF * 100.0)
    u_act_rms_late = float(np.sqrt(np.mean(ua_a[lm] ** 2)))
    u_act_rms_tot = float(np.sqrt(feed_diag[2] / max(t, 1e-12)))
    u_act_peak = float(feed_diag[0])
    dp_a_peak = float(feed_diag[1])
    sat_duty_pct = float(feed_diag[3] / max(t, 1e-12) * 100.0)

    return {
        "ts": ts_a, "p_mean": pm_a, "p_rms": pr_a, "c1": c1_a, "s1": s1_a, "a1R": a1R_a,
        "m_inj": mi_a, "dp_a": dpa_a, "u_act": ua_a,
        "p_rms_late": p_rms_late, "p_rms_peak": p_rms_peak, "p_end": float(pr_a[-1]),
        "p_max_global": p_max_global,
        "p_mean_dc_pct": p_mean_dc_pct, "k0_ac_rms_pct": k0_ac_rms_pct, "k0_share_pct": k0_share_pct,
        "a1T_late_pct": a1T_late_pct, "a1R_late_pct": a1R_late_pct,
        "m_inj_rms_pct": m_inj_rms_pct,
        "u_act_rms_late": u_act_rms_late, "u_act_rms_tot": u_act_rms_tot,
        "u_act_peak": u_act_peak, "dp_a_peak": dp_a_peak, "sat_duty_pct": sat_duty_pct,
        "n_steps": int(n_steps), "dt_mean": float(dt_sum / max(n_steps, 1)),
    }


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
    kp = _cache_key(f"sim_{name}", {"cfg": cfg, "extra": extra})
    if kp.exists():
        with open(kp, "rb") as f:
            return name, pickle.load(f)
    res = simulate_3d_pogo_ns(**cfg, prim_base=prim_base)
    with open(kp, "wb") as f:
        pickle.dump(res, f)
    return name, res


def _numpy_feed_rhs_ref(
    p_in_face: np.ndarray, dA_in: np.ndarray, A_in_tot: float, p_face_base: float,
    M_c: float, feed_state: np.ndarray, feed_cfg: dict, f_nl: bool, f_check_valve: bool,
) -> np.ndarray:
    """Independent from-scratch pure-NumPy implementation of the 6-state feed/accumulator/servo-valve ODEs."""
    df = np.zeros(NFEED, dtype=np.float64)
    p_face = float(np.sum(p_in_face * dA_in) / A_in_tot)
    dp_rel = (p_face - p_face_base) / P_BAR
    m_u, m_inj, dp_a, u_act, v_act, p_filt = [float(x) for x in feed_state]
    m_cur = max(0.0, m_inj) if f_check_valve else m_inj

    def res_fn(m):
        return (0.5 * ((m * abs(m)) / M_c - M_c)) if f_nl else (m - M_c)

    mode = int(feed_cfg.get("feed_mode", 0))
    if mode == 0:
        psi = float(feed_cfg["psi"]); tau = float(feed_cfg["tau_inj"])
        dm = (-res_fn(m_cur) - (M_c / (2.0 * psi)) * dp_rel) / tau
        if f_check_valve and m_cur <= 0.0 and dm < 0.0:
            dm = 0.0
        df[1] = dm
        return df

    u_eff = 0.0
    if mode in (2, 3):
        tdf = float(feed_cfg.get("tau_df", 0.5))
        dp_dt = (dp_rel - p_filt) / tdf if tdf > 0.0 else 0.0
        if tdf > 0.0:
            df[5] = dp_dt
        u_raw = float(feed_cfg.get("Kp", 0.0)) * dp_rel + float(feed_cfg.get("Kd", 0.0)) * dp_dt
        umax = float(feed_cfg.get("u_max", 0.0))
        u_cmd = float(np.clip(u_raw, -umax, umax)) if umax > 0.0 else u_raw
        wv = float(feed_cfg.get("w_v", 0.0)); zv = float(feed_cfg.get("zeta_v", 0.5))
        if wv > 0.0:
            df[3] = v_act
            df[4] = (wv * wv) * (u_cmd - u_act) - 2.0 * zv * wv * v_act
            u_eff = u_act
        elif zv > 0.0:
            df[3] = (u_cmd - u_act) / zv
            u_eff = u_act
        else:
            u_eff = u_cmd

    if mode == 2:
        psi = float(feed_cfg["psi"]); tau = float(feed_cfg["tau_inj"])
        dm = (-res_fn(m_cur) + (M_c / (2.0 * psi)) * (u_eff - dp_rel)) / tau
        if f_check_valve and m_cur <= 0.0 and dm < 0.0:
            dm = 0.0
        df[1] = dm
        return df

    psi_u = float(feed_cfg["psi_u"]); psi_d = float(feed_cfg["psi_d"])
    tau_u = float(feed_cfg["tau_u"]); tau_d = float(feed_cfg["tau_d"])
    Ca = float(feed_cfg.get("Ca", 0.0)); Ra = float(feed_cfg.get("Ra", 0.0)); Ra_nl = float(feed_cfg.get("Ra_nl", 0.0))
    if Ca > 0.0:
        qa = (m_u - m_cur) / M_c
        dp_m = dp_a + Ra * qa + Ra_nl * abs(qa) * qa
        dm_u = (-res_fn(m_u) - (M_c / (2.0 * psi_u)) * dp_m) / tau_u
        dm_i = (-res_fn(m_cur) + (M_c / (2.0 * psi_d)) * (dp_m + u_eff - dp_rel)) / tau_d
        if f_check_valve and m_cur <= 0.0 and dm_i < 0.0:
            dm_i = 0.0
        df[0] = dm_u; df[1] = dm_i; df[2] = qa / Ca
    else:
        psi_tot = psi_u + psi_d
        tau_eff = (psi_u * tau_u + psi_d * tau_d) / psi_tot
        dm_i = (-res_fn(m_cur) + (M_c / (2.0 * psi_tot)) * (u_eff - dp_rel)) / tau_eff
        if f_check_valve and m_cur <= 0.0 and dm_i < 0.0:
            dm_i = 0.0
        df[0] = dm_i; df[1] = dm_i
    return df


def run_exp1_verification() -> dict:
    """Exp 1: Bit-exact Entry 022 & rigid-tee parity, 10-config pure-NumPy 11-eq + 6-ODE parity,
    passive Lyapunov energy law, O(dt^2) RK2 convergence, and exact harmonic admittance verification."""
    print("[Exp 1] Running parity, 10-config pure-NumPy RHS check, Lyapunov energy, O(dt^2), and harmonic admittance...", flush=True)
    out = {}

    g12 = e19.build_3d_geom(12, 8, 16, M_c=M_C_DEF, mode="bell_smooth", x_stretch=1.5)
    sp = dict(NI_DEF, beta_u=15.0, beta_T=10.0, heatup_gate=1, limiter="van_leer")
    T_in, Q_c, L_vap, _ = e22.ni_energy_params(sp)
    mu = 1.0 / RE_DEF; k_th = CP * mu / PR; D_v = mu / SC
    dn12 = 0.5 * g12["Rm"] * g12["deta_c"][-1]
    p_in12 = np.full((8, 16), P_BAR)
    A_in12 = float(np.sum(g12["dA_in"]))
    b_tf0 = np.zeros((12, 8, 17), dtype=np.uint8)
    b_sz0 = np.zeros((12, 8, 18), dtype=np.uint8)
    b_tf5, b_sz5 = build_baffle_masks(12, 8, 16, g12, 5)
    cavs12 = build_cavities(CAV_5PCT_RET, g12)
    wf12, nb12 = build_noise_basis(g12)

    rng = np.random.default_rng(2024)
    P11 = np.zeros((11, 12, 8, 16), dtype=np.float64)
    P11[0] = 1.1 + 0.08 * rng.standard_normal((12, 8, 16))
    P11[1] = 0.22 + 0.04 * rng.standard_normal((12, 8, 16))
    P11[2] = 0.02 * rng.standard_normal((12, 8, 16))
    P11[3] = 0.03 * rng.standard_normal((12, 8, 16))
    P11[4] = 0.82 + 0.05 * rng.standard_normal((12, 8, 16))
    P11[5] = 0.10 + 0.02 * np.abs(rng.standard_normal((12, 8, 16)))
    P11[6] = 0.35 + 0.04 * np.abs(rng.standard_normal((12, 8, 16)))
    P11[7] = 0.16 + 0.03 * rng.standard_normal((12, 8, 16))
    P11[8] = 0.01 * rng.standard_normal((12, 8, 16))
    P11[9] = 0.02 * rng.standard_normal((12, 8, 16))
    P11[10] = (1.5 * CP) * (0.44 + 0.06 * rng.standard_normal((12, 8, 16)) - T_in)
    Q11 = e22.to_Q11(P11, g12)

    # 1A. Bit-exact Entry 022 mode=0 parity + rigid-tee C_a=0 parity
    k_ni = NonIsoCKernel(12, 8, 16, "bell_smooth", "base", True, True, True, True, True, True, cavs12, False, True, 0,
                         M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, 0.25, 1.0, P_BAR, A_in12, 0.24, 0.0, 1e9,
                         g12, dn12[:, None], p_in12, b_tf5, b_sz5, None, None)
    k_ni.cav_Pc[:] = rng.standard_normal(k_ni.n_cav) * 0.03
    k_ni.cav_qt[:] = rng.standard_normal(k_ni.n_cav) * 0.02
    k_pg0 = PogoCKernel(12, 8, 16, "bell_smooth", "base", True, True, True, True, True, True, cavs12, False, True, 0,
                        M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, dict(feed_mode=0, psi=0.25, tau_inj=1.0),
                        P_BAR, A_in12, 0.24, 0.0, 1e9, g12, dn12[:, None], p_in12, b_tf5, b_sz5, None, None)
    k_pg0.cav_Pc[:] = k_ni.cav_Pc; k_pg0.cav_qt[:] = k_ni.cav_qt
    fs_m0 = np.array([M_C_DEF, M_C_DEF * 0.91, 0.0, 0.0, 0.0, 0.0])
    r_ni, dPc_ni, dqt_ni, dm_ni, bf_ni = k_ni.compute_rhs(Q11, M_C_DEF * 0.91)
    r_pg0, dPc_pg0, dqt_pg0, df_pg0, bf_pg0 = k_pg0.compute_rhs(Q11, fs_m0)
    k_rt = PogoCKernel(12, 8, 16, "bell_smooth", "base", True, True, True, True, True, True, cavs12, False, True, 0,
                       M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap,
                       dict(feed_mode=1, psi_u=0.15, psi_d=0.10, tau_u=1.0, tau_d=1.0, Ca=0.0, Ra=0.25),
                       P_BAR, A_in12, 0.24, 0.0, 1e9, g12, dn12[:, None], p_in12, b_tf5, b_sz5, None, None)
    k_rt.cav_Pc[:] = k_ni.cav_Pc; k_rt.cav_qt[:] = k_ni.cav_qt
    r_rt, _, _, df_rt, bf_rt = k_rt.compute_rhs(Q11, fs_m0)
    k_ni.close(); k_pg0.close(); k_rt.close()

    out["e022_parity_Q"] = float(np.max(np.abs(r_pg0 - r_ni)))
    out["e022_parity_cav"] = float(max(np.max(np.abs(dPc_pg0 - dPc_ni)), np.max(np.abs(dqt_pg0 - dqt_ni))))
    out["e022_parity_dm"] = float(abs(df_pg0[1] - dm_ni))
    out["e022_parity_flux"] = float(np.max(np.abs(bf_pg0 - bf_ni)))
    out["rigid_tee_parity_Q"] = float(np.max(np.abs(r_rt - r_ni)))
    out["rigid_tee_parity_dm"] = float(max(abs(df_rt[1] - dm_ni), abs(df_rt[0] - df_rt[1])))

    # 1B. 10-config independent pure-NumPy feed + cavity + PDE parity (incl. backflow, saturation, lead, hybrid, noise)
    configs = [
        ("m0_lin_bare",   dict(feed_mode=0, psi=0.25, tau_inj=1.0), False, False, False, False, np.array([M_C_DEF, 0.18, 0.0, 0.0, 0.0, 0.0])),
        ("m0_check_neg",  dict(feed_mode=0, psi=0.25, tau_inj=1.0), True,  True,  True,  True,  np.array([M_C_DEF, -0.05, 0.0, 0.0, 0.0, 0.0])),
        ("m1_pass_lin",   dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.10, Ra_nl=0.0), False, False, True, True, np.array([0.22, 0.19, 0.035, 0.0, 0.0, 0.0])),
        ("m1_pass_nl_bf", dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.10, Ra_nl=0.25), True, True, True, True, np.array([0.21, -0.04, -0.06, 0.0, 0.0, 0.0])),
        ("m1_rigid_tee",  dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0, Ra=0.15, Ra_nl=0.2), True, True, False, True, np.array([0.19, 0.19, 0.0, 0.0, 0.0, 0.0])),
        ("m2_act_unsat",  dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=3.5, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.30), True, True, True, True, np.array([M_C_DEF, 0.19, 0.0, 0.02, -0.01, 0.015])),
        ("m2_act_sat",    dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=5.0,  Kd=4.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.05), True, True, True, True, np.array([M_C_DEF, 0.21, 0.0, 0.04, 0.02, -0.03])),
        ("m2_act_1st",    dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.0,  zeta_v=2.0, u_max=0.20), True, False, False, False, np.array([M_C_DEF, 0.18, 0.0, -0.03, 0.0, 0.0])),
        ("m3_hybrid_nl",  dict(feed_mode=3, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.10, Ra_nl=0.20, Kp=0.5, Kd=2.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.15), True, True, True, True, np.array([0.23, 0.17, 0.04, 0.02, -0.01, 0.01])),
        ("m3_hybrid_rt",  dict(feed_mode=3, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0, Ra=0.10, Ra_nl=0.0, Kp=0.5, Kd=2.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.15), True, True, True, True, np.array([0.19, 0.19, 0.0, 0.03, 0.01, -0.02])),
    ]
    max_feed_err = 0.0
    max_Q_m0_err = 0.0
    q_noise_test = rng.standard_normal((8, 16)) * 0.01
    p_in_face_cur = np.maximum(P11[4, 0], 0.05)
    for cname, fcfg, fnl, fcv, use_baf, use_cav, fs_v in configs:
        ker = PogoCKernel(
            12, 8, 16, "bell_smooth", "base", True, use_baf, True, True, fnl, fcv,
            cavs12 if use_cav else [], True, True, 0,
            M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, fcfg, P_BAR, A_in12, 0.24, 0.004, 1e9,
            g12, dn12[:, None], p_in12, b_tf5 if use_baf else b_tf0, b_sz5 if use_baf else b_sz0,
            wf12[:, None, None], nb12,
        )
        if use_cav:
            ker.cav_Pc[:] = 0.02 * np.arange(1, ker.n_cav + 1)
            ker.cav_qt[:] = -0.015 * np.arange(1, ker.n_cav + 1)
        r_c, _, _, df_c, _ = ker.compute_rhs(Q11, fs_v, q_noise_test)
        # Also verify PDE inlet coupling matches NonIsoCKernel with identical effective m_inj
        k_ref_ni = NonIsoCKernel(
            12, 8, 16, "bell_smooth", "base", True, use_baf, True, True, fnl, fcv,
            cavs12 if use_cav else [], True, True, 0,
            M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, 0.25, 1.0, P_BAR, A_in12, 0.24, 0.004, 1e9,
            g12, dn12[:, None], p_in12, b_tf5 if use_baf else b_tf0, b_sz5 if use_baf else b_sz0,
            wf12[:, None, None], nb12,
        )
        if use_cav:
            k_ref_ni.cav_Pc[:] = ker.cav_Pc; k_ref_ni.cav_qt[:] = ker.cav_qt
        r_ref, _, _, _, _ = k_ref_ni.compute_rhs(Q11, float(fs_v[1]), q_noise_test)
        ker.close(); k_ref_ni.close()

        df_np = _numpy_feed_rhs_ref(p_in_face_cur, g12["dA_in"], A_in12, P_BAR, M_C_DEF, fs_v, fcfg, fnl, fcv)
        err_f = float(np.max(np.abs(df_c - df_np)))
        err_q = float(np.max(np.abs(r_c - r_ref)))
        max_feed_err = max(max_feed_err, err_f)
        max_Q_m0_err = max(max_Q_m0_err, err_q)
    out["parity_10cfg_max_feed_err"] = max_feed_err
    out["parity_10cfg_max_pde_err"] = max_Q_m0_err

    # 1C. Exact Passive Lyapunov Energy Law (dE_feed/dt = -diss <= 0 to machine precision)
    # Linearized passive network (f_nl=0, Ra_nl=0, dp_face=0)
    f_lyap = dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.12, Ra_nl=0.0)
    fs_l = np.array([M_C_DEF + 0.031, M_C_DEF - 0.019, 0.047, 0.0, 0.0, 0.0])
    df_l = _numpy_feed_rhs_ref(np.full((8, 16), P_BAR), g12["dA_in"], A_in12, P_BAR, M_C_DEF, fs_l, f_lyap, False, False)
    mu_p = fs_l[0] - M_C_DEF; mi_p = fs_l[1] - M_C_DEF; dpa_p = fs_l[2]
    dE_dt = (2.0 * 0.09 * 18.0 / M_C_DEF**2) * mu_p * df_l[0] + (2.0 * 0.05 * 1.0 / M_C_DEF**2) * mi_p * df_l[1] + 20.0 * dpa_p * df_l[2]
    qa_l = (mu_p - mi_p) / M_C_DEF
    diss_exact = -(2.0 * 0.09 / M_C_DEF**2) * mu_p**2 - (2.0 * 0.05 / M_C_DEF**2) * mi_p**2 - 0.12 * qa_l**2
    out["lyapunov_energy_err"] = float(abs(dE_dt - diss_exact))
    out["lyapunov_dE_dt"] = float(dE_dt)

    # 1D. O(dt^2) RK2 temporal convergence of coupled 3D PDE + 6-ODE feed (passive mode=1 AND active mode=2)
    for mtag, fcfg_dt in [
        ("passive_m1", dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.10, Ra_nl=0.15)),
        ("active_m2",  dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=3.5, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.30)),
    ]:
        snaps = []
        for dt_f in (2.0e-3, 1.0e-3, 5.0e-4):
            ker = PogoCKernel(12, 8, 16, "bell_smooth", "base", True, False, False, True, True, True, [], False, False, 0,
                              M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, fcfg_dt, P_BAR, A_in12, 0.24, 0.0, 1e9,
                              g12, dn12[:, None], p_in12, b_tf0, b_sz0, None, None)
            Qc = Q11.copy()
            fsc = np.array([M_C_DEF * 1.02, M_C_DEF * 0.97, 0.01, 0.005, -0.002, 0.003])
            mc = np.zeros(3); cof = np.zeros(2); fd = np.zeros(4)
            t_c = 0.0
            n_st = int(round(0.04 / dt_f))
            ker.advance_block(Qc, fsc, t_c, 0.04, dt_f, n_st + 2, None, False, None, mc, 1.0, cof, fd)
            ker.close()
            snaps.append((Qc, fsc))
        e12_Q = float(np.linalg.norm(snaps[0][0] - snaps[1][0]))
        e23_Q = float(np.linalg.norm(snaps[1][0] - snaps[2][0]))
        e12_f = float(np.linalg.norm(snaps[0][1] - snaps[1][1]))
        e23_f = float(np.linalg.norm(snaps[1][1] - snaps[2][1]))
        out[f"rk2_order_Q_{mtag}"] = float(np.log2(e12_Q / max(e23_Q, 1e-30)))
        out[f"rk2_order_feed_{mtag}"] = float(np.log2(e12_f / max(e23_f, 1e-30)))

    # 1E. Exact Harmonic Forced Transfer-Function Verification (numerical RK2 ODE vs analytical pogo_feed_admittance)
    tf_errs = {}
    for label, fcfg_tf in [
        ("m0_bare", dict(feed_mode=0, psi=0.25, tau_inj=1.0)),
        ("m1_pass_long", dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.10)),
        ("m2_act_lead", dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=3.5, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=10.0)),
        ("m3_hybrid", dict(feed_mode=3, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.10, Kp=0.5, Kd=2.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=10.0)),
    ]:
        w_t = 0.135
        T_p = 2.0 * np.pi / w_t
        n_per = 35
        n_sub_p = 400
        dt_o = T_p / n_sub_p
        fs_o = np.array([M_C_DEF, M_C_DEF, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        amp_p = 1e-3
        # Integrate linearized feed ODE (f_nl=False) with exact RK2
        def f_ode(fs_in, t_val):
            p_face_arr = np.full((8, 16), P_BAR * (1.0 + amp_p * np.cos(w_t * t_val)))
            return _numpy_feed_rhs_ref(p_face_arr, g12["dA_in"], A_in12, P_BAR, M_C_DEF, fs_in, fcfg_tf, False, False)
        m_last = []
        t_last = []
        t_o = 0.0
        for step in range(n_per * n_sub_p):
            k1 = f_ode(fs_o, t_o)
            k2 = f_ode(fs_o + dt_o * k1, t_o + dt_o)
            fs_o = fs_o + 0.5 * dt_o * (k1 + k2)
            t_o += dt_o
            if step >= (n_per - 2) * n_sub_p:
                t_last.append(t_o)
                m_last.append((fs_o[1] - M_C_DEF) / M_C_DEF)
        t_last = np.array(t_last); m_last = np.array(m_last)
        # Complex Fourier projection for cos(w*t) -> Re(e^{i*w*t})
        m_hat = 2.0 * np.mean(m_last * np.exp(-1j * w_t * t_last))
        Y_num = -m_hat / amp_p
        Y_ana = pogo_feed_admittance(1j * w_t, fcfg_tf)
        tf_errs[label] = float(abs(Y_num - Y_ana) / max(abs(Y_ana), 1e-12))
    out["harmonic_tf_rel_errs"] = tf_errs
    out["harmonic_tf_max_err"] = float(max(tf_errs.values()))

    # 1F. Exact C_a -> 0+ continuous convergence check (admittance & 0D pole limit)
    ca_seq = [1e-1, 1e-2, 1e-3, 1e-4]
    Y_rt = pogo_feed_admittance(1j * 0.135, dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0, Ra=0.10))
    ca_errs = [
        float(abs(pogo_feed_admittance(1j * 0.135, dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=ca, Ra=0.10)) - Y_rt) / abs(Y_rt))
        for ca in ca_seq
    ]
    out["Ca_zero_limit_errs"] = ca_errs
    out["Ca_zero_limit_order"] = float(np.log10(ca_errs[0] / ca_errs[-1]) / 3.0)

    print(f"  [Exp 1] e022_parity_Q={out['e022_parity_Q']:.2e}, rigid_tee_dm={out['rigid_tee_parity_dm']:.2e}, "
          f"10cfg_feed_err={out['parity_10cfg_max_feed_err']:.2e}, 10cfg_pde_err={out['parity_10cfg_max_pde_err']:.2e}, "
          f"lyap_err={out['lyapunov_energy_err']:.2e}, rk2_m1={out['rk2_order_feed_passive_m1']:.3f}, "
          f"rk2_m2={out['rk2_order_feed_active_m2']:.3f}, tf_err={out['harmonic_tf_max_err']:.2e}", flush=True)
    return out


def make_figures(metrics: dict, sims: dict):
    """Generate 3 publication-grade 3-panel figures (zero backticks, clean non-overlapping layouts)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "legend.fontsize": 8.0, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150,
    })

    # =========================================================================
    # Figure 1: Passive Accumulator Anti-Resonance Window, Orifice Coalescence & Short-Line Ceiling
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)

    # Panel A: Deep-throttle long downcomer (psi=0.14, tau_u=18) Ca sweep + 3D anchors
    ax = axes[0]
    ca_pts = metrics["exp2_passive"]["long18_Ca_sweep"]
    cas = [d["Ca"] for d in ca_pts]
    als = [d["alpha"] for d in ca_pts]
    psi_eqs = [d["psi_eq_w0125"] for d in ca_pts]
    ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax.plot(cas, als, "o-", color="#1f77b4", lw=2.0, ms=6, label="Axisym 5% cav (R_a=0.15)")
    # Mark full 3D anchors (Ca=0 and tuned Ca=20, R_a=0.08)
    a3d_ca0 = metrics["exp2_passive"]["3d_anchors"]["long18_Ca0"]["alpha"]
    a3d_opt = metrics["exp2_passive"]["3d_anchors"]["long18_Ca20_R08"]["alpha"]
    ax.scatter([0.0, 20.0], [a3d_ca0, a3d_opt], s=85, marker="D", color="#d62728", zorder=5,
               label="Full 3D 48xs (Ca=0; Ca=20 R_a=0.08)")
    ca_res = pogo_passive_antiresonance_Ca(0.09, 18.0, 0.125)
    ax.axvline(ca_res, color="#2ca02c", ls=":", lw=1.5, label=f"C_a,res = {ca_res:.1f}")
    ax.axhspan(-0.045, 0.0, color="#2ca02c", alpha=0.07)
    ax.set_xlabel("Accumulator Capacitance C_a")
    ax.set_ylabel("Linear k=0 Growth Rate alpha")
    ax.set_title("(A) Deep-Throttle Long Downcomer (psi=0.14, tau_u=18)")
    ax.set_ylim(-0.028, 0.025)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=7.6)

    # Panel B: Orifice-Resistance Two-Branch Coalescence Optimum (Ca=20)
    ax = axes[1]
    ra_pts = metrics["exp2_passive"]["long18_Ra_sweep"]
    ras = [d["Ra"] for d in ra_pts]
    al_ra = [d["alpha_late"] for d in ra_pts]
    om_ra = [d["omega_late"] for d in ra_pts]
    ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax.axhline(metrics["exp2_passive"]["short_ref_psi065"]["alpha"], color="#9467bd", ls="-.", lw=1.3,
               label="Stiff pump psi=0.65 (4.6x head)")
    ax.plot(ras, al_ra, "s-", color="#d62728", lw=2.0, ms=6, label="Least-damped k=0 alpha (Ca=20)")
    ax.scatter([0.08], [a3d_opt], s=85, marker="D", color="#111111", zorder=6, label="Full 3D 48xs (R_a=0.08)")
    ax.axhspan(-0.035, 0.0, color="#2ca02c", alpha=0.07)
    ax.set_xlabel("Accumulator Orifice Resistance R_a")
    ax.set_ylabel("Least-Damped Growth Rate alpha (late win)")
    ax.set_title("(B) Orifice Coalescence Optimum (C_a=20, psi=0.14)")
    ax.set_ylim(-0.030, 0.018)
    ax2 = ax.twinx()
    ax2.plot(ras, om_ra, "^--", color="#ff7f0e", lw=1.4, ms=5, alpha=0.85, label="Branch freq omega")
    ax2.set_ylabel("Dominant Frequency omega", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    ax2.set_ylim(0.095, 0.148)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower right", framealpha=0.92)

    # Panel C: Short-Line Passive Impedance Ceiling (tau_u=1, psi=0.25) vs Long Downcomer
    ax = axes[2]
    sh_pts = metrics["exp2_passive"]["short_Ca_sweep"]
    sh_ca = [d["Ca"] for d in sh_pts]
    sh_al = [d["alpha"] for d in sh_pts]
    sh_pe = [d["psi_eq_w0135"] for d in sh_pts]
    ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax.plot(sh_ca, sh_al, "o-", color="#e377c2", lw=2.0, ms=6, label="Short line alpha (tau_u=1, R_a=0.25)")
    ax.scatter([0.0], [metrics["exp2_passive"]["3d_anchors"]["short_bare_025"]["alpha"]],
               s=80, marker="D", color="#d62728", zorder=5, label="Full 3D bare psi=0.25")
    ax.set_xlabel("Accumulator Capacitance C_a")
    ax.set_ylabel("Linear k=0 Growth Rate alpha")
    ax.set_title("(C) Short-Line Impedance Ceiling (tau_u=1, psi=0.25)")
    ax.set_ylim(-0.005, 0.013)
    ax3 = ax.twinx()
    ax3.plot(sh_ca, sh_pe, "v--", color="#17becf", lw=1.5, ms=5, label="Effective AC psi_eq(0.135)")
    ax3.axhline(0.25, color="#17becf", ls=":", lw=1.1, alpha=0.7)
    ax3.set_ylabel("Effective AC Stiffness psi_eq", color="#17becf")
    ax3.tick_params(axis="y", labelcolor="#17becf")
    ax3.set_ylim(0.10, 0.30)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax3.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", framealpha=0.92)

    fig.savefig(OUT_DIR / "fig_exp024_passive_accumulator.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # Figure 2: Active 2nd-Order Servo-Valve, Phase-Flip Cliff, Lead Rescue & Stroke Saturation
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)

    # Panel A: Servo-valve bandwidth sweep + Actuator-Lag Phase-Flip Cliff + Lead Rescue
    ax = axes[0]
    wv_pts = metrics["exp3_active"]["wv_sweep_Kd0"]
    wvs = [d["w_v"] for d in wv_pts]
    al_wv = [d["alpha"] for d in wv_pts]
    ld_pts = metrics["exp3_active"]["lead_rescue_Kd35"]
    wvs_l = [d["w_v"] for d in ld_pts]
    al_ld = [d["alpha"] for d in ld_pts]
    bare_al = metrics["exp2_passive"]["short_bare_psi025"]["alpha"]
    stiff_al = metrics["exp2_passive"]["short_ref_psi065"]["alpha"]

    ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax.axhline(bare_al, color="#7f7f7f", lw=1.2, ls=":", label=f"Bare psi=0.25 ({bare_al:+.4f})")
    ax.axhline(stiff_al, color="#9467bd", lw=1.2, ls="-.", label=f"Stiff psi=0.65 ({stiff_al:+.4f})")
    ax.plot(wvs, al_wv, "o-", color="#1f77b4", lw=2.0, ms=6, label="Active P-only (Kp=0.75, Kd=0)")
    ax.plot(wvs_l, al_ld, "s-", color="#2ca02c", lw=2.0, ms=6.5, label="Causal Lead Rescue (Kd=3.5)")
    a3d_act = metrics["exp3_active"]["3d_anchor_act_wv040"]["alpha"]
    ax.scatter([0.40], [a3d_act], s=90, marker="D", color="#d62728", zorder=6, label="Full 3D 48xs anchor")
    ax.set_xscale("log")
    ax.set_xlabel("Servo-Valve Bandwidth w_v (log scale)")
    ax.set_ylabel("Linear k=0 Growth Rate alpha")
    ax.set_title("(A) Servo-Valve Phase-Flip Cliff & Lead Rescue")
    ax.set_ylim(-0.060, 0.012)
    ax.legend(loc="lower right", framealpha=0.92, fontsize=7.4)

    # Panel B: Nonlinear Stroke-Saturation Cliff (Full 3D 48x14x40, bulk_k0 A0=0.14, t=160)
    ax = axes[1]
    nl_curves = [
        ("e3_3d_nl_short_bare_psi025_k0", "Bare psi=0.25 (erupts)", "#7f7f7f", "--"),
        ("e3_3d_nl_act_wv008_k0",         "Sluggish w_v=0.08 (phase-flip)", "#d62728", "-."),
        ("e3_3d_nl_act_um002_k0",         "Active u_max=0.02 (starved)", "#ff7f0e", ":"),
        ("e3_3d_nl_act_um005_k0",         "Active u_max=0.05", "#9467bd", "-"),
        ("e3_3d_nl_act_um015_k0",         "Active u_max=0.15 (quenched)", "#2ca02c", "-"),
    ]
    for sk, lab, col, ls in nl_curves:
        s = sims[sk]
        ax.plot(s["ts"], s["p_rms"], color=col, ls=ls, lw=1.8, label=lab)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Chamber p_rms (% of p_bar)")
    ax.set_title("(B) Full 3D Stroke-Saturation & Phase-Flip (A0=14%)")
    ax.set_xlim(0, 160)
    ax.set_ylim(0, max(20.0, float(np.max(sims["e3_3d_nl_act_wv008_k0"]["p_rms"])) * 1.12))
    ax.legend(loc="upper right", framealpha=0.92, fontsize=7.5)

    # Panel C: Simultaneous Multi-Mode Quench (k=0, 1T, 1R) & Grid/Limiter Invariance Bar Chart
    ax = axes[2]
    inv = metrics["exp3_active"]["grid_limiter_invariance"]
    cats = ["48xs VL\nBare", "48xs VL\nActive", "48xs vA\nBare", "48xs vA\nActive", "64xs VL\nBare", "64xs VL\nActive"]
    vals = [
        inv["48_vl_bare"]["alpha"], inv["48_vl_act"]["alpha"],
        inv["48_va_bare"]["alpha"], inv["48_va_act"]["alpha"],
        inv["64_vl_bare"]["alpha"], inv["64_vl_act"]["alpha"],
    ]
    cols = ["#d62728", "#2ca02c", "#e377c2", "#1f77b4", "#ff7f0e", "#17becf"]
    bars = ax.bar(range(len(cats)), vals, color=cols, alpha=0.88, edgecolor="#222222", lw=0.7)
    ax.axhline(0.0, color="#333333", lw=1.0)
    for idx, v in enumerate(vals):
        va = "bottom" if v >= 0 else "top"
        dy = 0.0012 if v >= 0 else -0.0012
        ax.text(idx, v + dy, f"{v:+.4f}", ha="center", va=va, fontsize=7.5, fontweight="bold")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylabel("Linear k=0 Growth Rate alpha")
    ax.set_title("(C) Grid (64xs) & Limiter (van Albada) Invariance")
    ax.set_ylim(-0.048, 0.012)

    fig.savefig(OUT_DIR / "fig_exp024_active_servo_valve.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # Figure 3: Full 3D Deep-Throttle Nonlinear Quench + 3-Seed t=200 Stochastic Resonance Collapse
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)

    # Panel A: Full 3D Deep-Throttle Long-Downcomer Nonlinear Bombs (psi=0.14, A0=0.14)
    ax = axes[0]
    p_curves = [
        ("e2_3d_nl_long18_Ca0_k0",        "Bare Ca=0 (k=0 shock)", "#d62728", "-"),
        ("e2_3d_nl_long18_Ca60_k0",       "Over-compliant Ca=60 (short-ckt)", "#ff7f0e", "--"),
        ("e2_3d_nl_long18_Ca20_nl_k0",    "Tuned Ca=20, Ra=0.08, Ra_nl=0.2 (k=0)", "#2ca02c", "-"),
        ("e2_3d_nl_long18_Ca20_nl_1T",    "Tuned Ca=20, Ra=0.08 (spin 1T)", "#1f77b4", "-."),
    ]
    for sk, lab, col, ls in p_curves:
        s = sims[sk]
        ax.plot(s["ts"], s["p_rms"], color=col, ls=ls, lw=1.8, label=lab)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Chamber p_rms (% of p_bar)")
    ax.set_title("(A) Full 3D Deep-Throttle Quench (psi=0.14, A0=14%)")
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 88)
    ax.legend(loc="upper left", framealpha=0.92, fontsize=7.4)

    # Panel B: Full 3D Stochastic Time Traces (seed 11, t=200, sigma=0.0040, beta_T=10)
    ax = axes[1]
    st_curves = [
        ("e4_stoch_long18_bare_sd11",  "Long bare psi=0.14 (sd11)", "#d62728", "-"),
        ("e4_stoch_short_bare_sd11",   "Short bare psi=0.25 (sd11)", "#ff7f0e", "--"),
        ("e4_stoch_long18_pass_sd11",  "Long passive Ca=20 psi=0.14", "#1f77b4", "-"),
        ("e4_stoch_short_act_sd11",    "Short active w_v=0.4 psi=0.25", "#2ca02c", "-"),
    ]
    for sk, lab, col, ls in st_curves:
        s = sims[sk]
        ax.plot(s["ts"], s["p_rms"], color=col, ls=ls, lw=1.4, alpha=0.90, label=lab)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Chamber p_rms (% of p_bar)")
    ax.set_title("(B) Full 3D Stochastic Ensembles (sigma=0.0040, sd11)")
    ax.set_xlim(0, 200)
    ax.legend(loc="upper left", framealpha=0.92, fontsize=7.5)

    # Panel C: 3-Seed Stationary Ensemble Summary (Total p_rms_late vs Mean-Removed k0_ac_rms)
    ax = axes[2]
    ens = metrics["exp4_stochastic"]["ensembles"]
    e_keys = ["long18_bare_psi014", "short_bare_psi025", "long18_pass_psi014", "short_act_psi025"]
    e_labs = ["Long Bare\npsi=0.14", "Short Bare\npsi=0.25", "Passive Acc\npsi=0.14", "Active Valve\npsi=0.25"]
    x = np.arange(len(e_keys))
    w = 0.34
    tot_m = [ens[k]["p_rms_late_mean"] for k in e_keys]
    tot_s = [ens[k]["p_rms_late_std"] for k in e_keys]
    k0_m = [ens[k]["k0_ac_rms_mean"] for k in e_keys]
    k0_s = [ens[k]["k0_ac_rms_std"] for k in e_keys]
    ax.bar(x - w / 2, tot_m, w, yerr=tot_s, capsize=4, color="#1f77b4", alpha=0.88, edgecolor="#222", lw=0.7, label="Total p_rms_late (%)")
    ax.bar(x + w / 2, k0_m, w, yerr=k0_s, capsize=4, color="#ff7f0e", alpha=0.88, edgecolor="#222", lw=0.7, label="Mean-removed k0_ac (%)")
    ax.axhline(5.55, color="#9467bd", ls="-.", lw=1.3, label="Entry 022 psi=0.65 ref (5.55%)")
    for idx in range(len(e_keys)):
        ax.text(x[idx] - w / 2, tot_m[idx] + tot_s[idx] + 0.4, f"{tot_m[idx]:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(e_labs, fontsize=8.0)
    ax.set_ylabel("Late Stationary Amplitude (% of p_bar)")
    ax.set_title("(C) 3-Seed t=200 Stochastic Floor Collapse")
    ax.set_ylim(0, max(tot_m[i] + tot_s[i] for i in range(len(e_keys))) * 1.24)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=7.5)

    fig.savefig(OUT_DIR / "fig_exp024_3d_nonlinear_stochastic.png", dpi=150)
    plt.close(fig)


def main():
    t0_wall = time.time()
    print(f"=== Entry 024: Feed-Line Accumulator & Active Servo-Valve Pogo Suppressor ===", flush=True)
    print(f"KERNEL_SHA={get_kernel_sha()}, SCRIPT_SHA={get_script_sha()}", flush=True)

    # =========================================================================
    # Exp 1: Mathematical & Numerical Verification Suite
    # =========================================================================
    exp1 = run_exp1_verification()

    # =========================================================================
    # Relax 5 Matched Converged Axisymmetric 11-Equation Smooth-Bell Bases
    # =========================================================================
    base_specs = {
        "hot48_gate_vl":      dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, limiter="van_leer")),
        "hot48_gate_va":      dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, limiter="van_albada")),
        "hot64_gate_vl":      dict(nx=64, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, limiter="van_leer")),
        "hot48_gate_bT10_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, beta_T=10.0, limiter="van_leer")),
        "hot48_gate_tT150_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=1.50, heatup_gate=1, beta_u=15.0, limiter="van_leer")),
    }
    print(f"[Bases] Relaxing {len(base_specs)} matched global-dt 11-eq axisymmetric bases...", flush=True)
    bases: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for k, b in ex.map(_run_base_job, list(base_specs.items())):
            bases[k] = b
            print(f"  base {k:20s}: rhs={b['rhs_max']:.2e}, x_f={b['x_f']:.4f}, p_ch={b['p_ch_mean']:.4f}, Z_ch={b['Z_ch']:.4f}", flush=True)

    # Coupled-path Brownian increments (t=4.0, dt_f=2.5e-4 vs dt_c=5.0e-4)
    rng_cp = np.random.default_rng(2024024)
    n_cp_f = int(round(4.0 / 2.5e-4))
    dW_f = rng_cp.standard_normal((n_cp_f, 6)) * np.sqrt(2.5e-4)
    dW_c = dW_f.reshape(-1, 2, 6).sum(axis=1)

    sim_jobs: list[tuple[str, dict, np.ndarray | None, dict]] = []

    def add_axi(name: str, base_key: str, cfg: dict):
        b = bases[base_key]
        full_cfg = dict(nx=b["nx"], nr=b["nr"], nth=1, sp_override=b["sp"], cav_spec=CAV_AXI_5PCT,
                        init_type="bulk_k0", A0=1e-3, t_end=160.0, dt_samp=0.25)
        full_cfg.update(cfg)
        sim_jobs.append((name, full_cfg, b["P_axi"], {"base": base_key, "dim": "axi"}))

    def add_3d(name: str, base_key: str, cfg: dict, extra_tag: dict | None = None):
        b = bases[base_key]
        full_cfg = dict(nx=b["nx"], nr=b["nr"], nth=40, sp_override=b["sp"], n_baffles=5, cav_spec=CAV_5PCT_RET,
                        t_end=160.0, dt_samp=0.25)
        full_cfg.update(cfg)
        ex = {"base": base_key, "dim": "3d"}
        if extra_tag:
            ex.update(extra_tag)
        sim_jobs.append((name, full_cfg, b["P_axi"], ex))

    # =========================================================================
    # Axisymmetric 5%-Cavity Dense Parameter Maps (44 runs, ~70s total on 12 cores)
    # =========================================================================
    add_axi("axi_drift_48vl", "hot48_gate_vl", dict(init_type="none", A0=0.0, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_axi("axi_drift_48va", "hot48_gate_va", dict(init_type="none", A0=0.0, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_axi("axi_drift_64vl", "hot64_gate_vl", dict(init_type="none", A0=0.0, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))

    # Exp 2A/2B: Short-line references + Short-line Passive Impedance Ceiling (psi=0.25, tau_u=1, tau_d=1)
    add_axi("axi_short_bare_025", "hot48_gate_vl", dict(feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_axi("axi_short_bare_065", "hot48_gate_vl", dict(feed_cfg=dict(feed_mode=0, psi=0.65, tau_inj=1.0)))
    for ca in (4.0, 8.0, 12.0, 24.0, 60.0):
        add_axi(f"axi_short_Ca{int(ca):02d}_R25", "hot48_gate_vl",
                dict(feed_cfg=dict(feed_mode=1, psi_u=0.15, psi_d=0.10, tau_u=1.0, tau_d=1.0, Ca=ca, Ra=0.25)))
    add_axi("axi_short_Ca12_R05", "hot48_gate_vl",
            dict(feed_cfg=dict(feed_mode=1, psi_u=0.15, psi_d=0.10, tau_u=1.0, tau_d=1.0, Ca=12.0, Ra=0.05)))

    # Exp 2C: Deep-Throttle Long Downcomer Ca sweep (psi=0.14: psi_u=0.09, psi_d=0.05, tau_u=18, tau_d=1, Ra=0.15)
    for ca in (0.0, 6.0, 12.0, 16.0, 20.0, 24.0, 30.0, 40.0, 60.0):
        add_axi(f"axi_long18_Ca{int(ca):02d}_R15", "hot48_gate_vl",
                dict(feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=ca, Ra=0.15)))

    # Exp 2D: Orifice-Resistance Branch-Coalescence Sweep at Ca=20 (Ra=0.00..0.80)
    for ra in (0.00, 0.02, 0.05, 0.08, 0.10, 0.30, 0.80):
        rtag = f"{int(round(ra * 100)):02d}"
        add_axi(f"axi_long18_Ca20_R{rtag}", "hot48_gate_vl",
                dict(feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=ra)))

    # Exp 3A: Active 2nd-Order Servo-Valve Bandwidth Sweep (Kp=0.75, Kd=0, zeta_v=0.4, u_max=0.30)
    for wv in (2.00, 0.80, 0.40, 0.25, 0.18, 0.15, 0.12, 0.10, 0.08):
        wtag = f"{int(round(wv * 100)):03d}"
        add_axi(f"axi_act_wv{wtag}_Kd0", "hot48_gate_vl",
                dict(feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=wv, zeta_v=0.4, u_max=0.30)))

    # Exp 3B: Causal Derivative-Lead Rescue (Kd=3.5, tau_df=0.5) on sluggish valves
    for wv in (0.18, 0.15, 0.12, 0.10):
        wtag = f"{int(round(wv * 100)):03d}"
        add_axi(f"axi_act_wv{wtag}_Kd35", "hot48_gate_vl",
                dict(feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=3.5, tau_df=0.5, w_v=wv, zeta_v=0.4, u_max=0.30)))

    # Exp 3D: Grid (64xs) & Limiter (van_albada) Invariance (both Active and Passive!)
    for bkey, btag in [("hot48_gate_va", "48_va"), ("hot64_gate_vl", "64_vl")]:
        add_axi(f"axi_inv_{btag}_bare", bkey, dict(feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
        add_axi(f"axi_inv_{btag}_act",  bkey, dict(feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.30)))
        add_axi(f"axi_inv_{btag}_pass0", bkey, dict(feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0, Ra=0.10)))
        add_axi(f"axi_inv_{btag}_pass20", bkey, dict(feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08)))

    # =========================================================================
    # Full 3D (48x14x40, 5 Baffles + 5+1 Discrete Cavities) Headline Suite
    # =========================================================================
    # 3D Linear k=0 Cross-Checks (4 runs + 1 drift control = 5 runs, t=160)
    add_3d("e2_3d_drift_025", "hot48_gate_vl", dict(init_type="none", A0=0.0, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_3d("e2_3d_lin_short_bare_025", "hot48_gate_vl", dict(init_type="bulk_k0", A0=1e-3, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_3d("e2_3d_lin_long18_Ca0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=1e-3, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0, Ra=0.08)))
    add_3d("e2_3d_lin_long18_Ca20_R08", "hot48_gate_vl", dict(init_type="bulk_k0", A0=1e-3, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08)))
    add_3d("e3_3d_lin_act_wv040", "hot48_gate_vl", dict(init_type="bulk_k0", A0=1e-3, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.30)))

    # 3D Nonlinear Multi-Mode & Deep-Throttle Shocks (A0=0.14, t=160; 13 runs)
    add_3d("e2_3d_nl_long18_Ca0_k0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0, Ra=0.08)))
    add_3d("e2_3d_nl_long18_Ca20_nl_k0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20)))
    add_3d("e2_3d_nl_long18_Ca60_k0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=60.0, Ra=0.15)))
    add_3d("e2_3d_nl_long18_Ca20_nl_1T", "hot48_gate_vl", dict(init_type="spin_1T", A0=0.14, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20)))

    add_3d("e3_3d_nl_short_bare_psi025_k0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_3d("e3_3d_nl_act_um002_k0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.02)))
    add_3d("e3_3d_nl_act_um005_k0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.05)))
    add_3d("e3_3d_nl_act_um015_k0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.15)))
    add_3d("e3_3d_nl_act_wv008_k0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.08, zeta_v=0.4, u_max=0.15)))
    add_3d("e3_3d_nl_act_um015_1T", "hot48_gate_vl", dict(init_type="spin_1T", A0=0.14, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.15)))
    add_3d("e3_3d_nl_act_um015_1R", "hot48_gate_vl", dict(init_type="mode_1R", A0=0.14, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.15)))
    add_3d("e3_3d_nl_tT150_bare_k0", "hot48_gate_tT150_vl", dict(init_type="bulk_k0", A0=0.14, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_3d("e3_3d_nl_tT150_act_k0", "hot48_gate_tT150_vl", dict(init_type="bulk_k0", A0=0.14, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.20)))

    # Exp 4A: Coupled-Path Brownian dt-Invariance (t=4.0, Active + Passive = 4 fast 3D runs)
    add_3d("e4_cp_act_fine", "hot48_gate_bT10_vl",
           dict(init_type="none", A0=0.0, t_end=4.0, dt_samp=0.10, fixed_dt=2.5e-4,
                feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.20),
                noise_spec=dict(sigma=0.0020, dW_seq=dW_f)), {"cp": "act_fine"})
    add_3d("e4_cp_act_coarse", "hot48_gate_bT10_vl",
           dict(init_type="none", A0=0.0, t_end=4.0, dt_samp=0.10, fixed_dt=5.0e-4,
                feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.20),
                noise_spec=dict(sigma=0.0020, dW_seq=dW_c)), {"cp": "act_coarse"})
    add_3d("e4_cp_pass_fine", "hot48_gate_bT10_vl",
           dict(init_type="none", A0=0.0, t_end=4.0, dt_samp=0.10, fixed_dt=2.5e-4,
                feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20),
                noise_spec=dict(sigma=0.0020, dW_seq=dW_f)), {"cp": "pass_fine"})
    add_3d("e4_cp_pass_coarse", "hot48_gate_bT10_vl",
           dict(init_type="none", A0=0.0, t_end=4.0, dt_samp=0.10, fixed_dt=5.0e-4,
                feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20),
                noise_spec=dict(sigma=0.0020, dW_seq=dW_c)), {"cp": "pass_coarse"})

    # Exp 4B: 3-Seed t=200 Full 3D Stationary Stochastic Ensembles (sigma=0.0040, beta_T=10; 12 runs)
    for sd in (11, 22, 33):
        add_3d(f"e4_stoch_short_bare_sd{sd}", "hot48_gate_bT10_vl",
               dict(init_type="none", A0=0.0, t_end=200.0, dt_samp=0.25,
                    feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0),
                    noise_spec=dict(sigma=0.0040, seed=sd)))
        add_3d(f"e4_stoch_short_act_sd{sd}", "hot48_gate_bT10_vl",
               dict(init_type="none", A0=0.0, t_end=200.0, dt_samp=0.25,
                    feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.20),
                    noise_spec=dict(sigma=0.0040, seed=sd)))
        add_3d(f"e4_stoch_long18_bare_sd{sd}", "hot48_gate_bT10_vl",
               dict(init_type="none", A0=0.0, t_end=200.0, dt_samp=0.25,
                    feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0, Ra=0.08),
                    noise_spec=dict(sigma=0.0040, seed=sd)))
        add_3d(f"e4_stoch_long18_pass_sd{sd}", "hot48_gate_bT10_vl",
               dict(init_type="none", A0=0.0, t_end=200.0, dt_samp=0.25,
                    feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20),
                    noise_spec=dict(sigma=0.0040, seed=sd)))

    # Sort heaviest first (nth * nx * t_end) for optimal 12-core load balancing
    sim_jobs.sort(key=lambda j: int(j[1]["nth"]) * int(j[1]["nx"]) * float(j[1]["t_end"]), reverse=True)

    print(f"[Runner] Dispatching {len(sim_jobs)} simulations across 12 workers (heaviest first)...", flush=True)
    sims: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(_run_sim_job, j): j[0] for j in sim_jobs}
        done_n = 0
        for f in as_completed(futs):
            nm, r = f.result()
            sims[nm] = r
            done_n += 1
            print(f"  [{done_n:2d}/{len(sim_jobs)}] {nm:32s}: p_late={r['p_rms_late']:6.2f}%, "
                  f"k0_ac={r['k0_ac_rms_pct']:5.2f}%, p_pk={r['p_rms_peak']:6.2f}%, "
                  f"u_pk={r['u_act_peak']:.3f} (elapsed {time.time() - t0_wall:5.0f}s)", flush=True)

    # =========================================================================
    # Assemble Deterministic Metrics JSON (zero wall_s, allow_nan=False)
    # =========================================================================
    def _fit_axi(sim_key: str, drift_key: str = "axi_drift_48vl") -> dict:
        s = sims[sim_key]; d = sims[drift_key]
        y_rel = (s["p_mean"] - d["p_mean"]) / P_BAR
        return fit_k0_multiwindow(s["ts"], y_rel)

    def _fit_3d(sim_key: str) -> dict:
        # Fit offset-aware perturbation directly around initial base pressure (avoids subtracting
        # bare psi=0.25 baffle-wake growth from stabilized active/passive 3D runs!)
        s = sims[sim_key]
        y_rel = (s["p_mean"] - s["p_mean"][0]) / P_BAR
        return fit_k0_multiwindow(s["ts"], y_rel)

    # Exp 2 metrics
    long18_ca_sweep = []
    for ca in (0.0, 6.0, 12.0, 16.0, 20.0, 24.0, 30.0, 40.0, 60.0):
        fc = dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=ca, Ra=0.15)
        f = _fit_axi(f"axi_long18_Ca{int(ca):02d}_R15")
        f["Ca"] = ca
        f["psi_eq_w0125"] = pogo_effective_psi(0.125, fc)
        long18_ca_sweep.append(f)

    long18_ra_sweep = []
    for ra in (0.00, 0.02, 0.05, 0.08, 0.10, 0.15, 0.30, 0.80):
        rtag = f"{int(round(ra * 100)):02d}"
        sk = f"axi_long18_Ca20_R{rtag}"
        fc = dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=ra)
        f = _fit_axi(sk)
        f["Ra"] = ra
        f["psi_eq_w0125"] = pogo_effective_psi(0.125, fc)
        long18_ra_sweep.append(f)

    short_ca_sweep = []
    for ca, sk, ra_v in [
        (0.0, "axi_short_bare_025", 0.25),
        (4.0, "axi_short_Ca04_R25", 0.25),
        (8.0, "axi_short_Ca08_R25", 0.25),
        (12.0, "axi_short_Ca12_R25", 0.25),
        (24.0, "axi_short_Ca24_R25", 0.25),
        (60.0, "axi_short_Ca60_R25", 0.25),
    ]:
        fc = dict(feed_mode=1, psi_u=0.15, psi_d=0.10, tau_u=1.0, tau_d=1.0, Ca=ca, Ra=ra_v)
        f = _fit_axi(sk)
        f["Ca"] = ca; f["Ra"] = ra_v
        f["psi_eq_w0135"] = pogo_effective_psi(0.135, fc)
        short_ca_sweep.append(f)

    def _nl_summary(sk: str) -> dict:
        s = sims[sk]
        return {
            "p_rms_late": s["p_rms_late"], "p_rms_peak": s["p_rms_peak"], "p_end": s["p_end"],
            "p_max_global": s["p_max_global"], "p_mean_dc_pct": s["p_mean_dc_pct"],
            "k0_ac_rms_pct": s["k0_ac_rms_pct"], "k0_share_pct": s["k0_share_pct"],
            "a1T_late_pct": s["a1T_late_pct"], "a1R_late_pct": s["a1R_late_pct"],
            "m_inj_rms_pct": s["m_inj_rms_pct"],
            "dp_a_peak": s["dp_a_peak"], "u_act_peak": s["u_act_peak"],
            "u_act_rms_tot": s["u_act_rms_tot"], "u_act_rms_late": s["u_act_rms_late"],
            "sat_duty_pct": s["sat_duty_pct"],
        }

    exp2 = {
        "axi_drift_max_dp": float(np.max(np.abs(sims["axi_drift_48vl"]["p_mean"] - sims["axi_drift_48vl"]["p_mean"][0])) / P_BAR),
        "3d_drift_max_dp": float(np.max(np.abs(sims["e2_3d_drift_025"]["p_mean"] - sims["e2_3d_drift_025"]["p_mean"][0])) / P_BAR),
        "short_bare_psi025": _fit_axi("axi_short_bare_025"),
        "short_ref_psi065": _fit_axi("axi_short_bare_065"),
        "short_Ca12_R05_edge": _fit_axi("axi_short_Ca12_R05"),
        "short_Ca_sweep": short_ca_sweep,
        "long18_Ca_res_analytic": pogo_passive_antiresonance_Ca(0.09, 18.0, 0.125),
        "long18_Ca_sweep": long18_ca_sweep,
        "long18_Ra_sweep": long18_ra_sweep,
        "3d_anchors": {
            "drift_025": _fit_3d("e2_3d_drift_025"),
            "short_bare_025": _fit_3d("e2_3d_lin_short_bare_025"),
            "long18_Ca0": _fit_3d("e2_3d_lin_long18_Ca0"),
            "long18_Ca20_R08": _fit_3d("e2_3d_lin_long18_Ca20_R08"),
        },
        "3d_nonlinear_deep_throttle": {
            "Ca0_k0": _nl_summary("e2_3d_nl_long18_Ca0_k0"),
            "Ca20_nl_k0": _nl_summary("e2_3d_nl_long18_Ca20_nl_k0"),
            "Ca60_k0": _nl_summary("e2_3d_nl_long18_Ca60_k0"),
            "Ca20_nl_1T": _nl_summary("e2_3d_nl_long18_Ca20_nl_1T"),
        },
    }

    # Exp 3 metrics
    wv_sweep = []
    for wv in (2.00, 0.80, 0.40, 0.25, 0.18, 0.15, 0.12, 0.10, 0.08):
        wtag = f"{int(round(wv * 100)):03d}"
        fc = dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=wv, zeta_v=0.4, u_max=0.30)
        f = _fit_axi(f"axi_act_wv{wtag}_Kd0")
        f["w_v"] = wv
        f["psi_eq_w0135"] = pogo_effective_psi(0.135, fc)
        wv_sweep.append(f)

    lead_sweep = []
    for wv in (0.18, 0.15, 0.12, 0.10):
        wtag = f"{int(round(wv * 100)):03d}"
        fc = dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=3.5, tau_df=0.5, w_v=wv, zeta_v=0.4, u_max=0.30)
        f = _fit_axi(f"axi_act_wv{wtag}_Kd35")
        f["w_v"] = wv
        f["psi_eq_w0135"] = pogo_effective_psi(0.135, fc)
        lead_sweep.append(f)

    exp3 = {
        "wv_sweep_Kd0": wv_sweep,
        "lead_rescue_Kd35": lead_sweep,
        "3d_anchor_act_wv040": _fit_3d("e3_3d_lin_act_wv040"),
        "3d_nonlinear_short_line": {
            "bare_k0": _nl_summary("e3_3d_nl_short_bare_psi025_k0"),
            "act_um002_k0": _nl_summary("e3_3d_nl_act_um002_k0"),
            "act_um005_k0": _nl_summary("e3_3d_nl_act_um005_k0"),
            "act_um015_k0": _nl_summary("e3_3d_nl_act_um015_k0"),
            "act_wv008_k0": _nl_summary("e3_3d_nl_act_wv008_k0"),
            "act_um015_1T": _nl_summary("e3_3d_nl_act_um015_1T"),
            "act_um015_1R": _nl_summary("e3_3d_nl_act_um015_1R"),
            "tT150_bare_k0": _nl_summary("e3_3d_nl_tT150_bare_k0"),
            "tT150_act_k0": _nl_summary("e3_3d_nl_tT150_act_k0"),
        },
        "grid_limiter_invariance": {
            "48_vl_bare": _fit_axi("axi_short_bare_025", "axi_drift_48vl"),
            "48_vl_act": _fit_axi("axi_act_wv040_Kd0", "axi_drift_48vl"),
            "48_vl_pass0": _fit_axi("axi_long18_Ca00_R15", "axi_drift_48vl"),
            "48_vl_pass20": _fit_axi("axi_long18_Ca20_R08", "axi_drift_48vl"),
            "48_va_bare": _fit_axi("axi_inv_48_va_bare", "axi_drift_48va"),
            "48_va_act": _fit_axi("axi_inv_48_va_act", "axi_drift_48va"),
            "48_va_pass0": _fit_axi("axi_inv_48_va_pass0", "axi_drift_48va"),
            "48_va_pass20": _fit_axi("axi_inv_48_va_pass20", "axi_drift_48va"),
            "64_vl_bare": _fit_axi("axi_inv_64_vl_bare", "axi_drift_64vl"),
            "64_vl_act": _fit_axi("axi_inv_64_vl_act", "axi_drift_64vl"),
            "64_vl_pass0": _fit_axi("axi_inv_64_vl_pass0", "axi_drift_64vl"),
            "64_vl_pass20": _fit_axi("axi_inv_64_vl_pass20", "axi_drift_64vl"),
        },
    }

    # Exp 4 metrics
    def _cp_err(kf: str, kc: str) -> dict:
        sf, sc = sims[kf], sims[kc]
        return {
            "rel_L2_p_rms": float(np.linalg.norm(sf["p_rms"] - sc["p_rms"]) / max(np.linalg.norm(sf["p_rms"]), 1e-12)),
            "rel_end": float(abs(sf["p_end"] - sc["p_end"]) / max(sf["p_end"], 1e-12)),
            "p_end_fine": sf["p_end"], "p_end_coarse": sc["p_end"],
        }

    ens_out = {}
    for ek, pref in [
        ("short_bare_psi025", "e4_stoch_short_bare"),
        ("short_act_psi025", "e4_stoch_short_act"),
        ("long18_bare_psi014", "e4_stoch_long18_bare"),
        ("long18_pass_psi014", "e4_stoch_long18_pass"),
    ]:
        seeds_d = {}
        p_lates, k0_acs, k0_shs, dc_shs, u_rmss, u_pks, sat_ds, dpa_pks = [], [], [], [], [], [], [], []
        for sd in (11, 22, 33):
            s = sims[f"{pref}_sd{sd}"]
            seeds_d[f"sd{sd}"] = _nl_summary(f"{pref}_sd{sd}")
            p_lates.append(s["p_rms_late"]); k0_acs.append(s["k0_ac_rms_pct"])
            k0_shs.append(s["k0_share_pct"]); dc_shs.append(s["p_mean_dc_pct"])
            u_rmss.append(s["u_act_rms_late"]); u_pks.append(s["u_act_peak"])
            sat_ds.append(s["sat_duty_pct"]); dpa_pks.append(s["dp_a_peak"])
        ens_out[ek] = {
            "seeds": seeds_d,
            "p_rms_late_mean": float(np.mean(p_lates)), "p_rms_late_std": float(np.std(p_lates)),
            "k0_ac_rms_mean": float(np.mean(k0_acs)), "k0_ac_rms_std": float(np.std(k0_acs)),
            "k0_share_mean": float(np.mean(k0_shs)),
            "p_mean_dc_mean": float(np.mean(dc_shs)),
            "u_act_rms_mean": float(np.mean(u_rmss)), "u_act_peak_max": float(np.max(u_pks)),
            "sat_duty_mean": float(np.mean(sat_ds)), "dp_a_peak_max": float(np.max(dpa_pks)),
        }

    exp4 = {
        "coupled_path_active": _cp_err("e4_cp_act_fine", "e4_cp_act_coarse"),
        "coupled_path_passive": _cp_err("e4_cp_pass_fine", "e4_cp_pass_coarse"),
        "ensembles": ens_out,
        "active_vs_bare_ratio": float(ens_out["short_bare_psi025"]["p_rms_late_mean"] / max(ens_out["short_act_psi025"]["p_rms_late_mean"], 1e-12)),
        "passive_vs_bare_ratio": float(ens_out["long18_bare_psi014"]["p_rms_late_mean"] / max(ens_out["long18_pass_psi014"]["p_rms_late_mean"], 1e-12)),
    }

    metrics = {
        "meta": {
            "entry": "024",
            "kernel_sha": get_kernel_sha(),
            "script_sha": get_script_sha(),
            "n_bases": len(bases),
            "n_sims": len(sims),
            "bases_summary": {
                k: {kk: b[kk] for kk in ("nx", "nr", "rhs_max", "x_f", "n90", "x_boil", "p_ch_mean", "T_core_end", "Z_ch")}
                for k, b in sorted(bases.items())
            },
        },
        "exp1_verification": exp1,
        "exp2_passive": exp2,
        "exp3_active": exp3,
        "exp4_stochastic": exp4,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m_path = OUT_DIR / "exp024_metrics.json"
    with open(m_path, "w") as f:
        json.dump(metrics, f, indent=2, sort_keys=True, allow_nan=False)

    make_figures(metrics, sims)
    m_sha = hashlib.sha256(m_path.read_bytes()).hexdigest()
    print(f"\n=== Entry 024 COMPLETE in {time.time() - t0_wall:.1f}s ===", flush=True)
    print(f"Metrics written: {m_path} (SHA-256: {m_sha})", flush=True)
    print(f"Exp 4 ratios: active_vs_bare={exp4['active_vs_bare_ratio']:.2f}x, passive_vs_bare={exp4['passive_vs_bare_ratio']:.2f}x", flush=True)


if __name__ == "__main__":
    main()
