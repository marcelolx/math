"""Entry 024 (Hardened per Peer Review #21): Passive & Active Feed-Line Accumulator
(Pogo Suppressor) for Thermal-Preheating k=0 Chugging & Stochastic Resonance in the
11-Equation 3D Non-Isothermal Spray Combustor.

Hardens all 25 Peer Review #21 checklist items (C1-C3, M1-M10, m1-m10):
  - C1: Retracts the false "Exact Passive Impedance Magnitude Ceiling" and replaces it
        with the phase criterion arg Z_eff(i*omega_k0), adding the full psi_u/psi_d =
        0.22/0.03 short-line sweep (C_a in {4,8,12,20} x R_a in {0,0.05,0.10,0.25})
        plus a full 3D 48x14x40 short-line passive anchor.
  - C2: Upgrades all linear fits to model-order-selected 3-pair (order-6) Matrix-Pencil
        (R^2 >= 0.9999) on t=240 axisymmetric maps and like-for-like 3D anchors,
        establishing a broad R_a = 0.08-0.10 damping plateau (-0.0221 to -0.0223) via
        two-branch frequency approach (retiring "coalescence at 0.05" / "EP analogue").
  - C3/M1/M8/M9: Replaces unmatched Entry 022 psi=0.65 comparisons with matched
        common-random-number psi=0.65 stationary references inside Entry 024's exact
        harness (block-size-independent per-step RNG cursor), adds 40-unit time-bin
        growth diagnostics exposing non-stationary bare transients & check-valve
        closure / peak m_inj/M_c / p_max validity limits, runs 8-seed axisymmetric
        and 4-seed full-3D ensembles with ddof=1 sample std, paired t/Wilcoxon and
        unpaired Welch p-values, and verifies forcing-limited w_v=0.25 / K_p=0.90.
  - M2: Replaces static CACHE_SIM_TAG with automatic inspect.getsource hashing of all
        physics & imported helper functions, caching raw traces only and recomputing
        every derived metric cleanly.
  - M3: Fixes K_d=3.5 linear rates via 3-pair MP (confirming w_v=0.10 stabilized at
        -0.0011 and revealing the 2nd low-frequency branch), plus fast-valve spillover
        (w_v=0.40, 2.00) and 8-seed stochastic spillover checks.
  - M4/M5: Distinguishes command saturation (u_cmd clipped, reporting u_act overshoot)
        from a true mechanical hard stop (f_hard_stop=1, full 3D & t=320 axi checks),
        and extends um002 and Ca20_nl to t=240 (3D) / t=320 (axi) confirming monotone
        slow decay rather than a stalled limit cycle.
  - M6: Reconciles Entry 024 (tau_inj=1.0) vs Entry 022 (TAU_INJ_DEF=0.35) directly in
        axisymmetric and full 3D.
  - M7/m4/m5/m9: Completes nonlinear orifice/port-drag stiffness guard (0/576 unstable
        states), NULL-guards cavities in RK2, resets last_u_sat in compute_rhs, gives
        1st-order tau_act its own parameter, and adds an independent equation-level
        finite-difference Jacobian transfer-function + 2000-state passivity verifier.
  - M10/m1/m2/m3/m10: Adds matched bare 3D 1T/1R controls (isolating baffles+cavities
        for 1T/1R vs active valve for seeded k=0), fixes norm_1R (* nth), computes
        p_mean_dc_pct against unperturbed base pressure, and reports both mean-of-ratios
        and ratio-of-means for k0_share.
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
from scipy.optimize import least_squares
from scipy.special import jv, jvp
from scipy.stats import ttest_rel, ttest_ind, wilcoxon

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
M_C_DEF = e22.M_C_DEF      # 0.12
RE_DEF = e22.RE_DEF        # 2000.0
TAU_INJ_DEF = e22.TAU_INJ_DEF  # 0.35 (Entry 022 nominal manifold inertance)
S11, S21, S31, S02 = e22.S11, e22.S21, e22.S31, e22.S02
NI_DEF = e22.NI_DEF

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
CACHE_DIR = Path.home() / ".cache" / "marcelolx-math" / "exp024"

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


def simulate_3d_pogo_raw(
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
    """Run 3D/axi 11-eq + 6-state feed simulation and return RAW traces only (no derived stats cached)."""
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
    feed_diag = np.zeros(6, dtype=np.float64)  # [max|u_act|, max|dp_a|, int(u_eff^2 dt), sat_t, cv_closed_t, max(m_inj/M_c)]
    max_cons = np.zeros(3, dtype=np.float64)
    cum_open_flux = np.zeros(2, dtype=np.float64)
    min_species = 1e9

    rng = np.random.default_rng(int(noise_spec.get("seed", 0))) if has_noise else None
    dW_seq = noise_spec.get("dW_seq", None) if has_noise else None
    dW_ptr = 0
    # Persistent block-size-independent normal buffer (zero discarded normals across sample boundaries!)
    xi_buf = np.empty((0, 6), dtype=np.float64)
    xi_ptr = 0

    c1_b = j1_3d * np.cos(th_3d)
    s1_b = j1_3d * np.sin(th_3d)
    norm_1T = float(np.sum((c1_b ** 2) * w_ch))
    # Exact 3D Parseval normalization for axisymmetric j02_3d (must include * nth because w_ch is (nx_ch, nr, 1)!)
    norm_1R = float(np.sum((j02_3d ** 2) * w_ch)) * nth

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
                if xi_ptr >= len(xi_buf):
                    xi_buf = np.ascontiguousarray(rng.standard_normal((2048, 6)), dtype=np.float64)
                    xi_ptr = 0
                avail = len(xi_buf) - xi_ptr
                xi_blk = np.ascontiguousarray(xi_buf[xi_ptr:xi_ptr + avail], dtype=np.float64)
                n_done, t, min_species, ds = kern.advance_block(
                    Q, feed_state, t, te, fdt, avail, xi_blk, False, None, max_cons, min_species, cum_open_flux, feed_diag
                )
                xi_ptr += n_done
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
    return {
        "ts": np.array(ts, dtype=np.float64),
        "p_mean": np.array(p_means, dtype=np.float64),
        "p_base_mean": p_base_mean,
        "p_rms": np.array(p_rmss, dtype=np.float64),
        "c1": np.array(c1s, dtype=np.float64),
        "s1": np.array(s1s, dtype=np.float64),
        "a1R": np.array(a1Rs, dtype=np.float64),
        "m_inj": np.array(m_injs, dtype=np.float64),
        "dp_a": np.array(dp_as, dtype=np.float64),
        "u_act": np.array(u_acts, dtype=np.float64),
        "p_max_global": p_max_global,
        "feed_diag": feed_diag.copy(),
        "t_final": float(t),
        "n_steps": int(n_steps),
        "dt_mean": float(dt_sum / max(n_steps, 1)),
    }


def get_physics_cache_sha() -> str:
    """Automatic live SHA-256 of kernel + all simulation and imported helper functions (fixes M2)."""
    h = hashlib.sha256()
    h.update(get_kernel_sha().encode())
    for fn in (
        simulate_3d_pogo_raw, build_cavities, build_baffle_masks, build_noise_basis,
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
    raw = simulate_3d_pogo_raw(**cfg, prim_base=prim_base)
    with open(kp, "wb") as f:
        pickle.dump(raw, f)
    return name, raw


def summarize_raw_trace(raw: dict, t_late_override: float | None = None) -> dict:
    """Recompute ALL derived statistics freshly from raw simulation traces (never cached stale)."""
    ts = raw["ts"]
    pm = raw["p_mean"]
    p_base0 = float(raw["p_base_mean"])
    pr = raw["p_rms"]
    c1 = raw["c1"]; s1 = raw["s1"]; a1R = raw["a1R"]
    mi = raw["m_inj"]; ua = raw["u_act"]
    fd = raw["feed_diag"]
    t_end = float(raw["t_final"])

    t_late = float(t_late_override) if t_late_override is not None else max(0.60 * t_end, t_end - 80.0)
    lm = ts >= t_late
    p_rms_late = float(np.sqrt(np.mean(pr[lm] ** 2)))
    p_rms_mean_late = float(np.mean(pr[lm]))
    p_rms_peak = float(np.max(pr))
    dp_mean_late = (pm[lm] - p_base0) / P_BAR * 100.0
    p_mean_dc_pct = float(np.mean(dp_mean_late))
    k0_ac_rms_pct = float(np.std(dp_mean_late))
    k0_share_pct = float((k0_ac_rms_pct ** 2) / max(p_rms_late ** 2, 1e-15) * 100.0)
    a1T_late_pct = float(np.sqrt(np.mean(c1[lm] ** 2 + s1[lm] ** 2)) * 100.0)
    a1R_late_pct = float(np.sqrt(np.mean(a1R[lm] ** 2)) * 100.0)
    m_inj_rms_pct = float(np.std(mi[lm]) / M_C_DEF * 100.0)
    m_inj_min_pct = float(np.min(mi) / M_C_DEF * 100.0)
    m_inj_max_pct = float(max(np.max(mi) / M_C_DEF, fd[5]) * 100.0)
    cv_closed_duty_pct = float(fd[4] / max(t_end, 1e-12) * 100.0)
    cv_closed_samples = int(np.sum(mi <= 1e-9))

    # 40-unit RMS time bins for stationarity / decay verification (C3, M5)
    bins_40 = []
    n_bins = int(round(t_end / 40.0))
    for bi in range(n_bins):
        bm = (ts >= 40.0 * bi) & (ts <= 40.0 * (bi + 1))
        if np.any(bm):
            bins_40.append(float(np.sqrt(np.mean(pr[bm] ** 2))))

    return {
        "t_final": t_end,
        "p_rms_late": p_rms_late,
        "p_rms_mean_late": p_rms_mean_late,
        "p_rms_peak": p_rms_peak,
        "p_end": float(pr[-1]),
        "p_max_global": float(raw["p_max_global"]),
        "p_mean_dc_pct": p_mean_dc_pct,
        "k0_ac_rms_pct": k0_ac_rms_pct,
        "k0_share_pct": k0_share_pct,
        "a1T_late_pct": a1T_late_pct,
        "a1R_late_pct": a1R_late_pct,
        "m_inj_rms_pct": m_inj_rms_pct,
        "m_inj_min_pct": m_inj_min_pct,
        "m_inj_max_pct": m_inj_max_pct,
        "cv_closed_duty_pct": cv_closed_duty_pct,
        "cv_closed_samples": cv_closed_samples,
        "u_act_peak": float(fd[0]),
        "dp_a_peak": float(fd[1]),
        "u_act_rms_tot": float(np.sqrt(fd[2] / max(t_end, 1e-12))),
        "u_act_rms_late": float(np.sqrt(np.mean(ua[lm] ** 2))),
        "sat_duty_pct": float(fd[3] / max(t_end, 1e-12) * 100.0),
        "bins_40": bins_40,
        "n_steps": int(raw["n_steps"]),
        "dt_mean": float(raw["dt_mean"]),
    }


def fit_mp_order_selected(ts: np.ndarray, y_rel: np.ndarray, t0: float = 20.0, t1: float | None = None) -> dict:
    """Model-order-selected 3-pair (order-6) Matrix-Pencil extractor (C2 / M3 / #2).

    Fits constant + up to 3 oscillatory complex-conjugate pole pairs using SVD-truncated
    Hankel Matrix Pencil (order chosen from singular-value gap, min 6 when SNR supports it),
    reconstructs all pole amplitudes via linear least squares on the full fine grid, and
    returns the least-damped physically significant oscillatory pole alongside R^2.
    """
    ymax = float(np.max(np.abs(y_rel)))
    if t1 is None:
        t1 = 80.0 if ymax > 0.015 else float(ts[-1] - 5.0)
    m = (ts >= t0) & (ts <= t1)
    tt = ts[m] - t0
    yy = y_rel[m].astype(np.float64)
    if len(tt) < 30 or np.std(yy) < 1e-13:
        return {"alpha": 0.0, "omega": 0.0, "r2": 0.0, "order": 0, "poles": [], "win": [t0, t1]}

    # Downsample to dt=1.0 for clean Hankel conditioning at omega ~ 0.05..0.30
    step = max(1, int(round(1.0 / max(float(np.median(np.diff(tt))), 1e-6))))
    td = tt[::step]
    yd = yy[::step]
    # Remove constant offset cleanly inside Hankel (append 1-pole DC or subtract mean, then refit DC)
    yd_c = yd - np.mean(yd)
    N = len(yd_c)
    L = N // 3
    H = np.empty((N - L, L + 1), dtype=np.float64)
    for j in range(L + 1):
        H[:, j] = yd_c[j:j + N - L]
    Y1 = H[:, :-1]
    Y2 = H[:, 1:]
    U, s, Vt = np.linalg.svd(Y1, full_matrices=False)
    dt_d = float(td[1] - td[0])

    # Evaluate candidate orders M in (6, 4, 2) using singular-value gap & reconstruction R^2
    # Prefer order 6 (3 pairs) whenever s[5]/s[0] > 1e-6 so two-branch & lead-branch modes separate cleanly
    sv_ratio_6 = float(s[5] / max(s[0], 1e-30)) if len(s) >= 6 else 0.0
    cand_orders = [6, 4, 2] if sv_ratio_6 > 1e-6 else ([4, 2] if len(s) >= 4 and s[3] / max(s[0], 1e-30) > 1e-6 else [2])

    best_out = None
    for M_ord in cand_orders:
        if M_ord > len(s):
            continue
        Um = U[:, :M_ord]; sm = s[:M_ord]; Vm = Vt[:M_ord, :].T
        Zmat = (Um.T @ Y2 @ Vm) / sm[None, :]
        eigs = np.linalg.eigvals(Zmat)
        poles_raw = []
        for z in eigs:
            if abs(z) <= 1e-8:
                continue
            lam = np.log(z) / dt_d
            if 0.025 <= lam.imag <= 0.70 and -0.25 <= lam.real <= 0.15:
                poles_raw.append((float(lam.real), float(lam.imag)))
        if not poles_raw:
            continue
        # Deduplicate nearly identical poles
        poles_raw.sort(key=lambda p: p[1])
        poles = []
        for p in poles_raw:
            if not poles or abs(p[1] - poles[-1][1]) > 1e-3 or abs(p[0] - poles[-1][0]) > 1e-3:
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
        p_info = []
        for idx, (al, om) in enumerate(poles):
            amp = float(np.hypot(coef[2 * idx], coef[2 * idx + 1]))
            # Measure RMS contribution of this pole over the window
            comp = coef[2 * idx] * cols[2 * idx] + coef[2 * idx + 1] * cols[2 * idx + 1]
            rms_c = float(np.sqrt(np.mean(comp ** 2)))
            p_info.append({"alpha": al, "omega": om, "amp_t0": amp, "rms_win": rms_c})
        max_rms = max(p["rms_win"] for p in p_info)
        sig_poles = [p for p in p_info if p["rms_win"] >= 0.015 * max_rms]
        if not sig_poles:
            sig_poles = [max(p_info, key=lambda p: p["rms_win"])]
        sig_poles.sort(key=lambda p: p["alpha"], reverse=True)
        dom = sig_poles[0]
        cand = {
            "alpha": dom["alpha"],
            "omega": dom["omega"],
            "r2": r2,
            "order": M_ord,
            "sv_ratio_6": sv_ratio_6,
            "poles": sig_poles,
            "win": [float(t0), float(t1)],
            "max_dp_pct": ymax * 100.0,
        }
        if best_out is None or (cand["r2"] > best_out["r2"] + 1e-5):
            best_out = cand
        if cand["r2"] >= 0.9999:
            break

    return best_out if best_out is not None else {"alpha": 0.0, "omega": 0.0, "r2": 0.0, "order": 0, "poles": [], "win": [t0, t1]}


def _feed_ode_from_equations(
    dp_rel: float, M_c: float, y: np.ndarray, fp: dict, f_nl: bool, f_check_valve: bool,
) -> np.ndarray:
    """Equation-level feed-network ODE evaluator written directly from Section 2 equations."""
    m_u, m_i, dp_a, u_a, v_a, p_f = [float(v) for v in y]
    out = np.zeros(NFEED, dtype=np.float64)
    m_pos = max(0.0, m_i) if f_check_valve else m_i
    R = (lambda m: 0.5 * (m * abs(m) / M_c - M_c)) if f_nl else (lambda m: m - M_c)
    mode = int(fp.get("feed_mode", 0))

    # Active controller output u_eff
    u_eff = 0.0
    if mode in (2, 3):
        tdf = float(fp.get("tau_df", 0.5))
        dp_dt = (dp_rel - p_f) / tdf if tdf > 0.0 else 0.0
        out[5] = dp_dt if tdf > 0.0 else 0.0
        u_raw = float(fp.get("Kp", 0.0)) * dp_rel + float(fp.get("Kd", 0.0)) * dp_dt
        umax = float(fp.get("u_max", 0.0))
        u_cmd = float(np.clip(u_raw, -umax, umax)) if umax > 0.0 else u_raw
        wv = float(fp.get("w_v", 0.0))
        zv = float(fp.get("zeta_v", 0.5))
        tact = float(fp.get("tau_act", 0.0))
        if wv > 0.0:
            out[3] = v_a
            out[4] = (wv ** 2) * (u_cmd - u_a) - 2.0 * zv * wv * v_a
            u_eff = u_a
        elif tact > 0.0:
            out[3] = (u_cmd - u_a) / tact
            u_eff = u_a
        else:
            u_eff = u_cmd
        if int(fp.get("hard_stop", 0)) and umax > 0.0:
            u_eff = float(np.clip(u_eff, -umax, umax))

    if mode in (0, 2):
        psi = float(fp["psi"]); tau = float(fp["tau_inj"])
        dm_i = (-R(m_pos) + (M_c / (2.0 * psi)) * (u_eff - dp_rel)) / tau
        if f_check_valve and m_pos <= 0.0 and dm_i < 0.0:
            dm_i = 0.0
        out[1] = dm_i
        return out

    psi_u = float(fp["psi_u"]); psi_d = float(fp["psi_d"])
    tau_u = float(fp["tau_u"]); tau_d = float(fp["tau_d"])
    Ca = float(fp.get("Ca", 0.0)); Ra = float(fp.get("Ra", 0.0)); Ra_nl = float(fp.get("Ra_nl", 0.0))
    if Ca > 0.0:
        qa = (m_u - m_pos) / M_c
        dp_m = dp_a + Ra * qa + Ra_nl * abs(qa) * qa
        out[0] = (-R(m_u) - (M_c / (2.0 * psi_u)) * dp_m) / tau_u
        dm_i = (-R(m_pos) + (M_c / (2.0 * psi_d)) * (dp_m + u_eff - dp_rel)) / tau_d
        if f_check_valve and m_pos <= 0.0 and dm_i < 0.0:
            dm_i = 0.0
        out[1] = dm_i
        out[2] = qa / Ca
    else:
        psi_tot = psi_u + psi_d
        tau_eff = (psi_u * tau_u + psi_d * tau_d) / psi_tot
        dm_i = (-R(m_pos) + (M_c / (2.0 * psi_tot)) * (u_eff - dp_rel)) / tau_eff
        if f_check_valve and m_pos <= 0.0 and dm_i < 0.0:
            dm_i = 0.0
        out[0] = dm_i; out[1] = dm_i
    return out


def run_exp1_verification() -> dict:
    """Exp 1: Bit-exact parity, equation-level FD-Jacobian TF verification across 7 freqs,
    50-state Lyapunov + 2000-state nonlinear passivity, 576-config stiffness guard audit,
    and coupled 3D PDE + 6-ODE O(dt^2) RK2 convergence."""
    print("[Exp 1] Running hardened verification suite...", flush=True)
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

    # 1A. Bit-exact Entry 022 Mode 0 & rigid-tee C_a=0 parity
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
    r_rt, _, _, df_rt, _ = k_rt.compute_rhs(Q11, fs_m0)
    k_ni.close(); k_pg0.close(); k_rt.close()

    out["e022_parity_Q"] = float(np.max(np.abs(r_pg0 - r_ni)))
    out["e022_parity_cav"] = float(max(np.max(np.abs(dPc_pg0 - dPc_ni)), np.max(np.abs(dqt_pg0 - dqt_ni))))
    out["e022_parity_dm"] = float(abs(df_pg0[1] - dm_ni))
    out["e022_parity_flux"] = float(np.max(np.abs(bf_pg0 - bf_ni)))
    out["rigid_tee_parity_Q"] = float(np.max(np.abs(r_rt - r_ni)))
    out["rigid_tee_parity_dm"] = float(max(abs(df_rt[1] - dm_ni), abs(df_rt[0] - df_rt[1])))

    # 1B. 12-config transcription + PDE coupling parity (incl. hard_stop=1 and dedicated tau_act)
    configs = [
        ("m0_lin",        dict(feed_mode=0, psi=0.25, tau_inj=1.0), False, False, False, False, np.array([M_C_DEF, 0.10, 0.0, 0.0, 0.0, 0.0])),
        ("m0_cv_neg",     dict(feed_mode=0, psi=0.25, tau_inj=1.0), True,  True,  True,  True,  np.array([M_C_DEF, -0.05, 0.0, 0.0, 0.0, 0.0])),
        ("m1_pass_lin",   dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.10, Ra_nl=0.0), False, False, True, True, np.array([0.14, 0.11, 0.035, 0.0, 0.0, 0.0])),
        ("m1_pass_nl_bf", dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.10, Ra_nl=0.25), True, True, True, True, np.array([0.13, -0.04, -0.06, 0.0, 0.0, 0.0])),
        ("m1_rigid_tee",  dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0, Ra=0.15, Ra_nl=0.2), True, True, False, True, np.array([0.11, 0.11, 0.0, 0.0, 0.0, 0.0])),
        ("m2_act_unsat",  dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=3.5, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.30, hard_stop=0), True, True, True, True, np.array([M_C_DEF, 0.11, 0.0, 0.02, -0.01, 0.015])),
        ("m2_act_cmdsat", dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=5.0,  Kd=4.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.05, hard_stop=0), True, True, True, True, np.array([M_C_DEF, 0.13, 0.0, 0.065, 0.02, -0.03])),
        ("m2_act_hardst", dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=5.0,  Kd=4.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.05, hard_stop=1), True, True, True, True, np.array([M_C_DEF, 0.13, 0.0, 0.065, 0.02, -0.03])),
        ("m2_act_1st",    dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.0,  tau_act=2.0, u_max=0.20), True, False, False, False, np.array([M_C_DEF, 0.10, 0.0, -0.03, 0.0, 0.0])),
        ("m2_act_direct", dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.0,  tau_act=0.0, u_max=0.20), True, True, False, False, np.array([M_C_DEF, 0.10, 0.0, 0.0, 0.0, 0.0])),
        ("m3_hybrid_nl",  dict(feed_mode=3, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.10, Ra_nl=0.20, Kp=0.5, Kd=2.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.15, hard_stop=1), True, True, True, True, np.array([0.14, 0.10, 0.04, 0.18, -0.01, 0.01])),
        ("m3_hybrid_rt",  dict(feed_mode=3, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0, Ra=0.10, Ra_nl=0.0, Kp=0.5, Kd=2.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.15), True, True, True, True, np.array([0.11, 0.11, 0.0, 0.03, 0.01, -0.02])),
    ]
    max_feed_err = 0.0
    max_pde_err = 0.0
    q_noise_test = rng.standard_normal((8, 16)) * 0.01
    p_face_cur = float(np.sum(np.maximum(P11[4, 0], 0.05) * g12["dA_in"]) / A_in12)
    dp_rel_cur = (p_face_cur - P_BAR) / P_BAR
    for _, fcfg, fnl, fcv, use_baf, use_cav, fs_v in configs:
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
        k_ref = NonIsoCKernel(
            12, 8, 16, "bell_smooth", "base", True, use_baf, True, True, fnl, fcv,
            cavs12 if use_cav else [], True, True, 0,
            M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, 0.25, 1.0, P_BAR, A_in12, 0.24, 0.004, 1e9,
            g12, dn12[:, None], p_in12, b_tf5 if use_baf else b_tf0, b_sz5 if use_baf else b_sz0,
            wf12[:, None, None], nb12,
        )
        if use_cav:
            k_ref.cav_Pc[:] = ker.cav_Pc; k_ref.cav_qt[:] = ker.cav_qt
        r_ref, _, _, _, _ = k_ref.compute_rhs(Q11, float(fs_v[1]), q_noise_test)
        ker.close(); k_ref.close()
        df_eq = _feed_ode_from_equations(dp_rel_cur, M_C_DEF, fs_v, fcfg, fnl, fcv)
        max_feed_err = max(max_feed_err, float(np.max(np.abs(df_c - df_eq))))
        max_pde_err = max(max_pde_err, float(np.max(np.abs(r_c - r_ref))))
    out["parity_12cfg_max_feed_err"] = max_feed_err
    out["parity_12cfg_max_pde_err"] = max_pde_err

    # 1C. Equation-level FD-Jacobian Transfer-Function check across 7 frequencies (0.03..3.0) & 4 modes (fixes m9)
    y_eq = np.array([M_C_DEF, M_C_DEF, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    eps_fd = 1e-7
    max_jac_tf_err = 0.0
    for fcfg_tf in (
        dict(feed_mode=0, psi=0.25, tau_inj=1.0),
        dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20),
        dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=3.5, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=10.0),
        dict(feed_mode=3, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Kp=0.5, Kd=2.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=10.0),
    ):
        for fnl_t in (False, True):
            A_j = np.zeros((NFEED, NFEED), dtype=np.float64)
            B_j = np.zeros(NFEED, dtype=np.float64)
            for j in range(NFEED):
                dy = np.zeros(NFEED); dy[j] = eps_fd
                A_j[:, j] = (_feed_ode_from_equations(0.0, M_C_DEF, y_eq + dy, fcfg_tf, fnl_t, True)
                             - _feed_ode_from_equations(0.0, M_C_DEF, y_eq - dy, fcfg_tf, fnl_t, True)) / (2.0 * eps_fd)
            B_j = (_feed_ode_from_equations(eps_fd, M_C_DEF, y_eq, fcfg_tf, fnl_t, True)
                   - _feed_ode_from_equations(-eps_fd, M_C_DEF, y_eq, fcfg_tf, fnl_t, True)) / (2.0 * eps_fd)
            # Restrict to active nonzero rows/cols
            act = [idx for idx in range(NFEED) if np.max(np.abs(A_j[idx])) > 0 or abs(B_j[idx]) > 0]
            Aa = A_j[np.ix_(act, act)]; Ba = B_j[act]; i_m = act.index(1)
            for w_t in (0.03, 0.08, 0.135, 0.25, 0.50, 1.20, 3.00):
                x_s = np.linalg.solve(1j * w_t * np.eye(len(act)) - Aa, Ba)
                Y_fd = -x_s[i_m] / M_C_DEF
                Y_an = pogo_feed_admittance(1j * w_t, fcfg_tf)
                max_jac_tf_err = max(max_jac_tf_err, float(abs(Y_fd - Y_an) / max(abs(Y_an), 1e-12)))
    out["fd_jacobian_tf_7freq_max_err"] = max_jac_tf_err

    # 1D. 50-state linear Lyapunov + 2000-state nonlinear passivity (dE/dt <= 0)
    f_lyap = dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.12, Ra_nl=0.0)
    lyap_rel_max = 0.0
    for _ in range(50):
        mu_p = 0.04 * rng.standard_normal(); mi_p = 0.04 * rng.standard_normal(); dpa_p = 0.08 * rng.standard_normal()
        yl = np.array([M_C_DEF + mu_p, M_C_DEF + mi_p, dpa_p, 0.0, 0.0, 0.0])
        df = _feed_ode_from_equations(0.0, M_C_DEF, yl, f_lyap, False, False)
        dE = (2.0 * 0.09 * 18.0 / M_C_DEF**2) * mu_p * df[0] + (2.0 * 0.05 * 1.0 / M_C_DEF**2) * mi_p * df[1] + 20.0 * dpa_p * df[2]
        qa = (mu_p - mi_p) / M_C_DEF
        diss = -(2.0 * 0.09 / M_C_DEF**2) * mu_p**2 - (2.0 * 0.05 / M_C_DEF**2) * mi_p**2 - 0.12 * qa**2
        lyap_rel_max = max(lyap_rel_max, float(abs(dE - diss) / max(abs(diss), 1e-30)))
    f_pass_nl = dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20)
    n_pass_viol = 0
    for _ in range(2000):
        mu_v = M_C_DEF * (0.2 + 1.8 * rng.random())
        mi_v = M_C_DEF * (-0.3 + 2.3 * rng.random())
        dpa_v = 0.4 * rng.standard_normal()
        yl = np.array([mu_v, mi_v, dpa_v, 0.0, 0.0, 0.0])
        df = _feed_ode_from_equations(0.0, M_C_DEF, yl, f_pass_nl, True, True)
        m_pos = max(0.0, mi_v)
        dE = (2.0 * 0.09 * 18.0 / M_C_DEF**2) * (mu_v - M_C_DEF) * df[0] + (2.0 * 0.05 * 1.0 / M_C_DEF**2) * (m_pos - M_C_DEF) * df[1] + 20.0 * dpa_v * df[2]
        if dE > 1e-14:
            n_pass_viol += 1
    out["lyapunov_50state_max_rel_err"] = lyap_rel_max
    out["nonlinear_passivity_2000_violations"] = int(n_pass_viol)

    # 1E. 576-config nonlinear stiffness guard audit (verifies M7 fix: 0/576 RK2 unstable!)
    stiff_fail = 0
    stiff_max_amp = 0.0
    for psi_u_s in (0.05, 0.15):
        for psi_d_s in (0.05, 0.15):
            for tau_s in (0.1, 1.0, 10.0):
                for Ca_s in (0.5, 5.0, 20.0):
                    for Ra_s in (0.0, 0.25):
                        for Ranl_s in (0.0, 0.2, 1.0):
                            for qa_s in (0.0, 1.0):
                                fp_s = dict(feed_mode=1, psi_u=psi_u_s, psi_d=psi_d_s, tau_u=tau_s, tau_d=tau_s, Ca=Ca_s, Ra=Ra_s, Ra_nl=Ranl_s)
                                m_u_s = M_C_DEF * (1.0 + 0.5 * qa_s)
                                m_i_s = M_C_DEF * max(0.05, 1.0 - 0.5 * qa_s)
                                y_s = np.array([m_u_s, m_i_s, 0.0, 0.0, 0.0, 0.0])
                                # Guard formula matching c_pogo_3d_kernel.c
                                su = max(1.0, abs(m_u_s) / M_C_DEF); sd = max(1.0, abs(m_i_s) / M_C_DEF)
                                ra_e = Ra_s + 2.0 * Ranl_s * abs(m_u_s - m_i_s) / M_C_DEF
                                ku = (su + ra_e / (2.0 * psi_u_s)) / tau_s
                                kd = (sd + ra_e / (2.0 * psi_d_s)) / tau_s
                                wa = np.sqrt((1.0 / (2.0 * psi_u_s * tau_s) + 1.0 / (2.0 * psi_d_s * tau_s)) / Ca_s)
                                dt_g = 0.35 / (ku + kd + 2.0 * wa)
                                # Exact 3x3 Jacobian eigenvalues
                                J3 = np.zeros((3, 3))
                                for j in range(3):
                                    dy = np.zeros(NFEED); dy[j] = 1e-7
                                    J3[:, j] = (_feed_ode_from_equations(0.0, M_C_DEF, y_s + dy, fp_s, True, True)[:3]
                                                - _feed_ode_from_equations(0.0, M_C_DEF, y_s - dy, fp_s, True, True)[:3]) / 2e-7
                                lam_s = np.linalg.eigvals(J3)
                                amp = float(np.max(np.abs(1.0 + dt_g * lam_s + 0.5 * (dt_g * lam_s) ** 2)))
                                stiff_max_amp = max(stiff_max_amp, amp)
                                if amp > 1.0 + 1e-9:
                                    stiff_fail += 1
    out["stiffness_guard_576_failures"] = int(stiff_fail)
    out["stiffness_guard_max_rk2_amp"] = stiff_max_amp

    # 1F. Coupled 3D PDE + 6-ODE O(dt^2) RK2 convergence (passive M1 + active M2)
    for mtag, fcfg_dt in [
        ("passive_m1", dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20)),
        ("active_m2",  dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=3.5, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.30)),
    ]:
        snaps = []
        for dt_f in (2.0e-3, 1.0e-3, 5.0e-4):
            ker = PogoCKernel(12, 8, 16, "bell_smooth", "base", True, False, False, True, True, True, [], False, False, 0,
                              M_C_DEF, mu, k_th, D_v, sp, Q_c, L_vap, fcfg_dt, P_BAR, A_in12, 0.24, 0.0, 1e9,
                              g12, dn12[:, None], p_in12, b_tf0, b_sz0, None, None)
            Qc = Q11.copy()
            fsc = np.array([M_C_DEF * 1.02, M_C_DEF * 0.97, 0.01, 0.005, -0.002, 0.003])
            mc = np.zeros(3); cof = np.zeros(2); fd = np.zeros(6)
            ker.advance_block(Qc, fsc, 0.0, 0.04, dt_f, int(round(0.04 / dt_f)) + 2, None, False, None, mc, 1.0, cof, fd)
            ker.close()
            snaps.append((Qc, fsc))
        out[f"rk2_order_Q_{mtag}"] = float(np.log2(np.linalg.norm(snaps[0][0] - snaps[1][0]) / max(np.linalg.norm(snaps[1][0] - snaps[2][0]), 1e-30)))
        out[f"rk2_order_feed_{mtag}"] = float(np.log2(np.linalg.norm(snaps[0][1] - snaps[1][1]) / max(np.linalg.norm(snaps[1][1] - snaps[2][1]), 1e-30)))

    # 1G. Continuous C_a -> 0+ convergence + check that |Z_eff| can exceed 2*psi slightly on short lines (C1)
    Y_rt = pogo_feed_admittance(1j * 0.135, dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0, Ra=0.08))
    ca_errs = [float(abs(pogo_feed_admittance(1j * 0.135, dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=ca, Ra=0.08)) - Y_rt) / abs(Y_rt))
               for ca in (1e-1, 1e-2, 1e-3, 1e-4)]
    out["Ca_zero_limit_order"] = float(np.log10(ca_errs[0] / ca_errs[-1]) / 3.0)
    psi_eq_rigid = pogo_effective_psi(0.135, dict(feed_mode=1, psi_u=0.24, psi_d=0.01, tau_u=1.0, tau_d=1.0, Ca=0.0, Ra=0.0))
    psi_eq_peak = pogo_effective_psi(0.135, dict(feed_mode=1, psi_u=0.24, psi_d=0.01, tau_u=1.0, tau_d=1.0, Ca=2.0, Ra=0.0))
    out["short_line_max_Z_overshoot_pct"] = float((psi_eq_peak / psi_eq_rigid - 1.0) * 100.0)

    print(f"  [Exp 1] e022={out['e022_parity_Q']:.1e}, 12cfg_f={out['parity_12cfg_max_feed_err']:.1e}, "
          f"FD_TF={out['fd_jacobian_tf_7freq_max_err']:.1e}, lyap={out['lyapunov_50state_max_rel_err']:.1e}, "
          f"pass_viol={out['nonlinear_passivity_2000_violations']}/2000, stiff_fail={out['stiffness_guard_576_failures']}/576 "
          f"(max_amp={out['stiffness_guard_max_rk2_amp']:.4f}), rk2={out['rk2_order_feed_passive_m1']:.2f}/{out['rk2_order_feed_active_m2']:.2f}", flush=True)
    return out


def make_figures(metrics: dict, raws: dict):
    """Generate 3 hardened 3-panel figures addressing every Peer Review #21 m6 visual item."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.3, "axes.titlesize": 10.2, "axes.labelsize": 9.3,
        "legend.fontsize": 7.6, "xtick.labelsize": 8.4, "ytick.labelsize": 8.4,
        "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150,
    })

    # =========================================================================
    # Figure 1: Deep-Throttle Passive Window, 3-Pair MP R_a Plateau & Short-Line Phase Criterion
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7), constrained_layout=True)

    # Panel A: Deep-Throttle Long Downcomer Ca Sweep (R_a=0.15) + 3-Pair MP 3D Anchors (like-for-like!)
    ax = axes[0]
    ca_pts = metrics["exp2_passive"]["long18_Ca_sweep"]
    cas = [d["Ca"] for d in ca_pts]; als = [d["alpha"] for d in ca_pts]
    ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax.plot(cas, als, "o-", color="#1f77b4", lw=2.0, ms=5.5, label="Axisym 5% cav (R_a=0.15, 3-pair MP)")
    a3d = metrics["exp2_passive"]["3d_anchors"]
    ax.scatter([0.0, 60.0], [a3d["long18_Ca0"]["alpha"], a3d["long18_Ca60_R15"]["alpha"]],
               s=80, marker="D", color="#d62728", zorder=5, label="Full 3D 48xs (R_a=0.15, Ca=0, 60)")
    ax.scatter([20.0], [a3d["long18_Ca20_R08"]["alpha"]],
               s=90, marker="s", color="#2ca02c", zorder=6, label="Full 3D 48xs (Ca=20, R_a=0.08 opt)")
    ca_res = pogo_passive_antiresonance_Ca(0.09, 18.0, 0.125)
    ax.axvline(ca_res, color="#2ca02c", ls=":", lw=1.4, label=f"C_a,res = {ca_res:.1f}")
    ax.axhspan(-0.030, 0.0, color="#2ca02c", alpha=0.06)
    ax.set_xlabel("Accumulator Capacitance C_a")
    ax.set_ylabel("Least-Damped k=0 Growth Rate alpha")
    ax.set_title("(A) Deep-Throttle Anti-Resonance (psi=0.14, tau_u=18)")
    ax.set_ylim(-0.028, 0.025)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=7.3)

    # Panel B: 3-Pair MP Orifice-Resistance Plateau (C_a=20, t=240) + Two-Branch Frequency Approach
    ax = axes[1]
    ra_pts = metrics["exp2_passive"]["long18_Ra_sweep"]
    ras = [d["Ra"] for d in ra_pts]
    al_ra = [d["alpha"] for d in ra_pts]
    om_ra = [d["omega"] for d in ra_pts]
    ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax.axhline(metrics["exp2_passive"]["short_ref_psi065"]["alpha"], color="#9467bd", ls="-.", lw=1.3,
               label="Stiff pump psi=0.65 (4.6x head)")
    ax.plot(ras, al_ra, "s-", color="#d62728", lw=2.0, ms=5.8, label="3-pair MP least-damped alpha")
    ax.scatter([0.00, 0.08], [a3d["long18_Ca20_R00"]["alpha"], a3d["long18_Ca20_R08"]["alpha"]],
               s=82, marker="D", color="#111111", zorder=6, label="Full 3D 48xs (R_a=0.00, 0.08)")
    ax.axhspan(-0.030, 0.0, color="#2ca02c", alpha=0.06)
    ax.set_xlabel("Accumulator Orifice Resistance R_a")
    ax.set_ylabel("Least-Damped Growth Rate alpha (3-pair MP)")
    ax.set_title("(B) R_a Damping Plateau at 0.08-0.10 (C_a=20)")
    ax.set_ylim(-0.028, 0.018)
    ax2 = ax.twinx()
    ax2.plot(ras, om_ra, "^--", color="#ff7f0e", lw=1.4, ms=5, alpha=0.85, label="Dominant freq omega")
    ax2.set_ylabel("Dominant Frequency omega", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    ax2.set_ylim(0.095, 0.148)
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower right", framealpha=0.92, fontsize=7.2)

    # Panel C: Short-Line Capacitive Phase Criterion (C1 replacement: 0.15/0.10 vs 0.22/0.03 + 3D anchor!)
    ax = axes[2]
    sh15 = metrics["exp2_passive"]["short_015_R25_sweep"]
    sh22_r0 = metrics["exp2_passive"]["short_022_sweep"]["Ra_0.00"]
    sh22_r05 = metrics["exp2_passive"]["short_022_sweep"]["Ra_0.05"]
    sh22_r10 = metrics["exp2_passive"]["short_022_sweep"]["Ra_0.10"]
    ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax.plot([d["Ca"] for d in sh15], [d["alpha"] for d in sh15], "o--", color="#7f7f7f", lw=1.6, ms=5, label="0.15/0.10, R_a=0.25 (fails)")
    ax.plot([d["Ca"] for d in sh22_r10], [d["alpha"] for d in sh22_r10], "^-", color="#ff7f0e", lw=1.7, ms=5.5, label="0.22/0.03, R_a=0.10")
    ax.plot([d["Ca"] for d in sh22_r05], [d["alpha"] for d in sh22_r05], "s-", color="#1f77b4", lw=1.9, ms=5.5, label="0.22/0.03, R_a=0.05")
    ax.plot([d["Ca"] for d in sh22_r0], [d["alpha"] for d in sh22_r0], "o-", color="#2ca02c", lw=2.0, ms=5.5, label="0.22/0.03, R_a=0.00 (-0.0077)")
    ax.scatter([0.0, 12.0], [a3d["short_bare_025"]["alpha"], a3d["short_022_Ca12_R05"]["alpha"]],
               s=85, marker="D", color="#d62728", zorder=6, label="Full 3D 48xs (bare; 0.22/0.03 R_a=0.05)")
    ax.axhspan(-0.011, 0.0, color="#2ca02c", alpha=0.06)
    ax.set_xlabel("Accumulator Capacitance C_a (tau_u=1, psi=0.25)")
    ax.set_ylabel("Least-Damped k=0 Growth Rate alpha")
    ax.set_title("(C) Short-Line Capacitive Phase Stabilization (C1)")
    ax.set_xlim(-1, 26)
    ax.set_ylim(-0.011, 0.008)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=7.0)

    fig.savefig(OUT_DIR / "fig_exp024_passive_accumulator.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # Figure 2: Active Servo-Valve 3-Pair MP + Lead Spillover + Command vs Hard-Stop + Invariance
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7), constrained_layout=True)

    # Panel A: 3-Pair MP Bandwidth Sweep + Lead Rescue & Fast-Valve Spillover (M3!)
    ax = axes[0]
    wv_pts = metrics["exp3_active"]["wv_sweep_Kd0"]
    ld_pts = metrics["exp3_active"]["lead_sweep_Kd35"]
    bare_al = metrics["exp2_passive"]["short_bare_psi025"]["alpha"]
    stiff_al = metrics["exp2_passive"]["short_ref_psi065"]["alpha"]
    ax.axhline(0.0, color="#333333", lw=1.0, ls="--")
    ax.axhline(bare_al, color="#7f7f7f", lw=1.2, ls=":", label=f"Bare psi=0.25 ({bare_al:+.4f})")
    ax.axhline(stiff_al, color="#9467bd", lw=1.2, ls="-.", label=f"Stiff psi=0.65 ({stiff_al:+.4f})")
    ax.plot([d["w_v"] for d in wv_pts], [d["alpha"] for d in wv_pts], "o-", color="#1f77b4", lw=2.0, ms=5.5, label="P-only (Kp=0.75, Kd=0, 3-pair MP)")
    ax.plot([d["w_v"] for d in ld_pts], [d["alpha"] for d in ld_pts], "s-", color="#2ca02c", lw=2.0, ms=5.8, label="Lead (Kd=3.5: rescues slow, hurts fast)")
    ax.scatter([0.40], [metrics["exp3_active"]["3d_anchor_act_wv040"]["alpha"]],
               s=90, marker="D", color="#d62728", zorder=6, label="Full 3D 48xs anchor (w_v=0.40)")
    ax.set_xscale("log")
    ax.set_xlabel("Servo-Valve Bandwidth w_v (log scale)")
    ax.set_ylabel("Least-Damped k=0 Growth Rate alpha")
    ax.set_title("(A) Servo-Valve Phase-Flip & Lead Trade-Off (M3)")
    ax.set_ylim(-0.060, 0.012)
    ax.legend(loc="lower right", framealpha=0.92, fontsize=7.0)

    # Panel B: Full 3D Nonlinear Command Saturation vs Hard Mechanical Stop + t=240 Slow Decay (M4/M5)
    ax = axes[1]
    nl_curves = [
        ("e3_3d_nl_short_bare_k0",      "Bare psi=0.25 (still growing)", "#7f7f7f", "--"),
        ("e3_3d_nl_act_wv008_k0",       "Sluggish w_v=0.08 (phase-flip)", "#d62728", "-."),
        ("e3_3d_nl_act_um002_clip_k0",  "Cmd clip u_max=0.02 (t=240 decay)", "#ff7f0e", "-"),
        ("e3_3d_nl_act_um002_hard_k0",  "Hard stop u_max=0.02", "#9467bd", ":"),
        ("e3_3d_nl_act_um005_hard_k0",  "Hard stop u_max=0.05", "#1f77b4", "-"),
        ("e3_3d_nl_act_um015_k0",       "Unsaturated u_max=0.15", "#2ca02c", "-"),
    ]
    for sk, lab, col, ls in nl_curves:
        s = raws[sk]
        ax.plot(s["ts"], s["p_rms"], color=col, ls=ls, lw=1.7, label=lab)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Chamber p_rms (% of p_bar)")
    ax.set_title("(B) Full 3D Cmd Clip vs Hard Stop & Slow Decay")
    ax.set_xlim(0, 240)
    ax.set_ylim(0, 22.0)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=7.0)

    # Panel C: Grid (64xs) & Limiter (van Albada) Invariance + Entry 022 tau_inj=0.35 Reconciliation (M6)
    ax = axes[2]
    inv = metrics["exp3_active"]["grid_limiter_invariance"]
    cats = ["E022\ntau=0.35", "48 VL\nBare", "48 VL\nActive", "48 vA\nBare", "48 vA\nActive", "64 VL\nBare", "64 VL\nActive"]
    vals = [
        metrics["exp2_passive"]["3d_anchors"]["e022_tau035"]["alpha"],
        inv["48_vl_bare"]["alpha"], inv["48_vl_act"]["alpha"],
        inv["48_va_bare"]["alpha"], inv["48_va_act"]["alpha"],
        inv["64_vl_bare"]["alpha"], inv["64_vl_act"]["alpha"],
    ]
    cols = ["#8c564b", "#d62728", "#2ca02c", "#e377c2", "#1f77b4", "#ff7f0e", "#17becf"]
    ax.bar(range(len(cats)), vals, color=cols, alpha=0.88, edgecolor="#222222", lw=0.7)
    ax.axhline(0.0, color="#333333", lw=1.0)
    for idx, v in enumerate(vals):
        va = "bottom" if v >= 0 else "top"
        dy = 0.0012 if v >= 0 else -0.0012
        ax.text(idx, v + dy, f"{v:+.4f}", ha="center", va=va, fontsize=6.9, fontweight="bold")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, fontsize=7.2)
    ax.set_ylabel("Least-Damped k=0 Growth Rate alpha")
    ax.set_title("(C) E022 Reconciliation, Grid & Limiter Invariance")
    ax.set_ylim(-0.048, 0.012)

    fig.savefig(OUT_DIR / "fig_exp024_active_servo_valve.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # Figure 3: Full 3D Deep-Throttle t=240 Quench + 40-Unit Growth Bins + Matched 4-Seed 3D & 8-Seed Axi
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7), constrained_layout=True)

    # Panel A: Full 3D Deep-Throttle Long-Downcomer Nonlinear Shocks (Ca20_nl extended to t=240!)
    ax = axes[0]
    p_curves = [
        ("e2_3d_nl_long18_Ca0_k0",      "Bare Ca=0 (check valve closes)", "#d62728", "-"),
        ("e2_3d_nl_long18_Ca60_k0",     "Over-compliant Ca=60", "#ff7f0e", "--"),
        ("e2_3d_nl_long18_Ca20_nl_k0",  "Tuned Ca=20, R_a=0.08 (t=240)", "#2ca02c", "-"),
        ("e2_3d_nl_long18_Ca20_nl_1T",  "Tuned Ca=20 (spin 1T)", "#1f77b4", "-."),
    ]
    for sk, lab, col, ls in p_curves:
        s = raws[sk]
        ax.plot(s["ts"], s["p_rms"], color=col, ls=ls, lw=1.7, label=lab)
    ax.set_xlabel("Time t")
    ax.set_ylabel("Chamber p_rms (% of p_bar)")
    ax.set_title("(A) Full 3D Deep-Throttle Quench (psi=0.14, t=240)")
    ax.set_xlim(0, 240)
    ax.set_ylim(0, 88)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=7.2)

    # Panel B: 40-Unit RMS Bins Exposing Non-Stationary Bare Growth vs Stationary Controlled Runs (C3!)
    ax = axes[1]
    ens3 = metrics["exp4_stochastic"]["full_3d_4seed"]
    bin_x = np.array([20, 60, 100, 140, 180])
    for ek, lab, col, mk, ls in [
        ("long18_bare_psi014", "Long bare psi=0.14 (growing!)", "#d62728", "o", "-"),
        ("short_bare_psi025",  "Short bare psi=0.25 (growing)", "#ff7f0e", "s", "--"),
        ("long18_pass_psi014", "Long passive Ca=20 (stationary)", "#1f77b4", "^", "-"),
        ("short_stiff_psi065", "Matched stiff psi=0.65 (stat.)", "#9467bd", "v", "-."),
        ("short_act_psi025",   "Short active w_v=0.4 (stat.)", "#2ca02c", "D", "-"),
    ]:
        bm = ens3[ek]["bins_40_mean"]
        ax.plot(bin_x[:len(bm)], bm, marker=mk, color=col, ls=ls, lw=1.8, ms=5.5, label=lab)
    ax.set_xlabel("40-Unit Window Center t")
    ax.set_ylabel("4-Seed Mean Bin p_rms (% of p_bar)")
    ax.set_title("(B) 40-Unit Bins: Growing Bare vs Stationary Control")
    ax.set_xlim(10, 190)
    ax.legend(loc="upper left", framealpha=0.92, fontsize=7.1)

    # Panel C: Matched Stationary Comparison (4-Seed Full 3D + 8-Seed Axi, ddof=1, paired CRN p-values!)
    ax = axes[2]
    e_keys = ["short_stiff_psi065", "short_act_psi025", "long18_pass_psi014"]
    e_labs = ["Matched Stiff\npsi=0.65 (2.6x hd)", "Active Valve\npsi=0.25 (0x hd)", "Passive Acc\npsi=0.14 (0.2x hd)"]
    x = np.arange(len(e_keys))
    w = 0.34
    m3 = [ens3[k]["p_rms_late_mean"] for k in e_keys]
    s3 = [ens3[k]["p_rms_late_std_sample"] for k in e_keys]
    ens8 = metrics["exp4_stochastic"]["axi_8seed"]
    m8 = [ens8[k]["p_rms_late_mean"] for k in e_keys]
    s8 = [ens8[k]["p_rms_late_std_sample"] for k in e_keys]
    ax.bar(x - w / 2, m3, w, yerr=s3, capsize=4, color="#1f77b4", alpha=0.88, edgecolor="#222", lw=0.7, label="Full 3D 4-seed (ddof=1)")
    ax.bar(x + w / 2, m8, w, yerr=s8, capsize=4, color="#ff7f0e", alpha=0.88, edgecolor="#222", lw=0.7, label="Axisym 8-seed (ddof=1)")
    for idx in range(len(e_keys)):
        ax.text(x[idx] - w / 2, m3[idx] + s3[idx] + 0.35, f"{m3[idx]:.2f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        ax.text(x[idx] + w / 2, m8[idx] + s8[idx] + 0.35, f"{m8[idx]:.2f}%", ha="center", va="bottom", fontsize=7.3)
    p_3d = metrics["exp4_stochastic"]["stats"]["act_vs_stiff_3d_paired_p"]
    p_8 = metrics["exp4_stochastic"]["stats"]["act_vs_stiff_axi8_paired_p"]
    ax.text(0.5, 0.96, f"Active vs Matched psi=0.65 (CRN paired):\n3D 4-seed p={p_3d:.3f} | Axi 8-seed p={p_8:.4f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.3", fc="#f7f7f7", ec="#aaaaaa", alpha=0.92))
    ax.set_xticks(x)
    ax.set_xticklabels(e_labs, fontsize=7.8)
    ax.set_ylabel("Stationary [120,200] p_rms (% of p_bar)")
    ax.set_title("(C) Matched Stationary Ensembles (CRN Paired)")
    ax.set_ylim(0, max(max(m3[i] + s3[i], m8[i] + s8[i]) for i in range(len(e_keys))) * 1.38)
    ax.legend(loc="lower right", framealpha=0.92, fontsize=7.2)

    fig.savefig(OUT_DIR / "fig_exp024_3d_nonlinear_stochastic.png", dpi=150)
    plt.close(fig)


def main():
    t0_wall = time.time()
    print("=== Entry 024 (Hardened per Peer Review #21): Feed Accumulator & Active Servo-Valve ===", flush=True)
    print(f"KERNEL_SHA={get_kernel_sha()}, PHYSICS_CACHE_SHA={get_physics_cache_sha()}, SCRIPT_SHA={get_script_sha()}", flush=True)

    exp1 = run_exp1_verification()

    base_specs = {
        "hot48_gate_vl":       dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, limiter="van_leer")),
        "hot48_gate_va":       dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, limiter="van_albada")),
        "hot64_gate_vl":       dict(nx=64, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, limiter="van_leer")),
        "hot48_gate_bT10_vl":  dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=0.55, heatup_gate=1, beta_u=15.0, beta_T=10.0, limiter="van_leer")),
        "hot48_gate_tT150_vl": dict(nx=48, nr=14, sp_override=dict(kappa_c=1.5, tau_T=1.50, heatup_gate=1, beta_u=15.0, limiter="van_leer")),
    }
    print(f"[Bases] Relaxing {len(base_specs)} matched axisymmetric bases...", flush=True)
    bases: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for k, b in ex.map(_run_base_job, list(base_specs.items())):
            bases[k] = b
            print(f"  base {k:20s}: rhs={b['rhs_max']:.2e}, x_f={b['x_f']:.4f}, p_ch={b['p_ch_mean']:.4f}", flush=True)

    rng_cp = np.random.default_rng(2024024)
    n_cp_f = int(round(4.0 / 2.5e-4))
    dW_f = rng_cp.standard_normal((n_cp_f, 6)) * np.sqrt(2.5e-4)
    dW_c = dW_f.reshape(-1, 2, 6).sum(axis=1)

    sim_jobs: list[tuple[str, dict, np.ndarray | None, dict]] = []

    def add_axi(name: str, base_key: str, cfg: dict):
        b = bases[base_key]
        full_cfg = dict(nx=b["nx"], nr=b["nr"], nth=1, sp_override=b["sp"], cav_spec=CAV_AXI_5PCT,
                        init_type="bulk_k0", A0=1e-3, t_end=240.0, dt_samp=0.25)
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
    # 1. Axisymmetric 5%-Cavity High-Precision Maps (t=240 for 3-pair MP, ~2 min total!)
    # =========================================================================
    add_axi("axi_drift_48vl", "hot48_gate_vl", dict(init_type="none", A0=0.0, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_axi("axi_drift_48va", "hot48_gate_va", dict(init_type="none", A0=0.0, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_axi("axi_drift_64vl", "hot64_gate_vl", dict(init_type="none", A0=0.0, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))

    # References + Entry 022 tau_inj=0.35 reconciliation (M6)
    add_axi("axi_e022_tau035",    "hot48_gate_vl", dict(feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=TAU_INJ_DEF)))
    add_axi("axi_short_bare_025", "hot48_gate_vl", dict(feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_axi("axi_short_bare_065", "hot48_gate_vl", dict(feed_cfg=dict(feed_mode=0, psi=0.65, tau_inj=1.0)))

    # Short-line 0.15/0.10 & 0.22/0.03 capacitive phase-shift matrix (C1 / #1)
    for ca in (4.0, 8.0, 12.0, 24.0, 60.0):
        add_axi(f"axi_s015_Ca{int(ca):02d}_R25", "hot48_gate_vl",
                dict(feed_cfg=dict(feed_mode=1, psi_u=0.15, psi_d=0.10, tau_u=1.0, tau_d=1.0, Ca=ca, Ra=0.25)))
    for ca in (4.0, 12.0, 20.0):
        add_axi(f"axi_s015_Ca{int(ca):02d}_R00", "hot48_gate_vl",
                dict(feed_cfg=dict(feed_mode=1, psi_u=0.15, psi_d=0.10, tau_u=1.0, tau_d=1.0, Ca=ca, Ra=0.00)))
    add_axi("axi_s015_Ca12_R05", "hot48_gate_vl",
            dict(feed_cfg=dict(feed_mode=1, psi_u=0.15, psi_d=0.10, tau_u=1.0, tau_d=1.0, Ca=12.0, Ra=0.05)))
    for ra in (0.00, 0.05, 0.10, 0.25):
        rtag = f"{int(round(ra * 100)):02d}"
        for ca in (4.0, 8.0, 12.0, 20.0):
            add_axi(f"axi_s022_Ca{int(ca):02d}_R{rtag}", "hot48_gate_vl",
                    dict(feed_cfg=dict(feed_mode=1, psi_u=0.22, psi_d=0.03, tau_u=1.0, tau_d=1.0, Ca=ca, Ra=ra)))

    # Deep-throttle long-downcomer Ca sweep (psi=0.14, tau_u=18, R_a=0.15, t=240)
    for ca in (0.0, 6.0, 12.0, 16.0, 20.0, 24.0, 30.0, 40.0, 60.0):
        add_axi(f"axi_long18_Ca{int(ca):02d}_R15", "hot48_gate_vl",
                dict(feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=ca, Ra=0.15)))

    # Deep-throttle R_a damping plateau sweep at C_a=20 (t=240, 3-pair MP, C2)
    for ra in (0.00, 0.02, 0.05, 0.08, 0.10, 0.30, 0.80):
        rtag = f"{int(round(ra * 100)):02d}"
        add_axi(f"axi_long18_Ca20_R{rtag}", "hot48_gate_vl",
                dict(feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=ra)))

    # Active 2nd-order servo-valve bandwidth sweep + lead rescue & fast-valve spillover (t=240, M3)
    for wv in (2.00, 0.80, 0.40, 0.25, 0.18, 0.15, 0.12, 0.10, 0.08):
        wtag = f"{int(round(wv * 100)):03d}"
        add_axi(f"axi_act_wv{wtag}_Kd0", "hot48_gate_vl",
                dict(feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=wv, zeta_v=0.4, u_max=0.30)))
    for wv in (2.00, 0.40, 0.18, 0.15, 0.12, 0.10):
        wtag = f"{int(round(wv * 100)):03d}"
        add_axi(f"axi_act_wv{wtag}_Kd35", "hot48_gate_vl",
                dict(feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=3.5, tau_df=0.5, w_v=wv, zeta_v=0.4, u_max=0.30)))

    # Grid (64xs) & Limiter (van_albada) invariance
    for bkey, btag in [("hot48_gate_va", "48_va"), ("hot64_gate_vl", "64_vl")]:
        add_axi(f"axi_inv_{btag}_bare",   bkey, dict(feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
        add_axi(f"axi_inv_{btag}_act",    bkey, dict(feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.30)))
        add_axi(f"axi_inv_{btag}_pass0",  bkey, dict(feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0,  Ra=0.08)))
        add_axi(f"axi_inv_{btag}_pass20", bkey, dict(feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08)))

    # Long-horizon t=320 axisymmetric nonlinear decay & hard-stop checks (M4, M5, #13, #14)
    add_axi("axi_nl320_bare_025",      "hot48_gate_vl", dict(A0=0.14, t_end=320.0, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_axi("axi_nl320_Ca20_nl",       "hot48_gate_vl", dict(A0=0.14, t_end=320.0, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20)))
    add_axi("axi_nl320_um002_clip",    "hot48_gate_vl", dict(A0=0.14, t_end=320.0, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.02, hard_stop=0)))
    add_axi("axi_nl320_um002_hard",    "hot48_gate_vl", dict(A0=0.14, t_end=320.0, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.02, hard_stop=1)))
    add_axi("axi_nl320_um005_clip",    "hot48_gate_vl", dict(A0=0.14, t_end=320.0, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.05, hard_stop=0)))
    add_axi("axi_nl320_um005_hard",    "hot48_gate_vl", dict(A0=0.14, t_end=320.0, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.05, hard_stop=1)))

    # 8-seed (11..88, t=200) axisymmetric stochastic ensembles (M1, M3, M9, #7)
    AXI_SEEDS = (11, 22, 33, 44, 55, 66, 77, 88)
    axi_st_cfgs = {
        "short_bare_psi025":   dict(feed_mode=0, psi=0.25, tau_inj=1.0),
        "short_stiff_psi065":  dict(feed_mode=0, psi=0.65, tau_inj=1.0),
        "short_act_psi025":    dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.20),
        "short_act_wv025":     dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.25, zeta_v=0.4, u_max=0.20),
        "short_act_Kp090":     dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.90, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.20),
        "short_act_Kd35":      dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=3.5, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.20),
        "long18_bare_psi014":  dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0,  Ra=0.08),
        "long18_pass_psi014":  dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20),
    }
    for ek, fcfg_s in axi_st_cfgs.items():
        for sd in AXI_SEEDS:
            add_axi(f"axi_st_{ek}_sd{sd}", "hot48_gate_bT10_vl",
                    dict(init_type="none", A0=0.0, t_end=200.0, feed_cfg=fcfg_s, noise_spec=dict(sigma=0.0040, seed=sd)))

    # =========================================================================
    # 2. Full 3D (48x14x40, 5 Baffles + 5+1 Discrete Cavities) Headline Suite
    # =========================================================================
    # 8 Full 3D Linear k=0 Anchors (like-for-like 3-pair MP!)
    add_3d("e2_3d_lin_e022_tau035",      "hot48_gate_vl", dict(init_type="bulk_k0", A0=1e-3, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=TAU_INJ_DEF)))
    add_3d("e2_3d_lin_short_bare_025",   "hot48_gate_vl", dict(init_type="bulk_k0", A0=1e-3, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_3d("e2_3d_lin_short_022_Ca12_R05","hot48_gate_vl",dict(init_type="bulk_k0", A0=1e-3, feed_cfg=dict(feed_mode=1, psi_u=0.22, psi_d=0.03, tau_u=1.0, tau_d=1.0, Ca=12.0, Ra=0.05)))
    add_3d("e2_3d_lin_long18_Ca0",       "hot48_gate_vl", dict(init_type="bulk_k0", A0=1e-3, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0,  Ra=0.08)))
    add_3d("e2_3d_lin_long18_Ca20_R00",  "hot48_gate_vl", dict(init_type="bulk_k0", A0=1e-3, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.00)))
    add_3d("e2_3d_lin_long18_Ca20_R08",  "hot48_gate_vl", dict(init_type="bulk_k0", A0=1e-3, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08)))
    add_3d("e2_3d_lin_long18_Ca60_R15",  "hot48_gate_vl", dict(init_type="bulk_k0", A0=1e-3, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=60.0, Ra=0.15)))
    add_3d("e3_3d_lin_act_wv040",        "hot48_gate_vl", dict(init_type="bulk_k0", A0=1e-3, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.30)))

    # 16 Full 3D Nonlinear Multi-Mode Shocks (incl. t=240 decay, hard mechanical stops, bare 1T/1R controls!)
    add_3d("e2_3d_nl_long18_Ca0_k0",     "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0,  Ra=0.08)))
    add_3d("e2_3d_nl_long18_Ca20_nl_k0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, t_end=240.0, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20)))
    add_3d("e2_3d_nl_long18_Ca60_k0",    "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=60.0, Ra=0.15)))
    add_3d("e2_3d_nl_long18_Ca20_nl_1T", "hot48_gate_vl", dict(init_type="spin_1T", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20)))

    add_3d("e3_3d_nl_short_bare_k0",     "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_3d("e3_3d_nl_short_bare_1T",     "hot48_gate_vl", dict(init_type="spin_1T", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_3d("e3_3d_nl_short_bare_1R",     "hot48_gate_vl", dict(init_type="mode_1R", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_3d("e3_3d_nl_act_um002_clip_k0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, t_end=240.0, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.02, hard_stop=0)))
    add_3d("e3_3d_nl_act_um002_hard_k0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.02, hard_stop=1)))
    add_3d("e3_3d_nl_act_um005_hard_k0", "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.05, hard_stop=1)))
    add_3d("e3_3d_nl_act_um015_k0",      "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.15, hard_stop=0)))
    add_3d("e3_3d_nl_act_wv008_k0",      "hot48_gate_vl", dict(init_type="bulk_k0", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.08, zeta_v=0.4, u_max=0.15, hard_stop=0)))
    add_3d("e3_3d_nl_act_um015_1T",      "hot48_gate_vl", dict(init_type="spin_1T", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.15, hard_stop=0)))
    add_3d("e3_3d_nl_act_um015_1R",      "hot48_gate_vl", dict(init_type="mode_1R", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.15, hard_stop=0)))
    add_3d("e3_3d_nl_tT150_bare_k0",     "hot48_gate_tT150_vl", dict(init_type="bulk_k0", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=0, psi=0.25, tau_inj=1.0)))
    add_3d("e3_3d_nl_tT150_act_k0",      "hot48_gate_tT150_vl", dict(init_type="bulk_k0", A0=0.14, t_end=160.0, feed_cfg=dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.20, hard_stop=0)))

    # Exp 4A: Coupled-Path Brownian dt-Invariance (t=4.0, Active + Passive)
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

    # Exp 4B: Matched 4-Seed (11, 22, 33, 44) Full 3D t=200 Ensembles (incl. matched psi=0.65 stationary ref!)
    SEEDS_3D = (11, 22, 33, 44)
    st3_cfgs = {
        "short_bare_psi025":   dict(feed_mode=0, psi=0.25, tau_inj=1.0),
        "short_stiff_psi065":  dict(feed_mode=0, psi=0.65, tau_inj=1.0),
        "short_act_psi025":    dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=0.40, zeta_v=0.4, u_max=0.20),
        "long18_bare_psi014":  dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=0.0,  Ra=0.08),
        "long18_pass_psi014":  dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=0.08, Ra_nl=0.20),
    }
    for ek, fcfg_s in st3_cfgs.items():
        for sd in SEEDS_3D:
            add_3d(f"e4_3d_{ek}_sd{sd}", "hot48_gate_bT10_vl",
                   dict(init_type="none", A0=0.0, t_end=200.0, dt_samp=0.25,
                        feed_cfg=fcfg_s, noise_spec=dict(sigma=0.0040, seed=sd)))

    # Sort heaviest first across 12 workers
    sim_jobs.sort(key=lambda j: int(j[1]["nth"]) * int(j[1]["nx"]) * float(j[1]["t_end"]), reverse=True)
    n_3d = sum(1 for j in sim_jobs if j[1]["nth"] == 40)
    print(f"[Runner] Dispatching {len(sim_jobs)} simulations ({n_3d} full 3D + {len(sim_jobs)-n_3d} axi) across 12 workers...", flush=True)
    raws: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(_run_sim_job, j): j[0] for j in sim_jobs}
        done_n = 0
        for f in as_completed(futs):
            nm, raw = f.result()
            raws[nm] = raw
            done_n += 1
            s = summarize_raw_trace(raw)
            print(f"  [{done_n:3d}/{len(sim_jobs)}] {nm:32s}: p_late={s['p_rms_late']:6.2f}%, "
                  f"k0_ac={s['k0_ac_rms_pct']:5.2f}%, m_max={s['m_inj_max_pct']:5.1f}%, "
                  f"cv={s['cv_closed_duty_pct']:4.1f}% (elap {time.time() - t0_wall:5.0f}s)", flush=True)

    # =========================================================================
    # Assemble Hardened Deterministic Metrics JSON (all 3-pair MP, zero wall_s, allow_nan=False)
    # =========================================================================
    def _mp_axi(sk: str, dk: str = "axi_drift_48vl") -> dict:
        r = raws[sk]; d = raws[dk]
        y_rel = (r["p_mean"] - d["p_mean"]) / P_BAR
        return fit_mp_order_selected(r["ts"], y_rel, 20.0)

    def _mp_3d(sk: str) -> dict:
        r = raws[sk]
        y_rel = (r["p_mean"] - r["p_base_mean"]) / P_BAR
        return fit_mp_order_selected(r["ts"], y_rel, 20.0)

    def _Z_info(fp: dict, w: float) -> dict:
        Y = pogo_feed_admittance(1j * w, fp)
        Z = 1.0 / Y
        return {"psi_eq": float(1.0 / (2.0 * abs(Y))), "arg_Z_deg": float(np.degrees(np.angle(Z)))}

    # Exp 2
    long18_ca_sweep = []
    for ca in (0.0, 6.0, 12.0, 16.0, 20.0, 24.0, 30.0, 40.0, 60.0):
        fc = dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=ca, Ra=0.15)
        f = _mp_axi(f"axi_long18_Ca{int(ca):02d}_R15")
        f["Ca"] = ca; f.update(_Z_info(fc, 0.125))
        long18_ca_sweep.append(f)

    long18_ra_sweep = []
    for ra in (0.00, 0.02, 0.05, 0.08, 0.10, 0.15, 0.30, 0.80):
        rtag = f"{int(round(ra * 100)):02d}"
        fc = dict(feed_mode=1, psi_u=0.09, psi_d=0.05, tau_u=18.0, tau_d=1.0, Ca=20.0, Ra=ra)
        f = _mp_axi(f"axi_long18_Ca20_R{rtag}")
        f["Ra"] = ra; f.update(_Z_info(fc, 0.125))
        long18_ra_sweep.append(f)

    short_015_r25 = []
    for ca, sk in [(0.0, "axi_short_bare_025"), (4.0, "axi_s015_Ca04_R25"), (8.0, "axi_s015_Ca08_R25"),
                   (12.0, "axi_s015_Ca12_R25"), (24.0, "axi_s015_Ca24_R25"), (60.0, "axi_s015_Ca60_R25")]:
        fc = dict(feed_mode=1, psi_u=0.15, psi_d=0.10, tau_u=1.0, tau_d=1.0, Ca=ca, Ra=0.25)
        f = _mp_axi(sk); f["Ca"] = ca; f["Ra"] = 0.25; f.update(_Z_info(fc, 0.135))
        short_015_r25.append(f)

    short_015_lowR = {}
    for sk, ca, ra in [("axi_s015_Ca04_R00", 4.0, 0.00), ("axi_s015_Ca12_R00", 12.0, 0.00),
                       ("axi_s015_Ca20_R00", 20.0, 0.00), ("axi_s015_Ca12_R05", 12.0, 0.05)]:
        fc = dict(feed_mode=1, psi_u=0.15, psi_d=0.10, tau_u=1.0, tau_d=1.0, Ca=ca, Ra=ra)
        f = _mp_axi(sk); f["Ca"] = ca; f["Ra"] = ra; f.update(_Z_info(fc, 0.135))
        short_015_lowR[sk] = f

    short_022 = {}
    for ra in (0.00, 0.05, 0.10, 0.25):
        rtag = f"{int(round(ra * 100)):02d}"
        pts = []
        fc0 = dict(feed_mode=1, psi_u=0.22, psi_d=0.03, tau_u=1.0, tau_d=1.0, Ca=0.0, Ra=ra)
        f0 = _mp_axi("axi_short_bare_025"); f0["Ca"] = 0.0; f0["Ra"] = ra; f0.update(_Z_info(fc0, 0.135))
        pts.append(f0)
        for ca in (4.0, 8.0, 12.0, 20.0):
            fc = dict(feed_mode=1, psi_u=0.22, psi_d=0.03, tau_u=1.0, tau_d=1.0, Ca=ca, Ra=ra)
            f = _mp_axi(f"axi_s022_Ca{int(ca):02d}_R{rtag}")
            f["Ca"] = ca; f["Ra"] = ra; f.update(_Z_info(fc, 0.135))
            pts.append(f)
        short_022[f"Ra_{ra:.2f}"] = pts

    exp2 = {
        "axi_drift_max_dp": float(np.max(np.abs(raws["axi_drift_48vl"]["p_mean"] - raws["axi_drift_48vl"]["p_base_mean"])) / P_BAR),
        "e022_tau035_axi": _mp_axi("axi_e022_tau035"),
        "short_bare_psi025": _mp_axi("axi_short_bare_025"),
        "short_ref_psi065": _mp_axi("axi_short_bare_065"),
        "short_015_R25_sweep": short_015_r25,
        "short_015_lowR": short_015_lowR,
        "short_022_sweep": short_022,
        "long18_Ca_res_analytic": pogo_passive_antiresonance_Ca(0.09, 18.0, 0.125),
        "long18_Ca_sweep": long18_ca_sweep,
        "long18_Ra_sweep": long18_ra_sweep,
        "3d_anchors": {
            "e022_tau035": _mp_3d("e2_3d_lin_e022_tau035"),
            "short_bare_025": _mp_3d("e2_3d_lin_short_bare_025"),
            "short_022_Ca12_R05": _mp_3d("e2_3d_lin_short_022_Ca12_R05"),
            "long18_Ca0": _mp_3d("e2_3d_lin_long18_Ca0"),
            "long18_Ca20_R00": _mp_3d("e2_3d_lin_long18_Ca20_R00"),
            "long18_Ca20_R08": _mp_3d("e2_3d_lin_long18_Ca20_R08"),
            "long18_Ca60_R15": _mp_3d("e2_3d_lin_long18_Ca60_R15"),
        },
        "3d_nonlinear_deep_throttle": {
            "Ca0_k0": summarize_raw_trace(raws["e2_3d_nl_long18_Ca0_k0"]),
            "Ca20_nl_k0_t240": summarize_raw_trace(raws["e2_3d_nl_long18_Ca20_nl_k0"]),
            "Ca20_nl_k0_at160": summarize_raw_trace(
                {k: (v[raws["e2_3d_nl_long18_Ca20_nl_k0"]["ts"] <= 160.0] if isinstance(v, np.ndarray) and len(v) == len(raws["e2_3d_nl_long18_Ca20_nl_k0"]["ts"]) else (160.0 if k == "t_final" else v))
                 for k, v in raws["e2_3d_nl_long18_Ca20_nl_k0"].items()}
            ),
            "Ca60_k0": summarize_raw_trace(raws["e2_3d_nl_long18_Ca60_k0"]),
            "Ca20_nl_1T": summarize_raw_trace(raws["e2_3d_nl_long18_Ca20_nl_1T"]),
        },
    }

    # Exp 3
    wv_sweep = []
    for wv in (2.00, 0.80, 0.40, 0.25, 0.18, 0.15, 0.12, 0.10, 0.08):
        wtag = f"{int(round(wv * 100)):03d}"
        fc = dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=0.0, tau_df=0.5, w_v=wv, zeta_v=0.4, u_max=0.30)
        f = _mp_axi(f"axi_act_wv{wtag}_Kd0"); f["w_v"] = wv; f.update(_Z_info(fc, 0.135))
        wv_sweep.append(f)

    lead_sweep = []
    for wv in (2.00, 0.40, 0.18, 0.15, 0.12, 0.10):
        wtag = f"{int(round(wv * 100)):03d}"
        fc = dict(feed_mode=2, psi=0.25, tau_inj=1.0, Kp=0.75, Kd=3.5, tau_df=0.5, w_v=wv, zeta_v=0.4, u_max=0.30)
        f = _mp_axi(f"axi_act_wv{wtag}_Kd35"); f["w_v"] = wv; f.update(_Z_info(fc, 0.135))
        lead_sweep.append(f)

    exp3 = {
        "wv_sweep_Kd0": wv_sweep,
        "lead_sweep_Kd35": lead_sweep,
        "3d_anchor_act_wv040": _mp_3d("e3_3d_lin_act_wv040"),
        "axi_t320_decay": {
            nm: summarize_raw_trace(raws[nm])
            for nm in ("axi_nl320_bare_025", "axi_nl320_Ca20_nl", "axi_nl320_um002_clip",
                       "axi_nl320_um002_hard", "axi_nl320_um005_clip", "axi_nl320_um005_hard")
        },
        "3d_nonlinear_short_line": {
            "bare_k0": summarize_raw_trace(raws["e3_3d_nl_short_bare_k0"]),
            "bare_1T": summarize_raw_trace(raws["e3_3d_nl_short_bare_1T"]),
            "bare_1R": summarize_raw_trace(raws["e3_3d_nl_short_bare_1R"]),
            "act_um002_clip_k0_t240": summarize_raw_trace(raws["e3_3d_nl_act_um002_clip_k0"]),
            "act_um002_hard_k0": summarize_raw_trace(raws["e3_3d_nl_act_um002_hard_k0"]),
            "act_um005_hard_k0": summarize_raw_trace(raws["e3_3d_nl_act_um005_hard_k0"]),
            "act_um015_k0": summarize_raw_trace(raws["e3_3d_nl_act_um015_k0"]),
            "act_wv008_k0": summarize_raw_trace(raws["e3_3d_nl_act_wv008_k0"]),
            "act_um015_1T": summarize_raw_trace(raws["e3_3d_nl_act_um015_1T"]),
            "act_um015_1R": summarize_raw_trace(raws["e3_3d_nl_act_um015_1R"]),
            "tT150_bare_k0": summarize_raw_trace(raws["e3_3d_nl_tT150_bare_k0"]),
            "tT150_act_k0": summarize_raw_trace(raws["e3_3d_nl_tT150_act_k0"]),
        },
        "grid_limiter_invariance": {
            "48_vl_bare": _mp_axi("axi_short_bare_025", "axi_drift_48vl"),
            "48_vl_act": _mp_axi("axi_act_wv040_Kd0", "axi_drift_48vl"),
            "48_vl_pass0": _mp_axi("axi_long18_Ca00_R15", "axi_drift_48vl"),
            "48_vl_pass20": _mp_axi("axi_long18_Ca20_R08", "axi_drift_48vl"),
            "48_va_bare": _mp_axi("axi_inv_48_va_bare", "axi_drift_48va"),
            "48_va_act": _mp_axi("axi_inv_48_va_act", "axi_drift_48va"),
            "48_va_pass0": _mp_axi("axi_inv_48_va_pass0", "axi_drift_48va"),
            "48_va_pass20": _mp_axi("axi_inv_48_va_pass20", "axi_drift_48va"),
            "64_vl_bare": _mp_axi("axi_inv_64_vl_bare", "axi_drift_64vl"),
            "64_vl_act": _mp_axi("axi_inv_64_vl_act", "axi_drift_64vl"),
            "64_vl_pass0": _mp_axi("axi_inv_64_vl_pass0", "axi_drift_64vl"),
            "64_vl_pass20": _mp_axi("axi_inv_64_vl_pass20", "axi_drift_64vl"),
        },
    }

    # Exp 4: Coupled-Path + 8-Seed Axi + 4-Seed Full 3D (ddof=1 sample std, paired CRN & Welch p-values!)
    def _cp_err(kf: str, kc: str) -> dict:
        rf, rc = raws[kf], raws[kc]
        return {
            "rel_L2_p_rms": float(np.linalg.norm(rf["p_rms"] - rc["p_rms"]) / max(np.linalg.norm(rf["p_rms"]), 1e-12)),
            "rel_end": float(abs(rf["p_rms"][-1] - rc["p_rms"][-1]) / max(rf["p_rms"][-1], 1e-12)),
        }

    def _agg_ens(prefix: str, seeds: tuple[int, ...]) -> dict:
        sd_map = {}
        p_l, k0_a, k0_s, dc_l, u_r, u_p, sat_l, dpa_p, cv_d, m_mx, p_mx, b40 = [], [], [], [], [], [], [], [], [], [], [], []
        for sd in seeds:
            s = summarize_raw_trace(raws[f"{prefix}_sd{sd}"])
            sd_map[f"sd{sd}"] = s
            p_l.append(s["p_rms_late"]); k0_a.append(s["k0_ac_rms_pct"]); k0_s.append(s["k0_share_pct"])
            dc_l.append(s["p_mean_dc_pct"]); u_r.append(s["u_act_rms_late"]); u_p.append(s["u_act_peak"])
            sat_l.append(s["sat_duty_pct"]); dpa_p.append(s["dp_a_peak"]); cv_d.append(s["cv_closed_duty_pct"])
            m_mx.append(s["m_inj_max_pct"]); p_mx.append(s["p_max_global"]); b40.append(s["bins_40"])
        b_arr = np.array(b40, dtype=np.float64)
        p_arr = np.array(p_l, dtype=np.float64)
        k_arr = np.array(k0_a, dtype=np.float64)
        ratio_of_means_k0 = float(np.mean(k_arr ** 2) / max(np.mean(p_arr ** 2), 1e-15) * 100.0)
        growth_ratio = float(np.median(b_arr[:, -1] / np.maximum(b_arr[:, 1], 1e-12))) if b_arr.shape[1] >= 2 else 1.0
        return {
            "seeds": sd_map,
            "p_rms_late_vals": [float(v) for v in p_l],
            "p_rms_late_mean": float(np.mean(p_arr)),
            "p_rms_late_std_sample": float(np.std(p_arr, ddof=1)),
            "k0_ac_rms_mean": float(np.mean(k_arr)),
            "k0_ac_rms_std_sample": float(np.std(k_arr, ddof=1)),
            "k0_share_mean_of_ratios": float(np.mean(k0_s)),
            "k0_share_ratio_of_means": ratio_of_means_k0,
            "p_mean_dc_mean": float(np.mean(dc_l)),
            "u_act_rms_mean": float(np.mean(u_r)),
            "u_act_peak_max": float(np.max(u_p)),
            "sat_duty_mean": float(np.mean(sat_l)),
            "dp_a_peak_max": float(np.max(dpa_p)),
            "cv_closed_duty_mean": float(np.mean(cv_d)),
            "m_inj_max_pct_max": float(np.max(m_mx)),
            "p_max_global_max": float(np.max(p_mx)),
            "bins_40_mean": [float(v) for v in np.mean(b_arr, axis=0)],
            "median_growth_bin5_over_bin2": growth_ratio,
        }

    ens_3d = {ek: _agg_ens(f"e4_3d_{ek}", SEEDS_3D) for ek in st3_cfgs}
    ens_8 = {ek: _agg_ens(f"axi_st_{ek}", AXI_SEEDS) for ek in axi_st_cfgs}

    a3 = np.array(ens_3d["short_act_psi025"]["p_rms_late_vals"])
    s3 = np.array(ens_3d["short_stiff_psi065"]["p_rms_late_vals"])
    b3 = np.array(ens_3d["short_bare_psi025"]["p_rms_late_vals"])
    a8 = np.array(ens_8["short_act_psi025"]["p_rms_late_vals"])
    s8 = np.array(ens_8["short_stiff_psi065"]["p_rms_late_vals"])
    kd8 = np.array(ens_8["short_act_Kd35"]["p_rms_late_vals"])
    wv25_8 = np.array(ens_8["short_act_wv025"]["p_rms_late_vals"])
    kp90_8 = np.array(ens_8["short_act_Kp090"]["p_rms_late_vals"])

    exp4 = {
        "coupled_path_active": _cp_err("e4_cp_act_fine", "e4_cp_act_coarse"),
        "coupled_path_passive": _cp_err("e4_cp_pass_fine", "e4_cp_pass_coarse"),
        "full_3d_4seed": ens_3d,
        "axi_8seed": ens_8,
        "stats": {
            "act_vs_stiff_3d_ratio": float(np.mean(s3) / max(np.mean(a3), 1e-12)),
            "act_vs_stiff_3d_paired_diffs": [float(x) for x in (a3 - s3)],
            "act_vs_stiff_3d_paired_p": float(ttest_rel(a3, s3).pvalue),
            "act_vs_stiff_3d_welch_p": float(ttest_ind(a3, s3, equal_var=False).pvalue),
            "act_vs_bare_3d_welch_p": float(ttest_ind(a3, b3, equal_var=False).pvalue),
            "act_vs_stiff_axi8_ratio": float(np.mean(s8) / max(np.mean(a8), 1e-12)),
            "act_vs_stiff_axi8_paired_p": float(ttest_rel(a8, s8).pvalue),
            "act_vs_stiff_axi8_wilcoxon_p": float(wilcoxon(a8 - s8).pvalue),
            "act_vs_stiff_axi8_welch_p": float(ttest_ind(a8, s8, equal_var=False).pvalue),
            "act_wins_axi8_count": int(np.sum(a8 < s8)),
            "kd35_vs_act_axi8_paired_p": float(ttest_rel(kd8, a8).pvalue),
            "wv025_vs_act_axi8_paired_p": float(ttest_rel(wv25_8, a8).pvalue),
            "kp090_vs_act_axi8_paired_p": float(ttest_rel(kp90_8, a8).pvalue),
        },
    }

    metrics = {
        "meta": {
            "entry": "024",
            "hardened_for": "Peer Review #21",
            "kernel_sha": get_kernel_sha(),
            "physics_cache_sha": get_physics_cache_sha(),
            "script_sha": get_script_sha(),
            "n_bases": len(bases),
            "n_sims": len(raws),
            "n_sims_3d": n_3d,
            "n_sims_axi": len(raws) - n_3d,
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

    make_figures(metrics, raws)
    m_sha = hashlib.sha256(m_path.read_bytes()).hexdigest()
    print(f"\n=== Entry 024 (HARDENED) COMPLETE in {time.time() - t0_wall:.1f}s ===", flush=True)
    print(f"Metrics written: {m_path} (SHA-256: {m_sha})", flush=True)
    print(f"Matched Active vs Stiff psi=0.65: 3D 4-seed {np.mean(a3):.2f}% vs {np.mean(s3):.2f}% "
          f"(ratio={exp4['stats']['act_vs_stiff_3d_ratio']:.2f}x, paired p={exp4['stats']['act_vs_stiff_3d_paired_p']:.4f}) | "
          f"Axi 8-seed {np.mean(a8):.2f}% vs {np.mean(s8):.2f}% (wins={exp4['stats']['act_wins_axi8_count']}/8, paired p={exp4['stats']['act_vs_stiff_axi8_paired_p']:.4f})", flush=True)


if __name__ == "__main__":
    main()
