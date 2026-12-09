# Peer Review #22: Rocket Combustion Entry 025 (`af4ce8a`)

- **Entry:** Binary Multi-Species Supercritical Peng–Robinson (LOX–CH4) Mixing Rules, Radial Fuel-Film Stratification and Conserved Distributed Outer-Wall Acoustic Liners
- **Reviewer:** Independent cross-model audit (Claude Opus 5.5), read-only
- **Date:** 2026-12-07
- **Verdict:** **Major Revisions**
- **Finding counts:** **2 Critical**, **9 Moderate**, **12 Minor**
- **Repository hygiene:** `git status -s` stayed empty during the audit. All scripts, caches, compiled libraries, probe traces and this report are in `/tmp/peer_review_025/`.

---

## 0. Summary

The thermodynamic foundation of Entry 025 is correct. An independent 50-digit Helmholtz free-energy derivation reproduces every EOS quantity to machine precision. The JSON reproduces bit-exactly. The baffle-free liner with `Cd_L = 0.5` truly quenches the `A0 = 8%` bomb (it continues to decay to `0.008%` at `t = 110`).

However, the main physical narrative does not survive the probes:

1. The headline "strictly steady base" `b48_pr200_dY14_n50` and its "fully stabilized `1R`" exist only at `nr = 14`. At `nr = 20` the same base does not converge (`rhs = 4.99` at `t_max = 1400`), and `α_1T` jumps from `+0.00225` to `+0.038 … +0.048`. In a no-liner inviscid cylinder, `nr = 14` alone damps `1R` at `α = -0.0437` (exact value `0`). That is 78% of the reported `α_1R = -0.05627`.
2. The headline "hot-bell Cremer optimum" `α = -0.17739` at `R_L = 0.055` is not a least-damped eigenvalue. It depends on the window and on the model order (`-0.108 … -0.217`). On `t = 40`, a weakly damped `ω ≈ 2.42` component (`α ≈ -0.001 … -0.017`) dominates the `1T` projection. Also, the reported branch at `R_L ≤ 0.055` sits at `ω ≈ 1.84–1.88`, not at the `1T` frequency `1.641`.
3. Several secondary claims are fit artifacts, coincidences or mis-scalings. These include the `k = 0` "chugging enhancement", "matched CRN", "stationary `g_31 = 1.11`", "`92.3%` of peak", "`∝ √σ_L`", "`5×` less open area", "realistic `Cd_L = 0.5`", and the "`2.64%` bare limit cycle".

---

## 1. Reproduction and Hygiene

| Check | Result |
| :--- | :--- |
| `shasum -a 256 exp025_metrics.json` | `32ad93452d1ccbac50487b19670cf6afbf7860dd89c6f03c4cb599da86f59c1e` (matches the entry) |
| Full re-run of the script in a `/tmp` copy (cache hits for cached runs, fresh Exp 1 parity, Thompson and Brownian runs) | **Bit-exact same SHA-256**, 3.05 min |
| `uv run python -B scripts/check_repo.py` | `PASS: 3 tracks, 31 entries, 42 Markdown docs, 31 JSON metric files, 0 errors` |
| `KERNEL_SHA` of the current kernel | `65044288fbb6` (matches) |
| `git status -s` at the start, during and at exit | empty |

---

## 2. Check 1: Multi-Species PR EOS (Independent Helmholtz Verifier)

Script: `/tmp/peer_review_025/verify_eos_mpmath.py`. Output: `eos_verify.json`.

I built the total Helmholtz energy $A(T,V,n_1,n_2,n_3)$ from scratch in `mpmath` (50 digits): the standard PR residual, vdW one-fluid mixing, $(1-k_{ij})\sqrt{a_ia_j}$, and Ω_a, Ω_b derived from the critical conditions (`0.457235528921382189…`, `0.077796073903888456…`, identical to the kernel constants). Numerical derivatives come from `mp.diff`. The test set has 32 states: 4 EOS variants (`pr200 k12 = 0`, `k12 = 0.10`, `k12 = 0.10 + k13 = 0.05 + k23 = -0.03`, `pr400`) × 8 states (Widom region, pure O2, pure CH4, pure products, lean, rich, `T = 0.36 … 0.80`).

| Quantity | Worst relative error (32 states) |
| :--- | :--- |
| p, e, c_v, c_p, c, Grüneisen Γ, h | `4.2e-15`, `6.8e-16`, `2.2e-16`, `4.1e-15`, `1.7e-15`, `6.9e-16`, `2.1e-15` |
| Entropy differences Δs | `5.8e-13` (the 1e-12 FD in the wrapper is not used here; the limit comes from the mp.diff steps) |
| Closed-form `T(ρ,e)` / `T(ρ,p)` | `5.3e-16` / `7.7e-16` |
| Partial-specific enthalpies `h_i` (Python / C) vs. $(\partial H/\partial n_i)_{T,p}/M_i$ | `8.5e-15` / `7.0e-15` |
| Thompson `G_mix` (5 entry states) vs. exact mp isentropic derivative | `≤ 1.0e-11` (1.125 / 1.4978 / 2.1505 / 1.6052 / 1.5458) |
| 2D Newton isentropic inlet (C), `±50%` Δp, 3 compositions, `k12 = 0, 0.10` | `|p_err| ≤ 6.6e-15`, `|Δs| ≤ 1.4e-15` |
| Inlet density `k12: 0 → 0.10` (6.410 → 5.798), `T_W` (0.385 → 0.374), c_p peak (2.74× → 2.63×) | confirmed |

**Sign and consistency of `q_diff`.** The kernel adds $(h_1-h_3)J_1+(h_2-h_3)J_2 = \sum_a h_aJ_a$ (with $J_3=-J_1-J_2$) to the conductive flux `q`, and subtracts `q` in `fe = S(u·τ - q)`. This is the correct sign on all three face families (axial, radial, azimuthal). The Fickian and enthalpy parts use the same face state (`rf, Tf, y_f`), so the flux pair is consistent.

**`dmax(dp_dr, 1e-8)` in `h_i`.** This term is inactive in every run (`spinodal_hits = 0`). In a spinodal state it would return a huge, wrong-signed partial volume instead of a flag. The `br < 1e-8` low-density branch of `dphi_dB_n2` is a series expansion, and it is never reached. Neither is a live bug.

**Ideal and single-component reductions.** Verified by construction (`is_ideal` branches return `cv_i + R/M_i` for `h_i`). The `G_mix = 1.125` ideal value is exact.

**Clamps.** `mspr_clamp_Y` renormalizes `Y1 + Y2 > 1` symmetrically. This is mass-inconsistent only if it fires, and `ms_clamp_Q_L` already prevents it at the conserved level. `T_alpha_lim` per species is `[4.97, 3.80, 2.10]`, far above the run envelope. The `diag[1]` "subcritical" counter uses linear-X pseudo-critical constants, not the true mixture critical locus (see m4).

Verdict for Check 1: **the EOS layer is exact.** No findings beyond m4 and M9.

---

## 3. Check 2: Kernel, Liner Boundary and Cremer Verification

### 3.1 Line audit of the permeable-wall face (`c_multisp_liner_3d_kernel.c:1178–1205`)

- The mirror `vnR = 2 v_w - vnL` with symmetric ρ and p gives `sS = v_w` exactly in HLLC. The kernel keeps `Feg[1] = p* + ρ* v_w²`.
- **Defect (m1).** `Feg[2], Feg[3]` are zeroed for **both** directions. For outflow (`F0 > 0`), the chamber loses mass `σ A q_L` (Section 7) but keeps that mass's tangential and swirl momentum. The energy flux `M_dot·H_W` already includes `½|u|²`. Momentum and kinetic energy are therefore treated inconsistently: there is a spurious internal-energy sink of `O(M_dot·u_t²)` and a spurious tangential force `M_dot·u_t`. This term is linear in amplitude when a mean axial flow exists. The `L_z` "conservation" check passes trivially, because the departing mass carries no angular momentum.
  - **Quantified** with a patched kernel (`/tmp/peer_review_025/patched_sim`: keep `Feg[2], Feg[3]` when `F0 ≥ 0`): linear `R_L = 0.085`: `-0.12529` vs. `-0.12601` (0.6%). Nonlinear `A0 = 8%`: end `0.0409%` vs. `0.0417%`. **The effect is negligible here**, but the "exact conserved exchange" wording is not correct.
- `vw_l = σ q_L / qL[0]` uses the reconstructed face density, while the mass sink uses `σ A q_L`. The difference is `O(ρ' q_L)`, second order. No action is needed beyond a comment.
- Liner initialization at the exact wall base state, `L_state` clamps, and the RK2 liner stiffness guard (`max(ω_L/0.35, damp/0.80)`) are all correct. Neither the `L_state` clamp nor the stiffness guard fired in any probe (`diag = [0×6]`).
- The orifice drag `(CdL/r_eff)|q_L|q_L` with `q_L = ρ u_neck` gives `Δp = Cd_L ρ u_neck²`. See M3 for the scaling.
- **Energy (m8).** The `R_L q_L²` neck dissipation is not deposited as heat explicitly. Total-energy conservation holds as bookkeeping, through the asymmetric donor-cell enthalpy (`H_W` out, `h_L` in), but the entropy production that `R_L` implies is not verified.

### 3.2 Exact dispersion relation

I re-derived the dispersion relation: $\rho s v_n = -p_r$, $v_n=\sigma q_L/\rho$, $(s\ell+R_L)q_L + \sigma c^2 q_L/(sh) = p_W$. This gives exactly the entry's $k_rRJ_m'+sR\sigma/Z\,J_m=0$. An independent `mpmath` Newton solve (`cremer_exact_mp.py`) reproduces all 15 JSON exact roots to 6 digits. The EP sits near `R_L ≈ 0.07–0.083` (`1T`) and `≈ 0.065` (`1R`).

### 3.3 Why `1R` misses, and why `1T` "converges"

New probe `cyl_jobs.py`: the same closed cylinder (`nx = 6, nth = 40, Re = ∞`), with and without the liner:

| Mode | nr | α (with liner) | α (no liner, exact 0) | Liner-only Δα | Exact |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1T` R_L = 0.090 | 14 | -0.14281 | **-0.00691** | -0.1359 | -0.13372 |
| `1T` | 28 | -0.13770 | -0.00295 | -0.1348 | |
| `1T` | 40 | -0.13687 | -0.00230 | **-0.1346 (0.6%)** | |
| `1R` R_L = 0.080 | 14 | -0.13117 | **-0.04369** | -0.0875 | -0.10155 |
| `1R` | 20 | -0.10500 | -0.01958 | -0.0854 | |
| `1R` | 28 | -0.09400 | -0.00934 | -0.0847 | |
| `1R` | 40 | -0.08863 | -0.00433 | **-0.0843 (-17%)** | |

- The "`6.80% → 4.16% → 2.97%`" `1T` convergence is **bare numerical dissipation** that vanishes with `nr`. After subtraction, `1T` agrees with exact theory to **0.6%** on every grid. This is a stronger and more honest result than the one reported.
- The `1R` error has two parts. (i) A large inviscid numerical damping of `1R` at `nr = 14` (`-0.044`) explains the `24–104%` nr14 `R_L` sweep errors. (ii) After subtraction, the liner-induced `1R` damping converges to `-0.084`, which is **17% below exact** and not grid-dependent. The `nr = 20` "3.4%" agreement is a coincidental crossing. The `nr = 28` value below exact is the real formulation deficit appearing. The root cause is not identified. Candidates: the `m = 0` bulk coupling through net liner mass storage, the `p_W` (cell center) vs. `p*` (face) mismatch in the neck forcing, and the RK2 phase error of the liner ODE at `ω = 3.07`.
- The JSON pairs mismatched branches at `1R R_L = 0.025` (PDE `ω = 3.277` vs. exact `2.896`, `13.2%` "ω error"). See m6.
- **Dead End #27(a)** ("`+33%` excess damping at `R_L = 0.025` that never vanishes") must be re-examined. Part of the rigid-wall excess is the same nr14 bare dissipation.

---

## 4. Check 3: Physics, Convergence, Fitting and Statistics (Fresh Probes)

All probes use the code as committed, run in `/tmp` copies with caches in `/tmp`.

### 4.1 Exp 2 headline `pr200_dY14_n50`

| Probe | Result |
| :--- | :--- |
| Bare spin_1T to `t = 50`, Matrix-Pencil windows | `[4,17]: +0.00392`, `[17,30]: +0.00282`, `[20,49]: +0.00302`, `[35,49]: +0.00294`. **The sign is stable** on 48xs van Albada. The reported `+0.00225` (window `[4.5,15]`) varies by ±60% with the window. |
| `use_hdiff = False` (new relaxed base, `rhs = 9.8e-10`, `T_wall = 0.6346`) | `α_1T = +0.0030 … +0.0046`. **Exact enthalpy diffusion shifts α by ≈ -0.0024, the same magnitude as α itself.** The entry does not report this. |
| **`nr = 20` base** (same physics) | **`rhs = 4.99` at `t_max = 1400` (NOT steady)**, and `α_1T = +0.0381 … +0.0478` (`ω = 1.654–1.673`), the same character as the flagged unsteady `dY07` (`+0.0347`, `rhs 3.08`) and `vl` (`rhs 1.18`) bases. |
| No-liner cylinder `1R` numerical damping at nr = 14 | `-0.0437` (§3.3) |

Conclusion: the steadiness of the headline base and the "fully stabilized `1R`" (`-0.05627`) are **resolution artifacts of `nr = 14`**. Its inviscid `1R` dissipation (`-0.044`) suppresses the axisymmetric `1R` base oscillation, which then appears on `nr = 20` just as it does for `dY07`, `vl` and Entry 023's `1R` limit cycle. `48xs → 64xs` and `n_θ = 40 → 60` test only axial and azimuthal refinement. **Critical C1.**

**`α_Ray` (m2).** `α_Ray = <Ray>/(2<E_pot>)` uses potential energy only. For spinning or standing modes, `E_ac ≈ 2E_pot`, so the growth-rate normalization overstates the value by 2× (correct: `<Ray>/(4<E_pot>)`). The Grüneisen factor `Γ = (∂p/∂T)_ρ/(ρc_v)` and `Q_c ω̇` are correct. The θ-mean subtraction removes `1R`, `k0` and every axisymmetric contribution, so `α_Ray` is a generic `m ≠ 0` driving index, not a `1T` index. The ratios (`+57%`) are unaffected.

**Limiter dependence (M1).** `minmod` gives `α_1T = -0.00606` (stable), `van_leer` sits on an unsteady base, and van Albada gives `+0.00225`. The **sign** of the Hopf flip is therefore limiter-dependent. Only `Δα` (`+0.0217 … +0.0227`) is invariant. "Grid- and Limiter-Invariant Real-Gas Hopf Flip" must become "limiter-invariant real-gas *shift*".

### 4.2 Exp 3A: Cremer optimum

`t = 40` re-runs of `R_L = 0.055` and `0.085` (`cremer_RL055`, `cremer_RL085`):

| Run | Window | 1-pair α (ω, R²) | 2-pair branches |
| :--- | :--- | :--- | :--- |
| `R_L = 0.055` | `[4,17]` | -0.2169 (1.698, 0.980) | **(-0.1774, 1.842)**, (-0.2710, 1.468) |
| | `[17,30]` | -0.1034 (1.745, 0.911) | (-0.1084, 1.695), (-0.165, 2.464) |
| | `[20,39]` | -0.1828 (1.707, 0.886) | **(-0.0012, 2.423)**, (-0.169, 1.723) |
| | `[25,39]` | -0.1927 (1.859, 0.764) | **(-0.0172, 2.459)**, (-0.228, 1.789) |
| | `[4,39]` | -0.2168 (1.718, 0.967) | (-0.1582, 1.801), (-0.1974, 1.433) |
| `R_L = 0.085` | `[4,17]` | -0.1188 (1.656, 0.997) | (-0.1260, 1.658), ghost (-0.986, **3.500 = w_max bound**) |
| | `[17,30]` | -0.1369 | **(-0.0480, 2.461)**, (-0.1276, 1.666) |
| | `[20,39]` | -0.1271 | **(-0.0153, 2.427)**, (-0.1313, 1.666) |
| | `[25,39]` | -0.1475 | **(-0.0110, 2.423)**, (-0.1313, 1.661) |

- On the liner the 1T-family pair has `α ≈ -0.10 … -0.23` (`R_L = 0.055`, strong window dependence, 1-pair `R² = 0.76–0.98`) and `-0.123 … -0.131` (`R_L = 0.085`, robust).
- A **weakly damped `ω ≈ 2.42–2.46` component** (`α = -0.001 … -0.048`) dominates the `j1·cosθ` projection after `t ≈ 17`. Its frequency matches the `1T1L` mode, which Entry 017 previously identified as carrying 82–92% of the PE. The wall liner, tuned to `1T`, barely damps it. The least-damped transverse eigenvalue of the lined bell is therefore `≈ -0.01`, not `-0.177`. The claim "`1.46×` stronger than faceplate cavities" compares a transient `[4,17]` 2-pair fit to a different system.
- At `R_L = 0.015, 0.030, 0.055` the JSON "least-damped" branch is the **upper coupled branch** (`ω = 1.84–1.88`), not `1T` (`1.641`). Fig. 3(a) joins these with `1T`-branch points at `R_L ≥ 0.085` into one "Cremer curve". In the exact cylinder theory, the two branches below the EP have nearly equal α. The 0.094 gap here (`-0.177` vs. `-0.271`) is not EP behaviour.
- The ghost branch pinned at `ω = w_max = 3.5` (`R_L = 0.085`, both porosities, `cav5`) is accepted as a second pair by the model-order rule and shifts α by 6% (`-0.1188 → -0.1260`). See m3.

**Critical C2.**

### 4.3 Exp 3B: film-cooling detuning

- The "naive" liner is tuned to `c_ref = 1.125, ω = 2.080`. The cavity actually holds `c_wall = 0.950` gas, so the realized `ω_L = 1.756`, only 7% above `ω_1T`. The two errors cancel. The entry admits this, but then concludes that operating near the EP "preserves `92.3%` of peak damping under a `-15.6%` shift".
- `92.3%` is `0.11633 / 0.12601` (of the *retuned* `R_L = 0.085` value). It is **65.6%** of the claimed peak `-0.17739`.
- **New probe:** a liner tuned to the *core* sound speed `c_core = 0.752` (the natural design error for a film-cooled wall) at `R_L = 0.085` gives **`α = -0.0521`**, a **59% loss** vs. retuned. The robustness claim does not hold for a realistic detuning. **Moderate M5.**

### 4.4 Exp 3C: nonlinear bombs and `Cd_L`

| Probe | Late `[40,55]` | End | Long-time behaviour |
| :--- | :--- | :--- | :--- |
| Bare `A0 = 8%`, `t = 110` | 2.640% | **3.49%** (t = 110) | **Still growing**: 10-unit bins `2.27 → 2.49 → 2.74 → 2.96 → 3.29 → 3.42%`, `1T` `6.4 → 9.8%` |
| Liner `Cd_L = 0.5`, `t = 110` | 0.0629% | **0.0077%** | Monotone decay (`0.074 → 0.039 → 0.026 → 0.020 → 0.015 → 0.011 → 0.008`). **True quench, confirmed.** |
| Liner `Cd_L = 1.0`, `t = 55` | 0.107% | 0.062% | decaying |
| Liner `Cd_L = 2.0`, `t = 55` | 0.241% | 0.156% | decaying, **3.7× worse than `Cd_L = 0.5`** |
| Patched-momentum kernel, `Cd_L = 0.5` | 0.0625% | 0.0409% | same as the original (m1) |

- **`Cd_L` scaling (M3).** The kernel loss is `Δp = Cd_L ρu_n²`. For a sharp-edged perforate, `Δp = (1-σ²)/(2C_D²)·ρu_n²`. With `σ = 0.01` and `C_D = 0.6–0.8`, this gives `Cd_L = 0.78–1.39`. **`Cd_L = 0.5` is the theoretical lower bound** (`C_D = 1`, no vena contracta), not "realistic". It is also the most favourable choice for the liner. At `Cd_L = 1.0` the liner end value (`0.062%`) equals the faceplate package (`0.060%`), and its late value (`0.107%`) is worse (`0.068%`). At `Cd_L = 2.0` it is 2.5–3.5× worse. "Matches and beats" holds only for the ideal-orifice lower bound.
- The faceplate cavity uses a different nonlinear closure (`rnl·|q_t|q_t` on a volume-flux variable with `σ_o`). The two drag laws are not normalized to a common `C_D`, so the shoot-out is not like-for-like.
- **Bare "limit cycle" (M4).** The `2.64%` "`1T = 7.52%` LC" grows through `t = 110` (`3.42%`, `1T 9.76%`). The "`41.9×`" and "`38.8×`" cuts are time-dependent snapshot ratios.
- The dual-band `1R` bomb (`e3c_nl_dual_1R_A08`) still has `a1R_late = 1.83%`, and Fig. 3(b) shows a sudden collapse at `t ≈ 43–45`. "`1.86×` end cut" uses the 5-unit window just after that drop.

**`k = 0` "chugging" fits (M7)** (`k0_audit.py`, raw cached traces):
- The `k0(t)` trace is a **non-oscillatory staircase** decay (`1.0e-4 → 6.8e-5 (t = 2) → 5.9e-5 (4) → 2.6e-5 (6) → 1.9e-5 (8) → 2.7e-6 (10) → -3e-6 (14) → 5e-7 (20, noise floor)`), with plateaus at the longitudinal transit period.
- A 1-pair damped sinusoid is forced onto it with `ω` near the lower bound (`0.10–0.23`, `w_min = 0.04`) and `R² = 0.984–0.987`.
- Both bare fits return `α = -0.29988 / -0.29999`, independent of `ψ` (0.25 vs. 0.35). The feed does not engage in any way that this fit can see.
- `[14,40]` fits give `R² = 0.50–0.67`. After `t ≈ 20` the signal is at `1e-7–1e-9`, so "multi-period `t = 90`" provides no information.
- "`+15–17%` enhancement of bulk chugging damping" is a fit artifact. There is no chugging oscillation to damp.

### 4.5 Exp 4: stochastic ensembles

Analysis of the cached raw traces (`stoch_audit.py`, `stoch_decomp.py`):

- **CRN is not matched (M6).** Step counts differ between configurations and seeds (`78,183 … 79,422`). In the noise branch of `simulate_3d_multisp_raw`, `dt_step = min(0.9·dt_est, 0.0012)` and `dt_est ≈ 0.00102 < 0.0012/0.9`, so `n_sub` per block follows the state-dependent CFL. The persistent cursor then assigns different `ξ` rows and different `√dt` scalings in each configuration, which gives different Brownian paths after the first block. The paired comparisons are therefore not paired in the CRN sense.
  - Same-seed `k0` means still track each other (`s11: +0.08 → +0.43` in all configurations), so the paths diverge only partially.
  - Within a block, `fixed_dt = dt_use` bypasses the CFL guard until the next block (m9).
- **Stationarity.** The `g_31` mean hides seed `33`:

| Run | 10-unit bins `[20 … 80]` | log-RMS slope (p) | Mode growing |
| :--- | :--- | :--- | :--- |
| `liner1_retuned s33` | 1.49, 1.80, 2.07, 2.18, 2.39, 2.51 | +0.0099 (p = 3e-41), `g_31 = 1.48` | `1R`: 1.63 → 3.44% |
| `liner_dual_1pct s33` | 1.52, 1.88, 2.12, 2.18, 2.47, 2.54 | +0.0097 (p = 4e-36) | `1R`: 1.63 → 3.47% |
| `bare s22` | 2.90 … 3.58 | +0.0035 | |

  The `s33` liner run grows **faster** than bare `s22`. "Stationary `g_31 = 1.11 / 1.13`" and "arrests linear Hopf growth cleanly" are false for 1 of 3 seeds. The dual band's rear `1R` band gives **no** reduction of stochastic `1R` compared with the single band (`3.47` vs. `3.44%`).
- **Statistics.** Paired t-tests: bare vs. liner1 `p = 0.024`, cav5 vs. liner1 `p = 0.012`, liner1 vs. dual `p = 0.31`. With `n = 3` the exact Wilcoxon signed-rank test cannot go below `p = 0.25`. The ranking bare > liner > cav5 is therefore suggestive, not established. The entry reports no test.
- **Γ_w normalization.** The entry text promises Γ_w normalization, but neither the JSON nor the text contains it. Entry 023 did report it.
- Long-horizon probes `stoch_bare_s11_t140` and `stoch_liner1_s33_t140`: see the addendum in §8.

---

## 5. Check 4: Figures, Prose and Index Consistency

Verified exact against the JSON: `-21.3%` (0.8008 → 0.6298), `+26.3%` (0.752/0.950), `-14.6%` ω_1T, `+57%` α_Ray, `1.46×`, `41.9×`, `38.8×`, `8.1×`, `1.86×`, `1.64×`, `1.25×`, the `+8.3%` and `+11.8%` ratios, the Brownian `2.097e-4` and `0.999998`, all ensemble means and standard deviations, the Thompson ratios, the `k12` inlet density and `T_W`, and the table rows of §2.2 and §2.3.

Inconsistencies and misstatements:

| Location | Claim | Finding |
| :--- | :--- | :--- |
| Entry §2.3, SYNTHESIS #28 | "`5×` less open area" | Porosity ratio only. The open areas are `0.01 × 2π·1.25 ≈ 0.079` (wall band) vs. `0.05 × π ≈ 0.157` (faceplate), so the ratio is **≈ 2×**. (M8) |
| Entry §2.3 | "`0.5% → 1% → 2%` matching `∝ √σ_L` Cremer law" | The cases use different `R_L` (0.060 / 0.085 or 0.055 / 0.120). `-0.177 → -0.188` (1% → 2%) is a 1.06× change, not `√2 = 1.41×`. `0.5% → 2%` gives 2.28×, not 2×. The claim is not supported. (M8) |
| Entry §2.3, HISTORY, SYNTHESIS | "`92.3%` of peak damping" | It is 92.3% of the retuned `R_L = 0.085` value and 65.6% of the peak. (M5) |
| Entry §2.2 Finding 2 | "Grid- and Limiter-Invariant ... Hopf flip" | `minmod -0.00606`, `nr = 20 +0.04` (unsteady). (M1, C1) |
| Entry §2.2 Finding 3 | "`k12` consistently shifts `-0.0005` to `-0.0011`" | `pr400_n00` shifts `-0.00032`. (m11) |
| Entry §2.2 | "19 of 21 converge strictly to `≤ 1e-9` (or `7.5e-7–3.6e-6` for `pr400_n40`)" | `pr400_n40` and `pr400_k10_n40` both stop at `t_max = 1400`, so 17 meet the stated tolerance. (m7) |
| Entry §1.1 | "NIST critical ratios ... `T_c,3 = 0.36`" | The products' `T_c,3/T_c,O2 = 1.125` is unphysical (CO2 304 K, H2O 647 K, giving 1.97–4.2). Fig. 1(a) shows the products with the **largest** Widom peak (`3.43×` at `T ≈ 0.395`). (M9) |
| Fig. 3(a) | One "Cremer curve" | Mixes the upper coupled branch (`ω ≈ 1.84–1.88`, `R_L ≤ 0.055`) with the `1T` branch (`R_L ≥ 0.085`) without marking it. (m12) |
| Fig. 3(c) | "Stationary RMS" | The bare runs and the liner `s33` runs are non-stationary. (m12) |
| Fig. 1(c) | `1R` PDE squares labelled "nr = 14" | Without the bare-dissipation baseline, the figure implies a liner-model error. (M2) |
| Entry §3 scope | "Pr = Sc = 0.72" | The nominal ideal-gas value. Near the Widom line the effective `Pr = μc_p/k ≈ 2`. (m10) |
| `README.md`, `rocket-combustion/README.md` | 🟡 "Pending Review #22" | Consistent. |
| HISTORY, SYNTHESIS #28 | repeat "`nr = 14 → 28` converging `6.8% → 3.0%`", "stabilizes `1R`", "`+15–17%` chug", "stationary `g_31 = 1.11`" | Inherit C1, C2, M2, M6, M7. |

---

## 6. Findings

### Critical

**C1. The headline steady base, the `1R` stabilization and the small `α_1T` do not converge radially.**
- At `nr = 20`, `b48_pr200_dY14_n50` does not relax (`rhs = 4.99` at `t = 1400`), and `α_1T = +0.038 … +0.048`.
- At `nr = 14` the solver damps `1R` inviscidly at `-0.0437` with no liner, which is 78% of the reported `α_1R = -0.0563`.
- Consequence: "radial fuel-film fully stabilizes `1R`", "strictly steady-base zero-spinodal Hopf flip `+0.00225`", and every Exp 3 and 4 run built on this base inherit an `nr = 14` dissipation artifact.

**C2. The "hot-bell Cremer optimum `-0.17739`" is a short-window, model-order artifact on the wrong branch.**
- On `t = 40` the fitted α spans `-0.10 … -0.22` with the window.
- A weakly damped `ω ≈ 2.42` (`1T1L`-like) component at `α ≈ -0.001 … -0.048` dominates late windows for both `R_L = 0.055` and `0.085`.
- At `R_L ≤ 0.055` the reported branch is the upper coupled branch (`ω ≈ 1.84–1.88`).
- "Peak at `R_L = 0.055`", "`1.46×` stronger than faceplate cavities" and the Fig. 3(a) curve are unsupported.

### Moderate

- **M1.** The sign of the Hopf flip depends on the limiter (`minmod -0.006`, `van_leer` unsteady) and varies ±60% with the window (`+0.0022 … +0.0039`). Only `Δα` is invariant.
- **M2.** Cremer verification:
  - `1T` "convergence" is bare-dissipation decay. After subtraction it matches to 0.6% (report it this way).
  - `1R` liner damping converges to `-0.084`, **17% below** exact `-0.1016`. The `nr = 20` agreement is a crossing, and the root cause is unexplained.
  - The `nr = 14` `R_L` sweep is dominated by a `-0.044` numerical floor.
  - Dead End #27(a) must be re-attributed.
- **M3.** `Cd_L = 0.5` is the ideal lower bound (`C_D = 1`, no `(1-σ²)` factor), not "realistic". At `Cd_L = 1.0` and `2.0` the liner loses its advantage (end `0.062%` and `0.156%` vs. cavities `0.060%`). The faceplate and liner drag laws are not normalized to a common `C_D`.
- **M4.** The bare `A0 = 8%` "limit cycle" grows through `t = 110` (`2.64 → 3.42%`, `1T` `7.5 → 9.8%`). All "`N×` cut" ratios are time-dependent snapshots.
- **M5.** Exp 3B robustness claim: "`92.3%` of peak" is 65.6% of peak. A core-sound-speed-tuned liner loses 59% (`-0.0521`). The benign `+7%` detuning is a coincidence of `c_wall` and `ω_1T` co-varying.
- **M6.** Exp 4 "matched CRN" is broken: state-dependent `n_sub` gives different Brownian paths. Seed 33 of both liner configurations grows (`g_31 ≈ 1.48`, `p = 3e-41`, driven by `1R`). `n = 3` gives Wilcoxon `p ≥ 0.25`. Γ_w normalization is promised but absent.
- **M7.** The `k = 0` "chugging" metrics are fits of a non-oscillatory staircase decay (`ω` at the lower bound, `α ≈ -0.300` independent of `ψ`, `R² = 0.984`). Signal is at the noise floor after `t ≈ 20`. "`+15–17%` enhancement" and "multi-period `t = 90`" are not supported.
- **M8.** "`5×` less open area" (actual ≈ 2×) and "matches the `∝ √σ_L` Cremer law" (different `R_L`, non-`√σ` ratios) are false.
- **M9.** The products' critical temperature (`T_c,3 = 0.36 ≈ 1.125 T_c,O2`) is unphysical for CO2 + 2H2O. It gives the products the largest Widom `c_p` peak (`3.43×`) in the cold-film mixing region. Either justify it as a deliberate surrogate in the scope section, or use physical ratios.

### Minor

- **m1.** `Feg[2], Feg[3]` are zeroed for outflow as well as inflow. Tangential and swirl momentum of the departing liner mass stays in the chamber, so the `L_z` check passes trivially. Quantified as negligible here (0.6% linear, 2% nonlinear). Zero them only for inflow.
- **m2.** `α_Ray` uses `2E_pot` and overstates the growth-rate normalization by about 2×. Its θ-mean subtraction makes it an all-`m ≠ 0` index, not a `1T` index.
- **m3.** The Matrix-Pencil model-order rule accepts ghost poles pinned at `w_max = 3.5` (`R_L = 0.085`, porosities, `cav5`). This shifts α by 6% vs. 1-pair. Reject bound-pinned poles.
- **m4.** `diag[1]` "subcrit" uses linear-X pseudo-critical constants, not the mixture critical locus, so `subcrit_hits = 0` is weak evidence. Compute the true mixture critical point (Heidemann–Khalil) for the stoichiometric and film compositions.
- **m5.** Exact `h_diff` changes `α_1T` by ≈ `-0.0024` (100% of α). Report this as a sensitivity.
- **m6.** The JSON `1R` errors at `R_L = 0.025` compare different branches (`ω` error 13%). Match branches by frequency.
- **m7.** Base convergence count wording (17 of 21 reach `1e-9`, two stop at `t_max`).
- **m8.** The `R_L q_L²` dissipation is not deposited as heat explicitly. Energy conservation is bookkeeping only. Document this, or add the heating term and verify the entropy balance.
- **m9.** Stochastic blocks use `fixed_dt = dt_use` from the previous block's CFL estimate, with no guard inside the block.
- **m10.** "Pr = Sc = 0.72" is the ideal-gas nominal value. Near the Widom line the effective Pr is ≈ 2. State this.
- **m11.** The `k12` shift range excludes `pr400_n00` (`-0.0003`).
- **m12.** Fig. 3(a) joins different branches without marking them. Fig. 3(c) labels non-stationary runs "Stationary".

---

## 7. Numbered Hardening Checklist

1. **(C1)** Relax the headline base and its ideal twin at `nr = 20` and `28` (and `64xs × nr20`). Report `rhs`, the base-oscillation amplitude, `α_1T` and `α_1R`. If the bases stay unsteady, retract "fully stabilizes `1R`" and "steady-base Hopf flip", and recast Exp 2 and 3 as Floquet or limit-cycle analysis on the unsteady base.
2. **(C1, M2)** Report the bare inviscid numerical damping floor (no liner, `Re = ∞`) for `1T`, `1R`, `2T` and `1T1L` at every `nr` used. Subtract it, or show that it is negligible, for every linear rate in Exp 1–3.
3. **(C2)** Re-run the Exp 3A `R_L` sweep (add `0.040, 0.065, 0.075`) and the porosity sweep to `t ≥ 40`. Fit with 3-pair Matrix-Pencil on several windows. Report the `1T`-branch α, the upper-branch α and the least-damped `1T1L` (`ω ≈ 2.42`) α separately, with orthonormal axial projections.
4. **(C2)** Replace "peak at `R_L = 0.055`, `-0.17739`, `1.46×`" with branch-resolved, window-converged values, and compare against the faceplate package on the same `t = 40` windows and modes. Fix Fig. 3(a) branch labelling.
5. **(M1)** Restate Finding 2 as "limiter-invariant real-gas shift `Δα`". Report the `minmod` stable sign, the unsteady `van_leer` base and the window spread of `α_1T`.
6. **(M2)** Report the `1T` Cremer verification as bare-subtracted (0.6%). Investigate the converged 17% `1R` deficit: test `p*` vs. `p_W` in the neck forcing, an `m = 0` bulk liner coupling, and RK2 liner phase error (halve `dt`). Re-attribute Dead End #27(a).
7. **(M3)** Re-parametrize the orifice drag as `Cd_L = (1-σ²)/(2C_D²)` with `C_D = 0.6–0.8`. Re-run the nonlinear bombs at `Cd_L ≈ 0.8–1.4`. Normalize the faceplate cavity drag to the same `C_D` and repeat the shoot-out.
8. **(M4)** Extend the bare and `cav5` bombs to `t ≥ 110`. Report saturation (or its absence), and quote cut ratios at matched late times, or as decay rates instead of snapshots.
9. **(M5)** Add the core-sound-speed-tuned liner (`-0.0521`) and a `±15%` `h_L` sweep to Exp 3B. Correct "`92.3%` of peak" and the robustness claim.
10. **(M6)** Fix the stochastic step to a configuration-independent `dt` (or generate `dW` on a fixed fine time grid and aggregate it per step) so that CRN is real. Run `n ≥ 8` seeds to `t ≥ 140`. Report per-seed trend tests, mode decompositions (`1R` growth in the liner runs), paired t-tests and Wilcoxon tests, and Γ_w-normalized floors.
11. **(M6)** Retract "stationary `g_31 = 1.11 / 1.13`" and "arrests linear Hopf growth cleanly". Document liner seed 33 `1R` growth, and the absence of any dual-band `1R` benefit under noise.
12. **(M7)** Replace the `k = 0` damped-sinusoid fits with energy-decay or drift-subtracted two-model fits (as in Entry 023), or remove the "`+15–17%` chug damping" claim. Show the `k0(t)` trace.
13. **(M8)** Correct "`5×` less open area" (≈ 2×) and remove "`∝ √σ_L` Cremer law", or test it at each porosity's own optimal `R_L`.
14. **(M9)** Justify `T_c,3 = 0.36` as a surrogate in the scope section, or use physical product critical ratios. Report the effect on the cold-film Widom structure.
15. **(m1)** Zero `Feg[2], Feg[3]` only for inflow (`F0 < 0`), and add a closed-chamber test with swirl and outflow into the liner that checks the departed `L_z`.
16. **(m2)** Normalize `α_Ray` by the total acoustic energy (`2E_pot` → `E_pot + E_kin`), and project it onto `1T` explicitly.
17. **(m3)** Reject Matrix-Pencil poles that sit at the `w_min` or `w_max` bounds, and report 1-pair vs. 2-pair sensitivity.
18. **(m4)** Compute the true mixture critical locus for the run compositions, and base the subcritical counter on it.
19. **(m5)** Report the `use_hdiff = False` sensitivity (`α_1T +0.0030 … +0.0046`).
20. **(m6)** Match exact and PDE branches by frequency in `cremer_pde` error metrics.
21. **(m7–m12)** Correct the base-convergence count, document the energy bookkeeping of `R_L` dissipation, add an in-block CFL guard for stochastic runs, state the effective real-gas Pr, fix the `k12` range, and fix the figure titles and labels. Then propagate every correction to `SYNTHESIS.md` Law #28 and Dead End #27, `HISTORY.md` and both READMEs.

---

## 8. Probe Inventory (`/tmp/peer_review_025/`)

| File | Purpose |
| :--- | :--- |
| `verify_eos_mpmath.py`, `eos_verify.json` | 50-digit Helmholtz verifier |
| `cremer_exact_mp.py` | Independent mpmath dispersion roots and EP scan |
| `repro/`, `repro_log.txt` | Bit-exact JSON reproduction |
| `probe_lib.py`, `jobs.py`, `cyl_jobs.py`, `fit_out.py`, `nl_out.py` | Probe harness (`/tmp` caches and builds) |
| `patched_sim/` | Kernel with the outflow tangential-momentum patch (m1) |
| `k0_audit.py`, `stoch_audit.py`, `stoch_decomp.py` | Raw cached-trace audits |
| `out/*.pkl`, `out/log_*.txt`, `out/cyl_*.json` | Probe traces and logs |

### Addendum: long-horizon stochastic probes (`t = 140`)

Both runs finished with `diag = [0×6]`. Values are 20-unit bin means of the chamber RMS, with the `1T` and `1R` modal amplitudes, in %.

| Run | [20,40] | [40,60] | [60,80] | [80,100] | [100,120] | [120,140] | mean [20,80] → [80,140] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `bare s11` | 2.04 (1T 2.3, 1R 2.1) | 2.78 | 2.95 | 3.48 (1T 7.3) | 4.26 (1R 4.7) | **5.57 (1T 9.8, 1R 7.1)** | 2.59 → **4.45** |
| `liner1 s33` | 1.65 (1T 1.9, 1R 1.4) | 2.13 | 2.45 | 2.56 (1R 3.6) | 2.30 | 2.52 (1T 1.8, 1R 3.3) | 2.07 → **2.46** |

- The bare stochastic run is **not** at a floor. It grows without bound through `t = 140` (`1T` and `1R` both grow), so the reported `3.10 ± 0.45%` "stationary RMS" is a transient window average.
- The liner `s33` run saturates only after `t ≈ 80`, at `≈ 2.46%` (`1R`-dominated, `1T` held near `1.8–2.1%`). Its `[20,80]` mean (`2.07%`) underestimates the saturated level by 16%.
- The liner does arrest `1T` growth under noise. The residual growth is `1R`, which the `1T`-tuned liner does not target. The `1R` growth under noise in both runs is consistent with C1: on `nr = 14`, `1R` is held marginal only by numerical dissipation.
- These two runs confirm M6 and item 10 of the checklist. They do not change the verdict.
