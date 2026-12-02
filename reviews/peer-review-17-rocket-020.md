# Independent Adversarial Peer Review #17: Rocket Combustion Entry 020 (`15166a6`)

- **Reviewer:** Claude Opus 5.5 (independent cross-model, read-only)
- **Date:** 2026-12-02
- **Scope:** `c_twophase_3d_kernel.c`, `c_twophase_3d_wrapper.py`, `exp020_3d_two_phase_euler_euler.py`, `entries/020-3d-two-phase-euler-euler.md`, `results/exp020_metrics.json` and the 3 `exp020_*.png` figures, `SYNTHESIS.md` (Law #23 and Section 3).
- **Method:** Line-by-line kernel audit. Independent pure-NumPy RHS re-implementation. Bit-exact recomputation of cached runs and of the metrics JSON. 37 fresh simulations (12 axisymmetric High-Rayleigh, 3 axisymmetric bases, 18 full 3D, 4 small benchmark recomputes) in `/tmp/peer_review_020/`.
- **Read-only:** I did not modify the repository or `~/.cache/marcelolx-math/exp020/`. See Section 9.

---

## 1. Verdict: **Major Revisions**

The 10-equation C99 kernel is correct. My independent NumPy re-implementation of the inviscid fluxes, boundary conditions, baffles, hoop terms and interphase sources matches the kernel to `1e-15`. Conservation, the Marble–Temkin–Dobbins benchmark and bit-exact reproducibility all pass. The numerical method deserves acceptance.

The **physical headline claims** do not survive axial grid refinement. All of Law #23's absolute stability statements rest on `32xs` (and, for the linear transition, `48xs`). The fresh runs show the following:

1. **The `1T` "stability transition" is not grid-converged.** Bare `1T` growth rates climb by `+0.014` to `+0.044` per axial refinement step. On `64xs`, `tau_d = 0.55` is **neutral to unstable (`+0.0007`)**, not "quenched cleanly (`-0.0134`)". The drag differential (`~0.022`) is robust. The absolute sign is not.
2. **"Marble drag quenches the same bare bomb at `tau_d >= 0.55`" is a `32xs` artifact.** On `48xs`, the `A_0 = 0.08` bare `spin_1T` bomb **does not quench** at `tau_d = 0.55` (`3.62%` RMS at `t = 100`, slope `-0.006`, vs. `0.083%` and `-0.118` on `32xs`). It **erupts** at `tau_d = 5.00` (`8.1%`, growing `+0.012`). At `tau_d = 0.05` it runs away to `22.3%` RMS (`p_max = 2.50 p̄`).
3. **"Slip-velocity Ranz–Marshall ... without triggering" is false on `48xs`.** At `tau_d = 5.00, beta_u = 25`, the bare bomb becomes a **`32.4%` RMS runaway** (`p_max = 5.72 p̄`, `T_max = 1.32 T_b`, still growing at `+0.047`).
4. **The High-Rayleigh two-sided window vanishes on `32xs`** (all five `tau_d` converge). It is much stronger on `64xs` (`tau_d = 5.00`: `11.7%` peak-to-peak, growing `+0.012`, vs. `0.55%` on `48xs`).

The **controlled-bell** conclusions are robust: 5 baffles + `5.0%` cavities + `psi = 0.25` quench `A_0 = 0.08` `spin_1T` at `tau_d = 0.05` on both `32xs` and `48xs`. I found no stochastic escape. The Entry must re-scope Law #23 to "drag shifts `1T` growth by `~0.02` and the control package is robust". It must drop the claim that "finite-Stokes drag stabilizes the bare chamber".

---

## 2. Findings

### Critical

**C1. The bare `1T` stability transition and its sign are not axially converged (Discovery #2, Law #23 (ii)).**
Bare `1T` linear growth rate `alpha` (fit `[10, 28]`, `A_0 = 1e-4`):

| Grid | `tau_d = 0.05` | `tau_d = 0.55` | `tau_d = 5.00` | Drag differential `alpha(0.05) - alpha(0.55)` |
| :--- | :---: | :---: | :---: | :---: |
| `32xs` (Entry) | `-0.0268 ± 0.0013` | `-0.0576 ± 0.0009` | `-0.0528 ± 0.0030` | `+0.0308` |
| `48xs` (Entry) | `+0.0086 ± 0.0010` | `-0.0134 ± 0.0009` | `-0.0070 ± 0.0003` | `+0.0220` |
| `48xs`, `n_theta = 60` (**fresh**) | `+0.0095 ± 0.0010` | — | — | — |
| `64xs` (**fresh**) | **`+0.0225 ± 0.0011`** | **`+0.0007 ± 0.0009`** | — | `+0.0218` |

- Azimuthal resolution is converged (`n_theta = 40 → 60`: `+0.0086 → +0.0095`). The sensitivity is axial.
- The `tau_d = 0.55` sequence `-0.0576 → -0.0134 → +0.0007` does not converge. Its increments shrink (`0.044`, `0.014`), so the continuum limit is near or above zero. The claim "quenched cleanly by Marble drag at `tau_d = 0.55`" is therefore false on `64xs`.
- Caveat: the `64xs, tau_d = 0.05` base was not fully converged (`rhs = 5.9e-5` at `t = 700`). A fresh `t = 1200` relaxation shows it is stable, but it decays slowly (`-0.008`, `rhs = 8.8e-7` at `t = 1200`). The `tau_d = 0.55` `64xs` base is converged (`rhs = 8.9e-11`).
- The robust physical statement is "Marble drag lowers bare `1T` growth by about `0.022` between `St ≈ 0.08` and `St ≈ 0.9`".

**C2. The nonlinear "Marble-drag quench" and "Ranz–Marshall without triggering" conclusions (Discovery #3, Sections 4.1 and 6.2) hold only on `32xs`.**
Bare bell `spin_1T`, `A_0 = 0.08`, `t = 100`:

| Case | Grid | Tail RMS | Tail peak | Tail `slope_E` | `p_max/p̄` | `T_max/T_b` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `tau_d = 0.05, beta_u = 0` | `32xs` (Entry) | `9.72%` | `42.8%` | `+0.0274` | `1.49` | `1.04` | erupting |
| `tau_d = 0.05, beta_u = 0` | **`48xs` fresh** | **`22.30%`** | **`142.8%`** | **`+0.0357`** | **`2.50`** | `1.10` | **runaway, unsaturated** |
| `tau_d = 0.55, beta_u = 0` | `32xs` (Entry) | `0.083%` | `0.46%` | `-0.1177` | `1.20` | `1.02` | quenched |
| `tau_d = 0.55, beta_u = 0` | **`48xs` fresh** | **`3.62%`** | `11.2%` | **`-0.0064`** | `1.22` | `1.02` | **NOT quenched (near-neutral)** |
| `tau_d = 5.00, beta_u = 0` | `32xs` (Entry) | `0.131%` | `0.66%` | `-0.1215` | `1.19` | `1.03` | quenched |
| `tau_d = 5.00, beta_u = 0` | **`48xs` fresh** | **`8.12%`** | `27.3%` | **`+0.0117`** | `1.35` | `1.05` | **erupting** |
| `tau_d = 5.00, beta_u = 25` | `32xs` (Entry) | `0.129%` | `0.51%` | `-0.0749` | `1.25` | `1.04` | quenched |
| `tau_d = 5.00, beta_u = 25` | **`48xs` fresh** | **`32.43%`** | **`464%`** | **`+0.0473`** | **`5.72`** | **`1.32`** | **runaway** |

On `48xs`, the non-monotonic ordering survives (`0.55` is the least unstable). It now separates three non-quenched states, not "erupt vs. quench". Slip vaporization **triggers** a violent runaway at coarse spray. The `32xs` "Ranz–Marshall tug-of-war without triggering" result is a numerical-dissipation artifact. On `32xs`, the extra axial dissipation (`~0.04`, which the Entry itself quantifies) exceeds the drag effect (`~0.02`).

**C3. The High-Rayleigh two-sided window (Discovery #1, Law #23 (i)) is not grid-robust.** Fresh axisymmetric runs with identical settings (`n_rxn = 1.2, alpha_p = 0.5`, `t = 350`):

| Grid | `tau_d = 0.05` | `0.20` | `0.55` | `1.50` | `5.00` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `32xs` (**fresh**) | stable `1.8e-8` (slope `-0.045`) | `1.9e-13` | `1.8e-13` | `7.3e-11` | **stable** `1.6e-8` (`-0.043`) |
| `48xs` (Entry, reproduced) | limit cycle, ptp `40.1%` | `1.8e-8` | `9.1e-10` | `4.3e-6` (`-0.024`) | growing, ptp `0.55%` |
| `48xs`, `t = 1000` (**fresh**) | — | — | — | **`1.9e-13`, truly stable** (`-0.027`) | **still growing**, ptp `0.74% → 1.10%` (`+0.0008`) |
| `48xs`, `nr = 20` (**fresh**) | — | — | `3.0e-13` | `1.2e-6` (`-0.032`) | — |
| `64xs` (**fresh**) | **ptp `88.6%`**, rhs `59.7` | `2.6e-8` | `5.6e-10` | `3.5e-5` (`-0.020`) | **ptp `11.7%`, growing `+0.012`** |

- The Entry's `tau_d = 1.50` "weakly decaying" claim is confirmed to `t = 1000`. The `tau_d = 5.00` claim "growing" is confirmed, but the growth is nearly neutral on `48xs`.
- On `32xs` the window does not exist. On `64xs`, both edges are far more unstable than on `48xs`, so the amplitudes are not converged. The Entry must report this resolution dependence and must not quote `48xs` amplitudes as physical.
- These runs relax from an arbitrary smooth initial guess, not from a controlled perturbation of a converged base. "Stable" therefore means "the transient from this initial guess decays".

### Moderate

**M1. The controlled linear 1R "static baffle floor" hides 98% of the true cavity damping, and the "retuning margin" remark is unsupported.** I subtracted matched `A_0 = 0` baffled references (same cavities, same base, identical time grid) from the `A_0 = 1e-4` `1R` signals on `48xs`, `tau_d = 0.55`:

| `cavTP` `w1R` | Raw `alpha_pk` | Raw att. (`t = 2 → 32`) | Static floor (`|1R|`, `t = 35`) | **Floor-subtracted `alpha_pk`** | **Floor-subtracted att.** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `3.50` (Entry) | `-0.0911` | `12.6×` | `3.14e-6` | **`-0.1787`** | **`749×`** |
| `3.16` (**fresh**, matches measured `48xs` `1R`) | `-0.0843` | `11.7×` | `3.25e-6` | **`-0.1461`** | **`176×`** |

- On `48xs` the floor is `3.1e-6`, about twice the `1.6e-6` the Entry quotes for `32xs`.
- Retuning `w1R → 3.16` **reduces** `1R` damping. The coupled cavity shifts the chamber mode, so "tuning to the bare frequency" is not optimal. The Entry's remark about "further radial-cavity retuning margin" must be removed or replaced with this result.
- Every baffled linear and bomb run must subtract a matched `A_0 = 0` reference. Otherwise att. and `alpha` for `m = 0` modes (`1R`, `1L`, `k0`) are floor-limited. Because of 5-fold symmetry, `1T` and `2T` are unaffected.
- `cavTP` also detunes `w1L = 1.8014` by `+10%` from the `48xs` `1L` frequency `1.634`. The Entry does not disclose this.

**M2. The Ranz–Marshall percentages mix in a base-flow shift.** All `beta_u > 0` runs start from the `beta_u = 0` axisymmetric base, which is not an equilibrium once `Sh_eff > 1` (base chamber slip up to `0.057`). The tail `E_PE` slope therefore includes a growing `k0` static offset (`k0²` rises from `9e-10` to `1.4e-7` at `tau_d = 0.55`). The `1T`-modal energy slope (cached runs, `t ∈ [60, 100]`) gives:

| `tau_d` | `beta_u = 0` | `10` | `25` | Weakening (`1T` only) | Entry (`E_PE`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.55` | `-0.1177` | `-0.1119` | `-0.1032` | **`12%`** | `19%` |
| `5.00` | `-0.1215` | `-0.0904` | `-0.0676` | **`44%`** | `38%` |

Relax the bases with the same `beta_u` as the perturbed run, or report modal slopes.

**M3. The "Peak Slip" column is an initial-condition artifact for `tau_d <= 0.55`.** The `spin_1T` and `stand_1T` initial conditions perturb `u_g` but not `u_l`. `slip_peak = max(slip_max)` therefore lands at `t = 0` for every `tau_d = 0.05` and `0.55` case: `0.0539` and `0.0603`, identical across `beta_u` and across bare and controlled runs. Only `tau_d = 5.00` peaks dynamically (`t ≈ 5`). Exclude `t = 0`, or initialize `u_l' = u_g'/(1 + i omega tau_d)`.

**M4. The "exact linear-response" sigma-scaling is overstated.** The local exponents are `d log E / d log sigma = 1.94` (`0.0005 → 0.002`) and `2.18` (`0.002 → 0.004`). The 3-point fit `2.005` averages opposite-sign curvature. At `sigma = 0.004`, `T_max = 1.29 T_b` and the peak `|p'|` reaches `20%`. The response is weakly nonlinear at the top of the range.

**M5. The open energy budget does not close at exact equilibrium.** In `eq_drift_32xs_td055`, `dE_int = -4.0e-10` but the tracked boundary flux is `2.26e-4` over `t = 40`, a steady leak of `5.7e-6` per time unit. The Entry's `8.12e-6` and `2.64e-6` open energy errors therefore do not demonstrate energy closure. The likely sources are the separate Rusanov liquid-KE boundary flux, which is not consistent with the momentum update, and the liquid-KE loss of the pressureless scheme, which goes nowhere. The same mechanism explains the `3.07e-5` closed-domain loss. The text must say that pressureless Rusanov **destroys** liquid kinetic energy (it does not convert it to heat), so `E_total` is not conserved by the spatial scheme. Mass conservation is exact (`3.2e-15`).

### Minor

- **m1. Viscous stress has a zeroth-order error in the first two axis cells.** For rigid rotation `w = Omega r`, the kernel gives a non-zero viscous torque density `-0.444 mu Omega` (cell `j = 0`) and `+0.030 mu Omega` (`j = 1`). This is identical for `nr = 8, 16, 32, 64`, so it does not converge. Global torque and energy stay conserved (`sum = 1e-22`). Cause: `w` lives at `r_bar` but `dw/dr` and `w_f/r_ef` use `eta` spacing. Fix: write `tau_rθ = mu r d(w/r)/dr`. The impact is small at `Re = 2000`.
- **m2. The Marble error range omits the worst point.** The Entry and Law #23 state `0.0001–0.0036`, but `1R, tau_d = 0.05` has `0.0102` (`11–15%` relative at `tau_d = 0.05` for both `1T` and `1R`). The footnote estimate `0.0070` does not equal `0.0102`. My fresh refinement shows the residual is spatial: `0.0102 (nr=14) → 0.0048 (nr=20) → 0.0025 (nr=28, n_theta=56)`. Report the range as `0.0001–0.0102` and add this refinement.
- **m3. Prose numbers do not match the JSON:**
  - Equilibrium `final_rhs_max = 4.6e-11` (Entry) vs. JSON `1.19e-12`. The value `4.5e-11` is the axisymmetric base residual.
  - Closed wavy `min_species = 2.51e-4` (Entry) vs. JSON `5.79e-4`.
  - "`ω_1T` ... `-8.4%` below `s_11`": no `48xs` value gives `-8.4%` (`1.693/1.841 = -8.0%`; `1.675/1.841 = -9.0%`).
  - "Complete chamber burnout `Y_ℓ,end <= 0.0026`" is false for `axi_48xs_td005` (`0.0029`) and `axi_32xs_kv015` (`0.0375`, `T_core,end = 0.778`).
  - The JSON key `marble_window_48xs_nr12` uses `nr = 14`.
  - `stable = 0` for `tau_d = 1.50` conflicts with the prose "weakly decaying". It is decaying.
- **m4. The 4 stochastic seeds are not "strictly bounded" in trend.** Seeds `303` and `404` at `tau_d = 0.05` have positive tail slopes (`+0.003`, `+0.009`). This is consistent with stationarity, but "strictly" overstates it.
- **m5. On `32xs`, cavities reduce `1T` damping slightly relative to baffles alone** (`-0.1204 → -0.1020`). The Entry frames this as "nearly identical".
- **m6. Modeling:** the vapor injects enthalpy `c_p T_in` (not internal energy) and the dilute limit has no liquid volume. Both are consistent with the stated scope. No action is needed beyond the scope statement.

---

## 3. Verified Items (pass)

| Check | Result |
| :--- | :--- |
| Independent NumPy RHS (inviscid HLLC + Rusanov, stretched MUSCL, axis ghosts, reflective wall, 4–5 baffles, inlet/outlet, hoop, drag, vaporization, Arrhenius, energy) vs. C | max rel. error `≤ 4.3e-15` on all 10 variables, 3 geometries (closed stretched bell + baffles, periodic wavy, open bell + baffles) |
| Viscous operator: uniform translation, global conservation (`m_x`, `L`, `E`, `rho_v`), no-slip baffles | `≤ 3e-16` / sums `≤ 3e-17` |
| Interphase-source total-energy cancellation and entropy production `rho_l/tau|Δu|² + ½ω|Δu|² ≥ 0` | Algebra verified by hand. Matches kernel. |
| Marble–Temkin–Dobbins cubic (re-derived from linearized two-fluid equations; companion-matrix roots) | All 10 roots identical to JSON (`|res| ≤ 7e-13`) |
| Closed mass `0`, angular momentum `1.7–8.7e-18`, `O(Δt²)` source energy (`3.87×`, `3.94×`) | Fresh recompute bit-identical to cache |
| `exp020_metrics.json` regeneration from cache | Bit-identical except `total_wall_s`. All 3 PNGs byte-identical. |
| Fresh recompute of `cons_wavy_dt20`, `cons_unif_dt10`, `marble_1T_td055`, `marble_1R_td005` | Bit-identical time series |
| GCL: `Sm·nre = S_er` and hoop = `ΔS_er` | Exactly well-balanced |
| `Q_c = 4.3624`, `L_v/Q_c = 2.75%`, `c_eq/c_g = 0.671` | Correct |
| Controlled `tau_d = 0.05` `spin_1T` bomb, `A_0 = 0.08` (**fresh**) | Quenched to static floor: `32xs` `0.035%`, `48xs` `0.050%` |
| Stochastic, `tau_d = 0.05`, controlled, `sigma = 0.004`, new seed `505`, `32xs` (**fresh**) | Bounded `2.56%` (≈ `tau_d = 0.55`'s `2.72%`), no escape |

---

## 4. Fresh-Run Tables

### 4.1 Linear (`A_0 = 1e-4`, `t = 35`)

| Run | Mode | `alpha ± Δα_win` | `omega` | `alpha_pk` | att. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `64xs` bare `tau_d = 0.05` | `1T` | `+0.0225 ± 0.0011` | `1.686` | `+0.0218` | `0.6` |
| `64xs` bare `tau_d = 0.55` | `1T` | `+0.0007 ± 0.0009` | `1.702` | `-0.0010` | `1.1` |
| `48xs` bare `n_theta = 60`, `tau_d = 0.05` | `1T` | `+0.0095 ± 0.0010` | `1.674` | `+0.0080` | `0.9` |
| `48xs` `cavTP(w1R=3.16)` + baffles, `tau_d = 0.55` (raw) | `1R` | `-0.1621 ± 0.0315` | `3.570` | `-0.0843` | `11.7` |
| `48xs` `cavTP(w1R=3.16)` floor-subtracted | `1R` | — | — | `-0.1461` | `176` |
| `48xs` `cavTP(w1R=3.50)` floor-subtracted | `1R` | — | — | `-0.1787` | `749` |

### 4.2 Nonlinear (`A_0 = 0.08` unless stated)

| Run | `t_end` | Tail RMS | Tail AC | Mean | Tail peak | `slope_E` | `p_max/p̄` | `T_max/T_b` | Final rhs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| bare `48xs` `tau_d = 0.05` | 100 | `22.30%` | `22.25%` | `+1.51%` | `142.8%` | `+0.0357` | `2.50` | `1.10` | `1.6e1` |
| bare `48xs` `tau_d = 0.55` | 100 | `3.62%` | `3.62%` | `-0.04%` | `11.2%` | `-0.0064` | `1.22` | `1.02` | `4.5e-1` |
| bare `48xs` `tau_d = 5.00` | 100 | `8.12%` | `8.11%` | `+0.16%` | `27.3%` | `+0.0117` | `1.35` | `1.05` | `1.4e0` |
| bare `48xs` `tau_d = 5.00, beta_u = 25` | 100 | `32.43%` | `32.04%` | `+5.00%` | `464%` | `+0.0473` | `5.72` | `1.32` | `1.5e2` |
| ctrl `32xs` `tau_d = 0.05, beta_u = 10` | 100 | `0.035%` | `0.026%` | `-0.02%` | `0.56%` | `-0.0021` | `1.21` | `1.02` | `9.2e-5` |
| ctrl `48xs` `tau_d = 0.05, beta_u = 10` | 100 | `0.050%` | `0.043%` | `-0.03%` | `0.65%` | `+0.0017` | `1.23` | `1.02` | `1.2e-3` |
| bare `32xs` `tau_d = 0.05` (extended; bit-identical to cache on `[0, 100]`) | 200 | `30.61%` | `30.57%` | `+1.54%` | `230.7%` | `+0.0196` (`[150,200]`: `+0.0108`) | `3.37` | `1.16` | `4.2e1` |
| ctrl `32xs` `k_v = 0.15`, `bulk_k0`, `A_0 = 0.30` (extended) | 200 | `0.529%` | `0.493%` | `-0.19%` | `1.74%` | `-0.0435` | `1.41` | `1.04` | `1.8e-2` |

The windowed RMS of the extended `32xs` `tau_d = 0.05` eruption is `14.6% → 21.9% → 29.9% → 34.0%` over `[100,125] → [175,200]`, with peaks `77% → 231%`. Growth slows (`slope_E`: `+0.032 → +0.011`) but the run has not saturated by `t = 200`. It is **not** a limit cycle. `p_max = 3.37 p̄` and `T_max = 1.16 T_b`. Report it as an unsaturated runaway, as for Entry 019's `nx = 32` standing runaway. The `k_v = 0.15` chug keeps decaying cleanly to `t = 200` (`5.72% → 2.59% → 1.50% → 0.50%` by window). This confirms the Entry's "no fold" statement.

### 4.3 Stochastic (controlled bell, `beta_u = 10`, `t = 120`)

| Run | Tail RMS | AC | Tail peak | `slope_E` | Dominant | `T_max/T_b` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `32xs` `tau_d = 0.05`, seed `505`, `sigma = 0.004` | `2.56%` | `2.55%` | `22.6%` | `-0.0016` | `1T` (24%) | `1.28` |
| `48xs` `tau_d = 0.05`, seed `101`, `sigma = 0.002` | `1.55%` | `1.55%` | `11.8%` | `-0.0044` | `k0` (31%) | `1.14` |
| (cached `32xs` same seed, for comparison) | `1.27%` | `1.27%` | `10.3%` | `-0.0033` | `k0` (25%) | `1.16` |

### 4.4 Axisymmetric High-Rayleigh and Bases
See the table in C3. Also: `base_64xs_td055` `rhs = 8.9e-11`. `base_64xs_td005` `rhs = 5.9e-5` (`t = 700`) → `8.8e-7` (`t = 1200`, decay `-0.008`).

---

## 5. Section-by-Section Response to the Audit Checklist

1. **Kernel correctness:** Pass (see Section 3). The only discretization defect is m1 (axis viscous stress). `EPS_LM = 1e-12` regularization works: my reference includes liquid-free cells and matches to machine precision.
2. **Marble benchmark:** Pass with m2. **High-Rayleigh window:** `tau_d = 1.50` stays stable to `t = 1000`. `tau_d = 5.00` keeps growing slowly to `t = 1000`. The window is absent on `32xs` and amplified on `64xs` (C3).
3. **Linear sweep and cavities:** C1, M1. The sliding-peak `alpha_pk` is sound for `1T`. For `m = 0` modes it is floor-limited without reference subtraction.
4. **Nonlinear eruption:** C2. `tau_d = 0.05` erupts on `48xs` (much worse). `tau_d = 0.55` and `5.00` do **not** quench on `48xs`. The controlled package quenches `tau_d = 0.05` (pass). Past `t = 100`, the `32xs` `tau_d = 0.05` eruption grows to `30.6%` RMS (`231%` peak, `p_max = 3.37 p̄`, `T_max = 1.16 T_b`) by `t = 200`. Growth slows but does not saturate. `k_v = 0.15, A_0 = 0.30` decays to `0.53%` at `t = 200` (pass).
5. **Stochastic and prose:** dt-invariance and seed statistics reproduce. I found no escape at `tau_d = 0.05` (`32xs` `sigma = 0.004`; `48xs` seed `101` stays bounded at `1.55%`, `+22%` over `32xs`, which is consistent with lower numerical damping). Prose mismatches are listed in m3, M3 and M4.

---

## 6. Numbered Revision Checklist

1. Add `64xs` (and preferably `80xs`) bare linear `1T` at all 5 `tau_d`. Report Richardson-extrapolated `alpha` and state the `1T` sign only where it is converged.
2. Rewrite Discovery #2 and Law #23 (ii) as "drag reduces `1T` growth by `≈ 0.022`". Remove "quenched cleanly at `tau_d = 0.55`".
3. Repeat the Section 4.1 bare bomb matrix on `48xs` (and `64xs`). Replace the "erupt vs. quench" and "Ranz–Marshall without triggering" conclusions with the `48xs` results (including the `beta_u = 25`, `tau_d = 5.00` runaway).
4. Run the High-Rayleigh window on `32xs`, `48xs` and `64xs`. Disclose its absence on `32xs` and its non-converged amplitudes. Start from a converged base plus a controlled perturbation.
5. Subtract matched `A_0 = 0` references in every baffled or cavity linear run (and bomb tails). Re-report `1R`, `1L`, `k0` damping and remove the "1R retuning margin" sentence. Retuning to `3.16` is worse (`176×` vs. `749×`).
6. Relax each `beta_u > 0` base with that `beta_u`, or report `1T`-modal slopes. Correct `19%/38%` to the modal `12%/44%` or to the re-based values.
7. Initialize the liquid velocity perturbation consistently, or exclude `t = 0` from `slip_peak`.
8. Report local sigma-scaling exponents (`1.94`, `2.18`) and drop "exact linear-response".
9. Explain the open-domain energy leak (`5.7e-6` per time unit at equilibrium). Re-word "exact total energy" to cover sources only. State that pressureless Rusanov destroys liquid KE.
10. Fix the axis viscous stress (`tau_rθ = mu r ∂(w/r)/∂r`) and add a rigid-rotation unit test.
11. Report the Marble error range as `0.0001–0.0102` with the `nr = 14/20/28` refinement (`0.0102/0.0048/0.0025`).
12. Correct the m3 prose and JSON items (`final_rhs`, `min_species`, `-8.4%`, burnout bound, `nr12` key, `stable` flag for `tau_d = 1.50`).
13. Update `SYNTHESIS.md` Law #23 and the Section 3 lesson after items 1–6.

---

## 7. Reproduction
All scripts are in `/tmp/peer_review_020/`: `np_rhs_check.py`, `visc_marble_check.py`, `visc_locate.py`, `marble2.py`, `fresh_det.py`, `repro.py`, `axi_jobs.py`, `axi2.py`, `run3d.py`, `hr_analyze.py`, `slip_confound.py`, `r1cmp.py`, `analyze3d.py`. Fresh run pickles are in `/tmp/peer_review_020/runs/`. Logs are in `/tmp/peer_review_020/logs/`.

## 8. Note on Effort
All 3D runs used the Entry's own `simulate_3d_tp_ns` and `relax_axi_tp_base` with only the listed parameter changes. Positive findings and negative findings come from the same code path.

## 9. Repository State
I ran `git status -s` in `/Users/marcelolx/nearchx/math` before the review, during it, and after all runs finished. It printed **nothing** (exit code 0). The working tree is completely clean at `15166a6`. I wrote no files into the repository or into `~/.cache/marcelolx-math/exp020/`. All Python ran with `uv run python -B`. The kernel `.dylib` loaded from the existing hash-matched build cache.
