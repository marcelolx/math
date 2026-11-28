# Peer Review #14: Rocket Combustion Entry 017 (`d7b4b4c`)

- **Reviewer:** Independent adversarial cross-model audit (read-only).
- **Date:** 2026-11-28
- **Scope:** `entries/017-3d-noslip-wakes-bell-quench.md`, `sim/exp017_3d_noslip_wakes_bell_quench.py`, `results/exp017_metrics.json`, `SYNTHESIS.md` (Law #20, Dead End #19, Section 3).
- **Method:** I copied the solver to `/tmp/peer_review_017/exp017_orig.py`. I wrote an instrumented copy (`exp017_mod.py`) with 4 opt-in options. All options are off by default, so the copy reproduces Entry 017 bit-for-bit (fresh `N_seg_1T` and `N_clpA06` match the cached `e_ch` histories with a relative difference of `0.0` up to `t = 140` and `t = 120`).
  1. `base_forcing`: subtracts the base-state residual `R(P_base)` at every RHS call, so any base becomes an exact steady state of the chosen operator. This permits a clean 2×2 decomposition (slip or no-slip walls, on the axisymmetric or wake base).
  2. `dirichlet_wall_grad`: replaces the one-sided fluid-side `du_dt_c, dv_dt_c, dw_dt_c` in baffle-adjacent cells with a quadratic fit through the wall value `0` (`f'(0) = (u_0 + u_1/3)/Δθ`).
  3. Extra diagnostics: pressure-only and kinetic energy, azimuthal Fourier `|c_m|²` for `m = −6..6`, axial `cos(kπx/L_A)` structure of `m = 0, 1, 5` (`k = 0..3`), and explicit `E_1T1L` and `E_3T` projections.
  4. `global_dt` in the LTS relaxer, which gives a direct globally stepped wake for comparison.
- **Runs:** 40 fresh runs (7 wakes, 26 linear, 7 nonlinear, about 60 CPU-hours) plus re-analysis of all 56 cached pickles in `/tmp/exp017_cache`. Scripts: `common.py`, `jobs.py`, `analyze.py`, `nl_an.py`, `check_numbers.py`. Results: `/tmp/peer_review_017/runs/*.pkl`.
- **Repository:** `git status -s` in `/Users/marcelolx/nearchx/math` was empty before and after the audit.

---

## Overall Verdict: **Major Revisions**

The bookkeeping is very good. Every number in the Entry tables matches `exp017_metrics.json`, and the JSON matches the cached pickles exactly. Conservation and the wake-drift floor reproduce. The LTS wake is identical to a globally stepped wake. The nonlinear quench of `tri50_clip` at `A₀ = 0.04` is genuine: I extended it to `t = 220` and it decays cleanly under both slip and no-slip walls.

But the headline physics claim (Law #20, "3D Core-Bypass Wake Reversal") does not survive the stress tests:

1. The `+7%` to `+42%` "no-slip damping boost" is mostly a coarse-`n_θ` artifact. In the straight cylinder it falls from `+11.46%` to `+5.45%` to `+3.59%` (`n_θ = 40, 60, 80`). Richardson extrapolation gives `Δα∞ ≈ −0.0023` (about `+1.7%`), which is the size of the analytic blade Stokes-layer loss (`−0.0032`).
2. The "core bypass lifts the shroud wake `~30×`" claim compares two different locations. At the same radius band (`η ≥ 0.42`), full-span and partial-span wakes have the same minimum speed (`0.0762` vs. `0.0750` straight, `0.0704` vs. `0.0689` bell). The partial-span minimum is also not grid-converged (`0.0750 → 0.0526 → 0.0392` at `n_θ = 40, 60, 80`).
3. The "transition toward 2D's penalty at `r_b = 0`" does not occur in the bell. The missing `lin_bell_cold_rb00_slip_1T` run shows that full-span no-slip also *increases* bell `1T` damping (`−0.13857 → −0.15013`, `+8.3%`).
4. A slip-baffle viscous boundary defect (missing wall normal viscous stress `τ_θθ`) makes the axisymmetric bell base unsteady (`rhs = 8.76e-5`). This contaminates the cold-bell `e_ch` slip fits. The claimed `+42.1%` and `+116.4%` become `+22.0%` and `+84.2%` when the slip base is held exactly steady.
5. The "sector-clipped port law" has a different mechanism than stated, and the quench sits on a knife-edge. Remove the hard clip alone, or restore `σ_o = 0.14` alone, and `A₀ = 0.04` goes back to growing `3–5%` limit cycles. The large-bomb `A₀ = 0.06` case keeps growing past `t = 120` (`3.76%` at `t = 150`), and `1T` itself regrows.
6. "All-6-mode" and "`36×12×40` all-6-mode" are overclaims. No `k = 0` (`bulk_k0`) run exists in Entry 017, and only 3 modes ran on `36×12×40`.

The unprojected mode is the **`1T1L`** mode (`m = ±1`, one axial node). It carries about `90%` of `E_wave` in every late-time `1T`-family run.

---

## 1. Critical Findings

### C1. The 3D no-slip damping boost is mostly a coarse-azimuthal-grid artifact

Straight cold `r_b = 0.42` `1T` (`20×12×n_θ`, `Re = 500`, `α_ch` fitted on `[12, 32]`, fresh LTS wake at every `n_θ`):

| `n_θ` | `α_slip` | `α_no-slip` | `Δα` | Relative change | Wake `u_shroud_min` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 40 (Entry) | `−0.14063` | `−0.15674` | `−0.01611` | `+11.46%` | `0.0750` |
| 60 | `−0.13560` | `−0.14299` | `−0.00739` | `+5.45%` | `0.0526` |
| 80 | `−0.13382` | `−0.13863` | `−0.00481` | `+3.59%` | `0.0392` |
| Richardson (`p = 2.46`) | n/a | n/a | **`−0.0023`** | **`≈ +1.7%`** | n/a |

Smooth bell hot `tri50_clip` `1T` (`32×10×n_θ`, `α_1T`):

| `n_θ` | `α_slip` | `α_no-slip` | `Δα` | Relative change |
| :---: | :---: | :---: | :---: | :---: |
| 40 (Entry) | `−0.10554` | `−0.12685` | `−0.02131` | `+20.20%` |
| 60 | `−0.09565` | `−0.10856` | `−0.01291` | `+13.49%` |

- **Analytic check:** the Stokes-layer loss on 10 blade faces (`x ≤ 0.45`, `r ∈ [0.42, 1]`) for a spinning `1T` (`ω = 1.72`, `δ = √(2ν/ω) = 0.048`) is `α_Stokes = −P/(2E) = −0.0032`. At `r_b = 0` it is `−0.0118`, which is 3.7× larger because `u_r'` peaks on the axis. The converged no-slip increment (`≈ −0.0023`) agrees with this analytic value. The `n_θ = 40` value is 7× larger.
- **Resolution:** at `n_θ = 40` the wall half-cell `rΔθ/2 = 0.033–0.079` is larger than the Stokes thickness `δ = 0.048` over most of the blade span. The first-order wall shear `μu/(rΔθ/2)` plus the wake mean-flow change are both not resolved.
- **Linear margins also move:** the bell `tri50_clip` slip margin falls `−0.1055 → −0.0957` and the no-slip margin falls `−0.1269 → −0.1086` (`n_θ = 40 → 60`). The Entry "`−0.0206` to `−0.0219` added damping, verified across grids" claim compares only `32×10×40` to `36×12×40`, which have the same `n_θ = 40`. It is therefore not an azimuthal grid check.
- **`Re` test (`n_θ = 40`):** `Re = 1000` gives `−0.13380 → −0.15051` (`+12.5%`), which is *larger* than at `Re = 500`. A wall-shear (Stokes) mechanism would scale as `Re^{−1/2}` and get *smaller*. This is further evidence that the `n_θ = 40` increment is not physical Stokes damping.

**Required:** Restate Law #20 as "converged 3D partial-span no-slip wakes change linear `1T` damping by `O(+2%)`, consistent with blade Stokes loss". Remove "reversing 2D's −18–19% penalty" unless an `n_θ`-converged study supports it.

### C2. The "core bypass lifts shroud wake speed `~30×`" claim compares different locations

`u_shroud_min` uses `etac >= r_b`. For `r_b = 0` this mask is the whole radius, so the reported "shroud" minimum (`0.0020` straight, `0.0026` bell) is in the near-axis wedge cell (`η = 0.042` or `0.05`). That region has no baffle in the `r_b = 0.42` case. If I restrict both to the same band `η ≥ 0.42` (cached wakes):

| Wake | min `u` in `η ≥ 0.42` | min `u` in `η < 0.42` |
| :--- | :---: | :---: |
| `wake_str_rb00_20` (full-span) | **`0.0762`** | `0.0020` |
| `wake_str_rb42_20` (partial) | **`0.0750`** | `0.1135` |
| `wake_bell_rb00_32` (full-span) | **`0.0704`** | `0.0026` |
| `wake_bell_rb42_32` (partial) | **`0.0689`** | `0.1139` |

- The shroud wake depth is the same with or without the hub, and the partial-span case is even slightly deeper. "Lifting the minimum shroud wake speed by `~30×`" and "Because 3D core bypass prevents the severe `74%` 2D wake velocity collapse" are not supported.
- The minimum is a wall-adjacent cell value that tends to `0` as `n_θ → ∞`: `0.0750 → 0.0526 → 0.0392` (straight) and `0.0689 → 0.0483` (bell, `n_θ = 40 → 60`). At `n_θ = 80` it is already near 2D Entry 011's `0.031`. "Far shallower than 2D" is therefore a grid statement.
- The core-bypass mass flux itself is real and grows mildly with `n_θ` (`+5.94% → +6.95% → +7.28%`; bell `+6.71% → +7.92%`). At `Re = 1000` it falls to `+3.99%`.
- The `u_core_tip_mean` column for the `r_b = 0` rows is the unweighted mean over the whole tip plane (the `else` branch), not a core mean. Label it or remove it.

**Required:** Report wake depth at a matched radial band and at a fixed wall distance. Remove the `~30×` claim and the causal link between core bypass and damping.

---

## 2. Moderate Findings

### M1. Mean-wake modification versus wall shear (2×2 decomposition)

`base_forcing = True` holds each base exactly steady under each operator, which isolates the two effects. Columns use `α_1T` for the bell and `α_ch` for the straight cylinder, all at `n_θ = 40`.

| Case | slip on axi or uniform base | slip on **no-slip wake** | no-slip walls on axi or uniform base | no-slip on wake (Entry) |
| :--- | :---: | :---: | :---: | :---: |
| Straight cold `1T` | `−0.14063` | `−0.15122` (**`−0.01059`**, `66%`) | `−0.14560` (`−0.00497`, `31%`) | `−0.15674` |
| Bell cold `1T` | `−0.11077`† | `−0.12795` (**`−0.01718`**, `73%`) | `−0.11674` (`−0.00597`, `25%`) | `−0.13429` |
| Bell hot `tri50_clip` `1T` | `−0.10472`† | `−0.11903` (**`−0.01431`**, `65%`) | `−0.11413` (`−0.00941`, `43%`) | `−0.12685` |

† Slip on axi base with `base_forcing` (see M2). Without forcing the values are `−0.11205` and `−0.10554`.

- About two thirds of the `n_θ = 40` increment comes from the **mean-wake modification** (slip walls on the no-slip wake). Only one third comes from oscillatory wall shear on the blades. The two effects add almost linearly (interaction ≤ `+0.0016`).
- The wall-shear part (`−0.005` to `−0.009`) is 1.5–3× the analytic Stokes value (`−0.003`), as expected for an unresolved first-order wall gradient. The Entry attributes the boost to "acoustic Stokes boundary-layer shear on the 10 wetted baffle faces". The data show that this is the smaller part.
- Caveat: the "no-slip on axi base" column needs a large artificial body force (`init_rhs = 9.4e-2`), so read it as an indicator, not a physical state.

### M2. Slip-baffle viscous boundary defect and base drift

In `simulate_3d_ns` (and in `relax_3d_noslip_wake_lts`), `VG_wL` and `VG_wR` are set to `0` on all baffle faces for both slip and no-slip walls. This removes the wall normal viscous stress `τ_θθ = μ[2(∂_θw + v)/r − (2/3)∇·u]` from the `θ`-momentum balance of baffle-adjacent cells. For an axisymmetric field `τ_θθ` is uniform in `θ`, so interior faces cancel but baffle faces do not.

- Measured: the axisymmetric bell base, which is steady without baffles (`init_rhs = 8.20e-8`), has `init_rhs = 8.76e-5` with 5 slip baffles. The maximum is in `ρw` at the baffle-adjacent cells, `x ≤ 0.45`, `η ≥ 0.42`, and it decreases with `x` from the faceplate. The straight uniform base has `τ_θθ = 0` and stays clean (`7e-15`).
- Consequence: every slip bell run (linear and nonlinear) starts from a non-steady base. My quiescent runs (`A = 0`) show that `e_ch` jumps to a static floor of **`2.02e-12`** by `t ≈ 10` and stays there to `t = 140` (cold, hot, and nonlinear with cavities and feed). The floor has `e_1T ~ 1e-46`, so `α_1T` fits are clean. But `α_ch` fits whose `e_ch_end` is only `3.6e-12` are biased:

| Cold bell slip (`α_ch`) | Entry (unforced) | Forced (true steady base) | No-slip | Entry change | Corrected change |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1T` | `−0.09325` | `−0.10868` | `−0.13255` | `+42.14%` | **`+21.96%`** |
| `2T` | `−0.07371` | `−0.08660` | `−0.15949` | `+116.36%` | **`+84.17%`** |

- The nonlinear slip claims are safe: the smallest slip energy (`1R`, `6.63e-11`) is 33× above the floor. The `r_b = 0` bell slip base has the same defect (`1.04e-4`).
- The no-slip runs are not affected at the base level, because the relaxed wake includes the same (missing) stress. The wake itself is still computed with `τ_θθ,wall = 0`.

**Required:** Supply the wall `τ_θθ` from a one-sided evaluation, or re-relax the slip bell base with baffles present. Refit all bell `e_ch` slip numbers.

### M3. The full-span `r_b = 0` penalty does not appear in the bell

The missing Experiment 2 run `lin_bell_cold_rb00_slip_1T` (`32×10×40`) gives `α_1T = −0.13857`, `ω = 1.5260`. With the Entry's `lin_bell_cold_rb00_ns_1T` (`α_1T = −0.15013`, `ω = 1.5405`), full-span no-slip *increases* bell `1T` damping by **`+8.3%`** (`α_ch`: `−0.0621 → −0.1078`, but the slip `e_ch` is drift-contaminated as in M2). So:

- "full-span `r_b = 0.0` with `98%` near-axis stagnation drops to `−0.63%`, showing the exact transition toward 2D's penalty" rests on one straight-cylinder point only. Dead End #19(c) also overgeneralizes it.
- The full-span cases run at `ω ≈ 1.52–1.54` (a baffle-split `1T` branch), not at `1.72`. The slip-versus-no-slip comparison at `r_b = 0` is therefore at a different acoustic state than at `r_b = 0.42`.
- Analytic Stokes theory predicts a *larger* blade loss at `r_b = 0` (`−0.0118` vs. `−0.0032`). This again points to non-Stokes (mean-wake and grid) effects at `n_θ = 40`.

### M4. Sector clipping: the mechanism is different and the quench is on a knife-edge

`sector_clip = True` changes both the clip and the Gaussian width. For `n_θ = 40`, `1.5Δθ = 0.2356`, and the actual footprints are:

| Config | shroud `1T` `σ_θ` | shroud `2T` `σ_θ` | mid-ring `σ_θ` | clipped at `π/5`? | shroud `σ_o` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tri50_seg` | `0.317` | `0.236` | `0.317` | no | `0.14` |
| `tri50_unclip` | `0.543` | `0.236` | `0.317` | no | `0.24` |
| `tri50_clip` | `0.276` | `0.276` | `0.276` | yes (`2.27σ`) | `0.24` |

The clip also *widens* the `2T` and narrows the mid-ring ports.

**Linear** (`α_1T`, hot bell slip; `r_nl = 0`, so `σ_o` has no effect):

| Footprint | unclipped | hard-clipped |
| :--- | :---: | :---: |
| Wide (`unclip` widths) | `−0.06564` | **`−0.11671`** |
| Narrow (`clip` widths) | `−0.10167` | `−0.10554` |
| `seg` widths | `−0.10487` | n/a |

- Hard-clipping the *wide* footprint alone gives the best linear margin (`−0.1167`). Narrowing alone recovers `−0.1017`. Each change alone is sufficient linearly, so "strictly required" is not correct. Cross-baffle leakage is real: clipping the wide footprint gains `+0.051`.

**Nonlinear** (`A₀ = 0.04`, slip, `t = 140`):

| Config | `p_peak` | `E_wave` | Tail slope | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| `tri50_clip` (Entry) | `0.751%` | `4.51e-6` | `−0.0156` | decays (confirmed to `t = 220`) |
| Same widths, **no hard clip** | `5.24%` | `2.03e-4` | `+0.0117` | `1T1L` grows |
| Clipped, **`σ_o = 0.14`** | `3.13%` | `6.17e-5` | `+0.0100` | `1T1L` grows |
| `tri50_seg` (fresh, `t = 160`) | `5.93%` | `2.96e-4` | `+0.0099` | `1T1L` grows |

- The hard clip at `2.27σ` cuts only about `2%` of the Gaussian weight and changes linear `α_1T` by just `0.004`. Removing it still changes `0.75%` decay into a `5.2%` growth. Restoring the tight neck has a similar effect. The `5.0%` quench at `A₀ = 0.04` therefore sits just inside the triggering basin. Two independent small perturbations each push it out. The "Sector-Clipped Port Law" should be presented as a marginal point design, not a robust law.

### M5. The large-bomb `A₀ = 0.06` slip case keeps growing, and `1T` itself regrows

Fresh `N_clpA06` run (reproduces the cache bit-for-bit to `t = 120`), extended to `t = 150`:

- `p_peak`: `1.57%` (`t ≈ 120`) → `2.02%` (`t ≈ 140`) → `2.15%` (`t ≈ 150`). Late mean `3.76%` over `[127.5, 150]` vs. Entry `2.53%`. `E_wave`: `5.0e-5 → 1.33e-4`. Tail slope `+0.0139`.
- `e_1t` window slopes on the Entry's own cache are `[−0.043, −0.050, −0.051, +0.019, +0.017]` for the windows `[0.3, 0.5]`, …, `[0.9, 1.0]·T`. On the fresh run to `t = 150` the tail slope is `+0.0147`. The Entry statement "unprojected mode grows while `1T` decays `−0.0084`" hides a late `1T` regrowth: the `[0.65T, T]` window averages over the turn-around.
- So the `5.0%` slip ceiling lies inside `A₀ ∈ (0.04, 0.06]`, as stated. But the `A₀ = 0.06` state is a growing coupled `1T + 1T1L` state, not a pure unprojected cascade with a decaying `1T`.

### M6. Missing `k = 0` run and `36×12×40` overclaim

- Experiment 4 has no `bulk_k0` run. The "simultaneous all-6-mode quench (… `k = 0`)" in the Entry title, Section 6, Law #20, and Section 3 of SYNTHESIS relies on `E_mean` decay inside the other runs plus Entry 016. In the no-slip `1T` run that I extended to `t = 220`, the late state is dominated by `m = 0` (`E_mean = 1.16e-9` vs. `e_ch = 7.6e-10`). Its slowest windows decay at only `−0.004` to `−0.015`. A dedicated `bulk_k0` run is needed.
- SYNTHESIS Section 3 says "`36×12×40` converged no-slip all-6-mode smooth-bell quench". Only `1T`, `st1T`, and `1L` ran on `36×12×40` (3 of 6).

---

## 3. Stress Test Results Requested by the Coordinator

### ST1. No-slip viscous flux and sign audit (both `relax_3d_noslip_wake_lts` and `simulate_3d_ns`)

- **Face convention:** face `f` lies between cells `f−1` and `f`. `res[cell j] += VG_L[j+1] − VG_R[j]`. `u_t[:, :, :-1]` at index `f` is cell `f−1` and `u_t[:, :, 1:]` is cell `f`.
- **Sign:** `tau_xL = −μu_{f−1}/(½r_θfΔθ)` is the `+θ`-face traction on the left cell from a wall at rest (`∂u/∂n = (0 − u)/(Δ/2)`). It decelerates. `tau_xR = +μu_f/(½r_θfΔθ)` enters with `−S_th`, so it also decelerates. The same holds for `tau_r`. **The signs are correct.**
- **Factor of 2 and metric:** the half-cell distance `½ r_θf Δθ` is correct for a first-order one-sided gradient. `S_th = ∫R dx · Δη` is the correct meridional face area in the curved bell. **Correct.** The scheme is only first-order at the wall (see C1).
- **Inviscid wall flux:** with mirror states, HLLC gives `s* = 0`, so the tangential momentum fluxes cancel exactly. Mass and energy are zeroed. **Correct.**
- **Adiabatic and zero-work:** `VG_e = 0` (no work since `u_wall = 0`, plus `q_θ = 0`). **Correct.** Conservation reproduces to `1e-16`.
- **`VG_w = 0` defect:** see M2.
- **Cell-center `du_dt_c, dv_dt_c, dw_dt_c`:** both solvers use fluid-side one-sided differences `(u_1 − u_0)/Δθ` (Neumann-type) and ignore `u = v = w = 0` at the wall. These terms feed `τ_xθ` on `x`-faces, `τ_rθ` on `r`-faces, the divergence, and the hoop stress. A true Dirichlet stencil (quadratic through the wall) gives:
  - wake: `max|ΔP| ≤ 1.3e-3` (`ρw`), `u_tip_min` `0.0802 → 0.0806`, bypass unchanged (`5.94%`);
  - straight `1T`: `α_ns −0.15674 → −0.15332`, so the boost falls `+11.46% → +9.07%` (`−21%`);
  - bell hot `tri50_clip`: `α_ns −0.12685 → −0.12196`, so the boost falls `+20.2% → +15.6%` (`−23%`).
  - The sign holds, but the increment is stencil-sensitive at the 20% level.

### ST2. Is the boost physical? Not at `n_θ = 40`

See C1 and M1: azimuthal refinement, the 2×2 decomposition, `Re = 1000`, and the missing `r_b = 0` bell slip run (M3).

### ST3. Unprojected mode identification and long horizons

- **Normalization note:** `E_1T = 2|c_1|²` is about `2×E_wave` for a pure spinning `1T` (bare bell `E_1T/E_wave = 2.01`, `tri50_ax` `1.82`). The formula `E_wave − (E_1T + … + E_mean)` is therefore negative for clean modes (`−4.7e-3` for the bare bell). It is not a valid "unprojected energy". Use a common normalization.
- **Identification:** in every late `1T`-family run, `|c_{m=±1}|²` is dominated by the `cos(πx/L_A)` axial component (13–36× over `k = 0`). The explicit projection gives `E_1T1L ≈ 1.8 × E_wave` (about `90%` of it under the same factor-2 normalization). `E_3T` is ≤ `1.5%`, `m = ±3` and `m = ±4` are ≤ `1%`, and `m = 5` is ≤ `1e-6` of the total. **The mode is `1T1L`.** The `phi_1T` projection has no axial weight, so it is blind to `1T1L` by construction.

| Run (fresh) | `t_end` | `p_peak` | `E_wave` | `E_1T1L` | `E_1T` | `E_3T` | Tail slope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tri50seg_1T` | 160 | `5.93%` | `2.96e-4` | `5.27e-4` | `1.97e-5` | `2.8e-7` | `+0.0099` |
| `tri50clp_A06` | 150 | `3.76%` | `9.52e-5` | `1.55e-4` | `7.16e-6` | `1.4e-6` | `+0.0139` |
| `clp50_slip_1T` | 220 | `0.175%` | `2.63e-7` | `4.86e-7` | `6.68e-9` | `1.9e-11` | `−0.0198` |
| `clp50_ns_1T` | 220 | `0.011%` | `1.31e-9` | `8.50e-10` | `1.52e-11` | `2.6e-15` | `−0.0310` |

- **Long horizons:** the `35×` gap in `clp50_slip_1T` is the `1T1L` mode, and it **decays cleanly** to `t = 220`: `p_peak` `0.675% → 0.304% → 0.203% → 0.137%` (`t ≈ 140, 180, 200, 220`), window slopes `−0.0164, −0.0198, −0.0196` on `[100,140], [140,180], [180,220]`, with `α_1T1L` close to `α_1T`. The no-slip run decays to `0.008%` at `t = 220` (`α_1T ≈ −0.039`). Late-time no-slip energy is dominated by `m = 0` (M6). These quench claims are **confirmed**.
- `nl_bell36_clp50_ns_1T` to `t = 200`: decays cleanly (`0.391% → 0.128% → 0.035%` at `t ≈ 120, 160, 200`; `α_1T1L = −0.030` to `−0.035`). See Appendix A.

### ST4. Sector clip vs. `σ_θ` width vs. `σ_o`

See M4. Linearly, both narrowing and hard clipping each recover the margin. Nonlinearly, both the hard clip and `σ_o = 0.24` are individually necessary at `A₀ = 0.04`.

### ST5. Exactness and consistency

- **LTS vs. globally stepped wake** (same sector, `20×12×40` straight): `max|ΔP| = 1.9e-9` (`ρ`, `p`), `2.3e-10` (`u`). **Identical.** The global run needs `97,000` iterations vs. `25,750` for LTS (**`3.8×`**, not "`~9×`"). The full-grid tiling equilibrium reproduces (`init_rhs = 7.6e-10`, `9.3e-10`).
- **JSON vs. cache:** `summarize_lin` and `summarize_nl` recomputed from all cached pickles match the JSON with a relative difference of `0`.
- **Entry tables vs. JSON:** every entry in the tables of Sections 3.1, 3.2, 4, 5, and 6 matches (I checked all 17 nonlinear rows and all 9 penalty rows). Cuts: `1,021.6×`, `47,434×`, `32,685×`, `1,692,970×`, `445,475×`, `143,617×`. `r_nl` ratio `(0.24/0.14)² = 2.939`. Segmentation gain `82.2%`.
- **Text claims that do not match the data:**
  - "`rhs_max < 1e-9` in `81–149 s`": 2 of 6 wakes miss it (`wake_str_rb42_ref` `1.27e-8` at `max_iter`, `wake_bell_rb00_32` `9.83e-9` at `max_iter`). My fresh wakes took `128–293 s` under load.
  - SYNTHESIS Law #20 "`rhs_max = 6.3e-10–1.3e-8`": the JSON minimum is `7.55e-10`. `6.3e-10` does not occur.
  - "verified across both `32×10×40` and refined `36×12×40` grids": both have `n_θ = 40` (C1).
  - Script docstring: "`1.71×` (`−0.058 → −0.100`)", "worsens `1T` from decaying `3.22%` to locked `5.40%`", "Maps exact `A_eq = 0.015..0.060` triggering thresholds across … `tri50_seg_wide` … `tri60_seg`", and "out to `t = 140–160`" are stale or not implemented. Only `A = 0.02` (ax) and `A = 0.06` (clip, clp60) ran, and the maximum `t_end` is `140`.

---

## 4. Minor Findings

- **m1.** `core_bypass_vs_axi_pct` for the straight cylinder references the inlet core flux, not an axisymmetric base. The column label "vs. Axi" is inaccurate for straight rows.
- **m2.** The quench-cut ratios divide by the bare bell at `t = 100` (saturated) and by quenched runs at `t = 140`. The ratios grow without limit with `t_end` for decaying runs. State them as "at `t_end`", or quote decay rates instead.
- **m3.** In the slip baffle case, `dw_dt_c` next to the wall uses `(w_1 − w_0)/Δθ`. The slip mirror (`w` antisymmetric) implies `(w_1 + w_0)/(2Δθ)`. This is the same family of inconsistency as ST1, and it predates Entry 017.
- **m4.** The "Honest Limitation" item 2 says the straight `24×16×50` change "shrinks slightly … as the blade boundary layer is better resolved". In fact the boost halves per refinement step and extrapolates to about `+1.7%` (C1). This is the main result, not a limitation.
- **m5.** The `ω` column for `tri50_clip` changes `1.7194 → 1.7310` between slip and no-slip. This `0.7%` shift is larger than in every other row and goes unexplained. It matches the slip-on-wake value (`1.7310`), so it is a mean-wake (base-flow) frequency shift.

---

## 5. What Is Confirmed

- Signs, the factor `½rΔθ`, the face metric, and adiabatic zero-work no-slip walls are correct in both solvers. Mass and energy conservation hold to `1e-16`.
- The LTS 1-sector wake equals the globally stepped wake (`1.9e-9`), and 5-fold tiling is an exact full-grid equilibrium.
- The cache, JSON, and Entry tables are fully consistent.
- The linear `n_cav = 5` mid-ring segmentation gain (`−0.0571 → −0.1049`) holds at `n_θ = 40`.
- The `A₀ = 0.04` `tri50_clip` quench is genuine and long-lived under slip (`0.137%` at `t = 220`) and no-slip (`0.008%` at `t = 220`). Its residual is the `1T1L` mode, which decays at the `1T` rate.
- The core-bypass mass flux (`+4%` to `+8%`) is real.

## 6. Required Revisions (Summary)

1. Run an `n_θ` convergence study (at least `40, 60, 80`) for the no-slip increment in both the straight cylinder and the bell. Rewrite Law #20 and Section 4 around the converged `≈ +2%` value.
2. Remove the `~30×` shroud lift, the "core bypass prevents wake collapse" causality, and the `r_b = 0` "transition to 2D penalty". Add the bell `r_b = 0` slip run.
3. Fix the baffle-face `τ_θθ` (`VG_w`). Re-relax or force the slip bell base, then refit all bell `e_ch` slip numbers (`+42% → +22%`, `+116% → +84%`).
4. Add explicit `E_1T1L` (and a consistent normalization) to the diagnostics. Name the unprojected mode `1T1L`.
5. Describe the port result as a marginal point design (hard clip and `σ_o = 0.24` are each necessary nonlinearly). Map `A₀` thresholds properly.
6. Extend `tri50clp_A06` and report the late `1T` regrowth.
7. Add a `bulk_k0` run (`32×10×40` and `36×12×40`) or drop "all-6-mode". Fix the SYNTHESIS Section 3 "`36×12×40` all-6-mode" text and the Law #20 `rhs` range.
8. Update the stale script docstring.

---

## Appendix A: Refined `36×12×40` no-slip `spin_1T` to `t = 200`

Fresh run `N36_clp_ns_1T` (`36×12×40`, no-slip, `tri50_clip`, `A₀ = 0.04`, wall time `9,759 s`): this run is **confirmed as a clean quench**.

| Window | `α_ch` | `α_1T` | `α_1T1L` |
| :--- | :---: | :---: | :---: |
| `[80, 120]` | `−0.0229` | `−0.0384` | `−0.0226` |
| `[120, 160]` | `−0.0295` | `−0.0298` | `−0.0299` |
| `[160, 200]` | `−0.0323` | `−0.0344` | `−0.0351` |

- `p_peak`: `0.391%` (`t ≈ 120`) → `0.128%` (`t ≈ 160`) → `0.035%` (`t ≈ 200`). Late `E_wave = 2.21e-8`, `E_1T = 6.89e-10`, `E_1T1L = 3.42e-8`, `E_3T = 8.2e-13`. Late `m = 0` energy (`|c_0|² = 5.4e-9`) dominates the pressure field.
- The `t = 120` "`0.437%`" refined value is the slow `1T1L` mode (`E_1T1L ≈ 1.7 × e_ch`). That mode decays at `≈ −0.03` after `t = 120`, so there is no regrowth.

## Appendix B: Run Inventory (fresh, `/tmp/peer_review_017/runs`)

Wakes: `wk_str_dir`, `wk_bell_dir`, `wk_str_th60`, `wk_str_th80`, `wk_bell_th60`, `wk_str_re1000`, `wk_str_global`.
Linear: `L_str{60,80}_{slip,ns}`, `L_bell60_{slip,ns}`, `L_str_re1000_{slip,ns}`, `L_str_dir_ns`, `L_bellhot_dir_ns`, `L_{str,bellcold,bellhot}_slip_on_wake`, `L_str_ns_on_unif`, `L_bell{cold,hot}_ns_on_axi`, `L_bellcold_rb00_slip`, `L_bellcold{,2T}_slip_forced`, `L_bellhot_clp_slip_forced`, `L_unc_widths_clipped`, `L_clp_widths_unclipped`, `Q_bellcold_slip_drift`, `Q_bellhot_clp_slip_drift`.
Nonlinear: `N_seg_1T` (`t = 160`), `N_clpA06` (`150`), `N_clp_slip_1T` (`220`), `N_clp_ns_1T` (`220`), `N36_clp_ns_1T` (`200`), `N_clpW_noclip` (`140`), `N_clp_so14` (`140`), `Q_bellnl_clp_slip_drift` (`140`).
