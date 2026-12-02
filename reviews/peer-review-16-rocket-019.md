# Peer Review #16: Rocket Combustion Entry 019 (3D Two-Phase Spray-Arrhenius Transonic Bell)

- **Reviewer:** Claude Opus 5.5 (`claude-opus-5-5`), independent adversarial cross-model audit (Orca worker `task_40b0380b68d5`)
- **Target commit:** `bdf8b3a` ("Add rocket-combustion Entry 019: 3D two-phase spray-Arrhenius transonic bell")
- **Date:** 2026-11-30
- **Files audited:** `rocket-combustion/entries/019-3d-spray-arrhenius-bell.md`, `rocket-combustion/sim/exp019_3d_spray_arrhenius_bell.py`, `rocket-combustion/results/exp019_metrics.json`, the three `exp019_*.png` figures, `rocket-combustion/SYNTHESIS.md` (Law #22, Dead End #21, Section 3), `rocket-combustion/README.md`, `README.md`, `HISTORY.md`.
- **Scratch work:** every script, log, base state and run pickle lives under `/tmp/peer_review_019/` (`exp019_instr.py` is an instrumented copy of the solver; `jobs.py` holds every run specification). Author cache `/tmp/exp019_cache/` was only read.
- **Fresh compute:** 60+ new 3D runs, 11 new axisymmetric reacting bases, 1D complex-step spectra at `nx = 32/48/64/96/128`.

## Overall Verdict: **Major Revisions**

The code is clean, conservative and bit-exactly reproducible, and several claims survive (exact `E_total` cancellation, no-slip upstream flame shift in direction, `+24%` retuning gain, linear stochastic response, Ranz–Marshall null result). But two of the three headline physics results do not survive axial grid refinement. The bare no-slip `1T`/`1R` linear instabilities, the `10.53%` spinning limit cycle and the `99.54%` standing "`1T + 1R` detonation" are `nx = 32` under-resolution artifacts: at `nx = 48` all of them decay. The `99.54%` value is also a mean over a still-growing signal (not a saturated state). The "static near-faceplate ignition-cell shift" is not near the faceplate, does not vanish under refinement, flips sign, and comes from a flame front that the `nx = 32` grid resolves with only 1–2 cells. The "two-phase spray, zero phenomenological closures" framing also overstates the model.

---

## 1. Executive Summary

| # | Claim in Entry 019 | Independent result | Status |
|---|---|---|---|
| A | Total mass and `E_total` conserved to `~1e-16`; code bit-exactly reproducible | Algebraic cancellation verified; fresh reruns of `bare_ns_nl_st1T` (t = 140) and `k0_p06_A04` (t = 140) are **bit-identical** to the cache in every history array; `exp019_metrics.json` recomputed from cache with **0 mismatches** | ✅ Confirmed |
| B | Steady flame centroid `x_f = 0.227` (no-slip) vs `0.380` (free-slip), "fully converged" | Converged only in `nr`. Under axial refinement `x_f(ns) = 0.227 → 0.261 (nx=48) → 0.290 (nx=32, x_stretch=1.5)`, `x_f(sf) = 0.380 → 0.556 → 0.579`. Ratio ns/sf `0.60 → 0.47 → 0.50`. 60–78% of the heat release sits in **1–2 axial cells** at `nx = 32` | ⚠️ Direction holds, numbers not converged |
| C | Bare no-slip bell genuinely linearly unstable (`1T = +0.0087`, `1R = +0.0096`) | `nr = 20`: `+0.0101` / `+0.0034`; `nθ = 60`: `+0.0097`. **`nx = 48`: `1T = -0.0094`, `1R = -0.0707`** | ❌ Refuted (axial artifact) |
| D | Bare `10.53%` spinning `1T` limit cycle; `99.54%` standing `1T + 1R` "detonation" (`15×` E) | `nx = 48`: both **decay monotonically** at `-0.0106` (`E: 3.5e-4 → 5.3e-5`, `p_max ≤ 1.03`). At `nx = 32` the standing run is **not saturated**: E grows 55× from t = 10 to t = 140, `max|p'|/p̄ = 299%`, `p_max = 3.33 = 4.2 p̄` at t = 140, tail slope `+0.0222` | ❌ Refuted |
| E | Static `0.6–1.4%` "near-faceplate ignition-cell shift" | Located at `x ≈ 0.28–0.34` (the flame front, 3–9 cells from the faceplate), exactly axisymmetric, in one radial band (`η ≈ 0.06`, `0.41`, `0.51` or `0.60` depending on run). Survives `nx = 48` and stretched x with **larger** amplitude and **flipped sign** (`+1.016% → -1.351% → -1.364%`). Shifted states have local `rhs ≈ 1e-5` (base `1e-9`) | ❌ Mislabelled; unresolved front-locking multiplicity |
| F | Reactant exhaustion kills subcritical `k = 0` chugging for `ψ ∈ [0.06, 0.35]`, `A_0 ≤ 0.12` | Reproduced in tested range. Linear `k = 0` damped for all `k_v ∈ {0.15, 0.25, 0.55}`, `θ_a ∈ {6.5, 9}`, `ψ ∈ {0.03, 0.06, 0.25}`, bare or controlled. But `k_v = 0.15`, `A_0 = 0.30` leaves a **`3.1%` AC `k = 0` chug at t = 100** (`ψ = 0.25`, check valve closing, slope only `-0.016`); linear margin falls 4–9× | ⚠️ Holds narrowly; "complete collapse" too strong |
| G | 1D complex-step anchor confirms the 3D results | 1D Jacobian is not grid-converged: `chug(ψ=0.25) = +0.0101 (nx=32) → -0.0070 (48) → -0.0123 (64)`; `1L = +0.0078 → +0.0069 → -0.0199`; `x_f = 0.303 → 0.327 → 0.369`; Newton fails at `nx ≥ 96`. 1D chug trend in ψ is opposite to the 3D `bulk_k0` trend | ❌ Anchor does not anchor |
| H | Thermal retuning `+24.3%` linear `1T` damping | `nθ = 60`: `-0.0924 → -0.1143` = **`+23.7%`**; `nr = 20`: `-0.0982 → -0.1247` = **`+27.0%`** | ✅ Confirmed (not tested at `nx = 48`) |
| I | Ranz–Marshall: "exact linear invariance"; no triggering at `β_u = 10/20` | Invariance is by construction (`Sh_eff − 1 = O(w²/ε_u)` ≈ `2.5e-6` at `A_0 = 1e-4`). No triggering at `2.5%` cavities (`β_u = 0/10/20`: AC `≤ 0.0016%`). In the baffles-only bell `β_u = 20` halves the late `1T` decay rate (`-0.043 → -0.024`) without triggering | ✅ No triggering confirmed; "invariance" is not a test; stripping is not inert |
| J | Stochastic ensemble is a linear forced response; no `k = 0` flip | `σ = 0.0005 / 0.002 / 0.004` (seed 11): `AC/σ = 420 / 410 / 436`, `E/σ² = 24.8 / 21.9 / 21.3`. `β_u = 10` changes nothing (`σ = 0.002` and `0.004`). Extended to t = 200 (bit-identical to t = 140): no escape; `k0` share fluctuates `8–29%` by window | ✅ Confirmed; hi-σ comparison confounded and single-seed |

---

## 2. Model and Code Audit

### 2.1 Equations and conservation (verified)
- `E_total = E + Q_c ρ_v + (Q_c − L_v) ρ_ℓ` has zero chemical source (`Q_c ω̇_r − L_v ω̇_v + Q_c(ω̇_v − ω̇_r) − (Q_c − L_v) ω̇_v ≡ 0`). Because the same clipped `ω̇_vap`, `ω̇_rxn` enter all three equations, the `np.clip(Y, 0, 1)` in `from_Q` does not break this identity, and the clips act only on flux and source evaluation, never on the conserved `Q`.
- Species fluxes are consistent at every boundary: the exact inlet flux sets `F_ρℓ = ρ_in u_in`, `F_ρv = 0`; the mirrored wall HLLC states give zero normal mass flux, so zero species flux; baffle faces zero mass, energy and species; `j_v = 0` at inlet, outlet and wall faces.
- The Arrhenius `arg` upper clip (`+12`) is never active for `T > 0`; the lower `T` floor `0.05` is never reached (observed `T_min = 0.326`).
- Positivity: the conserved `ρ_ℓ` reaches `3e-116` and `ρ_v` reaches `1e-15` in fresh runs, but no negative value ever appeared (minima tracked every record step in all fresh runs).
- Conservation test scope: `cons_spray_wavy_noslip` is a closed periodic `t = 2` test with `Y_ℓ = 0.2–0.4`. It does not exercise the inlet, outlet, feed, cavities or the near-zero `Y_ℓ` regime. The claim "strict species positivity `2.12e-4`" is trivial in that setup.

### 2.2 Gas-phase equation of state treats the "liquid" as an ideal gas (modelling)
`p = (γ − 1)(E − ½ρ|u|²)` uses the **total** density `ρ = ρ_g + ρ_ℓ`, and `T = p/ρ`. The "liquid" therefore carries full ideal-gas partial pressure, has no volume fraction, no droplet temperature, no drag or slip and no size distribution. The faceplate inflow is `Y_ℓ = 1` gas at `ρ = 2.4`, `T = 0.333`. The base has `Y_ℓ = 0.67–0.75` in the first cell and `Y_ℓ > 0.1` up to `x = 0.28`, exactly the zone that sets flame anchoring and the near-faceplate impedance. In a true dilute spray, only `ρ(1 − Y_ℓ)` contributes to pressure, and the equilibrium mixture sound speed drops by `O(√(1 − Y_ℓ))` there. The model is a legitimate **single-phase three-species gas with a two-step `A → B → C` chemistry** (endothermic step `L_v`, exothermic step `Q_c`). It is not a "two-phase spray" model. It also does not have "zero phenomenological closures": `k_v, α_p, α_T, A_rxn, n_rxn, θ_a, β_u, ε_u` (8 tuned constants) replace `κ_nl, ω_hp, τ_f`. The `α_p = 1` vaporization pressure exponent acts as a pressure-coupling index.

### 2.3 Documentation inconsistencies in code
- The module docstring says `Sh_eff = 1 + β_u (sqrt(v² + w² + ε²) − ε)/c_b`; the code uses `w` only and no `1/c_b`. The entry text matches the code.
- Figure 1(b) plots the analytic transfer function with hard-coded illustrative values (`ω_v = 0.55, ω_r = 1.8, α_vap = 1.1, α_rxn = 3.5`) that are never derived from the computed base. The caption suggests a derived result.
- `summarize_nl` `ac_rms` omits `1T1L` and `3T`, and `dom_mode` ignores `3T`. `ctrl_ret_sf_1T` is labelled a "`2T` residual" although `PE_3T = 2.7e-10 > PE_2T = 5.7e-11` there.

### 2.4 Bit-exact reproducibility (verified)
| Check | Result |
|---|---|
| Recompute every `summarize_nl` / `summarize_lin` value in `exp019_metrics.json` from `/tmp/exp019_cache/*.pkl` | 0 mismatches (tolerance `1e-12` relative) |
| Re-relax `axi_spray_14_ns` from scratch | identical `rhs_max = 9.24119405606125e-10`, `iters = 77000`, `x_f = 0.22667759232688722` |
| Fresh rerun `bare_ns_nl_st1T` (32×14×40, t = 140, 5464 s) | all 23 history arrays bit-identical (`max|diff| = 0`) |
| Fresh rerun `k0_p06_A04` (32×14×40, t = 140, 6948 s) | all history arrays bit-identical |
| Fresh rerun `lin_k0_p06` | `α_k0 = -0.1026` identical |
| Fresh `stoc_ns_hi_s11` extended to t = 200 | first 140 time units bit-identical to cache (`max|diff| = 0`) |

Every number in the entry tables and in `SYNTHESIS.md` Law #22 matches `exp019_metrics.json` to the quoted digits. Spot checks: `x_f`, `δ*`, `M_exit`, all `nl_k0_fold` and `nl_runs` rows, ensemble means and standard deviations, `dt` pair, `1.97× / 1.99× / 3.46×` ratios, `-4.7%` and `-9.0%` frequency shifts. Exceptions are interpretive (see §3) plus one internal mismatch: the 1D `DC` quoted as "`-0.213 to -0.214` across all ψ" is the `nx = 48` value only; `nx = 64` gives `-0.2224`.

---

## 3. Detailed Audit of Each Claim

### 3.1 Steady flame anchoring is resolved by 1–2 axial cells
Heat-release distribution `ω̇_rxn·dx` of the cached bases (radially averaged, chamber only):

| Base | cell 0 | 1 | 2 | 3 | 4 | 5 | cells for 90% |
|---|---|---|---|---|---|---|---|
| `axi_spray_14_sf` | 0.002 | 0.004 | 0.005 | 0.024 | **0.690** | 0.224 | 6 |
| `axi_spray_14_ns` | 0.011 | 0.181 | **0.599** | 0.112 | 0.037 | 0.022 | 4 |

Fresh axisymmetric bases (`tol = 1e-9` unless noted):

| Base | `rhs_max` | `x_f` |
|---|---|---|
| ns `nx = 32` (author) | `9.24e-10` | `0.227` |
| ns `nx = 48` | `8.95e-10` | **`0.261`** |
| ns `nx = 32`, `x_stretch = 1.5` | `5.46e-8` | **`0.290`** |
| ns `nx = 64` | `1.68e-3` (**did not converge** in 400k iterations) | `≈ 0.274` |
| sf `nx = 32` (author) | `9.91e-10` | `0.380` |
| sf `nx = 48` | `1.00e-9` | **`0.556`** |
| sf `nx = 32`, `x_stretch = 1.5` | `8.75e-10` | **`0.579`** |

The upstream no-slip shift is robust in direction (ns/sf `= 0.60, 0.47, 0.50`), so the boundary-layer anchoring mechanism is plausible. The absolute positions move by 15–28% (ns) and 46–52% (sf). "`x_f` fully converged between `nr = 14` and `nr = 20`" holds only radially.

### 3.2 1D complex-step anchor (fresh, `exact_1d_spray_spectrum`)
| `nx` | `rhs` | `x_f` | DC (ψ=0.25) | chug ψ=0.25 (α, ω) | chug ψ=0.06 | 1L ψ=0.25 | quasi-3D `1T` |
|---|---|---|---|---|---|---|---|
| 32 | `~0` | 0.303 | -0.192 | **+0.0101**, 0.203 | **+0.0259** | +0.0078 | +0.0186 |
| 48 | `2.3e-13` | 0.327 | -0.2135 | -0.0070, 0.158 | -0.0275 | +0.0069 | +0.0201 |
| 64 | `4.8e-14` | 0.369 | -0.2224 | -0.0123, 0.134 | -0.0518 | **-0.0199** | +0.0205 |
| 96 | **0.23** (Newton failed) | 0.474 | — | — | — | — | — |

Findings:
- The 1D chug and the 1D `1L` change sign with `nx`. The entry's "`1L` mildly unstable" holds only at `nx = 48`, and `nx = 64` (already computed by the author, `s0_p25_nx64.ac_alpha = -0.01985`) contradicts it.
- The 1D `DC` eigenvalue is a non-oscillatory real mode (it is the same `-0.214` for a rigid feed `ψ = 100`). It is not related to the 3D `bulk_k0` rate. The comparable 1D quantity is the chug mode, which is about 4–25× less damped than the 3D `bulk_k0` fit and has the **opposite ψ trend** (1D: less damped as ψ grows; 3D: more damped). The 1D model (compact choked outlet at `x = L_a`, Rusanov, no nozzle, no cavities) does not anchor the 3D bell quantitatively.
- `H_p(0) = 0` is a direct consequence of steady mass balance with **complete burnout**. It is not an independent "automatic DC-blocking" property. With `θ_a = 9` the base leaves `Y_v(L_a) = 0.33` unburnt (`T_ch = 0.52`), and then a static pressure change alters the burnt fraction and `H_p(0) ≠ 0`. The claim must carry the condition "complete in-chamber burnout".

### 3.3 Root cause of the "static localized near-faceplate ignition-cell shift"
Fresh runs return the final 3D state. The `nθ = 10` proxy reproduces the `nθ = 40` value to all quoted digits (`1.0164%` vs `1.0162%`; `1.3876%` vs `1.3860%`), and the full `nθ = 40` rerun places the maximum in the same cell.

| Run | Grid | Late `P` | Location of `max|p − p_b|` | `max|ΔY_v|`, `max|ΔT|` in front cell | Final local rhs |
|---|---|---|---|---|---|
| `k0_p06_A04` (fresh, nθ=40) | 32 uniform | **+1.016%** | `x = 0.279` (cell 3), `η = 0.603`; zero azimuthal spread | 0.333, 0.191 (cell 2) | `2.0e-7` |
| `k0_p06_A04` (nθ=10) | 32 uniform | +1.016% | same | same | `1.0e-5` |
| `k0_p06_A04` (nθ=10) | **48 uniform** | **−1.351%** | `x = 0.292` (cell 5), `η = 0.512` | 0.423, 0.256 (cell 4) | `1.6e-5` |
| `k0_p06_A04` (nθ=10) | **32, x_stretch 1.5** | **−1.364%** | `x = 0.343` (cell 9), `η = 0.411`; 0.83% also in nozzle | — | `3.1e-5` |
| `k0_p12_A10` (nθ=10) | 32 uniform | +1.388% | `x = 0.279`, `η = 0.062` (axis band) | — | `3.1e-5` |
| `k0_p12_A10` (nθ=10) | 48 uniform | −1.563% | `x = 0.292`, `η = 0.184` | — | `8.9e-6` |
| `k0_p25_A30` (kv 0.55, nθ=10) | 32 | 1.388% (AC 0.0008%) | — | — | — |
| `k0_p06_A30` (kv 0.55, nθ=10) | 32 | 1.385% (AC 0.0041%) | — | — | — |

Diagnosis:
1. The offset is **axisymmetric** and sits in **one radial band at the ignition front** (`x ≈ 0.28–0.34`, 3–9 cells downstream of the faceplate), not "near the faceplate". The vapour mass fraction in the front cell jumps by `0.33–0.42`, so the front moves by about one cell inside that band. The volume-mean pressure barely moves (`p̄` shift `0.002–0.006%`, `√(2 PE_ch)/p̄ = 0.07–0.12%`), so `P = max|p'|` is a max-norm of a one-cell feature.
2. It is **not removed** by axial refinement (`nx = 48`, stretched x): amplitude grows from 1.0% to 1.35–1.56% and the **sign flips**. A converged physical bistability would converge in sign and location. This looks like a discrete front-locking multiplicity of an under-resolved stiff ignition front (van Leer reconstruction plus 1–2 cell flame), not a resolved physical flame-anchoring bistability.
3. The shifted states are only **quasi-steady**: `p_peak` drifts by `≤ 6e-5 %/time`, but the local residual is `1e-5` to `2e-7`, which is 2–4 orders above the `1e-9` base tolerance. Mass and energy stay conserved (the open-system invariant histories follow the pulse transient and then flatten).
4. Consequence: every "AC quenched" run with a nonzero offset (`k0_p06_A04`, `k0_p12_A10`, `ctrl_ret_ns20_1T`, `rm10/20_ctrl_ns_A06`, plus my `k_v = 0.55`, `A_0 = 0.30` runs at ψ = 0.06 and ψ = 0.25) ends on a different discrete base from the one the linear rates were measured on. The `P_late` column of the tables mixes this offset with dynamic amplitude.

### 3.4 Subcritical `k = 0` scope stress-test
Linear `bulk_k0` (`A_0 = 1e-4`, `nθ = 8`, 32×14, t = 70). Rates from envelope fits on `[6, 35]` / `[25, 70]`:

| Spray | ψ | Controlled (5 baffles + 5% ret.) | Bare (no baffles, no cavities) |
|---|---|---|---|
| `k_v = 0.55` | 0.03 | -0.0879 / -0.0902 | -0.0847 / -0.0977 |
| `k_v = 0.55` | 0.06 | **-0.1026** (reproduces) / -0.0969 | -0.0977 / -0.0860 |
| `k_v = 0.55` | 0.25 | -0.1749 / -0.1786 | -0.1697 / -0.0150 |
| `k_v = 0.25` | 0.03 / 0.06 / 0.25 | -0.086 / -0.082 / -0.103 | -0.092 / -0.084 / -0.099 |
| `k_v = 0.15` | 0.03 / 0.06 / 0.25 | -0.075 / **-0.025** / **-0.019** | -0.081 / **-0.011** / **-0.017** |
| `θ_a = 9.0` | 0.03 / 0.06 / 0.25 | -0.129 / -0.147 / -0.233 | -0.125 / -0.154 / -0.230 |
| free-slip bare `k_v = 0.55` | 0.06 / 0.25 | — | **+0.0375 / +0.0207** (see note) |

Large-pulse nonlinear `bulk_k0`, `A_0 = 0.30`, t = 100, `nθ = 10` (controlled unless noted):

| Spray, ψ | Late P | AC `k0` RMS | Tail slope | Behaviour |
|---|---|---|---|---|
| `k_v = 0.55`, ψ = 0.06 | 1.385% | 0.0041% | -0.0002 | AC quench plus static offset |
| `k_v = 0.55`, ψ = 0.25 | 1.388% | 0.0008% | -0.0003 | AC quench plus static offset |
| `k_v = 0.15`, ψ = 0.06 | 2.02% | **0.89%** | -0.0125 | slow decaying chug, check valve closes (`m_inj → 0`) |
| `k_v = 0.15`, ψ = 0.25 | 4.86% | **3.09%** | -0.0163 | `p̄` swings `±3–16%` for 100 time units; irregular envelope |
| `k_v = 0.15`, ψ = 0.06, bare | 2.04% | 0.92% | -0.0121 | identical to controlled: cavities do not matter for `k = 0` |

Findings:
- Within the entry's tested range the conclusion reproduces. No linear `k = 0` instability appears for any spray, ψ or wall tested, including bare bells and `ψ = 0.03`. Higher activation energy **increases** damping.
- Slower vaporization shrinks the linear `k = 0` margin by 4–9× (`-0.10 → -0.011` to `-0.025`), and at `A_0 = 0.30` it sustains a large irregular chug with check-valve closure that has not died by t = 100. Whether this is a slow transient or a fold cannot be decided at t = 100. "Complete collapse of subcritical `k = 0` chugging" is therefore a statement about `k_v = 0.55` and `A_0 ≤ 0.12` only.
- The 5% cavities are irrelevant for `k = 0` (bare ≈ controlled), so the cavities were not hiding a `k = 0` instability at ψ = 0.06.
- Note: the free-slip bare bell at `nx = 32` has a linearly **growing axisymmetric mode** (`+0.021` to `+0.038`, `ω ≈ 5.0`, 92% of its PE outside the `k0`, `1L` and `1R` bases). It is not a chug. It is the same unidentified growth behind `bare_sf_lin_1T α_ch = +0.0255`, which the entry attributes to a "`1T1L` waveguide eigenmode" although `PE_1T1L` falls during the fit window. At `nx = 48` the free-slip `α_ch` becomes `-0.0456`.
- Window sensitivity: the published linear `k = 0` rates depend on the fit window by up to 2× (ψ = 0.35: `-0.2098` on `[6, 35]`, `-0.1052` on `[35, 70]`; ψ = 0.25 `α_ch`: `-0.160` vs `-0.098`). Late windows reach the round-off floor (`e_ch ≈ 2.7e-17`). The monotone ψ trend and "7–11× stronger than Entry 018" are not robust to this.

### 3.5 Bare-bell instability and grid convergence
Linear (`A_0 = 1e-4`, ψ = 0.25, t = 36, window `[10, t_end]`):

| Run | Grid | `α_mode` | `α_ch` | `ω` |
|---|---|---|---|---|
| `bare_ns_lin_1T` (author) | 32×14×40 | +0.00870 | +0.00869 | 1.7972 |
| `bare_ns_lin_1T` | 32×**20**×40 | +0.01007 | +0.01005 | 1.7977 |
| `bare_ns_lin_1T` | 32×14×**60** | +0.00971 | +0.00971 | 1.7976 |
| `bare_ns_lin_1T` | **48**×14×40 | **-0.00937** | **-0.00944** | 1.7524 |
| `bare_ns_lin_1R` (author) | 32×14×8 | +0.00956 | +0.00917 | 3.5739 |
| `bare_ns_lin_1R` | 32×**20**×8 | +0.00338 | +0.00295 | 3.5733 |
| `bare_ns_lin_1R` | **48**×14×8 | **-0.07067** | **-0.07257** | 3.4167 |
| `bare_sf_lin_1T` (author) | 32×14×40 | -0.06434 | +0.02553 | 1.6767 |
| `bare_sf_lin_1T` | **48**×14×40 | -0.06041 | **-0.04560** | 1.5563 |
| `hot_iso_lin_1T` (author) | 32×14×40 | -0.09860 | -0.09818 | 1.6613 |
| `hot_ret_lin_1T` (author) | 32×14×40 | -0.12261 | -0.11984 | 1.6764 |
| `hot_iso_lin_1T` | 32×14×**60** | -0.09243 | -0.09238 | 1.6616 |
| `hot_ret_lin_1T` | 32×14×**60** | -0.11431 | -0.11286 | 1.6767 |
| `hot_iso_lin_1T` | 32×**20**×40 | -0.09817 | -0.09766 | 1.6315 |
| `hot_ret_lin_1T` | 32×**20**×40 | -0.12466 | -0.12010 | 1.6466 |

Nonlinear bare runs (`A_0 = 0.04`, ψ = 0.25):

| Run | Grid | Late P | AC RMS (`1T` / `1R`) | Late E | Tail slope | Behaviour |
|---|---|---|---|---|---|---|
| `bare_ns_nl_1T` (author) | 32×14×40, t=140 | 10.53% | 3.16% (2.23 / 0.08) | `1.13e-3` | -0.0011 | E peaks at t ≈ 50, then decays 13% by t = 140 |
| `bare_ns_nl_1T` | **48**×14×40, t=100 | 2.34% | 0.78% (0.55 / 0.002) | `6.3e-5` | **-0.0106** | **monotone decay**, `E: 3.5e-4 → 5.3e-5` |
| `bare_ns_nl_st1T` (author, fresh rerun identical) | 32×14×40, t=140 | 99.54% (std 58.0) | 15.90% (8.57 / 10.17) | `1.70e-2` | **+0.0222** | **still growing**: E per 10-unit window `4.9e-4 → 2.7e-2`; `max|p'|/p̄ = 299%`; `p_max = 3.33`; `T_max = 0.885` |
| `bare_ns_nl_st1T` | **48**×14×40, t=100 | 2.35% | 1.12% (0.79 / 0.03) | `7.0e-5` | **-0.0106** | **monotone decay**, no `1R` pumping |

Findings:
- Radial (`nr = 20`) and azimuthal (`nθ = 60`) refinement keep the bare no-slip `1T` unstable (+12% to +16% change). Axial refinement to `nx = 48` makes it **damped**, consistent with the flame-front cell count in §3.1. The `1R` instability also weakens at `nr = 20` and is strongly damped at `nx = 48`.
- The `10.53%` spinning limit cycle and the `99.54%` standing state are therefore products of the `nx = 32` under-resolved flame front. At `nx = 32` the standing case is a runaway, not a limit cycle. "Saturates", "limit cycle" and "detonation" (`SYNTHESIS.md` Section 3 says "`99.5%` standing `1T + 1R` limit cycles") are all unsupported. Peak temperature never exceeds `1.11 T_b`, so "detonation" has no basis even at `nx = 32`.
- The no-slip-versus-free-slip ordering survives at `nx = 48` (`-0.009` vs `-0.060`), so a weaker statement holds: "the adiabatic no-slip wall reduces bare `1T` damping by about `0.05`".
- The thermal retuning gain is grid-robust in `θ` and `r`: `+23.7%` at `nθ = 60` and `+27.0%` at `nr = 20` (vs `+24.3%`). The retuned rate holds at `-0.114` to `-0.125`. Both frequencies drop by about 2% at `nr = 20` (`1.676 → 1.647`), so the `1.69` retuning target is slightly high at `nr = 20`. The retuning was not tested at `nx = 48`, where the bare `1T` frequency also drops (`1.797 → 1.752`).

### 3.6 Ranz–Marshall stripping and marginal cavities
| Run (no-slip, ψ = 0.25, spin `1T`, `A_0 = 0.06`, t = 130) | Late P | AC RMS | `slope_1T_last20` | Verdict |
|---|---|---|---|---|
| 2.5% ret. cavities, `β_u = 0` | 1.016% | 0.0001% | -0.0254 | quench plus static offset |
| 2.5% ret. cavities, `β_u = 10` | 1.001% | 0.0009% | -0.0415 | quench plus static offset |
| 2.5% ret. cavities, `β_u = 20` | 0.926% | 0.0016% | -0.0804 | quench plus static offset |
| baffles only (no cavities), `β_u = 0` | 1.102% | 0.039% (`1T` 0.028%) | -0.0428 | slow decay |
| baffles only (no cavities), `β_u = 20` | 1.269% | **0.181%** (`1T` **0.128%**) | **-0.0238** | slower decay, 4.6× more `1T` at t = 130 |

Findings:
- Halving the cavity volume to `2.5%` does not create a marginal case: with 5 baffles the bell stays quenched at `β_u = 0, 10, 20`. The baffles alone already damp linear `1T` (`baf_ns_lin_1T = -0.0155`).
- In the truly marginal baffles-only bell, `β_u = 20` has a measurable **destabilizing** nonlinear effect: it nearly halves the late `1T` decay rate (`-0.043 → -0.024`) and leaves `4.6×` the `1T` AC amplitude at t = 130. It does not trigger a sustained cycle at `A_0 = 0.06`. Dead End #21 and the entry should say "weakens nonlinear `1T` decay; no triggering found up to `β_u = 20`, `A_0 = 0.06`", not "zero triggering effect".
- All of these runs again settle on the `0.9–1.3%` static flame-front offset (§3.3).

"Exact Ranz–Marshall linear invariance" (`hot_rm_lin_1T` equal to `hot_ret_lin_1T` to all printed digits) is true by construction: `Sh_eff − 1 ≈ β_u w²/(2ε_u) ≈ 10 × (1e-4)²/0.04 = 2.5e-6`. It is not a verification. Because `Sh_eff ≥ 1` always, stripping only rectifies, so it raises the mean vaporization rate and cannot inject first-order gain.

### 3.7 Stochastic ensemble
**Forcing projection (geometric bias).** `wf_noise(x)` is the radially averaged base `ω̇_rxn`, normalised to unit integral. It is 90% concentrated in 4 cells (ns) and 6 cells (sf). With chamber-normalised axial shapes, the forcing projects onto `x`-uniform modes (`k0, 1T, 2T, 1R`) with weight `0.660` on both walls. It projects onto `cos(πx/L_a)` modes (`1L, 1T1L`) with `0.635` (sf) and `0.813` (ns). Moving the flame upstream therefore raises the `1T1L/1T` and `1L/k0` forcing power ratio by **`1.64×`** (`0.924 → 1.517`) on purely geometric grounds. The observed `PE_1T1L/PE_1T` ratio changes only `0.37 → 0.43`, so the wall-dependent shares are not a clean dynamic signature.

**Modal completeness.** The listed modes hold only `46%` (ns) and `21%` (sf) of `PE_ch`. The rest sits in unlisted, flame-localised structure. "`1T` dominant 4/4 seeds" means `1T` is the largest of the listed fractions (`25%` and `12%` of the energy).

**Linearity (seed 11, no-slip, 5% retuned).**

| σ | `β_u` | P | AC RMS | `E_wave` | P/σ | AC/σ | E/σ² | `√(2PE)/p̄` /σ | k0 % | 1T % | 1T1L % | `p̄` late |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0005 (fresh) | 0 | 1.482% | 0.210% | `6.20e-6` | 2965 | 420 | 24.8 | 671 | 6.6 | 17.7 | 11.3 | +0.04% |
| 0.0020 (author) | 0 | 5.491% | 0.820% | `8.76e-5` | 2745 | 410 | 21.9 | 629 | 8.0 | 17.3 | 9.4 | +0.15% |
| 0.0040 (fresh) | 0 | 10.695% | 1.746% | `3.41e-4` | 2674 | 436 | 21.3 | 631 | 16.7 | 18.1 | 8.2 | +0.35% |
| 0.0040 (author `stoc_ns_hi_s11`) | 10 | 10.714% | 1.723% | `3.40e-4` | 2678 | 431 | 21.2 | 629 | 15.3 | 18.4 | 8.4 | +0.34% |
| 0.0020 (fresh) | 10 | 5.483% | 0.814% | `8.71e-5` | 2742 | 407 | 21.8 | 627 | 7.9 | 17.4 | 9.4 | +0.15% |
| 0.0040, t = 200 (fresh; window `[150, 200]`) | 10 | 10.371% | 1.729% | `3.7e-4` | 2593 | 432 | 23.1 | — | 15.8 | 17.9 | — | — |

**Long-time check (`stoc_ns_hi_s11` extended to t = 200).** The first 140 time units are bit-identical to the author's cached run. Per 20-unit window, `E_wave = 3.1–4.5e-4` with no trend (tail slope `+0.0022`), `P = 9.4–11.7%`, and the `k0` share fluctuates between `8.4%` and `29.1%` with no growth. So t = 140 was long enough to rule out delayed escape at this σ. But a single `[105, 140]` window gives a `k0` share uncertainty of about ±10 points, so the `k0` trend with σ in the table above sits within window noise. The mean-pressure rectification (`p̄` window means swing `±0.4–0.8%`) is also mostly window noise.

Findings:
- The response is near-linear (`AC/σ` constant to ±4%, `E/σ²` 12–14% sublinear at `σ ≥ 0.002`). The `σ = 0.0005` check confirms that `noslip_4seed` is a forced linear response.
- `β_u = 10` has no measurable effect at either `σ = 0.002` (`P: 5.483 vs 5.491`, `E: 8.71e-5 vs 8.76e-5`) or `σ = 0.004` (`P: 10.695 vs 10.714`), so the `stoc_ns_hi_s11` comparison is effectively a pure-σ test. Its "`1.97× / 1.99×`" ratios compare a **single seed** against the **4-seed mean**. Against the same seed they are `1.95× / 2.10× / 3.88×`.
- The `k0` share (`6.6 → 8.0 → 16.7%`) and the late mean pressure (`+0.04 → +0.15 → +0.35%`) rise with σ, but the t = 200 run shows that single-window `k0` shares fluctuate between `8%` and `29%`. This trend is therefore not significant without longer windows or more seeds. In any case it is far from Entry 018's `70.8%` flip.
- `P = 5.44%` vs `AC = 0.87%`: `P` is the spatial max of `|p − p_b|` over all chamber cells, which the narrow flame-zone forcing inflates. `P/AC ≈ 6.5–7` at every σ, and the DC offset is only `0.15%`, so a static shift does not inflate `P`.

---

## 4. Categorized Findings

### Critical
- **C1. Bare-bell instability is an axial under-resolution artifact.** At `nx = 48` (same `nr`, `nθ`, physics), `bare_ns_lin_1T = -0.0094` and `bare_ns_lin_1R = -0.0707`; nonlinear spinning and standing `1T` bombs decay at `-0.0106`. The `10.53%` limit cycle, the `99.54%` standing `1T + 1R` state, "`15×` wave energy", "confirming Law #8 and Law #17 without `κ_nl`", Headline #2 and `SYNTHESIS.md` Law #22 and Dead End #21(c) all rest on `nx = 32`. Root cause: at `nx = 32` 60–78% of the heat release sits in 1–2 cells.
- **C2. `bare_ns_nl_st1T` is not saturated and is mislabelled.** Fresh bit-exact rerun: E grows 55× from t = 10 to t = 140, tail slope `+0.0222`, `max|p'|/p̄ = 299%`, `p_max = 4.2 p̄`. The `99.54%` value is the mean of a growing signal (std `58%`). "Saturates", "limit cycle" (`SYNTHESIS.md` Section 3) and "detonation" (`T_max = 1.11 T_b`) are unsupported.
- **C3. The "static near-faceplate ignition-cell shift" is mislocated and unresolved.** It sits at the flame front (`x ≈ 0.28–0.34`), not at the faceplate. It is axisymmetric and confined to one radial band, and it persists with larger amplitude and **flipped sign** at `nx = 48` and with stretched `x`. The shifted states are only quasi-steady (`rhs 1e-5` to `2e-7`). The entry cannot claim "AC quenched" bases are the same base as the linear studies, and must not attribute the offset to `nx = 32` alone.

### Moderate
- **M1. "Two-phase spray" and "zero phenomenological closures" overstate the model.** The liquid is an ideal-gas species in `p = (γ − 1)ρe` with `Y_ℓ ≈ 0.7` near the faceplate. There is no volume fraction, droplet temperature, slip or size. Eight tuned rate constants replace three. Rename the model to "three-species two-step gas-phase kinetics" (or add a dilute-spray EOS with `p = ρ_g R T`) and list the closures.
- **M2. Flame anchoring is not axially converged.** `x_f(ns) = 0.227 / 0.261 / 0.290` and `x_f(sf) = 0.380 / 0.556 / 0.579` (`nx = 32 / 48 / 32-stretched`). The `nx = 64` base does not converge to tolerance. The "`40%` upstream, fully converged" wording must change to "about 50% upstream; absolute values change 15–50% under axial refinement".
- **M3. The 1D anchor is not converged and does not anchor the 3D results.** The chug and `1L` signs flip between `nx = 32/48/64`, Newton fails at `nx ≥ 96`, and the 1D chug ψ-trend is opposite to 3D `bulk_k0`. The author's own `s0_p25_nx64` shows `1L = -0.0199`. `DC = -0.214` is a non-oscillatory mode with no `k = 0` meaning. `H_p(0) = 0` requires complete in-chamber burnout (fails for `θ_a = 9`: `Y_v(L_a) = 0.33`).
- **M4. "Complete collapse" of subcritical `k = 0` holds only for fast vaporization.** At `k_v = 0.15`, `A_0 = 0.30`, a `0.9–3.1%` AC `k = 0` chug with check-valve closure persists to t = 100 (slope `-0.012` to `-0.016`), with or without cavities. The linear margin drops 4–9×. The claim needs an explicit `k_v` and `A_0` scope and a longer run.
- **M5. The modal basis misses most of the energy.** Listed modes hold 21–46% of `PE_ch` in the stochastic runs. `bare_sf_lin_1T α_ch = +0.0255` and the free-slip bare axisymmetric growth (`ω ≈ 5.0`, `+0.02` to `+0.04`) live outside the basis, and the "`1T1L` waveguide eigenmode" attribution is contradicted by the falling `PE_1T1L`. `ac_rms` and `dom_mode` omit `1T1L` and `3T`.
- **M6. Linear rates depend on the fit window.** `k = 0` rates change by up to 2× between `[6, 35]` and `[35, 70]`; the late windows hit the `2.7e-17` round-off floor. The ψ trend and "7–11×" comparison with Entry 018 need beat-free or modal (DMD or Prony) fits with uncertainty bars.
- **M7. Stochastic forcing carries a geometric wall bias, and the hi-σ comparison is confounded.** The upstream flame raises the `1L/1T1L` forcing power by `1.64×` purely geometrically. `stoc_ns_hi_s11` changes σ and `β_u` at once and is compared with the 4-seed mean. Report the σ-scaling against the same seed, and give modal shares with window uncertainty (`k0` share `8–29%` across 20-unit windows at `σ = 0.004`).

### Minor
- **m1.** The docstring Ranz–Marshall formula (`v² + w²`, `/c_b`) does not match the code (`w` only).
- **m2.** Figure 1(b) uses hand-picked transfer-function constants (`ω_r = 1.8, α_rxn = 3.5`) that the computed base never provides.
- **m3.** "Exact Ranz–Marshall linear invariance" is a structural identity (`O(w²/ε_u) ≈ 2.5e-6`), not a test. Do not cite it as verification. Also, "zero triggering" in the `5%` bell hides a real nonlinear effect: in the marginal baffles-only bell, `β_u = 20` halves the late `1T` decay rate (§3.6).
- **m4.** The conservation test (`periodic_bump`, `t = 2`, `Y_ℓ ≥ 0.2`) does not exercise the inlet, outlet, feed, cavities or near-zero species. Add an open-domain flux-budget check.
- **m5.** "`DC = -0.213 to -0.214` across all ψ" omits `nx = 64` (`-0.222`). The "`rhs = 2.3e-13`" value applies to `nx = 48` only.
- **m6.** The "`Zeldovich β_Z = 3.79 ≪ 8.5`, thermal-diffusively steady" remark is beside the point at `Le = Pr/Sc = 1`, where no diffusive-thermal instability exists.
- **m7.** `ctrl_ret_sf_1T` "tiny `2T` residual" is actually dominated by `3T` (`PE_3T/PE_2T ≈ 4.7`).
- **m8.** `P_late` mixes dynamic amplitude with the static offset in every table. Report `max|p'|`, `√(2PE_ch)/p̄`, `p̄` shift and AC RMS as separate columns.

---

## 5. Hardening Checklist (before upgrading to ✅)

**Code**
1. Add an axial grid study (`nx = 32 / 48 / 64` plus stretched `x` near the flame) for the bases, `bare_ns_lin_1T/1R`, `bare_ns_nl_1T`, `bare_ns_nl_st1T`, `bare_sf_lin_1T`, and one controlled `1T` and `k = 0` case. Fix the `nx = 64` relaxer non-convergence (smaller CFL, implicit chemistry, or a Newton–Krylov finish).
2. Resolve the flame front with at least 6–8 cells (axial stretching toward `x ≈ 0.2–0.6`, or a finer uniform `nx`) before drawing stability conclusions.
3. Save the final 3D state in every run, and report the final local rhs and the location of `max|p − p_b|`.
4. Either add a dilute-spray EOS (`p = ρ(1 − Y_ℓ) R T`, liquid volume fraction, liquid energy) or rename the model.
5. Extend the modal basis (`2L, 3L, 1T2L, 3T`, a radial-axial set), or use DMD, and include `1T1L` and `3T` in `ac_rms` and `dom_mode`.
6. Fix the Ranz–Marshall docstring and derive the Figure 1(b) constants from the base.

**Metrics and figures**
7. Re-run Exp 3A at a resolved axial grid and replace the `10.53%` and `99.54%` rows. If they stay at `nx = 32`, mark the standing run as "unsaturated runaway, t = 140" with its E history and `p_max = 4.2 p̄`.
8. Split `P_late` into dynamic and static parts (see m8) in every table and JSON block.
9. Report linear rates with window sensitivity, or modal fits, plus error bars.
10. Add the large-pulse slow-vaporization `k = 0` case (`k_v = 0.15`, `A_0 = 0.30`, `t ≥ 200`).
11. Add the same-seed σ-scaling table (`σ = 0.0005 / 0.002 / 0.004`, `β_u = 0`) and the k0-share trend.

**Entry 019 prose**
12. Remove "genuinely linearly unstable" for bare `1T` and `1R`, and "first-principles limit cycle" and "detonation". Restate as "at `nx = 32` the bare no-slip bell is weakly unstable; at `nx = 48` it is damped (`-0.009`) but still about `0.05` less damped than free-slip".
13. Re-describe the static offset as "a flame-front front-locking multiplicity at `x ≈ 0.28–0.34`, axisymmetric, not removed by axial refinement (sign flips), quasi-steady". Drop "near-faceplate" and "grid-resolution effect of `dx = 0.08`".
14. Qualify the `k = 0` collapse: "for `k_v = 0.55` and `A_0 ≤ 0.30`; at `k_v = 0.15` a large-pulse chug persists for 100+ time units".
15. Qualify `H_p(0) = 0` as requiring complete burnout, and drop the 1D anchor as "confirmation", or show a converged 1D spectrum.
16. Replace "two-phase spray / zero phenomenological closures" with an accurate model description and the list of tuned constants.

**`SYNTHESIS.md`, `README.md`, `HISTORY.md`**
17. Law #22: remove the `10.53%` and `99.54%` bare-bell claims and "`nr = 14 → 20` converged" (or add "radially; not axially"), qualify the `k = 0` collapse scope, and qualify "scaling linearly `1.99×`" (single seed, `β_u` confounded).
18. Dead End #21(c): restate as above. Dead End #21(d): relocate the offset to the flame front and drop "finer wall cells" as the cause.
19. Section 3 verified scope: remove "`99.5%` standing `1T + 1R` limit cycles" and "automatic DC-blocking" without the burnout condition.
20. Update `HISTORY.md` line 7 and the README status after the revisions.

---

## 6. Clean-Repo Confirmation

`git status -s` in `/Users/marcelolx/nearchx/math`, run before starting and again before finishing, printed an empty result both times:

```
$ git status -s
$
```

No file inside the repository was created, modified or deleted. The git-ignored `rocket-combustion/sim/__pycache__/exp019_3d_spray_arrhenius_bell.cpython-314.pyc` already existed before this review (mtime 2026-11-29 18:06, from the author's run). This review imported only the copy in `/tmp/peer_review_019/`, never the repository module. All Python ran as `uv run python -B` with `PYTHONDONTWRITEBYTECODE=1` from `/tmp/peer_review_019/`, and `/tmp/exp019_cache/` was only read.
