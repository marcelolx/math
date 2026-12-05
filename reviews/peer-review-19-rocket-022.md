# Peer Review #19: Entry 022 (commit `754b374`)

**Entry:** Non-Isothermal 3D Euler–Euler Spray: Coupled Thermo-Viscous Marble Damping, Priem–Heidmann Preheating Lag, van Albada Limiter Audit and k = 0 Chugging Trade-Off
**Reviewer:** Independent adversarial cross-model review (Claude Opus 5.5)
**Scratch work:** `/tmp/peer_review_022/` (all scripts, 3D stress runs in `runs/`). The repository stayed read-only: `git status -s` was clean at the start and at the end.

---

## Verdict: **Major Revisions**

The 11-equation C99 kernel is correct. An independent full-RHS pure-NumPy re-implementation matches it to ≤ 2.24e-15 across 36 configurations. The coupled thermo-viscous quartic is exact (symbolic re-derivation), and the PDE benchmark converges with grid refinement. Cached and fresh reruns are bit-exact, and `scripts/check_repo.py` exits 0.

But three of the four headline physics claims do not survive independent stress tests:

1. The linear k = 0 damping rates (`α_k0 = -0.00539 / -0.00818 / -0.01304`) come from a single damped-cosine fit over less than one oscillation period. They are window-dependent and change sign. An offset-aware fit (R² = 1.0000) gives **α_k0 ≈ +0.0006 to +0.0012 at τ_T = 0.55** and **+0.0014 to +0.0020 at τ_T = 1.50** (ψ = 0.25). The k = 0 mode is linearly neutral-to-unstable, so the "subcritical limit cycle" claim is false. Extended to t = 160, the 11.08 % cycle keeps growing slowly (peak 12.70 %).
2. The bare-1T stabilization is attributed to flame lift and thickening, but this is not isolated. Passive Marble–Temkin–Dobbins damping from the doubled liquid inventory alone predicts a shift of -0.0422 in the 1T rate. The observed iso → gate shift is -0.0426.
3. The Exp 4 claim that ψ = 0.65 gives *higher* stochastic RMS (9.13 % vs 8.17 %) comes from a single non-stationary 55-time-unit realization. The run is shorter than one k = 0 decay time. Extended to t = 110, the same ψ = 0.65 run drops to 3.15 % late RMS. A second seed reverses the ranking.

The blowout cliff bracket also rests on unconverged bases, and several prose numbers do not match the metrics JSON.

---

## Critical Findings

### C1. The linear k = 0 eigenvalues are unresolved, and the "subcritical" chugging claim is false
- `e3_ctrl_lin_k0_*` fits `p_mean` over t ∈ [10, 58] with `e21.fit_damped_cos`. That model has no offset term. With ω_k0 ≈ 0.11–0.14 the period is about 45–53, so the 48-unit window holds **less than one cycle**. The decay rate is then poorly conditioned.
- Window sensitivity at ψ = 0.25, τ_T = 0.55, using the same repo model: α = -0.00539 [10,58], **+0.00017** [5,58], -0.01116 [15,58], **+0.00438** [10,50], -0.01479 [20,58]. The sign is not determined.
- Adding a constant offset (the bulk A0 perturbation shifts mean chamber pressure) gives R² = 0.9993–1.0000 in every window:

| Case | Repo fit α (R²) | Offset-fit α, 5 windows | Offset-fit ω |
| :--- | :---: | :---: | :---: |
| ψ = 0.25, τ_T = 0.55 | -0.00539 (0.985) | **-0.00007 to +0.00116** | 0.137–0.140 |
| ψ = 0.45, τ_T = 0.55 | -0.00818 (0.994) | -0.0115 to -0.0133 | 0.123–0.128 |
| ψ = 0.65, τ_T = 0.55 | -0.01304 (0.998) | -0.0171 to -0.0206 | 0.116–0.121 |
| **ψ = 0.25, τ_T = 1.50 (new run)** | -0.00499 (0.985) | **+0.00141 to +0.00200** (R² 1.0000) | 0.139 |

- The entry tested the `bulk_k0` A0 = 0.15 "subcritical" cycle at **τ_T = 1.50**. It never ran the linear k = 0 case at τ_T = 1.50. My new run (`lin_k0_tT150`) shows that this configuration is **linearly unstable** in k = 0.
- Extended run `k0_tT150_A15_t160` gives |p_mean| peaks per 20 time units of 15.9, 10.6, 11.7, 11.1, 12.2, 11.5, 12.6, **12.7**. This is a slowly growing or saturating supercritical oscillation, not a subcritical attractor over a damped linear state.
- `ctrl_A08_t140` (k = 0 peaks 0.87 → 1.27) and `ctrl_A14_t160` (2.27 → **3.70**) keep growing past t = 55 and t = 80. This matches α_k0 ≥ 0 at ψ = 0.25, τ_T = 0.55.
- **Consequences:** "linearly damped, proving … a genuine subcritical … attractor" is wrong. The ratios "2.42×" and "1.52×" are artifacts of the fit model. ψ = 0.25 is at or past neutral stability for k = 0 under preheating, which is a stronger and more important result than the entry states.

### C2. The bare-1T stabilization mechanism is not isolated; doubled liquid loading explains it quantitatively
- The entry attributes the iso → gate 1T shift (-0.0138 → -0.0564, Δ = -0.0426) to preheating "lifting and thickening the flame". It never separates three candidate mechanisms: (a) thermal relaxation, (b) the Rayleigh phase change from x_f 0.316 → 0.493, and (c) the doubled chamber liquid inventory Z_ch 0.138 → 0.288 with its Marble drag.
- I evaluated the exact quartic with local Z(x, r) from each cached base, weighted by 1T acoustic energy (J1², chamber only):

| Base | Z_ch | Local-quartic passive α |
| :--- | :---: | :---: |
| hot48_iso_vl | 0.138 | -0.0295 |
| hot48_sink_tT055_vl | 0.135 | -0.0351 |
| hot48_gate_tT055_vl | 0.288 | -0.0717 |
| hot48_gate_tT150_vl | 0.292 | -0.0775 |

  The passive gate-minus-iso shift is **-0.0422**. The observed shift is **-0.0426**. Uniform-Z quartic values give the same picture: drag at Z = 0.138 gives -0.0591; drag plus thermal at Z = 0.288 gives -0.1397.
- The ω drop (1.694 → 1.450, -14 %) also fits Marble dispersion with heavier loading. With drag removed, the gate case gives ω = 1.583 (`lin1T_gate_nodrag`).
- A drag-off decomposition gives α = -0.0568 for gate no-drag and +0.0045 for iso no-drag. The iso no-drag base did not converge (rhs = 1.0e-2), and the drag-off gate base moves the flame (x_f 0.493 → 0.410, Z_ch 0.328). Turning off one mechanism changes the base flow, so a direct ablation is confounded.
- **Required:** state that the dominant stabilizer is consistent with passive two-phase loading damping. Any "flame-thickening" attribution needs a controlled decomposition, for example a matched-Z_ch isothermal case with raised Y_l_in or a lower kv.

### C3. The Exp 4 stochastic ψ comparison uses single, non-stationary, truncated realizations
- The k = 0 mode has 1/|α| ≥ 50–∞ and period ≈ 45–53. A 55-unit run is about one period, and p_rms is still rising (`e4_stoch48_s0040`: 1.7 → 2.0 → 5.8 → 4.9 → 12.3 per 10 units).
- Extended `psi065_s0040_seed22` to t = 110: per-20-unit RMS is 1.87, 5.11, 7.67, 6.84, 4.04, **3.15**. The reported "9.13 % late" sits on a transient peak.
- Second seed (33, t = 55): ψ = 0.25 gives **8.14 %** and ψ = 0.65 gives **6.54 %**. The ranking reverses. ψ = 0.45 with seed 22 gives 9.47 %. These differences are realization noise.
- **Required:** use multi-seed ensembles (≥ 3–5 seeds) and horizons of several k = 0 decay times (t ≥ 200), or report a PSD-based response estimate. Remove the "ψ = 0.65 still 9.13 %" conclusion.

---

## Moderate Findings

### M1. Blowout-cliff bracket rests on unconverged bases
- Cliff bases ran to t = 250 only, with rhs_max 4.9e-5 (0.40), **1.85e-3 (0.42)**, **1.95e-2 (0.45)** and 7.4e-4 (0.48). Extended runs:
  - T_boil = 0.40: converges at t = 650 (rhs 6.3e-11), x_f = 0.5453. This matches the entry.
  - T_boil = 0.42: converges at t = 1000 (rhs 3.6e-11), lit, x_f = **0.612** (entry 0.609).
  - T_boil = 0.45: lit at t = 1000 (rhs 2.4e-6), x_f = **0.750** (entry 0.703, a transient value), T_core = 0.768 (entry 0.773).
  - T_boil = 0.46: still lit at t = 1000 (rhs 7.9e-5, x_f 0.809, p_ch 0.843).
- So T_boil,crit lies in **(0.46, 0.48)**, not (0.45, 0.48). The 0.48 blowout state is also unconverged (rhs 7.4e-4). Rerun the cliff to convergence and report true steady x_f values.

### M2. The cold-bell "zero-confound" Exp 2A bases are not matched; this explains `Tl_end = 0.777`
- Cached bases: p_ch_mean = 0.848 (clean), 0.674 (isodrag), **0.633 (pureth)**, 0.687 (coupled). Z_ch = 0.361, **0.429**, 0.360 against a nominal 0.35. Gas T_core = 0.807, 0.771, 0.775, 0.783.
- Why T_l drops to 0.777: the open inlet BC injects gas isentropically from the local pressure (`rgi = ρ_in0 (p/P̄)^{1/γ}`). At p ≈ 0.63 the inflow gas is at T ≈ 0.8 (0.633/0.8)^{0.2} ≈ 0.76. The liquid still enters at T_in0 = 0.80 (e_l = 0) and relaxes toward the cooler gas. In `clean` and `isodrag`, T_l ≡ T_in by definition (c_l = 0), so 0.800 is trivial. The cold bell therefore carries an interphase heat flux from liquid to gas, plus case-dependent mean T and Z.
- In `pureth` (no drag), the liquid keeps its injection speed while the low-density gas accelerates. Z_ch rises 19 % above `coupled`. The quartic gives pure-thermal α = -0.0362 at Z = 0.429 against -0.0340 at Z = 0.36. This accounts for most of the 5 % non-additivity (-0.1687 vs -0.1604).
- **Required:** state the base mismatch, report Δα normalized by the actual Z_ch, and relabel "zero confound" as "no flame confound".

### M3. The limiter-collapse claim compares unlike sets
- The isothermal spread (0.0236) includes minmod. The heated "within 0.0022" spread excludes it (gate minmod = -0.0722). Like-for-like 3-limiter spread: iso 0.0236, gate **0.0158** (a 33 % reduction, not 10×). Like-for-like VL/vA spread: iso 0.0130, gate 0.0022.
- No isothermal 64xs run exists in this entry, so "collapses axial sensitivity" has no comparator inside the entry.

### M4. The "Priem–Heidmann" gate is a vaporization-rate sigmoid, not a heat-limited boiling model
- Latent heat comes from the gas energy at a rate independent of the droplet heat budget. Q_th keeps heating the liquid regardless of vaporization, so T_l relaxes to T_g ≈ 0.79 (Fig. 2 left), far above T_boil = 0.38. Physical droplets clamp near the wet-bulb or boiling temperature.
- At injection (T_l = T_in = 0.333), f_heat = 1/(1 + e^{0.94}) = **0.28**. The gate is never "off". At T_boil = 0.45 it is still 0.088.
- The energy bookkeeping is Kirchhoff-consistent: vapor enthalpy c_p T_in − L + c_l(T_l − T_in) equals L(T_l) = L + (c_p − c_l)(T_l − T_in). So conservation is exact. The physics label overstates the model. Rename it, or add the heat-limited vaporization split.

### M5. Control cavities stay tuned to the isothermal 1T frequency
`CAV_5PCT` uses wH = 1.69, but the heated 1T sits at ω ≈ 1.45. In a controlled linear 1T run (A0 = 1e-4, t = 18), retuning to wH = 1.45 changes the 1T envelope slope over [3, 16] from **-0.024 to -0.138**. All controlled-1T conclusions in Exp 3 and Exp 4 use a detuned controller. Retune the cavities, or report both tunings.

### M6. The van Albada limiter is not C^∞
Both the kernel and the entry return 0 for ab ≤ 0. For b = 1, ∂φ/∂a jumps from 0 (a < 0) to 1 (a > 0⁺). Van Leer jumps from 0 to 2. Both are C^0 at the extremum switch. Van Leer is also C^∞ inside ab > 0, so "smooth C^∞ with zero-derivative corner at a = b" does not distinguish the two. TVD bounds and symmetry are correct: φ_max = 1.207, no Sweby violations, exact symmetry under a↔b and (a,b) → (-a,-b). Separately, the 1e-30 ε damps slopes below about 1e-15 (φ(1e-16, 1e-16) = 0.02 × slope). This is harmless at the current amplitudes.

---

## Minor Findings

- **m1.** Entry §3 table: "48xs unforced A0 = 0 equilibrium drift 1.17e-7 % max". The JSON `48_eq_drift_gate_vl.p_rms_max` is **1.85e-8** (%).
- **m2.** Entry §1 and HISTORY: "27 matched bases (rhs_max = 1.27e-11 – 8.58e-11)". In fact 5 cliff bases have rhs 2.5e-7 to 1.95e-2, and `cold48_coupled` has 9.28e-11. The 1.27e-11 – 8.58e-11 range holds only for the 12 Exp 2B hot bases.
- **m3.** Exp 2A table and Fig. 1 label the cold bell "Z = 0.35". The actual Z_ch is 0.360–0.429 (see M2).
- **m4.** "e3_ctrl_gate_tT055_A14_t80: sustained 3.28 % peak" is still growing at t = 160 (3.70 %). "Sustained" understates it (see C1).
- **m5.** "50× end cut" is sensitive to amplitude and β_u. Bare gate at A0 = 0.14, β_u = 15 ends at 0.59 % (late 1.40 %). At β_u = 25, A0 = 0.08 it ends at 0.33 %, and at A0 = 0.14 it ends at 1.32 %. All decay, so the qualitative claim holds (the matched iso β_u = 25 case grows to 11.45 %). Quote ranges, not a single 50×.
- **m6.** Marble benchmark: the 1R ω error (0.13–0.19 %) is radial-grid dispersion of the clean reference. It is 0.38 % at nr = 14, 0.19 % at nr = 20 and 0.09 % at nr = 28, and only ≤ 0.04 % after clean-normalization. Report the clean-normalized values or an nr sweep. The 1R Δα error is 2.0e-3 at nr = 14 and 3.3e-4 at nr = 28. Halving the CFL changes nothing (time error is negligible).
- **m7.** The cache key hashes only the C kernel SHA and the config. It does not hash `exp022_*.py` or the e19, e20 or e21 helpers. A diagnostic change in Python would silently reuse stale pickles. Add a script hash.
- **m8.** `ni_max_inv_dt_c` leaves out β_u slip enhancement of the vaporization stiffness (it uses only kv). It is harmless here: the measured max |λ_src|·dt = 0.062 on a slip-perturbed β_u = 15, β_T = 10 base, against an RK2 limit of 2.

---

## Numerical Checks Table

| # | Check | Result | Status |
| :--- | :--- | :--- | :---: |
| 1 | Independent full 11-eq NumPy RHS (HLLC + Rusanov + 3 limiters + viscous + baffles + cavities + feed + sources) vs `NonIsoCKernel.compute_rhs`: curved bell (no-slip, 5 baffles, cavities, feed), bell slip, closed, closed no-slip + baffles, periodic bump, straight characteristic outlet + feed; × 3 limiters × {normal, empty or 3e-13 liquid cells} | max rel ≤ **2.24e-15** (36 configs); inviscid-only 1.97e-15 | ✅ |
| 2 | Pointwise interphase-source total-energy closure vs rl (0.3 → 0) | ≤ 9.7e-14 relative to dE_g/dt; ≤ 2e-14 for rl ≤ 1e-6 | ✅ |
| 3 | Symbolic re-derivation of the coupled quartic (κ_c = c_l/c_p, γ placement) | det(linear system) = c_v ρ0² s/(τ_T τ_v) × claimed quartic: **exact** | ✅ |
| 4 | Benchmark convergence nr = 14/20/28, coup_tT055 1T Δα err | 7.5e-4 / 2.7e-4 / **4.4e-5** | ✅ |
| 5 | Benchmark CFL 0.28 → 0.14 (nr = 20) | Δα change ≤ 1e-5 | ✅ |
| 6 | van Albada edge cases, symmetry, TVD region | 0 at a·b ≤ 0; exact symmetry; φ_max = 1.207; C^0 only at ab = 0 | ⚠️ (M6) |
| 7 | Source-stiffness RK2 margin (hot β_u = 15, β_T = 10 base + slip) | max \|λ\|·dt = 0.062 | ✅ |
| 8 | Fresh rerun vs cache (`e2a_cold48_clean_1T`, `e2b_lin_48_gate_tT055_va`, base `hot48_iso_va`) | bit-exact (≤ 1.7e-18; base 0.0) | ✅ |
| 9 | `scripts/check_repo.py` | PASS, exit 0 | ✅ |
| 10 | Linear k = 0, ψ = 0.25, τ_T = 1.50 (new) | offset fit α = **+0.0014 to +0.0020** (unstable) | ❌ (C1) |
| 11 | k = 0 window or model sensitivity, ψ = 0.25, τ_T = 0.55 | α ∈ [-0.0148, +0.0044] (repo model); offset fit ≈ +0.001 | ❌ (C1) |
| 12 | `bulk_k0` A0 = 0.15, ψ = 0.25, τ_T = 1.50 to t = 160 | k = 0 peak 11.1 → 12.7 %, not decaying | ❌ (C1) |
| 13 | ctrl ψ = 0.25 spin_1T A0 = 0.08 → t = 140; A0 = 0.14 → t = 160 | k = 0 peak grows 0.87 → 1.27 %; 2.27 → 3.70 % | ❌ (C1) |
| 14 | Passive local-quartic Marble shift iso → gate | **-0.0422** vs observed -0.0426 | ❌ (C2) |
| 15 | σ = 0.004, ψ = 0.65 extended to t = 110 | late 9.13 % → **3.15 %** | ❌ (C3) |
| 16 | Seed 33, σ = 0.004: ψ = 0.25 vs 0.65 | 8.14 % vs 6.54 % (ranking reversed) | ❌ (C3) |
| 17 | Cliff T_boil 0.42 / 0.45 / 0.46 to t = 1000 | lit, x_f 0.612 / 0.750 / 0.809 | ⚠️ (M1) |
| 18 | Cold bases p_ch / Z_ch | 0.848 / 0.674 / 0.633 / 0.687; Z 0 / 0.361 / 0.429 / 0.360 | ⚠️ (M2) |
| 19 | Cavity retune wH 1.69 → 1.45, controlled linear 1T envelope slope | -0.024 → -0.138 | ⚠️ (M5) |
| 20 | Bare gate stress: β_u = 25 A0 = 0.08/0.14; β_u = 15 A0 = 0.14; minmod A0 = 0.14 | all decay (end 0.33 / 1.32 / 0.59 / 0.16 %); iso β_u = 25 grows to 11.45 % | ✅ (m5) |
| 21 | Prose vs JSON: Exp 1, Marble table, Exp 2A/2B tables, Exp 3/4 tables | match, except m1, m2 | ⚠️ |

---

## Hardening Checklist

1. Replace the k = 0 single-cosine fit with an offset-aware (or Prony or matrix-pencil) fit over ≥ 3 periods. Run `e3_ctrl_lin_k0_*` to t ≥ 160 at both τ_T = 0.55 and τ_T = 1.50. Report window-sensitivity bands.
2. Add the missing linear k = 0 run at τ_T = 1.50, ψ = 0.25. Rewrite the "subcritical" claim based on the result (current evidence: linearly unstable, supercritical saturation).
3. Extend `e3_ctrl_gate_tT150_k0_t80`, `e3_ctrl_gate_tT055_A08` and `_A14_t80` to t ≥ 160. Report the late peak trend, not single 10-unit windows.
4. Find the neutral ψ_crit(τ_T) for k = 0 under preheating (for example ψ ∈ {0.25, 0.30, 0.35, 0.45}). Replace the "2.42×" and "1.52×" ratios.
5. Decompose the bare-1T shift. Add a matched-Z_ch isothermal case (raise Y_l_in or lower kv until Z_ch ≈ 0.288) and a local-quartic passive estimate in the metrics. Attribute the -0.0426 shift accordingly.
6. Rerun the blowout cliff to rhs < 1e-9 (t ≥ 1000), adding T_boil = 0.46 and 0.47. Report converged x_f and the corrected bracket (currently (0.46, 0.48)). Converge the 0.48 blown-out state too.
7. In Exp 2A, report the actual base p_ch, T and Z_ch. Normalize Δα by the actual Z_ch (or match Z_ch across cases). Explain the T_l = 0.777 inlet-BC heat flux. Replace "zero confound" with "no flame confound".
8. Report like-for-like limiter spreads: 3-limiter (iso 0.0236 vs gate 0.0158) and VL/vA (0.0130 vs 0.0022). Add an isothermal 64xs run before claiming axial-sensitivity collapse.
9. Rerun Exp 4 with ≥ 3–5 seeds and t ≥ 200 per ψ, or use PSD estimates. Remove the "ψ = 0.65 still 9.13 %" conclusion.
10. Retune the controller cavities to the heated 1T (wH ≈ 1.45), or report both tunings for every controlled run.
11. Rename the gate (for example "smooth vaporization-onset sigmoid"), or implement a heat-limited vaporization split that clamps T_l near T_boil. State that f_heat(T_in) = 0.28.
12. Correct the van Albada wording: C^0 at a·b = 0 and C^∞ for a·b > 0, as van Leer is.
13. Fix prose against the JSON: eq drift 1.85e-8 %, base rhs range (only 12 hot bases ≤ 8.58e-11; cliff bases up to 1.95e-2), and cold Z labels.
14. Report clean-normalized benchmark ω errors and add the nr = 14/20/28 convergence row.
15. Add a hash of the experiment Python sources (and the e19, e20 and e21 helpers) to the cache key.
16. Optional: add β_u slip enhancement to the vaporization stiffness term in `ni_max_inv_dt_c`.
17. Propagate all corrections to `SYNTHESIS.md` (rows 24 and 25), `HISTORY.md`, the README tables and the figure annotations (Fig. 3 middle and right panels).
