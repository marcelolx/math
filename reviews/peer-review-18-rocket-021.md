# Peer Review #18: Rocket Combustion Entry 021 (`e8d7da2`)

**Entry:** Polydisperse Multi-Bin Euler–Euler Spray, the SMD Acoustic-Damping Fallacy & Weber-Number Secondary Breakup
**Reviewer:** Independent cross-model adversarial audit (Claude Opus 5.5), read-only
**Scratch area:** `/tmp/peer_review_021/` (scripts in `scripts/`, stress runs in `stress/`, logs `*_log*.txt`)
**Repository state:** `git status -s` was empty before, during, and after the audit (see the last section).

---

## Verdict: **Major Revisions**

The numerical engine is sound. My independent pure-NumPy 14-equation **full** RHS matches the C99 kernel to machine precision on 6 geometries. Energy cancellation and RK2 convergence hold with active breakup, including a start with an empty fine bin. The analytical 2-bin Marble quartic is correct. Every prose number that I checked matches `exp021_metrics.json`, and the cached rerun reproduces the metrics bit for bit.

The two headline physics claims do not survive the stress tests:

1. The **"SMD Acoustic-Damping Fallacy" in the 3D reacting bell** is not Marble drag. The 3D ordering of coarse, SMD, and mass-mean contradicts Marble theory in sign. The bimodal-minus-SMD gap (about 0.0017) is about 10× smaller than drag theory predicts, and also about 10× smaller than the 48xs→64xs grid change. At `n_θ = 60` the "masked to marginal" SMD case is linearly unstable.
2. The **"Weber Secondary Breakup Paradox"** depends on the limiter and on the grid. Its "physical d²-law" parameter pairs are not d²-law consistent. With the same Regime B physics, minmod on 48xs decays to **0.77%** (van Leer: 19.88%), and 32xs decays to **0.50%**. The d²-consistent version of "Regime A Drag Rescue" (τ_f = 0.55, Λ_v = 9.09) **runs away to 22.76%**.

---

## 1. Independent Verification Summary (what passed)

| Check | Independent result | Script |
| :--- | :--- | :--- |
| Full 14-eq RHS (advection HLLC/Rusanov + MUSCL + axis + walls + baffles + viscous + 6 sources + breakup) vs `compute_rhs` | closed cylinder `9.5e-16`, closed + baffles `1.0e-15`, periodic wavy duct with baffles and viscosity `1.7e-15`, inviscid `1.7e-15`, wavy baffled bell with feed `1.4e-15`, straight duct with mode-2 characteristic outlet `1.8e-15`; breakup-rate sum `≤1.5e-15` | `scripts/numpy_rhs14.py`, `scripts/test_parity.py` |
| Same with edge cells (`rf = 0`, `rc = 0`, `rf = 5e-13`) | `≤1.3e-15` on 4 geometries; `1.2e-9` on the periodic duct (var 11, roundoff from dividing by `rf+EPS_LM ≈ 1e-12`, not a defect) | same |
| Continuous-RHS total energy cancellation (uniform periodic, all 6 sources, `w_brk` active) | rel `1.5e-13` (`rf = 0.08`), `1.4e-11` (`rf = 1e-3`), `6.7e-14` (`rf = 0`, limit u_f = u_c) | `scripts/energy_tests.py` |
| RK2 energy convergence with a **pure-coarse start** (`rf = 0`, empty fine bin) | `5.61e-8 → 1.27e-8 → 3.02e-9 → 7.35e-10` (**4.40×, 4.21×, 4.11×**); mass `≤9.6e-16`; positivity held | same |
| Stiff breakup (`k_brk = 2000`) with automatic `dt` from `pd_max_inv_dt_c` | stable, `min ρ_c = 7e-187 > 0`, energy `1.5e-9` | same |
| 2-bin Marble quartic and SMD (`τ_SMD = 0.165289`, `τ_mm = 2.525`) | `1T`: bi `−0.02538`, SMD `−0.05248` (2.067×); `1R`: bi `−0.06059`, SMD `−0.20790` (3.431×), all exactly as stated | `scripts/quartic.py` |
| Cached reproduction (repo tree copied to `/tmp`, run there) | `exp021_metrics.json` **identical** except `total_wall_s` | `repro_log.txt` |
| 32xs Regime-B base residual (`rhs = 1.41e-2`) contamination of Exp 4 | unforced controlled run on that base: late mean `0.087%` (5–8% of σ = 0.002 levels). Effect is small | `stress/floor32_ctrl_bu15_nonoise.pkl` |
| `48xs` controlled `A0 = 0.14` long horizon (t = 110) | windowed means `1.30% [35,45] → 1.12% → 0.71% → 0.54% → 0.30% [90,110]`; max in `[90,110]` is `0.45%`. **Slow quench confirmed**, no regrowth | `stress/ctrlA14_48_t110.pkl` |

---

## 2. Findings

### Critical

**C1. Regime B "Atomization Burst" depends on the limiter and on the grid. "Autocatalytic even at β_u = 0" is not a robust physical result.**
Bare 48xs Regime B (`τ_f = 0.05, Λ_v = 8, k_brk = 120, β_u = 0, A0 = 0.08, t = 55`), same physics:

| Variant | p'_rms end | mean [45,55] | slope ln p (t ≥ 40) | shattered | p_max | base x_f |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 48xs van Leer (entry) | 19.88% | 17.67% | +0.045 | 26.1% | 1.91 | 0.2946 |
| **48xs minmod** (only change: limiter) | **0.77%** | 0.91% | **−0.038** | **0.1%** | 1.23 | **0.2694** |
| **32xs van Leer** | **0.50%** | 0.69% | **−0.053** | **0.1%** | 1.20 | 0.2864 |
| 64xs van Leer | 16.36% | — | +0.064 | 16.4% | 1.72 | 0.2932 |

The runaway needs a bare chamber that is already unstable at `A0 = 0.08`. With minmod the base flame moves by `Δx_f = −0.025`, the chamber decays, slip never exceeds `s_crit` (dynamic slip `0.090`), and breakup never starts. The "paradox" is therefore conditional on a limiter-sensitive flame anchor. It is not an intrinsic breakup feedback. (Run files: `stress/bare_burst_bu0_48_minmod_t55.pkl`, `_32_t55`, `_64_t55`; minmod kernel copy only in `/tmp/peer_review_021/repro_minmod`.)

**C2. The regime parameter pairs violate the d²-law that the entry invokes. With consistent pairs, "Regime A Drag Rescue" does not exist.**
For Stokes drag `τ ∝ d²`. Under the d²-law (equal Sh), the mass-specific vaporization rate is `∝ 1/d²`. So **Λ_v = τ_c/τ_f exactly**. The entry pairs `τ_f = 0.55` with `Λ_v = 1` (consistent value **9.09**), "Crossover" with `Λ_v = 3`, and `τ_f = 0.05` with `Λ_v = 8` (consistent value **100**). It still labels Regime B as "physical d²-law vaporization scaling". The d²-consistent runs (48xs, β_u = 0, A0 = 0.08, t = 55):
- `τ_f = 0.55, Λ_v = 9.09`: **22.76%** (shattered 30.6%, p_max 2.11). This is the physical version of "Regime A", and it runs away harder than the no-breakup baseline (6.65%).
- `τ_f = 0.05, Λ_v = 100`: **20.73%** (shattered 58.7%, p_max 4.61).
Regime A survives only in a parameter pair (equal k_v for 9× smaller drops) that the stated physics forbids.

### Moderate

**M1. The 3D "SMD fallacy" is confounded. The 3D damping ordering contradicts Marble theory in sign.**
Quartic at the chamber loading `Z_ch ≈ 0.137` (bases: 0.137–0.141): `α_1T` bi `−0.0114`, SMD `−0.0281`, mm `−0.0259`, coarse τ = 5 `−0.0135`. Small-Z drag damping scales with `ωτ/(1+ω²τ²)`, so SMD (ωτ = 0.30) damps about 2.6× more than coarse (ωτ = 9.2) at **any** Z. Observed 48xs results:
- SMD `+0.00006` vs coarse `−0.00761`: SMD is **less** damped by 0.0077. Theory says SMD is more damped by 0.0146. **The sign is reversed.**
- mm `−0.01117` vs SMD `+0.00006`: theory says the two are within 0.002 with SMD more damped. 3D gives the opposite sign with an 0.011 gap.
- bi − SMD gap: observed `0.0017` vs theory `0.0168` (about 10× smaller).
- Pair I (fc0 τ = 0.55 vs fc100 τ = 5): theory Δ = `−0.045`, observed `−0.0064` (7× smaller).
The base flames differ (`x_f`: SMD 0.3212, bi 0.3107, mm 0.3039, coarse 0.2976; `n90` 14/12/11/9). In C1 the solver's growth rate moves by O(0.05) for `Δx_f = 0.025`. So the 3D differences are dominated by base-flow (Rayleigh) shifts, not by acoustic drag. The 3D table does not support "SMD falsely overpredicts damping" as a drag mechanism.

**M2. The "unstable vs. marginal" classification at 48xs depends on resolution.** Rerun with `n_θ = 60` (t = 32): bi50 `α_env = +0.00272` (cos `+0.00251`, pk `+0.00212`); SMD **`+0.00096`** (cos `+0.00076`, pk `+0.00003`). At `n_θ = 60` the SMD case is unstable, not "marginal/neutral". The gap (0.0018) keeps its sign. Separately, the 48xs→64xs change (`+0.015` for every spray model, with pure coarse flipping `−0.0076 → +0.0097`) is about 9× the bi − SMD gap.

**M3. The Richardson extrapolation is not valid as reported.** The refinement is axial only (`nx`, with `nr = 14` and `n_θ = 40` fixed). M2 shows `n_θ` alone moves α by `+0.0009` (bi) and `+0.0009` (SMD). The observed orders differ between near-identical configurations (`p = 1.23` bi, `1.84` SMD, `1.76` coarse), and the extrapolation shifts (`+0.035`, `+0.020`, `+0.026`) exceed the 64xs values themselves. With a common `p = 1.84`, bi `α_∞ = +0.038` (not +0.052). With `p = 1.23`, SMD `α_∞ = +0.048` (not +0.035). The headline gap `+0.0518 vs +0.0346` is an artifact of the different p values. Report a GCI band or drop α_∞.

**M4. "Regime A: Drag Rescue" only trims amplitude, and it does not stabilize at longer horizons** (48xs, t = 100):
- β_u = 0: no-breakup `8.38%` vs breakup `7.91%`. Both still grow (`d ln p/dt = +0.0045` vs `+0.0029`). At t = 55 the reported `6.65 → 6.57%` gap (1.2%) is smaller than the late-window std (0.16%).
- β_u = 15: `35.82%` vs `25.25%`, both still running away (`+0.024` vs `+0.019`; breakup p_max 2.27 vs 3.51).
- Stronger breakup (`s_crit = 0.065, k_brk = 240`, t = 55): `6.41%`, still growing (+0.0054).
"Drag Rescue" and "stabilizes" overstate the result. The defensible wording is "slows growth at the cost of a larger fine fraction".

**M5. Endpoint sampling inflates the control-package claims.** Fig. 3A shows every controlled trace at a shared beat minimum near t ≈ 42, rising at t = 45. Windowed means `[35,45]`: bu0 A08 `0.23%` (end 0.20), bu15 A08 **`0.45%`** (end 0.28, max 0.70), A14-48 `1.29%` (end 0.98, range 0.27–2.49), A14-32 `0.31%` (end 0.22). With late means the "92–101× below bare" becomes about **48–76×**. "8.5× cut" compares the peak (8.36%) to a single endpoint. My t = 110 run confirms an eventual slow quench of A14-48 (M5 is about reporting, not about the trend).

**M6. The stochastic "zero runaway escape" claim depends on the seed.** 48xs σ = 0.0040 to t = 70: seed 11 windowed means `3.53 → 3.93 → 3.19%` (bounded). Seed **22**: `4.06 → 4.31 → 4.93%`, max **8.33%**, p99 7.89%, shattering 2.13%, p_max 1.59. The upward drift does not resolve by t = 70. One seed through t = 35 cannot support "strictly bounded".

### Minor

**m1. Jensen's inequality does not make the SMD error "systematic".** The drag curve is concave only near `ωτ ≈ 1`. Counterexamples (1T, Z = 0.35, 50/50): `(20, 2)` SMD gives 0.83× the bimodal damping, `(50, 5)` 0.79×, `(0.5, 0.05)` 0.57×, `(0.02, 0.002)` 0.42×. In these cases the SMD surrogate **underpredicts** damping. Restrict the claim to bimodes that straddle the peak.

**m2. Cavity-damping fits are poor, and the reported estimator differs between modes.** `1T_sub r² = 0.827` (envelope `−0.0405` vs cos `−0.0867`). `1R_sub r² = 0.678` (cos `−0.0693` vs reported pk `−0.1442`). The entry reports the envelope for 1T and the most favorable peak estimator for 1R. Report all estimators, or report one estimator consistently.

**m3. The `s_we_ch_max` range is wrong.** "0.0564–0.0595 across every 48xs coarse-spray base" does not match the data. The 48xs bases span **0.0474 (mm) – 0.0606 (cross_bu15)**. 0.0564 is the 64xs bi50 value. Bases with `k_brk > 0` also carry a nonzero base breakup rate (`1.2e-5`–`8.7e-5`, outside the chamber), which the entry calls "zero".

**m4. Base convergence statement.** The tolerance is `1e-10`, but several bases stopped at `t_max = 400` above it. `e3_burst_bu0_48` (the β_u = 0 Regime B headline base) has `rhs = 1.25e-6`, so "converged cleanly to < 1e-6" applies to bu15 only.

**m5. `EPS_LM` makes the "exact algebraic cancellation" inexact at small `ρ_f`.** The continuous-RHS energy imbalance is rel `1.4e-5` at `rf = 1e-9`, `1.3e-3` at `1e-11`, and `7e-3` at `5e-13`. The cause is that `dE_brk` and fine drag work use the regularized `u_f = (m_f+ε u_g)/(ρ_f+ε)`. The time-integrated effect is bounded by the fine KE in such cells, so it is negligible in practice. Qualify "exact" in the prose.

**m6. Test naming.** "Closed wavy-bell invariants" runs `mode = periodic_bump` (a periodic wavy duct), not a closed bell.

**m7. Reproducibility hazards.** (a) Rerunning the script in place always dirties the repo, because `total_wall_s` is written into the JSON and the PNGs are regenerated. (b) The sim and base cache keys (`_cache_key`) hash only the config, not the kernel source. A kernel edit silently reuses stale results. Add the kernel SHA to the key, and move the wall time out of the tracked JSON.

**m8. The coupled-path Δt test is weak.** `Δt = 2e-4 / 4e-4` is far below the CFL step, and the test runs on the unconverged 32xs base. Agreement at `8.6e-5` is expected and does not stress the scheme.

---

## 3. Revision Checklist

1. Rerun Regime B (and the no-breakup baseline) with a second limiter (minmod) and report C1. Reframe the paradox as conditional on a bare chamber that is already unstable.
2. Replace the Λ_v values with d²-consistent `Λ_v = τ_c/τ_f` (9.09 and 100). Drop or relabel "Regime A Drag Rescue" (C2).
3. Remove the 3D "SMD fallacy" claim, or isolate drag from flame shift: match `x_f` and `Z_ch` (for example frozen-flame or equal-heat-release bases) and compare against quartic predictions at `Z_ch` (M1).
4. Report the `n_θ = 60` result and drop "unstable vs. marginal" at 48xs (M2).
5. Replace the 3-grid Richardson `α_∞` with a GCI band from a common order, and refine `nr` and `n_θ` as well (M3).
6. Extend the bare Regime A and no-breakup runs to `t ≥ 100`, and describe Regime A as growth-rate trimming (M4).
7. Report late-window means and ranges instead of endpoint samples for all controlled ratios (M5). Add the t = 110 quench result for A0 = 0.14 (it supports the author).
8. Add at least 3 seeds and `t ≥ 70` for 48xs σ = 0.004, and soften "strictly bounded" (M6).
9. Restrict the Jensen claim to bimodes that straddle the peak (m1). Fix the `s_we_ch_max` range (m3), the base-convergence wording (m4), the "exact" qualifier (m5), and the test naming (m6).
10. Make one estimator consistent for the cavity damping fits, and report r² (m2).
11. Add the kernel SHA to the cache keys, and move `total_wall_s` out of the tracked metrics (m7).

---

## 4. Read-Only Confirmation

- All runs used `uv run python -B`. The reproduction ran on a copy under `/tmp/peer_review_021/repro`. Base pickles were copied to `/tmp/peer_review_021/cache`. New bases and the minmod kernel build went only to `/tmp`.
- `cd /Users/marcelolx/nearchx/math && git status -s` returned **empty output** before, during, and after the audit.
