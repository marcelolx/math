# Peer Review #20: Rocket Combustion Entry 023 (3D Real-Gas Peng–Robinson EOS and Widom-Line Thermoacoustics)

| Field | Value |
| :--- | :--- |
| Reviewer model | Claude Opus 5.5 (`claude-opus-5-5`), independent cross-model adversarial reviewer |
| Commit audited | `a97ec67` |
| Date | 2026-12-06 |
| Kernel / script SHA | `KERNEL_SHA = 7afd279ac8fe`, `SCRIPT_SHA = d4a8a7cafecc` |
| Overall verdict | **Major Revisions** |
| Repository state | `git status -s` was empty before, during and after the review. All probes, caches and scripts are in `/tmp/peer_review_023/`. |

## 0. Executive Summary

The numerical core of Entry 023 is sound. The C99 Peng–Robinson (PR) kernel matches an independent Helmholtz-free-energy reference to about 1e-14. It also matches a new, independent pure-NumPy 6-equation RHS to at most 7.4e-15 on 10 configurations, which include open-bell configurations the entry never tested. The cached rerun is bit-exact and `check_repo.py` passes.

The physics narrative built on top of the kernel does not survive the audit. The six main problems are these:

1. The "transcritical `1R` mode takeover" (Dead End #25, Takeaway 3) is an artifact of an unconverged base. The `hot48_pr125_n50` axisymmetric base (`base_rhs = 6.70`) already carries a 28% p_rms `1R` limit cycle at t = 0. The controlled run gives the same `14.04%` late RMS without any `1T` bomb, so the 1T bomb takes over nothing.
2. The `T_max = 1.91` hot spot is a model-consistency failure. It comes from backflow at the faceplate at the hub-cavity edge (r̂ = 0.39), and 224 cells enter the PR spinodal. A larger, retuned hub cavity gives `T_max = 6.98`.
3. The Exp 3A "`2.05×` retuning gain / `51%` forfeited" result is a beating artifact of a short fit window. At t = 32, the retuned case has a **larger** `1T` amplitude than the detuned case.
4. The Exp 1F "finite-amplitude contamination" explanation is false. The `3.94×` ratio holds to `3.925×` at `M_a = 1e-4`, so the 2T-harmonic metric does not measure 𝒢.
5. `rg_rayleigh_fac` does not predict stability. At `n_rxn = 0.50`, three regimes have the same factor (1.742 to 1.751) but growth rates that differ by 8×.
6. Exp 2C `pr125 n = 0.50` growth is grid-dependent and comes from a limit-cycling base: `+0.0056` (64xs), `+0.0478` (48 vA) and `+0.0765` (48 VL).

## 1. Independent Verification Summary

| Check | Method (scripts in `/tmp/peer_review_023/`) | Result | Status |
| :--- | :--- | :--- | :--- |
| Cached bit-exact rerun | `rerun_cached.py` runs `main()` with `RES_DIR` redirected to `/tmp` | JSON `b8345c27…bfff92` plus all 3 PNG SHA-256 values identical | PASS |
| `check_repo.py` | `uv run … python -B scripts/check_repo.py` | `PASS: 3 tracks, 29 entries, 40 Markdown docs, 29 JSON — 0 errors` | PASS |
| PR `p, e, c, c_v, Γ` vs. Helmholtz free energy | `thermo_audit.py`: 40-digit `mpmath` derivatives of `A(ρ,T) = A_ig − RT ln(1−bρ) − a(T)/(2√2 b) ln(…)` compared with the C kernel through a `/tmp` shim (`shim/shim.c`, which `#include`s the kernel), 4 reduced pressures × 13 T × 14 ρ | max rel err: p `1.1e-14`, e `8.8e-15`, c `6.4e-16`, c_v `2.2e-16`, Γ `5.6e-16` | PASS |
| Closed-form face inversion `T(ρ,p)` | Same grid | `6.7e-16` for all p > 0 states | PASS (see m3 for the p ≤ 0 clamp) |
| Newton `T(ρ,e)` | Same grid | `3.7e-16` | PASS |
| `a'(T)`, `a''(T)` | Derived by hand; c_v matches to `2.2e-16` | Correct | PASS |
| Thompson 𝒢 (wrapper finite difference) | Exact 𝒢 = 1 + ρ/(2c²)(∂c²/∂ρ)_s from `mpmath` | rel err `6e-13` to `2.1e-10` (5 states) | PASS |
| Isentropic PR inlet | Exact solve of p(ρ,T) = p_in, s(ρ,T) = s_0 | **Not exact.** Error grows as Δp³: relT `7e-9` (±5%), `5e-7` (−20%), `8.8e-6` (−50%, pr125), `9.0e-5` (−50%, pr400) | **FAIL vs. the "1e-15" claim** |
| Independent NumPy 6-eq RHS vs. C | `indep_rhs.py` + `parity_driver.py`. Written from scratch (own HLLC, own bisection+Newton face inversion, own `np.roots` cubic, own isentrope). Does not import `compute_rhs_numpy_ref` or any wrapper PR helper | 10 configs: bell (pr125 vA, pr400 minmod, ideal VL) with 5 baffles + 6 cavities + feed ODE + Brownian forcing + viscous + Arrhenius n = 0.5; pr250 port backflow; pr150 slip wall; inviscid; straight pr400; periodic pr150; closed pr250 with baffles; check-valve m < 0. Global max rel err **1.4e-15 to 7.4e-15**; cavity dqt ≤ `8.3e-14`; feed dm ≤ `1.6e-13` | PASS |
| Conservation, budget, drift, torque | Cross-checked against JSON | All numbers in Entry §2.2 match JSON | PASS |

The kernel is verified. The findings below concern the experiments, the interpretation and the prose.

## 2. Findings

### Critical

**C-1. The "transcritical `1R` mode takeover" is a pre-existing axisymmetric base limit cycle, not a takeover.** The base `hot48_pr125_n50` never converged (`base_rhs = 6.70`). Independent 3D runs on that base with **A0 = 0** (no 1T bomb):

| Run (A0 = 0) | p_rms peak per 10-unit bin | c02 std (1R) | p_rms_late | T_max |
| :--- | :--- | :--- | :--- | :--- |
| `pr125n50_bare_noinit` (bare, t = 30) | `28.35 / 28.36 / 28.29%` | `0.195 / 0.191 / 0.194` | `13.39%` | 0.926 |
| `pr125n50_cav_noinit` (5.0% cavities + 5 baffles, t = 50) | `27.88 → 25.77%` | `0.194 → 0.169` | **`14.04%`** | **1.946** |
| Entry `e3_ctrl_pr125_n50_ret` (A0 = 0.08 1T bomb) | `27.88 → 25.83%` | n/a | `14.05%` | 1.913 |

The bomb changes the late RMS by 0.01 percentage points. At t = 0 the `1R` content is already 28%. The entry therefore has no "mode takeover" and no "c1R rises `1.80×` via mode takeover". The `1R` oscillation belongs to the base, and the cavities reduce it slightly (bare c02 std `0.195` against controlled `0.169`). The same base contaminates `e3_bare_pr125_n50` ("violent compound `1T + 1R` blowout") and the `+0.0478` rate in Exp 2C. The entry's claimed `ω = 3.74` does not appear anywhere in `exp023_metrics.json`. The FFT peaks are `3.94` (t = 50 runs) and `3.71` (t = 100 run), and the 15-unit late window resolves only Δω ≈ 0.42.

**C-2. `T_max = 1.91`, and `6.98` in an alternate config, is non-physical: double-counted departure enthalpy at faceplate backflow, plus spinodal states.** An instrumented rerun of `e3_ctrl_pr125_n50_ret` (`diag_tmax.py`, reproduced `T_max = 1.913193` exactly) places the peak at t = 6.5, cell (i = 0, j = 5, k = 23), x = 0.0099, r̂ = 0.394. This position is at the edge of the hub `1R` cavity (r_hi = 0.42). The state there has u = −0.015 (backflow), ρ = 0.445 (gas-like, against ρ_in ≈ 6.4), Y_f = 0.57 and p = 0.865. All 19 samples with T > 1 are at i = 0, j = 4–5.

The matched `Q_c = h(T_b) − h(T_in) = 1.56 Q_c,ig` includes the pseudoboiling departure enthalpy. Any fuel heated to a gas-like state before it reacts collects that departure enthalpy a second time. Over the same run:

- inlet pressure ranges from `0.509` to `1.916` (p_c = 0.64),
- up to **440 cells** are subcritical (T < T_c, p < p_c),
- up to **224 cells** have `(∂p/∂ρ)_T ≤ 0`, which is inside the PR spinodal,
- the kernel does not detect or treat phase separation.

A hub cavity retuned to the observed 1R band (`wH = 3.74`, β_1R = 3.0%, run `pr125n50_cav_1R374_b30`) gives **`T_max = 6.981`** (8.7 T_b). This failure contradicts the scope statement "no supercritical phase separation". All claims at `pr125, n_rxn = 0.50` are therefore outside the model's validity.

**C-3. The Exp 3A retuning gain (`2.05×`, "forfeits 51%") is a beating artifact of a short window.** The envelope of `e3_lin_pr400_ret` falls to `8.8e-6` at t = 6 and then **rises** to `2.7e-5` at t = 10. This is a beat between cavity-split branches. The `fixQ` pair shows the same pattern: the envelope grows 4× from t = 4 to t = 10. Matrix-pencil fits (`probes/pencil.py`):

| Run | Window | Branches (α, ω) | Peak-envelope slope | Amplitude at t = 31.5 |
| :--- | :--- | :--- | :--- | :--- |
| ret (`wH = 1.985`) | [3.5, 15.5] | (−0.255, 2.005), (−0.266, 1.673) | −0.305 | n/a |
| det (`wH = 1.825`) | [3.5, 15.5] | (−0.142, 1.960) | −0.137 | n/a |
| ret, t = 32 rerun | [10, 31.5] | (−0.124, 2.042), (−0.107, 1.802) | −0.049 | **`3.92e-6`** |
| det, t = 32 rerun | [10, 31.5] | (−0.105, 1.960), (−0.117, 1.768) | −0.079 | **`2.46e-6`** |

Over the late window, the least-damped branches differ by about 15% at most (−0.107 against −0.105 to −0.117). The retuned chamber ends with a 1.6× **larger** 1T amplitude. The headline `α_env = −0.2728` is a log-linear fit through a beat node. The `α_env` metric (log of `hypot(c1, s1)`) is also invalid for the standing waves that the `spin_1T` initial condition produces. The pencil fits return exact ±ω conjugate pairs. In Exp 2B, `α_env` differs from `α_cos` by up to 2.3× (`48_pr125_va`: −0.0299 against −0.0130). The pencil fit confirms `α_cos` (−0.0136). Figure 3, panel 1 plots this invalid metric.

**C-4. Exp 2C `pr125, n = 0.50` growth is not grid-converged and sits on a limit-cycling base.**

| Case | 48xs vA (entry) | 64xs vA | 48xs VL | Base `rhs_max` (48 / 64 / VL) |
| :--- | :--- | :--- | :--- | :--- |
| `pr125 n = 0.50` | `+0.0478` | **`+0.0056`** | **`+0.0765`** | `6.70 / 4.01 / 6.09` |
| `pr125 n = 0.25` | `+0.0011` | `+0.0011` | `+0.0033` | `0.028 / 0.0195 / 0.090` |
| `pr400 n = 0.50` | `+0.0058` | `+0.0063` | n/a | `0.0057 / 0.0028` |
| `ideal n = 0.50` | `−0.0085` | `−0.0077` | n/a | `4.3e-8` |

The `pr125 n = 0.50` rate varies 14× across grid and limiter. Its base has a 28% p_rms 1R limit cycle (C-1), and `pr250_n50` has a 0.61% p_rms self-oscillation at A0 = 0. The rate is linear in A0 (`+0.0478` at both A0 = 1e-5 and 1e-4). It is a Floquet-type growth on a periodic base, not a Hopf eigenvalue of a steady state. The signs at `pr125 n = 0.25` and `pr250/pr400 n = 0.50` are robust. The value `+0.0478` and the phrase "self-excited `1T + 1R`" are not.

### Moderate

**M-1. `rg_rayleigh_fac` is a heuristic with built-in trends. It does not predict, or explain, the destabilization.** Its definition is `⟨Γ_PR · Q_c · (n_rxn + p/(ρc²) + θ_a (T_B/T) Γ p/(ρc²))⟩_ω̇`:

- (a) The term `n_rxn` enters additively, so the factor rises by Γ·Q_c·Δn by construction (ideal: `0.637 → 0.783 → 0.929`, exactly `+0.146` per 0.25).
- (b) `Q_c` is the matched value, so 1.56× of the 1.79× pr125/ideal ratio is the departure enthalpy. That energy heats the fluid through the Widom line and does not cause extra expansion.
- (c) At `n = 0.50` the factor is nearly equal across regimes (`1.751 / 1.742 / 1.747` for pr125 / pr250 / pr400), yet α is `+0.0478 / +0.0076 / +0.0058`, an 8× spread.
- (d) `ideal n = 0.50` (factor 0.929, α = −0.0085) is less damped than `pr400 n = 0` (factor 0.991, α = −0.0193), so the ordering inverts.

A flame-position ablation supports the real-gas shift itself but not the mechanism. Ideal gas with A_rxn = 1.05 (x_f = 0.128, pr125's position) gives α = `−0.0265`. pr125 with A_rxn = 0.62 (x_f = 0.160) gives `−0.0118`. Thus Δα ≈ +0.015 holds at a matched flame position, and the flame shift (0.167 → 0.127) is not the confound. The causal attribution to a "`1.79×` Grüneisen–Rayleigh factor" and a "`1.89×` Hopf collapse" is still unsupported. A measured Rayleigh integral ∮∫ p′ q̇′ dV dt is needed.

**M-2. The Exp 1F Thompson-steepening explanation is false, and the metric is not a 𝒢 test.** Small-amplitude runs (`probes/jobs.py`, `steep_*`) give h₂/M_a:

| Case | M_a = 1e-4 | 3e-4 | 1e-3 | 3e-3 | Asymptotic ratio vs. ideal | 𝒢/𝒢_ig |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ideal_hot | 1.474 | 1.475 | 1.476 | 1.477 | 1.000 | 1.000 |
| pr400_hot | 1.890 | 1.890 | 1.892 | 1.895 | **1.282** | 1.202 |
| pr125_cold | 5.786 | 5.790 | 5.801 | 5.817 | **3.925** | 3.101 |

Finite amplitude explains 0.3% (3.937 → 3.925), not 27%. The 2T harmonic of a standing 1T mode is a non-resonant forced response. Its coefficient depends on the full quadratic interaction (convective terms and EOS curvature), not on 𝒢 alone. The ideal case gives h₂/M_a = 1.47 against 𝒢 = 1.125. The text "`exact 𝒢 … 3.10× vs. 3D PDE 3.94×`, amplified above linear 𝒢 scaling because … `A_0 = 4.03%`" must be withdrawn. Either derive the correct weakly nonlinear coefficient or test 𝒢 with a 1D simple-wave shock-formation distance.

**M-3. The pr125 cavity labelled "real-gas retuned" (`_ret`) is identical to the ideal-gas cavity.** In the code, `CAV_PR125 = make_cav(1.825, 3.70) == CAV_IDEAL`. No pr125 run has a retuned cavity. A test with a 1R cavity at the observed band (`3.74`, β 3.0%) does not quench (`13.64%` late) and drives `T_max = 6.98` (C-2). The "retuned" wording for `e3_ctrl_pr125_*_ret` is therefore wrong.

**M-4. Exp 3C k=0 signals mix base-state drift with the decay.** An unperturbed control (A0 = 0, pr125, ψ = 0.25, cavities + baffles, `diag_cav_drift`) drifts `p_mean` to **−0.042%** by t = 15. The k=0 kick is +0.089%, so the drift is about half the signal, and every `e3_link0_*` run settles to a DC offset of −0.019% to −0.043%. With the drift subtracted, pr125 ψ = 0.25 gives α = **−0.203** (ω = 0.284, R² = 0.994), not −0.181. At ψ = 0.65 the fitted `ω = 0.010` is the lower optimizer bound in all windows for ideal and pr400. The label "strictly overdamped" is therefore a bound artifact. A two-exponential fit matches equally well (R² 0.9986), but the fit cannot tell the two models apart.

Additional runs at n_rxn > 0 confirm k=0 stability: pr125 n = 0.25 ψ = 0.25: `−0.172`; pr400 n = 0.50: `−0.193`; ideal n = 0.50: `−0.293`; pr125 ψ = 0.15: `−0.130` (the trend points toward instability at lower ψ). The case pr125 n = 0.50 cannot be assessed because the base limit cycle dominates (`14.2%` p_rms).

**M-5. Exp 4 "Grüneisen amplification" is mostly the forcing normalization.** The noise is an energy source scaled by `1/(γ_ig − 1) = 4` (`wfn_i = INV_GM1 * wf_noise`). The pressure response per unit energy is ρΓ, so a real-gas chamber gets a larger pressure kick from the same σ. The Γ/Γ_ig values weighted by the forcing profile (`probes/rg_decomp.py`) are **1.12 (pr125)** and **1.36 (pr400)**. This normalization accounts for 36 of the 39 percentage points of amplification at pr400 and 12 of the 29 at pr125. The cavity confound is small: pr400 with the ideal cavity gives `2.613%` against `2.514%` (same seed sd11). Robustness: pr125 at n = 0.25 gives `2.471%` (+12% against sd11 n = 0), and pr125 at ψ = 0.25 gives `2.244%`. Both stay bounded (p_max ≤ 1.25, no escapes). The `k0_share` of 6–15% in these runs is the DC drift of M-4, not chugging.

**M-6. Exp 3B `k0_share = 16.4%` is a DC mean-pressure shift, not a k=0 oscillation.** For `e3_ctrl_pr125_n50_ret`, the late `p_mean` has mean `+2.92%` and std `0.23%`. The metric `mean(p_mean²/p_rms²)` adds a time-averaged pressure rise caused by the hot-spot combustion of C-2 to the oscillation. The `k0_share` definition must remove the mean first.

**M-7. Isentropic PR inlet: the claim "matches exact (p, s_in) to 1e-15" is false.** The two-step midpoint is only an O(Δp³) approximation (§1 table). The pressure matches to 1e-15, but the entropy error at −50% reaches `2.9e-5 c_v` (pr125) and `2.1e-4 c_v` (pr400). Fix the code comment "Exact 2-step midpoint isentrope" and the prose. Alternatively, implement an exact solve of `s(ρ,T) = s_0` with Newton iteration.

**M-8. `e3_bare_pr125_n25` "marginally sustained `1T`" needs a longer run and a modal metric.** The t = 150 extension gives total p_rms 20-unit peaks `5.60 → 5.03 → 4.80 → 4.59 → 4.38 → 4.10 → 3.67 → 3.47%`. The 1T coefficient RMS (in % p̄), however, levels off and rises: `10.8 → 9.5 → 8.0 → 6.7 → 5.8 → 5.8 → 6.3 → 6.6`. The 1T settles into a small limit cycle, consistent with the linear `+0.0011`. The total decay is the 1R content dying out. The `p_rms_peak_20` metric hides this, and the entry should report modal amplitudes.

### Minor

- **m1.** Exp 1E reports raw dispersion errors that are identical in all 4 cases (`0.065%` 1T, `0.185%` 1R). "Clean-normalized" errors of 1e-6% only confirm that the scheme scales with c, and ideal 1R `1.2e-14%` is 0 by construction. The raw 1T error **grows** with radial refinement (`0.0166 → 0.0654 → 0.0930%` for nr 14 → 20 → 28). The entry does not report this.
- **m2.** "Flame thickness n90 = 14–19 axial cells": `64_ideal_va` has n90 = **21**.
- **m3.** For p ≤ 0 (tensile states inside the dome at T < T_c), the face inversion clamps p to `1e-10` and returns T up to 7.5% wrong (probe `trp_probe2.py`: T = 0.30, bρ = 0.44, p = −0.563 gives T = 0.3226). The cell inversion also clamps `p_out = max(p, 1e-10)`. These clamps are not conservative and are silent, and C-2 shows that runs reach spinodal states. Add counters and fail-fast diagnostics.
- **m4.** Limiter sensitivity of absolute α is large (pr125: vA `−0.0130` against minmod `−0.0209`; ideal `−0.0248` against `−0.0330`). The entry calls minmod "diffusive" and excludes it from the convergence claim. The difference Δα_pr125−ideal is robust (0.0118 / 0.0115 / 0.0121 / 0.0111 / 0.0119 for vA / VL / mm / 64 / nθ60), so state the robustness for Δα, not for the absolute α.
- **m5.** Dead End #25 claims "increasing `sigma_o` on a small-area hub cavity triggers explicit RK2 port-velocity stiffness". No run in the script supports this.
- **m6.** The cache key of `simulate_3d_realgas` does not include `noise_spec` (σ, seed, `dW_seq`). A changed seed under an existing `cache_tag` silently returns stale results.
- **m7.** The parity test in the entry (Exp 1B) covers only `periodic_bump` and `closed`. The open-bell inlet, cavities, feed, noise and baffles were not covered. This review verified them (§1), and the entry should add them.
- **m8.** `rg_relax_axi_block_c` passes `NULL` cavity arrays to `rg_compute_rhs_c`, so a base relax with `n_cav > 0` dereferences NULL. The current scripts do not trigger this, but the kernel needs a guard.
- **m9.** Figures:
  - Figure 2, panel 2 has overlapping value labels (`-0.013-0.013`, `-0.019-0.019`) and omits minmod.
  - Figure 2, panel 3 plots `pr125 n = 0.50` with no mark for its `base_rhs = 6.70`.
  - Figure 3, panel 1 plots the beating-contaminated `−α_env` (C-3).
  - Figure 3, panel 2's legend "Ctrl pr125 n=0.50 (1R stays)" implies the takeover narrative (C-1).
  - Figure 1, panel 3 presents 3.10× against 3.94× as a 𝒢 verification (M-2).
- **m10.** Prose overstatements: "rock-solid", "machine-precision 1e-15 isentropic", "violent", "Key Engineering Discovery". Use these words only where the numbers support them.

### Cross-check of numbers (Entry 023, `SYNTHESIS.md` Law #26 and Dead End #25, `HISTORY.md`)

All values in the tables of Entry §§2–5 match `exp023_metrics.json` to the printed precision. The derived ratios also match: `2.33×`, `3.50×`, `34.3×`, `10.0×`, `20.4×`, `230×`, `71×`, `1.80×`, `41%`, `30%`, `+28.6%`, `+39.0%`, `−51%`, `1.46×`, `1.27×` and `Δα = +0.0119`. The counts "28 bases + 67 3D sims" are also correct. The following are wrong or unsupported: `ω = 3.74` (not in the JSON, C-1), `n90 = 14–19` (m2), "isentropic … 1e-15" (M-7) and the "port-velocity stiffness" claim (m5). The interpretations in C-1, C-3, M-1, M-2 and M-6 are wrong even where the numbers are right.

## 3. Hardening Checklist

**Critical**
- **C1.** Converge the `n_rxn = 0.50` pr125 base, for example with a steady solver or an implicit pseudo-time solver, or classify it as an axisymmetric limit cycle. Then rerun `e3_bare_pr125_n50`, `e3_ctrl_pr125_n50_ret` and `_A14_t100` with A0 = 0 controls. Remove "`1R` mode takeover", "`c1R` rises `1.80×`" and `ω = 3.74` from the entry, Dead End #25, Law #26, HISTORY and the figures. Report the measured 1R frequency with adequate spectral resolution.
- **C2.** Fix the thermodynamic consistency of matched `Q_c`. Options: (a) make the heat of reaction state-independent by using h_f carried on Y_f, (b) make the burned-gas departure explicit, or (c) restrict claims to regimes with no fuel backflow or pre-heating. Add per-run counters for cells with `(∂p/∂ρ)_T ≤ 0`, subcritical (T < T_c, p < p_c) cells, `c²` clamps and `p` clamps. Fail or flag any run that enters the spinodal. Explain `T_max = 1.91` and `6.98` in the entry, or remove those runs.
- **C3.** Rerun Exp 3A to t ≥ 40. Extract the least-damped branch with a multi-mode fit (matrix pencil or Prony) on `c1 + i s1` over the late window, and report both branches. Drop the `α_env` metric, or define it only for pure spinning modes. Recompute or retract "`2.05×`", "`51%` forfeited", Takeaway 1 and Dead End #25(a). Replace Figure 3, panel 1.
- **C4.** Report Exp 2C `pr125 n = 0.50` on 48/64 and vA/VL with the base status. Mark it "Floquet growth on an unsteady base" or remove it from the Hopf table and Figure 2, panel 3. Keep the robust results: pr125 n = 0.25 at `+0.0011 / +0.0011 / +0.0033`, and pr400 n = 0.50 at `+0.0058 / +0.0063`.

**Moderate**
- **M1.** Replace `rg_rayleigh_fac` with a measured Rayleigh integral. Alternatively, keep it as a descriptive index and remove every causal claim ("`1.79×`", "`1.89×` Grüneisen–Rayleigh Hopf collapse"). Report the flame-position ablation: ideal at x_f = 0.128 gives −0.0265, and pr125 at x_f = 0.160 gives −0.0118.
- **M2.** Withdraw the finite-amplitude explanation in Exp 1F. Report the M_a sweep (asymptotic ratios 1.282 / 3.925). Either derive the correct 2T coefficient or replace the test with a 1D simple-wave steepening or shock-formation test that scales with 𝒢.
- **M3.** Rename the `e3_ctrl_pr125_*_ret` runs, which use the ideal-tuned cavity, or actually retune them. State that the 1R cavity at `3.74`, β 3% fails (`13.64%`, `T_max = 6.98`).
- **M4.** Subtract A0 = 0 controls from all k=0 signals, or relax the 3D base with cavities and baffles to steady state before the kick. Widen the ω lower bound to 0 and use model selection between a damped cosine and two exponentials. Add the n_rxn > 0 and ψ = 0.15 results.
- **M5.** Normalize the stochastic forcing as a pressure source (scale by Γ_local), or report the amplification against the Γ-weighted forcing ratio (1.12 / 1.36). Restate the `+29%` / `+39%` amplification as about 15% / 2% net dynamic amplification. Add the n_rxn = 0.25 and ψ = 0.25 robustness runs.
- **M6.** Redefine `k0_share` with the mean removed, as std(p_mean)²/⟨p_rms²⟩, and report the DC mean shift separately.
- **M7.** Implement an exact isentropic inlet with Newton iteration on s(ρ,T) = s_0, or correct the "1e-15" claim and the kernel comment to say "O(Δp³)".
- **M8.** Extend `e3_bare_pr125_n25` to t ≥ 150. Report modal amplitudes for 1T, 1R and k=0. Describe the outcome as a small 1T limit cycle (about 6% coefficient) with 1R decay.

**Minor**
- **m1.** Report raw dispersion errors for Exp 1E, including the non-monotone 1T raw error under nr refinement. Do not headline "norm%" values.
- **m2.** Change "n90 = 14–19" to "14–21".
- **m3.** Count and log p-clamps and T-clamps in both inversions, and document their behaviour for p ≤ 0.
- **m4.** State limiter sensitivity for absolute α, and claim robustness for Δα only.
- **m5.** Remove the "RK2 port-velocity stiffness" claim from Dead End #25, or add the run that supports it.
- **m6.** Add `noise_spec` (σ, seed, hash of `dW_seq`) to the simulation cache key.
- **m7.** Extend the Exp 1B parity test to open-bell inlet, baffles, cavities, feed and noise configurations, as this review did.
- **m8.** Guard `rg_relax_axi_block_c` and `rg_compute_rhs_c` against `n_cav > 0` with NULL cavity arrays.
- **m9.** Fix the figures: label overlap in Figure 2, panel 2; flag unconverged bases; replace the `α_env` bars; relabel "1R stays"; reframe the 𝒢 panel.
- **m10.** Tone down unsupported superlatives. Set the entry status to "Major Revisions" until items C1–C4 are closed.

## 4. Reproducibility of This Review

| Item | Location |
| :--- | :--- |
| Scripts | `/tmp/peer_review_023/{rerun_cached.py, thermo_audit.py, indep_rhs.py, parity_driver.py}` and `/tmp/peer_review_023/probes/{common.py, jobs.py, cached_analysis.py, pencil.py, rg_decomp.py, diag_tmax.py, k0an.py}` |
| Outputs | `/tmp/peer_review_023/{thermo_audit.json, parity_results.json}` and `/tmp/peer_review_023/probes/out/*.json` |
| Probe cache | `/tmp/peer_review_023/cache/` (a copy of the original cache, plus 40 new probe simulations) |

All Python ran with `uv run --project /Users/marcelolx/nearchx/math python -B`. The repository `git status -s` was empty at the end of the review.
