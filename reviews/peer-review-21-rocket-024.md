# Peer Review #21: Rocket Combustion Entry 024 (commit `f20b6fa`)

**Entry:** `rocket-combustion/entries/024-3d-feed-accumulator-pogo.md` (Passive and Active Feed-Line Accumulator, Pogo Suppressor)
**Reviewer:** Claude Opus 5.5 (independent, read-only, adversarial cross-model audit)
**Date:** 2026-12-06
**Artifacts:** All probes, logs and pickles are in `/tmp/peer_review_024/` (`scripts/`, `out_axi/`, `out3d/`, `verify_feed.json`, `sims_all.pkl`).

---

## Verdict: **Major Revisions**

The kernel is clean. The feed ODEs, the analytical admittance, the Lyapunov law and the cached rerun all reproduce exactly. But three headline design laws do not survive independent probes:

1. The **"Exact Passive Impedance Magnitude Ceiling"** is false as a mathematical statement, and it is not the stability mechanism. A short-line accumulator (`tau_u = 1`, `psi = 0.25`) with a different branch split stabilizes Entry 022's combustor to `alpha = -0.00771` (C1).
2. The **"interior two-branch coalescence optimum at `R_a = 0.05`"** comes from a mis-specified single-cosine late-window fit. A 3-pair Matrix-Pencil fit (`R^2 >= 0.99994`) puts the optimum on a plateau at `R_a = 0.08–0.10` (`-0.0222`). `R_a = 0.05` gives only `-0.0196` (C2).
3. The **Exp 4 "stationary stochastic floor" baselines** are linearly unstable, still-growing transients that close the check valve. The `5.54×` and `2.04×` "cuts" depend on the horizon (C3). The "beats Entry 022's `psi = 0.65`" claim used a different noise path, window and statistic. A matched control in this audit supports the direction (paired same-seed, 3D `p = 0.019`), but the size is `1.32×`, and one extra active seed lands at `8.27%` (M1).

The active servo-valve result (`+0.00385 -> -0.036`, deterministic nonlinear quench) and the long-downcomer passive window (`C_a ~ C_a,res`) are robust. They survive longer horizons, `t = 320` axisymmetric shocks, and a hard mechanical stroke stop.

---

## 0. Reproducibility and Repository Gates

| Check | Result |
| :--- | :--- |
| `git status -s` before, during and after the audit | **Empty** (verified at the start and at the end, see Section 6) |
| `uv run python -B scripts/check_repo.py` | `PASS: Checked 3 tracks, 30 entries, 41 Markdown docs, 30 JSON metric files, 0 errors` (verbatim output uses a dash separator) |
| SHA-256 of committed `exp024_metrics.json` | `c06c78a8caa77e3c4aff482190d00e382afb06ea13b5d889d6b5fe4d3125099e` (matches the entry) |
| Full cached rerun in a `/tmp` copy (`scripts/rerun_capture.py`) | Same SHA-256 `c06c78a8…`, `7.6 s` (all 82 runs from cache) |
| Cold (no-cache) rerun of one run (`axi_short_bare_025`) | `max|Δ p_mean| = 0.0` (bit-exact) |

The committed "bit-exact rerun" only proves that pickle reads are deterministic. It does not prove that the 82 runs regenerate. My single cold run did regenerate bit-exactly. See M2 for the cache-key hazard.

---

## 1. Independent Kernel and Math Verification

Script: `scripts/verify_feed.py` (output: `verify_feed.json`). I wrote the feed ODEs from the entry's Section 2 equations, not from the C code. The author's `_numpy_feed_rhs_ref` is a line-by-line transcription of the C branch logic. It shares every modelling assumption with the C code, so it is a transcription check, not an independent check.

| Test | Result |
| :--- | :--- |
| RHS parity vs. `pogo_compute_rhs_c`: 10 configs × `f_nl ∈ {0,1}` × check valve `∈ {0,1}` × 12 random states (incl. `m_inj = -0.05` backflow, `tau_u ≠ tau_d`, `C_a = 1e-3`, `R_a_nl = 0.2`, saturated `u_max = 0.02` + `K_d = 3.5`, 1st-order actuator, direct `w_v = zeta_v = 0`, hybrid with `C_a > 0` and `C_a = 0`) | `max |Δ| = 0.0` |
| Linearized transfer function from **my** finite-difference Jacobian vs. `pogo_feed_admittance` (7 frequencies `0.03–3.0`, linear and quadratic orifice) | `max rel err = 9.0e-7` (finite-difference limited) |
| Lyapunov law (`f_nl = 0`, `dp_face = 0`), 50 random states | `rel err = 7.2e-16` |
| Nonlinear energy (`f_nl = 1`, `R_a_nl = 0.2`, check valve), 2000 states | `dE/dt > 0` in `0/2000` states |
| `C_a -> 0+` admittance convergence (`tau_u = tau_d`; `tau_u = 18 ≠ tau_d = 1`) | `O(C_a)`: `2.45e-3 -> 2.45e-6`; `5.69e-3 -> 5.69e-6` |
| Rigid-tee reduction `C_a = 0` | Exact also for the quadratic orifice (`psi_u R + psi_d R = psi_tot R`) |

**Check-valve logic.** `m_cur = max(0, m_inj)` feeds `qa`, `R(m_cur)` and the chamber inflow. The clamp `dm_inj = 0` when `m_cur <= 0 && dm_inj < 0` stops further closing, so the state can only undershoot by one RK stage (`O(dt · |dm|)`, about `1e-5`). I found no sign error. When `m_inj < 0` and the valve is shut, the accumulator still charges through `qa = m_u / M_c`. This is physically consistent.

**`last_u_sat`.** The code resets it before stage 1 and reads it after stage 2. The saturation-duty counter adds `dt` if either stage saturates, so it is an upper bound (acceptable, but document it). A direct `compute_rhs` call outside `advance_block` leaves a stale flag (m4).

**NULL safety.** `compute_rhs` guards `feed_state`, `dfeed_out`, `cav_Pc` and `cav_qt`. `pogo_advance_rk2_block_c` dereferences `cav_Pc[ic]` and `cav_qt[ic]` without a NULL check when `n_cav > 0` (m4). The wrapper always passes buffers, so this is latent.

**Stiffness guard (`pogo_max_inv_dt_c`).** The guard omits the nonlinear port-drag slope `2 R_a_nl |q_a|` and the quadratic-orifice slope `|m|/M_c`. I computed the true 3×3 passive Jacobian eigenvalues over 576 configurations. The guard's own `dt` is RK2-unstable in 43 of them, for example `R_a = 0, R_a_nl = 0.2, |q_a| = 1, tau = 0.1`: `|λ| dt = 3.9`, amplification `4.7` per step. All Entry 024 runs are safe, because the chamber CFL `dt` (`6e-4` in 3D, `3.4e-3` in axisymmetric) is 100–1000× below any feed limit. `K_p` and `K_d` cannot make the guard unsafe, because the active loop closes through the chamber, and the chamber CFL already resolves the chamber. This is M7, not a critical item.

**`zeta_v` reuse.** When `w_v = 0`, the kernel silently uses `f_zetav` as a 1st-order time constant `tau_act` (m5).

---

## 2. Findings

### Critical

**C1. The "Exact Passive Impedance Magnitude Ceiling" is mathematically false and is not the stability mechanism. A passive short-line accumulator does stabilize Entry 022's combustor.**

- *Magnitude claim.* A scan (`scripts/zscan.py`) of `psi_u + psi_d = 0.25`, `tau_u = 1`, `tau_d ∈ {0.25, 0.5, 1, 2}`, `C_a ∈ [0.5, 200]`, `R_a ∈ [0, 1]` at `omega = 0.135` finds `|Z_eff| > 2 psi` in **20 944 of 46 080** configurations. `|Z_eff|` also exceeds the rigid-tee `|Z_rigid|` by up to `+0.89%` (`psi_u = 0.24, C_a ≈ 2, R_a = 0`). Even the authors' own split (`0.15/0.10`, `C_a = 4`, `R_a = 0`) gives `psi_eq = 0.2528 > 0.2523` (rigid). "Strictly reduces" is false.
- *Stability is set by phase, not magnitude.* My 32 axisymmetric runs (`scripts/batch_short.py`, 3-pair Matrix-Pencil, all `R^2 = 1.00000`) show the following:

| Split `psi_u/psi_d` | `C_a` | `R_a` | `alpha` | `psi_eq(0.135)` | `arg Z_eff` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.15/0.10 (rigid) | 0 | n/a | `+0.00385` | `0.2523` | `+7.7°` |
| 0.15/0.10 | 4 | 0.00 | `+0.00169` | **`0.2528`** (highest) | `+2.0°` |
| 0.15/0.10 | 20 | 0.00 | `-0.00149` | `0.2116` (lower) | `-15.9°` |
| **0.22/0.03** | **12** | **0.00** | **`-0.00771`** | `0.2174` | `-25.6°` |
| 0.22/0.03 | 20 | 0.00 | `-0.00755` | `0.1719` | `-38.8°` |
| 0.22/0.03 | 12 | 0.05 | `-0.00570` | `0.2102` | `-24.0°` |
| 0.22/0.03 | 12 | **0.10** | `-0.00381` | `0.2044` | `-22.3°` |
| 0.22/0.03 | 8 | 0.10 | `-0.00339` | `0.2301` | `-14.8°` |

  The configuration with the *largest* `|Z_eff|` (`C_a = 4`) stays unstable. Configurations with 15–30% *lower* `|Z_eff|` are stable. The swing for `0.22/0.03, C_a = 12, R_a = 0` is `Δα = -0.0116`, which is 73% of the `psi = 0.65` stiff-pump swing (`-0.0198`) at zero DC head. The entry tested only one split (`0.15/0.10`) and one "realistic" `R_a = 0.25`. Its own `C_a = 12, R_a = 0.05` point (`-0.00043`) already contradicted the law.
- *Consequence.* Dead End #26(a), the SYNTHESIS Law #27(b) clause, the README and HISTORY lines, and the sentence "Passive pogo suppressors fundamentally require inductive downcomer inertia (`omega tau_u > 1`)" are refuted. The correct statement: on short lines, a capacitive phase shift (`arg Z_eff < 0`) gives modest passive stabilization (`-0.003` to `-0.008`). It needs a large upstream share (`psi_u/psi ≈ 0.9`) and low port loss (`R_a ≤ 0.10`). It is weaker than the active valve (`-0.036`).

**C2. The `R_a` "two-branch coalescence optimum at `0.05`" and the table values are artifacts of a single-cosine late-window fit.**

The table reports `alpha_late` (single damped cosine on `[50, 155]`). For `R_a ≤ 0.10` that window holds two comparable oscillatory poles. The single fit returns `R^2 = 0.9965–0.9996` and biased rates. My own 3-pair Matrix-Pencil fit (`scripts/an_b2.py`, `R^2 ≥ 0.99994`) on new `t = 240` runs gives the following:

| `R_a` | Table `alpha_late` | Author primary `[20,155]` | Author MP (2-pair) | **PR21 3-pair MP, least-damped `[20,235]`** | 2nd pole |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.00 | `-0.01517` | `-0.01935` | `-0.02672` | **`-0.01550`** (`ω = 0.109`) | `-0.0496` (`ω = 0.187`) |
| 0.02 | `-0.01827` | `-0.02093` | `-0.02882` | **`-0.01703`** | `-0.0484` (`0.178`) |
| 0.05 | **`-0.02345`** | `-0.02191` | `-0.02743` | **`-0.01953`** | `-0.0470` (`0.165`) |
| 0.08 | `-0.02356` | `-0.02008` | `-0.02231` | **`-0.02207`** | `-0.0462` (`0.151`) |
| 0.10 | `-0.02041` | `-0.01755` | `-0.01852` | **`-0.02228`** | `-0.0474` (`0.140`) |
| 0.15 | `-0.01144` | `-0.01052` | `-0.01049` | **`-0.01182`** | `-0.0621` (`0.118`) |

The three estimators the author already computes disagree by up to 2× and give *different* optima (late: `0.08`; primary: `0.05`; author MP: `0.02`). The well-conditioned 3-pair fit (singular values separate cleanly at order 6) gives a broad plateau at `R_a = 0.08–0.10`. The two branch frequencies approach each other (`0.109/0.187 -> 0.126/0.140`) but never meet. This is "frequency approach", not an EP-like coalescence. The rates are identical for `[20,155]` and `[20,235]` to `±0.0002`, so there is no late regrowth to `t = 240`. The window does not beat `psi = 0.65` by the margin the table implies: `-0.0221` vs. `-0.0160` is `1.38×`, not `1.47×`.

The same mixed-window problem affects the 3D anchor comparison. The table compares 3D primary `-0.02149` with axisymmetric *late* `-0.02356`. Like-for-like values are 3D `-0.02149` vs. axisymmetric primary `-0.02008`, or 3D late `-0.02427` vs. axisymmetric late `-0.02356`.

**C3. The "stationary stochastic floor" baselines are non-stationary growing instabilities. The `5.54×` and `2.04×` "cuts" are horizon-dependent.**

40-unit RMS bins of `p_rms` (`scripts/an_stoch.py`):

| Run | `[0,40]` | `[40,80]` | `[80,120]` | `[120,160]` | `[160,200]` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `long18_bare_sd11` | 3.25 | 9.24 | 14.44 | 29.39 | **54.47** |
| `long18_bare_sd22` | 3.00 | 4.49 | 9.69 | 20.70 | **43.89** |
| `long18_bare_sd33` | 2.65 | 5.45 | 19.94 | 29.31 | **45.39** |
| `short_bare_sd33` | 2.19 | 3.49 | 10.07 | 16.58 | 17.33 |
| `short_bare_sd11` | 3.40 | 7.39 | 5.10 | 1.59 | 1.85 |
| `short_act_sd11` | 3.61 | 4.71 | 2.88 | 5.68 | 2.01 |

The long-downcomer bare case is linearly unstable (`+0.018`). Noise only seeds it, and it is still growing at `t = 200`. All three seeds close the check valve (`m_inj = 0` in 20–54 output samples). `m_inj` reaches `180–193% M_c` and `p_max` reaches `1.58–1.90` (2.0–2.4× `p̄`). The short bare case is also linearly unstable (`+0.00247` in 3D). With an e-folding time of about `400`, a `t = 200` window shows seed-dependent slow growth (`sd33`), not a floor. `sd11` is a quiet excursion: it peaked at `11.13%` at `t = 71` and then decayed. In my axisymmetric proxy the bare `psi = 0.25` median growth ratio `[160,200]/[40,80]` is `1.86`, while `psi = 0.65` and active runs are stationary (`0.94–1.04`). The axisymmetric nonlinear `psi = 0.25` shock run grows to **`22.5%`** in `[280,320]` (`m_inj` hits 0). The "`10.64%`" Exp 3 bare reference is therefore not saturated, and the "`106×`" quench ratio is horizon-dependent. Report these as linear-instability transients, or compare against a stationary reference.

### Moderate

**M1. The Exp 4 headline "active `4.39%` beats Entry 022's `2.6×`-head `psi = 0.65` reference `5.55%`" used an unmatched reference. A matched control supports the direction, but with a smaller effect.**

- *Different realization.* Entry 022 drew noise in chunks of `n_chunk = 32` (`exp022…py:495`). Entry 024 draws `n_sub = 200`. `advance_block` discards normals it does not use at each sample boundary, so the same seed gives a **different Brownian path**. Proof: Entry 024's "Entry 022 baseline" seeds give `1.72 / 8.21 / 16.95%`. Entry 022 reports `7.05 / 7.10 / 11.16%` for the same seeds.
- *Different statistic and window.* Entry 022 uses the time-mean of `p_rms` over `[100, 200]`. Entry 024 uses the time-RMS of `p_rms` over `[120, 200]`. On Entry 024's traces, seed 11 is `2.05%` (Entry 022 statistic) vs. `1.72%` (Entry 024 statistic). Seed 33 is `14.37%` vs. `16.95%`.
- *Matched control (this audit).* Full 3D `psi = 0.65` in Entry 024's harness (same noise drawing, window and statistic; seeds 11, 22, 33; `t = 200`) gives `5.50 / 4.33 / 7.50%`, which is **`5.78 ± 1.60%`** (sample std). The same-seed active values are `4.26 / 3.18 / 5.73%`. The paired differences are `-1.24, -1.15, -1.77` (paired `t`-test `p = 0.019`). An unpaired Welch test gives `p = 0.31`. The 8-seed axisymmetric proxy gives the same picture: active is lower than `psi = 0.65` in 8/8 seeds (paired `p = 0.007`, Wilcoxon `p = 0.008`), but the ratio is only `1.23×`, and the unpaired Welch `p = 0.26`.
- *One more seed.* Seed 44 (full 3D) gives active **`8.27%`** and bare `10.99%`. The 4-seed active ensemble is `5.36 ± 2.20%`. The "`5.9×` seed-std cut" (`6.24 -> 1.05`) becomes `6.32 -> 2.20` (`2.9×`), and the 4-seed active vs. bare Welch test gives `p = 0.29`. The reported "± std" is the population std (`ddof = 0`), which understates the spread for `n = 3`.
- *Required restatement.* "With common random numbers, the active valve gives a consistent `~20–30%` lower stochastic RMS than a matched `psi = 0.65` pump at zero head penalty." Do not compare against Entry 022's `5.55 ± 3.08%`.

**M2. `CACHE_SIM_TAG = "a02390d35e9a"` is a hand-typed constant. It matches no hash of the code it claims to cover.** SHA-256[:12] of `inspect.getsource(simulate_3d_pogo_ns)` is `c855e3ed41d9`, of `relax_axi_ni_base` is `f4396dfde7ea`, and of both together is `c919c27bb4db`. The cache key holds only the kernel SHA, this tag and the spec. It omits the script SHA and the `e19`/`e21`/`e22` geometry, cavity, baffle and base helpers. The pickles store **derived statistics** (`p_rms_late`, `k0_share_pct`, `sat_duty_pct`, …) that `simulate_3d_pogo_ns` computes. A change to `t_late`, `measure()`, the noise chunk size, `build_noise_basis` or any `e19`/`e21`/`e22` builder silently returns stale results, and the "bit-exact SHA" check still passes. Hash `inspect.getsource` of every physics and post-processing function (plus the imported helper modules). Alternatively, cache raw traces only and recompute statistics.

**M3. The `K_d = 3.5` "rescue" numbers are wrong-mode fits. `K_d` also degrades fast valves.**

- The `R^2` drop (`0.7049` at `w_v = 0.18`, `0.8174` at `0.15`) happens because `K_d` creates a **second, well-damped low-frequency branch** (`ω ≈ 0.063–0.084`, `α ≈ -0.031`) with amplitude comparable to the `k = 0` branch. The single cosine locks onto the wrong pole (`ω = 0.0723` at `w_v = 0.18`). 3-pair MP on `t = 240` runs (`R^2 ≥ 0.99996`) gives the following:

| `w_v` | `K_d = 0` entry / **PR21** | `K_d = 3.5` entry / **PR21** (least-damped; 2nd pole) |
| :---: | :---: | :---: |
| 0.18 | `-0.01021` / **`-0.01171`** | `-0.02572` (wrong mode) / **`-0.02471`** (`ω = 0.180`); `-0.0307` (`ω = 0.084`) |
| 0.15 | `-0.00146` / **`-0.00296`** | `-0.00822` / **`-0.01383`** |
| 0.12 | `+0.00356` / **`+0.00258`** | `-0.00224` / **`-0.00516`** |
| 0.10 | `+0.00539` / **`+0.00464`** | `+0.00064` ("still growing") / **`-0.00108` (stable)** |
| 0.08 | `+0.00604` / **`+0.00555`** | n/a |

  The rescue is real and *stronger* than reported. `w_v = 0.10` is stabilized, not "cut 8.4×". `K_d` does not destabilize the new branch. `K_d = 1.0, 2.0` at `w_v = 0.18` give a monotone `-0.0167, -0.0210`. The "`1.57×` more unstable than bare" claim becomes `1.44×` (`0.00555/0.00385`).
- **Spillover on adequate valves.** `K_d = 3.5` cuts linear damping from `-0.0364` to **`-0.0139`** at `w_v = 0.40` (2.6× weaker) and from `-0.0251` to **`-0.0051`** at `w_v = 2.0` (4.9× weaker). The `k = 0` frequency also drops to `ω ≈ 0.097`. `1R` decay is unaffected (`α_1R ≈ -0.195` in all cases). **Stochastic spillover:** in the 8-seed axisymmetric proxy, `K_d = 3.5` at `w_v = 0.40` raises the floor from `6.89 ± 2.56%` to `9.87 ± 3.81%` (`p = 0.09`) and saturates the command `3.8%` of the time. The derivative lead is a fix for sluggish valves only. Say so in the entry.

**M4. "Stroke saturation" is a command clip, not a stroke limit.** `u_cmd` is clipped *before* the underdamped (`ζ_v = 0.4`) valve, so `u_act` overshoots the "stroke limit": `u_pk = 0.029 > 0.02` (`+45%`), `0.063 > 0.05` (`+26%`), and `0.198–0.235` against `u_max = 0.20` in my stochastic proxy. I patched a copy of the kernel with a hard mechanical stop (`u_eff = clip(u_act, ±u_max)`, `variant/sim`). Axisymmetric `t = 320` results: `u_max = 0.02` still quenches but more slowly (`[120,160]` bin `3.44%` vs. `2.74%`; `[280,320]` `0.021%` vs. `0.011%`). `u_max = 0.05` is almost unchanged (`0.125%` vs. `0.103%` at `[120,160]`). Full 3D with the hard stop (`t = 160`): `u_max = 0.02` gives `3.74%` late RMS (clip: `3.17%`) with `73.6%` duty, and `u_max = 0.05` gives `0.244%` (clip: `0.20%`). The qualitative result holds. Rename the clip to "command (rate) saturation", or model a true stop, and report `u_act` overshoot.

**M5. `e2_3d_nl_long18_Ca20_nl_k0` and `e3_3d_nl_act_um002_k0` decay slowly. They do not lock into a limit cycle.**

- Axisymmetric `t = 320` passive shock (`C_a = 20, R_a = 0.08, R_a_nl = 0.2`), 40-unit bins: `7.91, 5.01, 2.26, 1.12, 0.33, 0.16, 0.055, 0.028%`. This is monotone decay. `R_a_nl = 0.2` does not degrade the optimum.
- Axisymmetric `t = 320` active `u_max = 0.02`: `8.15, 5.65, 3.98, 2.74, 0.67, 0.21, 0.037, 0.011%` (saturation duty `33.8%`). This is slow decay, not a saturated limit cycle. The entry's "stalls quench at `3.17%`" (Dead End #26(c)) is a horizon artifact. Write "slows quench" instead. Full 3D `t = 240` confirms this. The passive shock bins (40 units) are `7.92, 4.96, 2.23, 1.10, 0.32, 0.15%`, and `u_max = 0.02` gives `8.16, 5.59, 3.90, 2.61, 0.61, 0.18%` (duty `42.9%`). Both decay. Neither shows late regrowth.

**M6. The Entry 022 "exact short-coupled combustor" does not have Entry 022's growth rate.** Entry 022 reports `psi = 0.25` linear `k = 0` growth `+0.00075` (`psi_crit ≈ 0.258`). Entry 024 reports `+0.00385` (axisymmetric) and `+0.00247` (3D) for the "same" combustor, which is 3–5× larger. The entry never reconciles this (different cavity set, axisymmetric proxy, base, or window). The bare reference sets every "`×` stronger" ratio in Exp 3, so explain the difference or re-anchor.

**M7. The stiffness guard is incomplete** (Section 1). Add `2 R_a_nl |q_a|` and `|m|/M_c` to `ku`/`kd`. Alternatively, document that the chamber CFL dominates and add an assert.

**M8. Non-physical regimes in the bare nonlinear and stochastic runs are not disclosed.** `e2_3d_nl_long18_Ca0_k0`, `e2_3d_nl_long18_Ca60_k0` and all three `long18_bare` stochastic seeds close the check valve (`m_inj = 0`). `m_inj` peaks at `196% M_c` (3D shock) and `193% M_c` (stochastic), and `p_max` reaches `1.90` (`2.4 p̄`). `short_bare_sd33` drops to `8% M_c`. The lumped incompressible feed model (no cavitation, no waterhammer) is outside its validity here. The `41.03%` / `38.78%` bare numbers measure a check-valve-clipped relaxation oscillation, not "chugging amplitude". The entry should disclose this.

**M9. More seeds and stronger gains do not lower the stochastic floor.** 8-seed axisymmetric proxy: `w_v = 0.25` (`1.5×` stronger linear damping) gives `6.79 ± 2.61%`, and `K_p = 0.90` gives `6.59 ± 2.62%`, vs. `6.89 ± 2.56%` at baseline (`p = 0.94`, `0.82`). The floor is forcing-limited, not damping-limited. Peak `|u_act|` reaches `u_max = 0.20`. Do not extrapolate "stronger linear damping -> lower floor".

**M10. The "simultaneous `1T`/`1R` quench" is done by the baffles and cavities, not by the valve.** I ran the matched *bare* `psi = 0.25` full 3D shocks (`A_0 = 14%`, `t = 160`). `spin_1T` gives `a1T_late = 0.000%`, and `mode_1R` gives `a1R_late = 0.040%`. These equal the active-valve runs (`0.000%` and `0.034%`). The bare residual RMS (`3.02%` for 1T, `0.92%` for 1R) is all `k = 0` (`k0_ac = 2.99%` and `0.92%`): the transverse shock only seeds the unstable chug. The valve suppresses that seeded `k = 0` growth (`0.06%`, `0.04%`). It does nothing measurable to the `1T`/`1R` modes. Restate this in Exp 3 and Law #27.

### Minor

- **m1.** The entry states `M_c = 0.20`. The code uses `M_C_DEF = 0.12` (`exp020…py:75`). This also scales the Lyapunov value `-0.035353`.
- **m2.** `p_mean_dc_pct` uses `p_mean[0]`, which includes the `A_0 = 14%` initial bump. Stored values (`-14.47%` for `Ca20_nl_k0`, `-20.16%` for `Ca0_k0`) are meaningless as "DC shift". Use the unperturbed base.
- **m3.** The `k0_share` table column is the mean of per-seed ratios. For short bare it is `75.5%`, but the ratio of means is `88.3%`. Seed 11 (`43.5%`) dominates. The formula (`std(p_mean)^2 / mean(p_rms^2)`) itself reproduces exactly from the traces (`91.543%`, `85.702%`).
- **m4.** `last_u_sat` is stale outside `advance_block`. `cav_Pc` and `cav_qt` have no NULL guard in `pogo_advance_rk2_block_c`.
- **m5.** `f_zetav` doubles as a 1st-order `tau_act` when `w_v = 0`. Give it its own parameter.
- **m6.** Figure 3C is titled "Late *Stationary* Amplitude" for non-stationary runs, and it overlays a non-matched Entry 022 line. Figure 2A plots the `K_d = 3.5, w_v = 0.18` point (`R^2 = 0.70`, wrong mode). Figure 1A mixes axisymmetric `R_a = 0.15` with 3D `R_a = 0.08` at `C_a = 20`. Figure 1B plots the biased late-window rates.
- **m7.** The `e3_3d_nl_act_wv008_k0` "global peak `18.55%`" equals `p_end`. The run is still growing at `t = 160`, so "peak" is a horizon value.
- **m8.** The baffle drag offset `Δα_baffle` for the active anchor is `-0.0021`, slightly outside the stated `-0.0008` to `-0.0020`.
- **m10.** `a1R_late_pct` is mis-normalized in noise-driven runs. It reads `31.6%` for `e4_stoch_short_act_sd11` and `31.4%` for `short_bare_sd11`, while the total `p_rms_late` is only `4.26%` and `1.72%`. A modal amplitude cannot exceed the total RMS. The prose does not quote these values, but the JSON carries them. Fix the projection or drop the field.
- **m9.** `Exp 1` labels the NumPy check "independent". It is a transcription of the C branches (see Section 1). Rename it, or add an equation-level check like `verify_feed.py`.

---

## 3. 3D Probes (`48×14×40`, 5 baffles + 5+1 cavities)

All runs use the committed kernel (`b66616a69d7d`), except the two `HARDSTOP` runs, which use a `/tmp` copy with `u_eff = clip(u_act, ±u_max)` (`variant/sim`, SHA `2da20675e032`). Analysis: `scripts/an_3d.py`, `scripts/an_st3d.py`.

| Probe | Result | Bearing |
| :--- | :--- | :--- |
| `lin_short_Ca12_R05` (short line, `0.15/0.10`, `C_a = 12`, `R_a = 0.05`) | 3-pair MP **`α = -0.00202`** (`R^2 = 1.00000`); axisymmetric `-0.00045` | C1: full 3D is *more* stable than the axisymmetric proxy (baffle offset `-0.0016`) |
| `lin_long18_Ca20_R00` | `-0.01590` (2nd pole `-0.0570`, `ω = 0.189`); axisymmetric `-0.01550` | Axisymmetric proxy holds at `R_a = 0` |
| `lin_long18_Ca60_R15` | `+0.00955` (`ω = 0.155`); axisymmetric `+0.01099` | Over-compliance cliff confirmed in 3D |
| `nl_Ca20_nl_k0_t240` | 40-unit bins `7.92 … 0.32, 0.15%`; `m_inj` `54–112% M_c` | M5: slow decay, no limit cycle |
| `nl_um002_k0_t240` | bins `8.16 … 0.61, 0.18%`; duty `42.9%` | M5: "stalls at `3.17%`" is a horizon artifact |
| `HARDSTOP_nl_um002_k0` | late `3.74%` (clip `3.17%`), duty `73.6%` | M4: same conclusion, slightly slower |
| `HARDSTOP_nl_um005_k0` | late `0.244%` (clip `0.20%`) | M4: robust |
| `nl_bare_1T` (`psi = 0.25`, no valve) | `a1T = 0.000%`, `k0_ac = 2.99%`, late `3.02%` | M10: baffles and cavities quench 1T |
| `nl_bare_1R` (`psi = 0.25`, no valve) | `a1R = 0.040%`, `k0_ac = 0.92%`, late `0.92%` | M10 |
| `stoch_short_psi065_sd11/22/33` (matched) | `5.50 / 4.33 / 7.50%` → `5.78 ± 1.60%` | M1: matched reference |
| `stoch_short_act_sd44` / `stoch_short_bare_sd44` | `8.27%` / `10.99%` (bare still rising: bins `3.88 … 10.92, 11.03`) | M1, C3 |

Wall time under load: `118–153 min` per run (14 runs in parallel).

---

## 4. Answers to the Agenda Questions

| Agenda item | Answer |
| :--- | :--- |
| 1. Feed ODEs, check valve, rigid tee, `last_u_sat`, stiffness, NULL safety | ODEs exact (`0.0` parity, TF `9e-7`, Lyapunov `7e-16`). Check valve and rigid tee correct. Stiffness guard incomplete (M7), latent NULL and stale-flag issues (m4). |
| 1. Rerun SHA and `check_repo.py` | Both pass. A cold rerun of one axisymmetric run is bit-exact. |
| 2. `CACHE_SIM_TAG` | A hazard: a static constant that matches no code hash, and the cache stores derived statistics (M2). |
| 3. Short-line ceiling | False. `0.22/0.03`, `C_a = 12`, `R_a = 0` gives `-0.00771`. Stability follows `arg Z`, not `|Z|` (C1). |
| 3. `R_a` optimum, two poles, `t = 240`, `R_a_nl` | The optimum is a plateau at `R_a = 0.08–0.10` (`-0.0221`), not `0.05`. No late regrowth to `t = 240`. `R_a_nl = 0.2` decays monotonically to `0.15%` (3D) and `0.028%` (axisymmetric, `t = 320`) (C2, M5). |
| 3. Axisymmetric proxy fidelity | Good at `R_a = 0` (`-0.01550` vs `-0.01590`), `C_a = 60` (`+0.01099` vs `+0.00955`) and `short_Ca12_R05` (proxy is conservative by `0.0016`). The `+0.00246` drift is the bare `psi = 0.25` 3D eigenmode excited by the baffle insertion. It is correctly excluded by the offset-aware fit. |
| 4. `K_d = 3.5` `R^2` drop | A second, well-damped low-frequency branch (`ω ≈ 0.06–0.08`, `α ≈ -0.031`). Correct rates are stronger than reported, and `w_v = 0.10` is stable. `K_d` *degrades* fast valves (`-0.0364 -> -0.0139`) and raises the stochastic floor (`6.89 -> 9.87%`) (M3). |
| 4. `u_act` overshoot | Yes, `+26–45%`. A hard stop changes the numbers a little, not the conclusion (M4). |
| 4. `um002` at long horizon | Slow decay to `0.011%` (axisymmetric `t = 320`) and `0.18%` (3D `t = 240`), not a limit cycle (M5). |
| 4. `1T`/`1R` benefit | None from the valve. Bare runs quench 1T and 1R identically (M10). |
| 4. Check valve and `m_inj` excursions | Bare long-downcomer runs close the check valve, with `m_inj` up to `196% M_c` and `p_max` up to `1.90` (M8). Active and passive-tuned runs stay inside `54–114% M_c`. |
| 5. Seed spread, `sd11`, Entry 022 mismatch | `sd11` is a quiet excursion after a `t = 71` peak. The Entry 022 mismatch comes from a different Brownian path (`n_chunk = 32` vs `200`), window and statistic (M1). Bare runs are non-stationary (C3). |
| 5. Statistical distinguishability, `w_v = 0.25`, `K_p = 0.90` | Active vs. matched `psi = 0.65`: consistent in paired tests (3D `p = 0.019`, axisymmetric `p = 0.007`), not in unpaired tests. `w_v = 0.25` and `K_p = 0.90` give no floor reduction (M9). `K_d` gives spillover (M3). |
| 5. `k0_share` and figures | Formula reproduces exactly. Mean-of-ratios vs ratio-of-means (m3). `a1R` normalization (m10). Figure issues (m6). |

---

## 5. Hardening Checklist

1. Retract the "Exact Passive Impedance Magnitude Ceiling" and Dead End #26(a). Replace it with a phase criterion (`arg Z_eff(iω_k0)`), and add the `psi_u/psi_d = 0.22/0.03` short-line sweep (`C_a ∈ {4, 8, 12, 20}`, `R_a ∈ {0, 0.05, 0.10, 0.25}`) with at least one full 3D anchor.
2. Re-fit every linear rate with a model-order-selected Matrix-Pencil (order from the singular-value gap, minimum 3 pairs). Report the least-damped pole with `R^2`, and drop single-cosine late-window rates from tables and figures.
3. Restate the `R_a` optimum as a plateau at `R_a = 0.08–0.10` (`-0.0221`), and remove the "coalescence at `0.05`" and "EP analogue" wording unless you show branch-frequency merging.
4. Compare like-for-like windows in the axisymmetric vs. 3D table (primary-primary or late-late).
5. Re-run `psi = 0.65` stochastic seeds inside Entry 024's harness (same noise drawing, window and statistic), use it as the reference, and report a paired (common-random-number) test. This audit's matched result is `5.78 ± 1.60%` vs. active `4.39%`, paired `p = 0.019`.
6. Make the noise realization independent of the block size: draw normals per step, or use a pre-generated `dW` sequence, so that the same seed gives the same path across entries.
7. Use at least 8 seeds per stochastic case, report the sample std (`ddof = 1`) and a Welch or Mann–Whitney p-value, and drop "`5.9×` std cut" unless it survives.
8. Stop calling linearly unstable bare cases a "stationary floor". Report their growth (40-unit bins), or compare against a stationary reference.
9. Disclose check-valve closure, `m_inj` peaks (`~196% M_c`) and `p_max` (`~1.9`) for the bare runs, and state the lumped-model validity limit.
10. Replace `CACHE_SIM_TAG` with an automatic hash of `inspect.getsource` for every physics and post-processing function and the imported `e19`/`e21`/`e22` helpers, or cache raw traces only.
11. Rename `u_max` "stroke saturation" to "command saturation", or add a hard mechanical stop, and report `u_act` overshoot above `u_max`.
12. Correct the `K_d = 3.5` rates (`w_v = 0.10` is stabilized, `-0.00108`), explain the second low-frequency branch, and add the fast-valve spillover result (`-0.0364 -> -0.0139` at `w_v = 0.40`).
13. Replace "stalls quench at `3.17%`" (`u_max = 0.02`) with "slows quench" (it decays to `0.011%` by `t = 320` in axisymmetric).
14. Extend the bare nonlinear references (`psi = 0.25` shock) until they saturate, or report the quench ratio at matched horizon with a caveat.
15. Reconcile the Entry 024 bare `psi = 0.25` growth (`+0.00385` / `+0.00247`) with Entry 022 (`+0.00075`).
16. Fix `M_c = 0.20 -> 0.12` in the entry.
17. Compute `p_mean_dc_pct` against the unperturbed base pressure.
18. Add `R_a_nl` and quadratic-orifice slopes to the feed stiffness guard.
19. Guard `cav_Pc` and `cav_qt` against NULL in the RK2 block, and reset `last_u_sat` in `compute_rhs`.
20. Split `f_zetav` and `tau_act` into separate parameters.
21. Fix the figures (m6), and relabel Fig. 3C.
22. Rename the "independent pure-NumPy parity" to "transcription parity", or add an equation-level verifier.
23. Restate the `1T`/`1R` result: the baffles and cavities quench these modes, and the valve only suppresses the seeded `k = 0` chug (M10).
24. Fix or drop `a1R_late_pct` for noise-driven runs (m10).
25. Propagate every correction to `SYNTHESIS.md` (Law #27, Dead End #26), `rocket-combustion/README.md`, `README.md` and `HISTORY.md`.

---

## 6. Read-Only Confirmation

- `git status -s` in `/Users/marcelolx/nearchx/math` at the end of the audit: **empty** (exit 0, no output).
- `find . -newer <audit start> -type f` (excluding `.git` and `.venv`): no files. The ignored `rocket-combustion/sim/__pycache__/` predates the audit (latest file `Dec 6 04:11`).
- I ran all Python with `uv run python -B`. The full rerun and all probes imported a `/tmp/peer_review_024/copy/` copy of `rocket-combustion/`, so the rerun wrote metrics and figures only inside `/tmp`.
- Side effects outside the repo: the probes read the existing `~/.cache/marcelolx-math/exp024` cache (no new cache entries), and the hard-stop variant compiled `~/.cache/marcelolx-math/build/libpogo3d_2da20675e032.dylib`. Delete that file if you want a clean build cache.
