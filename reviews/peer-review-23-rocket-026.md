# Peer Review #23: Rocket Combustion Entry 026 (`99782f4`)

- **Entry:** Grazing-Flow Outer-Wall Liner Impedance (Ingard–Myers / Pridmore-Brown and Guess Bias Resistance) and Baffle-Free Modal-Node-Graded Wall Liner + Micro-Hub All-Mode Stabilization
- **Reviewer:** Independent cross-model audit (Claude Opus 5.5), read-only
- **Date:** 2026-12-13
- **Verdict:** **Major Revisions**
- **Finding counts:** **1 Critical**, **7 Moderate**, **12 Minor**
- **Repository hygiene:** `git status -s` stayed empty during the audit. All scripts, caches, compiled libraries, probe traces and this report are in `/tmp/peer_review_026/`. Probes ran against a `git archive` copy of `HEAD` in `/tmp/peer_review_026/repro/`, with the result cache redirected to `/tmp/peer_review_026/cache/` and the compiled kernel to `/tmp/peer_review_026/build/`.

---

## 0. Summary

The engineering core of Entry 026 survives the audit. The JSON reproduces bit-exactly. An independent `mpmath` Ingard–Myers solver and an independent shooting Pridmore-Brown solver reproduce all 32 analytical anchors to 6 digits. The grazing terms are implemented as documented and do not touch conservation. The fresh probes confirm the main design results:

- The 3-zone + micro-hub liner quenches the `nr = 20, n = 0.50` `1R` limit cycle. The bare 3D LC holds `20.9%` `1R` AC. With the hybrid it decays to `0.060% / 0.005%` at `t = 180`, and the DC offset stays static at `4.50%`. The liner also quenches the `nr = 28, n = 0.25` LC (`13.6% → 0.29%` at `t = 80`, `0.70%` hub).
- The `A0 = 14%` bomb is quenched by `t = 110` (`0.0044%`).
- `64×14` matches `48×14` at `t = 110` (`0.0009%` vs `0.0011%`).
- `Cd_L = 2.0` still quenches (`0.0031%`).
- cav5's `0.0474%` is a static baffle-wake offset (`A0 = 0` control, AC `1e-7`).
- The hybrid beats cav5 on the `1R` bomb (`0.115%` vs `0.285%`), a comparison the entry claimed without running it.

The problems are in the verification headline and in how comparisons are framed:

1. **(C1)** "Naturally reproduces the exact Ingard–Myers `Ω²/ω` limit" is not supported. On late fit windows, the upstream `1T1L−` rate sits closer to the naive no-vortex-sheet value. This holds at `nr = 20, 28` and `40`, so it is not a resolution issue. The downstream `1T1L+` error grows under refinement (`0.6% → 1.4% → 2.0%`). The subtracted bare floor is 1.3–5× the IM–NVS gap.
2. Several "N×" claims are snapshots of exponential transients (Exp 3B), or rankings that hold only at `t = 110` (Exp 3C).
3. Several design laws conflate two effects: the `2%` "porosity-floor rescue" and the "`3×` gap narrowing" (the benchmark changed).
4. The compensation law has no `κ_g` uncertainty band, and `1T1L` damping collapses `1.9–2.5×` if the real `κ_g` is lower than the design value.
5. The documented 3-zone geometry does not match the code.
6. The stochastic "growing seeds" counts come from OLS p-values on strongly autocorrelated samples. Seeds flagged as growing are stationary through `t = 220`.

---

## 1. Reproduction and Hygiene

| Check | Result |
| :--- | :--- |
| `shasum -a 256 exp026_metrics.json` (committed) | `46b8e10ac64dcaf9c346c886eaab74dd248202d9e15bfaadeac4bf7657613821` (matches the entry) |
| Full re-run of `exp026_3d_grazing_graded_liner.py` in a `git archive` copy (cache hits for cached runs, fresh Exp 1 parity and conservation) | **Bit-exact same SHA-256**, 1.25 min wall |
| `uv run python -B scripts/check_repo.py` (repo and copy) | `PASS: Checked 3 tracks, 32 entries, 43 Markdown docs, 32 JSON metric files — 0 errors.` |
| `KERNEL_SHA` / `PHYSICS_CACHE_SHA` | `0c108cfd22da` / `a14a79104feb7878` (both match) |
| `git status -s` at start, during and at exit | empty |

---

## 2. Check 1: Equation-Level and Kernel Audit

### 2.1 Grazing sampling (`compute_grazing_weights`, kernel §7 lines 1689–1745, guard lines 1848–1945)

- **Weights.** The wrapper selects the cells whose centre `η_c` lies in `[0.72, 0.94]` and weights them by `η_c Δη_c` (cylindrical area), normalized to 1. This is an area weight on cell centres, not an overlap-fraction weight. The sampled band therefore changes with `nr`: `nr = 14` samples `η_c = 0.750 / 0.821 / 0.893`, `nr = 20` samples `0.725 … 0.925`, `nr = 28` samples `0.732 … 0.911`.
- **Sign and reversed flow.** The kernel uses `u_g = Σ w_j |u_j|` (absolute value per cell, then weighted sum). `u_g ≥ 0` always, so reversed flow and backflow both raise `R_eff`. This agrees with Guess (resistance depends on `|M|`). Two side effects are not documented:
  1. Inside a band that contains a sign change (recirculation), `Σ w|u|` exceeds `|Σ w u|`.
  2. The sample is the **instantaneous** velocity, so `|u_mean + u'|` makes `R_eff` amplitude-dependent where `u_mean ≈ 0` (a rectified `|u'|` term). This is harmless for the `M_c = 0.12` bases (`u_g ≈ 0.10 ≫ u'`), but it is an extra nonlinearity in the bombs.
- **Mirror symmetry verified.** `lined_down` with reversed flow `-u_0` reproduces `lined_up` with `+u_0` to 12 digits (`-0.0760885224660` vs `-0.0760885224666`). The discrete operator is exactly mirror-symmetric.
- **`R_eff`, `ℓ_eff`.** `R_eff = R_L + κ_g u_g` and `ℓ_eff = ℓ_plate + ℓ_end / (1 + β_ℓ M_g²)` are implemented as written, identically in the RHS and in the stiffness guard. The guard uses its own `u_g, c_g` accumulation from `Q`, consistent with the RHS. In terms of the neck mass flux `q_L = ρ u_neck`, the Guess form `Δp = ρ u_g u_neck / (2 + 1.256 δ*/d)` gives `κ_g = 1/(2 + 1.256 δ*/d) ≈ 0.3–0.5`, so `κ_g = 0.35` is plausible. The Rice washout is usually written `ℓ_end / (1 + 305 M³)`. `1/(1 + 35 M²)` agrees at `M = 0.1` (`0.74` vs `0.77`) and is weaker at `M = 0.2` (`0.42` vs `0.29`). This is an empirical choice, not a citation (m-level).
- **Permeable-wall face.** `Feg[2], Feg[3]` are now zeroed only for inflow (the Peer Review #22 m1 fix). The departed-`L_z` budget `fLz_liner` is accumulated before zeroing. I found no defect.
- **Conservation.** The grazing terms only modulate the `q_L` ODE. They do not enter any flux, so the conservation argument of Entry 025 carries over. The reported `5.27e-15 / 2.83e-15 / 2.19e-15 / 1.26e-15` and the `2.9e-15` 10-config parity reproduce bit-exactly.
- **Diagnostics (m).** Every run in the JSON, and every probe, has `subcrit_hits` of `1e4 … 7e7`. The kernel tests `T < max(Tc_lin, Tc_env_max) && p < max(pc_lin, pc_env_max)` (`c_grazing_liner_3d_kernel.c:394`), a linear-mixing bounding box. The entry lists "strictly **zero** `spinodal / p_clamp / c2_clamp / T_clamp / alpha_neg`" and silently omits the one non-zero counter. The counter is conservative and not a physics failure, but the omission must be disclosed. Better: replace the test with the Heidemann–Khalil locus the entry already computes (`0.4194`).

### 2.2 Independent Ingard–Myers and Pridmore-Brown verifier

Script: `/tmp/peer_review_026/verify_im_pb.py`. Output: `im_pb_verify.json`.

- **Ingard–Myers.** I wrote the dispersion relation in the Fourier convention `e^{iωt − ik_x x − imθ}` from first principles: `v = i k_r J_m'(k_r r) / (Ω ρ)`, pore velocity `v_p = σ p / (ρ Z_q)` with `Z_q = iωℓ + R + σc²/(iωh)`, and Myers `v = (Ω/ω) v_p` (no-vortex-sheet `v = v_p`). I solved it with `mpmath.findroot` (30 digits).
- **Pridmore-Brown.** I integrated the radial `(p, v)` ODE `p' = −iΩρv`, `v' = −v/r − k_x U' v/Ω − i p [Ω/(ρc²) − k_x²/(Ωρ) − m²/(Ωρ r²)]` from `r = 10⁻⁴` (Frobenius start) with DOP853 at `rtol = 1e-12`. I applied the wall condition and found the root by secant iteration. This is a shooting method, fully independent of the entry's parity-folded Chebyshev collocation.

| Quantity | Entry (JSON) | Independent | Agreement |
| :--- | :--- | :--- | :--- |
| IM / NVS, `M_g = 0, 0.15, 0.20, 0.25`, `1T`, `1T1L±` (24 roots) | e.g. `M20 up −0.068667 / −0.059827`, `M20 down −0.023600 / −0.026751` | identical | 6 digits (all 24) |
| PB shooting, uniform flow, Myers wall (12 roots) | Cheb `5.2e-14` from IM | identical to IM | 6 digits |
| PB no-slip `p = 4, 8, 20, 60` (`1T1L±`) | `−0.02869/−0.05284`, `−0.02663/−0.05791`, `−0.02495/−0.06319`, `−0.02407/−0.06659` | identical | 6 digits |
| PB `p = 200` (extra) | n/a | `−0.02374 / −0.06801` | converges to IM `−0.02360 / −0.06867` |
| `2.910×` up/down asymmetry | `0.06867 / 0.02360` | confirmed | exact |

**Verdict on the exact anchors:** correct. The only caveats: (i) the `1T` rows (`k_x = 0`) are trivially flow-independent (`Ω = ω`), so the "`M_g = 0–0.25`" agreement is non-trivial only for `1T1L±`; (ii) see m-finding on the stratified PB panel (§2.3).

### 2.3 Stratified methalox Pridmore-Brown (Fig. 1c, `bases/stratified_pb_b20_n25`)

The script selects the eigenvalue nearest `ω = 1.65`. On the stratified `nr = 20` profile, the liner-coupled `1T` pair below the EP has two members (`N = 24/32/40` all agree):

| `R_L` | Lower branch | Upper branch | Plotted (JSON) |
| :--- | :--- | :--- | :--- |
| 0.045 | `−0.1151 (ω 1.398)` | `−0.1593 (ω 1.859)` | `−0.1593` (upper, more damped) |
| 0.065 | `−0.1711 (ω 1.435)` | `−0.2254 (ω 1.797)` | `−0.2254` (upper) |
| 0.085 | `−0.2310 (ω 1.528)` | `−0.2876 (ω 1.669)` | `−0.2876` (upper) |
| 0.130 | `−0.1043 (ω 1.608)` | n/a | `−0.1043` |

Fig. 1(c) therefore plots the **more-damped** member for `R_L ≤ 0.085`, not the least-damped eigenvalue. This repeats the branch-selection defect of Peer Review #22 (C2, m6, m12). The panel is also never compared to a PDE value. The steady `nr = 20` static PDE gives `−0.1325` at `R_L = 0.085`, versus `−0.231` (least-damped PB) or `−0.288` (plotted). The `1T1L` "up/down" stratified rows (`ω = 2.42 / 2.81`) are travelling-wave duct modes, not the standing `1T1L` of the closed chamber (`ω ≈ 2.40–2.43`).

---

## 3. Check 2: Exp 1D Cylinder PDE (Ingard–Myers Claim)

Scripts: `an_cyl.py` (cached `nr = 28` traces), `jobs.py` (fresh `nr = 20, 40`, reversed-flow and zero-flow runs), `an_probes.py`.

### 3.1 Radial convergence and fit-window sensitivity

`IMfrac` = (PDE − NVS) / (IM − NVS): `1` means exact Ingard–Myers, `0` means the naive no-vortex-sheet model.

| Mode | `nr` | Bare floor | Sub. α `[1,14]` (entry window) | `[4,14]` | `[7,14.5]` | `[1,7]` | IMfrac `[1,14]` / `[7,14.5]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1T1L+` (down), IM `−0.02360`, NVS `−0.02675` | 20 | `−0.01725` | `−0.02374` | `−0.02363` | `−0.02367` | `−0.02530` | `0.96 / 0.98` |
| | 28 | `−0.01669` | `−0.02392` | `−0.02381` | `−0.02385` | `−0.02547` | `0.90 / 0.92` |
| | 40 | `−0.01641` | `−0.02406` | `−0.02395` | `−0.02399` | `−0.02561` | `0.85 / 0.88` |
| `1T1L−` (up), IM `−0.06867`, NVS `−0.05983` | 20 | `−0.01158` | `−0.06484` | `−0.06318` | `−0.06214` | `−0.06975` | `0.57 / 0.26` |
| | 28 | `−0.01103` | `−0.06506` | `−0.06342` | `−0.06238` | `−0.06992` | `0.59 / 0.29` |
| | 40 | `−0.01074` | `−0.06522` | `−0.06360` | `−0.06255` | `−0.07006` | `0.61 / 0.31` |
| Zero flow `1T1L` (Cremer `−0.038559`) | 28 | `−0.01325` | `−0.03800` (1.45%) | | | | n/a |

Findings:

1. **`1T1L−` (upstream) does not reproduce Ingard–Myers.** The lined trace is not a single exponential: the bare-subtracted rate drifts from `−0.070` (`[1,7]`) to `−0.062` (`[7,14.5]`). On the late window, the PDE sits **closer to the no-vortex-sheet value** (`IMfrac = 0.26–0.31`, 4.3% from NVS vs 9.2% from IM). The `5.25%` quoted error is the `[1,14]` mix of an early IM-like transient and a late NVS-like decay. This is converged in `nr` (`20 → 40` changes it by < 0.6%), so it is not a resolution artifact.
2. **`1T1L+` (downstream) is IM-like but drifts away from IM under refinement.** The error grows `0.6% → 1.4% → 2.0%` for `nr = 20 → 28 → 40`. The `1.36%` is a single grid point on a trend that moves toward NVS, not a converged value. The `ω` evidence also points the other way: PDE `ω = 2.4415` is `0.52%` from IM (`2.4289`) but only `0.30%` from NVS (`2.4343`).
3. **Discrimination power is weak.** The IM–NVS gap is `0.0032` (down) and `0.0088` (up). The bare floor that is subtracted is `0.0166` and `0.0110`, which is 5× and 1.3× the gap. The floor also depends on the flow direction (`−0.0167` down, `−0.0110` up, `−0.0133` at zero flow). An additive bare subtraction at the `±0.002` level decides the verdict.
4. **The `p = 4` shear check is window-lucky.** `sh4_1T1L−` gives `0.48%` on `[1,14]`, but `3.2% … 11.3%` on other windows.
5. **The `1T` Guess+Rice check is a substitution test.** At `k_x = 0`, `Ω = ω`, and `u_g = u_0` exactly, so it tests only `R_eff, ℓ_eff` bookkeeping. It does not test grazing aeroacoustics. It passes (`0.38%`).

Conclusion: the headline "**naturally reproduces the exact Ingard–Myers Ω²/ω vortex-sheet limit** … rejects no-vortex-sheet (`10.6%`)" holds for `1T1L+` on one window, and is contradicted for `1T1L−` on late windows. (C1)

---

## 4. Check 3: Fresh Probes, Exp 2 to Exp 4

### 4.1 Exp 2: window and model-order stability (`an_windows.py`, cached traces)

I swept 5 windows × 3 model orders (`max_pairs = 2, 3, 4`) for every linear run.

| Run | Reported `1T` | `1T` range (15 fits) | Reported `1T1L` | `1T1L` range |
| :--- | :---: | :---: | :---: | :---: |
| `e2a_stat_cr00_bl00` | `−0.12068` | `−0.1333 … −0.1207` | `−0.02745` | `−0.0301 … −0.0071` |
| `e2a_graz_cr35_bl35` | `−0.07433` | `−0.0776 … −0.0743` | `−0.03273` | `−0.0356 … −0.0256` |
| `e2b_comp_cr35_bl35` | `−0.11987` | `−0.1303 … −0.1199` | `−0.03200` | `−0.0351 … −0.0246` |
| `e2c_r20_stat_cr00` | `−0.13249` | `−0.1458 … −0.1325` | `−0.04318` | `−0.0472 … −0.0335` |
| `e2c_r20_graz_comp` | `−0.13102` | `−0.1416 … −0.1310` | `−0.04749` | `−0.0492 … −0.0378` |
| `e2d_Mc20_sig1_RL0` | `−0.10623` | `−0.1213 … −0.1062` | `−0.07526` | `−0.0803 … −0.0735` |
| `e2d_Mc20_sig2_comp` | `−0.14550` | `−0.1751 … −0.1455` | `−0.09723` | `−0.1032 … −0.0947` |

- The reported `1T` value is always the least-damped end of the spread (the `[4,22]` window). Ratios between runs are stable within ±2%, so the "cliff" (`−36.5% … −47.2%`) and "recovery" (`97–99%`) survive.
- The table header "3-Pair MP on `t = 35–40`" is wrong. The `1T` branch comes from `[4, 22]` and the `1T1L` branch from `[10, 39]` (`exp025 extract_linear_metrics`).
- "Strictly steady `48×20 n = 0.25`": `b48_20_n25` stopped at `t_max = 1000` with `rhs = 3.1e-7`, not at the `1e-9` tolerance, and `base_osc_pct` is only measured when `rhs ≥ 1e-6`. "Steady to `3e-7`" is accurate. "Strictly steady" is not.

### 4.2 Exp 2: off-design `κ_g` (`jobs.py` group B; liner compensated for `κ_g = 0.35, β_ℓ = 35`, run at a different actual `κ_g`)

| Actual `κ_g / β_ℓ` | `1T` α (`[4,22] / [8,26] / [12,32]`) | `1T` ω | `1T1L` α (`[10,39]`) |
| :--- | :--- | :---: | :---: |
| `0.35 / 35` (design, `e2b`) | `−0.1199 / −0.1303 / −0.1278` | 1.651 | `−0.0320` |
| `0 / 0` | split: upper `−0.098 / −0.110 / −0.091` (ω 1.77) + lower `−0.17 … −0.24` (ω 1.32–1.42) | 1.77 | **`−0.0126`** |
| `0.20 / 20` | `−0.152 / −0.172 / −0.156` | 1.69–1.71 | **`−0.0172`** |
| `0.50 / 50` | `−0.0953 / −0.1005 / −0.0975` | 1.641 | `−0.0337` |
| static uncomp. at `0.35 / 35` (`e2a`) | `−0.0743` | 1.633 | `−0.0327` |

- **`1T` is reasonably robust.** A `±0.15 … 0.35` error in `κ_g` costs 15–25% of `1T` damping. That is still better than the uncompensated liner (−38%).
- **`1T1L` is fragile.** If the real `κ_g` is lower than the design value, `R_eff` drops below the EP. `1T` then splits into an `ω ≈ 1.77` / `1.32–1.42` pair, and **`1T1L` damping collapses 1.9–2.5×** (`−0.032 → −0.017 / −0.013`). Exp 3 targets exactly this mode. The entry presents compensation as a "law" with no uncertainty band on `κ_g`, a closure the entry itself calls empirical. (M3)

### 4.3 Exp 2D: high-Mach "porosity-floor rescue" (`M_c = 0.20`)

New controls (same base, same fits):

| Liner | No grazing (`κ_g = 0`) | Uncompensated (`κ_g = 0.5, β_ℓ = 50`) | Compensated | Recovery |
| :--- | :---: | :---: | :---: | :---: |
| `1%`, `R_L = 0.085` | **`−0.1204`** (new) | `−0.0520` | `−0.1062` | **88%** |
| `2%`, `R_L = 0.130` | **`−0.1534`** (new) | **`−0.0818`** (new) | `−0.1455` | **95%** |

The "`2.80×` rescue" divides the `2%` compensated liner by the `1%` uncompensated liner. It confounds a porosity doubling (`1.27×` with no grazing at all) with compensation (`2.0×` at `1%`). At `1%`, the "saturation ceiling" costs only 12% relative to the zero-grazing optimum. "Requiring higher porosity to recover" is not supported. Higher porosity helps with or without grazing. (M4)

### 4.4 Exp 3A: Pareto claims

- **Window spread.** `3zone_x32` `1T1L`: `−0.0458 … −0.0650` (median `−0.0614`). `cav5_baf` `1T1L`: `−0.0421 … −0.0638` (median `−0.0482`). On `nr = 20`, hybrid `−0.0598 … −0.0822` vs cav5 `−0.0580 … −0.0788`: **the ranges overlap**. The medians still favour the hybrid (`+27%` on `48×14`, `+22%` on `nr = 20`), so "beats on both grids" holds on medians, but the `+30.2% / +23.8%` figures are single-window values.
- **The hybrid gives up `1T`.** The `1T1L` gain is real (`×1.87` on medians, window-robust). But versus the compensated uniform liner the hybrid loses 22% of `1T` damping (`−0.1199 → −0.0932`), and versus the naive 2-zone split it wins on both modes. "Doubles `1T1L` damping" is correct. The `1T` cost should sit next to it.
- **Band geometry does not match the text (M5).** The code (`_3zone_liner`) uses `x_hi = 1.40 − x_end`. The entry, the SYNTHESIS and HISTORY state `1.45 − x_end` and `[0.10, 0.32] ∪ [1.13, 1.35]`. On the `48×14` grid the active cells are: end bands `x_c ∈ [0.122, 0.296] ∪ [1.093, 1.286]`, centre band `[0.330, 1.033]`. The end bands cover **38.0%** of the liner length (entry: `35.2%`). The centre band is centred at `x ≈ 0.68`, not at the `1T1L` node `0.75`, so the layout is not symmetric about the node, as the text claims.
- **Micro-hub crosstalk.** `0.00000` change on `1T / 1T1L` is exact, but the cause is the azimuthal average of `cos θ` over an axisymmetric hub (any `m ≠ 0` mode has zero net hub forcing), not `J_1(0) = 0`.
- **`cav5_baf` tuning.** The cavities are tuned to fixed `w1T = 1.6409` (+`1.15×`) and `w1R = 3.228`. On `48×14` the cav5 `1T` sits at `ω = 1.555` and `1T1L` at `2.33`. On `nr = 20` they sit at `1.551` and `2.32`, versus bare `1.638` and `2.397`. The cavity is tuned to the bare frequency, as in Entry 025, and it shifts the coupled frequency down by 5%. The liner bands use the local `c_wall` and grazing compensation. The comparison favours the liner somewhat, because the cav5 set has no `1T1L`-tuned element and no retuning for `n = 0.25`. This is a fairness caveat, not a defect (m).

### 4.5 Exp 3B: `nr = 20, n = 0.50` `1R` limit-cycle "quench" (`an_bombs.py` on cached traces; fresh `t = 180` and bare runs)

AC standard deviation of `a1R` (%) in 10-unit bins (cached `t = 120` traces):

| Config | `[30,40]` | `[60,70]` | `[90,100]` | `[110,120]` | Decay per 10 units (late) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Entry 025 dual wall | 16.33 | 14.43 | 13.03 | 12.63 | ≈ 1.00 (saturated LC) |
| `5% cav + 5 baf` | 9.79 | 5.46 | 2.91 | 1.84 | 0.79 (`α ≈ −0.024`) |
| hybrid + `0.35%` hub | 7.31 | 2.88 | 1.10 | 0.571 | 0.74 (`α ≈ −0.030`) |
| hybrid + `0.70%` hub | 4.75 | 1.26 | 0.319 | 0.121 | 0.60 (`α ≈ −0.051`) |

- **All three faceplate-equipped configurations quench the LC.** The cav5 set also carries the same `0.35%` centre hub, and it decays steadily at about `α ≈ −0.024`. The `22.0× / 104.8×` "cuts" compare against the saturated dual-wall liner, not against the bare LC. The "`3.2× / 15.3×` better than cav5" are **snapshot ratios of three exponential decays** at `t = 120`. They grow without bound with the horizon, and they reflect a decay-rate difference of `−0.030` and `−0.051` vs `−0.024`. Report decay rates (M2).
- **The DC offset is static.** For hub070, the `rms` bin mean settles at `4.504 → 4.503 → 4.503`, `k0` at `−1.54%`, and `a1R` mean at `+0.74%`. The `4.50%` is the static difference between the frozen LC snapshot and the new equilibrium. Confirmed.
- **Fresh probes:** 
  | Probe | Result |
  | :--- | :--- |
  | Bare `nr = 20, n = 0.50`, `A0 = 0`, `t = 120` (absent from the entry) | `1R` AC std `20.96% → 20.86%` (sustained LC). `rms` mean `10.56–10.59%`. Against bare, the `t = 120` hub035 / hub070 levels are `36×` / `172×` lower. |
  | hybrid + `0.35%` hub to `t = 180` | `1R` AC (10-unit bins) `0.571 (110–120) → 0.403 → 0.278 → 0.198 → 0.131 → 0.089 → 0.060 (170–180)`, a steady exponential decay (`α ≈ −0.037`). The `rms` mean settles at `4.502%` (static). Prefix bit-identical to the entry (`0.5709`). |
  | hybrid + `0.70%` hub to `t = 180` | `0.121 → 0.072 → 0.044 → 0.025 → 0.015 → 0.009 → 0.005` (`α ≈ −0.054`). `rms` mean `4.5016%`. |
  | `nr = 28, n = 0.25` bare, `t = 80` | Sustained LC: `1R` AC `13.5–13.7%`, `rms` AC `5.6%` |
  | `nr = 28, n = 0.25` hybrid + `0.70%` hub, `t = 80` | `1R` AC `9.19 → 2.94 → 0.92 → 0.29%` (20-unit bins), quenching. The static offset is `8.84%`, because the frozen snapshot is far from the new equilibrium. |
  | `diag` | `0` spinodal / clamps in all five runs. `subcrit_hits` `6e7–1e8` (see m2). |

  The quench claim is confirmed and extends to `nr = 28`. The `22× / 105×` and `3.2× / 15.3×` ratios are not properties of the designs. At `t = 180` they would be `≈ 210× / 2500×` (vs dual wall). Decay rates (`−0.024` cav5, `−0.037` hub035, `−0.054` hub070) are the invariant measures.

### 4.6 Exp 3C: nonlinear bombs (cached traces + fresh probes)

Total RMS / `1T` amplitude (%) at matched times, 5-unit means:

| Bomb `1T A0 = 8%` | `t = 20` | `t = 40` | `t = 55` | `t = 80` | `t = 110` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| hybrid 3Z + hub | `1.061 / 3.00` | `0.335 / 0.95` | `0.120 / 0.34` | `0.0145 / 0.040` | `0.0011 / 0.0021` |
| uniform comp. | `0.963 / 2.71` | `0.228 / 0.63` | `0.059 / 0.14` | `0.0131 / 0.0066` | `0.0047 / 0.0020` |
| uniform uncomp. | `1.094 / 3.09` | `0.368 / 1.04` | `0.144 / 0.40` | `0.0266 / 0.067` | `0.0051 / 0.0077` |
| `5% cav + 5 baf` | `0.797 / 2.18` | `0.248 / 0.64` | `0.112 / 0.25` | `0.0521 / 0.040` | `0.0476 / 0.0036` |
| bare | `2.355 / 6.71` | `2.487 / 7.10` | `2.661 / 7.60` | `2.967 / 8.48` | `3.491 / 9.97` (growing) |

- **The ranking is time-dependent (M1).** Through `t = 55`, the **compensated uniform liner and cav5 both beat the hybrid** in total RMS and in `1T` (the hybrid's `1T` band is 22% weaker). The hybrid only overtakes at `t ≳ 80`, when the slow `1T1L` residual dominates. "Beats both uniform and `5%` cavities across every single deterministic bomb" is a `t = 110` snapshot statement.
- **Arithmetic.** "`3,491×` total RMS cut" is `3.491 / 0.001` (rounded). The actual ratio is `3.4906 / 0.0010887 = 3206×`, and the bare run is still growing (Peer Review #22 M4). "3-zone cuts `1T1L` `8.5×`" is `0.017 / 0.002` (rounded). The actual ratio is `0.01729 / 0.00230 = 7.5×`.
- **`1R` bomb.** The suite has **no `cav5` `1R` bomb**, yet the entry claims the hybrid beats cav5 on `1R`. My probe (`D_cav5_1R_A08`, `t = 60`): cav5 `1R = 0.285%`, `rms = 0.158%`, against hybrid `0.115% / 0.062%`. **The claim holds (2.5×)**, but it was not tested by the entry.
- **`1T1L` bomb.** The comparator is the *uncompensated* uniform liner. No compensated uniform `1T1L` bomb exists.
- **Fresh bomb probes:** 
  | Probe | `t = 40` | `t = 60` | `t = 80` | `t = 110` |
  | :--- | :---: | :---: | :---: | :---: |
  | hybrid `A0 = 14%` extended to `t = 110` | `0.838 / 2.36` | `0.274 / 0.77` | `0.059 / 0.165` | **`0.0044 / 0.0103`** |
  | hybrid `64×14`, `A0 = 8%`, extended to `t = 110` | `0.305 / 0.86` | `0.071 / 0.198` | `0.0113 / 0.030` | **`0.0009 / 0.0014`** (48×14: `0.0011 / 0.0021`) |
  | hybrid `Cd_L = 2.0` (`C_D ≈ 0.5`), `A0 = 8%` | `0.511 / 1.45` | `0.178 / 0.51` | `0.041 / 0.117` | **`0.0031 / 0.0079`** |
  | `cav5 + 5 baf`, `A0 = 0` (no bomb) | `0.0470` | `0.0474` | `0.0474` | **`0.0474`**, AC std `1.1e-7` |
  | hybrid, `A0 = 0` (no bomb) | `0` | `0` | `0` | `0` |
  | `cav5 + 5 baf` `1R` `A0 = 8%` (`t = 60`) | `1R 0.809` | `1R 0.285`, `rms 0.158` | n/a | n/a (hybrid at `t = 60`: `1R 0.115`, `rms 0.062`) |

  Values are total RMS / `1T` amplitude in %. All runs have `0` spinodal and clamp hits. These probes **confirm** the quench, axial convergence and `Cd_L` robustness claims. They also show that the `A0 = 14%` and `64×14` rows quoted at `t = 65` and `t = 55` were not yet converged snapshots. cav5's `0.048%` is a pure static offset of the baffled base.

### 4.7 Exp 4: stochastic shoot-out

- **CRN integrity.** Fixed `dt` and per-block `rng.standard_normal((n_sub, 6))` with a configuration-independent `n_sub`. The Brownian paths are identical across configurations, so the Peer Review #22 M6 defect is fixed. I re-ran hybrid seeds 44 and 88 to `t = 220`. Their first `t = 140` reproduce the entry's traces with `max |Δ rms| = 0.0`.
- **Confound (m1).** The hybrid (`hyb_3z_hub`) is grazing-compensated **and** 3-zone **and** has the hub. The reference `unif_graz` is the *uncompensated* static design. The "`1.11×` cut, `8/8` wins" therefore mixes the compensation effect with the zoning and hub effects. The fresh compensated-uniform ensemble (`unif_comp`, same 8 CRN seeds): `1.788 ± 0.149%` (`1T 1.780`, `1T1L 2.835`, `1R 1.459`, `6/8` "growing", `179,248` steps, `0` CFL hits).

  | Pair (`n = 8` CRN) | Means | Ratio | Wins | paired t-p | Wilcoxon p |
  | :--- | :--- | :---: | :---: | :---: | :---: |
  | hybrid vs unif_comp | `1.642` vs `1.788` | `1.089×` | `7/8` | `1.6e-3` | `0.0156` |
  | unif_comp vs unif_graz | `1.788` vs `1.816` | `1.016×` | `8/8` | `5.3e-4` | `0.0078` |
  | unif_comp vs cav5 | `1.788` vs `1.480` | `0.828×` | `0/8` | `3.1e-4` | `0.0078` |

  The confound is real but small. Compensation alone buys `1.6%`. The 3-zone grading plus the hub buy `8.9%`, mostly through `1R` (`1.459 → 1.040`, which is the hub). The entry should report the hybrid against the compensated uniform liner.
- **Gap narrowing.** "Cuts Entry 025's gap by nearly `3×` (`+29.7% → +10.9%`)". Entry 025's `+29.7%` was `1.811 / 1.396` against Entry 025's `cav5_baf_retuned` (`1.396%`). Entry 026's `cav5_baf` with common `C_D` is `1.480%`, **6% worse**. Against the Entry 025 benchmark, the hybrid gap is `1.642 / 1.396 = +17.6%`. About one third of the narrowing comes from the benchmark change (normalizing the cavity drag), not from the hybrid. (M6)
- **"Eliminates the `1R` stochastic deficit".** cav5 contains the same `0.35%` centre hub, so `1R` parity (`1.040` vs `1.099`) is expected. It is not a property of the outer-wall liner.
- **Non-stationarity.** The entry counts `6/8` (hybrid) and `5/8` (cav5) "growing" seeds from OLS slopes on `[80, 140]`, with `p` as low as `1e-24`. The `rms` samples (`Δt = 0.25`) have an integrated autocorrelation time of `τ = 3.6–9.2` time units, so the 60-unit window holds only about `6–16` independent samples. The OLS p-values are meaningless. Long-horizon probes to `t = 220` (20-unit bin means, %):

  | Seed (entry flag) | `[80,140]` | `[140,220]` | Bins `[140–220]` | Slope `80–220` (%/t) |
  | :--- | :---: | :---: | :--- | :---: |
  | hybrid s44 (growing, `p = 8e-14`) | `1.608` | `1.803` | `1.65, 1.93, 2.00, 1.63` | `+0.0029` |
  | hybrid s88 (growing, `p = 4e-19`) | `1.636` | `1.482` | `1.52, 1.34, 1.53, 1.54` | `−0.0006` |
  | cav5 s66 (growing, `p = 1e-11`) | `1.575` | `1.532` | `1.66, 1.45, 1.51, 1.51` | `−0.0002` |
  | cav5 s88 (growing, `p = 2e-16`) | `1.524` | `1.433` | `1.46, 1.48, 1.42, 1.37` | `−0.0005` |

  Three of the four flagged seeds are stationary or decreasing over `t = 140–220`. Hybrid s44 wanders `1.26–2.00%` without a trend that reaches the noise of its own bins. These ensembles are bounded, autocorrelated processes, not "genuine non-stationarity". The growing-seed counts must use autocorrelation-corrected tests (block bootstrap or effective-N), or be removed. The bare ensemble (`8/8`, mean `g = 1.97`) is genuinely growing. (M7)

---

## 5. Check 4: Figures, Prose and Index Consistency

| Location | Claim | Audit |
| :--- | :--- | :--- |
| Entry §2.1, HISTORY, SYNTHESIS #29(a) | "naturally reproduces the exact Ingard–Myers limit … `10.6%` to no-vortex-sheet" | Holds only for `1T1L+` on `[1,14]`. `1T1L−` late windows sit closer to NVS. `1T1L+` drifts from IM under `nr` refinement. (C1) |
| Entry §2.1 | "`nr`-invariant to `1.2%` (`0.1026 / 0.1019 / 0.1014`)" | Compares `n = 0.50` (`nr = 14`) with `n = 0.25` (`nr = 20`). The only like-for-like pair (`n = 0.25`, `nr = 20 → 28`) differs by 9% (`0.1014 → 0.1105`, but the `nr = 28` base is unsteady). (m) |
| Entry §1.1, SYNTHESIS DE #28(a) | "wall-adjacent cell velocity drops by half (`2×`) across `nr = 14 → 20`" | `0.0601 → 0.0450` (−25%) on the same pair of bases, and `0.0377` at `nr = 28`. Not 2×. (m) |
| Entry §1.3, §3A, SYNTHESIS | bands `[0.10, 0.32] ∪ [1.13, 1.35]`, `x_end` formula `1.45 − x_end`, `35.2%` | Code uses `1.40 − x_end`. Active bands `[0.122, 0.296] ∪ [1.093, 1.286]`, `38.0%`. (M5) |
| Entry §2.2 table header | "3-Pair MP on `t = 35–40`" | `1T` from `[4,22]`, `1T1L` from `[10,39]`. (m) |
| Entry §2.2 law 3, SYNTHESIS #29(b), DE #28(b) | "`2.80×` porosity-floor rescue", "requiring `2%`" | Confounded. Compensation recovers 88% at `1%`, 95% at `2%`. (M4) |
| Entry §2.3 3B | "`22.0× / 104.8×` cut", "`3.2× / 15.3×` better than cav5" | Snapshot ratios of decaying transients. (M2) |
| Entry §2.3 3C | "`3,491×`", "`8.5×`" | `3206×`, `7.5×`. (m) |
| Entry §2.3 3C | "beating both `1%` uniform and `5%` cavities across every single deterministic bomb (`1T`, `1T1L`, `1R`)" | `t = 110` only. No cav5 `1R` bomb in the suite (my probe confirms the `1R` ranking). (M1) |
| Entry §2.1 Scope Audit | "every valid 3D run record strictly zero …" | Omits `subcrit_hits` (`1e4–7e7` in every run). (m) |
| Entry §2.4 | "cuts Entry 025's gap by nearly `3×`" | Benchmark changed (`1.396 → 1.480`). `+17.6%` vs the Entry 025 benchmark. (M6) |
| Fig. 1(c) | stratified PB `1T` "V" with minimum `−0.288` | Plots the more-damped branch for `R_L ≤ 0.085`. Least-damped `−0.115 / −0.171 / −0.231 / −0.104`. (m) |
| Fig. 1(a) | markers | `p = 8` and `p = 20` inverted triangles are not in the legend. (m) |
| Fig. 3(a) | legend | `x = 0.28` and `x = 0.38` share marker and colour. (m) |
| Fig. 3(b) | one axis for bomb RMS and `nr = 20` `1R` AC std | Two different metrics on one axis; cav5 `1R` quench trace omitted. (m) |
| READMEs | 🟡 "Pending Review #23" | Consistent. |

---

## 6. Findings

### Critical

**C1. The Ingard–Myers headline of Exp 1D is not supported.**
- `1T1L−` (upstream): the bare-subtracted rate drifts from `−0.070` (`[1,7]`) to `−0.062` (`[7,14.5]`). The late-window value lies closer to the no-vortex-sheet model (`IMfrac 0.26–0.31`) than to IM. This holds at `nr = 20, 28, 40` (`−0.06214 / −0.06238 / −0.06255`). The `5.25%` error is a window mixture.
- `1T1L+` (downstream): the error to IM grows under refinement (`0.6% → 1.4% → 2.0%`, `nr = 20 → 40`), and the PDE `ω` is closer to NVS (`0.30%`) than to IM (`0.52%`).
- The subtracted bare floor (`0.017 / 0.011`) is 5× and 1.3× the IM–NVS gap (`0.0032 / 0.0088`), and it depends on the flow direction (`−0.0167 / −0.0110 / −0.0133` at zero flow).
- The `p = 4` shear `0.48%` is window-dependent (`0.48% … 11.3%`).
- Consequence: "naturally reproduces the exact Ingard–Myers `Ω²/ω` vortex-sheet limit", "rejects no-vortex-sheet (`10.6%`)" and "matches Pridmore-Brown to `0.48%–3.14%`" (entry §2.1, HISTORY, SYNTHESIS #29(a)) must be withdrawn or restated as "between NVS and IM, window-dependent". The verified parts are the zero-flow Cremer check (`1.45%`), mirror symmetry and the `1T` substitution test.

### Moderate

- **M1. Exp 3C bomb rankings are `t = 110` snapshots.**
  - At `t = 20–55` the compensated uniform liner (`0.059%` at `t = 55`) and cav5 (`0.112%`) beat the hybrid (`0.120%`) in total RMS, and both beat it in `1T` (`0.14 / 0.25` vs `0.34%`).
  - "Beats both … across every single deterministic bomb (`1T`, `1T1L`, `1R`)" was asserted without a cav5 `1R` bomb. My probe supports it (`0.115%` vs `0.285%`).
  - The `1T1L` bomb lacks a compensated-uniform comparator.
  - `3,491×` is `3206×`, and `8.5×` is `7.5×`.
- **M2. Exp 3B ratios are snapshots of exponential decays.**
  - cav5 also quenches the LC (`α ≈ −0.024`). The hybrid decays faster (`−0.037 / −0.054`).
  - "`22.0× / 104.8×`" are against the saturated dual wall, not the bare LC (`20.9%`, now measured).
  - "`3.2× / 15.3×` better than cav5" grows with `t_end`.
  - Report decay rates and a bare 3D control.
  - The quench itself is confirmed to `t = 180`, and on `nr = 28, n = 0.25`.
- **M3. The grazing-compensation law has no `κ_g` robustness band.**
  - A liner compensated for `κ_g = 0.35` loses 15–25% of `1T` damping at a real `κ_g = 0 / 0.20 / 0.50`.
  - At `κ_g ≤ 0.20` it crosses below the EP (split `1T` pair at `ω ≈ 1.77 / 1.4`), and **`1T1L` damping collapses** `−0.032 → −0.017 / −0.013`. That is the mode the 3-zone design exists to fix.
- **M4. "`2.80×` porosity-floor rescue" is confounded.**
  - Zero-grazing references give `−0.1204` (`1%`) and `−0.1534` (`2%`).
  - Compensation recovers 88% at `1%` and 95% at `2%`. The `1%` "saturation" costs 12%.
  - Doubling porosity helps by `1.27×` even without grazing.
  - Restate law 3 and DE #28(b).
- **M5. The documented 3-zone geometry differs from the code.**
  - Code: `x_hi = 1.40 − x_end`. Text: `1.45 − x_end`, `[1.13, 1.35]`, `35.2%`.
  - Actual active cells: `[0.122, 0.296] ∪ [1.093, 1.286]` (end bands), `[0.330, 1.033]` (centre), `38.0%` end-band length.
  - The centre band is centred at `0.68`, not at the `0.75` node.
  - Fix the code or the text everywhere, and re-run Exp 3 if the symmetric layout was intended.
- **M6. "Cuts Entry 025's stochastic gap by nearly `3×`" changes the benchmark.**
  - Entry 025's `+29.7%` used `cav5_baf_retuned = 1.396%`. Entry 026's common-`C_D` cav5 is `1.480%`.
  - Against the old benchmark the hybrid gap is `+17.6%` (`1.7×` narrowing).
  - State both, or compare at a fixed benchmark.
- **M7. The stochastic "growing seeds" counts are invalid.**
  - OLS p-values on samples with `τ_int = 3.6–9.2` give an effective N of `6–16` in the window.
  - Seeds flagged as growing (hybrid s88, cav5 s66 / s88) are stationary through `t = 220`.
  - Replace the test with an autocorrelation-corrected one, and extend at least the flagged seeds.

### Minor

- **m1.** The Exp 4 control `unif_graz` is uncompensated. Compensated uniform gives `1.788%`, and the hybrid beats it `1.089×` (`7/8`, Wilcoxon `p = 0.016`). Report this pair as the clean "zoning + hub" effect.
- **m2.** `subcrit_hits` is `1e4–1e8` in every run (linear bounding-box test at kernel line 394), and the entry omits it from the "strictly zero" list. Disclose it, or switch the counter to the Heidemann–Khalil locus.
- **m3.** "`nr`-invariant to `1.2%`" compares `n = 0.50` (`nr = 14`) with `n = 0.25` (`nr = 20`). Same-`n` `20 → 28` gives `+9%`. "Wall-cell velocity halves" is `−25%` (`0.0601 → 0.0450`).
- **m4.** The Exp 2 table header says "MP on `t = 35–40`", but the fits use `[4,22]` (`1T`) and `[10,39]` (`1T1L`). The reported `1T` is always the least-damped window end (spreads 5–20%). On `nr = 20` the hybrid vs cav5 `1T1L` window ranges overlap (`−0.060 … −0.082` vs `−0.058 … −0.079`).
- **m5.** "Strictly steady" `b48_20_n25` stopped at `t_max` with `rhs = 3.1e-7`, and its oscillation amplitude was not measured.
- **m6.** Fig. 1(c) stratified PB plots the more-damped branch member for `R_L ≤ 0.085` (least damped: `−0.115 / −0.171 / −0.231`). This repeats the Peer Review #22 C2 / m12 defect. The panel is never compared to a PDE value (`−0.1325`).
- **m7.** `u_g = Σ w|u|` uses the instantaneous velocity (amplitude-dependent rectification where `ū ≈ 0`), and the band changes with `nr` (cell-centre selection, no overlap weights). The Rice washout `1/(1 + 35 M²)` is an empirical substitute for `1/(1 + 305 M³)`. Document all three.
- **m8.** Zero hub crosstalk follows from the azimuthal average of `cos θ` (all `m ≠ 0`), not from `J_1(0) = 0`. "Eliminates the `1R` stochastic deficit" is mostly the hub, which cav5 also carries.
- **m9.** cav5 fairness: it is tuned to the bare `ω` (coupled `1T` at `1.555` vs liner `1.626`), with no `1T1L` element and no retuning for `nr = 20, n = 0.25`. State this caveat next to every hybrid-vs-cav5 ratio.
- **m10.** The `1T` "Guess + Rice `0.38%`" PDE check has `k_x = 0` and `u_g = u_0` exactly. It verifies impedance bookkeeping, not grazing aeroacoustics. Label it so.
- **m11.** Figures: Fig. 1(a) `p = 8 / 20` markers are not in the legend. Fig. 3(a) `x = 0.28` and `x = 0.38` share a marker. Fig. 3(b) mixes bomb RMS and `1R` AC std on one axis and omits the cav5 `1R` quench curve.
- **m12.** The `A0 = 14%` (`t = 65`) and `64×14` (`t = 55`) rows are reported mid-decay (`0.184%`, `0.103%`). Extended to `t = 110` they reach `0.0044%` and `0.0009%`. Report them at matched `t = 110`.

---

## 7. Numbered Hardening Checklist

1. **(C1)** Re-run the Exp 1D cylinder at `nr = 20, 28, 40` (and `nx = 32, 48`, `nth = 56` to probe the bare floor). Report bare-subtracted rates on at least three windows, plus a two-mode Matrix-Pencil fit of the lined trace. Replace "naturally reproduces exact IM" with the measured `IMfrac` per mode and window. If you keep an IM claim, show it on the late (asymptotic) window and under refinement.
2. **(C1)** Reduce the bare floor (it is 1.3–5× the IM–NVS gap) by axial/azimuthal refinement, or initialize with the lined eigenvector, before using bare subtraction as the discriminator. Report the zero-flow Cremer error (`1.45%`) as the calibration baseline.
3. **(M1)** Report Exp 3C rankings at matched times `t = 20, 40, 55, 80, 110`, or as late decay rates. Add the cav5 `1R` bomb (my value: `0.285%` at `t = 60`) and a compensated-uniform `1T1L` bomb. Correct `3,491× → 3206×` and `8.5× → 7.5×`. Note that the bare reference is still growing.
4. **(M2)** Add a bare 3D `nr = 20, n = 0.50` control (`1R` AC `20.9%`). Report the Exp 3B decay rates (`−0.024` cav5, `−0.037`, `−0.054`) instead of `t = 120` ratios, and add the `nr = 28` quench (`13.6% → 0.29%`).
5. **(M3)** Add an off-design `κ_g` sweep (`0, 0.20, 0.50` at design `0.35`) for both the uniform and the 3-zone compensated liners. Report `1T` and `1T1L`, and state the design margin (for example, design for the lower bound of `κ_g` to stay above the EP).
6. **(M4)** Add zero-grazing `1%` and `2%` references at `M_c = 0.20`. Restate law 3 as "compensation recovers 88% (`1%`) / 95% (`2%`)", and remove "requiring `2%`".
7. **(M5)** Reconcile the 3-zone band formula (`1.40` vs `1.45`) in the code, entry, SYNTHESIS and HISTORY. Report the actual active-cell bands and the end-band fraction. If the symmetric layout `[1.13, 1.35]` was intended, re-run Exp 3A, 3B, 3C and 4.
8. **(M6)** Restate the gap narrowing against a fixed benchmark (`+29.7% → +17.6%` vs `1.396%`, or both).
9. **(M7)** Replace the OLS trend p-values with block-bootstrap or effective-N tests. Extend the flagged seeds to `t ≥ 220` (my probes: three of four are stationary). Remove "6/8 growing" unless the corrected test supports it.
10. **(m1)** Add `unif_comp` to Exp 4 (`1.788 ± 0.149%`), and report hybrid vs `unif_comp` (`1.089×`, `7/8`, `p = 0.016`) as the zoning + hub effect.
11. **(m2)** Report `subcrit_hits`, or switch the counter to the HK mixture locus.
12. **(m3, m5)** Compare `u_g` sampling at a fixed `n_rxn` across `nr = 14, 20, 28`. Correct "halves" to `−25%`. Correct "strictly steady" to "`rhs = 3.1e-7` at `t_max`".
13. **(m4, m12)** Fix the Exp 2 table header windows. Show window spreads for the Pareto table. Report the `A0 = 14%` and `64×14` bombs at `t = 110`.
14. **(m6)** Select the least-damped branch in the stratified PB (or plot both branches), and compare it with the steady `nr = 20` PDE rate.
15. **(m7, m8, m10)** Document the instantaneous `|u|` sampling and its rectification, cell-centre band selection, the Rice washout form, the azimuthal-average origin of zero crosstalk, the shared hub in cav5, and the substitution nature of the `1T` Guess check.
16. **(m9, m11)** State the cav5 tuning caveat next to every hybrid-vs-cav5 ratio, and fix the figure legends and the mixed-metric axis in Fig. 3(b).
17. Propagate every correction to `SYNTHESIS.md` Law #29 and Dead End #28, `HISTORY.md` and both READMEs.

---

## 8. Probe Inventory (`/tmp/peer_review_026/`)

| File | Purpose |
| :--- | :--- |
| `repro/`, `repro_log.txt` | `git archive HEAD` copy, bit-exact JSON reproduction |
| `verify_im_pb.py`, `im_pb_verify.json` | Independent `mpmath` Ingard–Myers and DOP853 shooting Pridmore-Brown |
| `probe_lib.py` | Harness (cache in `cache/`, kernel build in `build/`, design-vs-runtime `κ_g` patch) |
| `capture.py`, `captured_traces.pkl`, `an_cyl.py`, `captured_cyl.pkl` | Re-run of the entry job lists from cache, raw traces |
| `an_windows.py`, `window_sweep.txt` | 5-window × 3-order Matrix-Pencil sweeps of all linear runs |
| `an_bombs.py`, `an_strat.py`, `an_geom.py`, `an_k00.py` | Bomb time evolution, Exp 3B bins, stratified PB branches, band geometry and `u_g` sampling, off-design branches |
| `jobs.py`, `jobs_extra.py`, `an_probes.py`, `out/*.pkl`, `out/jobs_log2.txt` | 41 fresh PDE probes and their analysis |
