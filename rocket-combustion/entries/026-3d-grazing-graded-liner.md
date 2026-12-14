# Entry 026: Grazing-Flow Outer-Wall Liner Impedance (Ingard–Myers / Pridmore-Brown & Guess Bias Resistance) and Baffle-Free Modal-Node-Graded Wall Liner + Micro-Hub All-Mode Stabilization

- **Status:** ✅ Verified & Audited (Peer Review #23 Hardened — [`peer-review-23-rocket-026.md`](../../reviews/peer-review-23-rocket-026.md))
- **Date:** 2026-12-14 *(hardened post Peer Review #23)*
- **Verification Script:** [`exp026_3d_grazing_graded_liner.py`](../sim/exp026_3d_grazing_graded_liner.py) (with [`c_grazing_liner_3d_kernel.c`](../sim/c_grazing_liner_3d_kernel.c), `KERNEL_SHA = 0c108cfd22da`, `-O3 -Wall -Wextra -Werror`, zero warnings; [`c_grazing_liner_3d_wrapper.py`](../sim/c_grazing_liner_3d_wrapper.py); live `inspect.getsource` `PHYSICS_CACHE_SHA = a14a79104feb7878`, bit-exact deterministic [`exp026_metrics.json`](../results/exp026_metrics.json) SHA-256 `ea601ce9ad53ed3b...`).

---

## 1. Scientific Target & Governing Equations

Entry `025` (hardened post Peer Review #22) proved that a conserved permeable-wall `1.0%` distributed outer-wall acoustic liner matches exact cylindrical Cremer theory (`0.15%–1.72%` `1T`, `0.10%–0.33%` `1R` at `nr = 40`), but uncovered **three open engineering barriers** to replacing faceplate baffles and `5.0%` faceplate cavities in a supercritical LOX–CH4 combustor:

1. **Zero-Grazing Impedance Idealization:** Real rocket chambers carry axial grazing Mach numbers $M_g \approx 0.10\text{--}0.20$ along the outer wall, which (a) refract upstream vs. downstream oblique waves (`1T1L±`) across the wall shear layer (**Ingard–Myers / Pridmore-Brown**), (b) add a **Guess (1975) grazing-flow bias resistance** $\Delta R_{\text{graz}} = \kappa_g u_g$ that pushes a statically tuned Cremer liner into the over-damped regime, and (c) wash out reactive neck end-correction mass.
2. **Weakly Damped `1T1L` Residual (`ω ≈ 2.42, α ≈ -0.027`):** A uniform `1T`-tuned outer-wall liner sits off-resonance for the oblique `1T1L` mode, leaving a persistent `1T1L` tail.
3. **Unquenched High-Radial `nr = 20 / 28` `1R` Limit Cycles (`C1` of Peer Review #22):** Outer-wall `1R` pressure weight $J_0(s_{02})^2 = 0.162$ is $6.17\times$ weaker than the faceplate centerline hub weight $J_0(0)^2 = 1.000$, leaving Entry `025`'s dual-band outer-wall liner unable to quench the axisymmetric `1R` limit cycle unmasked at `nr = 20, n = 0.50` (`12.55%` AC `1R`).

### 1.1 Grazing-Flow Wall-Liner Impedance & Outer-Band Sampling (`m7`)

Extending Entry `025`'s 7-equation multi-species Peng–Robinson C99 kernel (`M = [0.60, 1.20, 1.00]`, NIST propellant critical ratios, intentional single-phase supercritical product surrogate $T_{c,3} = 0.36$, exact closed-form quadratic inversions, exact partial-specific enthalpy diffusion, inflow-only tangential zeroing, and exact Heidemann–Khalil mixture critical locus $p_{c,\text{env}} = 0.4194 < \bar{p} = 0.80$), each active outer-wall liner cell $(i, k)$ carries local grazing-flow-modulated impedance:

$$R_{\text{eff}}(i, k) = R_{L,\text{int}}(x_i) + \kappa_g\,u_g(i, k), \qquad \ell_{\text{eff}}(i, k) = \ell_{\text{plate}}(x_i) + \frac{\ell_{\text{end}}(x_i)}{1 + \beta_\ell\,M_g(i, k)^2},$$

$$\frac{dq_L}{dt} = \frac{p_W - p_L - R_{\text{eff}}\,q_L - \bigl(C_{d,L}/\rho_{\text{eff}}\bigr)|q_L|q_L}{\ell_{\text{eff}}}, \qquad u_g(i, k) = \sum_{j:\,\eta_j \in [0.72, 0.94]} w_j\,|u_{i,j,k}|, \qquad M_g(i, k) = \frac{u_g(i, k)}{c_g(i, k)}.$$

Explicit modeling disclosures (`m7`):
- **Cell-center band sampling:** Radial weights $w_j \propto \eta_j \Delta\eta_j$ (normalized to 1) are selected by cell center $\eta_j \in [0.72, 0.94]$ (not fractional cell overlap), so sampled centers shift slightly with `nr` while remaining vastly more grid-stable than the wall-adjacent no-slip cell (`1.4%` drift vs. `-25.1%` across steady `nr = 14 → 20` at fixed $n = 0.25$).
- **Instantaneous $|u|$ sampling:** $u_g$ samples the instantaneous magnitude $|u_{i,j,k}|$ (so reversed flow/backflow still adds positive resistance per Guess, introducing a mild amplitude-dependent rectification term where $\bar{u} \approx 0$ during large bombs, negligible on the $M_c = 0.12$ mean flow where $\bar{u}_g \approx 0.10 \gg |u'|$).
- **Empirical quadratic washout closure:** $1/(1 + 35 M_g^2)$ is an empirical quadratic substitute chosen to match Rice's $1/(1 + 305 M^3)$ at $M = 0.10$ (`0.74` vs. `0.77`, milder at $M = 0.20$: `0.42` vs. `0.29`). Default parameters: $\kappa_g = 0.35$, $\beta_\ell = 35$, $\ell_{\text{plate}} = \ell_{\text{end}} = 0.04$, sharp-edged $C_D = 0.707 \implies C_{d,L} = C_{d,\text{cav}} = 1.00$, with an exact grazing-aware RK2 stiffness guard in `ms_max_inv_dt_c`.

### 1.2 Exact Ingard–Myers & Parity-Folded Chebyshev Pridmore-Brown Anchors

For a cylindrical duct of radius $R = 1$ with axial mean flow $\bar{u}(r)$, density $\bar{\rho}(r)$, sound speed $\bar{c}(r)$, and specific impedance $\tilde{Z}(\omega) = Z(\omega)/\sigma_L$, helical modes $\propto e^{i(\omega t - k_x x - m\theta)}$ satisfy:
- **Exact Ingard–Myers (1959 / 1980) vortex-sheet dispersion:** $k_r J_m'(k_r) - \frac{i\bar{\rho}\Omega^2}{\omega \tilde{Z}(\omega)} J_m(k_r) = 0$ with $\Omega = \omega - k_x \bar{u}_0$, contrasted against the no-vortex-sheet (NVS) condition ($\Omega$ instead of $\Omega^2/\omega$).
- **Exact 1D Radial Pridmore-Brown (1958) Eigenproblem:** Solved via parity-folded Chebyshev collocation ($M_{\text{cheb}} = 24\text{--}40$) for continuous no-slip shear profiles $\bar{u}(r) = u_0(1 - r^p)$ and radially stratified methalox profiles from `b48_20_n25` (all 32 analytical roots independently verified to 6 digits by 30-digit `mpmath` and DOP853 shooting in Peer Review #23).

### 1.3 Modal-Node 3-Zone Grading + Faceplate Micro-Hub Architecture (`M5`, `m8`)

Using zero extra outer-wall open area (`1.0%` uniform porosity along $x \in [0.10, 1.35]$), `_3zone_liner` assigns:
- **End bands** (`1T1L`-tuned, $\omega_{\text{tgt}} = 2.43$): $x \in [0.10, x_{\text{end}}] \cup [1.40 - x_{\text{end}}, 1.35]$ (exact formula `x_hi = 1.40 - x_end`, default $x_{\text{end}} = 0.32 \implies [0.10, 0.32] \cup [1.08, 1.35]$). On the `48×14` stretched grid, active cell centers are `x_c ∈ [0.122, 0.296]` (`7` cells) $\cup$ `[1.093, 1.286]` (`4` cells), covering **`38.0%`** of active liner length.
- **Center band** (`1T`-tuned, $\omega_{\text{tgt}} = 1.6409$): `x_c ∈ [0.330, 1.033]` (`16` cells, `62.0%` of liner length, centered at `x = 0.681`, slightly upstream of the geometric $L_a/2 = 0.75$ midpoint toward the reacting-bell `1T1L` pressure node).
- **Faceplate Micro-Hub (`0.35%` or `0.70%` volume at $r \in [0, 0.25]$, $\omega_H = 3.228$):** Axisymmetric hub ports exert **identically zero net forcing on every $m \neq 0$ mode** by exact azimuthal averaging of $\cos(m\theta)$ (`m8`), giving `0.00000` crosstalk on `1T` and `1T1L` while exploiting the $6.17\times$ stronger $J_0(0)^2$ centerline `1R` pressure weight.

---

## 2. Verification & Results (Hardened Post Peer Review #23)

### 2.1 Exp 1 — Exact Entry 025 Reduction, Parity, Conservation & Honest Multi-Window / Multi-Grid 3D Grazing-Cylinder Audit (`C1`, `m2`, `m3`, `m6`, `m10`)

![Exact IM and No-Slip BL Pridmore-Brown Convergence, 3D Grazing PDE Window and Grid IMfrac Audit, and Least-Damped Stratified Methalox PB vs nr=20 PDE](../results/fig_exp026_ingard_myers_pb.png)

| Verification Benchmark | Measured Result | Exact Reference / Scope |
| :--- | :--- | :--- |
| Entry `025` Reduction ($\kappa_g = \beta_\ell = 0$) | `dQ = 0.00e+00`, `inv_dt = 0.00e+00`, `dL = 4.44e-16` | Bit-exact (`0`) |
| **10-Config Grazing + 3-Zone + Hub Pure-NumPy RHS Parity** | **`2.908e-15`** | Machine precision |
| **Wavy-Bell + Active Grazing-Flow 3-Zone Conservation** | Mass `5.27e-15`, $\mathcal{E}_{\text{tot}}$ `2.83e-15`, $Z_{\text{mix}}$ `2.19e-15`, departed-$L_z$ **`1.26e-15`** | `diag = [0×6]` |
| **Chebyshev PB vs. Exact Analytical IM** ($M_g = 0\text{--}0.25$) | Max err **`5.21e-14`** (`1T1L±` nontrivial; `1T` $k_x=0$ flow-independent); $M_g=0.20$ IM asym. **`2.910×`** | 6-digit independent `mpmath` + shooting |
| Finite No-Slip BL Convergence ($u_0(1 - r^p)$, $M_g = 0.20$) | `1T1L-`: `-0.05284 (p=4) → -0.05791 (8) → -0.06319 (20) → -0.06659 (60)` | Exact IM `-0.06867` |
| **Zero-Flow `1T1L` Cremer Calibration** (`24×28×40`) | `raw = -0.05125`, `bare = -0.01325`, `sub = -0.03800` (**`1.46%`**) | Exact `-0.03856, ω = 2.1259` |
| **Discrete Mirror Symmetry** (`down@-u0` vs `up@+u0`) | **`|Δα| = 5.52e-13`** | Exact (`0`) |
| **`1T` ($k_x = 0$) Guess+Rice Impedance-Bookkeeping Check (`m10`)** | `sub = -0.05492` (**`0.38%` $\alpha$**, `0.21%` $\omega$) | Exact `-0.05513` (tests $R_{\text{eff}}, \ell_{\text{eff}}$ only; $k_x = 0$) |

**Honest Multi-Window & Multi-Grid `IMfrac = (α_sub − α_NVS)/(α_IM − α_NVS)` Audit (`C1` — Retracting Initial "Exact IM" Headline):**

| Uniform $M_g = 0.20$ Mode & Grid | Bare Floor | `α_sub` `[1, 14]` | `α_sub` `[7, 14.5]` | `IMfrac` `[1, 14]` / `[7, 14.5]` | Exact IM / NVS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1T1L+` (down), `24×20×40` | `-0.01725` | `-0.02374` (`0.59%`) | `-0.02367` | `0.96 / 0.98` | `-0.02360 / -0.02675` |
| `1T1L+` (down), `24×28×40` | `-0.01669` | `-0.02392` (`1.36%`) | `-0.02385` | `0.90 / 0.92` | `-0.02360 / -0.02675` |
| `1T1L+` (down), `24×40×40` | `-0.01641` | `-0.02406` (`1.95%`) | `-0.02399` | `0.85 / 0.88` | `-0.02360 / -0.02675` |
| **`1T1L+` (down), refined `48×28×56`** | **`-0.00264`** (`6.3×` lower!) | **`-0.02486`** (`5.33%`) | **`-0.02485`** | **`0.60 / 0.60`** | `-0.02360 / -0.02675` |
| `1T1L-` (up), `24×20×40` | `-0.01158` | `-0.06484` (`5.57%`) | `-0.06214` | `0.57 / 0.26` | `-0.06867 / -0.05983` |
| `1T1L-` (up), `24×28×40` | `-0.01103` | `-0.06506` (`5.25%`) | `-0.06238` | `0.59 / 0.29` | `-0.06867 / -0.05983` |
| `1T1L-` (up), `24×40×40` | `-0.01074` | `-0.06522` (`5.01%`) | `-0.06255` | `0.61 / 0.31` | `-0.06867 / -0.05983` |
| **`1T1L-` (up), refined `48×28×56`** | **`-0.00205`** (`5.4×` lower!) | **`-0.06563`** (`4.42%`) | **`-0.06331`** | **`0.66 / 0.39`** | `-0.06867 / -0.05983` |

**Physical Interpretation of `C1`:** We retract the initial claim that the permeable-wall HLLC face "naturally reproduces the exact Ingard–Myers $\Omega^2/\omega$ limit." On the coarse `24×nr×40` grids, the flow-dependent bare floor (`-0.0167` down vs. `-0.0110` up) is `1.3–5×` larger than the IM–NVS gap (`0.0032 / 0.0088`), downstream `1T1L+` drifts away from IM under `nr` refinement (`0.59% → 1.95%`), upstream `1T1L-` sits closer to NVS on late windows (`IMfrac = 0.26–0.31`), and the `p = 4` shear match (`0.48%` on `[1, 14]`) is window-dependent. Slashing the bare floor `6×` on refined **`48×28×56`** (`-0.00264 / -0.00205`) cleanly reveals the true finite-volume physics: **both modes sit firmly between NVS (`0.0`) and zero-thickness IM (`1.0`) (`IMfrac = 0.60` down, `0.66 / 0.39` up)**, consistent with an $O(\Delta r)$ discrete boundary layer at the permeable face rather than a singular zero-thickness vortex sheet.

**Stratified Methalox PB vs. `nr = 20` PDE (`m6`, Fig. 1c):** Fixing the branch selector exposes both the **least-damped** `1T` branch (`-0.1151 / -0.1711 / -0.2310 / -0.1043` at $R_L = 0.045/0.065/0.085/0.130$) and the more-damped upper branch (`-0.1593 / -0.2254 / -0.2876`). Because the 1D duct model assumes a 100%-lined infinite cylinder with zero combustion driving, its least-damped `1T` rate (`-0.2310` at $R_L = 0.085$) is expectedly stronger than the finite-length (`83%`-lined) reacting 3D bell PDE (`-0.1325`).

**Axisymmetric Base Scope, Same-$n$ Grazing Sampling & Thermodynamic Counter Disclosure (`m2`, `m3`, `m5`):**
- At fixed $n = 0.25$, outer-band grazing velocity `u_g` varies **`1.4%`** across steady `nr = 14 → 20` (`b48_14_n25`: `rhs = 9.88e-10, u_g = 0.1028, u_w = 0.0601`; `b48_20_n25`: `rhs = 3.10e-7` at `t_max = 1000`, `u_g = 0.1014, u_w = 0.0450`) whereas wall-adjacent `u_w` drops **`-25.1%`** (`b48_28_n25` is unsteady at `osc = 15.75%`, `u_g = 0.1105, u_w = 0.0377`; `b48_20_n50` is unsteady at `osc = 26.51%`).
- **`subcrit_hits` disclosure (`m2`):** All 7 bases and every 3D run record strictly **zero** `spinodal / p_clamp / c2_clamp / T_clamp / alpha_neg` violations AND **`chamber_subcrit_cells = 0`** inside the combustion chamber ($x \le 1.50$, where $p \approx 0.80 > p_{c,\text{env}} = 0.4194$). Non-zero kernel `subcrit_hits` (`10^4–10^8` cell-stage evaluations across runs) occur strictly in the **supersonic diverging nozzle expansion** ($x > 1.50$, $M_e \approx 1.75$) where pressure expands below the conservative linear-mixing bounding box (`max(pc_lin, pc_env_max)`).

---

### 2.2 Exp 2 — Grazing Detuning Cliff, Off-Design $\kappa_g$ Margin (`M3`) & Like-for-Like High-Mach Recovery (`M4`)

![Grazing Cliff and Off-Design kappa_g Robustness Margin, Steady nr=20 Grazing Audit, and High-Mach Like-for-Like 1% vs 2% Recovery](../results/fig_exp026_grazing_detuning_compensation.png)

*Exact fit windows (`m4`): `1T` branch extracted on `[4, 22]`, `1T1L` branch on `[10, 39]` (5-window × 3-order spreads show the `[4, 22]` `1T` value is the conservative least-damped end of a `5–10%` spread; all relative ratios hold within `±2%`).*

| Case (Linear $A_0 = 10^{-4}$; `1T` `[4, 22]`, `1T1L` `[10, 39]`) | Base & Setup | $\alpha_{1T}$ ($\omega_{1T}$) | $\alpha_{1T1L}$ ($\omega_{1T1L}$) | Like-for-Like Ratio |
| :--- | :--- | :---: | :---: | :---: |
| `e2a_stat_cr00_bl00` / `cr35_bl35` / `cr50_bl50` | `48×14`, $M_c=0.12$ | `-0.12068` / `-0.07433` / `-0.06372` | `-0.02745` / `-0.03273` / `-0.03292` | **`-38.4%` / `-47.2%` cliff** |
| `e2b_comp_cr35_bl35` / `comp_cr50_bl50` | `48×14`, $M_c=0.12$ | **`-0.11987`** / **`-0.11890`** | `-0.03200` / `-0.03321` | **`99.3%` / `98.5%` recovered** |
| `e2c_r20_bare` / `stat` / `uncomp` / `comp` | `48×20` (`rhs=3.1e-7`, $n=0.25$) | `-0.00538` / `-0.13249` / `-0.08419` / **`-0.13102`** | `-0.02034` / `-0.04318` / `-0.04769` / `-0.04749` | **`-36.5%` → `98.9%` recovered** |
| **High-Mach `1%` (`M4`):** `stat` / `uncomp` / `comp (RL→0.005)` | `48×14`, $M_c=0.20, \kappa_g=0.50$ | `-0.12039` / `-0.05195` / **`-0.10623`** | `-0.06520` / `-0.06943` / `-0.07526` | **`88.2%` recovered** (`11.8%` floor loss) |
| **High-Mach `2%` (`M4`):** `stat` / `uncomp` / `comp` | `48×14`, $M_c=0.20, \kappa_g=0.50$ | `-0.15336` / `-0.08175` / **`-0.14550`** | `-0.08481` / `-0.08499` / `-0.09723` | **`94.9%` recovered** (`1.27×` zero-flow gain) |

**Off-Design $\kappa_g$ Uncertainty Audit (`M3` — Uniform Fragility vs. 3-Zone Immunity & Conservative Lower-Bound Rule):**

| Liner Design (Fixed Geometry) | Actual `(κ_g, β_ℓ) = (0, 0)` | Actual `(0.20, 20)` | Actual `(0.35, 35)` | Actual `(0.50, 50)` |
| :--- | :---: | :---: | :---: | :---: |
| Uniform Comp. (designed `0.35/35`) | `1T = -0.0985 (split ω=1.78)` / **`1T1L = -0.0126`** | `1T = -0.1518` / **`1T1L = -0.0172`** | `1T = -0.1199` / `1T1L = -0.0320` | `1T = -0.0953` / `1T1L = -0.0337` |
| **3-Zone + Hub (designed `0.35/35`)** | `1T = -0.0806 (split ω=1.73)` / **`1T1L = -0.0406`** | **`1T = -0.1405` / `1T1L = -0.0697`** | **`1T = -0.0932` / `1T1L = -0.0594`** | **`1T = -0.0750` / `1T1L = -0.0521`** |
| **Conservative 3-Zone + Hub (designed `0.20/20`)** | **`1T = -0.1248` (no split!) / `1T1L = -0.0405`** | **`1T = -0.0929` / `1T1L = -0.0590`** | `1T = -0.0742` / `1T1L = -0.0517` | `1T = -0.0623` / `1T1L = -0.0464` |

Two crucial Peer Review #23 refinements emerge directly from Exp 2D–2E:
1. **Like-for-Like High-Mach Recovery (`M4`):** Retracting the confounded "`2.80×` porosity-floor rescue" / `"requiring 2%"` claim: doubling porosity boosts zero-grazing damping by `1.27×` even at $\kappa_g = 0$ (`-0.1204 → -0.1534`), while local grazing compensation recovers **`88.2%`** at `1%` (losing only `11.8%` to the $R_{L,\text{int}} = 0.005$ floor) and **`94.9%`** at `2%`.
2. **Off-Design $\kappa_g$ Margin (`M3`):** Compensating a *uniform* liner for nominal $\kappa_g = 0.35$ is fragile on `1T1L` (`-0.0320 → -0.0172 / -0.0126`, a `1.9–2.5×` collapse if real $\kappa_g \le 0.20$). By contrast, **3-zone modal-node grading immunizes `1T1L` across the full `[0, 0.50]` band** (`-0.0406` to `-0.0697`), and designing conservatively for the **lower bound $\kappa_g = 0.20$** keeps `R_eff` above the EP even at zero grazing (`-0.1248` `1T`, zero EP split), trading `-0.019` `1T` at $\kappa_g = 0.35$.

---

### 2.3 Exp 3 — Modal-Node 3-Zone Pareto, `nr = 20 / 28` `1R` Decay Rates & Matched-Time Common-$C_D$ Bombs (`M1`, `M2`, `M5`, `m4`, `m9`, `m12`)

![2x2 Modal-Node Pareto Frontier, Nonlinear 1T Bombs to t=110, Dedicated nr=20 1R AC Limit-Cycle Quench to t=180, and Fixed-dt CRN Stochastic Shootout including Unif. Comp.](../results/fig_exp026_modal_node_hybrid_stoch.png)

#### 3A. Modal-Node 3-Zone Pareto with 15-Fit Window Spreads (`m4`, `m9`)
*Fairness caveat (`m9`): `cav5_baf` uses Entry `025`'s bare-$\omega$ cavity tuning (shifting coupled `1T` to `ω = 1.555` vs. liner `1.625`), carries no dedicated `1T1L` cavity band, and is not retuned for `n = 0.25`; liner bands use local `c_wall` and grazing compensation.*

| Architecture (Active Grazing $\kappa_g = 0.35, \beta_\ell = 35$) | Grid | $\alpha_{1T}$ `[4,22]` (15-fit med `[min, max]`) | $\alpha_{1T1L}$ `[10,39]` (15-fit med `[min, max]`) | Direct `1T1L` / `1R` |
| :--- | :---: | :---: | :---: | :---: |
| `1%` Uniform Comp. (`e2b_comp_cr35_bl35`) | `48×14` | `-0.11987` (`-0.1278 [-0.1303,-0.1199]`) | `-0.03200` | `-0.03399` / — |
| `1%` Naive 2-Zone (`x = 0.72`) | `48×14` | `-0.08311` (`-0.0884 [-0.0885,-0.0831]`) | `-0.04281` (`-0.0428 [-0.0477,-0.0390]`) | — |
| `1%` 3-Zone `x_end = 0.28` / `0.38` | `48×14` | `-0.10316` / `-0.07943` | `-0.05523` / `-0.06448` | — |
| **`1%` 3-Zone `x=0.32` + `0.35%` Hub (Hybrid)** | `48×14` | **`-0.09324`** (`-0.0979 [-0.1003,-0.0932]`) | **`-0.05936`** (`-0.0594 [-0.0720,-0.0534]`) | **`-0.06282` / `-0.10893`** |
| `5.0%` Faceplate Cavities + `5` Baffles (`m9` caveat) | `48×14` | `-0.07839` (`-0.0817 [-0.0827,-0.0784]`) | `-0.04558` (`-0.0515 [-0.0622,-0.0456]`) | — |
| **Steady `nr = 20`: Hybrid (`e3a_r20_hyb_1T`)** | `48×20` | **`-0.10275`** (`-0.1082 [-0.1098,-0.1027]`) | **`-0.07481`** (`-0.0808 [-0.0982,-0.0694]`) | — / **`-0.06436`** (bare `-0.02080`) |
| **Steady `nr = 20`: `5%` Cav + `5` Baf (`m9` caveat)** | `48×20` | `-0.09228` (`-0.0963 [-0.0973,-0.0923]`) | `-0.06044` (`-0.0703 [-0.0808,-0.0602]`) | — |

Relative to compensated uniform (`-0.1199 / -0.0320`), the 3-zone hybrid **gives up `22%` of `1T` damping (`-0.0932`) in exchange for `1.86×` (`1.85×` direct) stronger `1T1L` damping (`-0.0594 / -0.0628`)**, while dominating naive 2-zone on both modes and leading `cav5_baf` on medians (`+20%` `1T`, `+15%` `1T1L` on `48×14`; `+12%` `1T`, `+15%` `1T1L` on `nr = 20`, with overlapping `1T1L` window ranges on `nr = 20`, subject to the `m9` tuning caveat).

#### 3B. High-Radial `nr = 20` & `nr = 28` Axisymmetric `1R` Limit-Cycle Quench — Invariant Decay Rates (`M2`)

Replacing horizon-dependent `t = 120` snapshot ratios with **bare 3D controls, `t = 180` extensions, `nr = 28` verification, and invariant 10-unit-binned `1R` AC decay rates** (`α_1R_ac` over $t \ge 30$):

| Axisymmetric `1R` LC Control ($A_0 = 0$, $C_D = 0.707$) | Grid & Horizon | Static DC Offset | Final `1R` AC Std | **Invariant `α_1R_ac`** | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Bare 3D Control (`e3b_r20_bare`)** | `48×20, n=0.50, t=120` | — | **`21.053%`** | **`+0.0000`** | Sustained violent `1R` LC |
| Entry `025` Dual-Band Wall Liner (`e3b_r20_dual_e25`) | `48×20, n=0.50, t=120` | — | **`12.548%`** | `-0.0032` | Fails to quench (stalled LC) |
| `5.0%` Cavities + `5` Baffles (`e3b_r20_cav5_baf`, shares `0.35%` hub) | `48×20, n=0.50, t=120` | `4.559%` | `1.838%` | **`-0.0207`** | Quenches monotonically |
| **Hybrid 3-Zone + `0.35%` Hub (`e3b_r20_hyb_hub035_180`)** | `48×20, n=0.50, t=180` | `4.502%` *(static)* | **`0.059%`** (`0.571%` at `120`) | **`-0.0339`** (`1.64×` faster than `cav5`) | Steady exponential quench |
| **Hybrid 3-Zone + `0.70%` Hub (`e3b_r20_hyb_hub070_180`)** | `48×20, n=0.50, t=180` | `4.502%` *(static)* | **`0.005%`** (`0.120%` at `120`) | **`-0.0487`** (`2.35×` faster than `cav5`) | Deep exponential quench |
| **Bare `nr = 28, n = 0.25` (`e3b_r28_bare`)** | `48×28, n=0.25, t=80` | — | **`13.593%`** | **`+0.0000`** | Sustained `nr = 28` `1R` LC |
| **Hybrid + `0.70%` Hub `nr = 28` (`e3b_r28_hyb_hub070`)** | `48×28, n=0.25, t=80` | `8.840%` *(static)* | **`0.204%`** | **`-0.0575`** | Quenches `nr = 28` `1R` LC! |

All three faceplate-hub-equipped designs quench the `nr = 20` `1R` LC (whereas Entry `025`'s outer-wall-only dual band fails at `12.55%`), with the baffle-free hybrid decaying **`1.64×` (`0.35%` hub) to `2.35×` (`0.70%` hub) faster** than `cav5_baf`, holding a strictly static `4.502%` snapshot-to-equilibrium DC offset through `t = 180`, and extending cleanly to quench the **`nr = 28, n = 0.25`** `1R` LC (`13.59% → 0.204%`, `α = -0.0575`).

#### 3C. Common-$C_D = 0.707$ Multi-Mode Bombs — Matched-Time Rankings & Complete Controls (`M1`, `m12`)

**Matched-Time Evolution (`1T` $A_0 = 8\%$ Bomb, 5-Unit Means `RMS% / 1T%`):**

| Configuration (`C_D = 0.707`, $\kappa_g = 0.35, \beta_\ell = 35$) | `t = 20` | `t = 40` | `t = 55` | `t = 80` | `t = 110` (end) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bare (`e3c_nl_bare_1T_A08`, still growing!) | `2.355 / 6.71` | `2.487 / 7.10` | `2.661 / 7.60` | `2.967 / 8.48` | `3.491 / 9.97` |
| `5%` Cav + `5` Baf (`e3c_nl_cav5_1T_A08`; `A0=0` DC `0.0474%`) | **`0.797 / 2.18`** | `0.248 / 0.64` | `0.112 / 0.25` | `0.0521 / 0.040` | `0.0476 / 0.004` (`1T1L=0.016`) |
| `1%` Unif. Uncomp. (`e3c_nl_unif_graz_1T`) | `1.094 / 3.09` | `0.368 / 1.04` | `0.144 / 0.40` | `0.0266 / 0.067` | `0.0051 / 0.008` (`1T1L=0.016`) |
| **`1%` Unif. Comp. (`e3c_nl_unif_comp_1T`)** | `0.963 / 2.71` | **`0.228 / 0.63`** | **`0.059 / 0.14`** | **`0.0131 / 0.007`** | `0.0047 / 0.002` (`1T1L=0.017`) |
| **Hybrid 3Z+Hub (`e3c_nl_hyb_1T_A08`)** | `1.061 / 3.00` | `0.335 / 0.95` | `0.120 / 0.34` | `0.0145 / 0.039` | **`0.0011 / 0.002`** (**`1T1L=0.002`**) |
| **Hybrid `Cd_L = 2.0` (`e3c_nl_hyb_Cd20_1T_A08`)** | `1.246 / 3.53` | `0.511 / 1.45` | `0.232 / 0.66` | `0.0413 / 0.117` | **`0.0031 / 0.008`** |
| **Hybrid $A_0 = 14\%$ (`e3c_nl_hyb_1T_A14_110`)** | `2.132 / 6.02` | `0.838 / 2.36` | `0.365 / 1.03` | `0.0591 / 0.165` | **`0.0044 / 0.010`** |
| **Hybrid `64×14` (`e3c_nl_hyb_64_1T_110`)** | `1.023 / 2.88` | `0.305 / 0.86` | `0.103 / 0.29` | `0.0113 / 0.030` | **`0.0009 / 0.001`** |

- **Time-Dependent Ranking (`M1`):** Through `t = 55`, **compensated uniform (`0.059%`) and `cav5+5 baf` (`0.112%`) beat the hybrid (`0.120%`)** on `1T` because the hybrid allocates `38%` of its liner to `1T1L`. For `t ≥ 80`, once the slow `1T1L` tail dominates, the hybrid overtakes cleanly — cutting `1T1L` **`7.5×`** vs. compensated uniform (`0.0173% → 0.0023%`) and total RMS **`3,206×`** vs. growing bare (`3.4906% / 0.001089%`) by `t = 110`. The `A0 = 0` control `e3c_nl_cav5_A0_ctrl` confirms `cav5`'s `0.0474%` plateau is a **pure static baffle-wake DC offset** (`1T = 1T1L = 1R = 0`).
- **Extreme & Refined Robustness (`m12`):** At matched `t = 110`, `A0 = 14%` (`0.0044%`), `64×14` (`0.0009%`, matching `48×14`'s `0.0011%`), and doubled sharp-edged drag `Cd_L = 2.0` (`0.0031%`) all quench cleanly.
- **Direct `1T1L` (`t = 80`) & `1R` (`t = 60`) Bombs (Complete Comparators):**
  - `1T1L` ($A_0 = 8\%, t = 80$): Bare `0.554%` (`1T1L = 1.960%`) → `cav5+5 baf` `0.093%` (`0.299%`) → `unif_comp` `0.076%` (`0.294%`) → `unif_graz` `0.074%` (`0.286%`) → **Hybrid `0.023%` (`0.090%`, `3.25×` lower `1T1L` than compensated uniform & `3.31×` lower than `cav5+5 baf`!)**.
  - `1R` ($A_0 = 8\%, t = 60$): Bare `1.311%` (`1R = 2.610%`) → `unif_graz` `0.592%` (`1.186%`) → **`cav5+5 baf` `0.158%` (`1R = 0.285%`)** → **Hybrid `0.062%` (`1R = 0.115%`, `2.5×` lower than `cav5+5 baf` and `10.3×` lower than uniform!)**.

---

### 2.4 Exp 4 — Brownian Invariance, True Fixed-`dt` CRN ($n = 8, t = 140$, incl. `unif_comp`) & `t = 220` Stationarity (`M6`, `M7`, `m1`, `m8`)

- **Coupled-Path Brownian Invariance:** `L2 = 2.085e-4`, `RMS ratio = 1.000001`, `cfl_hits = (0, 0)`.
- **Exact CRN Lock:** Fixed `dt = 0.25/320 = 0.00078125`, **exact `179,248` steps across all 40 `t = 140` runs**, **`total_cfl_guard_hits = 0`**, $\Gamma_w = 0.2239\%$.

| Configuration ($n = 8$ CRN Seeds, $t \in [80, 140]$) | Late RMS Mean $\pm$ SD | `rms / Γ_w` | `1T` Late | `1T1L` Late | `1R` Late | Mean $\tau_{\text{int}}$ | `t = 220` Stationarity (`M7`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Bare (`e4_bare`, genuinely growing, `g = 1.97`) | `3.766 ± 0.315%` | `16.82` | `6.203%` | `4.951%` | `2.247%` | `0.47` | Growing (`6/8` `N_eff/MBB` $p<0.05$) |
| `1%` Unif. Uncomp. (`e4_unif_graz`) | `1.816 ± 0.151%` | `8.11` | `1.909%` | `2.907%` | `1.448%` | `1.11` | Bounded autocorrelated |
| **`1%` Unif. Comp. (`e4_unif_comp`, `m1`)** | **`1.788 ± 0.149%`** | `7.99` | `1.780%` | `2.835%` | `1.459%` | `1.08` | Bounded autocorrelated |
| **Baffle-Free `1%` 3Z + `0.35%` Hub (`e4_hyb_3z_hub`)** | **`1.642 ± 0.131%`** | **`7.33`** | `1.826%` | `2.670%` | **`1.040%`** | `1.24` | **Bounded through `t = 220`!** |
| `5.0%` Cavities + `5` Baffles (`e4_cav5_baf`, `m9` caveat) | **`1.480 ± 0.092%`** | **`6.61`** | **`1.714%`** | **`2.311%`** | `1.099%` | `1.93` | **Bounded through `t = 220`!** |

**Clean Deconfounded Paired CRN Results (`m1`, `M6`, `m8`):**
- **Compensation alone (`unif_comp` vs. `unif_graz`):** `1.788%` vs. `1.816%` (**`1.016×`**, `8/8` wins, $t$-$p = 5.30\times 10^{-4}$, Wilcoxon $p = 0.0078$).
- **Clean zoning + micro-hub effect (`hyb_3z_hub` vs. `unif_comp`):** `1.642%` vs. `1.788%` (**`1.089×`**, **`7/8` wins**, $t$-$p = 1.64\times 10^{-3}$, Wilcoxon $p = 0.0156$), driven primarily by the `0.35%` micro-hub cutting `1R` from `1.459% → 1.040%` (which matches `cav5_baf`'s `1.099%` because `cav5_baf` carries the exact same `0.35%` center hub, `m8`).
- **Fixed-Benchmark Gap Reporting (`M6`):** Against Entry `025`'s original `cav5_baf_retuned` (`1.396%`), our hybrid sits at **`+17.6%`** (`1.7×` narrowing from Entry `025`'s `+29.7%`); against Entry `026`'s common-$C_D = 0.707$ `cav5_baf` (`1.480%`), it sits at **`+10.9%`** (`0/8` wins, $t$-$p = 4.10\times 10^{-3}$, Wilcoxon $p = 0.0078$).
- **Long-Horizon `t = 220` Stationarity Verification (`M7`):** Extending the 4 seeds previously flagged by invalid naive OLS to `t = 220` proves the controlled ensembles are **bounded, strongly autocorrelated stationary processes** ($\tau_{\text{int}} = 3.6\text{--}7.7$ time units over `[80, 220]`):
  - `e4_long_hyb_s44`: `[140, 220]` bins `[1.658, 1.934, 2.000, 1.635]%`, `slope = +0.0029`, $N_{\text{eff}}$ $p = 0.172$.
  - `e4_long_hyb_s88`: `[140, 220]` bins `[1.520, 1.341, 1.523, 1.541]%`, `slope = -0.0006`, $N_{\text{eff}}$ $p = 0.769$, MBB $p = 0.674$.
  - `e4_long_cav5_s66`: `[140, 220]` bins `[1.655, 1.458, 1.507, 1.506]%`, `slope = -0.0002`, $N_{\text{eff}}$ $p = 0.849$, MBB $p = 0.814$.
  - `e4_long_cav5_s88`: `[140, 220]` bins `[1.460, 1.479, 1.424, 1.371]%`, `slope = -0.0005`, $N_{\text{eff}}$ $p = 0.643$, MBB $p = 0.544$.

---

## 3. Verified Scope, Limitations & Next Hypothesis

- **Verified Scope:** Single-phase supercritical methalox PR mixing rules with intentional product surrogate $T_{c,3} = 0.36$, constant-property laminar/moderate transport ($\mathrm{Re} = 2000$), Guess/Rice-style grazing-flow wall-liner impedance with outer-band cell-center sampling ($\eta \in [0.72, 0.94]$), sharp-edged $C_D = 0.707$ orifice drag (verified to $C_{d,L} = 2.0$), `48×14` testbed cross-audited against `nr = 20` (`rhs = 3.1e-7`, `n = 0.25`) and `nr = 20 / 28` `1R` limit-cycle quench runs, and `t = 220` bounded stochastic checks.
- **Explicit Limitations:** (i) Permeable-wall HLLC grazing acoustics sit between NVS and zero-thickness IM (`IMfrac = 0.39–0.66` on refined `48×28×56`); (ii) Guess $(\kappa_g, \beta_\ell)$ are empirical closures requiring lower-bound design margins; (iii) `cav5_baf` still holds a `10.9%` (`+17.6%` vs. E025) continuous white-noise edge (`1.480%` vs `1.642%`); (iv) transport remains constant-property rather than dense-fluid supercritical Chung et al.
- **Next Hypothesis (`027`):** Return to Entry `024`'s hydraulic feed-system frontier and replace the lumped 2-branch downcomer with a **distributed 1D compressible waterhammer feed-pipe + Brennen turbopump cavitation compliance ($C_b$) & mass-flow gain factor ($M_b$)** to test multi-harmonic organ-pipe pogo instability, non-passive $M_b$ cavitation auto-oscillation, and spatial accumulator placement (node blind-spots vs. pump-discharge optimum).
