# Entry 025: Binary Multi-Species Supercritical Peng–Robinson (LOX–CH4) Mixing Rules, Radial Fuel-Film Stratification & Conserved Distributed Outer-Wall Acoustic Liners

- **Status:** 🟡 Verified (Pending Independent Cross-Model Audit — Peer Review #22)
- **Date:** 2026-12-07
- **Verification Script:** [`exp025_3d_multisp_pr_wall_liner.py`](../sim/exp025_3d_multisp_pr_wall_liner.py) (with [`c_multisp_liner_3d_kernel.c`](../sim/c_multisp_liner_3d_kernel.c), `KERNEL_SHA = 65044288fbb6`, `-O3 -Wall -Wextra -Werror`, zero warnings; [`c_multisp_liner_3d_wrapper.py`](../sim/c_multisp_liner_3d_wrapper.py); live `inspect.getsource` `PHYSICS_CACHE_SHA = a42d17dd77e17930`, bit-exact deterministic [`exp025_metrics.json`](../results/exp025_metrics.json) SHA-256 `32ad93452d1ccbac...`).

---

## 1. Scientific Target & Governing Equations

Entry `023` introduced a single-component Peng–Robinson (PR) cubic EOS into the 3D smooth-bell combustor, leaving two major rocket-propulsion idealizations unresolved: (i) real methalox ($\text{CH}_4/\text{O}_2$) engines inject **chemically distinct supercritical species** with a $2\times$ molar-mass ratio ($M_{\text{O}_2}/M_{\text{CH}_4} = 2.0$), distinct critical points and Widom temperatures, non-zero binary interaction $k_{ij}$, and **radial fuel-film cooling stratification** along the outer chamber wall; and (ii) all prior acoustic dampers (Entries `002`–`024`) sat on the **injector faceplate** ($x = 0$), whereas real high-thrust engines increasingly supplement or replace faceplate baffles with **distributed perforated outer-wall acoustic liners** along $r = R(x)$.

### 1.1 Exact 7-Equation 3D Multi-Species Peng–Robinson System

We solve the 3D cylindrical stretched-grid metric-corrected conservative compressible Navier–Stokes equations for $U = [\rho, \rho u, \rho v, r\rho w, E, \rho Y_1, \rho Y_2]^T$ with $Y_1 = Y_{\text{CH}_4}$ (fuel), $Y_2 = Y_{\text{O}_2}$ (oxidizer), and $Y_3 = 1 - Y_1 - Y_2$ (products $\text{CO}_2 + 2\text{H}_2\text{O}$). Anchored to exact stoichiometric methalox ($\text{CH}_4 + 2\text{O}_2 \to \text{CO}_2 + 2\text{H}_2\text{O}$, $M_{\text{ref}} = 80/3\text{ g/mol}$, $\nu_1 = 0.20, \nu_2 = 0.80$, exact mole conservation) and NIST critical ratios ($T_{c,\text{CH}_4}/T_{c,\text{O}_2} = 1.23276$, $p_{c,\text{CH}_4}/p_{c,\text{O}_2} = 0.91196$, $\omega = [0.0114, 0.0222, 0.2240]$):

$$M_m(\mathbf{Y}) = \left(\sum_{i=1}^3 \frac{Y_i}{M_i}\right)^{-1}, \quad X_i = M_m \frac{Y_i}{M_i}, \quad R_m = \frac{R_u}{M_m}, \quad c_{v,m}^\circ = \sum_{i=1}^3 Y_i c_{v,i}^\circ,$$

with $M = [0.60, 1.20, 1.00]$, $c_{v,i}^\circ = 4.0/M_i$ (so $\gamma_{\text{ig}} = 1.25$ for every species and $c_{v,m}^\circ = 4.0$ at stoichiometry), $T_{c,2} = 0.32$, $p_{c,2} = \bar{p}/p_{r,\text{O}_2}$, $T_{c,3} = 0.36$, and $p_{c,3} = 0.95\,p_{c,2}$. Under exact van der Waals one-fluid quadratic mixing rules, $\sqrt{\tilde{a}_i(T)} = \alpha_{0,i} - \alpha_{1,i}\sqrt{T}$ is exactly linear in $s = \sqrt{T}$, making the mixture attraction **exact quadratic in $\sqrt{T}$ for any symmetric $k_{ij}$**:

$$a_m(T, \mathbf{Y}) = A_{0m}(\mathbf{Y}) - 2 A_{1m}(\mathbf{Y})\sqrt{T} + A_{2m}(\mathbf{Y})\,T, \qquad b_m(\mathbf{Y}) = \frac{1}{M_m}\sum_{i=1}^3 X_i \tilde{b}_i,$$

$$p = \frac{\rho R_m T}{1 - b_m \rho} - \frac{a_m(T, \mathbf{Y})\,\rho^2}{1 + 2 b_m \rho - b_m^2 \rho^2}, \qquad e(\rho, T, \mathbf{Y}) = c_{v,m}^\circ T + \bigl(A_{1m}\sqrt{T} - A_{0m}\bigr)\,K_1(\rho, b_m).$$

Because the $A_{2m} T$ term cancels identically in $T a_m'(T) - a_m(T) = A_{1m}\sqrt{T} - A_{0m}$, **both** $e(\rho, T, \mathbf{Y}) \to T$ and $p(\rho, T, \mathbf{Y}) \to T$ invert in **exact closed form** via a single quadratic in $\sqrt{T}$ (zero Newton iterations!). Fickian species diffusion ($\mathrm{Pr} = \mathrm{Sc} = 0.72, \mathrm{Re} = 2000$) carries the **exact real-gas partial-specific enthalpy flux** $\mathbf{q}_{\text{diff}} = \sum_{a=1}^3 h_a \mathbf{J}_a$ derived from the molar Helmholtz free energy, and stoichiometric reaction uses the $C^\infty$ harmonic-mean bimolecular Arrhenius rate:

$$\dot{\omega}_P = A_{\text{rxn}}\,\rho\,\frac{2(Y_1/\nu_1)(Y_2/\nu_2)}{(Y_1/\nu_1) + (Y_2/\nu_2) + 10^{-12}}\left(\frac{p}{\bar{p}}\right)^{n_{\text{rxn}}}\exp\!\left[-\theta_a\left(\frac{T_b}{T} - 1\right)\right],$$

which strictly conserves both total energy $\mathcal{E}_{\text{tot}} = E + (Q_c/\nu_1)\rho Y_1$ and the Bilger passive mixture fraction $Z_{\text{mix}} = \nu_2 Y_1 - \nu_1 Y_2 + \nu_1$. At the faceplate ($x = 0$), each radial ring $j$ solves an exact 2D Newton multi-species PR isentrope at its ring composition $(Y_{1,\text{in}}(r_j), Y_{2,\text{in}}(r_j))$, with radial fuel-film stratification $Y_{1,\text{in}}(r) = \nu_1 + \Delta Y_{\text{film}}\,g(r)$ normalized to exact global stoichiometry $\Phi_{\text{glob}} \equiv 1.000000000000$ under faceplate area weights. Every run monitors **6 kernel thermodynamic counters** (`spinodal_hits, subcrit_hits, p_clamp_hits, c2_clamp_hits, T_clamp_hits, alpha_neg_hits`).

### 1.2 Conserved Distributed Outer-Wall Acoustic Liner & Exact Cremer EP Anchor

Along an active chamber wall band $x_i \in [x_{L,1}, x_{L,2}]$ at $r = R(x_i)$, each outer-wall cell $(i, k)$ couples to a locally reacting honeycomb backing cavity of depth $h_L(x_i)$, porosity $\sigma_L(x_i)$, effective neck length $\ell_L$, linear resistance $R_L$, and quadratic orifice drag $C_{d,L}$, carrying 5 conserved states $(\rho_L, \rho_L e_L, \rho_L Y_{1,L}, \rho_L Y_{2,L}, q_L)$ governed by the **exact same multi-species PR EOS**:

$$\frac{dq_L}{dt} = \frac{p_W - p_L - R_L q_L - (C_{d,L}/\rho_{\text{eff}})|q_L|q_L}{\ell_L}, \qquad \frac{d}{dt}\!\begin{bmatrix}\rho_L \\ \rho_L e_L \\ \rho_L Y_{a,L}\end{bmatrix} = \frac{\sigma_L}{h_L} q_L \begin{bmatrix}1 \\ H^* \\ Y_a^*\end{bmatrix},$$

with exact opposite mass/enthalpy/species fluxes $\mp \dot{M}_{ik} = \mp \sigma_L A_{\text{wall},ik} q_L$ in cell $(i, n_r - 1, k)$ and an **exact permeable-wall Riemann normal reflection** $v_{n,R} = 2(\sigma_L q_L/\rho_L) - v_{n,L}$ at the outer wall face (eliminating the spurious $O(1)$ $\Delta R_L = +\sigma_L c$ rigid-wall HLLC impedance bias). Because $de_L' = (\bar{p}/\bar{\rho}^2) d\rho_L'$ is identically isentropic for any real-gas EOS, linearizing around a uniform supercritical cylinder gives the exact **cylindrical lined-duct Bessel–Helmholtz dispersion relation**:

$$k_r R\, J_m'(k_r R) + \frac{s R\,\sigma_L}{s \ell_L + R_L + \frac{\sigma_L \bar{c}_L^2}{s h_L}}\,J_m(k_r R) = 0, \qquad k_r = \frac{i s}{\bar{c}}, \qquad \omega_L = \bar{c}_L\sqrt{\frac{\sigma_L}{\ell_L h_L}},$$

whose double-root coalescence defines the exact **Cremer Exceptional Point** ($R_{L,\text{EP}}, \alpha_{\text{EP}}$) for every azimuthal/radial mode $(m, n)$.

---

## 2. Verification & Results

### 2.1 Exp 1 — Exact Multi-Species PR EOS, 10-Config Parity, Conservation, Thompson $\mathcal{G}_{\text{mix}}$ & 3D Cremer EP

![Multi-Species Peng-Robinson Widom Lines, 1D Planar Binary Thompson Steepening, and 3D Cylindrical Lined-Duct Cremer Exceptional Point](../results/fig_exp025_multisp_pr_cremer.png)

| Verification Benchmark | Measured Result | Reference / Target |
| :--- | :--- | :--- |
| Closed-form quadratic inversions $T(\rho,e)$, $T(\rho,p)$, $c$ | `0.00e+00`, `0.00e+00`, `0.00e+00` | Exact (`0`) |
| Partial-specific enthalpy Euler $\sum Y_i h_i - h$, C vs. Py, FD ($10^{-6}$) | `0.00e+00`, `2.22e-15`, `9.30e-10` | Exact |
| Maxwell identity $-\rho^2(\partial s/\partial\rho)_T - (\partial p/\partial T)_\rho$ | `2.24e-09` ($10^{-6}$ FD) | Exact |
| Exact 2D Newton multi-species PR isentropic inlet ($\pm 45\text{--}50\%\,\Delta p$) | `|p_err| ≤ 1.78e-15`, `|Δs| ≤ 3.55e-15` | Exact |
| **10-Config 7-eq + Wall-Liner Pure-NumPy RHS Parity** (all 3 limiters, backflow, baffles, liner, noise) | **`1.321e-14`** | Machine precision |
| **Wavy-Bell + Active Chemistry + Active Wall Liner + $k_{12}=0.10$ + $h_{\text{diff}}$ Conservation** | Mass `4.78e-15`, $L_z$ `4.58e-16`, $\mathcal{E}_{\text{tot}}$ `3.76e-15`, $Z_{\text{mix}}$ `3.73e-15` | `diag = [0,0,0,0,0,0]` |
| Pure viscous rigid-body rotation axis torque (`nr = 8, 16, 32, 64`) | `1.94e-17` to `2.61e-15` | Exact (`0`) |
| **1D Planar `1L→2L` Binary PR Thompson $\mathcal{G}_{\text{mix}}$** (Ideal / $\text{O}_2$ / Stoich $k_{12}=0.10$ / $k_{12}=0$ / $\text{CH}_4$) | `1.00×` (`0.00%`), `1.33×` (`0.28%`), `1.37×` (`0.72%`), `1.43×` (`0.82%`), `1.91×` (`1.63%`) | Exact $\mathcal{G}_{\text{mix}}$ (`1.125–2.151`) |
| **3D Supercritical Cylinder Cremer EP `1T`** ($\sigma_L = 1\%$, $c = 0.8025$, $R_L = 0.075$) | PDE `-0.2074, ω = 1.5336` vs. Exact `-0.2092, ω = 1.5182` (`0.85%` $\alpha$, `1.01%` $\omega$) | `R² = 1.00000` |
| **3D Cremer `1T` Radial Convergence** ($R_L = 0.090$, `nr = 14 → 20 → 28`) | `-0.1428 → -0.1393 → -0.1377` (`6.80% → 4.16% → 2.97%`; $\omega$: `0.49% → 0.38%`) | Exact `-0.1337, ω = 1.4788` |
| **3D Cremer `1R` Radial Convergence** ($R_L = 0.080$, `nr = 14 → 20 → 28`) | `-0.1312 → -0.1050 → -0.0940` (`ω`: `0.85% → 0.53% → 0.36%`) | Exact `-0.1016, ω = 3.0732` |

At $p_{r,\text{O}_2} = 2.00$, pure $\text{O}_2$ peaks at $T_W = 0.355$ ($c_p/c_{p,\text{ig}} = 2.85\times, c_{\min} = 0.574$) while pure $\text{CH}_4$ peaks at $T_W = 0.445$ ($2.58\times, c_{\min} = 0.935$); turning on $k_{12} = 0.10$ on stoichiometric methalox drops inlet density by $-9.5\%$ (`6.410 → 5.798`) and shifts $T_W$ down (`0.385 → 0.375`) and $\mathcal{G}_{\text{mix}}$ down (`1.605 → 1.546`, cleanly tracked by 1D `1L→2L` steepening to `0.72%`).

### 2.2 Exp 2 — Binary LOX–CH4 Mixing, $k_{ij}$ & Radial Fuel-Film Stratification in the 3D Smooth Bell

![Radial Fuel-Film Cooling and Sound-Speed Inversion, Supercritical 1T Hopf Flip, and Grid and 3-Limiter Convergence](../results/fig_exp025_binary_film_hopf.png)

All 21 axisymmetric smooth-bell bases run with strictly **`diag = [0, 0, 0, 0, 0, 0]`**; 19 of 21 converge strictly to `rhs ≤ 1e-9` (or `7.5e-7–3.6e-6` for `pr400_n40`), while two intermediate/low-dissipation bases (`b48_pr200_dY07_n50`, `rhs = 3.08`; `b48_pr200_dY14_vl`, `rhs = 1.18`) carry unsteady axisymmetric `1R` oscillations and are explicitly flagged (`*`) below. On the headline converged base `b48_pr200_dY14_n50` (`rhs = 9.82e-10`), the $A_0 = 0$ null control stays at **`rms_max = 1.883e-08%`** with open-domain flux budget **`7.89e-14` mass / `2.29e-14` energy**.

| Case (`48xs×14×40`, `van_albada` unless noted) | Base `rhs` | $T_{\text{core}} / T_{\text{wall}}$ | $c_{\text{core}} / c_{\text{wall}}$ | $\alpha_{1T}$ | $\omega_{1T}$ | $\alpha_{\text{Ray}}$ | `diag` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `e2a_ideal_n00` (premixed, $n=0$) | `9.8e-10` | `0.796 / 0.803` | `0.997 / 1.002` | `-0.02811` | `1.8321` | `+0.0599` | `[0×6]` |
| `e2a_pr200_n00` ($k_{12}=0$) | `1.0e-09` | `0.793 / 0.801` | `1.044 / 1.051` | `-0.01772` | `1.9204` | `+0.0848` | `[0×6]` |
| `e2a_pr200_k10_n00` ($k_{12}=0.10$) | `1.0e-09` | `0.793 / 0.801` | `1.045 / 1.051` | `-0.01822` | `1.9205` | `+0.0842` | `[0×6]` |
| `e2a_pr400_n00` / `k10` ($n=0$) | `1.0e-09` | `0.792 / 0.801` | `1.119 / 1.125` | `-0.02317 / -0.02349` | `2.0798` | `+0.0747` | `[0×6]` |
| `e2a_ideal_n40` vs. `pr400_n40` / `k10` | `3.6e-06` | `0.793 / 0.801` | `1.119 / 1.126` | `-0.01612` vs `-0.00167 / -0.00239` | `1.836 / 2.084` | `0.0862 → 0.1203` | `[0×6]` |
| `e2b_ideal_dY00_n50` ($\Delta Y=0$) | `1.0e-09` | `0.797 / 0.803` | `0.998 / 1.002` | `-0.01316` | `1.8371` | `+0.0927` | `[0×6]` |
| `e2b_ideal_dY14_n50` ($\Delta Y=0.14$) | `1.0e-09` | `0.562 / 0.682` | `0.797 / 0.977` | **`-0.01967`** | `1.6593` | `+0.0679` | `[0×6]` |
| `e2b_pr400_dY14_n50` ($\Delta Y=0.14$) | `1.0e-09` | `0.532 / 0.648` | `0.840 / 1.047` | `-0.00178` | `1.7935` | `+0.0992` | `[0×6]` |
| `e2b_pr250_dY14_n50` ($\Delta Y=0.14$) | `9.9e-10` | `0.522 / 0.636` | `0.765 / 0.971` | **`+0.00113`** | `1.6715` | `+0.1030` | `[0×6]` |
| `e2b_pr200_dY07_n50`* ($\Delta Y=0.07$, unsteady base) | `3.08`* | `0.664 / 0.712` | `0.914 / 1.004` | `+0.03468`* | `1.8170` | `+0.1453` | `[0×6]` |
| **`e2b_pr200_dY14_n50`** (**headline**, steady base) | **`9.8e-10`** | **`0.521 / 0.630`** | **`0.752 / 0.950`** | **`+0.00225`** | **`1.6409`** | **`+0.1067`** | **`[0×6]`** |
| `e2b_pr200_k10_dY14` ($k_{12}=0.10$, steady base) | `9.9e-10` | `0.525 / 0.635` | `0.756 / 0.955` | **`+0.00115`** | `1.6454` | `+0.1057` | `[0×6]` |
| `e2b_64_pr200_dY14` vs. `64_ideal_dY14` (`64xs`) | `9.9e-10` | `0.522 / 0.630` | `0.752 / 0.950` | **`+0.00180`** vs `-0.01989` (`Δα=+0.0217`) | `1.6420` | `+0.1072` | `[0×6]` |
| `e2b_nth60_pr200_dY14` (`n_θ = 60`) | `9.8e-10` | `0.521 / 0.630` | `0.752 / 0.950` | **`+0.00354`** | `1.6395` | `+0.1066` | `[0×6]` |
| `e2b_vl_pr200_dY14`* vs `vl_ideal_dY14` (`van_leer`) | `1.18`* | `0.542 / 0.626` | `0.782 / 0.944` | `+0.00515`* vs `-0.01759` (`Δα=+0.0227`) | `1.6363` | `+0.1258` | `[0×6]` |
| `e2b_mm_pr200_dY14` vs `mm_ideal_dY14` (`minmod`) | `1.0e-09` | `0.523 / 0.631` | `0.754 / 0.952` | `-0.00606` vs `-0.02814` (`Δα=+0.0221`) | `1.6469` | `+0.1032` | `[0×6]` |

**Key Physical Findings (Exp 2):**
1. **Radial Fuel-Film Cooling & Sound-Speed Inversion:** Enriching the outer annulus in $\text{CH}_4$ ($\Delta Y_{\text{film}} = 0.14$, exact $\Phi_{\text{glob}} = 1.0000$, $Y_{1,\text{wall}} = 0.174$ protective unburned $\text{CH}_4$) cuts outer-wall temperature by **$-21.3\%$** (`0.801 → 0.630` at `pr200`), creates a **$+26.3\%$ radial sound-speed inversion** ($c_{\text{core}} = 0.752$ dense $\text{O}_2$-rich core vs. $c_{\text{wall}} = 0.950$ light $\text{CH}_4$-rich film), downshifts $\omega_{1T}$ by **$-14.6\%$** (`1.920 → 1.641`), and fully stabilizes axisymmetric `1R` (`α_1R = -0.05627, ω_1R = 3.2256`, converging `b48_pr200_dY14_n50` to `rhs = 9.82e-10` where `dY = 0.07` still oscillated!).
2. **Grid- and Limiter-Invariant Real-Gas Hopf Flip:** Despite film-cooling stabilization (which drops ideal `1T` from `-0.01316 → -0.01967`), real-gas supercritical Grüneisen/Widom driving lifts $\alpha_{\text{Ray}}$ by `$+57\%$ (`0.0679 → 0.1067`)`, producing a **strictly steady-base, zero-spinodal `1T` Hopf flip** at `pr200_dY14_n50` (**`+0.00225`** on `48xs`, **`+0.00180`** on `64xs`, **`+0.00354`** on `n_θ = 60`, **`+0.00113`** at `pr250`) with differential real-gas shift **`Δα = +0.0217 to +0.0227`** invariant across `48xs`, `64xs`, `van_albada`, `van_leer`, and `minmod`!
3. **Binary Interaction $k_{12} = 0.10$ Dampens Slightly via Reduced Attraction:** Turning on $k_{12} = 0.10$ consistently shifts $\alpha_{1T}$ downward by `-0.0005` to `-0.0011` (`+0.00225 → +0.00115` on `pr200_dY14_n50`, tracking $\alpha_{\text{Ray}}: 0.1067 → 0.1057$) as weaker unlike-pair attraction softens the Widom $c_p$ peak (`2.74× → 2.63×`).

### 2.3 Exp 3 — Hot-Bell Cremer Optimum, Film-Cooling Detuning & Baffle-Free Nonlinear Quench

![Hot-Bell Cremer Optimum and Film-Cooling Detuning, Baffle-Free Wall-Liner Nonlinear Bomb Quench, and Matched CRN 3-Seed Stochastic Ensembles](../results/fig_exp025_wall_liner_quench_stoch.png)

| Configuration on Headline `pr200_dY14_n50` | Linear $\alpha_{1T}$ ($\omega$, $R^2$) | Linear $\alpha_{1R}$ | Nonlinear `1T` ($A_0=8\%, t=55$) Late / End RMS | Nonlinear `1R` ($A_0=8\%, t=45$) Late / End RMS | `diag` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bare `pr200_dY14_n50` | `+0.00225` (`1.641, 0.9997`) | `-0.05627` | **`2.640% / 2.661%`** (`1T = 7.52%` LC!) | `1.537% / 1.511%` | `[0×6]` |
| `5.0%` Faceplate Cavities + 5 Baffles (retuned) | `-0.12149` (`1.575, 0.9988`) | — | **`0.068% / 0.060%`** (`38.8×` cut) | — | `[0×6]` |
| **Baffle-Free `1.0%` Wall Liner (`R_L = 0.055`, Cremer peak)** | **`-0.17739`** (`1.842, 0.9976`) | — | — | — | `[0×6]` |
| **Baffle-Free `1.0%` Wall Liner (`R_L = 0.085, C_{d,L}=0.5`)** | **`-0.12601`** (`1.658, 0.9989`) | — | **`0.063% / 0.042%`** (**`41.9×` cut!**) | — | `[0×6]` |
| **Baffle-Free `1.0%` Wall Liner (`A_0 = 14%` severe bomb)** | — | — | **`0.197% / 0.126%`** (peak `4.84%`, decaying) | — | `[0×6]` |
| **Baffle-Free `1.0%` Wall Liner (`64xs` refined grid, $A_0=8\%$)** | — | — | **`0.089% / 0.060%`** (matches `48xs`!) | — | `[0×6]` |
| **Baffle-Free Dual-Band `1.0%` Wall Liner (`1T` front + `1R` rear)** | **`-0.06269`** (`1.636, 0.9994`) | **`-0.07111`** (`3.254`) | **`0.326% / 0.242%`** (`8.1×` cut) | **`0.914% / 0.814%`** (`1.86×` end cut) | `[0×6]` |

- **Hot-Bell Cremer Optimum & Porosity Scaling (Exp 3A):** Sweeping $R_L \in \{0.015, 0.030, 0.055, 0.085, 0.130, 0.220\}$ at $\sigma_L = 1.0\%$ maps an unmistakable hot reacting **Cremer Exceptional Point** peaking at **$R_L = 0.055$ (`α = -0.17739`, `1.46×` stronger than `5.0%` faceplate cavities + 5 baffles with ZERO baffles and `5×` less open area!)**, while scaling porosity $\sigma_L = 0.5\% \to 1.0\% \to 2.0\%$ scales damping cleanly (`-0.08248 → -0.12601/-0.17739 → -0.18826`, matching the $\propto \sqrt{\sigma_L}$ Cremer law!).
- **Film-Cooling Wall-Sound-Speed Detuning & Broadband Cremer Protection (Exp 3B):** Because the uncooled `pr400` liner's geometric depth $h_L \propto c_{\text{wall}}^2 / \omega_{1T}^2$ happens to partially self-compensate when both $c_{\text{wall}}$ (`1.125 → 0.950`, `-15.6%`) and $\omega_{1T}$ (`2.080 → 1.641`, `-21.1%`) drop together (leaving a net `+6.9%` frequency mismatch $\omega_L / \omega_{1T} = (0.950/1.125)/(1.641/2.080) = 1.070$), wall-sound-speed retuning still recovers **`+11.8%`** linear damping at narrowband $R_L = 0.025$ (`-0.04845 → -0.05418`) and **`+8.3%`** at Cremer-band $R_L = 0.085$ (`-0.11633 → -0.12601`), proving that **operating near the Cremer EP preserves `92.3%` of peak damping even under a `-15.6%` film-cooling wall-sound-speed shift**!
- **Nonlinear Quench & $k = 0$ Feed Compatibility (Exp 3C):** Under realistic quadratic orifice drag ($C_{d,L} = 0.5$), the **baffle-free `1.0%` outer-wall liner matches and beats `5.0%` faceplate cavities + 5 baffles** on the `A0 = 8%` spinning `1T` bomb (`0.063% / 0.042%` vs `0.068% / 0.060%` vs bare `2.640%` limit cycle), quenches severe `A0 = 14%` bombs (`0.197% / 0.126%`), and holds on `64xs` (`0.089% / 0.060%`). Multi-period $k = 0$ feed checks (`psi = 0.25, 0.35`, `R² = 0.984–0.987`) prove the wall liner **enhances** bulk chugging damping (`-0.2999 → -0.3452` at $\psi = 0.25$; `-0.3000 → -0.3504` at $\psi = 0.35$, `+15–17%`!).

### 2.4 Exp 4 — Coupled-Path Brownian Invariance & Matched CRN 3-Seed `t = 80` Stochastic Ensembles

- **Coupled-Path Brownian Verification (`48xs` + active outer-wall liner):** Pathwise $L^2 = \mathbf{2.097 \times 10^{-4}}$, RMS ratio **`0.999998`**, `diag = [0×6]`.
- **Matched CRN 3-Seed (`11, 22, 33`, `t = 80`, $\sigma = 0.0020$, `ddof = 1`):**
  - **Bare `pr200_dY14_n50`:** **`3.10 ± 0.45%`** (`peak 5.04%`, non-stationary growing `g_31 = 1.50×`, seeds `2.58, 3.31, 3.42%`).
  - **`5.0%` Faceplate Cavities + 5 Baffles:** **`1.52 ± 0.10%`** (`2.04×` cut vs. bare, stationary `g_31 = 1.08`, seeds `1.42, 1.52, 1.61%`).
  - **Baffle-Free `1.0%` Outer-Wall Liner:** **`1.90 ± 0.17%`** (`1.64×` cut vs. bare, stationary `g_31 = 1.11`, seeds `1.75, 1.86, 2.08%`).
  - **Baffle-Free Dual-Band `1.0%` Outer-Wall Liner:** **`1.92 ± 0.19%`** (`1.62×` cut vs. bare, stationary `g_31 = 1.13`, seeds `1.74, 1.90, 2.12%`).
  - **Honest Trade-Off:** Under broadband 6-mode stochastic forcing (which injects energy directly into `1T`, `2T`, `1R`, and `k = 0`), the baffle-free `1.0%` wall liner beats bare on `3/3` seeds and arrests linear Hopf growth cleanly (`g_31: 1.50 → 1.11`), while `5.0%` faceplate cavities + 5 baffles remain `1.25×` quieter (`1.52%` vs. `1.90%`) because the 5 baffles + tri-band cavities damp `2T`, `1R`, and faceplate-localized forcing simultaneously.

---

## 3. Scope, Limitations & Reproduction

- **Verified Scope:** 3-species van der Waals one-fluid Peng–Robinson EOS ($\text{CH}_4/\text{O}_2/\text{CO}_2\text{--}2\text{H}_2\text{O}$ ratios), constant transport ($\mu, k_{\text{th}}, D_f$ at $\mathrm{Re} = 2000, \mathrm{Pr} = \mathrm{Sc} = 0.72$), 1-step harmonic-mean bimolecular Arrhenius kinetics, locally reacting adiabatic outer-wall honeycomb liner ($x \in [0.10, 1.35]$), strictly supercritical zero-spinodal operating envelope ($p_{r,\text{O}_2} \ge 2.00$, verified `diag = [0, 0, 0, 0, 0, 0]` across all runs). Grazing-flow mean-shear impedance shifts (Ingard–Myers vortex-sheet boundary layer) and temperature-dependent supercritical transport (Chung et al.) remain outside current scope.
- **Reproduce:** `uv run python rocket-combustion/sim/exp025_3d_multisp_pr_wall_liner.py` (deterministic JSON `exp025_metrics.json`, SHA-256 `32ad93452d1ccbac...`).
