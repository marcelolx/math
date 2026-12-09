# Entry 025: Binary Multi-Species Supercritical Peng–Robinson (LOX–CH4) Mixing Rules, Radial Fuel-Film Stratification & Conserved Distributed Outer-Wall Acoustic Liners

- **Status:** ✅ Verified & Audited (Peer Review #22 Hardened — [`peer-review-22-rocket-025.md`](../../reviews/peer-review-22-rocket-025.md))
- **Date:** 2026-12-09 *(hardened post Peer Review #22)*
- **Verification Script:** [`exp025_3d_multisp_pr_wall_liner.py`](../sim/exp025_3d_multisp_pr_wall_liner.py) (with [`c_multisp_liner_3d_kernel.c`](../sim/c_multisp_liner_3d_kernel.c), `KERNEL_SHA = 9dcf994d6a77`, `-O3 -Wall -Wextra -Werror`, zero warnings; [`c_multisp_liner_3d_wrapper.py`](../sim/c_multisp_liner_3d_wrapper.py); live `inspect.getsource` `PHYSICS_CACHE_SHA = 998ef3a8c11dfdd2`, bit-exact deterministic [`exp025_metrics.json`](../results/exp025_metrics.json) SHA-256 `41eb8b7ab0eb68d3...`).

---

## 1. Scientific Target & Governing Equations

Entry `023` introduced a single-component Peng–Robinson (PR) cubic EOS into the 3D smooth-bell combustor, leaving two major rocket-propulsion idealizations unresolved: (i) real methalox ($\text{CH}_4/\text{O}_2$) engines inject **chemically distinct supercritical species** with a $2\times$ molar-mass ratio ($M_{\text{O}_2}/M_{\text{CH}_4} = 2.0$), distinct critical points and Widom temperatures, non-zero binary interaction $k_{ij}$, and **radial fuel-film cooling stratification** along the outer chamber wall; and (ii) all prior acoustic dampers (Entries `002`–`024`) sat on the **injector faceplate** ($x = 0$), whereas real high-thrust engines increasingly supplement or replace faceplate baffles with **distributed perforated outer-wall acoustic liners** along $r = R(x)$.

### 1.1 Exact 7-Equation 3D Multi-Species Peng–Robinson System

We solve the 3D cylindrical stretched-grid metric-corrected conservative compressible Navier–Stokes equations for $U = [\rho, \rho u, \rho v, r\rho w, E, \rho Y_1, \rho Y_2]^T$ with $Y_1 = Y_{\text{CH}_4}$ (fuel), $Y_2 = Y_{\text{O}_2}$ (oxidizer), and $Y_3 = 1 - Y_1 - Y_2$ (combustion products surrogate). Anchored to exact stoichiometric methalox ($\text{CH}_4 + 2\text{O}_2 \to \text{CO}_2 + 2\text{H}_2\text{O}$, $M_{\text{ref}} = 80/3\text{ g/mol}$, $\nu_1 = 0.20, \nu_2 = 0.80$, exact mole conservation) and NIST propellant critical ratios ($T_{c,\text{CH}_4}/T_{c,\text{O}_2} = 1.23276$, $p_{c,\text{CH}_4}/p_{c,\text{O}_2} = 0.91196$, $\omega = [0.0114, 0.0222, 0.2240]$):

$$M_m(\mathbf{Y}) = \left(\sum_{i=1}^3 \frac{Y_i}{M_i}\right)^{-1}, \quad X_i = M_m \frac{Y_i}{M_i}, \quad R_m = \frac{R_u}{M_m}, \quad c_{v,m}^\circ = \sum_{i=1}^3 Y_i c_{v,i}^\circ,$$

with $M = [0.60, 1.20, 1.00]$, $c_{v,i}^\circ = 4.0/M_i$ (so $\gamma_{\text{ig}} = 1.25$ for every species and $c_{v,m}^\circ = 4.0$ at stoichiometry), $T_{c,2} = 0.32$, and $p_{c,2} = \bar{p}/p_{r,\text{O}_2}$. **Intentional single-phase product surrogate (`M9`):** real $\text{CO}_2 + 2\text{H}_2\text{O}$ products have much higher critical temperatures ($T_{c,\text{CO}_2}/T_{c,\text{O}_2} \approx 1.97$, $T_{c,\text{H}_2\text{O}}/T_{c,\text{O}_2} \approx 4.2$), which would induce subcritical steam condensation inside the cold film outside single-phase PR; we deliberately adopt a single-phase supercritical product surrogate $T_{c,3} = 0.36$ ($1.125\,T_{c,\text{O}_2}$), $p_{c,3} = 0.95\,p_{c,2}$, which produces the $3.43\times$ product Widom $c_p$ peak in Fig. 1(a) while keeping the entire combustion chamber above the exact Heidemann–Khalil mixture critical locus. Under exact van der Waals one-fluid quadratic mixing rules, $\sqrt{\tilde{a}_i(T)} = \alpha_{0,i} - \alpha_{1,i}\sqrt{T}$ is exactly linear in $s = \sqrt{T}$, making the mixture attraction **exact quadratic in $\sqrt{T}$ for any symmetric $k_{ij}$**:

$$a_m(T, \mathbf{Y}) = A_{0m}(\mathbf{Y}) - 2 A_{1m}(\mathbf{Y})\sqrt{T} + A_{2m}(\mathbf{Y})\,T, \qquad b_m(\mathbf{Y}) = \frac{1}{M_m}\sum_{i=1}^3 X_i \tilde{b}_i,$$

$$p = \frac{\rho R_m T}{1 - b_m \rho} - \frac{a_m(T, \mathbf{Y})\,\rho^2}{1 + 2 b_m \rho - b_m^2 \rho^2}, \qquad e(\rho, T, \mathbf{Y}) = c_{v,m}^\circ T + \bigl(A_{1m}\sqrt{T} - A_{0m}\bigr)\,K_1(\rho, b_m).$$

Because the $A_{2m} T$ term cancels identically in $T a_m'(T) - a_m(T) = A_{1m}\sqrt{T} - A_{0m}$, **both** $e(\rho, T, \mathbf{Y}) \to T$ and $p(\rho, T, \mathbf{Y}) \to T$ invert in **exact closed form** via a single quadratic in $\sqrt{T}$ (zero Newton iterations). Constant-property viscous/Fickian transport ($\mathrm{Re} = 2000$, ideal-gas nominal $\mathrm{Pr} = \mathrm{Sc} = 0.72$; note that near the Widom line where $c_p/c_{p,\text{ig}} \approx 2.6\text{--}3.4$, the effective real-gas Prandtl number rises to $\mathrm{Pr}_{\text{eff}} = \mu c_p / k_{\text{th}} \approx 1.9\text{--}2.5$) carries the **exact real-gas partial-specific enthalpy flux** $\mathbf{q}_{\text{diff}} = \sum_{a=1}^3 h_a \mathbf{J}_a$ derived from the molar Helmholtz free energy, and stoichiometric reaction uses the $C^\infty$ harmonic-mean bimolecular Arrhenius rate:

$$\dot{\omega}_P = A_{\text{rxn}}\,\rho\,\frac{2(Y_1/\nu_1)(Y_2/\nu_2)}{(Y_1/\nu_1) + (Y_2/\nu_2) + 10^{-12}}\left(\frac{p}{\bar{p}}\right)^{n_{\text{rxn}}}\exp\!\left[-\theta_a\left(\frac{T_b}{T} - 1\right)\right],$$

which strictly conserves both total energy $\mathcal{E}_{\text{tot}} = E + (Q_c/\nu_1)\rho Y_1$ and the Bilger passive mixture fraction $Z_{\text{mix}} = \nu_2 Y_1 - \nu_1 Y_2 + \nu_1$. At the faceplate ($x = 0$), each radial ring $j$ solves an exact 2D Newton multi-species PR isentrope at its ring composition $(Y_{1,\text{in}}(r_j), Y_{2,\text{in}}(r_j))$, with radial fuel-film stratification $Y_{1,\text{in}}(r) = \nu_1 + \Delta Y_{\text{film}}\,g(r)$ normalized to exact global stoichiometry $\Phi_{\text{glob}} \equiv 1.000000000000$ under faceplate area weights. Every run monitors **6 kernel thermodynamic counters** (`spinodal_hits, subcrit_hits, p_clamp_hits, c2_clamp_hits, T_clamp_hits, alpha_neg_hits`), with `subcrit_hits` gated against the exact **Heidemann–Khalil (1980) true mixture critical envelope** ($T_{c,\text{env}} = 0.3945$, $p_{c,\text{env}} = 0.4194 < \bar{p} = 0.80$).

### 1.2 Conserved Distributed Outer-Wall Acoustic Liner & Exact Cremer EP Anchor

Along an active chamber wall band $x_i \in [x_{L,1}, x_{L,2}]$ at $r = R(x_i)$, each outer-wall cell $(i, k)$ couples to a locally reacting honeycomb backing cavity of depth $h_L(x_i)$, porosity $\sigma_L(x_i)$, effective neck length $\ell_L$, linear resistance $R_L$, and quadratic orifice drag $C_{d,L} = (1 - \sigma_L^2)/(2 C_D^2)$, carrying 5 conserved states $(\rho_L, \rho_L e_L, \rho_L Y_{1,L}, \rho_L Y_{2,L}, q_L)$ governed by the **exact same multi-species PR EOS**:

$$\frac{dq_L}{dt} = \frac{p_W - p_L - R_L q_L - (C_{d,L}/\rho_{\text{eff}})|q_L|q_L}{\ell_L}, \qquad \frac{d}{dt}\!\begin{bmatrix}\rho_L \\ \rho_L e_L \\ \rho_L Y_{a,L}\end{bmatrix} = \frac{\sigma_L}{h_L} q_L \begin{bmatrix}1 \\ H^* \\ Y_a^*\end{bmatrix},$$

with exact opposite mass/enthalpy/species fluxes $\mp \dot{M}_{ik} = \mp \sigma_L A_{\text{wall},ik} q_L$ in cell $(i, n_r - 1, k)$ and an **exact permeable-wall Riemann normal reflection** $v_{n,R} = 2(\sigma_L q_L/\rho_L) - v_{n,L}$ at the outer wall face (eliminating the spurious $O(1)$ $\Delta R_L = +\sigma_L c$ rigid-wall HLLC impedance bias). Post Peer Review #22 (`m1`), tangential and swirl fluxes `Feg[2], Feg[3]` are zeroed **only on inflow** (`F0 < 0`), so fluid departing into the liner carries its own angular momentum out of the chamber (`m8`: total energy $\mathcal{E}_{\text{tot}}$ is conserved to machine precision as bookkeeping via donor-cell enthalpy $H_W$ out / $h_L$ in; neck dissipation $R_L q_L^2$ is not explicitly deposited as a separate heat source, so liner entropy production is not audited). Linearizing around a uniform supercritical cylinder gives the exact **cylindrical lined-duct Bessel–Helmholtz dispersion relation**:

$$k_r R\, J_m'(k_r R) + \frac{s R\,\sigma_L}{s \ell_L + R_L + \frac{\sigma_L \bar{c}_L^2}{s h_L}}\,J_m(k_r R) = 0, \qquad k_r = \frac{i s}{\bar{c}}, \qquad \omega_L = \bar{c}_L\sqrt{\frac{\sigma_L}{\ell_L h_L}},$$

whose double-root coalescence defines the exact **Cremer Exceptional Point** ($R_{L,\text{EP}}, \alpha_{\text{EP}}$) for every azimuthal/radial mode $(m, n)$.

---

## 2. Verification & Results (Hardened Post Peer Review #22)

### 2.1 Exp 1 — Exact Multi-Species PR EOS, 10-Config Parity, Conservation, Bare Dissipation Floor, Thompson $\mathcal{G}_{\text{mix}}$ & Bare-Subtracted 3D Cremer EP

![Multi-Species Peng-Robinson Widom Lines, 1D Planar Binary Thompson Steepening, and Bare-Subtracted 3D Cylindrical Lined-Duct Cremer Exceptional Point](../results/fig_exp025_multisp_pr_cremer.png)

| Verification Benchmark | Measured Result | Reference / Target |
| :--- | :--- | :--- |
| Closed-form quadratic inversions $T(\rho,e)$, $T(\rho,p)$, $c$ | `0.00e+00`, `0.00e+00`, `0.00e+00` | Exact (`0`) |
| Partial-specific enthalpy Euler $\sum Y_i h_i - h$, C vs. Py, FD ($10^{-6}$) | `0.00e+00`, `2.22e-15`, `9.30e-10` | Exact (50-digit `mpmath` `≤ 8.5e-15`) |
| Exact Heidemann–Khalil mixture critical envelope ($k_{12} = 0 / 0.10$) | $T_{c,\text{env}} = 0.3945$, $p_{c,\text{env}} = 0.4194 / 0.4102$ | Strictly $< \bar{p} = 0.80$ |
| Exact 2D Newton multi-species PR isentropic inlet ($\pm 45\text{--}50\%\,\Delta p$) | `|p_err| ≤ 1.78e-15`, `|Δs| ≤ 3.55e-15` | Exact |
| **10-Config 7-eq + Wall-Liner Pure-NumPy RHS Parity** (all 3 limiters, backflow, baffles, liner, noise) | **`1.321e-14`** | Machine precision |
| **Wavy-Bell + Active Chemistry + Active Wall Liner + $k_{12}=0.10$ + $h_{\text{diff}}$ Conservation (`m1`)** | Mass `4.78e-15`, $\mathcal{E}_{\text{tot}}$ `3.51e-15`, $Z_{\text{mix}}$ `3.23e-15`, departed $L_z$ `+3.076e-3` (balance **`1.21e-15`**) | `diag = [0×6]` |
| Pure viscous rigid-body rotation axis torque (`nr = 8, 16, 32, 64`) | `1.94e-17` to `2.61e-15` | Exact (`0`) |
| **1D Planar `1L→2L` Binary PR Thompson $\mathcal{G}_{\text{mix}}$** (Ideal / $\text{O}_2$ / Stoich $k_{12}=0.10$ / $k_{12}=0$ / $\text{CH}_4$) | `1.00×` (`0.00%`), `1.33×` (`0.28%`), `1.37×` (`0.72%`), `1.43×` (`0.82%`), `1.91×` (`1.63%`) | Exact $\mathcal{G}_{\text{mix}}$ (`1.125–2.151`) |
| **Bare-Subtracted 3D Cremer `1T`** ($R_L = 0.025\text{--}0.160$ at `nr = 14`; $R_L = 0.090$ at `nr = 14/20/28/40`) | `0.15%–3.99%` across `R_L`; `1.72% → 1.10% → 0.84% → 0.71%` (`-0.1360 → -0.1347`) | Exact `-0.1337, ω = 1.4788` |
| **Bare-Subtracted 3D Cremer `1R` (`M2` resolved!)** ($R_L = 0.080/0.115/0.160$ on late window `[10, 24]`, `nr = 20/28/40/80`) | `nr = 40`: **`0.26%` (`R_L=0.080`), `0.33%` (`0.115`), `0.10%` (`0.160`)**; `nr = 28 → 80` (`R_L=0.080`): **`0.82% → 0.96%`** (raw `-0.1016` vs exact `-0.1016`) | Exact `-0.1016, ω = 3.0732` |

**Per-Mode, Per-Grid Bare Inviscid Numerical Damping Floor (`Re = ∞`, no liner, `C1`/`M2`):**

| Radial Grid | `1T` ($\alpha_{\text{bare}}$) | `1R` ($\alpha_{\text{bare}}$) | `2T` ($\alpha_{\text{bare}}$) | `1T1L` ($\alpha_{\text{bare}}$) |
| :---: | :---: | :---: | :---: | :---: |
| `nr = 14` | `-0.00690` | **`-0.04369`** | `-0.03342` | `-0.00467` |
| `nr = 20` | `-0.00420` | `-0.01957` | `-0.02680` | `-0.00339` |
| `nr = 28` | `-0.00295` | `-0.00933` | `-0.02378` | `-0.00281` |
| `nr = 40` | `-0.00230` | `-0.00432` | `-0.02222` | `-0.00251` |

Two major audit discoveries (`M2`) emerge directly from this floor table:
1. **Why the raw `1T` convergence looked slow:** The unsubtracted `nr = 14 → 40` drift (`-0.1429 → -0.1370`) is almost entirely bare inviscid dissipation (`-0.00690 → -0.00230`); once subtracted, the permeable-wall liner matches exact cylindrical Cremer theory to **`0.71%–1.72%`** on every grid (`0.15%–0.23%` below EP).
2. **Resolution of Peer Review #22's `17%` `1R` deficit:** There is no permeable-wall formulation defect. At $R_L = 0.080$, the rigid-wall $J_0$ initial condition excites the second overdamped Bessel–Helmholtz branch ($\alpha = -0.3885, \omega = 3.0509$) with opposite phase, biasing early `[1.5, 11.5]` 1-pair fits down by `17%`. Fitting on `[10, 24]` after the fast branch decays recovers exact bare-subtracted `1R` theory to **`0.10%–0.33%`** at `nr = 40` and **`0.82%`** at `nr = 28` (`0.06%` raw at `nr = 80`).

### 2.2 Exp 2 — Binary LOX–CH4 Mixing, $k_{ij}$, Radial Fuel-Film Stratification & `C1`/`M1`/`m5` Audit

![Radial Fuel-Film Cooling and Sound-Speed Inversion, Supercritical 1T Destabilization, and Limiter/Grid Shift Audit](../results/fig_exp025_binary_film_hopf.png)

Of **29 axisymmetric smooth-bell bases** (`nr = 14, 20, 28`, `48xs` & `64xs`), **24 converge strictly** (20 to `rhs ≤ 1e-9` and 4 to `2.9e-7–3.6e-6`: `b48_ideal_dY14_n50_r28`, `b48_pr200_dY14_n25_r20`, `b48_pr400_n40_va`, `b48_pr400_k10_n40_va`), while **5 carry self-sustained axisymmetric `1R` base oscillations** and are explicitly flagged (`*`): `b48_pr200_dY07_n50` (`rhs = 3.08, osc = 14.66%`), `b48_pr200_dY14_vl` (`1.18, 9.95%`), `b48_pr200_dY14_n50_r20` (`5.48, 26.51%`), `b48_pr200_dY14_n50_r28` (`6.78, 35.86%`), and `b64_pr200_dY14_n50_r20` (`29.0, 28.22%`).

**Thermodynamic diagnostic audit (`m4`):** Strictly `0` spinodal, `0` pressure/sound-speed/temperature clamp, and `0` $\alpha(T)<0$ hits occur across **every run in the entire suite**. Inside the combustion chamber ($x \le 1.50$, $p_{\min} = 0.7163 \gg p_{c,\text{env}} = 0.4194$), `subcrit_hits = 0` strictly; the nonzero global `subcrit_hits` counter on film-cooled runs triggers exclusively in 4 diverging supersonic nozzle-exit cells (`ix = 47, ir = 0..3`, $p = 0.169\text{--}0.178$, $T = 0.378\text{--}0.385 < T_{c,\text{CH}_4} = 0.3945$, which remain above the local $\text{O}_2$-rich core $T_c \approx 0.331$). On `b48_pr200_dY14_n50` (`rhs = 9.82e-10`), the $A_0 = 0$ null control stays at **`rms_max = 1.883e-08%`** with open-domain flux budget **`7.89e-14` mass / `2.29e-14` energy**.

| Case (`48xs×14×40`, `van_albada` unless noted) | Base `rhs` (`osc`) | $T_{\text{core}} / T_{\text{wall}}$ | $c_{\text{core}} / c_{\text{wall}}$ | $\alpha_{1T}$ | $\omega_{1T}$ | $\alpha_{\text{Ray,1T}}$ (`E_pot/E`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `e2a_ideal_n00` (premixed, $n=0$) | `9.8e-10` (`0%`) | `0.796 / 0.803` | `0.997 / 1.002` | `-0.02811` | `1.8321` | `+0.02897` (`0.483`) |
| `e2a_pr200_n00` / `k10` ($n=0$) | `1.0e-09` (`0%`) | `0.793 / 0.801` | `1.045 / 1.051` | `-0.01772 / -0.01822` | `1.9204` | `+0.04286 / +0.04253` |
| `e2a_pr400_n00` / `k10` ($n=0$) | `1.0e-09` (`0%`) | `0.793 / 0.801` | `1.119 / 1.125` | `-0.02317 / -0.02349` | `2.0798` | `+0.03722 / +0.03698` |
| `e2a_ideal_n40` vs. `pr400_n40` / `k10` | `3.6e-06` (`0%`) | `0.793 / 0.801` | `1.119 / 1.126` | `-0.01612` vs `-0.00167 / -0.00239` | `1.836 / 2.084` | `0.04200 → 0.06046` |
| `e2b_ideal_dY00_n50` ($\Delta Y=0$) | `1.0e-09` (`0%`) | `0.797 / 0.803` | `0.998 / 1.002` | `-0.01316` | `1.8371` | `+0.04524` (`0.488`) |
| `e2b_ideal_dY14_n50` ($\Delta Y=0.14$) | `1.0e-09` (`0%`) | `0.562 / 0.682` | `0.797 / 0.977` | **`-0.01967`** | `1.6593` | `+0.03237` (`0.476`) |
| `e2b_pr400_dY14_n50` ($\Delta Y=0.14$) | `1.0e-09` (`0%`) | `0.532 / 0.648` | `0.840 / 1.047` | `-0.00178` | `1.7935` | `+0.04954` (`0.500`) |
| `e2b_pr250_dY14_n50` ($\Delta Y=0.14$) | `9.9e-10` (`0%`) | `0.522 / 0.636` | `0.765 / 0.971` | `+0.00113` | `1.6715` | `+0.05130` (`0.498`) |
| `e2b_pr200_dY07_n50`* ($\Delta Y=0.07$, unsteady) | `3.08`* (`14.7%`) | `0.664 / 0.712` | `0.914 / 1.004` | `+0.03468`* | `1.8170` | `+0.07189` (`0.495`) |
| **`e2b_pr200_dY14_n50`** (`nr=14` testbed; `t=40`) | **`9.8e-10`** (`0%`) | **`0.521 / 0.630`** | **`0.752 / 0.950`** | **`+0.00225`** (`+0.00298` `t=40`) | **`1.6409`** | **`+0.05261`** (`0.493`) |
| `e2b_pr200_dY14_nohd` (`use_hdiff = False`, `m5`) | `9.8e-10` (`0%`) | `0.521 / 0.635` | `0.752 / 0.954` | `+0.00300` (`Δ = -0.00075`) | `1.6404` | `+0.05306` (`0.493`) |
| `e2b_pr200_k10_dY14` ($k_{12}=0.10$) | `9.9e-10` (`0%`) | `0.525 / 0.635` | `0.756 / 0.955` | `+0.00115` | `1.6454` | `+0.05211` (`0.493`) |
| `e2b_64_pr200_dY14` vs. `64_ideal_dY14` (`64xs`) | `9.9e-10` (`0%`) | `0.522 / 0.630` | `0.752 / 0.950` | `+0.00180` vs `-0.01989` (`Δα=+0.0217`) | `1.6420` | `+0.05286` (`0.493`) |
| `e2b_nth60_pr200_dY14` (`n_θ = 60`) | `9.8e-10` (`0%`) | `0.521 / 0.630` | `0.752 / 0.950` | `+0.00354` | `1.6395` | `+0.05253` (`0.493`) |
| `e2b_vl_pr200_dY14`* vs `vl_ideal_dY14` (`van_leer`) | `1.18`* (`10.0%`) | `0.542 / 0.626` | `0.782 / 0.944` | `+0.00515`* vs `-0.01759` (`Δα=+0.0227`) | `1.6363` | `+0.06174` (`0.491`) |
| `e2b_mm_pr200_dY14` vs `mm_ideal_dY14` (`minmod`) | `1.0e-09` (`0%`) | `0.523 / 0.631` | `0.754 / 0.952` | **`-0.00606`** vs `-0.02814` (`Δα=+0.0221`) | `1.6469` | `+0.05100` (`0.494`) |
| **`e2b_r20_pr200_dY14_n25`** vs **`r20_ideal_n25`** (`nr=20`, steady!) | **`3.1e-07`** (`0%`) | `0.522 / 0.630` | `0.752 / 0.950` | **`-0.00667`** vs **`-0.02510`** (`Δα=+0.0184`) | `1.6387` | `+0.04282` vs `+0.02655` |
| `e2b_r20_pr200_dY14_n50`* vs `r20_ideal_n50` (`nr=20`, unsteady!) | `5.48`* (`26.5%`) | `0.532 / 0.636` | `0.763 / 0.957` | `-0.02930`* vs `-0.01871` (`1R` LC base!) | `1.7277` | `+0.10220` (`0.500`) |

**Hardened Physical Findings (Exp 2):**
1. **Critical `C1` Retraction (`nr = 14` Radial Dissipation Artifact):** At `nr = 14`, bare inviscid `1R` numerical dissipation (`-0.04369`) accounts for `71%` of the measured `α_1R = -0.06139` (`1`-pair `-0.04131`), artificially suppressing an axisymmetric `1R` base instability at `n = 0.50`. Refining radially to `nr = 20` (`osc = 26.51%`), `nr = 28` (`35.86%`), or `64×20` (`28.22%`) exposes a self-sustained axisymmetric `1R` limit cycle; therefore we **retract** `"radial fuel film fully stabilizes 1R"` and `"steady-base Hopf flip at n = 0.50"`. At `n = 0.25` on `nr = 20`, the base converges strictly (`rhs = 3.10e-7, osc = 0.00%`, `α_1R = -0.01705`), while Exp 3–4 below explicitly scope `48×14, n = 0.50` as a **controlled `1T`-only testbed** where `nr = 14` radial dissipation suppresses `1R` so the outer-wall liner physics can be isolated.
2. **Radial Fuel-Film Cooling & Sound-Speed Inversion:** Enriching the outer annulus in $\text{CH}_4$ ($\Delta Y_{\text{film}} = 0.14$, exact $\Phi_{\text{glob}} = 1.0000$, $Y_{1,\text{wall}} = 0.174$) cuts outer-wall temperature by **$-21.3\%$** (`0.801 → 0.630`) and creates a **$+26.3\%$ radial sound-speed inversion** ($c_{\text{core}} = 0.752$ vs. $c_{\text{wall}} = 0.950$), downshifting $\omega_{1T}$ by **$-14.6\%$** (`1.920 → 1.641`) identically across `nr = 14` and steady `nr = 20` (`n = 0.25`).
3. **Limiter- and Grid-Invariant Real-Gas Destabilizing *Shift* `Δα` (`M1`, `m2`, `m5`):** Because the *sign* of `α_1T` at `n = 0.50` is limiter-dependent (`minmod` stays stable at `-0.00606`, `van_leer` sits on an unsteady base, and `van_albada` varies `+0.00225` on `[4.5, 15]` to `+0.00298` on `t = 40`), the robust invariant is the **real-gas destabilizing shift `Δα = +0.0217 to +0.0227`** across `48xs`, `64xs`, `van_albada`, `van_leer`, and `minmod` — confirmed at **`Δα = +0.0184`** on the strictly steady `nr = 20, n = 0.25` pair (`-0.02510 → -0.00667`), driven by a **`+61–63%` jump in exact total-energy `1T`-projected Rayleigh driving** ($\alpha_{\text{Ray,1T}}$: `0.03237 → 0.05261` at `n = 0.50`; `0.02655 → 0.04282` at `nr = 20, n = 0.25`, with `E_pot/(E_pot+E_kin) = 0.47–0.51`). Turning off exact partial-specific enthalpy diffusion (`use_hdiff = False`) shifts `α_1T` by `+0.00075` (`+0.00225 → +0.00300`) and raises $T_{\text{wall}}$ `+0.76%` (`0.6298 → 0.6346`). Turning on $k_{12} = 0.10$ shifts $\alpha_{1T}$ downward by `-0.0003` to `-0.0011` across all pairs (`pr400_n00`: `-0.00032`; `pr200_dY14`: `-0.00110`).

### 2.3 Exp 3 — `t = 40` Branch-Resolved Hot-Bell Cremer, Detuning, Common-$C_D$ / `t = 110` Bombs & Monotone $k = 0$ Decay

![Branch-Resolved t=40 Hot-Bell Cremer and 1T1L Residual, Extended t=110 Nonlinear Bombs with Cd_L Sensitivity, and True Fixed-dt CRN n=8 t=140 Stochastic Ensembles](../results/fig_exp025_wall_liner_quench_stoch.png)

**Exp 3A–3B (`t = 40`, bound-rejecting 3-pair Matrix-Pencil with orthonormal axial projections, `C2`/`M5`/`M8`):**

| Configuration on Controlled `48×14` `pr200_dY14_n50` Testbed | `1T` Branch $\alpha$ ($\omega$) | Upper Coupled Branch $\alpha$ ($\omega$) | Residual `1T1L` $\alpha$ ($\omega$) | Window Spread (`[4,20]` / `[12,32]` / `[18,39]`) |
| :--- | :---: | :---: | :---: | :--- |
| Bare `pr200_dY14_n50` (`t = 40`) | **`+0.00298`** (`1.640`) | — | — | `1p/2p` identical (`R² = 0.9999`) |
| `5.0%` Faceplate Cavities + 5 Baffles (`open area = 0.157`) | **`-0.10835`** (`1.660`) | — | **`-0.05075`** (`2.329`) | `1T`: `-0.123 / -0.059 / -0.068` |
| `1.0%` Wall Liner (`open area = 0.079`, `2.0×` less), $R_L = 0.040$ | `-0.12276` (`1.414`) | `-0.11203` (`1.841`) | `-0.01575` (`2.440`) | upper/lower split below EP |
| `1.0%` Wall Liner, $R_L = 0.055$ | `-0.20556` (`1.428`) | `-0.16195` (`1.804`) | `-0.01515` (`2.435`) | `1T1L`: `-0.047` (`[12,32]`) → `-0.027` (`[18,39]`) |
| `1.0%` Wall Liner, $R_L = 0.065$ (near EP) | `-0.30584` (`1.482`) | **`-0.19413`** (`1.752`) | **`-0.01465`** (`2.432`) | upper `-0.198 / -0.221 / -0.156` |
| `1.0%` Wall Liner, $R_L = 0.075$ (just above EP) | **`-0.14432`** (`1.664`) | — | `-0.01395` (`2.428`) | `1T`: `-0.165 / -0.168 / -0.165` (robust!) |
| **`1.0%` Wall Liner, $R_L = 0.085$ (design point)** | **`-0.12068`** (`1.657`) | — | **`-0.02729`** (`2.430`) | `1T`: `-0.120 / -0.131 / -0.131` (robust!) |
| `1.0%` Wall Liner, **core-tuned $c_{\text{core}} = 0.752$ (`M5`)** | **`-0.05247`** (`1.584`) | — | `-0.04166` (`2.434`) | **`-56.5%` `1T` damping collapse!** |
| `1.0%` Wall Liner, $h_L \times 0.85$ / $h_L \times 1.15$ (`M5`) | `-0.11398` / `-0.10214` | — | `-0.03021` / `-0.02434` | Retains `84.6%–94.4%` of $R_L=0.085$ |
| `1.0%` Wall Liner, uncooled $c_{\text{ref}}=1.125$ (`R_L=0.085` / `0.025`) | `-0.11819` / `-0.05971` | — / `-0.07885` | `-0.02971` / `-0.01634` | Coincidental `+7%` $c_{\text{wall}}/\omega_{1T}$ cancellation |
| Porosity Sweep at near-opt $R_L$: `0.5% (0.045)` / `2.0% (0.110)` (`M8`) | `-0.14052` / `-0.20144` | — | `-0.01584` / `-0.03579` | Sub-linear (`1.43×` over `4×` $\sigma_L$, NOT $\propto\sqrt{\sigma_L}$) |
| Dual-Band `1.0%` Wall Liner (`1T` front + `1R` rear) | `-0.06196` (`1.640`) | — (`1R: -0.07314`) | `-0.02157` (`2.411`) | `1T` halves as front band halves |

- **Critical `C2` Correction:** Retracting the short-window `"Cremer peak -0.17739 at R_L=0.055"` and `"1.46× stronger than cavities"`: below $R_L \le 0.065$, the `1T` branch splits into an upper coupled branch ($\omega \approx 1.75\text{--}1.87$) and a strongly damped lower branch ($\omega \approx 1.41\text{--}1.48$); above the EP ($R_L = 0.075\text{--}0.085$), the `1T` branch is window-robust (`-0.1443` / `-0.1207`, comparable to `cav5 + 5 baf` `-0.1084` at **`2.0×` less open area**, NOT `5×`). Crucially, **across every lined configuration, the true least-damped transverse eigenvalue on $t = 40$ is the weakly damped `1T1L` residual mode ($\omega \approx 2.41\text{--}2.45$, $\alpha_{1T1L} = -0.014$ to $-0.027$)** — roughly $2\times$ less damped than `5% cav + 5 baf` (`-0.0508`).
- **Detuning Reality (`M5`):** Tuning a wall liner to the core sound speed $c_{\text{core}} = 0.752$ collapses `1T` damping by **`-56.5%`** (`-0.1207 → -0.0525`). The earlier `"92.3%"` figure compared the uncooled liner (`-0.1182`, which only stayed within `+7%` of $\omega_{1T}$ by coincidental co-variation of $c_{\text{wall}}$ and $\omega_{1T}$) against $R_L = 0.085$, not the EP peak; once properly tuned to $c_{\text{wall}} = 0.950$ at $R_L = 0.085$, `±15%` depth variation retains `84.6%–94.4%` of the $R_L = 0.085$ damping.

**Exp 3C — Extended `t = 110` Nonlinear Bombs, Common-$C_D$ Shootout & Monotone $k = 0$ Decay (`M3`, `M4`, `M7`):**

| Nonlinear Case (`A_0 = 8%` `spin_1T` unless noted) | `[50, 55]` RMS (`1T`) | `[105, 110]` RMS (`1T`) | Log-RMS Slope `[10, 55]` (`R²`) | Behaviour |
| :--- | :---: | :---: | :---: | :--- |
| Bare `pr200_dY14_n50` (`t = 110`) | `2.661%` (`7.60%`) | **`3.491%`** (`9.97%`) | `+0.0042` (`0.16`) | **Unsaturated growth through `t = 110`** (no LC!) |
| `5% Cav + 5 Baf` (orig. `rnl = 0.5`, `t = 110`) | `0.0598%` (`0.038%`) | `0.0475%` (`0.0020%`) | `-0.0772` (`0.956`) | `1T` quenched; `0.048%` static baffle offset (`k0=0.035%`) |
| **`5% Cav + 5 Baf` (common $C_D = 0.707$, `t = 55`)** | **`0.0631%`** (`0.056%`) | — | **`-0.0743`** (`0.968`) | Matched sharp-edged reference |
| `1% Wall Liner` ($C_{d,L} = 0.50$, ideal $C_D = 1.00$, `t = 110`) | `0.0409%` (`0.052%`) | **`0.0074%`** (`0.0030%`) | `-0.0839` (`0.979`) | Ideal-orifice lower bound; monotone quench |
| **`1% Wall Liner` ($C_{d,L} = 1.00$, sharp $C_D = 0.707$, `t = 110`)** | **`0.0624%`** (`0.143%`) | **`0.0073%`** (`0.0030%`) | **`-0.0750`** (`0.967`) | **Ties matched `cav5 + 5 baf` at `[50, 55]`; same `0.007%` tail!** |
| `1% Wall Liner` ($C_{d,L} = 1.39$, sharp $C_D = 0.60$, `t = 55`) | `0.0936%` (`0.244%`) | — | `-0.0660` (`0.955`) | `1.48×` slower at `[50, 55]`, monotonically quenching |
| `1% Wall Liner` ($C_{d,L} = 2.00$, $C_D = 0.50$, `t = 55`) | `0.1576%` (`0.437%`) | — | `-0.0546` (`0.939`) | `2.50×` slower at `[50, 55]`, monotonically quenching |
| `1% Wall Liner` (`64xs` refined / $A_0 = 14\%$ severe, $C_{d,L}=0.50$) | `0.0442%` / `0.1245%` | — | — | Quenches cleanly on `64xs` and at $A_0 = 14\%$ |
| Dual-Band `1%` Liner (`1T` `t=55` / `1R` `t=45` vs bare `1R`) | `0.244%` / `0.806%` (vs `1.511%`) | — | — | Weaker `1T` quench; `1.87×` `1R` reduction at `t=45` |
| Unsteady `nr = 20` `n = 0.50` + Dual-Band Liner (`t = 60`, `C1`) | `8.411%` | `8.096%` (`t=60`, `1R=13.6%`) | `-0.0027` (`0.004`) | **Does NOT quench `nr=20` axisymmetric `1R` LC** (`26.5%→8.1%`) |

- **Retraction of `k = 0` "Chugging Enhancement" (`M7`):** Direct inspection of $k_0(t)$ reveals a **non-oscillatory staircase decay** that hits the `~10⁻⁷` noise floor by $t = 20$. Log-envelope decay on $[0, 15]$ is slightly *slower* with the compliant liner than bare (`-0.295` vs `-0.326` at $\psi = 0.25$, `-0.226` vs `-0.274` at $\psi = 0.35$); the prior `"+15–17% chugging enhancement"` claim is retracted as a damped-sinusoid fit artifact.

### 2.4 Exp 4 — Coupled-Path Brownian Invariance & True Fixed-`dt` CRN `n = 8, t = 140` Stochastic Ensembles (`M6`, `m9`)

- **Coupled-Path Brownian Verification (`48xs` + active outer-wall liner):** Pathwise $L^2 = \mathbf{2.098 \times 10^{-4}}$, RMS ratio **`0.999997`**, in-block CFL guard hits `(0, 0)`.
- **True Matched Fixed-`dt` CRN (`fixed_dt = 0.25 / 320 = 0.00078125`, exact `179,249` steps across all 27 runs, `total_cfl_guard_hits = 0`, `t = 140`, $\sigma = 0.0020$, $\Gamma_w = 100\,\sigma/\bar{c}_{\text{ch}} = 0.2239\%$):**

| Configuration (`t ∈ [80, 140]`, `ddof = 1`) | Late RMS Mean ± SD (`RMS / Γ_w`) | Modal Late Mean (`1T` / `1R`) | Growing Seeds (`p < 0.05`, $g_{\text{last/first}}$) | Paired Test vs. Bare (`n = 8`) |
| :--- | :---: | :---: | :---: | :--- |
| **Bare `pr200_dY14_n50`** (`n = 8`) | **`3.772 ± 0.315%`** (`16.84×`) | `6.22% / 2.25%` | **8 / 8** (`1.97×`, non-stationary!) | Reference |
| **`5.0%` Faceplate Cavities + 5 Baffles** (`n = 8`) | **`1.396 ± 0.090%`** (`6.23×`) | `1.63% / 1.01%` | 3 / 8 (`1.09×`) | **Wins 8/8 (`2.70×` cut)**, $t$-$p = 4.18\times 10^{-8}$, Wilcoxon $p = 0.0078$ |
| **Baffle-Free `1.0%` Wall Liner** (`n = 8`) | **`1.811 ± 0.165%`** (`8.09×`) | `1.62% / 1.54%` | **5 / 8** (`1.14×`, residual `1R` drift) | **Wins 8/8 (`2.08×` cut)**, $t$-$p = 6.39\times 10^{-8}$, Wilcoxon $p = 0.0078$ |
| **Baffle-Free Dual-Band `1.0%` Liner** (`n = 3`) | **`1.877 ± 0.136%`** (`8.38×`) | `1.93% / 1.51%` | 2 / 3 (`1.13×`) | **No stochastic `1R` benefit** (`1.51%` vs `1.54%`) |

- **Honest Statistical Ranking (`M6`):** With true fixed-`dt` CRN and `n = 8` seeds to `t = 140`, the ranking **`5% Cav + 5 Baf < 1% Wall Liner < Bare`** is statistically decisive (`cav5` beats `liner1` on **8/8 seeds**, `1.30×` quieter, paired $t$-test $p = 1.51 \times 10^{-4}$, exact Wilcoxon $p = 0.0078$). The `1%` wall liner genuinely arrests `1T` growth (`6.22% → 1.62%`, identical to `cav5`'s `1.63%`) and cuts late RMS `2.08×` (`8/8` wins), **but** fails to achieve strict stationarity on 5/8 seeds because residual `1R` (`1.54%`, vs `1.01%` with baffles + faceplate cavities) continues to drift — and splitting the `1%` liner into a dual-band `1T + 1R` layout provides **no stochastic `1R` benefit** (`1.51%` vs `1.54%`).

---

## 3. Scope, Limitations & Reproduction

- **Verified Scope:** 3-species van der Waals one-fluid Peng–Robinson EOS ($\text{CH}_4/\text{O}_2$ NIST critical ratios + intentional single-phase supercritical product surrogate $T_{c,3} = 0.36, p_{c,3} = 0.95\,p_{c,2}$), constant transport ($\mathrm{Re} = 2000$, ideal-gas nominal $\mathrm{Pr} = \mathrm{Sc} = 0.72$, effective near-Widom $\mathrm{Pr}_{\text{eff}} \approx 1.9\text{--}2.5$), 1-step harmonic-mean bimolecular Arrhenius kinetics, locally reacting adiabatic outer-wall honeycomb liner ($x \in [0.10, 1.35]$, bookkeeping energy conservation without explicit $R_L q_L^2$ heating), strictly zero-spinodal/zero-clamp operation throughout ($0$ chamber subcritical hits under the exact Heidemann–Khalil locus; 4 diverging supersonic nozzle-exit cells below global $T_{c,\text{CH}_4}$). Exp 3–4 operate on a controlled `48×14, n = 0.50` `1T`-only testbed where `nr = 14` numerical dissipation suppresses the axisymmetric `1R` base oscillation that emerges at `nr = 20/28`. Grazing-flow Ingard–Myers mean-shear impedance shifts and temperature-dependent supercritical transport (Chung et al.) remain outside current scope.
- **Reproduce:** `uv run python -B rocket-combustion/sim/exp025_3d_multisp_pr_wall_liner.py` (bit-exact deterministic JSON `exp025_metrics.json`, SHA-256 `41eb8b7ab0eb68d334fc736ca98e135490dc14c79b8318148f01f81398d631f3`).
