# Entry 023 — Real-Gas Supercritical Peng–Robinson EOS & Transcritical Widom-Line Thermoacoustics in the 3D Smooth-Bell Combustor

- **Date:** 2026-12-06
- **Track:** Rocket Combustion Instability
- **Status:** 🟡 Verified (Pending Independent Audit)
- **Verification Script:** [`exp023_3d_realgas_supercritical.py`](../sim/exp023_3d_realgas_supercritical.py) (`SCRIPT_SHA = d4a8a7cafecc`) · [`c_realgas_3d_kernel.c`](../sim/c_realgas_3d_kernel.c) (`KERNEL_SHA = 7afd279ac8fe`) · [`c_realgas_3d_wrapper.py`](../sim/c_realgas_3d_wrapper.py)
- **Metrics & Figures:** [`exp023_metrics.json`](../results/exp023_metrics.json) (deterministic, zero `wall_s`, `allow_nan=False`, bit-exact cached rerun SHA-256 `b8345c27a42397763e3c9f3a9e0751e42e43b9b502855693e3104c7428bfff92`) · [`fig_exp023_pr_widom_dispersion.png`](../results/fig_exp023_pr_widom_dispersion.png) · [`fig_exp023_bell_shifts_hopf.png`](../results/fig_exp023_bell_shifts_hopf.png) · [`fig_exp023_retuning_nonlinear_stochastic.png`](../results/fig_exp023_retuning_nonlinear_stochastic.png)

---

## 1. Research Question & Model Scope

Every prior 3D entry in this track (`014`–`022`) assumed a calorically perfect ideal-gas equation of state ($p = \rho R T$, constant $c_p, \gamma$, Grüneisen coefficient $\Gamma = \gamma - 1$, Thompson fundamental derivative $\mathcal{G} = \frac{\gamma + 1}{2}$). Modern high-pressure liquid rocket engines (LOX/CH4 and LOX/H2 at $p_{\text{ch}} = 100\text{--}300\;\text{bar}$, $p_r = p/p_c \in [1.25, 6.0]$) inject cryogenic propellant **above the critical pressure** ($p > p_c, T_{\text{in}} < T_c$), where surface tension vanishes and the fluid transitions continuously from a dense liquid-like supercritical state ($Z \approx 0.20$, $\rho_{\text{in}}/\rho_b \approx 12$) across the **pseudocritical Widom line** ($T_{\text{pb}}(p_r)$) to a hot supercritical burned gas.

This entry builds a zero-allocation **6-equation 3D cylindrical stretched-grid metric-corrected conservative compressible Navier–Stokes + exact Peng–Robinson (1976) cubic EOS + 1-step Arrhenius reacting C99 solver** to answer five quantitative questions:

1. **Thermodynamic & Acoustic Verification:** Does the 3D C99 Peng–Robinson solver conserve mass, axial angular momentum, and total chemical+thermal energy $\mathcal{E}_{\text{total}} = E + Q_c \rho Y_f$ to machine precision on curved periodic wavy bells and open reacting bells, match an independent pure-NumPy 6-equation 3D RHS to $10^{-15}$, reproduce exact 3D real-gas Bessel dispersion (`1T` $s_{11} = 1.8412$ and `1R` $s_{02} = 3.8317$) inside the transcritical sound-speed well, and verify Thompson fundamental-derivative ($\mathcal{G}_{\text{PR}}$) acoustic steepening?
2. **Matched-$T_b$ vs. Fixed-$Q_c$ Frequency-Shift Decomposition:** How do high-pressure covolume stiffening ($p_r = 4.00$) and near-critical pseudoboiling departure enthalpy ($p_r = 1.25$) shift cold and hot reacting 3D smooth-bell eigenfrequencies ($\omega_{1T}, \omega_{1R}$) and bare linear stability across grids (`48xs`, `64xs`, $n_\theta = 40/60$) and TVD limiters (`van_leer`, `van_albada`, `minmod`)?
3. **Real-Gas Grüneisen–Rayleigh Hopf Collapse:** Because pressure-volume expansion per unit heat release scales with the real-gas thermodynamic Grüneisen parameter $\Gamma = \frac{1}{\rho}\left(\frac{\partial p}{\partial e}\right)_\rho$, does crossing from ideal gas into transcritical ($p_r = 1.25$) and supercritical ($p_r = 2.50, 4.00$) regimes destabilize an otherwise linearly stable ideal-gas combustor as reaction pressure exponent $n_{\text{rxn}}$ increases ($0.0 \to 0.25 \to 0.50$)?
4. **Cavity Detuning Penalty, Nonlinear Quench & Transcritical `1R` Blowout:** How severely does ideal-gas cavity tuning ($\omega_H = 1.825$) degrade under supercritical covolume upshift ($p_r = 4.00$, $\omega_{1T} = 1.985$) or fixed-$Q_c$ Widom softening ($p_r = 1.25$, $\omega_{1T} = 1.430$), and can a `5.0%` (`3.5% 1T + 1.5% 1R`) faceplate cavity + 5-baffle package quench nonlinear real-gas bombs across both $p_r = 4.00$ and $p_r = 1.25$?
5. **Continuous Supercritical $k = 0$ Chugging & Broadband Stochastic Floor:** Without discrete two-phase droplet preheating lag (Entry `022`), is the Crocco–Cheng $k = 0$ bulk mode linearly stable across $p_r \in \{\text{ideal}, 1.25, 4.00\}$, and how does real-gas Grüneisen amplification scale the stationary 3-seed stochastic floor at $\sigma = 0.0040$?

### Governing Equations & Explicit Scope Limitations

We integrate the 6-equation 3D cylindrical stretched-grid conservative compressible Navier–Stokes system for $\mathbf{U} = (\rho, \rho u, \rho v, \rho r w, E, \rho Y_f)^T$ on the smooth transonic bell ($L_a = 1.5$, $\bar{M}_c = 0.12$, $\mathrm{Re} = 2000$, $\mathrm{Pr} = \mathrm{Sc} = 0.72$, adiabatic no-slip outer wall and partial-span baffles, exact axis-preserving $\tau_{r\theta} = \mu r\,\partial_r(w/r)$) coupled to the exact single-component Peng–Robinson (1976) cubic EOS:

$$p(\rho, T) = \frac{\rho R T}{1 - b\rho} - \frac{a(T)\,\rho^2}{1 + 2b\rho - b^2\rho^2}, \qquad a(T) = a_c\left[1 + \kappa\left(1 - \sqrt{T/T_c}\right)\right]^2,$$

with $T_c = 0.36$, $\omega_{\text{ac}} = 0.02$ ($\kappa = 0.37464 + 1.54226\,\omega_{\text{ac}} - 0.26992\,\omega_{\text{ac}}^2$), $T_{\text{in}} = 1/3 < T_c$, burned target $T_b = 0.80$, $R = 1.0$, $\gamma_{\text{ig}} = 1.25$, $c_{v,\text{ig}} = 4.0$, $c_{p,\text{ig}} = 5.0$, and reduced pressure $p_r = \bar{p}/p_c \in \{1.25, 1.50, 2.50, 4.00\}$ (with ideal gas recovered identically at $a_c = b = 0$). Internal energy includes the exact PR departure energy:

$$e(\rho, T) = c_{v,\text{ig}} T + \frac{T\,a'(T) - a(T)}{2\sqrt{2}\,b}\ln\left(\frac{1 + (1 + \sqrt{2})b\rho}{1 + (1 - \sqrt{2})b\rho}\right).$$

- **Exact thermodynamic inversions:** At every cell center, $e(\rho, T) = e_{\text{int}}$ is strictly convex ($\partial e/\partial T = c_v(\rho, T) > 0$) and solved to $10^{-15}$ by safeguarded global Newton iteration; at every MUSCL-reconstructed HLLC face, $p(\rho, T)$ is quadratic in $\sqrt{T}$ and inverted in **exact closed form** (zero face Newton loops!). Isentropic PR inflow matches exact $(p, s_{\text{in}})$ to $10^{-15}$.
- **Combustion & reaction closure:** 1-step premixed finite-rate Arrhenius reaction $\dot{\omega} = A_{\text{rxn}} \rho Y_f (p/\bar{p})^{n_{\text{rxn}}} \exp[-\theta_a(T_b/T - 1)]$ with $A_{\text{rxn}} = 0.8$, $\theta_a = 1.0$, and $n_{\text{rxn}} \in \{0.0, 0.25, 0.50\}$. To separate thermodynamic stiffness/Widom effects from flame-temperature drop, we pair **matched-$T_b$** ($Q_c = h_{\text{PR}}(\bar{p}, T_b) - h_{\text{PR}}(\bar{p}, T_{\text{in}})$, compensating for pseudoboiling departure enthalpy) against **fixed-$Q_c$** ($Q_c = c_{p,\text{ig}}(T_b - T_{\text{in}}) = 7/3$).
- **Intentional reductions (scope):** Single-component Peng–Robinson fluid (no binary LOX/CH4 mixing rules or supercritical phase separation), constant transport coefficients ($\mu = 1/\mathrm{Re}, k_{\text{th}} = c_{p,\text{ig}}\mu/\mathrm{Pr}, D_f = \mu/\mathrm{Sc}$ rather than Chung dense-fluid viscosity/conductivity), and 1-step global premixed Arrhenius kinetics.

---

## 2. Experiment 1 — Exact PR Thermodynamics, Full 6-Eq NumPy Parity, Conservation & 3D Widom Dispersion

All Exp 1 verification checks ran cleanly with zero `-Wall -Wextra -Werror` warnings (`KERNEL_SHA = 7afd279ac8fe`):

### 2.1 Thermodynamic Identities & Transcritical Widom-Line Regimes ($\bar{p} = 0.80, T_{\text{in}} = 1/3, T_b = 0.80$)

| Regime | $p_r$ | $\rho_{\text{in}}/\rho_b$ | $Z_{\text{in}}$ | $c_p^{\max}/c_{p,\text{ig}}$ ($T_{\text{pb}}$) | $c_{\min}$ ($c_{\min}/c_{\text{ig}}$) | $c_b$ | $Q_c / Q_{c,\text{ig}}$ | $\Gamma_{\text{in}}/\Gamma_{\text{ig}}$ | $\Gamma_b/\Gamma_{\text{ig}}$ | $\mathcal{G}_{\text{in}}$ / $\mathcal{G}_{\text{hot}}$ | `T(e)` / `T(p)` / Maxwell / $\Gamma$ err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ideal` | — | `2.40` | `1.000` | `1.00×` (—) | `0.645` (`1.000`) | `1.000` | `1.000` | `1.00` | `1.00` | `1.125` / `1.125` | `0.0` / `1.2e-16` / `0.0` / `3.2e-11` |
| `pr125` | `1.25` | **`12.01`** | **`0.195`** | **`7.08×`** (`0.3735`) | **`0.536`** (**`0.775`**) | `1.004` | **`1.560`** | `2.51` | `1.09` | **`3.632`** / `1.172` | `3.3e-16` / `7.6e-16` / `2.6e-10` / `2.7e-10` |
| `pr150` | `1.50` | `10.26` | `0.228` | `4.27×` (`0.3838`) | `0.586` (`0.825`) | `1.007` | `1.556` | `2.57` | `1.10` | `3.681` / `1.185` | `5.0e-16` / `8.3e-16` / `3.1e-10` / `4.3e-10` |
| `pr250` | `2.50` | `6.59` | `0.352` | `2.36×` (`0.4110`) | `0.750` (`0.960`) | `1.026` | `1.534` | `2.79` | `1.17` | `3.857` / `1.246` | `3.3e-16` / `7.0e-16` / `2.8e-10` / `2.7e-10` |
| `pr400` | `4.00` | `4.44` | `0.527` | `1.85×` (`0.4279`) | `0.992` (`1.069`) | **`1.070`** | `1.496` | **`3.04`** | **`1.27`** | **`4.086`** / **`1.353`** | `4.8e-16` / `7.0e-16` / `2.9e-10` / `3.0e-10` |

### 2.2 Machine-Precision Parity, Conservation & Rigid-Body Axis Check

- **Independent Pure-NumPy Full 6-Eq 3D RHS Parity (6 configs: `periodic_bump`/`closed` × `ideal`/`1.25`/`4.00` × `van_leer`/`van_albada`/`minmod`, viscosity + Arrhenius ON):** max relative error **`1.74e-15` to `3.73e-15`**.
- **Curved Periodic Wavy-Bell Reacting NS Conservation ($p_r = 1.25$, 300 RK2 steps):** mass **`3.46e-15`**, axial angular momentum $L_z$ **`2.78e-16`**, total energy $\mathcal{E}_{\text{total}} = E + Q_c \rho Y_f$ **`2.45e-15`**.
- **Open-Domain Reacting 3D Smooth-Bell Flux Budget (`48xs van_albada`, $t = 16$):** `ideal`: mass `4.62e-15`, $\mathcal{E}_{\text{total}}$ `7.00e-17`; `pr125`: mass `4.11e-15`, $\mathcal{E}_{\text{total}}$ **`9.51e-18`**. Unforced $A_0 = 0$ `pr125` equilibrium drift over $t = 16$: **`2.42e-9%`** max (`1.19e-9%` end).
- **Pure Viscous Rigid-Body Rotation Axis Torque ($p_r = 1.25$, $n_r = 8, 14, 28, 64$):** `1.81e-17`, `7.22e-17`, `2.22e-16`, `1.96e-15`.

### 2.3 Exact 3D Closed-Cylinder Real-Gas Bessel Dispersion & Thompson Steepening

| Closed-Cylinder Case ($p_r, T_0$) | $c_{\text{exact}}$ | $\omega_{1T}$ exact / PDE (`norm%`) | $\omega_{1R}$ exact / PDE (`norm%`) | $R^2_{1T}$ / $R^2_{1R}$ |
| :--- | :---: | :---: | :---: | :---: |
| `ideal_hot` (`—`, `0.800`) | `1.0000` | `1.8412` / `1.8424` (`0.0000%`) | `3.8317` / `3.8388` (`1.2e-14%`) | `1.000000` / `1.000000` |
| `pr125_cold` (`1.25`, `0.340`) | `0.9575` | `1.7629` / `1.7641` (`3.0e-6%`) | `3.6688` / `3.6756` (`5.5e-6%`) | `1.000000` / `1.000000` |
| `pr125_widom` (`1.25`, `0.382`) | **`0.5360`** | **`0.9869` / `0.9875`** (`1.8e-5%`) | **`2.0538` / `2.0576`** (`7.7e-6%`) | `1.000000` / `1.000000` |
| `pr400_hot` (`4.00`, `0.800`) | **`1.0703`** | **`1.9707` / `1.9720`** (`9.2e-7%`) | **`4.1012` / `4.1088`** (`3.1e-6%`) | `1.000000` / `1.000000` |

- **Radial refinement (`nr = 14 → 20 → 28`) on `pr125_widom`:** raw `1R` dispersion error drops quadratically by exact `2×` per step (`0.372% → 0.185% → 0.092%`), while clean-normalized `1T` and `1R` errors stay `≤ 3.6e-5%` throughout.
- **Thompson fundamental derivative $\mathcal{G}_{\text{PR}}$ steepening ($M_a = \Delta p/(\rho c^2) = 0.003$, 3 acoustic periods):** relative to `ideal_hot` (`1.00× / 1.00×`), `pr400_hot` gives exact $\mathcal{G}/\mathcal{G}_{\text{ig}} = 1.20\times$ vs. 3D PDE `2T` steepening `1.28×`, and dense liquid-like `pr125_cold` gives $\mathcal{G}/\mathcal{G}_{\text{ig}} = 3.10\times$ vs. 3D PDE `2T` `3.94×` (amplified above linear $\mathcal{G}$ scaling because matching $M_a = 0.003$ at high $\rho c^2$ requires finite pressure amplitude $A_0 = 4.03\%$).

![Peng-Robinson Widom-Line Thermodynamics, 3D Bessel Dispersion and Thompson Steepening](../results/fig_exp023_pr_widom_dispersion.png)

---

## 3. Experiment 2 — 3D Smooth-Bell Eigenfrequency Shifts, Grid/Limiter Convergence & Real-Gas Hopf Collapse

### 3.1 Cold Non-Reacting `48xs` Bell ($T_{\text{in}} = 0.80, A_{\text{rxn}} = 0$, Zero Flame Confound)

All four cold bases converged to `rhs_max ≤ 1.00e-10`. Pure real-gas covolume stiffening upshifts both transverse eigenfrequencies monotonically with pressure while leaving cold nozzle damping virtually invariant:

| Regime | `rhs_max` | $\bar{c}_{\text{ch}}$ | $\alpha_{1T}$ | $\omega_{1T}$ ($\Delta\%$) | $\alpha_{1R}$ | $\omega_{1R}$ ($\Delta\%$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cold48_ideal` | `1.00e-10` | `1.0068` | `-0.0571` | `1.8875` (`+0.00%`) | `-0.0987` | `3.8876` (`+0.00%`) |
| `cold48_pr125` | `1.00e-10` | `1.0105` | `-0.0568` | `1.8948` (`+0.39%`) | `-0.0987` | `3.9026` (`+0.39%`) |
| `cold48_pr250` | `1.00e-10` | `1.0316` | `-0.0569` | `1.9345` (`+2.49%`) | `-0.1001` | `3.9850` (`+2.51%`) |
| `cold48_pr400` | `9.99e-11` | `1.0740` | `-0.0584` | **`2.0141` (`+6.71%`)** | `-0.1030` | **`4.1499` (`+6.75%`)** |

### 3.2 Hot Reacting Bare Smooth Bell ($n_{\text{rxn}} = 0.0$): Matched-$T_b$ vs. Fixed-$Q_c$, Grids & Limiters

All `n_rxn = 0` bases converged cleanly (`rhs_max = 9.7e-11 – 1.1e-7`, flame thickness $n_{90} = 14\text{--}19$ axial cells). Two distinct, opposite-sign real-gas frequency shifts emerge cleanly:

| Configuration | `rhs_max` | $T_{\text{end}}$ | $c_{\min}$ | $c_p^{\max}/c_{p,\text{ig}}$ | $\text{RG-Rayleigh}$ | $\alpha_{1T}$ | $\omega_{1T}$ ($\Delta\%$ vs. ideal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `48_ideal_va` | `9.89e-11` | `0.8003` | `0.681` | `1.00×` | `0.637` | `-0.0248` | `1.8243` (`+0.0%`) |
| `48_pr125_va` (matT) | `1.00e-10` | `0.7966` | `0.563` | `5.15×` | **`1.141`** | **`-0.0130`** | `1.8209` (`-0.2%`) |
| `48_pr150_va` (matT) | `9.99e-11` | `0.7967` | `0.600` | `3.48×` | `1.117` | `-0.0140` | `1.8327` (`+0.5%`) |
| `48_pr250_va` (matT) | `9.84e-11` | `0.7967` | `0.748` | `2.25×` | `1.050` | `-0.0164` | `1.8854` (`+3.3%`) |
| `48_pr400_va` (matT) | `9.91e-11` | `0.7961` | `0.908` | `1.83×` | `0.991` | `-0.0193` | **`1.9846` (`+8.8%`)** |
| `48_pr125_fixQ_va` | `1.06e-07` | **`0.5501`** | **`0.501`** | **`23.50×`** | `0.755` | **`-0.0079`** | **`1.4299` (`-21.6%`)** |
| `48_pr400_fixQ_va` | `9.98e-11` | `0.5935` | `0.823` | `2.01×` | `0.642` | `-0.0184` | **`1.6529` (`-9.4%`)** |

- **Rock-solid grid, azimuthal, and limiter convergence (`48 VL / 48 vA / 64 vA / 48 n_θ=60` [diffusive `48 minmod`]):**
  - `ideal`: **`-0.0233 / -0.0248 / -0.0240 / -0.0235`** (`-0.0330`)
  - `pr125`: **`-0.0118 / -0.0130 / -0.0129 / -0.0116`** (`-0.0209`) — agrees within **`0.0014`** across axial grids, azimuthal refinement, and smooth limiters!
  - `pr400`: **`-0.0175 / -0.0193 / -0.0186 / -0.0178`** (`-0.0281`) — agrees within **`0.0018`**!
- **Physical mechanism:** Even at zero explicit pressure coupling ($n_{\text{rxn}} = 0$), transcritical `pr125` cuts bare `1T` damping nearly in half (`-0.0248 → -0.0130`, `Δα = +0.0119`) because the `12×` dense injector core + `1.79×` elevated Grüneisen–Rayleigh factor (`0.637 → 1.141`) amplifies density- and temperature-driven heat release inside the acoustic wave. Under fixed fuel energy (`fixQ`), pseudoboiling departure enthalpy drops burned temperature from `0.800` to `0.550`, plunging the chamber into the Widom sound-speed well (`c_min = 0.501`, `cp_pk = 23.5×`), slashing $\omega_{1T}$ by **`-21.6%`** (`1.824 → 1.430`), and destabilizing `1T` further (`-0.0079`).

### 3.3 Real-Gas Grüneisen–Rayleigh Hopf Collapse ($n_{\text{rxn}} = 0.0 \to 0.25 \to 0.50$)

| Regime | $n_{\text{rxn}} = 0.00$ ($\alpha_{1T}$ / `rg_ray`) | $n_{\text{rxn}} = 0.25$ ($\alpha_{1T}$ / `rg_ray`) | $n_{\text{rxn}} = 0.50$ ($\alpha_{1T}$ / `rg_ray` / `base_rhs`) | Stability Verdict |
| :--- | :---: | :---: | :---: | :--- |
| `ideal` | `-0.0248` / `0.637` | `-0.0166` / `0.783` | **`-0.0085`** / `0.929` / `4.26e-8` | **Strictly linearly stable** across all $n_{\text{rxn}} \le 0.50$ |
| `pr125` | `-0.0130` / `1.141` | **`+0.0011`** / `1.446` | **`+0.0478`** / **`1.751`** / `6.70` | **Crosses `1T` Hopf before `n=0.25`; self-excited `1T + 1R` at `n=0.50`!** |
| `pr250` | `-0.0164` / `1.050` | `-0.0031` / `1.396` | **`+0.0076`** / `1.742` / `4.49e-2` | **Flips linearly unstable** in $n_{\text{rxn}} \in (0.25, 0.50)$ |
| `pr400` | `-0.0193` / `0.991` | `-0.0065` / `1.369` | **`+0.0058`** / `1.747` / `5.69e-3` | **Flips linearly unstable** in $n_{\text{rxn}} \in (0.25, 0.50)$ |

At $n_{\text{rxn}} = 0.50$, an ideal-gas model predicts a strictly stable combustor (`-0.0085`), whereas switching to exact Peng–Robinson thermodynamics lifts the real-gas Grüneisen–Rayleigh factor **`1.89×`** (`0.929 → 1.751`) and flips **all three** supercritical/transcritical chambers linearly unstable!

![3D Smooth-Bell Real-Gas Frequency Shifts, Grid/Limiter Convergence and Hopf Collapse](../results/fig_exp023_bell_shifts_hopf.png)

---

## 4. Experiment 3 — Real-Gas Cavity Retuning, Nonlinear Bombs, Transcritical `1R` Survival & $k = 0$ Bracket

### 4.1 Linear Cavity Detuning Penalty vs. Real-Gas Retuning (`5.0%` Cavities + 5 Baffles, $n_{\text{rxn}} = 0$)

| Case | Cavity $\omega_{H,1T}$ | $\alpha_{\text{env}}$ | $\alpha_{\text{cos}}$ | $\omega_{1T}$ | Retuning Gain ($-\alpha_{\text{env}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `e3_lin_pr400_det` (ideal-tuned) | `1.825` | `-0.1331` | `-0.1370` | `1.961` | baseline |
| `e3_lin_pr400_ret` (real-gas retuned) | **`1.985`** | **`-0.2728`** | **`-0.2005`** | `1.907` | **`2.05×` stronger** (`1.46×` $\alpha_{\text{cos}}$) |
| `e3_lin_pr125fixQ_det` (ideal-tuned) | `1.825` | `-0.0550` | `-0.0641` | `1.351` | baseline |
| `e3_lin_pr125fixQ_ret` (real-gas retuned) | **`1.440`** | **`-0.0699`** | **`-0.0692`** | `1.365` | **`1.27×` stronger** |

Ignoring the `+8.8%` supercritical covolume upshift at $p_r = 4.00$ forfeits **more than half** (`-51%`) of linear cavity envelope damping.

### 4.2 Nonlinear Bombs ($A_0 = 0.08$, $t = 50$ & $A_0 = 0.14$, $t = 100$): Supercritical Quench vs. Transcritical `1R` Mode Takeover

| Run | `p_rms_late` | `p_end` | `p_max` | `c1_late_rms` (`1T`) | `c1R_late_rms` (`1R`) | 20-Unit Peak Progression | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `e3_bare_ideal_n50` | `2.103%` | `2.664%` | `1.21` | `0.04993` | `0.01124` | `5.58 → 4.11 → 3.21%` | Decaying (ideal stable) |
| `e3_bare_pr400_n50` | `3.854%` | `2.834%` | `1.17` | `0.09207` | `0.01804` | `5.63 → 5.81 → 5.88%` | Erupting `1T` limit cycle |
| `e3_bare_pr250_n50` | `4.806%` | `4.664%` | `1.26` | `0.09498` | `0.04953` | `5.91 → 7.09 → 7.54%` | Erupting `1T` limit cycle |
| `e3_ctrl_pr400_n50_det` (`1.825`) | `0.262%` | `0.183%` | `1.16` | `0.00610` | `0.00031` | `5.56 → 1.26 → 0.42%` | Slower quench (`14.7×` late) |
| `e3_ctrl_pr400_n50_ret` (`1.985`) | **`0.112%`** | **`0.052%`** | `1.16` | **`0.00167`** | **`0.00016`** | **`5.56 → 0.43 → 0.15%`** | **Quench (`2.33×` late / `3.50×` end vs. detuned; `34.3×` vs. bare)** |
| `e3_bare_pr125_n25` | `3.456%` | `4.640%` | `1.22` | `0.06718` | `0.03680` | `5.60 → 5.02 → 4.80%` | Marginally sustained `1T` |
| `e3_ctrl_pr125_n25_ret` | **`0.346%`** | **`0.227%`** | `1.19` | `0.00786` | **`0.00016`** | **`5.56 → 1.85 → 0.58%`** | **Quench (`10.0×` late / `20.4×` end; `1R` cut `230×`)** |
| `e3_bare_pr125_n50` | **`18.294%`** | `24.292%` | **`2.62`** | **`0.30470`** | **`0.09348`** | `28.27 → 25.85 → 28.24%` | Violent compound `1T + 1R` blowout |
| `e3_ctrl_pr125_n50_ret` | **`14.051%`** | `19.461%` | `2.40` | **`0.00428`** | **`0.16842`** | `27.88 → 26.64 → 25.83%` | **`1T` crushed `71×`, but axisymmetric `1R` ($\omega=3.74$) takes over!** |
| `e3_ctrl_pr125_n50_A14_t100` | **`13.678%`** | `25.314%` | `2.60` | `0.01652` | **`0.16541`** | `27.89 → 26.59 → 25.78 → 25.46 → 25.44%` | Identical persistent `1R` attractor through $t = 100$ |

**Key Engineering Discovery:** At high supercritical pressure (`pr400, n=0.50`) and moderate transcritical pressure coupling (`pr125, n=0.25`, already `1T`-unstable!), real-gas-retuned `5.0%` cavities quench nonlinear bombs cleanly (`34×` and `10×` late RMS cuts). However, once transcritical `pr125` crosses the axisymmetric **`1R`** ($\omega = 3.74$) blowout threshold (`n = 0.50`, where the 2D axisymmetric base itself is violently unstable with `base_rhs = 6.70`), the `3.5% 1T + 1.5% 1R` package crushes `1T` by **`71×`** (`0.3047 → 0.00428`) yet leaves a persistent `14.05%` (`13.68%` at `t = 100`) **axisymmetric `1R` Widom-line limit cycle** (`c1R` actually rises `1.80×` to `0.1684` via mode takeover!). Near-critical operating regimes thus require significantly higher radial-mode acoustic authority (or reduced near-injector Widom pressure coupling) than ideal-gas `1T`-dominated cavity budgets provide.

### 4.3 Continuous Supercritical Linear $k = 0$ Chugging Stability (`t = 50`, Multi-Start Offset Fits)

Unlike Entry `022`'s discrete two-phase droplet preheating lag (which drove supercritical $k = 0$ chugging at $\psi = 0.25$), continuous supercritical Peng–Robinson injection shows **strictly damped $k = 0$ bulk dynamics across every regime and stiffness**:

| Run | $\psi$ | $\alpha_{\text{full}}$ (`[6, 40]`) | 4-Window $[\alpha_{\min}, \alpha_{\max}]$ | $\omega_{\text{full}}$ | $R^2_{\min}$ | Regime |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `e3_link0_ideal_psi025` | `0.25` | `-0.3087` | `[-0.3473, -0.2815]` | `0.252` | `0.9252` | Strongly damped underdamped chug |
| `e3_link0_pr125_psi025` | `0.25` | **`-0.1813`** | `[-0.1813, -0.1636]` | `0.300` | `0.9923` | `41%` less damped than ideal, strictly stable |
| `e3_link0_pr400_psi025` | `0.25` | `-0.2148` | `[-0.2151, -0.1754]` | `0.312` | `0.9917` | `30%` less damped than ideal, strictly stable |
| `e3_link0_ideal_psi065` | `0.65` | `-0.1683` | `[-0.2010, -0.1683]` | `0.010` | `0.9961` | Strictly overdamped |
| `e3_link0_pr125_psi065` | `0.65` | `-0.3408` | `[-0.3576, -0.2443]` | `0.014` | `0.9950` | Strictly overdamped |
| `e3_link0_pr400_psi065` | `0.65` | `-0.3381` | `[-0.3735, -0.2649]` | `0.010` | `0.9941` | Strictly overdamped |

---

## 5. Experiment 4 — Coupled-Path Brownian Invariance & 3-Seed Stationary Stochastic Audit

- **Coupled-path Brownian $\Delta t$-invariance (`48xs pr125`, $\sigma = 0.0020$, $t = 4.0$, $\Delta t = 2.5\times 10^{-4}$ vs. $5.0\times 10^{-4}$):** pathwise relative $L^2$ discrepancy **`1.89e-4`**, endpoint relative discrepancy **`1.05e-5`** (`0.78530%` vs. `0.78531%`).
- **3-Seed Stationary `[60, 120]` Stochastic Ensembles ($\sigma = 0.0040, \psi = 0.65$, retuned `5.0%` cavities + 5 baffles, `n_rxn = 0`):**

| Regime | 3-Seed Stationary Mean $\pm$ SD (`[min, max]`) | Shift vs. Ideal | Seed Means (`sd11 / sd22 / sd33`) | `p_max` Range | `k0_share` Range |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ideal_s0040` | **`1.723 ± 0.081%`** (`[1.655, 1.812]`) | baseline | `1.701 / 1.812 / 1.655%` | `1.20–1.22` | `7.6–13.8%` |
| `pr125_s0040` | **`2.215 ± 0.117%`** (`[2.102, 2.336]`) | **`+28.6%`** | `2.209 / 2.336 / 2.102%` | `1.23–1.28` | `7.4–11.3%` |
| `pr400_s0040` | **`2.395 ± 0.126%`** (`[2.263, 2.514]`) | **`+39.0%`** | `2.514 / 2.263 / 2.408%` | `1.19–1.24` | `6.0–15.1%` |

All nine `t = 120` runs stay tightly bounded (`p_max ≤ 1.28 p̄`, `k0_share ≤ 15.1%`, zero escapes or chugging), with real-gas Grüneisen amplification (`Γ_b/Γ_ig = 1.27` at `pr400`, `Γ_in/Γ_ig = 2.51–3.04`) raising the broadband forced pressure floor by **`+29%` (`pr125`) to `+39%` (`pr400`)** relative to ideal gas.

![Real-Gas Cavity Retuning, Nonlinear Bombs and 3-Seed Stationary Stochastic Audit](../results/fig_exp023_retuning_nonlinear_stochastic.png)

---

## 6. Key Takeaways & Next Directions

1. **Dual-Sign Real-Gas Eigenfrequency Shift & Cavity Retuning:** High supercritical pressure ($p_r = 4.00$) stiffens covolume acoustics (`+6.71%` cold, `+8.8%` hot reacting $\omega_{1T}$), making ideal-gas cavity tuning lose **`51%`** of linear damping (`2.05×` recovery upon retuning, `2.33×` late / `3.50×` end cleaner nonlinear quench). Conversely, under fixed fuel enthalpy (`fixQ`), pseudoboiling departure enthalpy plunges the chamber into the Widom sound-speed well (`c_min = 0.501`), slashing $\omega_{1T}$ by **`-21.6%`**.
2. **Real-Gas Grüneisen–Rayleigh Hopf Collapse:** Elevated real-gas Grüneisen response (`1.89×` ideal gas at $n_{\text{rxn}} = 0.50$) flips an ideal-gas-stable combustor (`-0.0085`) linearly unstable across all supercritical/transcritical pressures (`+0.0058` at `pr400`, `+0.0076` at `pr250`, `+0.0478` at `pr125`—crossing Hopf already before $n_{\text{rxn}} = 0.25$).
3. **Transcritical `1R` Mode-Takeover Failure Mode (Dead End #25):** Above the transcritical `1R` threshold (`pr125, n=0.50`), a `5.0%` (`3.5% 1T + 1.5% 1R`) cavity package crushes `1T` by `71×` yet leaves an unquenched `14.05%` (`13.68%` at `t = 100`) axisymmetric `1R` ($\omega = 3.74$) limit cycle.
4. **Next Frontier:** Subject Entry `023` to independent cross-model adversarial peer review (**Peer Review #20**), harden any findings, and next tackle passive/active **feed-line accumulators (Pogo suppressors)** for Entry `022`'s low-frequency thermal-preheating $k = 0$ chugging and stochastic resonance (`Entry 024`).
