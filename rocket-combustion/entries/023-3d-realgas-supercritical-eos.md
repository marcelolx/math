# Entry 023 — Real-Gas Supercritical Peng–Robinson EOS & Transcritical Widom-Line Thermoacoustics in the 3D Smooth-Bell Combustor

- **Date:** 2026-12-06
- **Track:** Rocket Combustion Instability
- **Status:** ✅ Verified (Audited — [Peer Review #20](../../reviews/peer-review-20-rocket-023.md))
- **Verification Script:** [`exp023_3d_realgas_supercritical.py`](../sim/exp023_3d_realgas_supercritical.py) (`SCRIPT_SHA = 36c1ab8a31c3`) · [`c_realgas_3d_kernel.c`](../sim/c_realgas_3d_kernel.c) (`KERNEL_SHA = 1aa0ab97e469`) · [`c_realgas_3d_wrapper.py`](../sim/c_realgas_3d_wrapper.py)
- **Metrics & Figures:** [`exp023_metrics.json`](../results/exp023_metrics.json) (deterministic, zero `wall_s`, `allow_nan=False`, bit-exact cached rerun SHA-256 `42ade147f6cd5472726c2a60ea9789122db9582fe2cf5d7fc33cc5488b14890f`) · [`fig_exp023_pr_widom_dispersion.png`](../results/fig_exp023_pr_widom_dispersion.png) · [`fig_exp023_bell_shifts_hopf.png`](../results/fig_exp023_bell_shifts_hopf.png) · [`fig_exp023_retuning_nonlinear_stochastic.png`](../results/fig_exp023_retuning_nonlinear_stochastic.png)

---

## 1. Research Question, Governing Equations & Valid Scope

Every prior 3D entry in this track (`014`–`022`) assumed a calorically perfect ideal-gas equation of state ($p = \rho R T$, constant $c_p, \gamma$, Grüneisen coefficient $\Gamma = \gamma - 1$, Thompson fundamental derivative $\mathcal{G} = \frac{\gamma + 1}{2}$). High-pressure liquid rocket chambers ($p_r = \bar{p}/p_c \in [1.25, 4.00]$, $T_{\text{in}} < T_c$) inject supercritical fluid that transitions continuously from a dense liquid-like state ($Z \approx 0.20, \rho_{\text{in}}/\rho_b \approx 12$) across the **pseudocritical Widom line** ($T_{\text{pb}}(p_r)$) to a hot supercritical burned gas.

We implement a zero-allocation **6-equation 3D cylindrical stretched-grid metric-corrected conservative compressible Navier–Stokes + exact Peng–Robinson (1976) cubic EOS + 1-step Arrhenius reacting C99 solver** (`36` axisymmetric bases + `94` 3D simulations, plus Exp 1 verification runs) to quantify:
1. Exact Peng–Robinson thermodynamic accuracy, 10-config full-system NumPy parity (including open bell, baffles, cavities, backflow, feed ODE, and noise), conservation, 3D Bessel dispersion, and resonant 1D planar Thompson fundamental-derivative ($\mathcal{G}_{\text{PR}}$) steepening;
2. Opposite-sign real-gas eigenfrequency shifts (matched-$T_b$ covolume stiffening vs. fixed-$Q_c$ Widom softening), grid/limiter convergence of the differential real-gas shift $\Delta\alpha$, direct measured 3D linear Rayleigh driving $\alpha_{\text{Ray}}$, and flame-position ablations;
3. Steady-base real-gas Hopf flips vs. the unsteady/spinodal validity boundary at $p_r = 1.25, n_{\text{rxn}} = 0.50$;
4. Long-horizon (`t = 40`) multi-branch Matrix-Pencil linear cavity retuning vs. finite-amplitude nonlinear retuning quench (`A0 = 0.08` & `0.14`) and `t = 150` modal evolution of `pr125 n = 0.25`;
5. Drift-subtracted two-model $k = 0$ chugging stability (including $n_{\text{rxn}} > 0$ and $\psi = 0.15$) and forcing-normalized 3-seed stationary stochastic scaling.

### Governing Equations & Explicit Scope Limitations

We solve the 6-equation 3D cylindrical stretched-grid conservative compressible NS equations for $\mathbf{U} = (\rho, \rho u, \rho v, \rho r w, E, \rho Y_f)^T$ on the smooth transonic bell ($L_a = 1.5, \bar{M}_c = 0.12, \mathrm{Re} = 2000, \mathrm{Pr} = \mathrm{Sc} = 0.72$, adiabatic no-slip outer wall & partial-span baffles, axis-exact $\tau_{r\theta} = \mu r\,\partial_r(w/r)$) coupled to the single-component Peng–Robinson (1976) cubic EOS:

$$p(\rho, T) = \frac{\rho R T}{1 - b\rho} - \frac{a(T)\,\rho^2}{1 + 2b\rho - b^2\rho^2}, \qquad a(T) = a_c\left[1 + \kappa\left(1 - \sqrt{T/T_c}\right)\right]^2,$$

with $T_c = 0.36$, $\omega_{\text{ac}} = 0.02$, $T_{\text{in}} = 1/3 < T_c$, burned target $T_b = 0.80$, $R = 1.0$, $\gamma_{\text{ig}} = 1.25$, $c_{v,\text{ig}} = 4.0$, $c_{p,\text{ig}} = 5.0$, and $p_r \in \{1.25, 1.50, 2.50, 4.00\}$ (ideal gas at $a_c = b = 0$). Departure internal energy and entropy are exact:

$$e(\rho, T) = c_{v,\text{ig}} T + (T a' - a) K_1(\rho), \qquad s(\rho, T) = c_{v,\text{ig}}\ln T + R\ln\left(\tfrac{1}{\rho}-b\right) + a' K_1(\rho), \qquad K_1(\rho) = \frac{1}{2\sqrt{2}\,b}\ln\!\left(\frac{1 + (1+\sqrt{2})b\rho}{1 + (1-\sqrt{2})b\rho}\right).$$

- **Exact thermodynamic inversions & validity counters:** Cell $e(\rho, T) \mapsto T$ uses safeguarded global Newton (`≤ 5.0e-16`), face $p(\rho, T) \mapsto T$ uses the exact closed-form quadratic in $\sqrt{T}$ (`≤ 8.3e-16` for $p > 0$; clamping $p < 10^{-10}$ only on unphysical tensile states inside the subcritical dome), and the isentropic PR inlet solves $p(\rho, T) = p_{\text{in}}, s(\rho, T) = s_0$ via **exact 2D Newton iteration** (`≤ 1.3e-14` relative $p$ and `≤ 2.7e-15` $|ds|/c_v$ across $\pm 50\%$ pressure swings). Every 3D run logs 5 kernel-level counters (`spinodal`, `subcrit_dome`, `p_clamp`, `c2_clamp`, `T_clamp`). **Every valid single-phase run reported in §§2–5 logs strictly zero across all five counters.**
- **Matched-$T_b$ vs. Fixed-$Q_c$ & backflow limitation:** 1-step Arrhenius kinetics $\dot{\omega} = A_{\text{rxn}}\rho Y_f (p/\bar{p})^{n_{\text{rxn}}}\exp[-\theta_a(T_b/T - 1)]$ ($A_{\text{rxn}} = 0.8, \theta_a = 1.0$) uses matched $Q_c = h_{\text{PR}}(\bar{p}, T_b) - h_{\text{PR}}(\bar{p}, T_{\text{in}})$ (incorporating pseudoboiling departure enthalpy) alongside fixed-$Q_c = c_{p,\text{ig}}(T_b - T_{\text{in}})$ ablations. Because matched $Q_c$ carries the inlet departure enthalpy as a constant reaction heat, severe faceplate backflow that preheats unreacted $Y_f$ to a gas-like state before burning double-counts that departure enthalpy (observed at $p_r = 1.25, n_{\text{rxn}} = 0.50$, which also enters the PR spinodal; see §4.3).
- **Intentional reductions:** Single-component PR fluid (no binary LOX/CH4 mixing rules or two-phase flash), constant transport coefficients ($\mu = 1/\mathrm{Re}, k_{\text{th}} = c_{p,\text{ig}}\mu/\mathrm{Pr}, D_f = \mu/\mathrm{Sc}$), and 1-step global premixed Arrhenius kinetics.

---

## 2. Experiment 1 — Exact PR Thermodynamics, 10-Config Parity, Conservation, Bessel Dispersion & Exact Thompson $\mathcal{G}_{\text{PR}}$ Steepening

### 2.1 PR Thermodynamic Identities & Exact 2D Newton Isentrope ($\bar{p} = 0.80, T_{\text{in}} = 1/3, T_b = 0.80$)

| Regime | $p_r$ | $\rho_{\text{in}}/\rho_b$ | $Z_{\text{in}}$ | $c_p^{\max}/c_{p,\text{ig}}$ ($T_{\text{pb}}$) | $c_{\min}$ ($c_{\min}/c_{\text{ig}}$) | $c_b$ | $Q_c / Q_{c,\text{ig}}$ | $\mathcal{G}_{\text{in}} / \mathcal{G}_{\text{hot}}$ | `T(e)` / `T(p)` err | Isentrope $\pm 50\%$ (`rel_p` / `|ds|/cv`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ideal` | — | `2.40` | `1.000` | `1.00×` (—) | `0.645` (`1.000`) | `1.000` | `1.000` | `1.125 / 1.125` | `0.0` / `1.2e-16` | `0.00e+00` / `2.22e-16` |
| `pr125` | `1.25` | `12.01` | `0.195` | `7.08×` (`0.3735`) | `0.536` (`0.775`) | `1.004` | `1.560` | `3.632 / 1.172` | `3.3e-16` / `7.6e-16` | `4.86e-15` / `4.44e-16` |
| `pr150` | `1.50` | `10.26` | `0.228` | `4.27×` (`0.3838`) | `0.586` (`0.825`) | `1.007` | `1.556` | `3.681 / 1.185` | `5.0e-16` / `8.3e-16` | `1.18e-14` / `4.44e-16` |
| `pr250` | `2.50` | `6.59` | `0.352` | `2.36×` (`0.4110`) | `0.750` (`0.960`) | `1.026` | `1.534` | `3.857 / 1.246` | `3.3e-16` / `7.0e-16` | `3.21e-15` / `4.44e-16` |
| `pr400` | `4.00` | `4.44` | `0.527` | `1.85×` (`0.4279`) | `0.992` (`1.069`) | `1.070` | `1.496` | `4.086 / 1.353` | `4.8e-16` / `7.0e-16` | `1.26e-14` / `2.66e-15` |

Maxwell and Grüneisen identities hold to `≤ 3.08e-10` and `≤ 4.33e-10` across all 400 temperatures; independent 40-digit `mpmath` Helmholtz verification in Peer Review #20 confirmed `p ≤ 1.1e-14`, `e ≤ 8.8e-15`, `c ≤ 6.4e-16`, `c_v ≤ 2.2e-16`, `Γ ≤ 5.6e-16`.

### 2.2 Full-System 10-Config Parity, Conservation & Rigid-Body Axis Check

- **10-Config Pure-NumPy Full 6-Eq 3D RHS Parity** (covering `periodic_bump`, `closed` with 4 no-slip baffles, and `bell_smooth` with exact Newton PR inlet, slip/no-slip baffles, 5 cavities including port backflow, Crocco–Cheng feed ODE with check-valve `m_inj = -0.05`, Brownian noise, viscosity, and Arrhenius kinetics across `ideal`, `1.25`, `2.50`, `4.00` and all 3 limiters): max relative error **`3.77e-15`** on state RHS (`cav = 6.98e-16`, `feed = 3.03e-15`; independent from-scratch NumPy check in Review #20 confirmed `≤ 7.4e-15`).
- **Curved Periodic Wavy-Bell Reacting NS Conservation ($p_r = 1.25$, 300 RK2 steps):** mass `3.46e-15`, axial angular momentum $L_z$ `2.78e-16`, total energy $\mathcal{E}_{\text{total}} = E + Q_c \rho Y_f$ `2.45e-15`.
- **Open-Domain Reacting Smooth-Bell Flux Budget (`48xs vA`, $t = 16$):** `ideal`: mass `4.62e-15`, $\mathcal{E}_{\text{total}}$ `7.00e-17`; `pr125`: mass `4.11e-15`, $\mathcal{E}_{\text{total}}$ `9.51e-18`. Unforced $A_0 = 0$ `pr125` equilibrium drift over $t = 16$: `2.42e-9%` max (`1.19e-9%` end).
- **Pure Viscous Rigid-Body Rotation Axis Torque ($p_r = 1.25$, $n_r = 8, 14, 28, 64$):** `1.81e-17`, `7.22e-17`, `2.22e-16`, `1.96e-15`.

### 2.3 Closed-Cylinder 3D Bessel Dispersion & Resonant 1D Planar Thompson $\mathcal{G}_{\text{PR}}$ Steepening

- **Closed-Cylinder 3D Bessel Dispersion (`4×20×40` `1T` $s_{11}=1.8412$; `4×20×16` `1R` $s_{02}=3.8317$):**
  - Raw dispersion errors at `nr = 20` are uniformly **`0.0654%`** (`1T`) and **`0.1852%`** (`1R`) across all four regimes (`ideal_hot` $c=1.0000$, `pr125_cold` $c=0.9575$, `pr125_widom` $c=0.5360$, `pr400_hot` $c=1.0703$; $R^2 = 1.000000$), with ideal-normalized sound-speed scaling matching exact $c_{\text{PR}}$ to `≤ 1.80e-5%` (`1T`) and `≤ 7.68e-6%` (`1R`).
  - Under radial refinement on `pr125_widom` (`nr = 14 → 20 → 28`), raw `1R` error converges quadratically **`0.372% → 0.185% → 0.092%`**, whereas raw `1T` error is non-monotone (`0.0166% → 0.0654% → 0.0930%` at fixed `n_θ = 40`, where azimuthal discretization error dominates once radial error cancels).
- **Exact Resonant 1D Planar Thompson $\mathcal{G}_{\text{PR}}$ Steepening (`128×2×4` closed flat cylinder, $\omega_{2L} = 2\omega_{1L}$ resonant, 3 acoustic periods):** Unlike non-resonant 3D cylindrical `1T → 2T` ($s_{21} \neq 2 s_{11}$, which mixes convective and curvature terms and gives `3.925×` vs. $\mathcal{G} = 3.101\times$ even at $M_a = 10^{-4}$), resonant 1D planar `1L → 2L` steepening isolates $\mathcal{G}_{\text{PR}}$ cleanly across all four regimes:

| State ($p_r, T_0$) | Exact $\mathcal{G}_{\text{PR}}$ | Exact $\mathcal{G}/\mathcal{G}_{\text{ig}}$ | 1D PDE ($M_a = 3\times 10^{-4}$) | 1D PDE ($M_a = 10^{-3}$) | Relative Error ($M_a = 10^{-3}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ideal_hot` (`—`, `0.800`) | `1.1250` | `1.0000×` | `1.0000×` | `1.0000×` | `0.000%` |
| `pr400_hot` (`4.00`, `0.800`) | `1.3527` | `1.2024×` | `1.2025×` | `1.2025×` | `0.009%` |
| `pr125_widom` (`1.25`, `0.382`) | `1.7949` | `1.5955×` | `1.5958×` | `1.5957×` | `0.018%` |
| `pr125_cold` (`1.25`, `0.340`) | `3.4884` | `3.1008×` | `3.1023×` | `3.1011×` | `0.010%` |

![Peng-Robinson Widom-Line Thermodynamics, 3D Bessel Dispersion and Exact Thompson G_PR Steepening](../results/fig_exp023_pr_widom_dispersion.png)

---

## 3. Experiment 2 — Smooth-Bell Eigenfrequency Shifts, Measured Rayleigh Driving & Steady-Base Real-Gas Hopf Flips

### 3.1 Cold Non-Reacting `48xs` Bell ($T_{\text{in}} = 0.80, A_{\text{rxn}} = 0$, Zero Flame Confound)

All four cold bases converged to `rhs_max ≤ 1.00e-10` with zero diagnostic flags. Pure covolume stiffening upshifts both transverse frequencies monotonically while leaving cold nozzle damping nearly constant:
- `cold48_ideal`: $\omega_{1T} = 1.8875$ ($\alpha = -0.0571$), $\omega_{1R} = 3.8876$ ($\alpha = -0.0987$).
- `cold48_pr125`: $\omega_{1T} = 1.8948$ (`+0.39%`, `-0.0568`), $\omega_{1R} = 3.9026$ (`+0.39%`, `-0.0987`).
- `cold48_pr250`: $\omega_{1T} = 1.9345$ (`+2.49%`, `-0.0569`), $\omega_{1R} = 3.9850$ (`+2.51%`, `-0.1001`).
- `cold48_pr400`: $\omega_{1T} = 2.0141$ (**`+6.71%`**, `-0.0584`), $\omega_{1R} = 4.1499$ (**`+6.75%`**, `-0.1030`).

### 3.2 Hot Reacting Bare Bell ($n_{\text{rxn}} = 0.0$): Matched-$T_b$ vs. Fixed-$Q_c$, Direct Rayleigh Integral & Flame-Position Ablation

All `n_rxn = 0` bases converged cleanly (`rhs_max = 9.7e-11 – 1.1e-7`, flame thickness $n_{90} = 13\text{--}21$ axial cells, zero spinodal/subcritical/clamp flags):

| Configuration | `x_f` (`n90`) | $T_{\text{end}}$ | $c_{\min}$ | $\omega_{1T}$ ($\Delta\%$ vs. ideal) | $\alpha_{1T}$ | Measured $\alpha_{\text{Ray}}$ | $\Delta\alpha_{1T}$ vs. ideal |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `48_ideal_va` | `0.167` (`16`) | `0.8003` | `0.681` | `1.8243` (`+0.0%`) | `-0.0248` | `+0.0304` | `0.0000` |
| `48_pr125_va` (matT) | `0.127` (`14`) | `0.7966` | `0.563` | `1.8209` (`-0.2%`) | `-0.0130` | **`+0.0458`** | **`+0.0119`** |
| `48_pr150_va` (matT) | `0.127` (`14`) | `0.7967` | `0.600` | `1.8327` (`+0.5%`) | `-0.0140` | `+0.0439` | `+0.0108` |
| `48_pr250_va` (matT) | `0.127` (`14`) | `0.7967` | `0.748` | `1.8854` (`+3.3%`) | `-0.0164` | **`+0.0392`** | **`+0.0084`** |
| `48_pr400_va` (matT) | `0.137` (`15`) | `0.7961` | `0.908` | **`1.9846` (`+8.8%`)** | `-0.0193` | **`+0.0348`** | **`+0.0055`** |
| `48_pr125_fixQ_va` | `0.142` (`16`) | `0.5501` | `0.501` | **`1.4299` (`-21.6%`)** | `-0.0079` | `+0.0358` | `+0.0169` |
| `48_pr400_fixQ_va` | `0.157` (`16`) | `0.5935` | `0.823` | `1.6529` (`-9.4%`) | `-0.0184` | `+0.0298` | `+0.0064` |
| `48_ideal_matchxf` ($A_{\text{rxn}}=1.05$) | **`0.128`** (`13`) | `0.8003` | `0.684` | `1.8458` | **`-0.0265`** | `+0.0267` | flame-matched ref |
| `48_pr125_matchxf` ($A_{\text{rxn}}=0.62$) | **`0.160`** (`17`) | `0.7966` | `0.562` | `1.7946` | **`-0.0118`** | `+0.0494` | **`+0.0147` vs. matched ideal** |

- **Direct Rayleigh Integral & Flame-Position Ablation (Peer Review #20 M1):** Replacing the heuristic `rg_rayleigh_fac` with the directly measured 3D linear Rayleigh acoustic-energy production rate $\alpha_{\text{Ray}} = \langle \int_V (\Gamma_{\text{PR}}/\bar{\rho}\bar{c}^2)\,p'\,(Q_c \dot{\omega}')\,dV \rangle / (2\langle E_{\text{ac}}\rangle)$ reproduces both the exact ordering and magnitude of the bare real-gas shift: $\Delta\alpha_{\text{Ray}} = +0.0154$ (`pr125`), $+0.0088$ (`pr250`), $+0.0044$ (`pr400`) closely tracks $\Delta\alpha_{1T} = +0.0119, +0.0084, +0.0055$. Matching flame positions (`48_ideal_matchxf` at `x_f = 0.128` gives `-0.0265`; `48_pr125_matchxf` at `x_f = 0.160` gives `-0.0118`) confirms that the `+0.012` to `+0.015` transcritical destabilization is NOT a flame-shift confound.
- **Limiter & Grid Sensitivity (Peer Review #20 m4):** Absolute $\alpha_{1T}$ carries substantial limiter dissipation spread between smooth limiters and `minmod` (`ideal`: `-0.0233 VL / -0.0248 vA / -0.0240 64xs / -0.0235 n_θ=60 / -0.0330 mm`; `pr125`: `-0.0118 / -0.0130 / -0.0129 / -0.0116 / -0.0209`; `pr400`: `-0.0175 / -0.0193 / -0.0186 / -0.0178 / -0.0281`). However, the **differential real-gas shift $\Delta\alpha = \alpha_{\text{PR}} - \alpha_{\text{ideal}}$ is invariant across all five grid/limiter configurations**: **`+0.0111` to `+0.0121`** for `pr125` (`+0.0115 VL, +0.0119 vA, +0.0111 64xs, +0.0119 n_θ=60, +0.0121 mm`) and **`+0.0049` to `+0.0058`** for `pr400`.

### 3.3 Steady-Base Real-Gas Hopf Flips vs. Unsteady `pr125 n = 0.50` Boundary (Peer Review #20 C4)

| Regime | $n_{\text{rxn}} = 0.00$ | $n_{\text{rxn}} = 0.25$ (`48 vA / 64 vA / 48 VL`) | $n_{\text{rxn}} = 0.50$ (`48 vA / 64 vA / 48 VL`) | Base Status (`n=0.50`) & Spinodal Count |
| :--- | :---: | :---: | :---: | :--- |
| `ideal` | `-0.0248` | `-0.0166` | **`-0.0085 / -0.0077`** / — | Steady (`rhs = 4.3e-8`), `0` spinodal |
| `pr125` | `-0.0130` | **`+0.0011 / +0.0011 / +0.0033`** | *`+0.0478 / +0.0055 / +0.0765`* | **Unsteady `1R` limit-cycling base** (`rhs = 6.70`, `1.80M` spinodal) — Floquet growth, outside steady Hopf scope |
| `pr250` | `-0.0164` | `-0.0031` | **`+0.0076`** (mild `A0=0` `0.29%` ripple) | Weakly unsteady (`rhs = 4.5e-2`), `0` spinodal |
| `pr400` | `-0.0193` | `-0.0065` | **`+0.0058 / +0.0063`** / — | Steady (`rhs = 5.7e-3 / 2.8e-3`), `0` spinodal |

The **steady-base, zero-spinodal Hopf flips** are grid-confirmed at **`pr125, n_rxn = 0.25`** (`+0.0011` on both `48xs` and `64xs`, `+0.0033` `VL`) and **`pr400, n_rxn = 0.50`** (`+0.0058` `48xs`, `+0.0063` `64xs`) against strictly stable `ideal` (`-0.0085` / `-0.0077`). By contrast, `pr125, n_rxn = 0.50` sits on an unconverged axisymmetric limit-cycling base (`base_rhs = 6.70`) whose linear `1T` Floquet rate varies `14×` across grid and limiter (`+0.0055` to `+0.0765`) and enters the PR spinodal; it is excluded from steady Hopf claims and marked explicitly with an open symbol in Figure 2(c).

![3D Smooth-Bell Real-Gas Eigenfrequency Shifts, Limiter Audit and Steady vs. Unsteady Hopf Flip](../results/fig_exp023_bell_shifts_hopf.png)

---

## 4. Experiment 3 — Matrix-Pencil Linear Retuning, Valid Nonlinear Quench, Spinodal Breakdown & Drift-Subtracted $k = 0$

### 4.1 Long-Horizon (`t = 40`) Multi-Branch Matrix-Pencil Cavity Retuning Audit (Peer Review #20 C3)

Extending all four Exp 3A controlled linear runs (`5.0%` cavities + 5 baffles, $n_{\text{rxn}} = 0$) to `t = 40` and extracting cavity-split poles via complex Matrix-Pencil on $z(t) = c_1(t) + i s_1(t)$ over `[12, 40]` replaces the beat-node-contaminated early `[3.5, 15.5]` `alpha_env` fit (`2.05×` / `51%` claim retracted):

| Case | Cavity $\omega_{H,1T}$ | Late `[12, 40]` Matrix-Pencil Branches $(\alpha, |\omega|)$ | Least-Damped $\alpha_{\text{slow}}$ | `|z(t=32)|` | `|z(t=40)|` |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `e3_lin_pr400_det` (ideal-tuned) | `1.825` | `(-0.1005, 1.957)`, `(-0.1391, 1.745)` | `-0.1005` | `3.81e-6` | `1.24e-6` |
| `e3_lin_pr400_ret` (real-gas retuned) | **`1.985`** | **`(-0.1194, 1.807)`**, **`(-0.1241, 2.029)`** | **`-0.1194` (`+18.8%`)** | **`1.83e-6`** | **`5.60e-7` (`2.21×` lower)** |
| `e3_lin_pr125fixQ_det` (ideal-tuned) | `1.825` | `(-0.0635, 1.355)` | `-0.0635` | `8.19e-6` | `1.21e-5` |
| `e3_lin_pr125fixQ_ret` (real-gas retuned) | **`1.440`** | **`(-0.0805, 1.365)`** | **`-0.0805` (`+26.7%`)** | `9.48e-6` | **`6.43e-6` (`1.88×` lower)** |

Retuning balances the exceptional-point branch splitting on `pr400` (`-0.119 / -0.124` vs. unbalanced `-0.101 / -0.139`), yielding a genuine **`+18.8%`** least-damped linear gain (`+26.7%` on `pr125 fixQ`) and **`2.21×` lower `t = 40` amplitude**—modest linearly, and amplified to **`2.33×` late / `3.50×` end** under finite-amplitude nonlinear orifice drag below.

### 4.2 Valid Zero-Spinodal Nonlinear Bombs (`A0 = 0.08`, `A0 = 0.14`, `t = 50–150`)

Every run in this table maintains **strictly zero spinodal, subcritical-dome, and pressure/sound-speed/temperature clamps** (`diag_counts = {0,0,0,0,0}`) and `T_max ≤ 0.830`:

| Run | $t_{\text{end}}$ | `p_rms_late` | `p_end` | `p_max` | `T_max` | `c1_late` (`1T`) | `c1R_late` (`1R`) | `k0_ac` / `dc` | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `e3_bare_ideal_n50` | `50` | `2.103%` | `2.664%` | `1.21` | `0.820` | `0.04993` | `0.01124` | `0.00%` / `+0.00%` | Decaying (`5.58→4.11→3.21%`) |
| `e3_bare_pr400_n50` | `50` | `3.854%` | `2.834%` | `1.17` | `0.822` | `0.09207` | `0.01804` | `0.02%` / `+0.02%` | Growing `1T` (`5.63→5.81→5.88%`) |
| `e3_bare_pr250_n50` | `50` | `4.806%` | `4.664%` | `1.26` | `0.823` | `0.09498` | `0.04953` | `0.03%` / `+0.02%` | Growing `1T` (`5.91→7.09→7.54%`) |
| `e3_ctrl_pr400_n50_det` (`1.825`) | `50` | `0.262%` | `0.183%` | `1.16` | `0.819` | `0.00610` | `0.00031` | `0.00%` / `-0.02%` | Slower quench (`14.7×` late) |
| `e3_ctrl_pr400_n50_ret` (`1.985`) | `50` | **`0.112%`** | **`0.052%`** | `1.16` | `0.819` | **`0.00167`** | **`0.00016`** | `0.00%` / `-0.02%` | **Quench (`2.33×/3.50×` vs. detuned; `34.3×` vs. bare)** |
| `e3_ctrl_pr400_n50_ret_A14` (`A0=0.14`) | `60` | **`0.113%`** | **`0.092%`** | `1.25` | `0.830` | **`0.00201`** | **`0.00015`** | `0.01%` / `-0.02%` | **Quenches severe `A0=0.14` bomb (`0` spinodal)** |
| `e3_bare_pr125_n25` | **`150`** | `2.418%` | `3.299%` | `1.23` | `0.822` | `0.05204` | `0.01779` | `0.01%` / `-0.01%` | **Small `1T` limit cycle (`c1`: `5.8→6.6%`) as `1R` decays** |
| `e3_ctrl_pr125_n25_std` (`1.825`) | `50` | **`0.346%`** | **`0.227%`** | `1.19` | `0.819` | `0.00786` | **`0.00016`** | `0.00%` / `-0.02%` | **Quench (`10.0×` late vs. `t=50` bare; `1R` cut `230×`)** |

- **Long-horizon `e3_bare_pr125_n25` modal decomposition (`t = 150`, Peer Review #20 M8):** Total `p_rms` 20-unit peaks decline slowly (`5.60 → 5.02 → 4.80 → 4.59 → 4.38 → 4.10 → 3.67 → 3.47%`) because the transient `1R` component decays (`c1R_rms_pct_20`: `1.54 → 3.64 → 4.84 → 5.18 → 4.91 → 4.21 → 3.20 → 2.32%`), whereas the linearly unstable `1T` mode (`+0.0011`) levels off and rebounds into a small sustained limit cycle (`c1_rms_pct_20`: `10.78 → 9.45 → 7.99 → 6.70 → 5.84 → 5.84 → 6.27 → 6.55%`). Installing the standard `5.0%` (`wH = 1.825`, identical to `CAV_STD_1825` since matched-$T_b$ `pr125` has $\omega_{1T} = 1.821$) control package quenches both modes cleanly (`e3_ctrl_pr125_n25_std`: `0.346%` late, `0.227%` end).

### 4.3 Model-Validity Breakdown at `pr125, n_rxn = 0.50` (Peer Review #20 C1 & C2)

Matched $A_0 = 0$ controls prove that the `pr125, n_rxn = 0.50` `14.04%` oscillation is **not** a `1T → 1R` mode takeover (earlier claim retracted):
- `e3_bare_pr125_n50_A0` ($A_0 = 0$, no bomb) ALREADY carries a `13.72%` late RMS (`28.3%` peak, `w1R_fft = 3.59`, `5.34M` spinodal / `12.50M` subcritical-dome cell evaluations) directly from the unconverged axisymmetric base (`base_rhs = 6.70`).
- `e3_ctrl_pr125_n50_A0` ($A_0 = 0$, `5.0%` cavities) gives `14.03%` late RMS (`T_max = 1.944`, `dc = +2.92%`, `k0_ac = 0.02%`, `1.53M` spinodal / `5.02M` subcritical evaluations)—indistinguishable from `e3_ctrl_pr125_n50_std` with an $A_0 = 0.08$ bomb (`14.04%`, `T_max = 1.915`, `dc = +2.92%`, `k0_ac = 0.02%`, `1.55M` spinodal).
- **Physical failure mechanism:** At $p_r = 1.25, n_{\text{rxn}} = 0.50$, large-amplitude oscillations drive inlet pressure below $p_c = 0.64$ (entering the two-phase spinodal dome, where single-phase PR EOS is invalid) and cause faceplate backflow at the hub-cavity edge ($r/R \approx 0.39$) where preheated unreacted $Y_f$ double-counts the constant matched-$Q_c$ departure enthalpy, generating non-physical hot spots (`T_max = 1.915–1.944`; Peer Review #20 also observed `T_max = 6.98` with a `3.0%` `wH = 3.74` hub cavity) and a `+2.92%` DC mean-pressure offset (which the old uncentered `k0_share` conflated as `16.4%` chugging; mean-removed AC `k0_ac = 0.02%`). Single-phase supercritical conclusions are therefore strictly scoped to the zero-spinodal regimes (`pr125` at $n_{\text{rxn}} \le 0.25$, `pr250`/`pr400` at $n_{\text{rxn}} \le 0.50$).

### 4.4 Drift-Subtracted Two-Model Linear $k = 0$ Chugging Bracket (Peer Review #20 M4)

Subtracting matched $A_0 = 0$ controlled drift trajectories (`a0_drift = -0.020%` to `-0.046%` by `t = 50`) and applying two-model selection (damped cosine with $\omega \ge 0$ vs. zero-offset two-exponential decay) across all 10 cases (all `0` spinodal) confirms strictly damped $k = 0$ bulk stability even at $n_{\text{rxn}} > 0$ and $\psi = 0.15$:

| Run (Drift-Subtracted) | $\psi$ | Selected Model | $\alpha_{\text{full}}$ (`[6, 40]`) | 4-Window $[\alpha_{\min}, \alpha_{\max}]$ | $\omega_{\text{full}}$ | $R^2_{\min}$ | `a0_drift` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `e3_link0_ideal_psi025` | `0.25` | `damped_cos` | `-0.3192` | `[-0.3570, -0.2634]` | `0.290` | `0.8175` | `-0.0431%` |
| `e3_link0_pr125_psi025` | `0.25` | `damped_cos` | `-0.1767` | `[-0.1768, -0.1604]` | `0.307` | `0.9516` | `-0.0380%` |
| `e3_link0_pr400_psi025` | `0.25` | `damped_cos` | `-0.2202` | `[-0.2215, -0.1687]` | `0.313` | `0.9823` | `-0.0391%` |
| `e3_link0_pr125_psi015` | `0.15` | `damped_cos` | **`-0.1287`** | `[-0.1313, -0.1273]` | `0.338` | `0.9815` | `-0.0461%` |
| `e3_link0_ideal_n50_psi025` | `0.25` | `damped_cos` | `-0.2959` | `[-0.3263, -0.2388]` | `0.307` | `0.8080` | `-0.0434%` |
| `e3_link0_pr125_n25_psi025` | `0.25` | `damped_cos` | **`-0.1652`** | `[-0.1699, -0.1540]` | `0.310` | `0.9378` | `-0.0344%` |
| `e3_link0_pr400_n50_psi025` | `0.25` | `damped_cos` | **`-0.1972`** | `[-0.1986, -0.1569]` | `0.324` | `0.9840` | `-0.0438%` |
| `e3_link0_ideal_psi065` | `0.65` | `two_exp` | `-0.0854` | `[-0.1921, -0.0854]` | `0.000` | `0.9963` | `-0.0221%` |
| `e3_link0_pr125_psi065` | `0.65` | `two_exp` | `-0.2174` | `[-0.2576, -0.0712]` | `0.000` | `0.9861` | `-0.0195%` |
| `e3_link0_pr400_psi065` | `0.65` | `two_exp` | `-0.2787` | `[-0.2793, -0.0895]` | `0.000` | `0.9934` | `-0.0196%` |

---

## 5. Experiment 4 — Coupled-Path Brownian Invariance & Forcing-Normalized 3-Seed Stochastic Audit

- **Coupled-path Brownian $\Delta t$-invariance (`48xs pr125`, $\sigma = 0.0020$, $t = 4.0$, $\Delta t = 2.5\times 10^{-4}$ vs. $5.0\times 10^{-4}$):** `rel_L2 = 1.89e-4`, `rel_end = 1.05e-5` (`0.78530%` vs. `0.78531%`, `0` spinodal).
- **Forcing-Normalized 3-Seed Stationary `[60, 120]` Ensembles ($\sigma = 0.0040, \psi = 0.65$, all `0` spinodal, Peer Review #20 M5):** Because stochastic heat-release forcing enters the energy equation scaled by $1/(\gamma_{\text{ig}} - 1) = 4$ while local acoustic pressure response per unit energy scales as $\rho\Gamma_{\text{PR}}$, we separate the **forcing-weighted Grüneisen normalization** $\Gamma_w = \langle\Gamma_{\text{PR}}/\Gamma_{\text{ig}}\rangle_{w_f}$ from the **net dynamic real-gas amplification** (`raw / Gamma_w`):

| Ensemble ($\sigma = 0.0040$, `[60, 120]`) | Stationary Mean $\pm$ SD | Raw Ratio vs. Ideal | Forcing $\Gamma_w$ | **Net Dynamic Ratio** | `k0_ac` Range | `p_max` Range |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ideal_s0040` (3 seeds, `n=0, ψ=0.65`) | `1.723 ± 0.081%` | `1.000×` | `1.000×` | `1.000×` | `4.25–8.00%` | `1.20–1.22` |
| `pr125_s0040` (3 seeds, `n=0, ψ=0.65`) | `2.215 ± 0.117%` | `1.286×` (`+28.6%`) | `1.123×` (`+12.3%`) | **`1.146×` (`+14.6%`)** | `4.11–7.72%` | `1.23–1.28` |
| `pr400_s0040` (3 seeds, `n=0, ψ=0.65`) | `2.395 ± 0.126%` | `1.390×` (`+39.0%`) | `1.360×` (`+36.0%`) | **`1.023×` (`+2.3%`)** | `3.27–8.89%` | `1.19–1.24` |
| `pr125_n25_sd11` (`n=0.25, ψ=0.65`) | `2.471%` (`+11.9%` vs. `sd11 n=0`) | — | — | bounded (`0` spinodal) | `7.10%` | `1.25` |
| `pr125_psi025_sd11` (`n=0, ψ=0.25`) | `2.244%` (`+1.6%` vs. `sd11 ψ=0.65`) | — | — | bounded (`0` spinodal) | `11.35%` | `1.23` |

Thus, at high supercritical pressure (`pr400`), `36` of the `39` percentage points of raw RMS increase are simply the $\Gamma_w = 1.360\times$ forcing-normalization factor (only `+2.3%` net dynamic amplification), whereas transcritical `pr125` exhibits a genuine **`+14.6%` net dynamic amplification** (consistent with its weaker bare acoustic margin), and remains tightly bounded across both `n_rxn = 0.25` and `ψ = 0.25` with zero spinodal cells and zero escapes.

![Supercritical pr400 Nonlinear Retuning, Valid Zero-Spinodal Bombs and Forcing-Normalized 3-Seed Stochastic Audit](../results/fig_exp023_retuning_nonlinear_stochastic.png)

---

## 6. Hardening Summary (Peer Review #20) & Next Directions

All 22 findings (`C1–C4`, `M1–M8`, `m1–m10`) from independent read-only Claude Opus 5.5 **Peer Review #20** ([`reviews/peer-review-20-rocket-023.md`](../../reviews/peer-review-20-rocket-023.md)) were hardened:
- **C1–C4:** Retracted `"1R mode takeover"` & `ω = 3.74` after $A_0 = 0$ controls proved the `pr125 n=0.50` base already carries a `28%` `1R` limit cycle; added 5 kernel thermodynamic diagnostic counters proving `0` spinodal/subcritical/clamp events across every valid run while isolating the `1.53–5.34M` spinodal + faceplate-backflow `T_max = 1.915–1.944` breakdown at `pr125 n=0.50`; extended Exp 3A to `t = 40` with complex Matrix-Pencil multi-branch extraction (retracting the beating-contaminated `2.05×` `alpha_env`, replacing it with genuine `+18.8%`/`+26.7%` linear branch gains and `2.33×/3.50×` nonlinear `pr400` quench); added `64xs`/`VL` Exp 2C audits confirming steady-base Hopf flips at `pr125 n=0.25` and `pr400 n=0.50` while flagging `pr125 n=0.50` as unsteady Floquet growth.
- **M1–M8 & m1–m10:** Replaced heuristic `rg_rayleigh_fac` attribution with direct measured 3D linear Rayleigh driving $\alpha_{\text{Ray}}$ and matched flame-position ablations (`x_f = 0.128` / `0.160`); replaced non-resonant 3D `1T→2T` steepening with resonant 1D planar `1L→2L` Thompson $\mathcal{G}_{\text{PR}}$ verification (`≤ 0.018%` error across 4 states); fixed honest `CAV_STD_1825` naming, exact 2D Newton isentropic PR inlet (`≤ 1.3e-14`), 10-config open-bell/baffle/cavity/feed/noise parity (`≤ 3.77e-15`), NULL cavity guards, `noise_spec` cache keys, mean-removed `k0_ac` + separate `p_mean_dc`, `t = 150` `e3_bare_pr125_n25` modal progressions, drift-subtracted two-model $k = 0$ fits incl. $n_{\text{rxn}} > 0$ & $\psi = 0.15$, $\Gamma_w$-normalized Exp 4 stochastic decomposition + `n25`/`psi025` robustness, raw Bessel dispersion errors, `n90 = 13–21`, `Δα`-scoped limiter robustness, and clean overlap-free figures.

**Next Entry (`024`):** Couple a physical passive/active **feed-line accumulator / Pogo suppressor** into Entry `022`'s 11-equation non-isothermal preheating spray combustor to eliminate the $\omega \approx 0.125$ supercritical $k = 0$ chugging instability at $\psi = 0.25$ and reduce the stochastic $k = 0$ resonance floor without sacrificing injector stiffness.
