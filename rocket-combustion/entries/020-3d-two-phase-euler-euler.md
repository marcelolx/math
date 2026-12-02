# Entry 020 — True Dilute Two-Phase Euler–Euler Spray EOS, Finite-Stokes Droplet Drag, Slip-Velocity Runaway & Controlled Quench in the 3D Smooth-Bell Combustor

- **Date:** 2026-12-02 (initial draft `15166a6`; hardened after Peer Review #17)
- **Status:** ✅ Verified (Audited & Hardened — [Peer Review #17](../../reviews/peer-review-17-rocket-020.md))
- **Verification Script:** [`../sim/exp020_3d_two_phase_euler_euler.py`](../sim/exp020_3d_two_phase_euler_euler.py) (with 10-equation C99 RHS/RK2 kernel [`../sim/c_twophase_3d_kernel.c`](../sim/c_twophase_3d_kernel.c) + [`../sim/c_twophase_3d_wrapper.py`](../sim/c_twophase_3d_wrapper.py), compiled cleanly with zero `-Wall -Wextra` warnings and verified to `≤ 4.3e-15` against an independent pure-NumPy RHS re-implementation across 3 geometries)
- **Metrics JSON:** [`../results/exp020_metrics.json`](../results/exp020_metrics.json)

---

## 1. Motivation, Governing Equations & Explicit Modeling Scope

Entry `019` replaced phenomenological Crocco/high-pass/Erlang-4 closures with a conserved 3-species, 2-step finite-rate gas-phase kinetics solver ($L \to V \to P$), but its single-fluid ideal-gas equation of state $p = (\rho_g + \rho_\ell)RT$ let the unvaporized liquid species $L$ exert full ideal-gas partial pressure and assumed zero gas–droplet velocity slip ($\mathbf{u}_\ell \equiv \mathbf{u}_g$). Consequently, Entry `019` could not capture (i) true two-phase sound-speed depression $c_{\text{eq}}/c_g = 1/\sqrt{1 + Z}$, (ii) finite-Stokes acoustic droplet-drag attenuation (Marble 1970; Temkin & Dobbins 1966), or (iii) physical slip-velocity Priem–Heidmann/Ranz–Marshall vaporization driven by $|\mathbf{u}_g - \mathbf{u}_\ell|$.

Entry `020` upgrades the 3D cylindrical compressible Navier–Stokes smooth-bell solver to a **10-equation true dilute two-phase Euler–Euler continuum system**:

**Gas phase (6 conserved variables: $\rho_g, \rho_g u_g, \rho_g v_g, r\rho_g w_g, E_g, \rho_v$):**
$$\partial_t \rho_g + \nabla \cdot (\rho_g \mathbf{u}_g) = \dot{\omega}_{\text{vap}},$$
$$\partial_t (\rho_g \mathbf{u}_g) + \nabla \cdot (\rho_g \mathbf{u}_g \mathbf{u}_g + p \mathbf{I}) = \nabla \cdot \boldsymbol{\tau}_g + \mathbf{F}_d + \dot{\omega}_{\text{vap}}\,\mathbf{u}_\ell,$$
$$\partial_t E_g + \nabla \cdot \big((E_g + p)\mathbf{u}_g\big) = \nabla \cdot (\boldsymbol{\tau}_g \cdot \mathbf{u}_g - \mathbf{q}_g) + Q_c \dot{\omega}_{\text{rxn}} + (c_p T_{\text{in}} - L_v)\dot{\omega}_{\text{vap}} + \mathbf{F}_d \cdot \mathbf{u}_\ell + \tfrac{1}{2}\dot{\omega}_{\text{vap}}|\mathbf{u}_\ell|^2,$$
$$\partial_t \rho_v + \nabla \cdot (\rho_v \mathbf{u}_g) = \nabla \cdot \!\left(\frac{\mu}{\mathrm{Sc}}\,\rho_g \nabla Y_{v,g}\right) + \dot{\omega}_{\text{vap}} - \dot{\omega}_{\text{rxn}},$$
with **true gas-only ideal-gas EOS** (dispersed liquid exerts **zero** partial pressure):
$$p = (\gamma - 1)\!\left(E_g - \tfrac{1}{2}\rho_g|\mathbf{u}_g|^2\right) = \rho_g R T_g, \qquad \gamma = 1.25,\; c_p = 5.0,\; \bar{p} = T_b = 0.80.$$

**Dispersed liquid phase (4 conserved variables: $\rho_\ell, \rho_\ell u_\ell, \rho_\ell v_\ell, r\rho_\ell w_\ell$):**
$$\partial_t \rho_\ell + \nabla \cdot (\rho_\ell \mathbf{u}_\ell) = -\dot{\omega}_{\text{vap}}, \qquad \partial_t (\rho_\ell \mathbf{u}_\ell) + \nabla \cdot (\rho_\ell \mathbf{u}_\ell \mathbf{u}_\ell) = -\mathbf{F}_d - \dot{\omega}_{\text{vap}}\,\mathbf{u}_\ell,$$
evolved with positivity-preserving pressureless Rusanov fluxes, reflective outer-wall and baffle boundaries ($F_{\ell,\text{mass}} = 0$), exact cylindrical centrifugal hoop source $\rho_\ell w_\ell^2/r$, and smooth velocity regularization $\mathbf{u}_\ell = (\mathbf{m}_\ell + \varepsilon_{\ell m}\mathbf{u}_g)/(\rho_\ell + \varepsilon_{\ell m})$ ($\varepsilon_{\ell m} = 10^{-12}$) in the burned tail.

**Exact Action-Reaction Coupling & Interphase Source Energy Cancellation:**
- **Finite-Stokes drag:** $\mathbf{F}_d = \frac{\rho_\ell}{\tau_d}(\mathbf{u}_\ell - \mathbf{u}_g)$, where $\tau_d$ is the droplet momentum relaxation time and $Z = \rho_\ell / \rho_g$ is the local liquid-to-gas mass loading.
- **Physical slip-velocity Ranz–Marshall vaporization & gas-phase Arrhenius combustion:**
  $$\dot{\omega}_{\text{vap}} = k_v \rho_\ell \!\left(\frac{p}{\bar{p}}\right)^{\alpha_p}\!\left(\frac{T_g}{T_b}\right)^{\alpha_T}\!\mathrm{Sh}_{\text{eff}}(|\mathbf{u}_g - \mathbf{u}_\ell|), \qquad \mathrm{Sh}_{\text{eff}} = 1 + \beta_u\!\left(\sqrt{|\mathbf{u}_g - \mathbf{u}_\ell|^2 + \varepsilon_u^2} - \varepsilon_u\right),$$
  $$\dot{\omega}_{\text{rxn}} = A_{\text{rxn}}\,\rho_v \!\left(\frac{p}{\bar{p}}\right)^{n_{\text{rxn}}}\!\exp\!\left[-\theta_a\!\left(\frac{T_b}{T_g} - 1\right)\right], \qquad Q_c = \frac{c_p(T_b - T_{\text{in}})}{Y_{\ell,\text{in}}} + L_v.$$
- **Interphase Source Energy Cancellation vs. Pressureless Spatial Liquid-KE Dissipation (Hardened per Review #17 M5):** Defining $\mathcal{E}_{\text{total}} \equiv E_g + \frac{1}{2}\rho_\ell|\mathbf{u}_\ell|^2 + Q_c \rho_v + (Q_c - L_v + c_p T_{\text{in}})\rho_\ell$, all interphase drag, vaporization, and chemical **sources** cancel identically in $\partial_t \mathcal{E}_{\text{total}}$, with strictly non-negative drag/vaporization viscous heating $\frac{\rho_\ell}{\tau_d}|\mathbf{u}_\ell - \mathbf{u}_g|^2 + \frac{1}{2}\dot{\omega}_{\text{vap}}|\mathbf{u}_\ell - \mathbf{u}_g|^2 \ge 0$. However, because the pressureless liquid continuum evolves $(\rho_\ell, \rho_\ell \mathbf{u}_\ell)$ without an independent liquid-energy equation, the spatial Rusanov flux **destroys** a small amount of liquid kinetic energy on velocity gradients rather than converting it to gas heat (`3.07e-5` on closed random IC; `5.7e-6` per time unit at open equilibrium), while total mass conservation is exact to machine precision (`0.00e+00` closed / `3.17e-15` open wave).

### Explicit Modeling Scope & Baseline Parameters
- **Dilute point-volume spray limit:** Liquid volume fraction $\phi_\ell \ll 1$, monodisperse constant Stokes time $\tau_d$, isothermal liquid sensible enthalpy at $T_{\text{in}} = T_b/\Theta = 0.3333$ with constant latent heat $L_v = 0.12$ ($2.75\%$ of $Q_c = 4.3624$; vapor enters gas with enthalpy $c_p T_{\text{in}}$), no droplet–droplet collisions, and no secondary atomization/breakup.
- **Faceplate injection:** $Y_{\ell,\text{in}} = 0.55$ dispersed liquid + $1 - Y_{\ell,\text{in}} = 0.45$ cold carrier gas ($Z_{\text{in}} = 1.2222$), giving exact equilibrium sound-speed depression $c_{\text{eq}}/c_g = 1/\sqrt{1 + Z_{\text{in}}} = 0.671$ right at the faceplate.
- **Baseline distributed-flame kinetics (`TP_DEF`):** $\Theta = 2.4$, $Y_{\ell,\text{in}} = 0.55$, $L_v = 0.12$, $k_v = 0.35$, $A_{\text{rxn}} = 18.0$, $\theta_a = 5.0$, $n_{\text{rxn}} = 0.6$, $\alpha_p = 0.3$, $\alpha_T = 0.5$, $\varepsilon_u = 0.02$, $\mathrm{Re} = 2000$ (no-slip outer wall unless noted). All reacting 3D runs use axially stretched grids (`x_stretch = 1.5`) across **`32xs` (`32×14×40`), `48xs` (`48×14×40`, plus `n_θ = 60`), and `64xs` (`64×14×40`)** plus radial `nr = 20`.

---

## 2. Independent Peer Review #17 Summary & Hardening Changes

An independent read-only adversarial audit by Claude Opus 5.5 ([`reviews/peer-review-17-rocket-020.md`](../../reviews/peer-review-17-rocket-020.md); independent pure-NumPy RHS verification to `≤ 4.3e-15` across 3 geometries, bit-exact cache/JSON reproduction, and 37 fresh simulations on `15166a6`) returned **Major Revisions** with 3 Critical (`C1–C3`), 5 Moderate (`M1–M5`), and 6 Minor (`m1–m6`) findings. While verifying the 10-equation C99 kernel, analytical Marble benchmark, exact conservation, and **robustness of the controlled bell package (`tau_d = 0.05` on `32xs`/`48xs` and stochastic boundedness)**, it disproved the `32xs`/`48xs` bare-chamber absolute stabilization claims under axial refinement. All 13 items on the revision checklist were hardened in full:

1. **Axial Grid Convergence of Bare `1T` & Richardson Extrapolation (`C1, Items #1–#2`):** Added all five `64xs` bare linear `1T` runs plus `48xs, n_θ = 60` (`+0.0095` vs. `+0.0086`, confirming azimuthal convergence). While bare `1T` at $\tau_d = 0.55$ climbs monotonically across `32xs → 48xs → 64xs` (`-0.0576 → -0.0134 → +0.0007`, Richardson $\alpha_\infty \approx +0.016$), the **Marble-drag differential $\alpha_{1T}(0.05) - \alpha_{1T}(0.55) \approx +0.022$** is grid-converged (`+0.0308 → +0.0220 → +0.0218`). Retracted the claim that finite-Stokes drag alone stabilizes bare `1T`.
2. **`48xs` Bare Nonlinear Bomb Matrix, Re-Based $\beta_u$ Equilibria & Slip-Vaporization Runaway (`C2, M2, M3, Items #3, #6, #7`):** Relaxed matched $\beta_u \in \{10, 25\}$ axisymmetric bases on `48xs` and repeated the full $A_0 = 0.08$ bare `spin_1T` sweep on `48xs`. On `48xs`, Marble drag no longer quenches bare `spin_1T` at $\tau_d = 0.55$ (`3.62%` RMS, slope `-0.0064`), $\tau_d = 5.00$ erupts (`8.12%`, `+0.0117`), and **physical slip-velocity Ranz–Marshall genuinely triggers violent nonlinear runaways** at both $\tau_d = 0.55$ (`beta_u = 10 → 25`: `7.93% → 20.57%` RMS, `p_max = 2.72 p̄`) and $\tau_d = 5.00$ (`beta_u = 10 → 25`: `18.61% → 33.92%` RMS, `428.8%` peak, `p_max = 5.36 p̄`, `T_max = 1.30 T_b`)! Extended `32xs` $\tau_d = 0.05$ to `t = 200` (`30.62%` RMS unsaturated runaway, `p_max = 3.37 p̄`), added `1T`-modal slopes (`12%`/`44%` on `32xs`), excluded `t < 1.0` from dynamic peak slip (`slip_peak_dyn`), and verified that the **controlled 5-baffle + `5.0%` cavity + $\psi = 0.25$ package quenches even fine-mist $\tau_d = 0.05$ bombs on both `32xs` (`0.035%`) and `48xs` (`0.050%`)** and keeps $k_v = 0.15, A_0 = 0.30$ decaying cleanly through `t = 200` (`0.53%`).
3. **Grid-Dependent High-Rayleigh Window & Controlled Perturbations (`C3, Item #4`):** Ran `n_rxn = 1.2, alpha_p = 0.5` across `32xs`, `48xs` (plus `t = 1000` for $\tau_d = 1.50, 5.00$), and `64xs`, disclosing its absence on `32xs` and strong amplification on `64xs` (`88.6%` at $\tau_d = 0.05$, `11.7%` growing at $\tau_d = 5.00$), confirmed $\tau_d = 1.50$ decays to `1.87e-13` at `t = 1000`, and verified controlled $A_0 = 10^{-3}$ `1L` linear perturbations from converged `48xs` bases (`α = -0.047, -0.054, -0.041`).
4. **Matched $A_0 = 0$ Reference Subtraction for Baffled Cavities & `w1R = 3.16` Check (`M1, Item #5`):** Subtracted matched $A_0 = 0$ baffled references from every baffled/cavity linear run, revealing true `48xs` `cavTP(w1R = 3.50)` `1R` damping of **`α_pk = -0.1787` (`750×` attenuation)** vs. degraded **`-0.1461` (`176×`)** when retuned down to bare `w1R = 3.16`; disclosed `+10%` `w1L` detuning (`1.8014` vs. `48xs` `1.634`).
5. **Axis Viscous Stress Fix, Marble Refinement, Open Energy Budget, Local $\sigma$-Exponents & Prose Sync (`M4, M5, m1–m5, Items #8–#13`):** Fixed radial viscous shear to exact $\tau_{r\theta} = \mu r\,\partial_r(w/r)$ in `c_twophase_3d_kernel.c` (rigid-rotation torque drops from `-0.444 μΩ` to **`1.57e-16`–`2.36e-14`** across `nr = 8..64`, shifting `Re = 2000` 3D `1T` by only `8.4e-6`), added `nr = 14/20/28` Marble `1R` refinement (`0.0102 → 0.0048 → 0.0025`), documented pressureless Rusanov liquid-KE loss honestly (`M5`), added `48xs` (`1.36%`) and `σ = 0.004` (`2.97%`) fine-mist stochastic stress checks + local $\sigma$-exponents (`1.94 / 2.18`), and fixed all six `m3` prose/JSON discrepancies.

---

## 3. Experiment 1 — Exact Conservation, Rigid-Rotation Viscous Check, Marble Benchmark & Grid-Dependent High-Rayleigh Window

### 3.1 10-Equation Conservation, Rigid-Body Rotation & Zero-Drift Equilibrium
- **Closed wavy reacting bell (`12×8×16`, random 3D IC, `tau_d = 0.40, beta_u = 5.0`, `dt = 2e-3, 1e-3, 5e-4`, `t = 0.4`):** Total mass drift **`0.00e+00`** (`< 1e-16`), inviscid total angular momentum drift **`1.73e-18`–`8.67e-18`**, `min_species = 5.79e-4 > 0`. Total energy $\mathcal{E}_{\text{total}}$ drops by a $\Delta t$-independent `3.07e-5` solely because pressureless Rusanov spatial fluxes destroy liquid kinetic energy on rough velocity gradients without converting it to heat.
- **Exact interphase-source energy conservation (`uniform_slip_box`, straight periodic cylinder, `u_g = +0.15, u_l = -0.10`, reacting + drag + slip, `t = 0.4`):** Total mass error `3.77e-16`–`1.01e-15`, and $\mathcal{E}_{\text{total}}$ converges at **exact second order $O(\Delta t^2)$**: `8.52e-9` (`dt = 4e-3`) $\to$ `2.20e-9` (`dt = 2e-3`, `3.87×`) $\to$ `5.58e-10` (`dt = 1e-3`, `3.94×`).
- **Exact rigid-body rotation viscous test ($w = \Omega r$, $\Omega = 1.3, \mu = 0.01$, `m1` hardened):** With $\tau_{r\theta} = \mu r\,\partial_r(w/r)$ using exact cell centroids `r_bar`, maximum viscous torque and total viscous RHS residual vanish to machine precision across all radial grids: `nr = 8` (`1.57e-16` / `2.05e-16`), `nr = 16` (`4.84e-16` / `6.29e-16`), `nr = 32` (`3.30e-15` / `4.29e-15`), `nr = 64` (`2.36e-14` / `3.06e-14`).
- **Open-domain flux budget & equilibrium drift (`32xs`, $\tau_d = 0.55$, $\mathrm{Re} = 2000$, no-slip):**
  - Unperturbed equilibrium (`t = 40`): `max|dp/p_bar| = 3.83e-11`, `final_rhs_max = 1.19e-12` (axisymmetric base residual `4.53e-11`), open mass-budget error **`1.97e-12`**. The tracked open energy flux exhibits a steady `5.7e-6` per time unit leak (`2.26e-4` over `t = 40`, `rel_E_err = 8.12e-6`) due to pressureless Rusanov liquid-KE dissipation and boundary liquid-KE flux inconsistency; total mass conservation remains exact (`3.17e-15` on the active `A_0 = 0.03` `spin_1T` wave, `rel_E_err = 2.64e-6`).

### 3.2 Exact Marble (1970) / Temkin–Dobbins (1966) Analytical Cubic Dispersion Benchmark
For a quiescent inviscid two-phase gas ($Z = \rho_\ell/\rho_g = 0.35$, $k_v = A_{\text{rxn}} = 0$, $c_g = 1.0$) in a closed 3D disk (`4×14×40`, $A_0 = 10^{-4}$), linear acoustic modes $k \in \{s_{11} = 1.8412\,(1T),\; s_{02} = 3.8317\,(1R)\}$ satisfy $\lambda^3 + \frac{1 + Z}{\tau_d}\lambda^2 + k^2 c_g^2 \lambda + \frac{k^2 c_g^2}{\tau_d} = 0$. Subtracting the single-phase ($Z = 0$) grid numerical damping ($\alpha_{\text{base},1T} = -0.00787$, $\alpha_{\text{base},1R} = -0.05063$) yields frequency errors of **`0.00%–0.36%`** and drag-damping errors of **`0.00002–0.0102`**:

| Mode | $Z$ | $\tau_d$ | $\mathrm{St} = \omega\tau_d$ | Exact $(\alpha_{\text{ex}}, \omega_{\text{ex}})$ | 3D PDE $(\Delta\alpha_{\text{drag}}, \omega_{\text{num}})$ | $\Delta\alpha$ Error | $\omega$ Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1T` | 0.00 | — | 0.00 | `( 0.0000, 1.8412)` | `( 0.0000, 1.8415)` | `+0.0000` | `0.02%` |
| `1T` | 0.35 | 0.05 | 0.08 | `(-0.0162, 1.5855)` | `(-0.0145, 1.5855)` | `+0.0018` | **`0.00%`** |
| `1T` | 0.35 | 0.25 | 0.40 | `(-0.0768, 1.6058)` | `(-0.0753, 1.6052)` | `+0.0015` | `0.04%` |
| `1T` | 0.35 | 0.55 | 0.92 | `(-0.1317, 1.6720)` | `(-0.1281, 1.6758)` | `+0.0036` | `0.23%` |
| `1T` | 0.35 | 1.50 | 2.70 | `(-0.1021, 1.7993)` | `(-0.1018, 1.7990)` | `+0.0003` | `0.02%` |
| `1T` | 0.35 | 5.00 | 9.19 | `(-0.0346, 1.8371)` | `(-0.0346, 1.8372)` | `-0.0000` | `0.01%` |
| `1R` | 0.00 | — | 0.00 | `( 0.0000, 3.8317)` | `( 0.0000, 3.8457)` | `+0.0000` | `0.37%` |
| `1R` | 0.35 | 0.05 | 0.17 | `(-0.0698, 3.3056)` | `(-0.0596, 3.3146)` | `+0.0102`* | `0.27%` |
| `1R` | 0.35 | 0.25 | 0.87 | `(-0.2681, 3.4645)` | `(-0.2676, 3.4708)` | `+0.0005` | `0.18%` |
| `1R` | 0.35 | 0.55 | 2.03 | `(-0.2528, 3.6923)` | `(-0.2559, 3.6842)` | `-0.0031` | `0.22%` |
| `1R` | 0.35 | 1.50 | 5.72 | `(-0.1132, 3.8101)` | `(-0.1156, 3.8185)` | `-0.0025` | `0.22%` |
| `1R` | 0.35 | 5.00 | 19.15 | `(-0.0349, 3.8297)` | `(-0.0350, 3.8434)` | `-0.0001` | `0.36%` |

*\*Spatial refinement of the worst point (`1R, tau_d = 0.05`, `m2`) proves the `+0.0102` residual is strictly spatial HLLC discretization error, converging cleanly at second order: **`+0.01015` (`nr=14, nth=40`, `err_w=0.27%`) $\to$ `+0.00484` (`nr=20, nth=40`, `err_w=0.14%`) $\to$ `+0.00251` (`nr=28, nth=56`, `err_w=0.07%`)**.*

### 3.3 Flame-Resolved Reacting Bases & Grid-Dependent High-Rayleigh Marble-Drag Window (`C3`)
All baseline (`n_rxn = 0.6, alpha_p = 0.3`) axisymmetric smooth-bell bases converged cleanly (`rhs_max = 1.0e-11`–`1.2e-9` across `32xs`, `48xs`, `64xs` [with `64xs, tau_d = 0.05` decaying slowly to `8.8e-7` at `t = 1200`], `nr = 20`, free-slip, and matched $\beta_u \in \{10, 25\}$ bases), with tight axial flame-centroid convergence ($x_f = 0.313 \to 0.316 \to 0.317$ across `32xs → 48xs → 64xs` at $\tau_d = 0.55$), baseline burnout $Y_{\ell,\text{end}} \le 0.0029$, $T_{\text{core,end}} = 0.796\text{--}0.797$ (slow-vaporization $k_v = 0.15$ retains partial burnout $Y_{\ell,\text{end}} = 0.0375$, $T_{\text{core,end}} = 0.778$), and exact near-faceplate two-phase sound-speed depression ($c_{g,0} = 0.648 \to c_{\text{eq},0} = 0.456$).

**Grid Dependence of the High-Rayleigh (`n_rxn = 1.2, alpha_p = 0.5`) Longitudinal Window (`C3`):** Testing all 5 $\tau_d$ across `32xs`, `48xs`, and `64xs` (Figure 1C) reveals strong axial grid sensitivity:

| Grid ($t = 350$) | $\tau_d = 0.05$ | $\tau_d = 0.20$ | $\tau_d = 0.55$ | $\tau_d = 1.50$ | $\tau_d = 5.00$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`32xs`** (no window) | stable `1.8e-8` (`-0.046`) | stable `1.9e-13` (`-0.070`) | stable `1.8e-13` (`-0.080`) | stable `7.3e-11` (`-0.063`) | stable `1.6e-8` (`-0.041`) |
| **`48xs`** | unstable `11.9`, ptp `40.1%` | stable `1.8e-8` (`-0.045`) | stable `9.1e-10` (`-0.053`) | stable `4.3e-6` (`-0.024`)* | growing `0.125`, ptp `0.55%`* |
| **`64xs`** | unstable `59.7`, ptp `88.6%` | stable `2.6e-8` (`-0.045`) | stable `5.6e-10` (`-0.055`) | stable `3.5e-5` (`-0.021`) | growing `2.12`, ptp `11.8%` |

*\*At $t = 1000$ on `48xs`, $\tau_d = 1.50$ converges to **`1.87e-13`** (confirming stability), while $\tau_d = 5.00$ keeps growing slowly (`rhs = 0.214`, ptp `1.10%`, slope `+0.0010`). Controlled $A_0 = 10^{-3}$ `1L` perturbations launched from the converged `48xs` bases confirm clean linear decay inside the window: $\tau_d = 0.20$ (`α = -0.0470`), $\tau_d = 0.55$ (`-0.0538`), $\tau_d = 1.50$ (`-0.0411`). Note that while the non-monotonic Marble-drag ordering (`0.55` maximally damped vs. `0.05` and `5.00` least damped) holds on ALL three grids, the two-sided stability window disappears on `32xs` due to axial numerical dissipation and its unstable edge amplitudes (`40.1% → 88.6%` and `0.55% → 11.8%`) are not converged between `48xs` and `64xs`.*

![Marble-Temkin-Dobbins Analytical Benchmark and Grid-Dependent High-Rayleigh Drag Window](../results/exp020_marble_drag_bases.png)

---

## 4. Experiment 2 — 3D Bare `1T` Axial Convergence (`32xs → 48xs → 64xs`) & Floor-Subtracted Cavity Damping

### 4.1 Axial & Azimuthal Convergence of Bare `1T` (`C1`) and Two-Phase Frequency Shifts

| Grid & Mode | $\tau_d = 0.05$ | $\tau_d = 0.20$ | $\tau_d = 0.55$ | $\tau_d = 1.50$ | $\tau_d = 5.00$ | Drag Shift $\alpha(0.05) - \alpha(0.55)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Bare `32xs` `1T` | `-0.0268 ± 0.0013` (`1.683`) | `-0.0409 ± 0.0010` (`1.687`) | `-0.0576 ± 0.0009` (`1.704`) | `-0.0492 ± 0.0008` (`1.734`) | `-0.0528 ± 0.0030` (`1.747`) | `+0.0308` |
| Bare `48xs` `1T` | `+0.0086 ± 0.0010` (`1.675`) | — | `-0.0134 ± 0.0009` (`1.693`) | — | `-0.0070 ± 0.0003` (`1.727`) | **`+0.0220`** |
| Bare `48xs` (`n_θ=60`) `1T` | `+0.0095 ± 0.0010` (`1.674`) | — | `-0.0124 ± 0.0009` (`1.692`) | — | — | **`+0.0219`** |
| **Bare `64xs` `1T`** | **`+0.0225 ± 0.0011`** (`1.686`) | **`+0.0125 ± 0.0011`** (`1.689`) | **`+0.0007 ± 0.0009`** (`1.703`) | **`+0.0001 ± 0.0006`** (`1.724`) | **`+0.0100 ± 0.0003`** (`1.737`) | **`+0.0218`** |
| **3-Grid Richardson $\alpha_\infty$** | `+0.0447` ($p_{\text{eff}}=1.69$) | — | **`+0.0161`** ($p_{\text{eff}}=2.26$) | — | `+0.0342` ($p_{\text{eff}}=1.84$) | **`≈ +0.022`** |
| Bare `48xs` `1R` | `-0.0250 ± 0.0081` (`3.019`) | — | `-0.1165 ± 0.0153` (`3.160`) | — | `-0.0664 ± 0.0083` (`3.275`) | `+0.0915` |
| Bare `48xs` `1L` | `-0.0852 ± 0.0016` (`1.623`) | — | `-0.0892 ± 0.0026` (`1.634`) | — | `-0.0857 ± 0.0035` (`1.643`) | `+0.0040` |

**Key Linear Findings (Hardened per `C1`):**
1. **Robust Marble-Drag Shift (`Δα ≈ -0.022`), Non-Converged Bare Sign:** Azimuthal resolution is converged (`n_θ = 40 → 60` shifts `1T` by `≤ 0.001`), whereas axial refinement monotonically lifts bare `1T` across `32xs → 48xs → 64xs` (`p_eff = 1.69–2.26`). On `64xs`, bare `1T` at $\tau_d = 0.55$ reaches `+0.0007 ± 0.0009` (Richardson $\alpha_\infty \approx +0.016$), proving that **finite-Stokes Marble drag does NOT stabilize the bare chamber by itself**. The robust continuum physics law is the **relative drag damping increment**: optimal Stokes drag ($\tau_d \approx 0.55\text{--}1.50$) lowers bare `1T` growth by **`Δα ≈ -0.022`** relative to fine mist ($\tau_d = 0.05$) and **`Δα ≈ -0.009`** relative to coarse spray ($\tau_d = 5.00$), while boosting `48xs` `1R` damping `4.7×`.
2. **Monotonic Two-Phase Frequency Shifts (`48xs` / `64xs`):** From $\tau_d = 0.05 \to 5.00$, eigenfrequencies rise monotonically as droplets decouple from acoustic waves: `48xs` $\omega_{1T}: 1.675 \to 1.693 \to 1.727$ (`-9.0%` to `-6.2%` below burned $s_{11} = 1.841$; `64xs`: `1.686 → 1.703 → 1.737`), $\omega_{1R}: 3.019 \to 3.160 \to 3.275$ (`-21.2%` to `-14.5%` below $s_{02} = 3.832$), and $\omega_{1L}: 1.623 \to 1.634 \to 1.643$ (`-22%` below $\pi/L_a = 2.094$). Radial/wall checks on `32xs` ($\tau_d = 0.55$): `nr = 20` gives `1T = -0.0371` (`1.711`), free-slip gives `1T = -0.0464` (`1.647`).

### 4.2 Matched $A_0 = 0$ Floor-Subtracted Baffle & Cavity Damping (`M1`)
Subtracting matched $A_0 = 0$ baffled reference runs (identical cavities, base, and time grid) removes the benign `m = 0` static baffle wake (`1.3–1.6e-6` on `32xs`, `3.1–3.3e-6` on `48xs`; `1T` floor `< 1e-16` by 5-fold symmetry) and exposes the true linear cavity performance at $\tau_d = 0.55$:

| Config (`τ_d = 0.55`) | Grid | `1T` Raw / Sub $\alpha_{\text{pk}}$ | `1T` Sub Att. | `1R` Raw $\alpha_{\text{pk}}$ | `1R` Static Floor | **`1R` Sub $\alpha_{\text{pk}}$** | **`1R` Sub Att.** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bare | `32xs` | `-0.0572` / `-0.0572` | `6.4×` | `-0.1938` | `0` | `-0.1938` | `547×` |
| Baffles only (`0%` cav) | `32xs` | `-0.1204` / `-0.1204` | `44.0×` | `-0.1093` | `1.31e-6` | `-0.1895` | `887×` |
| Entry-019 `5%` (`cavE19`) | `32xs` | `-0.1027` / `-0.1027` | `43.1×` | `-0.1059` | `1.56e-6` | `-0.1628` | `327×` |
| `cavTP` (`w1R = 3.50`) | `32xs` | `-0.1020` / `-0.1020` | `42.7×` | `-0.1179` | `1.36e-6` | `-0.1874` | `1060×` |
| Bare | `48xs` | `-0.0144` / `-0.0144` | `1.8×` | `-0.1307` | `0` | `-0.1307` | `72.7×` |
| **`cavTP` (`w1R = 3.50`)** | **`48xs`** | **`-0.0883`** / **`-0.0883`** | **`84.7×`** | `-0.0911` | `3.14e-6` | **`-0.1787`** | **`750×`** |
| `cavTP316` (`w1R = 3.16`) | `48xs` | — | — | `-0.0843` | `3.25e-6` | `-0.1461` | `176×` |

Two subtle cavity lessons follow directly from `M1` & `m5`: (i) on `48xs`, `cavTP` (`w1T = 1.7041, w1R = 3.5000, w1L = 1.8014`—note `w1L` sits `+10%` above the `48xs` `1L` frequency `1.634`) boosts `1T` envelope damping **`6.1×`** (`84.7×` attenuation) and achieves a true floor-subtracted `1R` attenuation of **`750×`** (`-0.1787`), whereas lowering `w1R` to the bare `48xs` frequency `3.16` *reduces* `1R` damping to `-0.1461` (`176×`) because the coupled Helmholtz cavity shifts the radial eigenmode upward; (ii) on `32xs`, adding `5%` cavities slightly reduces sliding-peak `1T` envelope slope vs. baffles alone (`-0.1204 → -0.1020`) due to resonant coupled-mode splitting (`t ≈ 12` beat node), while maintaining `~43×` total attenuation.

---

## 5. Experiment 3 — `48xs` Slip-Velocity Ranz–Marshall Runaway vs. Full Controlled Bomb Quench (`C2, M2, M3`)

### 5.1 Bare Smooth Bell ($A_0 = 0.08$ `spin_1T`, $t = 100$): `32xs` Artifact vs. `48xs` Re-Based Slip Runaway
To remove base-flow confounding (`M2`), all `48xs` $\beta_u > 0$ runs start from matched $\beta_u$-relaxed axisymmetric equilibria, and `32xs` reports pure `1T`-modal energy slopes alongside total $E_{\text{PE}}$ slopes; dynamic peak slip (`slip_peak_dyn`) excludes $t < 1.0$ to remove the $t = 0$ IC slip artifact (`M3`):

| Bare `spin_1T` ($A_0 = 0.08$) | Grid | $\tau_d$ | $\beta_u$ | Tail RMS | Tail Peak | $E_{\text{PE}}$ Slope | `1T`-Modal Slope | $p_{\max}/\bar{p}$ | $T_{\max}/T_b$ | Dyn. Peak Slip ($t \ge 1$) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `32xs` (`t = 100`) | `32xs` | 0.05 | 0 | `9.72%` | `42.8%` | `+0.0274` | `+0.0271` | `1.49` | `1.04` | `0.0141` | Unsaturated runaway* |
| `32xs` (`t = 200` ext.) | `32xs` | 0.05 | 0 | **`30.62%`** | **`230.9%`** | `+0.0196` | — | **`3.37`** | `1.16` | — | Unsaturated runaway (`t=200`) |
| `32xs` (`t = 100`) | `32xs` | 0.55 | `0 → 25` | `0.08→0.20%` | `0.46→0.98%` | `-0.118→-0.096` | **`-0.118→-0.103`** (`-12%`) | `1.20→1.22` | `1.02→1.03` | `0.045→0.048` | `32xs` numerical quench |
| `32xs` (`t = 100`) | `32xs` | 5.00 | `0 → 25` | `0.13→0.13%` | `0.66→0.51%` | `-0.122→-0.075` | **`-0.122→-0.068`** (`-44%`) | `1.19→1.25` | `1.03→1.04` | `0.089→0.103` | `32xs` numerical quench |
| **`48xs` bare** | **`48xs`** | **0.05** | **0** | **`22.31%`** | **`143.0%`** | **`+0.0357`** | `+0.0339` | **`2.50`** | `1.10` | `0.0385` | **Runaway (unsaturated)** |
| **`48xs` bare** | **`48xs`** | **0.55** | **0** | **`3.62%`** | `11.2%` | **`-0.0064`** | `-0.0064` | `1.22` | `1.02` | `0.0451` | **Near-neutral (NOT quenched)** |
| **`48xs` bare (re-based)** | **`48xs`** | **0.55** | **10** | **`7.93%`** | `27.7%` | **`+0.0137`** | `+0.0136` | `1.35` | `1.04` | `0.1048` | **Slip-triggered growth!** |
| **`48xs` bare (re-based)** | **`48xs`** | **0.55** | **25** | **`20.57%`** | **`164.2%`** | **`+0.0491`** | `+0.0471` | **`2.72`** | `1.19` | `0.3597` | **Violent slip runaway!** |
| **`48xs` bare** | **`48xs`** | **5.00** | **0** | **`8.12%`** | `27.4%` | **`+0.0117`** | `+0.0117` | `1.35` | `1.05` | `0.1454` | **Erupting!** |
| **`48xs` bare (re-based)** | **`48xs`** | **5.00** | **10** | **`18.61%`** | **`132.0%`** | **`+0.0401`** | `+0.0383` | **`2.39`** | `1.16` | `0.4139` | **Slip runaway!** |
| **`48xs` bare (re-based)** | **`48xs`** | **5.00** | **25** | **`33.92%`** | **`428.8%`** | **`+0.0450`** | `+0.0399` | **`5.36`** | **`1.30`** | **`0.6973`** | **Extreme ballistic runaway!** |

**Critical Physical Insight (`C2` Hardened):** On the flame-resolved `48xs` grid (Figure 2C), the `32xs` "Marble-drag quench / Ranz–Marshall without triggering" result was masked by `~0.04` of axial numerical dissipation. Once resolved on `48xs`: (i) non-monotonic Marble-drag ordering survives ($\tau_d = 0.55$ is the least unstable at $\beta_u = 0$: `3.62%`, slope `-0.0064`, vs. `22.31%` at $\tau_d = 0.05$ and `8.12%` at $\tau_d = 5.00$), **but** it separates near-neutral persistence from violent runaway rather than quenching the bare chamber; and (ii) **physical slip-velocity Ranz–Marshall vaporization (`beta_u = 10, 25`) genuinely triggers violent transverse `1T` runaways** at both optimal ($\tau_d = 0.55$: `7.93% → 20.57%`) and coarse ballistic ($\tau_d = 5.00$: `18.61% → 33.92%`, `p_max = 5.36 p̄`, dynamic slip `0.697`) droplet sizes!

### 5.2 Full Controlled-Bell Bomb Suite (`5.0%` Cavities + 5 No-Slip Baffles + Feed $\psi = 0.25$, $\beta_u = 10$)

| Controlled Case ($\psi = 0.25$) | Grid | $\tau_d$ | $A_0$ | $t_{\text{end}}$ | Tail RMS | Dynamic AC RMS | Mean $\Delta\bar{p}/\bar{p}$ | Tail Peak | $E_{\text{PE}}$ Slope | Final $\max|\mathrm{RHS}/V|$ | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `spin_1T`, `stand_1T`, `2T`, `1R`, `1L` | `32xs` | 0.55 | 0.08 | 100 | `0.032–0.036%` | `0.030–0.033%` | `-0.012%` | `0.56%` | `~0`* | `8.2e-7`–`3.8e-5` | **Quenched** (static floor) |
| `bulk_k0` | `32xs` | 0.55 | 0.08 | 100 | `0.068%` | `0.067%` | `-0.013%` | `1.17%` | `-0.0129` | `1.0e-4` | **Quenched** |
| **`spin_1T` (fine mist!)** | **`32xs`** | **0.05** | **0.08** | **100** | **`0.035%`** | `0.026%` | `-0.024%` | `0.56%` | `-0.0021` | `9.0e-5` | **Quenched** (static floor) |
| **`spin_1T` (fine mist!)** | **`48xs`** | **0.05** | **0.08** | **100** | **`0.050%`** | `0.043%` | `-0.026%` | `0.65%` | `+0.0017`* | `1.2e-3` | **Quenched (`48xs` verified)** |
| **`spin_1T`** | **`48xs`** | **0.55** | **0.08** | **100** | **`0.057%`** | `0.054%` | `-0.019%` | `0.69%` | `-0.0244` | `2.5e-3` | **Quenched (`48xs` verified)** |
| **`bulk_k0`** | **`48xs`** | **0.55** | **0.08** | **100** | **`0.375%`** | `0.369%` | `-0.067%` | `1.26%` | `-0.0560` | `2.8e-2` | **Decaying cleanly (`48xs`)** |
| `bulk_k0` ($k_v = 0.35$) | `32xs` | 0.55 | 0.30 | 100 | `0.317%` | `0.299%` | `+0.106%` | `1.67%` | `-0.1115` | `5.3e-3` | **Quenched (`100×` drop)** |
| `bulk_k0` ($k_v = 0.15$) | `32xs` | 0.55 | 0.30 | 100 | `2.259%` | `1.984%` | `+1.080%` | `4.53%` | `-0.0814` | `1.0e-1` | **Decaying cleanly** |
| **`bulk_k0` ($k_v = 0.15$, ext.)** | **`32xs`** | **0.55** | **0.30** | **200** | **`0.529%`** | `0.493%` | `-0.193%` | `1.74%` | **`-0.0435`** | `1.8e-2` | **Confirmed no fold (`t=200`)** |

*\*Controlled `p_rms = 0.032–0.057%` with `final_rhs_max = 8.2e-7`–`2.5e-3` is the benign 3D static mean shift of 5 no-slip baffles + $\beta_u = 10$ relative to the unbaffled $\beta_u = 0$ axisymmetric reference $p_b$.*

![3D Bare 1T Convergence, Floor-Subtracted Cavity Damping and 48xs Bare Slip Runaway vs Control Quench](../results/exp020_stokes_bell_slip_audit.png)

---

## 6. Experiment 4 — Coupled-Path Brownian $\Delta t$-Invariance & Controlled Stochastic Audit (`M4, m4`)

All stochastic runs use the full controlled smooth bell (`5` no-slip baffles + `5.0%` `cavTP` + nonlinear check-valve feed $\psi = 0.25$ + $\beta_u = 10$) under 6-mode broadband flame forcing (geometric axial projection ratio `1L/k0 = 1.16`):
1. **Coupled-path Brownian $\Delta t$-invariance (`dt_f = 8e-4` vs. `dt_c = 1.6e-3`, $t = 12$, $\sigma = 0.0020$, $\tau_d = 0.55$, Figure 3A):** `rel_E_diff = 5.04e-4`, `rel_p_rms_diff = 2.80e-4` ($E_{\text{PE}}(12) = 7.1264\times 10^{-5}$ vs. $7.1264\times 10^{-5}$).
2. **Controlled 4-seed stochastic ensemble (`32xs`, $\sigma = 0.0020$, $t = 120$) + `48xs` & $\sigma = 0.0040$ fine-mist stress checks (Figure 3B):**
   - `32xs`, $\tau_d = 0.05$: `p_rms = 1.277% ± 0.075%`, `E_pe = 5.14e-5`, 11-mode completeness `62.0%` (`k0 = 23.1%`, `1T = 13.2%`, `1L = 3.9%`); stationary/bounded across all 4 seeds (individual tail slopes range `-0.0042` to `+0.0092` consistent with finite-window stationary fluctuations).
   - `32xs`, $\tau_d = 0.55$: `p_rms = 1.271% ± 0.102%`, `E_pe = 5.18e-5`, 11-mode completeness `63.5%` (`k0 = 23.2%`, `1T = 15.6%`, `1L = 4.4%`), zero $k = 0$ escape.
   - **`48xs` stress check (`tau_d = 0.05`, `seed = 101`, $\sigma = 0.0020$, $t = 120$):** Stationary and bounded at **`p_rms = 1.36%`** (`ac = 1.35%`, `peak = 10.9%`, `slope_E = -0.0043`, `1T = 26%`, `T_max = 1.15 T_b`, only `+7%` above `32xs`'s `1.27%`).
   - **High-forcing stress check (`32xs`, `tau_d = 0.05`, `seed = 505`, $\sigma = 0.0040$, $t = 120$):** Bounded at **`p_rms = 2.97%`** (`peak = 18.4%`, `k0 = 38%`, `T_max = 1.27 T_b`, zero runaway).
3. **Same-seed $\sigma$-scaling (`32xs`, `seed = 101`, $\tau_d = 0.55$, $\sigma \in \{0.0005, 0.0020, 0.0040\}$, Figure 3C, hardened per `M4`):** `p_rms = 0.3335% → 1.2782% → 2.7151%`, `E_pe = 3.482e-6 → 5.103e-5 → 2.308e-4`. While the 3-point fit gives `2.005`, the **local exponents** are **`1.94`** ($\sigma: 0.0005 \to 0.0020$) and **`2.18`** ($\sigma: 0.0020 \to 0.0040$), where `peak |p'|` reaches `20.0%` and `T_max = 1.29 T_b`—demonstrating **near-quadratic forced response becoming weakly nonlinear at $\sigma = 0.004$**, with zero stochastic escape.

![Coupled Brownian dt-Invariance, Controlled Stochastic Response and Local Sigma-Scaling](../results/exp020_twophase_stochastic.png)

---

## 7. Hardened Conclusions, Law #23 & Next Frontier

1. **10-Equation Dilute Two-Phase Euler–Euler C99 Solver Independently Verified:** Independent pure-NumPy RHS re-implementation matches all 10 equations to `≤ 4.3e-15` across 3 geometries; rigid-body rotation viscous torque is exact (`1.6e-16`–`2.4e-14`); closed/open mass conservation (`0` / `3.2e-15`), exact $O(\Delta t^2)$ uniform interphase-source energy conservation, and Marble–Temkin–Dobbins `1T`/`1R` analytical cubic dispersion (`0.00%–0.36%` frequency error, `0.00002–0.0102` $\Delta\alpha_{\text{drag}}$ error converging `0.0102 → 0.0048 → 0.0025` across `nr = 14/20/28`) all pass. Pressureless Rusanov spatial fluxes dissipate liquid KE (`3.1e-5` closed, `5.7e-6/t` open equilibrium).
2. **Verified Law #23 — Finite-Stokes Marble-Drag Differential, Bare Slip-Vaporization Runaway & Robust Control-Package Quench:**
   - **Relative Marble-drag damping is grid-robust (`Δα_1T ≈ -0.022`, `4.7×` `1R` boost), NOT a standalone bare-chamber stabilizer:** Across `32xs → 48xs → 64xs`, optimal Stokes droplets ($\tau_d \approx 0.55\text{--}1.50$) robustly lower bare `1T` growth by `Δα ≈ -0.022` relative to fine mist ($\tau_d = 0.05$) and shift eigenfrequencies monotonically upward ($\omega_{1T}: 1.675 \to 1.727$, $\omega_{1R}: 3.019 \to 3.275$), but `64xs` bare `1T` remains neutral/unstable (`+0.0007` at $\tau_d = 0.55$, Richardson $\alpha_\infty \approx +0.016$), and the High-Rayleigh (`n_rxn = 1.2`) longitudinal window is resolution-dependent (absent on `32xs`, amplified on `64xs`).
   - **True finite-Stokes slip-velocity Ranz–Marshall triggers violent bare-chamber runaways on `48xs`:** Once axially resolved (`48xs`, re-based $\beta_u$ equilibria), bare `spin_1T` ($A_0 = 0.08$) fails to quench even at $\tau_d = 0.55, \beta_u = 0$ (`3.62%`), erupts at $\tau_d = 5.00, \beta_u = 0$ (`8.12%`), and under slip-velocity vaporization ($\beta_u = 10, 25$) runs away violently at BOTH $\tau_d = 0.55$ (`20.57%`, `p_max = 2.72 p̄`) and coarse ballistic $\tau_d = 5.00$ (`33.92%` RMS, `428.8%` peak, `p_max = 5.36 p̄`, `T_max = 1.30 T_b`, dynamic slip `0.697`).
   - **The 5-baffle + `5.0%` cavity + $\psi = 0.25$ feed package remains robust across the entire two-phase Stokes spectrum:** Floor-subtracted `48xs` damping reaches `84.7×` on `1T` and `750×` on `1R` (`w1R = 3.50`, outperforming bare-frequency retuning `3.16` at `176×`); all nonlinear bombs—including fine-mist $\tau_d = 0.05$ on `48xs` (`0.050%`) and slow-vaporization $k_v = 0.15, A_0 = 0.30$ to `t = 200` (`0.53%`)—quench cleanly; and controlled stochastic forcing remains bounded across `32xs` (`1.27–1.28%`), `48xs` (`1.36%`), and $\sigma = 0.004$ (`2.97%`, local scaling slopes `1.94 / 2.18`).
3. **Next Physical Frontier (Entry `021`):** Polydisperse multi-bin droplet size distributions with Weber-number secondary acoustic breakup (testing whether slip-induced droplet shattering dynamically shifts coarse $\tau_d = 5.00$ sprays into the Marble-drag band or toward fine-mist instability) plus non-isothermal droplet heating and real-gas supercritical EOS.
