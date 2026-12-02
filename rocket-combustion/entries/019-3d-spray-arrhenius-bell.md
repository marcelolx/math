# Entry 019 — Conserved 3-Species 2-Step Finite-Rate Gas-Phase Kinetics in the 3D Transonic Bell: Axial Flame-Resolution Audit, Complete-Burnout DC-Blocking, Fast vs. Slow Vaporization $k = 0$ Scope, Retuning & Stochastic Audit

- **Date:** 2026-12-02 (initial draft 2026-11-30 `bdf8b3a`; hardened after Peer Review #16)
- **Status:** ✅ Verified (Audited & Hardened — [Peer Review #16](../../reviews/peer-review-16-rocket-019.md))
- **Verification Script:** `../sim/exp019_3d_spray_arrhenius_bell.py` (with C99 RHS/RK2 accelerator `../sim/c_spray_3d_kernel.c` + `../sim/c_spray_3d_wrapper.py`, verified to `1.9e-16`–`4.4e-16` relative energy parity against pure NumPy)
- **Metrics JSON:** [`../results/exp019_metrics.json`](../results/exp019_metrics.json)

---

## 1. Motivation, Governing Equations & Explicit Modeling Scope

In Entries `014`–`018`, combustion dynamics rested on three phenomenological closures: (i) an ad-hoc high-pass filter $\omega_{\text{hp}} = 0.50$ to suppress unphysical $k = 0$ DC runaway, (ii) a cubic nonlinear gain $\kappa_{\text{nl}} = 4.5$ that Entry `018` proved was the sole driver of subcritical $k = 0$ bell chugging ($\psi_{\text{fold}} > 0.35$) and the adiabatic no-slip outer-wall stochastic flip (`70.8%` $k = 0$), and (iii) an ad-hoc Erlang-4 feed-delay ODE ($\tau_f = 5.0$).

Entry `019` replaces those three phenomenological closures with a **7-equation conservative single-fluid 3-species, 2-step finite-rate gas-phase kinetics solver ($L \to V \to P$)** coupled into our stretched-grid metric-corrected 3D cylindrical compressible Navier–Stokes transonic bell:
$$\partial_t \rho + \nabla \cdot (\rho \mathbf{u}) = 0, \qquad \partial_t (\rho \mathbf{u}) + \nabla \cdot (\rho \mathbf{u}\mathbf{u} + p \mathbf{I}) = \nabla \cdot \boldsymbol{\tau},$$
$$\partial_t E + \nabla \cdot ((E + p)\mathbf{u}) = \nabla \cdot (\boldsymbol{\tau}\cdot\mathbf{u} - \mathbf{q}) + Q_c\,\dot{\omega}_{\text{rxn}} - L_v\,\dot{\omega}_{\text{vap}},$$
$$\partial_t (\rho Y_\ell) + \nabla \cdot (\rho Y_\ell \mathbf{u}) = -\dot{\omega}_{\text{vap}}, \qquad \partial_t (\rho Y_v) + \nabla \cdot (\rho Y_v \mathbf{u}) = \nabla \cdot \left(\frac{\mu}{\mathrm{Sc}}\,\rho\nabla Y_v\right) + \dot{\omega}_{\text{vap}} - \dot{\omega}_{\text{rxn}},$$
with exact contact-consistent HLLC species upwinding, Fickian vapor diffusion ($\mathrm{Sc} = \mathrm{Pr} = 0.72$, $\mathrm{Le} = 1$), and reaction rates matching the code identically:
$$\dot{\omega}_{\text{vap}} = k_v\,\rho Y_\ell \left(\frac{p}{\bar{p}}\right)^{\alpha_p}\left(\frac{T}{T_b}\right)^{\alpha_T} \mathrm{Sh}_{\text{eff}}(w), \qquad \mathrm{Sh}_{\text{eff}}(w) = 1 + \beta_u\!\left(\sqrt{w^2 + \varepsilon_u^2} - \varepsilon_u\right),$$
$$\dot{\omega}_{\text{rxn}} = A_{\text{rxn}}\,\rho Y_v \left(\frac{p}{\bar{p}}\right)^{n_{\text{rxn}}} \exp\!\left[-\theta_a\!\left(\frac{T_b}{T} - 1\right)\right], \qquad Q_c = c_p(T_b - T_{\text{in}}) + L_v.$$

### Explicit Modeling Scope & 8 Kinetic Closure Constants (Hardened per Peer Review #16 M1, m1)
- **Single-fluid ideal-gas equation of state (not a true dilute two-phase spray EOS):** Pressure and temperature use total mixture density $\rho = \rho_g + \rho_\ell$ via $p = (\gamma - 1)(E - \frac{1}{2}\rho|\mathbf{u}|^2)$ and $T = p/\rho$ ($\gamma = 1.25$, $c_p = 5$, $\bar{p} = T_b = 0.80$, $\Theta = T_b/T_{\text{in}} = 2.4 \implies T_{\text{in}} = 0.3333$, $\rho_{\text{in}} = 2.4$). Because $Y_\ell \approx 0.67\text{--}0.75$ in the first axial cell and $Y_\ell > 0.1$ up to $x \approx 0.28$, the unvaporized species $L$ carries full ideal-gas partial pressure here (zero liquid volume fraction, no droplet temperature, no Euler–Euler velocity slip/drag, and no droplet size distribution). This is therefore a **conserved 3-species, 2-step gas-phase kinetics model ($L \to V \to P$)**; true dilute two-phase gas-phase EOS $p = \rho(1 - Y_\ell)RT$ with finite-Stokes droplet slip is deferred to Entry `020`.
- **Eight tuned kinetic constants** replace the 3 Crocco parameters: $k_v = 0.55$ (also swept to $0.25, 0.15$), $\alpha_p = 1.0$, $\alpha_T = 0.5$, $A_{\text{rxn}} = 26.0$, $n_{\text{rxn}} = 2.2$, $\theta_a = 6.5$ (also tested at $9.0$), $\beta_u \in \{0, 4, 10, 20\}$, and $\varepsilon_u = 0.02$ (plus $\Theta = 2.4, L_v = 0.05$).
- **Exact Total-Energy Conservation Theorem:** Defining $\mathcal{E}_{\text{total}} \equiv E + Q_c \rho_v + (Q_c - L_v)\rho_\ell$, the net chemical source cancels identically: $(Q_c \dot{\omega}_{\text{rxn}} - L_v \dot{\omega}_{\text{vap}}) + Q_c(\dot{\omega}_{\text{vap}} - \dot{\omega}_{\text{rxn}}) + (Q_c - L_v)(-\dot{\omega}_{\text{vap}}) \equiv 0$.
- **Entropy-jump-safe cold-propellant inlet (`inlet_spray_3d`):** Applying an isentropic $J^- = u_0 - \frac{2}{\gamma-1}c_0$ Riemann condition across a $2.4\times$ temperature jump blows up inlet temperature ($T_{\text{in}} \to 8.6$). Setting $p_g = \max(p_0, 0.05)$, $\rho_g = \rho_{\text{in},0}(p_g/\bar{p})^{1/\gamma}$, $u_g = (\dot{m}_{\text{in}} - \dot{m}_{\text{port}})/\rho_g$, $Y_\ell = 1, Y_v = 0$ with exact convective inlet face flux and adiabatic/impermeable back-face ($q_x(0) = j_{v,x}(0) = 0$) preserves exact conservation and equilibrium.

---

## 2. Independent Peer Review #16 Summary & Hardening Changes

An independent read-only adversarial audit by Claude Opus 5.5 ([`reviews/peer-review-16-rocket-019.md`](../../reviews/peer-review-16-rocket-019.md); 60+ fresh 3D runs, 11 reacting bases, and 1D spectra on `bdf8b3a`) returned **Major Revisions** with 3 Critical (`C1–C3`), 7 Moderate (`M1–M7`), and 8 Minor (`m1–m8`) findings. While confirming bit-exact reproducibility (`max|diff| = 0`), exact $\mathcal{E}_{\text{total}}$ conservation, the no-slip upstream flame-shift direction, the `+24%` retuning gain (`nr=20`, `nθ=60`), linear stochastic scaling with zero $k = 0$ flip to $t = 200$, and no Ranz–Marshall triggering, it refuted the `nx = 32` bare-bell `1T`/`1R` limit cycles and "detonation" claims, exposed the spatial/numerical nature of the static flame-front locking offset, and tightened the `k = 0`, 1D anchor, and modal-completeness scopes. Every item on its 20-point checklist was hardened in full:

1. **Axial Grid Convergence & Flame Resolution (`C1, M2, Checklist #1, #2, #7`):** Added adaptive-CFL axisymmetric base polishing (converging `nx = 64` uniform to `rhs = 9.74e-10` vs. the unpolished `1.68e-3`) plus axially stretched flame-resolved grids (`32xs`: `n90 = 8` axial cells; `48xs`: `n90 = 11` cells, max cell share `11.6%`). Re-ran bare `1T`, bare `1R`, bare standing `1T`, controlled retuning, and `k = 0` across `nx = 32, 48, 32xs, 48xs`. Retracted bare-bell instability and "`10.5%` / `99.5%` limit cycle / detonation" claims (`C1, C2`).
2. **Flame-Front Locking Multiplicity (`C3, Checklist #3, #8, m8`):** Added `final_rhs_max`, `max_dp_loc`, `p_max_over_pbar`, `T_max_over_Tb`, and `min_species_all` to every run, and split amplitude into four explicit columns (`max|p'|`, `√(2 PE_ch)/p̄`, `Δp̄/p̄`, and dynamic `AC RMS`). Relocated the `0.6–1.6%` offset honestly to the **axisymmetric mid-radius flame front (`x = 0.28–0.34`, flipping sign `+1.02% → -1.35% → -1.37%` under refinement)**.
3. **Converged 1D HLLC Anchor & Complete-Burnout Condition (`M3, m5`):** Replaced unconverged Rusanov 1D runs with grid-continuation PTC-Newton 1D HLLC (`nx = 32..192`, `rhs ~ 1e-13`, 4-digit continuum convergence `x_f = 1.0247 → 1.0331 → 1.0334`) plus partial-burnout `θ_a = 9.0` (`Y_v(L_a) = 0.984` in 1D / `0.330` in 3D bell), explicitly noting why the 1D duct does not quantitatively anchor the wall-anchored 3D bell and that $H_p(0) = 0$ requires complete in-chamber burnout.
4. **Slow-Vaporization `k = 0` Scope to `t = 220` (`M4, Checklist #10`):** Swept `k_v ∈ {0.55, 0.25, 0.15}`, `θ_a = 9.0`, `ψ ∈ {0.03, 0.06, 0.25}`, bare vs. controlled, and `A_0 = 0.30` out to `t = 220`, settling that `k_v = 0.15, A_0 = 0.30` is a **long-lived slowly decaying transient** (`3.1%` at `t = 100` → `0.58%` at `t = 220`, slope `-0.0143`), not a sustained fold.
5. **Extended 11-Mode Basis, Open-Domain Conservation, Window Sensitivity, Marginal-Cavity Stripping & Same-Seed Stochastic Scaling (`M5–M7, m2–m4, m6–m7`):** Added `2L, 3L, 1T2L, 1R1L` (lifting modal completeness from `46% → 77.1%` no-slip, `21% → 43.8%` free-slip, and fixing `ctrl_ret_sf_1T` to `3T`), added an open-domain flux-budget check (`mass = 5.33e-17`, `E_tot = 1.55e-18`), derived Figure 1(b) transfer parameters directly from the steady base, added window-spread error bars, added `2.5%` and baffles-only (`0%`) Ranz–Marshall runs (showing `β_u = 20` halves late `1T` decay `-0.0428 → -0.0238` without triggering), quantified the `1.64×` geometric `1T1L/1T` forcing bias, and ran unconfounded same-seed `σ`-scaling (`σ = 0.0005, 0.0020, 0.0040`, `β_u = 0` vs `10`) plus `t = 200` (`k0` 20-unit window range `8.4–23.0%`).

---

## 3. Experiment 1 — Conservation, Converged 1D HLLC Anchor & Axial Conical-Flame Convergence

### 3.1 Exact Conservation & Zero-Drift Equilibrium
- **Closed periodic wavy reacting no-slip curved bell (`cons_spray_wavy_noslip`, `16×12×40`, `x_stretch=1.5, eta_stretch=1.8`, 5 no-slip baffles, `β_u=4.0`, `t=2.0`):** `gcl_x = 1.73e-18`, `gcl_r = 0.0`, total mass drift **`6.05e-15`**, total chemical+sensible+kinetic energy $\mathcal{E}_{\text{total}}$ drift **`7.68e-15`** (angular momentum `4.57e-5` reflects physical viscous wall torque), `min_species = 2.12e-4`.
- **Open-domain flux-budget conservation (`h_cons_open_bell_ns`, `32×14×40`, full reacting smooth bell with feed, cavities, baffles, nozzle, and `A_0 = 0.04` `1T` pulse, `t = 5.0`, Peer Review #16 m4):** Exact RK2-integrated boundary flux budget matches domain inventory change to **`5.33e-17` (mass)** and **`1.55e-18` ($\mathcal{E}_{\text{total}}$)**, with strict positivity **`min_species_all = 3.87e-57 > 0`** even in the burned supersonic nozzle!
- **Zero-drift coupled equilibrium (`drift_spray_bell_ns`, `32×14×40`, `t = 40`):** `base_rhs_max = 9.50e-10`, `quiescent_err = 8.94e-14`, **`e_ch(t=40) = 2.17e-22`**.
- **C99 Accelerator Parity:** Verified across all 5 geometry/BC/physics modes against pure NumPy to `1.90e-16`–`4.36e-16` relative wave-energy error (`3.0–4.5×` wall-clock speedup on `32×14×40`).

### 3.2 Complete-Burnout Transfer Function & Converged 1D HLLC Continuation (`nx = 32..192`)
In a lumped two-stage complete-burnout chamber, steady heat release is strictly fixed by inlet mass flow, yielding $H_p(i\omega) = \frac{i\omega}{i\omega+\omega_r}\alpha_{\text{rxn}} + \frac{\omega_r}{i\omega+\omega_r}\frac{i\omega}{i\omega+\omega_v}\alpha_{\text{vap}}$ with **$H_p(0) \equiv 0$** and $H_m(0) \equiv 1$. Directly evaluating volume-weighted base rates on `axi_spray_14_ns` gives $\omega_v = 0.469$, $\omega_r = 0.680$, $T_{\text{eff}} = 0.657$, $\alpha_{\text{vap}} = \alpha_p + \alpha_T(\gamma-1)/\gamma = 1.100$, and $\alpha_{\text{rxn}} = n_{\text{rxn}} + \theta_a(T_b/T_{\text{eff}})(\gamma-1)/\gamma = 3.783$ (plotted in Figure 1b). Crucially, **$H_p(0) = 0$ holds only under complete in-chamber burnout**: raising $\theta_a = 6.5 \to 9.0$ leaves $Y_v(L_a) = 0.330$ unburnt in the 3D bell (and $0.984$ in 1D), allowing static pressure shifts to alter the burned fraction.

Grid-continuation PTC-Newton on the 1D HLLC straight duct (compact Marble–Candel outlet, zero wall boundary layer) converges to 4 digits across `nx = 96 → 128 → 192` (`rhs ~ 1e-13`):

| 1D HLLC Case | `nx` | `rhs_max` | `x_f` | `n90` cells | `Y_v(L_a)` | `max Re(λ_real)` | Chug `(α, ω)` | `1L / 1T` `(α, ω)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `psi = 0.25` | 64 | `3.7e-13` | `0.9534` | 5 | `1.94e-6` | `-0.4227` | `(-0.0521, 0.102)` | `(-0.0318, 1.533)` |
| `psi = 0.25` | 96 | `9.1e-14` | `1.0247` | 7 | `1.62e-6` | `-0.4086` | `(+0.0070, 0.050)` | `(-0.0371, 1.492)` |
| `psi = 0.25` | 128 | `1.4e-13` | `1.0331` | 10 | `1.59e-6` | `-0.4093` | `(+0.0076, 0.050)` | `(-0.0359, 1.488)` |
| `psi = 0.25` | 192 | `3.0e-13` | **`1.0334`** | 14 | `1.59e-6` | **`-0.4087`** | **`(+0.0074, 0.050)`** | **`(-0.0363, 1.488)`** |
| `psi = 0.06` | 192 | `3.0e-13` | `1.0334` | 14 | `1.59e-6` | `-0.4192` | `(-0.0225, 0.056)` | `(-0.1005, 1.630)` |
| `q3d_1T` (`s_11`) | 192 | `3.0e-13` | `1.0334` | 14 | `1.59e-6` | `+0.0141` | `(-0.1424, 0.247)` | `(-0.0113, 2.111)` |
| `θ_a = 9.0` (partial) | 96 | `9.3e-14` | `0.8118` | 81 | **`0.984`** | `-0.1357` | `(-0.2948, 0.126)` | `(-0.0869, 1.287)` |

**Key physical takeaway (resolving M3):** Without a wall boundary layer (`u_in = 0.050`), the true continuum 1D HLLC flame sits far downstream at **`x_f = 1.0334`** (long residence time), yielding a weakly unstable ultra-low-frequency 1D chug (`+0.0074, ω = 0.050`) and a damped `1L` mode (`-0.0363`). The 1D compact-outlet duct therefore does **not** quantitatively anchor the 3D no-slip bell, where boundary-layer anchoring locks the flame root `8×` further upstream (`x_wall ≈ 0.120`) and the resolved transonic nozzle filters entropy noise.

### 3.3 Axial & Radial Conical-Flame Convergence in the 3D Smooth Bell
Adaptive-CFL polishing converges all 12 axisymmetric reacting smooth-bell bases cleanly (including `axi_64_ns` to `rhs = 9.74e-10`):

| Axisymmetric Base | Grid `(nx×nr, x_str)` | `rhs_max` | `x_f` (vol.) | `x_f,core` | `x_f,wall` | `n90` ax. cells | Peak 1-cell share | `Y_v(L_a)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `axi_spray_14_sf` | `32×14, 0.0` (SF) | `9.91e-10` | `0.380` | `0.446` | `0.371` | 2 | `76.5%` | `1.11e-5` |
| `axi_48_sf` | `48×14, 0.0` (SF) | `1.00e-09` | `0.556` | `0.648` | `0.552` | 3 | `78.3%` | `5.80e-6` |
| `axi_32xs_sf` | `32×14, 1.5` (SF) | `8.75e-10` | `0.579` | `0.701` | `0.575` | 2 | `82.9%` | `8.77e-6` |
| `axi_spray_14_ns` | `32×14, 0.0` (NS) | `9.24e-10` | `0.227` | `0.238` | `0.125` | 4 | `62.5%` | `9.02e-6` |
| `axi_spray_20_ns` | `32×20, 0.0` (NS) | `9.44e-10` | `0.227` | `0.238` | `0.123` | 4 | `62.3%` | `9.02e-6` |
| `axi_48_ns` | `48×14, 0.0` (NS) | `8.95e-10` | `0.261` | `0.305` | `0.131` | 5 | `36.4%` | `6.02e-6` |
| `axi_64_ns` | `64×14, 0.0` (NS) | **`9.74e-10`** | `0.270` | `0.309` | `0.121` | 7 | `22.0%` | `6.01e-6` |
| `axi_32xs_ns` | `32×14, 1.5` (NS) | `5.46e-08` | `0.290` | `0.499` | `0.126` | **8** | `18.9%` | `5.72e-6` |
| `axi_48xs_ns` | `48×14, 1.5` (NS) | `1.17e-08` | **`0.282`** | `0.460` | **`0.120`** | **11** | **`11.6%`** | `4.56e-6` |
| `axi_kv25_ns` | `32×14, k_v=0.25` | `9.69e-10` | `0.466` | `0.673` | `0.204` | 7 | `24.9%` | `2.03e-4` |
| `axi_kv15_ns` | `32×14, k_v=0.15` | `8.01e-10` | `0.688` | `1.103` | `0.289` | 11 | `9.9%` | `8.87e-4` |
| `axi_tha9_ns` | `32×14, θ_a=9.0` | `9.61e-10` | `0.498` | `1.413` | `0.274` | 8 | `32.1%` | **`0.330`** |

While `x_f` is converged radially (`nr = 14 → 20`: `0.227 → 0.227`), uniform `nx = 32` concentrates `62.5%` (NS) and `76.5%` (SF) of total heat release into a single axial cell! Under axial refinement (`nx = 48`, `64`, `32xs`, `48xs`), the adiabatic no-slip wall boundary layer stably locks the **flame root at `x_wall = 0.120–0.131`** while the faster centerline core curves into a **2D conical Bunsen flame** (`x_core = 0.46–0.50`, volume centroid `x_f = 0.282` vs. free-slip `0.579` — robustly `~50%` upstream across all grids, `ns/sf = 0.60 → 0.47 → 0.50`).

![Conical flame axial convergence, base-derived transfer function, and axial grid study of linear rates](../results/exp019_spray_bell_anchors.png)

---

## 4. Experiment 2 — $k = 0$ Scope: Fast vs. Slow Vaporization & Flame-Front Locking Multiplicity

### 4.1 Linear `bulk_k0` Audit with Window Sensitivity (`[6, 35]` vs. `[25, 70]`)
All 19 linear `bulk_k0` cases (`A_0 = 10^{-4}`, `t = 70`) remain strictly damped across $\psi \in [0.03, 0.35]$, bare or controlled, across axial grids (`32`, `48`, `32xs`), across `k_v ∈ {0.55, 0.25, 0.15}`, and at `θ_a = 9.0`:

| Linear `bulk_k0` Case | `α[6, 35]` | `α[25, 70]` | Window half-spread `±Δα` | `ω` | `e_ch(70)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `k_v=0.55, ψ=0.03` (ctrl, 32) | `-0.0879` | `-0.0902` | `±0.0011` | `0.515` | `5.2e-15` |
| `k_v=0.55, ψ=0.06` (ctrl / bare, 32) | `-0.1026` / `-0.0977` | `-0.0969` / `-0.0860` | `±0.0029` / `±0.0058` | `0.434` | `2.0e-15` / `1.1e-11` |
| `k_v=0.55, ψ=0.25` (ctrl / bare, 32) | `-0.1749` / `-0.1697` | `-0.1786` / `-0.0150` | `±0.0018` / `±0.0774` | `0.136` | `2.7e-17` / `1.2e-11` |
| `k_v=0.55, ψ=0.35` (ctrl, 32) | `-0.2098` | `-0.1295` | `±0.0401` | `0.054` | `2.7e-17` |
| `k_v=0.55, ψ=0.06 / 0.25` (`nx=48`) | `-0.1033` / `-0.1282` | `-0.0979` / `-0.1294` | `±0.0027` / `±0.0006` | `0.285` / `0.054` | `1.8e-15` / `1.3e-17` |
| `k_v=0.55, ψ=0.06 / 0.25` (`32xs`) | `-0.1262` / `-0.0580` | `-0.0861` / `-0.0500` | `±0.0201` / `±0.0040` | `0.217` / `0.122` | `1.8e-15` / `6.5e-13` |
| `k_v=0.25, ψ=0.06 / 0.25` (ctrl, 32) | `-0.0815` / `-0.1025` | `-0.0857` / `-0.0915` | `±0.0021` / `±0.0055` | `0.244` / `0.054` | `4.4e-15` / `6.0e-15` |
| `k_v=0.15, ψ=0.03 / 0.06 / 0.25` (ctrl) | `-0.0748` / **`-0.0249`** / **`-0.0187`** | `-0.0836` / `-0.0500` / `-0.0565` | `±0.0044`–`0.0189` | `0.190`–`0.217` | `9.5e-15`–`5.8e-12` |
| `k_v=0.15, ψ=0.06` (bare, 32) | **`-0.0109`** | `-0.0536` | `±0.0214` | `0.217` | `3.0e-13` |
| `θ_a=9.0, ψ=0.06 / 0.25` (ctrl, 32) | `-0.1472` / `-0.2333` | `-0.1462` / `-0.1087` | `±0.0005` / `±0.0623` | `0.054` | `1.2e-18` / `1.3e-18` |

Two crucial qualifications emerge (Peer Review #16 M4, M6): (i) late windows at `ψ = 0.25–0.35` approach the `2.7e-17` round-off floor, creating `±0.04–0.08` window sensitivity; and (ii) slowing vaporization to `k_v = 0.15` shrinks early-window linear `k = 0` damping `4–9×` (`-0.1026 → -0.0187` controlled, `-0.0109` bare), while cavities have negligible effect on `k = 0`.

### 4.2 Nonlinear `k = 0` Audit: Fast (`k_v = 0.55`) Collapse vs. Slow (`k_v = 0.15`, `t = 220`) Decaying Chug

| Nonlinear `bulk_k0` Case | `t_end` | `max\|p'\|` | `√(2PE)/p̄` | `Δp̄/p̄` | **Dynamic AC RMS** | `AC k0` | Tail slope | `final_rhs` | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `k0_p06_A04` (`k_v=0.55`) | 140 | `1.016%` | `0.123%` | `+0.006%` | **`0.000%`** | `0.000%` | `-0.0000` | `2.0e-7` | AC quenched + front-lock offset |
| `k0_p12_A04` (`k_v=0.55`) | 140 | `0.000%` | `0.000%` | `-0.000%` | **`0.000%`** | `0.000%` | `-0.1239` | `4.0e-8` | Clean quench |
| `k0_p12_A10` (`k_v=0.55`) | 140 | `1.386%` | `0.069%` | `+0.002%` | **`0.000%`** | `0.000%` | `-0.0000` | `2.1e-7` | AC quenched + front-lock offset |
| `k0_p25_A04/A08/A12` | 140 | `0.000%` | `0.000%` | `0.000%` | **`0.000%`** | `0.000%` | `-0.088..-0.113` | `9e-8..1.4e-7` | Clean quench |
| `k0_p35_A12` (`k_v=0.55`) | 140 | `0.000%` | `0.000%` | `0.000%` | **`0.000%`** | `0.000%` | `-0.1199` | `1.4e-7` | Clean quench |
| `h_k0_kv55_p06_A30` | 140 | `1.386%` | `0.069%` | `+0.002%` | **`0.000%`** | `0.000%` | `-0.0000` | `1.1e-6` | AC quenched + front-lock offset |
| `h_k0_kv55_p25_A30` | 140 | `1.387%` | `0.069%` | `+0.003%` | **`0.000%`** | `0.000%` | `-0.0000` | `5.6e-8` | AC quenched + front-lock offset |
| `h_k0_kv15_p06_A30_t220` | **220** | `0.019%` | `0.014%` | `-0.004%` | **`0.014%`** | `0.014%` | **`-0.0543`** | `2.3e-4` | **Decays cleanly by `t=220`** |
| `h_k0_kv15_p06_bare_t220` | **220** | `0.020%` | `0.015%` | `-0.004%` | **`0.015%`** | `0.015%` | **`-0.0542`** | `2.4e-4` | Identical without cavities |
| `h_k0_kv15_p25_A30_t220` | **220** | `1.100%` | `0.585%` | `-0.059%` | **`0.577%`** | `0.577%` | **`-0.0143`** | `1.1e-2` | **Slowly decaying chug** (`3.1%` at `t=100` → `0.58%` at `t=220`) |

**Scope conclusion:** Under fast vaporization (`k_v = 0.55`), replacing $\kappa_{\text{nl}} = 4.5$ with conserved reactant-limited kinetics eliminates Entry `018`'s subcritical $k = 0$ bell chugging across all $\psi \in [0.06, 0.35]$ and $A_0 \le 0.30$ (`AC RMS = 0.000%`). Under slow vaporization (`k_v = 0.15`), a giant `A_0 = 0.30` pulse excites a check-valve-closing chug (`~3.1%` AC at `t = 100`), which our `t = 220` extension proves is a **long-lived slowly decaying transient** (`AC = 0.577%`, `slp = -0.0143` at `ψ = 0.25`; `0.014%`, `slp = -0.0543` at `ψ = 0.06`), not a self-sustained subcritical fold.

### 4.3 Diagnosis of the `0.6–1.6%` Flame-Front Locking Multiplicity (`C3`)
Full final-state localization across `nx = 32`, `nx = 48`, and `32xs` (`x_stretch = 1.5`) proves this offset is **not** a near-faceplate artifact and is **not** removed by axial refinement:

| Diagnostic Run (`nth = 10`, `t = 140`) | Grid | Signed `max Δp` | Location `(x, ix, η)` | `max\|ΔY_v\|` | `max\|ΔT\|` | `final_rhs` | `AC RMS` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `h_shift_p06_A04_nx32` | `32` unif. | **`+1.016%`** | `x=0.279 (ix=3), η=0.603` | `0.054` | `0.057` | `2.0e-7` | `0.0000%` |
| `h_shift_p06_A04_nx48` | `48` unif. | **`-1.351%`** | `x=0.292 (ix=5), η=0.512` | `0.119` | `0.100` | `2.9e-7` | `0.0000%` |
| `h_shift_p06_A04_32xs` | `32xs` (`n90=8`) | **`-1.365%`** | `x=0.343 (ix=9), η=0.411` | `0.624` | `0.326` | `2.3e-7` | `0.0000%` |
| `h_shift_p12_A10_nx32` | `32` unif. | **`+1.386%`** | `x=0.279 (ix=3), η=0.062` | `0.087` | `0.080` | `2.1e-7` | `0.0001%` |
| `h_shift_p12_A10_nx48` | `48` unif. | **`-1.564%`** | `x=0.292 (ix=5), η=0.184` | `0.089` | `0.079` | `2.8e-7` | `0.0000%` |

Every offset is **strictly axisymmetric** (zero azimuthal spread), confined to **one radial band right at the mid-chamber ignition front (`x = 0.28–0.34`, 3–9 cells downstream of the faceplate)**, barely shifts volume-mean pressure (`|Δp̄|/p̄ ≤ 0.006%`, `√(2 PE)/p̄ = 0.05–0.12%`), settles to a quasi-steady residual `rhs ~ 2–3×10^{-7}` (2 orders above the `10^{-9}` base tolerance), and **grows and flips sign (`+1.02% → -1.35% → -1.37%`) under axial refinement**. It is therefore an unresolved discrete **front-locking multiplicity** of the stiff van Leer ignition front, not a resolved physical bistability—and any AC-quenched run settling with a nonzero offset sits on a slightly shifted discrete base relative to the linear-study base.

---

## 5. Experiment 3 — Axial Grid Study of Bare-Bell Stability, Thermal Retuning & Marginal-Cavity Stripping

### 5.1 Bare-Bell Instability Refuted as `nx = 32` Artifact; Relative Wall Shift & Retuning Confirmed

| Linear Mode Case (`A_0 = 10^{-4}`, `ψ = 0.25`) | Grid | `α_mode` (`±Δα`) | `α_ch` | `ω` | Note |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `bare_ns_lin_1T` | `32×14×40` | `+0.00870 ± 0.0001` | `+0.00869` | `1.7972` | Under-resolved (`n90 = 4`, 62.5% in 1 cell) |
| `h_bare_ns_lin_1T_nr20` / `_th60` | `32×20×40` / `32×14×60` | `+0.01007` / `+0.00971` | `+0.01005` / `+0.00971` | `1.7977` / `1.7976` | Persists radially/azimuthally |
| `h_bare_ns_lin_1T_nx48` | **`48×14×40`** | **`-0.00937 ± 0.0001`** | **`-0.00944`** | `1.7524` | **Flips damped!** |
| `h_bare_ns_lin_1T_32xs` | **`32xs×14×40` (`n90=8`)** | **`-0.00418 ± 0.0001`** | **`-0.00434`** | `1.7374` | **Flips damped!** |
| `h_bare_ns_lin_1T_48xs` | **`48xs×14×40` (`n90=11`)** | **`+0.00339 ± 0.0001`** | `+0.00332` | `1.7524` | Marginal boundary (`[-0.009, +0.009]`) |
| `bare_sf_lin_1T` / `_nx48` / `_32xs` | `32` / `48` / `32xs` | `-0.0643` / `-0.0604` / `-0.0703` | `+0.0255` / **`-0.0456`** / **`-0.0592`** | `1.677`→`1.526` | Unlisted `nx=32` mode vanishes at `nx=48` |
| `bare_ns_lin_1R` / `_nr20` | `32×14×8` / `32×20×8` | `+0.00956` / `+0.00338` | `+0.00917` / `+0.00295` | `3.5739` | Weakens radially |
| `h_bare_ns_lin_1R_nx48` / `_32xs` / `_48xs` | `48` / `32xs` / `48xs` | **`-0.0707`** / **`-0.0769`** / **`-0.0783`** | `-0.0726` / `-0.0764` / `-0.0742` | `3.417`→`3.321` | **Strongly damped (converged!)** |
| `hot_iso_lin_1T` → `hot_ret_lin_1T` (`32×14×40`) | `32×14×40` | `-0.0986 → -0.1226` (**`+24.3%`**) | `-0.0982 → -0.1198` | `1.661`→`1.676` | Retuned `w1T=1.69` |
| `hot_iso` → `hot_ret` (`nr=20` / `nθ=60`) | `32×20×40` / `32×14×60` | `-0.0982 → -0.1247` (**`+27.0%`**) / `-0.0924 → -0.1143` (**`+23.7%`**) | `-0.0977 → -0.1201` / `-0.0924 → -0.1129` | `1.632`–`1.677` | Grid-robust in `r` and `θ` |
| `hot_iso` → `hot_ret` (`nx=48` / `32xs`) | `48×14×40` / `32xs×14×40` | `-0.1708 → -0.2778` / `-0.1382 → -0.1716` | `-0.1576 → -0.1040` / `-0.1329 → -0.1091` | `1.617` / `1.571` | `1T` frequency drops further → cavity EP split |
| `hot_iso_lin_1R` → `hot_ret_lin_1R` | `32×14×8` | `-0.1385 → -0.0890` | `-0.1370 → -0.0896` | `3.692` / `3.666` | Cavity upshifts `1R` → isothermal `3.832` wins |

- **Critical finding (`C1, C2`):** Bare `1R` flips decisively from `+0.0096` (`nx=32`) to a converged **`-0.077 to -0.078`** on `nx = 48 / 32xs / 48xs`. Bare `1T` sits near marginal neutrality across axial grids (`+0.0087` at `32` → `-0.0094` at `48` → `-0.0042` at `32xs` → `+0.0034` at `48xs`), while consistently remaining **`~0.05–0.07` less damped than the free-slip bare bell** (`-0.060` to `-0.070`) due to upstream boundary-layer flame anchoring. On `nx = 48` and `32xs` (`n90 = 8`), **both bare nonlinear `1T` and standing `1T` bombs decay monotonically** (`slp = -0.0106` at `nx=48`, `-0.0054/-0.0052` at `32xs`) with zero `1R` pumping—proving that the `nx = 32` `10.53%` spinning state and `99.54%` standing state were axial under-resolution artifacts. Moreover, our full-state rerun (`h_bare_ns_nl_st1T_nx32_d`) confirms the `nx = 32` standing case was an **unsaturated runaway** (`P_late = 99.54 ± 58.03%`, `max|p'|/p̄ = 298.96%`, `p_max = 4.16 p̄`, `T_max = 1.11 T_b`, tail slope `+0.0222`), never a limit cycle or detonation.

### 5.2 Nonlinear 6-Mode Quench, Axial Verification & Marginal-Cavity Cross-Flow Stripping (`m3`)

| Nonlinear Exp 3 Run (`ψ = 0.25`) | Grid, `t_end` | `max\|p'\|` | `√(2PE)/p̄` | **AC RMS (`1T` / `1R`)** | Tail slope | `slp_1T` | `dom` | Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `bare_ns_nl_1T` | `32×14×40`, 140 | `10.53%` | `4.58%` | `3.19%` (`2.23` / `0.08`) | `-0.0011` | `-0.0013` | `1T` | `nx=32` under-res. artifact |
| `h_bare_ns_nl_st1T_nx32_d` | `32×14×40`, 140 | `99.54%` | `18.15%` | `16.79%` (`8.57` / `10.17`) | **`+0.0222`** | `+0.0328` | `1T` | **`nx=32` unsaturated runaway** (`p_max=4.16p̄`) |
| `h_bare_ns_nl_1T_nx48` | **`48×14×40`**, 100 | `2.34%` | `1.08%` | `0.79%` (`0.55` / `0.002`) | **`-0.0106`** | `-0.0106` | `1T` | **Monotone decay** |
| `h_bare_ns_nl_st1T_nx48` | **`48×14×40`**, 100 | `2.35%` | `1.14%` | `1.14%` (`0.79` / `0.034`) | **`-0.0106`** | `-0.0106` | `1T` | **Monotone decay** (no `1R` pump) |
| `h_bare_ns_nl_1T_32xs` | **`32xs` (`n90=8`)**, 100 | `3.98%` | `1.75%` | `1.27%` (`0.88` / `0.003`) | **`-0.0054`** | `-0.0055` | `1T` | **Monotone decay** |
| `h_bare_ns_nl_st1T_32xs` | **`32xs` (`n90=8`)**, 100 | `3.90%` | `1.81%` | `1.80%` (`1.25` / `0.042`) | **`-0.0052`** | `-0.0053` | `1T` | **Monotone decay** |
| `h_ctrl_ret_ns_1T_nx48` | **`48×14×40`**, 100 | **`0.000%`** | `0.000%` | **`0.000%`** | **`-0.0904`** | `-0.0906` | `1T1L` | **Clean quench (zero offset!)** |
| `h_ctrl_ret_ns_1T_32xs` | **`32xs` (`n90=8`)**, 100 | `1.149%` | `0.055%` | **`0.001%`** (`0.000`) | `-0.0000` | `-0.0838` | `k0` | AC quench + front-lock offset |
| `ctrl_ret_ns_1T` + `st1T/2T/1R/1L` | `32×14×40`, 110–130 | **`0.000%`** | `0.000%` | **`0.000%`** | `-0.072..-0.088` | `-0.070..-0.072` | — | All 6 modes cleanly quenched |
| `ctrl_ret_ns20_1T` (`nr=20`) | `32×20×40`, 110 | `0.614%` | `0.045%` | **`0.000%`** | `+0.0001` | `-0.0250` | `3L` | AC quench + front-lock offset |
| `ctrl_ret_sf_1T` (free-slip) | `32×14×40`, 130 | `0.055%` | `0.012%` | `0.002%` (`0.000`) | `+0.0010` | `+0.0382` | **`3T`** | Weak `3T` residual (fixed from `2T`, `m7`) |
| `rm10/20_ctrl_ns_A06` (`5%` cav) | `32×14×40`, 130 | `1.00/0.92%` | `0.06/0.03%` | **`0.000%`** | `-0.0000` | `-0.001/-0.007` | — | AC quench + front-lock offset |
| `h_rm_cav25_bu0 / 10 / 20` (`2.5%` cav) | `32×14×40`, 130 | `1.02/1.00/0.93%` | `0.11/0.06/0.04%` | `0.000/0.001/0.002%` | `-0.000` | `-0.025..-0.080` | — | Quenched even at half cavity volume |
| `h_rm_baf0_bu0` (`0%` cav, 5 baffles) | `32×14×40`, 130 | `1.102%` | `0.130%` | `0.040%` (`1T=0.028%`) | `-0.0018` | **`-0.0428`** | `1T` | Slow decay + front-lock offset |
| `h_rm_baf0_bu20` (`0%` cav, `β_u=20`) | `32×14×40`, 130 | `1.269%` | `0.290%` | **`0.186%` (`1T=0.128%`)** | `-0.0232` | **`-0.0238`** | `1T` | **Halves late `1T` decay (`4.6×` larger `1T`); no trigger** |

Note on `hot_rm_lin_1T` (`m3`): Equality of `hot_rm_lin_1T` and `hot_ret_lin_1T` to 5 digits is a structural consequence of $\mathrm{Sh}_{\text{eff}} - 1 \approx \beta_u w^2/(2\varepsilon_u) \approx 2.5\times 10^{-6}$ at $A_0 = 10^{-4}$, not an independent numerical verification. At finite amplitude ($A_0 = 0.06$) in the marginal baffles-only bell (`0%` cavities), azimuthal stripping is **not** inert: $\beta_u = 20$ nearly halves the late `1T` decay rate (`-0.0428 → -0.0238`, leaving `4.6×` larger `1T` AC at `t = 130`), though no sustained triggering occurs up to $\beta_u = 20, A_0 = 0.06$.

![k=0 scope, axial resolution of bare/controlled 1T, and marginal-cavity cross-flow stripping](../results/exp019_k0_fold_ranz_marshall.png)

---

## 6. Experiment 4 — Coupled $\Delta t$-Invariance, 4-Seed Ensemble, Unconfounded $\sigma$-Scaling & Geometric Forcing Bias

- **Coupled-path Brownian $\Delta t$-invariance (`dt = 6e-4` vs. `3e-4`, `t = 40`):** `<E_ch>` ratio **`0.999992`**, pathwise rel. $L^2(E_{\text{ch}}) = 1.04\times 10^{-4}$, $L^2(\text{PE}_{1T1L}) = 3.64\times 10^{-4}$, $L^2(\bar{p}') = 1.24\times 10^{-4}$.
- **Geometric forcing-projection bias (`M7`):** Weighting broadband noise by the radially averaged base reaction zone `wf_noise(x)` projects identically onto $x$-uniform modes (`i_0 = 0.9953` on both walls), but shifting the flame upstream from free-slip (`x_f = 0.380`) to no-slip (`x_f = 0.227`) increases the projection onto $\cos(\pi x/L_a)$ (`1L, 1T1L`) from `i_1 = 0.9568` to `1.2257`—a purely geometric **`1.641×` forcing-power boost** (`0.924 → 1.517`) into `1T1L/1L`. Wall-dependent modal share shifts are therefore not a pure dynamic signature.
- **Extended 11-mode completeness (`M5`):** Including `2L, 3L, 1T2L, 1R1L, 3T` lifts listed `PE_ch` coverage from `46% → 77.1%` (no-slip 4-seed mean) and `21% → 43.8%` (free-slip 4-seed mean; `41.8%` on `h_stoc_sf_s11_ext`), with the remaining `23–58%` honestly attributed to flame-localized unlisted structure.
- **4-seed ensemble (`σ = 0.0020`, seeds `11, 22, 33, 44`, `t = 140`):**
  - `free_slip_4seed`: `max|p'| = 4.94 ± 0.07%`, `√(2PE)/p̄ = 1.16 ± 0.03%`, `AC RMS = 0.65 ± 0.03%`, `1T = 11.7 ± 2.0%`, `1T1L = 4.3 ± 0.3%`, `k0 = 5.1 ± 2.9%`, `1T` largest listed mode `4/4` seeds.
  - `noslip_4seed`: `max|p'| = 5.44 ± 0.17%`, `√(2PE)/p̄ = 1.33 ± 0.08%`, `AC RMS = 0.98 ± 0.10%`, `1T = 25.1 ± 5.0%`, `1T1L = 10.7 ± 1.3%`, `k0 = 10.3 ± 4.5%`, `1T` largest listed mode `4/4` seeds.
- **Unconfounded same-seed `σ`-scaling & `t = 200` check (`seed 11`, no-slip, `5%` retuned, `M7, Checklist #11`):**

| Seed-11 Case | `σ` | `β_u` | `t_end` | `max\|p'\|` | `AC RMS` | `AC / σ` | `E / σ²` | `k0` % (`[20-u win min, max]`) | `1T` % | Listed `PE` % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sig0005_bu0` | `0.0005` | `0` | 140 | `1.48%` | `0.241%` | **`481.6`** | `24.8` | `6.6%` (`[5.6, 13.8]`) | `17.7%` | `73.1%` |
| `sig0020_bu0` | `0.0020` | `0` | 140 | `5.49%` | `0.927%` | **`463.7`** | `21.9` | `8.0%` (`[8.1, 14.0]`) | `17.3%` | `74.1%` |
| `sig0020_bu10` | `0.0020` | `10` | 140 | `5.48%` | `0.922%` | **`460.8`** | `21.8` | `7.9%` (`[7.6, 14.1]`) | `17.4%` | `74.0%` |
| `sig0040_bu0` | `0.0040` | `0` | 140 | `10.69%` | `1.922%` | **`480.5`** | `21.3` | `16.7%` (`[9.5, 24.5]`) | `18.1%` | `76.7%` |
| `sig0040_bu10` | `0.0040` | `10` | 140 | `10.71%` | `1.905%` | **`476.2`** | `21.2` | `15.3%` (`[8.4, 23.0]`) | `18.4%` | `76.5%` |
| `sig0040_bu10_t200` | `0.0040` | `10` | **200** | `10.37%` | `1.953%` | **`488.2`** | `23.0` | `15.8%` (`[8.4, 23.0]`) | `17.9%` | `79.1%` |

This unconfounded sweep proves three things cleanly: (1) `noslip_4seed` sits strictly on a **near-linear forced-response floor** (`AC/σ = 461–488`, constant to `±3%`; `E/σ²` weakly sublinear by `12–14%`); (2) `β_u = 10` is completely inert under broadband forcing at both `σ = 0.002` and `σ = 0.004`; and (3) extending `σ = 0.004` to `t = 200` confirms **zero delayed escape and zero $k = 0$ flip** (`k0` share fluctuates inside `8.4–23.0%` across 20-unit windows—far below Entry `018`'s `70.8%` flip).

![Broadband stochastic ensemble to t=200, same-seed linear scaling, and extended 11-mode completeness](../results/exp019_stochastic_4seed_spray.png)

---

## 7. Next Step (`Entry 020`)
With the C99 3D solver kernel verified to `10^{-16}` parity and delivering `3–4.5×` speedups, the immediate physical next step identified by Peer Review #16 (`M1`) is graduating from single-fluid ideal-gas kinetics to a **true dilute two-phase spray EOS ($p = \rho(1 - Y_\ell)RT$, sound-speed depression $c_{\text{mix}} \propto \sqrt{1 - Y_\ell}$ near the faceplate) with finite-Stokes-number Euler–Euler droplet velocity slip ($\mathbf{u}_\ell \neq \mathbf{u}_g$) and acoustic droplet-drag damping** on axially flame-resolved (`32xs` / `48xs`) grids!
