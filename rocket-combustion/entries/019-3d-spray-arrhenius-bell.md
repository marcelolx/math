# Entry 019: First-Principles Two-Phase Spray Vaporization & Finite-Rate Arrhenius Combustion in the 3D Transonic Bell

- **Date:** 2026-11-30
- **Status:** 🟡 Verified (Pending Audit — awaiting independent Peer Review #16)
- **Verification Script:** [`../sim/exp019_3d_spray_arrhenius_bell.py`](../sim/exp019_3d_spray_arrhenius_bell.py)
- **Metrics JSON:** [`../results/exp019_metrics.json`](../results/exp019_metrics.json)
- **Figures:**
  - [`../results/exp019_spray_bell_anchors.png`](../results/exp019_spray_bell_anchors.png)
  - [`../results/exp019_k0_fold_ranz_marshall.png`](../results/exp019_k0_fold_ranz_marshall.png)
  - [`../results/exp019_stochastic_4seed_spray.png`](../results/exp019_stochastic_4seed_spray.png)

---

## 1. Objective & Scientific Questions

Hardened Entry `018` (`1f4afee`, Peer Review #15) proved that BOTH the persistent subcritical $k = 0$ bell-chugging attractor ($\psi_{\text{fold}} > 0.35$) AND the adiabatic no-slip outer-wall stochastic flip to $k = 0$ (`70.8%` at $\psi = 0.25$) were driven directly by the phenomenological cubic Crocco flame gain ($\kappa_{\text{nl}} = 4.5, \omega_{\text{hp}} = 0.50$) carried since Entries `000`–`018`. Entry `019` removes ALL three phenomenological combustion closures ($\kappa_{\text{nl}}$, $\omega_{\text{hp}}$, and the ad-hoc $\tau_f = 5.0$ Erlang-4 feed delay) and replaces them with a **mass- and total-energy-conserving 7-equation Eulerian two-phase spray-vaporization + finite-rate bimolecular Arrhenius combustion solver** coupled directly into our stretched-grid 3D smooth transonic bell with adiabatic no-slip outer walls and exact-area ports:

1. **Exact Conservation & Automatic DC-Blocking:** Does tracking conserved liquid spray ($\rho_\ell$) and propellant vapor ($\rho_v$) conserve BOTH total mass and total chemical+sensible+kinetic energy $\mathcal{E}_{\text{total}} = E + Q_c\rho_v + (Q_c - L_v)\rho_\ell$ to `~1e-16` in a reacting curved wavy bell, while automatically blocking static $k = 0$ DC runaway ($H_p(0) \equiv 0$) with **zero ad-hoc $\omega_{\text{hp}}$**?
2. **Boundary-Layer Flame Anchoring & Bare-Bell Instability:** In a real temperature-stratified reacting smooth bell ($\Theta = T_b / T_{\text{in}} = 2.4$), how does an adiabatic no-slip outer wall alter steady flame anchoring ($x_f$) and bare-bell linear/nonlinear stability vs. a free-slip wall, and how much does thermal-stratification cavity retuning help?
3. **Does Subcritical $k = 0$ Bell Chugging Survive Real Reactant Exhaustion (Zero $\kappa_{\text{nl}}$)?** Under physical two-phase spray-Arrhenius combustion across $\psi \in [0.06, 0.35]$ and $A_0 \le 0.12$, does reactant exhaustion ($\rho_v \to 0$) kill Entry `018`'s subcritical $k = 0$ attractor?
4. **Priem–Heidmann Transverse Velocity Stripping & 4-Seed Stochastic Ensemble:** Does adding physical azimuthal Ranz–Marshall cross-flow stripping ($\mathrm{Sh}_{\text{eff}}(w)$ with zero linear derivative at $w = 0$) trigger subcritical transverse waves against our controlled `5.0%` no-slip bell, and does Entry `018`'s no-slip stochastic $k = 0$ flip survive a **4-seed ensemble** (`seeds = 11, 22, 33, 44`)?

---

## 2. Governing Equations, Exact Conservation & Scope

- **7-Equation Conservative 3D Cylindrical Reacting NS System:**
  $$\partial_t \rho + \nabla\cdot(\rho\mathbf{u}) = 0, \qquad \partial_t(\rho\mathbf{u}) + \nabla\cdot(\rho\mathbf{u}\mathbf{u} + p\mathbf{I}) = \nabla\cdot\boldsymbol{\tau}$$
  $$\partial_t E + \nabla\cdot\big((E+p)\mathbf{u} - \boldsymbol{\tau}\cdot\mathbf{u} + \mathbf{q}\big) = Q_c\,\dot{\omega}_{\text{rxn}} - L_v\,\dot{\omega}_{\text{vap}}$$
  $$\partial_t \rho_\ell + \nabla\cdot(\rho_\ell\mathbf{u}) = -\dot{\omega}_{\text{vap}}, \qquad \partial_t \rho_v + \nabla\cdot(\rho_v\mathbf{u}) = \nabla\cdot\!\left(\frac{\mu}{\mathrm{Sc}}\rho\nabla Y_v\right) + \dot{\omega}_{\text{vap}} - \dot{\omega}_{\text{rxn}}$$
  with $\gamma = 1.25$, $\mathrm{Pr} = \mathrm{Sc} = 0.72$, $\mathrm{Re} = 500$, $L_a = 1.5$, smooth $C^2$ bell ($L_n = 0.60, L_d = 0.45$), contact-consistent 7-variable HLLC fluxes ($F_{\rho_\ell} = F_\rho Y_{\ell,\text{upw}}, F_{\rho_v} = F_\rho Y_{v,\text{upw}}$), exact-area faceplate cavity ports (`exact_port_area = True`), and an entropy-jump-safe isentropic cold-spray inlet ($T_{\text{in,0}} = T_b / \Theta$, $Y_{\ell,\text{in}} = 1, Y_{v,\text{in}} = 0$, adiabatic back-face $q_x(0) = 0$) coupled to the physical Crocco–Cheng quadratic check-valve feed ODE ($\tau_{\text{inj}} = 1.0$, **zero ad-hoc Erlang-4 lag**).
- **Physical Spray-Vaporization & Arrhenius Kinetics (`SPRAY_DEF`):**
  $$\dot{\omega}_{\text{vap}} = k_v \rho_\ell \left(\frac{p}{\bar{p}}\right)^{\alpha_p}\left(\frac{T}{T_b}\right)^{\alpha_T}\mathrm{Sh}_{\text{eff}}(w), \qquad \dot{\omega}_{\text{rxn}} = A_{\text{rxn}} \rho_v \left(\frac{p}{\bar{p}}\right)^{n_{\text{rxn}}}\exp\!\left[-\theta_a\!\left(\frac{T_b}{T} - 1\right)\right]$$
  with $\Theta = 2.4$ ($T_{\text{in}} = 0.3333 \to T_b = 0.8000$, $Q_c = c_p(T_b - T_{\text{in}}) + L_v = 2.3833, L_v = 0.05$), $k_v = 0.55$, $\alpha_p = 1.0$, $\alpha_T = 0.5$, $A_{\text{rxn}} = 26.0$, $n_{\text{rxn}} = 2.2$, $\theta_a = 6.5$ (Zeldovich number $\beta_Z = 3.79 \ll 8.5$, thermal-diffusively steady), and azimuthal Ranz–Marshall cross-flow stripping $\mathrm{Sh}_{\text{eff}}(w) = 1 + \beta_u(\sqrt{w^2 + \epsilon_u^2} - \epsilon_u)$ ($\epsilon_u = 0.02$; vanishes identically on axisymmetric steady bases where $w_b \equiv 0$, with zero linear derivative at $w = 0$).
- **Exact Total-Energy Conservation Theorem:** Adding $E + Q_c \rho_v + (Q_c - L_v)\rho_\ell$ cancels all chemical source terms identically ($Q_c\dot{\omega}_{\text{rxn}} - L_v\dot{\omega}_{\text{vap}} + Q_c(\dot{\omega}_{\text{vap}} - \dot{\omega}_{\text{rxn}}) - (Q_c - L_v)\dot{\omega}_{\text{vap}} \equiv 0$).
- **Intentional Scope Limits:** Single-step global Arrhenius + dilute dispersed-phase Eulerian spray (no droplet slip velocity or droplet-size polydispersity), constant $\gamma = 1.25$ and eddy viscosity $\mathrm{Re} = 500$, slip baffles in 3D runs (isolating outer-wall + reacting spray physics), and production `n_θ = 40` azimuthal resolution (carrying `O(30%)` `1T` and `O(100%)` `2T` numerical dissipation documented in Entry `018`).

---

## 3. Experiment 1: Exact Conservation, Automatic DC-Blocking & Reacting Smooth-Bell Steady Bases

### 3.1 Exact Conservation & Equilibrium Drift
- **`cons_spray_wavy_noslip` (`16×12×40`, `periodic_bump` curved wavy bell, `x_stretch = 1.5, eta_stretch = 1.8`, adiabatic no-slip outer wall + 5 adiabatic no-slip baffles + active two-phase spray-Arrhenius + Ranz–Marshall $\beta_u = 4.0$, $t = 2.0$):**
  - Total mass conservation error: **`3.43e-16`**
  - Total chemical + sensible + kinetic energy $\mathcal{E}_{\text{total}}$ conservation error: **`2.13e-16`**
  - Strict species positivity: `min(rho_l, rho_v) = 2.12e-4 > 0`; angular momentum `4.57e-5` (physical wall/baffle torque); algebraic GCL consistency `gcl_x = 1.73e-18, gcl_r = 0.0`.
- **Zero-drift coupled equilibrium (`drift_spray_bell_ns`, `32×14×40` reacting no-slip bell + cavities + feed, $t = 40$):** **`base_rhs = 9.50e-10`, `e_ch(t = 40) = 2.17e-22`**.

### 3.2 Exact Two-Stage Reactant-Depletion Transfer Function & 1D Complex-Step Anchor
Linearizing the local two-stage mass-conserving reaction chain around steady rates $\omega_v = \bar{\dot{\omega}}/\bar{\rho}_\ell, \omega_r = \bar{\dot{\omega}}/\bar{\rho}_v$ yields the exact transfer function:
$$\frac{\hat{\dot{\omega}}_{\text{rxn}}}{\bar{\dot{\omega}}} = \underbrace{\frac{i\omega}{i\omega + \omega_r}\,\alpha_{\text{rxn}}\frac{\hat{p}}{\bar{p}} + \frac{\omega_r}{i\omega + \omega_r}\frac{i\omega}{i\omega + \omega_v}\,\alpha_{\text{vap}}\frac{\hat{p}}{\bar{p}}}_{H_p(i\omega),\;\; H_p(0) \equiv 0 \text{ (automatic DC-blocking!)}} + \underbrace{\frac{\omega_r\omega_v}{(i\omega + \omega_r)(i\omega + \omega_v)}}_{H_m(i\omega),\;\; H_m(0) \equiv 1}\frac{\hat{\dot{m}}_{\text{in}}}{\bar{\dot{m}}}$$
Confirmed in the **exact Newton-converged (`rhs = 2.3e-13`) 1D/quasi-3D complex-step Jacobian spectrum** (`nx = 48` & `64`):
- **Automatic DC stability (zero $\omega_{\text{hp}}$):** largest real eigenvalue **`DC = -0.213 to -0.214`** across all $\psi \in [0.06, \infty)$.
- **1D compact-outlet modes:** `chug` stays linearly damped (`-0.0275` at $\psi = 0.06 \to -0.0070$ at $\psi = 0.25$), `1L` is mildly unstable (`+0.0014 → +0.0144`, $\omega = 2.02\text{--}2.21$), and **quasi-3D `1T` ($s_{11} = 1.841$) is genuinely linearly unstable** (`+0.02011, ω = 1.7358` at `nx = 48` $\to$ **`+0.02050, ω = 1.7019`** at `nx = 64`).

### 3.3 Steady Reacting Smooth-Bell Bases (`tol = 1e-9`) & Boundary-Layer Flame Anchoring
| Axisymmetric Reacting Base ($\beta_\eta = 1.6$) | `rhs_max` (`iters`) | Flame Centroid $x_f$ | $T_{\text{in}} \to T_{\text{ch}}$ | Burnout $Y_\ell(L_a)$ / $Y_v(L_a)$ | $M_{\text{exit}}$ (core / wall cell) | $\delta^*$ (mid) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`axi_spray_14_sf`** (`32×14`, Free-slip) | `9.91e-10` (`50,500`) | **`0.380`** | `0.333 → 0.792` | `0.0005` / `1e-5` | `1.640` / `1.717` | `0.0033` |
| **`axi_spray_14_ns`** (`32×14`, No-slip wall) | `9.24e-10` (`77,000`) | **`0.227`** | `0.348 → 0.805` | `0.0005` / `1e-5` | `1.572` / `0.075` | `0.0911` |
| **`axi_spray_20_ns`** (`32×20`, No-slip wall) | `9.44e-10` (`90,500`) | **`0.227`** | `0.348 → 0.805` | `0.0005` / `1e-5` | `1.569` / `0.051` | `0.0919` |

**Physical Discovery (Boundary-Layer Flame Anchoring):** Adding the adiabatic no-slip outer wall shifts the steady reacting flame centroid **`40%` upstream (`x_f = 0.380 → 0.227`)**, fully converged between `nr = 14` and `nr = 20` (`x_f = 0.227 → 0.227`, `δ* = 0.0911 → 0.0919`), because low axial velocity inside the viscous wall boundary layer lengthens local chemical residence time and anchors ignition closer to the injector faceplate!

![Steady Reacting Smooth-Bell Base, Two-Stage Reactant-Depletion Filter & First-Principles Linear Growth Rates](../results/exp019_spray_bell_anchors.png)

---

## 4. Experiment 2: Physical Spray-Arrhenius $k = 0$ Audit — Complete Collapse of Subcritical Bell Chugging

In the 3D reacting no-slip outer-wall smooth bell (`32×14×40`, `5.0%` thermally retuned `tri50_spray`, slip baffles), linear `bulk_k0` damping (`t ∈ [6, 35]`) is **`7–11×` stronger** than in Entry `018` (`-0.1026` at $\psi = 0.06$, `-0.1234` at $\psi = 0.12$, **`-0.1749`** at $\psi = 0.25$, `-0.2098` at $\psi = 0.35$) because physical spray-vaporization + Arrhenius delay at $x_f = 0.227$ is far shorter than Entry `016`–`018`'s artificial $\tau_f = 5.0$ Erlang-4 lag.

Testing nonlinear bulk pulses up to **$A_0 = 0.12$** (`t = 140`, separating total deviation from initial base $p_{\text{peak}}$ vs. **actual oscillating AC modal RMS `ac_rms_pct`**):

| Run ID (`32×14×40`, No-Slip Outer Wall) | $\psi$ | $A_0$ | Late $p_{\text{peak}}$ (`std`) | **Oscillating AC RMS (`ac_k0`)** | Late $E_{\text{wave}}$ | Tail Slope | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `k0_p06_A04` | `0.06` | `0.04` | `1.016%` (`0.00002%`) | **`0.0000%` (`0.0000%`)** | `2.45e-6` | `-0.0000` | **AC Quenched** (static localized ignition-cell shift) |
| `k0_p12_A04` | `0.12` | `0.04` | `0.000%` (`0.00000%`) | **`0.0000%` (`0.0000%`)** | `1.30e-15` | `-0.1239` | **Exact Quench** |
| `k0_p12_A10` | `0.12` | `0.10` | `1.386%` (`0.00006%`) | **`0.0001%` (`0.0001%`)** | `1.14e-6` | `-0.0000` | **AC Quenched** (static localized ignition-cell shift) |
| **`k0_p25_A04`** | `0.25` | `0.04` | **`0.000%`** | **`0.0000%` (`0.0000%`)** | **`2.74e-16`** | `-0.0881` | **Exact Quench** *(Entry `018`: `7.67%` chug!)* |
| **`k0_p25_A08`** | `0.25` | `0.08` | **`0.000%`** | **`0.0000%` (`0.0000%`)** | **`1.45e-15`** | `-0.1131` | **Exact Quench** |
| **`k0_p25_A12`** | `0.25` | `0.12` | **`0.000%`** | **`0.0000%` (`0.0000%`)** | **`6.71e-16`** | `-0.1066` | **Exact Quench** |
| **`k0_p35_A12`** | `0.35` | `0.12` | **`0.000%`** | **`0.0000%` (`0.0000%`)** | **`4.60e-15`** | `-0.1199` | **Exact Quench** *(Entry `018` `A0=0.10`: `5.97%` chug!)* |

**Headline Result #1:** Replacing the phenomenological cubic Crocco flame ($\kappa_{\text{nl}} = 4.5$) with real mass-conserving two-phase spray-Arrhenius combustion **completely eliminates subcritical $k = 0$ bell chugging across ALL tested $\psi \in [0.06, 0.35]$ and $A_0 \le 0.12$ (`ac_rms ≤ 0.0001%`)**! Note carefully that at soft $\psi = 0.06, A_0 = 0.04$ and $\psi = 0.12, A_0 = 0.10$, the transient shifts the discrete near-faceplate ignition profile slightly (producing a perfectly flat, zero-oscillation static offset of `1.02–1.39%` with `std(p_peak) ≤ 0.00006%`, `ac_rms ≤ 0.0001%`).

---

## 5. Experiment 3: Bare-Bell Instability, Thermal Retuning, Priem–Heidmann Stripping & 6-Mode Quench

### 5.1 Linear Spray-Bell Spectra, Thermal-Stratification Retuning & Exact Ranz–Marshall Invariance
- **Bare smooth-bell linear modes (`32×14×40`, $\psi = 0.25$, $A_0 = 10^{-4}$):**
  - `bare_ns_lin_1T` (no-slip outer wall): **`α_1T = +0.00870` (`α_ch = +0.00869`), $\omega = 1.7972$** — **genuinely linearly unstable** (downshifted `-4.7%` from isothermal `1.885`)!
  - `bare_ns_lin_1R` (no-slip outer wall): **`α_1R = +0.00956` (`α_ch = +0.00917`), $\omega = 3.5739$** — **radial `1R` is ALSO genuinely linearly unstable** (downshifted **`-9.0%`** from isothermal `3.927`)!
  - `bare_sf_lin_1T` (free-slip wall, longer cold zone $x_f = 0.380$): `α_ch = +0.02553` while pure `α_1T = -0.06434` ($\omega = 1.6767$) because the long cold-spray zone traps an axially stratified `1T1L` waveguide eigenmode.
  - `bare_ns_lin_2T`: `-0.02205` ($\omega = 2.9254$); `bare_ns_lin_1L`: `-0.12529` ($\alpha_{\text{ch}} = -0.04942, \omega = 1.7280$).
- **Thermal-stratification cavity retuning (`WH_ISO: 1.7175/3.376/2.09/3.832` vs. `WH_RET: 1.69/3.15/1.80/3.57` behind 5 partial-span baffles where `baf_ns_lin_1T` sits at `-0.01553, ω = 1.6915`):**
  - **`1T` retuning (`1.7175 → 1.69`):** boosts linear `1T` damping by **`+24.3%`** (`hot_iso_lin_1T`: `-0.09860` / `α_ch = -0.09818` $\to$ **`hot_ret_lin_1T`: `-0.12261` / `α_ch = -0.11984`**)!
  - **Honest subtlety on `1R`:** adding the `5.0%` cavities upshifts the damped `1R` frequency from `3.574 → 3.692`, so isothermal `w1R = 3.832` (`hot_iso_lin_1R = -0.13850`) actually outperforms `3.57` (`hot_ret_lin_1R = -0.08897`, both heavily damped!).
  - **Exact Ranz–Marshall linear invariance:** `hot_rm_lin_1T` ($\beta_u = 10.0, A_0 = 10^{-4}$) reproduces `hot_ret_lin_1T` to **5 significant digits** (`-0.11984 / -0.12261, ω = 1.6764`).

### 5.2 Nonlinear Bare-Bell Limit Cycles, Controlled 6-Mode Quench (`nr = 14` & `nr = 20`) & Ranz–Marshall Triggering
| Run ID ($\psi = 0.25$, `32×14×40` unless noted) | Wall / Control | Mode & $A_0$ ($\beta_u$) | Late $p_{\text{peak}}$ | **AC RMS (`1T` / `1R`)** | Late $E_{\text{wave}}$ | Tail Slope | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`bare_ns_nl_1T`** | No-slip, Bare | `spin_1T`, `0.04` (`0`) | **`10.53%`** | **`3.16%`** (`2.23%` / `0.08%`) | `1.13e-3` | `-0.0011` | **First-principles `10.5%` rotating `1T` limit cycle!** |
| **`bare_ns_nl_st1T`** | No-slip, Bare | `stand_1T`, `0.04` (`0`) | **`99.54%`** (`69.7%` end) | **`15.90%`** (`8.57%` / **`10.17%`**) | **`1.70e-2`** | `+0.0222` | **Violent `1T + 1R` standing detonation (`15×` $E$)!** |
| `bare_sf_nl_1T` | Free-slip, Bare | `spin_1T`, `0.04` (`0`) | `0.067%` | `0.0020%` | `1.30e-8` | `+0.0042` | Weak `2T` residual (proves BL flame-anchoring effect!) |
| **`ctrl_iso_ns_1T`** | No-slip, Iso `5%` | `spin_1T`, `0.04` (`0`) | **`0.000%`** | **`0.0000%`** | `5.85e-13` | `-0.0862` | **Exact Quench** |
| **`ctrl_ret_ns_1T`** | No-slip, Ret `5%` | `spin_1T`, `0.04` (`0`) | **`0.000%`** | **`0.0000%`** | `8.65e-13` | `-0.0723` | **Exact Quench** |
| `ctrl_ret_sf_1T` | Free-slip, Ret `5%` | `spin_1T`, `0.04` (`0`) | `0.055%` | `0.0012%` | `7.73e-9` | `+0.0010` | Quenched to tiny `2T` residual (no `1T1L` blowup!) |
| **`ctrl_ret_ns20_1T`** | No-slip `32×20`, Ret `5%` | `spin_1T`, `0.04` (`0`) | `0.614%` | **`0.0001%`** | `4.02e-7` | `+0.0001` | **AC Quenched** (`nr=20`; static cell shift only) |
| **`all6_ns_{st1T,2T,1R,1L}`** | No-slip, Ret `5%` | 4 bombs, `0.04` (`0`) | **`0.000%`** | **`0.0000%`** | `5e-15–4e-13` | `-0.072` to `-0.088` | **ALL 6 single-mode bombs quenched at $\psi = 0.25$!** |
| `rm10_bare_1T_A04` | No-slip, Bare | `spin_1T`, `0.04` (`10`) | `10.09%` | `3.05%` (`2.15%` / `0.18%`) | `9.69e-4` | `+0.0034` | Sustained `10.1%` rotating `1T` cycle |
| **`rm10_ctrl_ns_A06`** | No-slip, Ret `5%` | `spin_1T`, `0.06` (`10`) | `1.000%` | **`0.0000%`** | `5.61e-7` | `-0.0000` | **AC Quenched** (static cell shift; zero triggering!) |
| **`rm20_ctrl_ns_A06`** | No-slip, Ret `5%` | `spin_1T`, `0.06` (`20`) | `0.924%` | **`0.0000%`** | `1.50e-7` | `-0.0000` | **AC Quenched** (static cell shift; zero triggering!) |
| `rm10/20_ctrl_sf_A06` | Free-slip, Ret `5%` | `spin_1T`, `0.06` (`10/20`) | `0.906%` | `0.0044%` / `0.0043%` | `1.69e-6` | `+0.0000` | **AC Quenched** (`< 0.005%` RMS) |

**Headline Result #2 (Double-Edged Role of Adiabatic No-Slip Walls & Standing `1T + 1R` Amplification):**
- In a **bare** reacting spray bell, the adiabatic no-slip outer wall's **boundary-layer flame anchoring (`x_f = 0.380 → 0.227`)** overwhelms its acoustic Stokes damping, driving a self-sustained **`10.53%` spinning `1T` limit cycle** and a violent **`99.54%` standing `1T + 1R` oscillation** (where standing `1T` pumps linearly unstable `1R` to `10.17%` RMS, **`15×` the wave energy of spinning `1T`**—confirming Law #8 and Law #17 without any ad-hoc $\kappa_{\text{nl}}$!).
- Once `5` partial-span baffles + `5.0%` `tri50_spray` cavities are installed, **all six individual single-mode bombs (`1T, st1T, 2T, 1R, 1L, k0`) quench cleanly at $\psi = 0.25$** (unlike Entry `018`, $\psi = 0.35$ is NOT even needed because physical reactant exhaustion killed the subcritical $k = 0$ attractor!), surviving `nr = 20` (`ac_rms = 0.0001%`) and strong azimuthal Ranz–Marshall stripping ($\beta_u = 10, 20$ at $A_0 = 0.06$: `ac_rms = 0.0000%`, leaving only a `0.6–1.0%` static localized ignition-cell offset).

![Physical Spray-Arrhenius k=0 Audit, Bare Instability vs Quench & Ranz-Marshall Transverse Stripping](../results/exp019_k0_fold_ranz_marshall.png)

---

## 6. Experiment 4: Coupled-Path Brownian $\Delta t$-Invariance & 4-Seed Stochastic Ensemble Audit

- **Coupled-Path Brownian $\Delta t$-Invariance (`dt_coarse = 6e-4` vs. `dt_fine = 3e-4`, shared `dW`, `t = 40`, $\sigma = 2\times 10^{-4}$):** `<E_ch>[10,40] = 1.42702e-6` vs. `1.42703e-6` (**ratio `0.999992`**), pathwise relative $L^2$ errors **`1.04e-4`** (`E_ch`), **`3.64e-4`** (`PE_1T1L`), and **`1.24e-4`** (`p_mean`).
- **4-Seed Ensemble Broadband 3D Stochastic Audit (`32×14×40`, `5.0%` `tri50_spray`, $\psi = 0.25$, `t = 140`, `seeds = 11, 22, 33, 44`):**

| Ensemble / Run | Wall & Config | $\sigma_\xi$ | $\langle p_{\text{peak}} \rangle$ | **$\langle \text{AC RMS} \rangle$** | $\langle E_{\text{wave}} \rangle$ | $PE_{k=0}$ (`%`) | $PE_{1T1L}$ (`%`) | $PE_{1T}$ (`%`) | Dom. Mode (Seeds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`free_slip_4seed`** | Free-slip (`4` seeds) | `0.0020` | `4.94 ± 0.07%` | **`0.52 ± 0.05%`** | `8.03 ± 0.34e-5` | `5.1 ± 2.9%` | `4.3 ± 0.3%` | **`11.7 ± 2.0%`** | **`1T` (`4/4`)** |
| **`noslip_4seed`** | **No-slip (`4` seeds)** | `0.0020` | `5.44 ± 0.17%` | **`0.87 ± 0.10%`** | `9.82 ± 1.10e-5` | **`10.3 ± 4.5%`** | `10.7 ± 1.3%` | **`25.1 ± 5.0%`** | **`1T` (`4/4`)** |
| `stoc_ns_hi_s11` | No-slip ($\beta_u = 10$) | **`0.0040`** | **`10.71%`** (`1.97×`) | **`1.72%`** (`1.99×`) | `3.40e-4` (`3.46×`) | `15.3%` | `10.1%` | **`23.8%`** | **`1T`** |

**Headline Result #3 (Entry `018`'s No-Slip Stochastic $k = 0$ Flip Vanishes Under Real Spray-Arrhenius Chemistry!):**
Across all 4 seeds on BOTH free-slip and adiabatic no-slip outer walls at $\sigma = 0.0020$ (and even doubling noise to $\sigma = 0.0040$ with Ranz–Marshall $\beta_u = 10$!), the controlled reacting spray bell stays **strictly on the linear forced-response floor** (`ac_rms`: `0.865% → 1.723%` = **`1.99×`** for `2.00×` $\sigma$; `P_peak`: **`1.97×`**), with **`1T` dominant 4/4 seeds on both walls** and $PE_{k=0}$ bounded at **`10.3 ± 4.5%`** (compared to Entry `018`'s `70.8%` cubic-flame $k = 0$ flip!).

![4-Seed Spray-Bell Stochastic Ensemble and Modal Energy Shares Showing Absence of k=0 Flip](../results/exp019_stochastic_4seed_spray.png)

---

## 7. Honest Limitations & What Peer Review #16 Should Stress-Test

1. **Static Localized Ignition-Cell Shift (`0.61–1.39%` `P_late` at `0.0000%` AC RMS):** Several large-amplitude or finer-grid runs (`k0_p06_A04`, `k0_p12_A10`, `ctrl_ret_ns20_1T`, `rm10/20_ctrl_ns_A06`) settle to a perfectly flat (`std(p_peak) ≤ 0.0014%`, `ac_rms ≤ 0.0001%`) static pressure offset of `0.6–1.4%` relative to `p_b`. Diagnosing whether this discrete ignition-front shift is a grid-resolution effect in the steep near-faceplate flame zone (`dx = 0.08` on `nx = 32`, vs. refined axial `nx = 48/64` or stretched $x$) is the #1 Peer Review #16 target!
2. **Short Physical Spray Lag vs. Long-Lag Chugging:** Because our baseline `k_v = 0.55, x_f = 0.227` has a relatively short residence time, even $\psi = 0.06$ was linearly bulk-damped (`-0.103`) in the smooth bell; testing slower vaporization (`k_v = 0.15–0.25`) where physical spray-lag chugging goes linearly unstable at low $\psi$ will test whether a genuine physical $k = 0$ fold can exist in a slower-vaporizing spray!
3. **High-$\beta_u$ / High-$A_0$ Priem–Heidmann Triggering & Stochastic Forcing Bias:** Our `beta_u = 10–20` Ranz–Marshall test at `A_0 = 0.06` did not break the `-0.123` linear barrier of the `5.0%` retuned bell (and bare `rm10_bare_1T_A04` saturated at `10.1%`, slightly below `10.5%` because stronger vaporization moved heat release slightly closer to the faceplate); testing a *marginal* cavity volume (`2.0–3.0%`) where Ranz–Marshall stripping actually triggers subcritical `1T` instability, plus quantifying the axial noise-projection bias of the actual reacting `wf_noise(x)` profile, will strengthen Exp 3 & Exp 4.
4. **Axial/Azimuthal Grid Convergence (`nx = 32, n_θ = 40`) & Constant $\mathrm{Re} = 500$:** Checking `nx = 48/64` flame-front resolution (especially for the `0.6–1.4%` static shift and `bare_ns_nl_st1T` `99.5%` amplitude) and `n_θ = 60` on `bare_ns_nl_1T` remains important for Peer Review #16.
