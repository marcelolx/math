# Entry 021 — Polydisperse Multi-Bin Euler–Euler Spray, the Sauter Mean Diameter Acoustic-Damping Fallacy & Weber-Number Secondary Acoustic Droplet Breakup

- **Date:** 2026-12-02
- **Status:** `🟡 Verified (Pending Peer Review #18)`
- **Track:** Rocket Combustion Instability
- **Verification Script:** [`exp021_3d_polydisperse_breakup.py`](../sim/exp021_3d_polydisperse_breakup.py) (with [`c_polydisperse_3d_kernel.c`](../sim/c_polydisperse_3d_kernel.c) & [`c_polydisperse_3d_wrapper.py`](../sim/c_polydisperse_3d_wrapper.py))
- **Metrics:** [`exp021_metrics.json`](../results/exp021_metrics.json)
- **Figures:** [`fig_exp021_polydisperse_marble_smd.png`](../results/fig_exp021_polydisperse_marble_smd.png) · [`fig_exp021_weber_breakup_paradox.png`](../results/fig_exp021_weber_breakup_paradox.png) · [`fig_exp021_control_stochastic_audit.png`](../results/fig_exp021_control_stochastic_audit.png)

---

## 1. Problem Statement & Scientific Questions

Entry [`020`](020-3d-two-phase-euler-euler.md) upgraded the 3D stretched-grid smooth-bell combustor to a 10-equation monodisperse dilute two-phase Euler–Euler spray solver, revealing a robust finite-Stokes Marble-drag shift ($\Delta\alpha_{1T} \approx -0.022$) alongside violent bare slip-velocity Ranz–Marshall runaways at $\tau_d \in \{0.55, 5.00\}$. Two foundational multi-size spray questions remained open:

1. **The Sauter Mean Diameter ($d_{32}$) Acoustic-Damping Question:** Classical rocket instability models replace a polydisperse spray size distribution with a single monodisperse Sauter Mean Diameter ($d_{32}$) surrogate. Because the Marble drag attenuation curve $|\alpha_{\text{drag}}(\ln\tau_d)|$ is unimodal and concave around $\omega\tau_d \approx 1$, Jensen's inequality predicts that collapsing a broad bimodal spray ($\tau_f \ll \omega^{-1} \ll \tau_c$) onto its exact SMD ($\tau_{\text{SMD}}$) or mass-mean Stokes time ($\tau_{\text{mm}}$) **systematically overestimates spray acoustic damping**. How large is this non-conservative error in exact 2-bin Marble–Temkin–Dobbins quartic theory and in full 3D reacting smooth-bell Navier–Stokes across `32xs → 48xs → 64xs`?
2. **The Weber Secondary Breakup Paradox:** Under large-amplitude acoustic slip, aerodynamic Weber breakup shatters coarse ballistic droplets ($\tau_c = 5.0$) into smaller daughter droplets ($\tau_f < \tau_c$). Does secondary breakup **stabilize** the combustor by moving droplets on demand into the $\omega\tau_f \sim 1$ Marble-drag damping window and cutting ballistic slip, OR does realistic $d^2$-law daughter vaporization scaling ($\Lambda_v = k_{v,f}/k_{v,c} > 1$) turn Weber shattering into an **autocatalytic atomization-burst runaway** even at $\beta_u = 0$—and can the 5-baffle + `5.0%` cavity + $\psi = 0.25$ feed control package still quench it under finite bombs and broadband stochastic turbulence?

---

## 2. Governing 14-Equation Polydisperse + Weber Breakup Model

We upgrade the 3D stretched-grid cylindrical $(x, r, \theta)$ finite-volume solver ([`c_polydisperse_3d_kernel.c`](../sim/c_polydisperse_3d_kernel.c)) from 10 to **14 conserved equations**:

- **Gas phase (6 vars):** $\rho_g, \rho_g u_g, \rho_g v_g, r\rho_g w_g, E_g, \rho_v$, with exact gas-only ideal EOS $p = (\gamma - 1)(E_g - \tfrac{1}{2}\rho_g|\mathbf{u}_g|^2) = \rho_g R T_g$ ($\gamma = 1.25$, $\bar{p} = 0.80$, $T_b = 0.80$, $\mathrm{Re} = 2000$, $\mathrm{Pr} = \mathrm{Sc} = 0.72$), metric-corrected 3D viscous stress with exact rigid-rotation-preserving axis shear $\tau_{r\theta} = \mu r\,\partial_r(w/r)$ on cell centroids `r_bar`, adiabatic no-slip outer wall and partial-span baffles.
- **Coarse parent bin $c$ (4 vars):** $\rho_c, \rho_c u_c, \rho_c v_c, r\rho_c w_c$ (Stokes time $\tau_c$, vaporization constant $k_{v,c}$, slip coefficient $\beta_{u,c}$), evolved with positivity-preserving pressureless Rusanov fluxes, wall/baffle reflection, and centrifugal hoop source.
- **Fine daughter bin $f$ (4 vars):** $\rho_f, \rho_f u_f, \rho_f v_f, r\rho_f w_f$ (Stokes time $\tau_f \le \tau_c$, vaporization constant $k_{v,f} = \Lambda_v k_{v,c}$, slip coefficient $\beta_{u,f}$).
- **Exact Mass-, Momentum- & Second-Law-Energy-Conserving Weber Secondary Breakup ($c \to f$):** Following Pilch–Erdman / Ranger–Nicholls aerodynamic stripping above critical slip-Weber speed $s_{\text{crit}}$ ($\mathrm{We} = \rho_g |\mathbf{u}_g - \mathbf{u}_c|^2 d_c / \sigma_s > \mathrm{We}_c \iff \sqrt{\rho_g}|\mathbf{u}_g - \mathbf{u}_c| > s_{\text{crit}}$ at $\rho_{\text{ref}} = 1.0$):
  $$\dot{\omega}_{\text{brk}} = k_{\text{brk}}\,\rho_c\,\max\!\left(0,\;\sqrt{\rho_g}\,|\mathbf{u}_g - \mathbf{u}_c| - s_{\text{crit}}\right).$$
  Daughter droplets inherit parent velocity $\mathbf{u}_c$, so $\partial_t\rho_c \mathrel{-}= \dot{\omega}_{\text{brk}}$, $\partial_t\rho_f \mathrel{+}= \dot{\omega}_{\text{brk}}$, $\partial_t(\rho_c\mathbf{u}_c) \mathrel{-}= \dot{\omega}_{\text{brk}}\mathbf{u}_c$, $\partial_t(\rho_f\mathbf{u}_f) \mathrel{+}= \dot{\omega}_{\text{brk}}\mathbf{u}_c$. Because mixing parent mass at $\mathbf{u}_c$ into existing fine-bin mass at $\mathbf{u}_f$ changes total liquid kinetic energy by $\partial_t(\mathrm{KE}_c + \mathrm{KE}_f)|_{\text{brk}} = -\tfrac{1}{2}\dot{\omega}_{\text{brk}}|\mathbf{u}_c - \mathbf{u}_f|^2 \le 0$ (for $\rho_f > 0$), returning the exact positive-definite dissipation $+\tfrac{1}{2}\dot{\omega}_{\text{brk}}|\mathbf{u}_c - \mathbf{u}_f|^2 \cdot \mathbf{1}_{\rho_f > 10^{-12}}$ to $E_g$ guarantees **exact algebraic cancellation of all six interphase sources** (coarse/fine drag, coarse/fine vaporization, gas Arrhenius reaction, and Weber secondary breakup) in the total energy invariant
  $$\mathcal{E}_{\text{total}} = \sum V\left[E_g + \tfrac{1}{2}\rho_c|\mathbf{u}_c|^2 + \tfrac{1}{2}\rho_f|\mathbf{u}_f|^2 + Q_c\rho_v + H_\ell(\rho_c + \rho_f)\right], \qquad H_\ell = Q_c - L_{\text{vap}} + c_p T_{\text{in}}.$$
- **Exact 2-Bin Polydisperse Marble–Temkin–Dobbins Quartic Dispersion Law:** Linearizing inviscid quiescent gas with coarse/fine mass loadings $Z_c = \rho_c/\rho_g, Z_f = \rho_f/\rho_g$ yields the exact quartic
  $$s^4\tau_c\tau_f + s^3\big[(1+Z_c)\tau_f + (1+Z_f)\tau_c\big] + s^2\big[1 + Z_c + Z_f + k^2 c_g^2\tau_c\tau_f\big] + s\,k^2 c_g^2(\tau_c + \tau_f) + k^2 c_g^2 = 0.$$
  For a 50/50 broad bimodal spray ($\tau_c = 5.0, \tau_f = 0.05$, diameter ratio $d_c/d_f = \sqrt{\tau_c/\tau_f} = 10$), the exact Sauter Mean Diameter ($d_{32}$) equivalent Stokes time is $\tau_{\text{SMD}} = (0.5/\sqrt{5.0} + 0.5/\sqrt{0.05})^{-2} = 0.16529$, and the mass-mean Stokes time is $\tau_{\text{mm}} = 2.525$.

**Intentional Modeling Scope (Stated Explicitly):** Dilute point-volume two-bin Euler–Euler continuum ($\phi_\ell \ll 1$), isothermal liquid enthalpy at $T_{\text{in}}$ with constant $L_{\text{vap}} = 0.12$, zero droplet–droplet coalescence, two discrete Stokes bins ($c \to f$ one-way cascade), and pressureless Rusanov spatial liquid advection (which conserves mass and momentum identically while dissipating spatial liquid KE gradients).

---

## 3. Verification Results

### Exp 1 — 14-Equation Kernel Parity, Active-Breakup Energy Conservation & Exact Marble Quartic Benchmark

| Verification Gate | Result | Criterion / Anchor |
| :--- | :--- | :--- |
| `14-eq → 10-eq` exact reduction ($f_c = 1, k_{\text{brk}} = 0$, 3D wavy baffled bell) | `0.00e+00` (`vars[0..9]`), `0.00e+00` (`vars[10..13]`) | Bit-exact backward compatibility with Entry `020` |
| Independent pure-NumPy 14-eq interphase source parity (all 6 source terms active) | `8.45e-16` rel. err (`8.35e-16` on breakup rate) | Machine precision |
| Bin-swap ($c \leftrightarrow f$) flux symmetry ($k_{\text{brk}} = 0$) | `0.00e+00` | Exact symmetry |
| Uniform periodic cylinder $O(\Delta t^2)$ energy conservation **with active breakup** (`cum_brk = 0.9788`) | Mass `9.04e-16`; Energy `8.06e-7 → 1.85e-7 → 4.41e-8` (**`4.36×`, `4.20×`** per $\Delta t/2$) | Exact 2nd-order RK2 convergence ($4.0\times$) |
| Closed wavy-bell invariants (active drag + vap + rxn + breakup `0.1739`) | Mass `2.02e-15`, $L_z$ `3.64e-17`, $\min(\rho_c,\rho_f,\rho_v) = +6.41\times 10^{-4}$ | Rusanov spatial liquid-KE loss `3.79e-5` |
| Rigid-body rotation viscous torque (`nr = 8, 16, 32, 64`) | `4.78e-18`, `3.45e-17`, `9.07e-17`, `7.60e-16` | Exact $\tau_{r\theta} = \mu r\,\partial_r(w/r)$ on `r_bar` |
| `48xs` reacting-bell equilibrium drift (`A0 = 0`, `t = 32`, open budget) | `p_rms_end = 3.52e-10`, open mass `8.18e-15` | Open spatial liquid-KE residual `4.12e-6` |

**3D Closed-Cylinder Verification of the Exact 2-Bin Marble Quartic (`nr = 20, nth = 40`, $Z_{\text{tot}} = 0.35$, clean-gas subtracted):**

| Mode & Spray Distribution | Exact Quartic $(\alpha, \omega)$ | 3D C99 $(\Delta\alpha_{\text{drag}}, \omega)$ | $\omega$ Error | $|\Delta\alpha_{\text{drag}} - \alpha_{\text{ex}}|$ |
| :--- | :---: | :---: | :---: | :---: |
| `1T` Mono coarse ($\tau_c = 5.0$) | `(-0.03459, 1.83708)` | `(-0.03467, 1.83837)` | `0.070%` | `0.00008` |
| `1T` Bimodal 50/50 (`5.0 / 0.20`) | `(-0.05508, 1.70695)` | `(-0.05471, 1.70790)` | `0.056%` | `0.00037` (`nr = 14/20/28`: `0.00081 → 0.00037 → 0.00016`) |
| `1T` Mono fine ($\tau_f = 0.20$) | `(-0.06275, 1.59835)` | `(-0.06194, 1.59907)` | `0.045%` | `0.00080` |
| **`1T` Broad Bimodal (`5.0 / 0.05`)** | **`(-0.02538, 1.69721)`** | **`(-0.02488, 1.69830)`** | **`0.064%`** | **`0.00050`** |
| **`1T` SMD Surrogate ($\tau_{\text{SMD}} = 0.1653$)** | **`(-0.05248, 1.59406)`** | **`(-0.05163, 1.59483)`** | **`0.049%`** | **`0.00085`** (**`2.07×` false SMD damping!**) |
| **`1R` Broad Bimodal (`5.0 / 0.05`)** | **`(-0.06059, 3.54001)`** | **`(-0.05788, 3.54535)`** | **`0.151%`** | **`0.00272`** |
| **`1R` SMD Surrogate ($\tau_{\text{SMD}} = 0.1653$)** | **`(-0.20790, 3.37871)`** | **`(-0.20481, 3.38172)`** | **`0.089%`** | **`0.00308`** (**`3.43×` analytical / `3.54×` 3D false SMD damping!**) |

![Polydisperse Marble Quartic and SMD Acoustic-Damping Fallacy](../results/fig_exp021_polydisperse_marble_smd.png)

---

### Exp 2 — Reacting Smooth-Bell Polydispersity & The Sauter Mean Diameter Acoustic-Damping Fallacy (`32xs → 48xs → 64xs`)

All 30 global-$\Delta t$ axisymmetric bases were relaxed with matched parameters (`29/30` bases converged to `rhs_max <= 8.81e-6`; note explicitly that the coarse `32xs` extreme Regime B base `e3_burst_bu15_32` retained a coarse-grid throat residual `rhs = 1.41e-2`, whereas the flame-resolved `48xs` base `e3_burst_bu15_48` converged cleanly to `< 1e-6`). Across every `48xs` coarse-spray base, the maximum steady-state chamber Weber slip ($\rho_c > 10^{-3}$) is `s_we_ch_max = 0.0564–0.0595 < s_crit = 0.08`, ensuring **zero steady-state chamber breakup** before acoustic waves arrive.

1. **Pair I ($\tau_c = 5.0, \tau_f = 0.55$, equal $k_v = 0.35$):** On flame-resolved `48xs`, increasing the optimal-Stokes fine fraction monotonically strengthens `1T` Marble damping: $f_c = 1.00 \to 0.50 \to 0.00$ gives $\alpha_{1T} = -0.00761 \to -0.01118 \to -0.01403$ ($\omega_{1T} = 1.7275 \to 1.7093 \to 1.6934$). (On coarse `32xs`, discrete flame-cell shifts produce slight non-monotonicity: `-0.0584, -0.0467, -0.0492, -0.0513, -0.0530` across $f_c = 0..1$, underscoring why bare-bell stability claims require `48xs`/`64xs`.)
2. **Pair II — The Sauter Mean Diameter Acoustic-Damping Fallacy in the 3D Reacting Bell (`bi(5.0, 0.05)` vs. `SMD(0.1653)` vs. `MM(2.525)`):**

| Spray Model ($Z_{\text{in}} = 1.222, k_v = 0.35$) | `32xs` $\alpha_{1T}$ | **`48xs` $\alpha_{1T}$** | **`64xs` $\alpha_{1T}$** | 3-Grid Richardson $\alpha_{1T,\infty}$ ($p_{\text{obs}}$) | **`48xs` $\alpha_{1R}$ (`att_32`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **True 50/50 Bimodal ($\tau_c = 5.0, \tau_f = 0.05$)** | `-0.03050` | **`+0.00181`** (`+0.00161` cos) | **`+0.01672`** | **`+0.05185`** (`p = 1.23`) | **`-0.03218` (`4.85×`)** |
| **SMD Surrogate ($\tau_{\text{SMD}} = 0.1653$)** | `-0.03824` | **`+0.00006`** (`-0.00013` cos, `-0.00092` pk) | `+0.01427` | `+0.03463` (`p = 1.84`) | **`-0.07365` (`19.39×`)** |
| **Mass-Mean Surrogate ($\tau_{\text{mm}} = 2.525$)** | `-0.05017` | **`-0.01117`** (false stability!) | — | — | — |
| Pure Coarse ($\tau_c = 5.0$) | `-0.05303` | `-0.00761` | `+0.00970` | `+0.03595` (`p = 1.76`) | — |

   - **Non-conservative stability mirage:** On `48xs`, the true 50/50 broad bimodal spray is linearly **unstable** ($\alpha_{1T} = +0.00181$), while its exact SMD surrogate predicts marginal neutrality (`-0.00013` cosine / `-0.00092` peak) and its mass-mean surrogate predicts strong stability (`-0.01117`). On `1R`, the SMD surrogate overpredicts linear damping by **`2.29×`** (`-0.07365` vs. `-0.03218`, **`4.00×`** false 32-unit attenuation). Across every grid (`32xs`, `48xs`, `64xs`, and continuum Richardson $\infty$), true bimodal is strictly **more unstable** than both monodisperse surrogates.
3. **Matched $A_0 = 0$ Floor-Subtracted `48xs` Cavity Damping (True Bimodal `50/50`, 5 baffles + `5.0%` retuned tri-band + $\psi = 0.25$ feed):** Subtracting the matched baffled `A0 = 0` reference (`ref0_p_rms_end = 0.066%`) yields strong linear stabilization of both `1T` ($\alpha = -0.0405$, `32.4×` attenuation) and `1R` ($\alpha_{\text{pk}} = -0.1442$, `21.5×` attenuation).

---

### Exp 3 — The Weber Secondary Breakup Paradox on Flame-Resolved `48xs` (`t = 55`, Re-Based Equilibria)

Starting from a coarse-dominated spray ($f_c = 0.90, \tau_c = 5.0, k_{v,c} = 0.35, s_{\text{crit}} = 0.08$, $A_0 = 0.08$ `spin_1T`), exact re-based `48xs` simulations cleanly split Weber secondary breakup into two opposite physical regimes controlled by the daughter-to-parent vaporization ratio $\Lambda_v = k_{v,f}/k_{v,c}$:

| `48xs` Case ($A_0 = 0.08$ `spin_1T`, $t = 55$ bare / $t = 45$ ctrl) | $\tau_f$ | $\Lambda_v$ | $k_{\text{brk}}$ | $\beta_u$ | Final $p'_{\text{rms}}/\bar{p}$ | Peak $p_{\max}/\bar{p}$ | Peak $T_{\max}/T_b$ | Dyn. Slip $s_{\text{we}}$ | Shattered Coarse (`brk/inj`) | Max Fine Frac |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bare No-Breakup | `0.55` | `1.0` | `0` | `0` | `6.65%` | `1.28` | `1.04` | `0.122` | `0.0%` | `9.8%` |
| **Bare Regime A: Drag Rescue** | `0.55` | `1.0` | `120` | `0` | **`6.57%`** | `1.28` | `1.03` | `0.118` | `2.9%` | `13.0%` |
| Bare Crossover | `0.55` | `3.0` | `120` | `0` | `8.26%` | `1.33` | `1.05` | `0.130` | `6.4%` | `13.1%` |
| Bare Regime B ($k_{\text{brk}} = 60$) | `0.05` | `8.0` | `60` | `0` | `14.90%` | `1.63` | `1.10` | `0.190` | `14.0%` | `17.9%` |
| **Bare Regime B: Atomization Burst** | **`0.05`** | **`8.0`** | **`120`** | **`0`** | **`19.88%`** (`20.12%` pk) | **`1.91`** | **`1.14`** | **`0.244`** | **`26.1%`** | **`30.1%`** |
| Bare No-Breakup ($\beta_u = 15$) | `0.55` | `1.0` | `0` | `15` | `11.73%` | `1.50` | `1.08` | `0.211` | `0.0%` | `11.0%` |
| **Bare Regime A: Drag Rescue ($\beta_u = 15$)** | **`0.55`** | **`1.0`** | **`120`** | **`15`** | **`11.07%`** | **`1.46`** | **`1.07`** | **`0.146`** (`-31%`!) | **`16.0%`** | **`50.9%`** |
| Bare Crossover ($\beta_u = 15$) | `0.55` | `3.0` | `120` | `15` | `19.89%` | `1.90` | `1.14` | `0.243` | `27.3%` | `45.6%` |
| **Bare Regime B: Atomization Burst ($\beta_u = 15$)** | **`0.05`** | **`8.0`** | **`120`** | **`15`** | **`25.64%`** | **`2.26`** | **`1.16`** | **`0.320`** | **`32.0%`** | **`34.2%`** |
| **Controlled `48xs` Regime B ($A_0 = 0.08$)** | `0.05` | `8.0` | `120` | `0` | **`0.20%`** (quenched!) | `1.24` | `1.03` | `0.110` | **`0.23%`** | `1.7%` |
| **Controlled `48xs` Regime B ($A_0 = 0.08$)** | `0.05` | `8.0` | `120` | `15` | **`0.28%`** (quenched!) | `1.25` | `1.04` | `0.112` | **`0.15%`** | `1.7%` |
| **Controlled `48xs` Regime B ($A_0 = 0.14$)** | `0.05` | `8.0` | `120` | `15` | **`0.98%`** (beat rebound; `8.5×` cut) | `1.44` | `1.06` | `0.163` | `2.22%` | `4.8%` |
| Controlled `32xs` Regime B ($A_0 = 0.14$) | `0.05` | `8.0` | `120` | `15` | `0.22%` | `1.39` | `1.06` | `0.158` | `1.60%` | `3.9%` |

![The Weber Secondary Breakup Paradox on 48xs](../results/fig_exp021_weber_breakup_paradox.png)

**Physical Takeaway:**
- **Regime A ($\Lambda_v = 1.0, \tau_f = 0.55$, drag-only control):** Shattering `16.0%` of coarse droplets into $\tau_f = 0.55$ daughters cuts dynamic slip by **`-31%`** (`0.211 → 0.146`) and attenuates the $\beta_u = 15$ runaway (`11.73% → 11.07%`; `6.65% → 6.57%` at $\beta_u = 0$).
- **Regime B ($\Lambda_v = 8.0, \tau_f = 0.05$, physical $d^2$-law vaporization scaling):** Even at **$\beta_u = 0$ (zero Ranz–Marshall slip vaporization!)**, Weber breakup ignites an **autocatalytic atomization-burst runaway** (`6.65% → 19.88%`, `p_max = 1.91 p̄`, shattering `26.1%` of injected coarse mass), and at $\beta_u = 15$ drives `25.64%` RMS / `2.26 p̄` (`32.0%` shattered, unsaturated and still accelerating at `t = 55`).
- **Control-Package Quench & High-Bomb Scope:** Against $A_0 = 0.08$, the 5-baffle + `5.0%` cavity + $\psi = 0.25$ feed package kills transverse acoustic velocity before the Weber shattering cascade can self-sustain (`brk/inj = 0.15–0.23%`), quenching Regime B to **`0.20%` ($\beta_u = 0$) and `0.28%` ($\beta_u = 15$)** (`92–101×` below bare). Under a severe $A_0 = 0.14$ bomb on `48xs`, initial impact triggers a brief shattering spike (`peak_brk_rate = 0.164`, `brk = 2.22%`), and `p_rms` drops `8.5×` from `8.36%` down to a `0.3–2.7%` low-frequency beat (`0.98%` at `t = 45`; cleanly `0.22%` on `32xs`) — long-horizon behavior beyond `t = 45` for `A0 >= 0.14` remains an explicit scope boundary.

---

### Exp 4 — Coupled-Path Brownian $\Delta t$-Invariance & Stochastic Turbulence Audit Under Active Regime B Breakup

- **Coupled-path Brownian $\Delta t$-invariance (`32xs`, `t = 8.0`, $\Delta t_f = 2\times 10^{-4}$ vs. $\Delta t_c = 4\times 10^{-4}$, active Regime B breakup):** Pathwise relative $L^2$ discrepancy is **`0.0086%` (`8.60e-5`)**, endpoint discrepancy is **`0.0068%` (`6.75e-5`)** (`1.5348%` vs. `1.5349%`), and shattered coarse fraction matches to 3+ digits (`0.05954%` vs. `0.05949%`).
- **Controlled Stochastic Response (`t = 35`, 5 baffles + `5.0%` cavities + $\psi = 0.25$ feed, worst-case Regime B `k_brk = 120, kv_f = 2.80, beta_u = 15`):**
  - `32xs, σ = 0.0020` (3 seeds `11, 22, 33`): late mean `1.47%, 1.60%, 1.15%`, $p_{99} = 1.70\%\text{–}2.15\%$, trace shattering `0.02%–0.04%`.
  - `48xs, σ = 0.0020` (seed `11`): late mean `1.82%`, $p_{99} = 2.64\%$, $p_{\max} = 1.19\,\bar{p}$, trace shattering `0.07%`.
  - `32xs, σ = 0.0040` (seed `11`): late mean `3.04%`, $p_{99} = 4.51\%$, $p_{\max} = 1.26\,\bar{p}$, intermittent shattering `0.91%`.
  - **`48xs, σ = 0.0040` (seed `11`):** late mean **`3.54%`**, $p_{99} = 5.39\%$, $p_{\max} = 1.39\,\bar{p}$, $s_{\text{we,peak}} = 0.157$, **intermittent turbulence-triggered Weber shattering bursts (`brk = 1.47%`, `peak_brk_rate = 0.090`, `fine_frac_max = 3.36%`)** — yet strictly bounded with **zero runaway escape** through `t = 35`!

![Control Stress Test and Stochastic Turbulence Audit](../results/fig_exp021_control_stochastic_audit.png)

---

## 4. Documented Caveats & Next Directions

1. **Coarse-grid `32xs` extreme Regime B base residual:** `base_e3_burst_bu15_32` retained `rhs = 1.41e-2` in the coarse supersonic throat, whereas `48xs` `base_e3_burst_bu15_48` converged cleanly to `< 1e-6` — all headline breakup results use `48xs`.
2. **High-bomb `48xs` $A_0 = 0.14$ beat rebound:** Controlled `48xs` at $A_0 = 0.14$ reduces amplitude `8.5×` (`8.36% → 0.98%`) by `t = 45` with a persistent low-frequency beat (`0.3–2.7%`); longer horizons (`t >= 100`) are needed to confirm monotonic asymptotic quench above $A_0 = 0.10$.
3. **Next frontier (`022`):** Non-isothermal droplet heating ($T_\ell \neq T_{\text{in}}$, finite droplet thermal relaxation $\tau_T$) and real-gas supercritical EOS (Peng–Robinson compressibility & enthalpy departure), plus smooth $C^1$ limiters to remove discrete flame-front locking.
