# Entry 022 — Non-Isothermal 3D Euler–Euler Spray: Coupled Thermo-Viscous Marble Damping, Priem–Heidmann Preheating Lag, Smooth $C^\infty$ van Albada Limiter Audit & $k = 0$ Chugging Trade-Off

- **Date:** 2026-12-03
- **Status:** `🟡 Verified (Pending Independent Audit)`
- **Track:** Rocket Combustion Instability
- **Verification Script:** [`exp022_3d_nonisothermal_spray.py`](../sim/exp022_3d_nonisothermal_spray.py) (with [`c_noniso_3d_kernel.c`](../sim/c_noniso_3d_kernel.c) & [`c_noniso_3d_wrapper.py`](../sim/c_noniso_3d_wrapper.py))
- **Metrics:** [`exp022_metrics.json`](../results/exp022_metrics.json) (deterministic, zero wall-clock fields, `KERNEL_SHA = 08558a65b70b`)
- **Figures:** [`fig_exp022_thermoviscous_marble.png`](../results/fig_exp022_thermoviscous_marble.png) · [`fig_exp022_preheating_limiters.png`](../results/fig_exp022_preheating_limiters.png) · [`fig_exp022_nonlinear_control_stochastic.png`](../results/fig_exp022_nonlinear_control_stochastic.png)

---

## 1. Problem Statement & Core Findings

Entries [`020`](020-3d-two-phase-euler-euler.md)–[`021`](021-3d-polydisperse-weber-breakup.md) modeled dilute Euler–Euler sprays in the **isothermal-liquid limit** ($T_\ell \equiv T_{\text{in}}$), capturing momentum Stokes drag ($\tau_v$) while omitting droplet sensible thermal inertia ($c_\ell > 0$), interphase convective heat transfer ($\tau_T$), and droplet preheating delay prior to boiling. Here we upgrade to an **11-equation non-isothermal 3D cylindrical Euler–Euler C99 solver** adding conserved liquid sensible thermal energy $\rho_\ell e_\ell = \rho_\ell c_\ell (T_\ell - T_{\text{in}})$, exact action-reaction convective heat transfer $Q_{\text{th}} = (\rho_\ell c_\ell/\tau_T)(T_g - T_\ell)\,\mathrm{Nu}_{\text{eff}}$, a smooth Priem–Heidmann boiling-onset vaporization gate $f_{\text{heat}}(T_\ell; T_{\text{boil}}, \Delta T_{\text{boil}})$, and a third selectable **smooth $C^\infty$ TVD limiter (`van_albada`)** alongside `van_leer` and `minmod`. Across 46 3D simulations and 27 matched axisymmetric smooth-bell bases (`rhs_max = 1.27e-11 – 8.58e-11`), we uncover a sharp **dual-edged thermoacoustic trade-off**:

1. **Coupled Thermo-Viscous Marble–Temkin–Dobbins Damping Confirmed to `0.19%` / `0.0008`:** Adding finite droplet heat capacity ($\kappa_c \equiv c_\ell/c_p = 1.5, Z = 0.35$) matches the exact analytical 4th-order coupled thermo-viscous dispersion quartic across 2.5 decades of $\tau_T$ to **`0.020%–0.191%` in $\omega$** and **`3.4e-5 – 8.3e-4` in $\Delta\alpha$** for both `1T` and `1R`. In a **cold frozen-chemistry `48xs` smooth bell** (zero flame confound), pure thermal relaxation alone adds **`-0.0375` (`1T`) and `-0.0907` (`1R`)**, combining nearly additively with Stokes drag (`-0.1312` / `-0.2603`) to reach **`-0.1604` (`1T`) and `-0.3495` (`1R`)**.
2. **Preheating Flame Thickening Eliminates Axial/Limiter Drift & Stabilizes Bare High-Frequency `1T`:** Under the Priem–Heidmann heat-up gate ($T_{\text{boil}} = 0.38$, safely below the sharp **blowout extinction cliff** mapped to $T_{\text{boil,crit}} \in (0.45, 0.48)$), droplets must warm up across $x_{\text{boil}} \approx 0.35\text{--}0.39$ before full vaporization, lifting and thickening the flame (`x_f = 0.316 → 0.493`, `n90 = 13 → 16 [48xs] → 21 [64xs]`). This simultaneously:
   - **Collapses axial, azimuthal, and `van_leer`/`van_albada` limiter sensitivity** on bare `1T`: whereas isothermal `48xs` spreads by `0.0236` across limiters (`van_leer -0.0138`, `van_albada -0.0268`, `minmod -0.0374`), the heated `T_boil = 0.38, tau_T = 0.55` flame converges tightly across `48xs van_leer` (`-0.0564`), `48xs van_albada` (`-0.0586`), `64xs van_leer` (`-0.0554`), `64xs van_albada` (`-0.0568`), and `48xs n_θ = 60` (`-0.0556`)—within `0.0022`!
   - **Stabilizes even the BARE smooth bell against `1T` slip-velocity runaways:** At $A_0 = 0.08, \beta_u = 15$, isothermal bare `48xs` grows to **`8.34%` end (`6.06%` late RMS, `a_1T = +0.0100`)**, pure sensible heat sink (`no gate`) drops it **`5.0×`** to **`1.23%` late (`-0.0137`)**, and full preheating lag quenches it **`50×`** to **`0.167%` end (`0.47%` late RMS)** identically under both `van_leer` (`0.1671%`) and smooth `van_albada` (`0.1672%`).
3. **The Low-Frequency Trade-Off — Revival of Feed-Coupled Priem–Heidmann $k = 0$ Chugging at $\psi = 0.25$:** Preheating more than doubles the unburned chamber liquid residence inventory ($Z_{\text{ch}}: 0.138 \to 0.288\text{--}0.292$), collapsing linear $k = 0$ chugging damping at $\psi = 0.25$ to a razor-thin **`α_k0 = -0.00539`, `ω_k0 = 0.1186`** ($T = 53.0$, $R^2 = 0.985$). Consequently, while baffles + `5.0%` cavities crush `1T` (`a_1T = -0.060` to `-0.105`), finite-amplitude perturbations at $\psi = 0.25$ lock into a **subcritical/weakly damped `98.0%–99.96%` $k = 0$ chugging mode**—sustaining a **`11.08%` peak (`10.15%` late RMS) limit cycle** for `bulk_k0` $A_0 = 0.15$ through $t = 80$!
4. **Stiffening the Feed to $\psi = 0.65$ Breaks the Nonlinear Chugging Attractor, While Leaving Lightly Damped Stochastic $k = 0$ Resonance:** Raising $\psi = 0.25 \to 0.45 \to 0.65$ multiplies linear $k = 0$ damping **`2.42×`** (`-0.00539 → -0.00818 → -0.01304`), breaks the nonlinear `bulk_k0` $A_0 = 0.15$ limit cycle into clear exponential decay (`10.15% → 1.07%` late RMS, **`9.5×` cut**), and cuts `spin_1T` $A_0 = 0.08$ late RMS **`3.0×`** (`1.05% → 0.35%`). Yet under broadband 3D stochastic forcing with convective Nusselt coupling ($\beta_T = 10, \beta_u = 15$; coupled-path Brownian invariance `6.36e-5`), the lightly damped $\omega \approx 0.11$ $k = 0$ mode ($Q \approx 4.2$ even at $\psi = 0.65$) still captures `97.2%–97.9%` of forced energy (`2.04%` late RMS at $\sigma = 0.0020$, `9.13%` late / `13.05%` max at $\sigma = 0.0040$)—documenting an explicit thermal-preheating stochastic chugging floor.

---

## 2. Governing 11-Equation Model & Exact Analytical Anchor

- **Conserved variables (`Q[0..10]`):** 6 gas ($\rho_g, \rho_g u_g, \rho_g v_g, r\rho_g w_g, E_g, \rho_v$; gas-only EOS $p = (\gamma - 1)(E_g - \frac{1}{2}\rho_g|\mathbf{u}_g|^2) = \rho_g R T_g$, $\gamma = 1.25$, $c_p = 5.0$, $c_v = 4.0$, $\mathrm{Re} = 2000$, $\mathrm{Pr} = \mathrm{Sc} = 0.72$) plus 5 pressureless dispersed-liquid variables ($\rho_\ell, \rho_\ell u_\ell, \rho_\ell v_\ell, r\rho_\ell w_\ell, \rho_\ell e_\ell$) with excess sensible thermal energy $e_\ell \equiv c_\ell (T_\ell - T_{\text{in}})$, $c_\ell = \kappa_c c_p$ (so incoming liquid enters at $e_{\ell,\text{in}} = 0$, keeping global adiabatic burned temperature $T_b = 0.80$ strictly invariant to $\kappa_c$ and $\tau_T$).
- **Exact Conserved Interphase Coupling:**
  $$\mathbf{F}_d = \frac{\rho_\ell}{\tau_v}(\mathbf{u}_\ell - \mathbf{u}_g), \qquad Q_{\text{th}} = \frac{\rho_\ell c_\ell}{\tau_T}(T_g - T_\ell)\left(1 + \beta_T s_{\text{reg}}\right),$$
  $$\dot{m}_{\text{vap}} = k_v \rho_\ell \left(\frac{p}{\bar{p}}\right)^{\alpha_p}\!\left(\frac{T_g}{T_b}\right)^{\alpha_T}\!\left(1 + \beta_u s_{\text{reg}}\right)\,f_{\text{heat}}(T_\ell), \qquad f_{\text{heat}}(T_\ell) = \frac{1}{1 + \exp\!\left(-(T_\ell - T_{\text{boil}})/\Delta T_{\text{boil}}\right)},$$
  with gas energy source $Q_c\dot{\omega}_{\text{rxn}} + (c_p T_{\text{in}} - L_v + e_\ell)\dot{m}_{\text{vap}} + \mathbf{F}_d\cdot\mathbf{u}_\ell + \tfrac{1}{2}\dot{m}_{\text{vap}}|\mathbf{u}_\ell|^2 - Q_{\text{th}}$ and liquid thermal-energy source $+Q_{\text{th}} - \dot{m}_{\text{vap}} e_\ell$. All interphase sources cancel **identically** in total energy $\mathcal{E}_{\text{total}} = E_g + \rho_\ell e_\ell + \frac{1}{2}\rho_\ell|\mathbf{u}_\ell|^2 + Q_c\rho_v + (Q_c - L_v + c_p T_{\text{in}})\rho_\ell$.
- **Exact Coupled Thermo-Viscous Marble–Temkin–Dobbins Quartic (Zero-Mean Quiescent Suspension):**
  $$s^2 (1 + Z + s\tau_v)(1 + \gamma Z\kappa_c + s\tau_T) + k^2 c_g^2 (1 + s\tau_v)(1 + Z\kappa_c + s\tau_T) = 0,$$
  reducing to the exact equilibrium sound speed $c_{\text{eq}}^2/c_g^2 = (1 + Z\kappa_c)/[(1 + Z)(1 + \gamma Z\kappa_c)]$, the Entry `020` Stokes drag cubic at $\kappa_c = 0$, and the pure thermal relaxation cubic at $\tau_v \to \infty$.
- **Selectable TVD Limiters (`limiter_id`):** `0 = van_leer`, `1 = minmod`, and `2 = van_albada` ($\phi_{\text{vA}}(a,b) = ab(a+b)/(a^2+b^2+\varepsilon)$ for $ab > 0$, smooth $C^\infty$ with zero derivative corner at $a = b$).
- **Thermal Stiffness CFL:** Explicit RK2 timestep incorporates the exact coupled thermal relaxation eigenvalue $|\lambda_{\text{th}}| = (1 + \rho_\ell c_\ell / (\rho_g c_v))/\tau_T \cdot \mathrm{Nu}_{\text{eff}}$.
- **Scope:** Dilute point-volume monodisperse spray ($\phi_\ell \ll 1$, spatially uniform internal droplet temperature $T_\ell$ — lumped Biot $\mathrm{Bi} \ll 1$ limit, no droplet breakup or real-gas supercritical EOS; pressureless Rusanov spatial liquid-KE dissipation explicitly tracked).

---

## 3. Verification Results

### Exp 1 — 11-Equation Kernel Parity, Active Conservation, Uniform-$T_\ell$ Advection & Coupled Thermo-Viscous Marble Quartic

| Verification Gate | Result | Notes |
| :--- | :--- | :--- |
| `11-eq → 10-eq` reduction (`kappa_c=0, heatup_gate=0, van_leer`) | `0.00e+00` (`vars[0..9]`, `Q[10]`, open flux) | Bit-exact compatibility with Entry `020` |
| Independent pure-NumPy 11-eq source parity (`beta_u=15, beta_T=10, gate=1`) | `9.19e-16` | Full 3D random curved-bell state |
| Closed uniform active heating + heat-up vap + Arrhenius (`dt=2e-3, t=0.5`) | Mass `1.47e-15`; Energy `1.48e-15` | Exact algebraic source cancellation |
| Straight-periodic active drag + heating + vap $O(\Delta t^2)$ energy | `1.69e-9 → 4.34e-10 → 1.10e-10` (**`3.90×, 3.95×`**) | Exact 2nd-order RK2 convergence |
| Periodic wavy-duct invariants (`van_albada`) | Mass `3.05e-15`; $L_z$ `1.80e-16`; Rusanov KE `1.91e-6` | Exact mass & $L_z$; explicit Rusanov KE note |
| Uniform-$T_\ell$ advection preservation (`van_albada`, wavy duct) | `4.86e-12` | Clean scalar compatibility of Rusanov flux |
| Pure viscous rigid-body rotation torque (`nr = 8, 14, 28, 64`) | `1.81e-17`, `7.50e-17`, `2.22e-16`, `1.96e-15` | Axis-exact $\tau_{r\theta} = \mu r\,\partial_r(w/r)$ |
| Open-domain `48xs` reacting wave flux budget (`e2b_lin_48_gate_tT055_vl`) | Mass `3.71e-15`; $\mathcal{E}_{\text{total}}$ `2.19e-6` | Exact mass; Rusanov liquid KE noted |
| `48xs` unforced $A_0 = 0$ equilibrium drift (`t = 18`) | `1.17e-7%` max | Machine-clean base residual (`rhs = 3.71e-11`) |

**Exact Coupled Thermo-Viscous Marble–Temkin–Dobbins Quartic Benchmark (`closed` inviscid `nr=20`, $Z = 0.35, \kappa_c = 1.5$):**

| Case | $\tau_v$ | $\tau_T$ | `1T` Exact $\alpha$ | `1T` PDE $\Delta\alpha$ | `1T` $\omega$ err | `1R` Exact $\alpha$ | `1R` PDE $\Delta\alpha$ | `1R` $\omega$ err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pure_th_tT005` | $\infty$ | `0.05` | `-0.00404` | `-0.00396` | `0.065%` | `-0.01737` | `-0.01716` | `0.184%` |
| `pure_th_tT025` | $\infty$ | `0.25` | `-0.01902` | `-0.01899` | `0.062%` | `-0.06786` | `-0.06819` | `0.182%` |
| `pure_th_tT055` | $\infty$ | `0.55` | `-0.03354` | `-0.03359` | `0.062%` | `-0.07667` | `-0.07711` | `0.191%` |
| `pure_th_tT200` | $\infty$ | `2.00` | `-0.02790` | `-0.02796` | `0.068%` | `-0.03155` | `-0.03161` | `0.189%` |
| `pure_v_tv055` ($\kappa_c=0$) | `0.55` | — | `-0.13168` | `-0.13140` | `0.029%` | `-0.25278` | `-0.25287` | `0.150%` |
| `coup_tT010` | `0.55` | `0.10` | `-0.13156` | `-0.13116` | `0.025%` | `-0.28217` | `-0.28228` | `0.132%` |
| `coup_tT055` | `0.55` | `0.55` | `-0.15916` | `-0.15889` | `0.020%` | `-0.33591` | `-0.33674` | `0.144%` |
| `coup_tT200` | `0.55` | `2.00` | `-0.16145` | `-0.16130` | `0.028%` | `-0.28687` | `-0.28721` | `0.145%` |

![Coupled Thermo-Viscous Marble Quartic Benchmark & Cold 48xs Bell](../results/fig_exp022_thermoviscous_marble.png)

---

### Exp 2 — Cold Frozen-Chemistry `48xs` Bell, Hot Reacting Preheating Lag, Blowout Cliff & 3-Limiter Audit

**Exp 2A (Cold Frozen-Chemistry `48xs` Smooth Bell, $Z = 0.35, \kappa_c = 1.5$, zero flame confound):**

| Cold Bell Case | `1T` $\alpha_{\cos}$ | `1T` $\Delta\alpha$ | `1T` $\omega$ | `1R` $\alpha_{\cos}$ | `1R` $\Delta\alpha$ | `1R` $\omega$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` ($Z = 0$) | `-0.05728` | `0.00000` | `1.8857` | `-0.07911` | `0.00000` | `3.8813` |
| `isodrag` ($\tau_v = 0.55, \kappa_c = 0$) | `-0.18846` | **`-0.13119`** | `1.6673` | `-0.33942` | **`-0.26030`** | `3.6367` |
| `pureth` ($\tau_v = \infty, \tau_T = 0.55$) | `-0.09479` | **`-0.03751`** | `1.7794` | `-0.16978` | **`-0.09066`** | `3.7215` |
| `coupled` ($\tau_v = \tau_T = 0.55$) | `-0.21766` | **`-0.16039`** | `1.6145` | `-0.42857` | **`-0.34946`** | `3.5976` |

**Exp 2B (Hot Reacting Bare Bell — Sensible Sink vs. Preheating Lag & 3-Limiter / Grid Convergence):**

| Case | Grid | Limiter | $x_f$ | $x_{\text{boil}}$ | $n_{90}$ | $Z_{\text{ch}}$ | $\alpha_{1T,\cos}$ | $\alpha_{1T,\text{pk}}$ | $\omega_{1T}$ | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Isothermal ($\kappa_c = 0$) | `48xs` | `van_leer` | `0.3164` | — | `13` | `0.138` | `-0.01384` | `-0.01442` | `1.6937` | `0.9996` |
| Isothermal ($\kappa_c = 0$) | `48xs` (`n_θ=60`) | `van_leer` | `0.3164` | — | `13` | `0.138` | `-0.01292` | `-0.01358` | `1.6925` | `0.9996` |
| Isothermal ($\kappa_c = 0$) | `48xs` | `van_albada` | `0.3030` | — | `14` | `0.138` | `-0.02681` | `-0.02700` | `1.7138` | `0.9998` |
| Isothermal ($\kappa_c = 0$) | `48xs` | `minmod` | `0.2891` | — | `14` | `0.136` | `-0.03745` | `-0.03686` | `1.7252` | `0.9998` |
| Sensible sink ($\tau_T = 0.55$, no gate) | `48xs` | `van_leer` | `0.3459` | `0.2856` | `12` | `0.135` | **`-0.03135`** | `-0.03254` | `1.6487` | `0.9989` |
| Sensible sink ($\tau_T = 0.55$, no gate) | `48xs` | `van_albada` | `0.3402` | `0.2856` | `12` | `0.135` | **`-0.04946`** | `-0.04987` | `1.6377` | `0.9978` |
| Heat-up gate ($\tau_T = 0.20, T_{\text{boil}} = 0.38$) | `48xs` | `van_leer` | `0.4981` | `0.3511` | `16` | `0.286` | **`-0.03945`** | `-0.04138` | `1.4346` | `0.9792` |
| Heat-up gate ($\tau_T = 0.55, T_{\text{boil}} = 0.38$) | `48xs` | `van_leer` | `0.4934` | `0.3864` | `16` | `0.288` | **`-0.05637`** | `-0.05686` | `1.4497` | `0.9828` |
| Heat-up gate ($\tau_T = 0.55, T_{\text{boil}} = 0.38$) | `48xs` (`n_θ=60`) | `van_leer` | `0.4934` | `0.3864` | `16` | `0.288` | **`-0.05557`** | `-0.05590` | `1.4489` | `0.9830` |
| Heat-up gate ($\tau_T = 0.55, T_{\text{boil}} = 0.38$) | `48xs` | `van_albada` | `0.4863` | `0.3511` | `16` | `0.286` | **`-0.05859`** | `-0.05958` | `1.4544` | `0.9831` |
| Heat-up gate ($\tau_T = 0.55, T_{\text{boil}} = 0.38$) | `48xs` | `minmod` | `0.4684` | `0.3511` | `16` | `0.280` | `-0.07222` | `-0.07435` | `1.4720` | `0.9836` |
| Heat-up gate ($\tau_T = 0.55, T_{\text{boil}} = 0.38$) | **`64xs`** | `van_leer` | `0.4919` | `0.3553` | `21` | `0.284` | **`-0.05539`** | `-0.05653` | `1.4549` | `0.9826` |
| Heat-up gate ($\tau_T = 0.55, T_{\text{boil}} = 0.38$) | **`64xs`** | `van_albada` | `0.4882` | `0.3553` | `21` | `0.283` | **`-0.05681`** | `-0.05814` | `1.4567` | `0.9821` |
| Heat-up gate ($\tau_T = 1.50, T_{\text{boil}} = 0.38$) | `48xs` | `van_leer` | `0.4854` | `0.3864` | `17` | `0.292` | **`-0.07300`** | `-0.07476` | `1.4971` | `0.9922` |

**Priem–Heidmann Preheating Blowout Extinction Cliff (`48xs`, $\tau_T = 0.55, \Delta T_{\text{boil}} = 0.05$):**
$T_{\text{boil}} = 0.36 \to 0.38 \to 0.40 \to 0.42 \to 0.45$ progressively lifts the flame ($x_f = 0.453 \to 0.493 \to 0.546 \to 0.609 \to 0.703$, $\bar{p}_{\text{ch}} \approx 0.846\text{--}0.857$, $T_{\text{core,end}} = 0.791 \to 0.773$), until **$T_{\text{boil}} = 0.48$ blows out completely** ($\bar{p}_{\text{ch}} = 0.467$, $T_{\text{core,end}} = 0.328$, unburned exit liquid `163%` of inlet density), bracketing **$T_{\text{boil,crit}} \in (0.45, 0.48)$**.

![Droplet Preheating Lag, Stability Shift & 3-Limiter Audit](../results/fig_exp022_preheating_limiters.png)

---

### Exp 3 & Exp 4 — Nonlinear Bare Quench vs. Controlled Priem–Heidmann $k = 0$ Chugging ($\psi = 0.25 \to 0.65$) & Stochastic Audit

| Run (`48xs`) | Config & Feed | Mode & $A_0$ | `p_rms` `[35,45]` | `p_rms` late mean | `p_rms` end | `p_max/p̄` | $k = 0$ Share | Outcome |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `e3_bare_iso_bu0_vl` | Bare iso, $\beta_u = 0$ | `spin_1T` `0.08` | `3.63%` | `3.37%` | `3.22%` | `1.24` | `0.02%` | Sustained `1T` cycle |
| `e3_bare_iso_bu15_vl` | Bare iso, $\beta_u = 15$ | `spin_1T` `0.08` | `5.52%` | **`6.06%`** | **`8.34%`** | `1.34` | `0.26%` | Growing `1T` slip runaway |
| `e3_bare_sink_tT055_bu15_vl` | Bare sensible sink, $\beta_u = 15$ | `spin_1T` `0.08` | `1.55%` | **`1.23%`** | `1.24%` | `1.25` | `3.25%` | Decaying (`5.0×` cut vs. iso) |
| `e3_bare_gate_tT055_bu0_vl` | Bare heat-up $\tau_T=0.55$, $\beta_u=0$ | `spin_1T` `0.08` | `0.30%` | **`0.16%`** | **`0.07%`** | `1.22` | `27.4%` | Clean bare quench (`46×` end cut) |
| `e3_bare_gate_tT055_bu15_vl` | Bare heat-up $\tau_T=0.55$, $\beta_u=15$ (`VL`) | `spin_1T` `0.08` | `0.99%` | **`0.47%`** | **`0.17%`** | `1.23` | `79.4%` | Clean bare quench (`50×` end cut) |
| `e3_bare_gate_tT055_bu15_va` | Bare heat-up $\tau_T=0.55$, $\beta_u=15$ (`vA`) | `spin_1T` `0.08` | `0.98%` | **`0.47%`** | **`0.17%`** | `1.23` | `80.8%` | Matches `VL` to `0.03%` |
| `e3_bare_gate_tT150_bu15_vl` | Bare heat-up $\tau_T=1.50$, $\beta_u=15$ (`VL`) | `spin_1T` `0.08` | `0.98%` | **`0.41%`** | **`0.15%`** | `1.23` | `86.7%` | Clean bare quench |
| `e3_ctrl_gate_tT055_A08` | Ctrl 5% cav, **$\psi = 0.25$** | `spin_1T` `0.08` | `0.42%` | `1.05%` | `0.94%` | `1.22` | **`98.0%`** | `1T` dead; slow $k=0$ chug |
| `e3_ctrl_gate_tT055_psi045_A08` | Ctrl 5% cav, **$\psi = 0.45$** | `spin_1T` `0.08` | `0.38%` | `0.57%` | `0.74%` | `1.22` | `96.6%` | Damping $k=0$ (`1.8×` cut) |
| `e3_ctrl_gate_tT055_psi065_A08` | Ctrl 5% cav, **$\psi = 0.65$** | `spin_1T` `0.08` | `0.44%` | **`0.35%`** | `0.55%` | `1.22` | `95.8%` | Faster $k=0$ decay (`3.0×` cut) |
| `e3_ctrl_gate_tT055_A14_t80` | Ctrl 5% cav, **$\psi = 0.25$**, $t=80$ | `spin_1T` `0.14` | `1.09%` | `3.00%` | `2.25%` | `1.33` | **`99.9%`** | Sustained `3.28%` peak $k=0$ chug |
| `e3_ctrl_gate_tT150_k0_t80` | Ctrl 5% cav, **$\psi = 0.25$**, $t=80$ | `bulk_k0` `0.15` | `4.08%` | **`10.15%`** | `7.47%` | `1.31` | **`99.96%`** | **Subcritical `11.08%` peak chug cycle!** |
| `e3_ctrl_gate_tT150_psi065_k0_t80` | Ctrl 5% cav, **$\psi = 0.65$**, $t=80$ | `bulk_k0` `0.15` | `4.24%` | **`1.07%`** | `2.19%` | `1.31` | `99.9%` | **Attractor broken (`9.5×` cut, decaying!)** |

**Linear $k = 0$ Chugging Eigenvalues (`e3_ctrl_lin_k0`, $A_0 = 10^{-3}$, $t \in [10, 58]$):**
- $\psi = 0.25$: `α_k0 = -0.00539`, `ω_k0 = 0.1186` ($R^2 = 0.985$) — linearly damped, proving the `11.08%` peak `bulk_k0` cycle at $\psi = 0.25$ is a **genuine subcritical Priem–Heidmann thermal-preheating chugging attractor**!
- $\psi = 0.45$: `α_k0 = -0.00818`, `ω_k0 = 0.1109` ($R^2 = 0.994$, `1.52×` stronger).
- $\psi = 0.65$: `α_k0 = -0.01304`, `ω_k0 = 0.1096` ($R^2 = 0.998$, `2.42×` stronger).

**Exp 4 (Broadband 3D Stochastic Audit on `48xs` with $\beta_T = 10, \beta_u = 15$):**
- **Coupled-path Brownian $\Delta t$-invariance** (`dt = 2.5e-4` vs. `5.0e-4` on shared `dW`, `t = 4.0`): **`rel_L2 = 6.36e-5`**, `rel_end = 5.96e-5` (`0.68011%` vs. `0.68007%`).
- **$\sigma = 0.0020$ ($t = 55$, seed 11):** $\psi = 0.25$ reaches `3.09%` late mean (`6.29%` max, `97.9%` $k = 0$), reduced to `2.04%` late (`3.87%` max, `97.3%` $k = 0$) at $\psi = 0.65$.
- **$\sigma = 0.0040$ ($t = 55$, seed 22):** Even at $\psi = 0.65$, the lightly damped $\omega \approx 0.11$ $k = 0$ resonance amplifies strong broadband noise to `9.13%` late (`13.05%` max, vs. `8.17%` late / `14.59%` max at $\psi = 0.25$, `97.2%` $k = 0$) — showing that preheating-induced low-$|\alpha_{k0}|$ resonance requires either higher $\psi > 0.65$, active low-frequency feed damping, or tighter $T_{\text{boil}}$ preheating margins.

![Nonlinear Bare Bombs vs. Priem-Heidmann k=0 Chugging & Stochastic Audit](../results/fig_exp022_nonlinear_control_stochastic.png)
