# Entry 022 — Non-Isothermal 3D Euler–Euler Spray: Coupled Thermo-Viscous Marble Damping, Liquid-Loading vs. Preheating Decomposition & Supercritical $k = 0$ Chugging Trade-Off

- **Date:** 2026-12-03 *(Peer Review #19 Hardened: 2026-12-05)*
- **Status:** `✅ Verified (Peer Review #19 Hardened)`
- **Track:** Rocket Combustion Instability
- **Verification Script:** [`exp022_3d_nonisothermal_spray.py`](../sim/exp022_3d_nonisothermal_spray.py) (with [`c_noniso_3d_kernel.c`](../sim/c_noniso_3d_kernel.c) & [`c_noniso_3d_wrapper.py`](../sim/c_noniso_3d_wrapper.py))
- **Metrics:** [`exp022_metrics.json`](../results/exp022_metrics.json) (deterministic bit-exact JSON, `allow_nan=False`, zero `wall_s`, `KERNEL_SHA = 2b379a35707b`, `SCRIPT_SHA = ed75526b36b5`)
- **Peer Review Receipt:** [`reviews/peer-review-19-rocket-022.md`](../../reviews/peer-review-19-rocket-022.md) (Independent Claude Opus 5.5 read-only audit; all 17 checklist items hardened across 66 3D simulations + 35 converged axisymmetric bases)
- **Figures:** [`fig_exp022_thermoviscous_marble.png`](../results/fig_exp022_thermoviscous_marble.png) · [`fig_exp022_preheating_limiters.png`](../results/fig_exp022_preheating_limiters.png) · [`fig_exp022_nonlinear_control_stochastic.png`](../results/fig_exp022_nonlinear_control_stochastic.png)

---

## 1. Problem Statement & Hardened Findings

Entries [`020`](020-3d-two-phase-euler-euler.md)–[`021`](021-3d-polydisperse-weber-breakup.md) modeled dilute Euler–Euler sprays in the **isothermal-liquid limit** ($T_\ell \equiv T_{\text{in}}$), capturing Stokes drag ($\tau_v$) while omitting droplet sensible thermal inertia ($c_\ell > 0$), convective interphase heat transfer ($\tau_T$), and droplet preheating lag prior to rapid vaporization. Here we upgrade to an **11-equation non-isothermal 3D cylindrical Euler–Euler C99 solver** adding conserved liquid sensible thermal energy $\rho_\ell e_\ell = \rho_\ell c_\ell (T_\ell - T_{\text{in}})$, action-reaction convective heat transfer $Q_{\text{th}} = (\rho_\ell c_\ell/\tau_T)(T_g - T_\ell)(1 + \beta_T s_{\text{reg}})$, a **smooth vaporization-onset sigmoid** $f_{\text{vap}}(T_\ell; T_{\text{boil}}, \Delta T_{\text{boil}})$ (a smooth heuristic ramp—not a hard Clausius–Clapeyron wet-bulb clamp, with $f_{\text{vap}}(T_{\text{in}}) = 0.282$ at nominal $T_{\text{boil}} = 0.38$), and a third selectable TVD limiter (`van_albada`, $C^\infty$ for $ab > 0$ and $C^0$ at $ab = 0$) alongside `van_leer` and `minmod`. Following independent **Peer Review #19** (36-config full 11-eq pure-NumPy RHS parity `≤ 2.24e-15`, symbolic quartic exactness, and 17 hardening items), we executed a hardened **66-run 3D suite + 35 converged axisymmetric bases** (`rhs_max = 8.52e-12 – 8.58e-11`), establishing five verified findings:

1. **Coupled Thermo-Viscous Marble–Temkin–Dobbins Quartic Confirmed to `0.053%` Clean-Normalized $\omega$ & Convergent Radial Refinement:** Adding finite droplet heat capacity ($\kappa_c \equiv c_\ell/c_p = 1.5, Z = 0.35$) matches the exact 4th-order coupled thermo-viscous dispersion quartic across 2.5 decades of $\tau_T$ to **`0.0006%–0.053%` clean-normalized $\omega$ error** (`0.020%–0.191%` raw) and **`3.4e-5 – 8.3e-4` in $\Delta\alpha$** for `1T` and `1R`, converging monotonically across `nr = 14 → 20 → 28` (`1T Δα` err: `7.50e-4 → 2.73e-4 → 4.35e-5`; `1R`: `2.02e-3 → 8.29e-4 → 3.27e-4`). In a **cold frozen-chemistry `48xs` smooth bell** (no flame confound; actual $Z_{\text{ch}}$ tracked because lower $\bar{p}_{\text{ch}}$ shifts gas density and isentropic inlet cooling drops `pureth` $T_\ell$ to `0.777`), loading-normalized attenuation $-\Delta\alpha/Z_{\text{ch}}$ is `0.364 / 0.722` (`isodrag`, $Z_{\text{ch}} = 0.361$), `0.087 / 0.211` (`pureth`, $Z_{\text{ch}} = 0.429$), and `0.445 / 0.970` (`coupled`, $Z_{\text{ch}} = 0.360$) for `1T / 1R`, matching local-quartic predictions within `0.0003–0.0021`.
2. **$2\times 2$ Bare-`1T` Mechanism Decomposition (Peer Review #19 C2) — Doubled Liquid Loading Drives `86.6%` of the Shift:** Under the vaporization-onset sigmoid ($T_{\text{boil}} = 0.38$, below the sharp **converged blowout cliff** at **$T_{\text{boil,crit}} \in (0.47, 0.48)$**, `t_max = 1200`), preheating lifts the flame (`x_f = 0.316 → 0.493`) and doubles unburned chamber liquid inventory ($Z_{\text{ch}}: 0.138 \to 0.288$). A controlled $2\times 2$ decomposition using a **matched-$Z_{\text{ch}}$ isothermal control** (`kv = 0.143`, $Z_{\text{ch}} = 0.2873$ vs. `0.2880`) proves that **passive loading-driven drag/thermal attenuation accounts for `86.6%` (`-0.0368` of `-0.0425`) of the linear bare-`1T` stabilization** (`48_iso_vl: -0.0138` → `48_iso_matchZ_vl: -0.0507` [local quartic `-0.0530`] → `48_gate_tT055_vl: -0.0564`), while fixed-$Z$ sensible heat exchange (`48_sink_tT055_vl`, $Z_{\text{ch}} = 0.135$) contributes `-0.0175` linearly and cuts bare $\beta_u = 15$ bombs `5.0×` (`6.06% → 1.23%`). In nonlinear bare `spin_1T` bombs ($A_0 = 0.08, \beta_u = 15$), matched-$Z$ isothermal already cuts late RMS `11.0×` (`6.06% → 0.55%`), and full sigmoid preheating reaches `0.47%` (`0.167%` end, agreeing across `VL`/`vA` to `0.03%`, and still quenching at $\beta_u = 25$ [`0.78%`] and $A_0 = 0.14$ [`1.40%` late / `0.59%` end]).
3. **Like-for-Like Limiter & `48xs → 64xs` Convergence Audit (M3/M6):** Thickening the heated flame (`n90 = 16 [48xs] → 21 [64xs]`) collapses **`van_leer`/`van_albada` smooth-limiter spread** from `0.0130` (`48xs` iso) / `0.0075` (`64xs` iso: `+0.0001` vs. `-0.0074`) down to **`0.0022` (`48xs` heated) and `0.0014` (`64xs` heated: `-0.0554` vs. `-0.0568`)**, and reduces the **`48xs → 64xs` axial shift `14.3×`** (`+0.0139` iso vs. `+0.0010` heated, `n_θ = 60` `-0.0556`). Diffusive `minmod` still sits `0.0159` below `van_leer` (`-0.0722` vs. `-0.0564`, 3-limiter spread `0.0236 → 0.0159`).
4. **Cavity Retuning (`M5`) & Supercritical Thermal-Preheating $k = 0$ Chugging (`C1` — Retracting Subcritical Claim):** Because preheating drops the chamber `1T` frequency from `1.69` to `1.45`, retuning `CAV_5PCT` from `wH = 1.69` to **`wH = 1.45`** boosts linear controlled `1T` envelope damping **`5.66×`** (`-0.0243 → -0.1376`, cosine `-0.0490 → -0.3429`). Extending linear $k = 0$ stability fits to **`t = 160` ($\ge 3$ full periods) with offset-aware 4-window fitting** (`R^2_min ≥ 0.999987`) refutes the initial short-window `t = 58` subcritical claim: at $\psi = 0.25$, **BOTH $\tau_T = 0.55$ (`α_k0 = +0.00075`, $\omega = 0.1378$) AND $\tau_T = 1.50$ (`+0.00169`, $\omega = 0.1387$) are LINEARLY UNSTABLE**, crossing neutrality at **$\psi_{\text{crit}}(\tau_T = 0.55) \approx 0.258 \in (0.25, 0.30)$** and **$\psi_{\text{crit}}(\tau_T = 1.50) \approx 0.270 \in (0.25, 0.35)$**! Accordingly, all three controlled $\psi = 0.25$ runs extended to **`t = 160`** grow monotonically (`spin_1T A0=0.08`: `1.14% → 1.27%` peaks; `A0=0.14`: `3.04% → 3.69%`; `bulk_k0 A0=0.15, tau_T=1.50`: `10.62% → 12.71%`, `99.93%` $k = 0$), proving **supercritical feed-coupled thermal-preheating chugging**. Stiffening to **$\psi = 0.65$** (`α_k0 = -0.0188` / `-0.0177`) monotonically quenches both `bulk_k0 A0=0.15` (`15.89% → 0.93%` peaks, `0.55%` `[120,160]` RMS, **`13.5×` cut**) and `spin_1T A0=0.14` (`2.53% → 0.31%` peaks, `0.20%` RMS, **`10.9×` cut**).
5. **3-Seed Long-Horizon (`t = 200`) Stationary Stochastic Audit (`C3`):** With coupled-path Brownian $\Delta t$-invariance verified to **`rel_L2 = 6.21e-5`** (`retuned wH = 1.45`), 3-seed (`11, 22, 33`) stationary ensembles over `t ∈ [100, 200]` at $\sigma = 0.0040$ (`beta_T = 10, beta_u = 15`) show that stiffening $\psi = 0.25 \to 0.65$ lowers mean stationary chamber RMS **`1.52×`** (**`8.44 ± 2.36%`** [range `7.05–11.16%`, peak mean `17.77%`, `p_max = 1.32–1.41`] vs. **`5.55 ± 3.08%`** [range `3.42–9.08%`, peak mean `13.21%`, `p_max = 1.25–1.35`], PSD peak $\omega = 0.125$, `91–99%` $k = 0$), while large seed-to-seed variance (seed 33 hits `9.08%` mean / `20.1%` peak even at $\psi = 0.65$) confirms an active low-frequency stochastic chugging floor (`2.56 ± 0.73%` at $\sigma = 0.0020, t = 160, \psi = 0.65$).

---

## 2. Governing 11-Equation Model & Exact Analytical Anchor

- **Conserved variables (`Q[0..10]`):** 6 gas ($\rho_g, \rho_g u_g, \rho_g v_g, r\rho_g w_g, E_g, \rho_v$; gas-only EOS $p = (\gamma - 1)(E_g - \frac{1}{2}\rho_g|\mathbf{u}_g|^2) = \rho_g R T_g$, $\gamma = 1.25$, $c_p = 5.0$, $c_v = 4.0$, $\mathrm{Re} = 2000$, $\mathrm{Pr} = \mathrm{Sc} = 0.72$) plus 5 pressureless dispersed-liquid variables ($\rho_\ell, \rho_\ell u_\ell, \rho_\ell v_\ell, r\rho_\ell w_\ell, \rho_\ell e_\ell$) with excess sensible thermal energy $e_\ell \equiv c_\ell (T_\ell - T_{\text{in}})$, $c_\ell = \kappa_c c_p$ (inlet $e_{\ell,\text{in}} = 0$, keeping global adiabatic burned temperature $T_b = 0.80$ strictly invariant to $\kappa_c$ and $\tau_T$).
- **Exact Conserved Interphase Coupling:**
  $$\mathbf{F}_d = \frac{\rho_\ell}{\tau_v}(\mathbf{u}_\ell - \mathbf{u}_g), \qquad Q_{\text{th}} = \frac{\rho_\ell c_\ell}{\tau_T}(T_g - T_\ell)\left(1 + \beta_T s_{\text{reg}}\right),$$
  $$\dot{m}_{\text{vap}} = k_v \rho_\ell \left(\frac{p}{\bar{p}}\right)^{\alpha_p}\!\left(\frac{T_g}{T_b}\right)^{\alpha_T}\!\left(1 + \beta_u s_{\text{reg}}\right)\,f_{\text{vap}}(T_\ell), \qquad f_{\text{vap}}(T_\ell) = \frac{1}{1 + \exp\!\left(-(T_\ell - T_{\text{boil}})/\Delta T_{\text{boil}}\right)},$$
  with gas energy source $Q_c\dot{\omega}_{\text{rxn}} + (c_p T_{\text{in}} - L_v + e_\ell)\dot{m}_{\text{vap}} + \mathbf{F}_d\cdot\mathbf{u}_\ell + \tfrac{1}{2}\dot{m}_{\text{vap}}|\mathbf{u}_\ell|^2 - Q_{\text{th}}$ and liquid thermal-energy source $+Q_{\text{th}} - \dot{m}_{\text{vap}} e_\ell$. All interphase sources cancel **identically** in total energy $\mathcal{E}_{\text{total}} = E_g + \rho_\ell e_\ell + \frac{1}{2}\rho_\ell|\mathbf{u}_\ell|^2 + Q_c\rho_v + (Q_c - L_v + c_p T_{\text{in}})\rho_\ell$. Note that $f_{\text{vap}}(T_\ell)$ is a smooth vaporization-onset sigmoid ($f_{\text{vap}}(T_{\text{in}}) = 0.282$ at $T_{\text{in}} = 1/3, T_{\text{boil}} = 0.38, \Delta T_{\text{boil}} = 0.05$), and $T_\ell$ is not wet-bulb clamped.
- **Exact Coupled Thermo-Viscous Marble–Temkin–Dobbins Quartic (Zero-Mean Quiescent Suspension):**
  $$s^2 (1 + Z + s\tau_v)(1 + \gamma Z\kappa_c + s\tau_T) + k^2 c_g^2 (1 + s\tau_v)(1 + Z\kappa_c + s\tau_T) = 0,$$
  reducing to equilibrium sound speed $c_{\text{eq}}^2/c_g^2 = (1 + Z\kappa_c)/[(1 + Z)(1 + \gamma Z\kappa_c)]$, Entry `020`'s Stokes drag cubic at $\kappa_c = 0$, and the pure thermal relaxation cubic at $\tau_v \to \infty$.
- **Selectable TVD Limiters (`limiter_id`):** `0 = van_leer`, `1 = minmod`, and `2 = van_albada` ($\phi_{\text{vA}}(a,b) = ab(a+b)/(a^2+b^2+\varepsilon)$ for $ab > 0$, `0` for $ab \le 0$: $C^\infty$ on $ab > 0$ and $C^0$ at $ab = 0$, gentler cap `1.207` vs. `2.0`).
- **Hardened Explicit Stiffness CFL:** Includes coupled thermal eigenvalue $(1 + \rho_\ell c_\ell/(\rho_g c_v))(1 + \beta_T s_{\text{reg}})/\tau_T$ **and** slip-enhanced vaporization stiffness $k_v (p/\bar{p})^{\alpha_p}\sqrt{T_g/T_b}(1 + \beta_u s_{\text{reg}}) f_{\text{vap}}$ in both 3D (`ni_max_inv_dt_c`) and axisymmetric (`ni_relax_axi_block_c`) kernels.
- **Scope:** Dilute point-volume monodisperse spray ($\phi_\ell \ll 1$, lumped Biot $\mathrm{Bi} \ll 1$ internal droplet temperature, ideal-gas EOS, no wet-bulb clamp or supercritical real-gas effects; pressureless Rusanov liquid-KE dissipation explicitly tracked).

---

## 3. Verification Results

### Exp 1 — 11-Equation Kernel Parity, Active Conservation, Uniform-$T_\ell$ Advection & Coupled Marble Quartic

| Verification Gate | Result | Notes |
| :--- | :--- | :--- |
| `11-eq → 10-eq` reduction (`kappa_c=0, heatup_gate=0, van_leer`) | `0.00e+00` (`vars[0..9]`, `Q[10]`, open flux) | Bit-exact compatibility with Entry `020` |
| Independent pure-NumPy 11-eq source parity (`beta_u=15, beta_T=10, gate=1`) | `9.19e-16` (Review #19 full 11-eq RHS `≤ 2.24e-15` across 36 configs) | Full 3D random curved-bell state |
| Closed uniform active heating + sigmoid vap + Arrhenius (`dt=2e-3, t=0.5`) | Mass `1.47e-15`; Energy `1.48e-15` | Exact algebraic source cancellation |
| Straight-periodic active drag + heating + vap $O(\Delta t^2)$ energy | `1.69e-9 → 4.34e-10 → 1.10e-10` (**`3.90×, 3.95×`**) | Exact 2nd-order RK2 convergence |
| Periodic wavy-duct invariants (`van_albada`) | Mass `3.05e-15`; $L_z$ `1.80e-16`; Rusanov KE `1.91e-6` | Exact mass & $L_z$; explicit Rusanov KE note |
| Uniform-$T_\ell$ advection preservation (`van_albada`, wavy duct) | `4.86e-12` | Clean scalar compatibility of Rusanov flux |
| Pure viscous rigid-body rotation torque (`nr = 8, 14, 28, 64`) | `1.81e-17`, `7.50e-17`, `2.22e-16`, `1.96e-15` | Axis-exact $\tau_{r\theta} = \mu r\,\partial_r(w/r)$ |
| Open-domain `48xs` reacting wave flux budget (`e2b_lin_48_gate_tT055_vl`) | Mass `3.71e-15`; $\mathcal{E}_{\text{total}}$ `2.19e-6` | Exact mass; Rusanov liquid KE noted |
| `48xs` unforced $A_0 = 0$ equilibrium drift (`t = 18`) | **`1.85e-8%`** max | Machine-clean base residual (`rhs = 3.71e-11`) |

**Exact Coupled Thermo-Viscous Marble Quartic Benchmark (`closed` inviscid `nr=20`, $Z = 0.35, \kappa_c = 1.5$):**

| Case | $\tau_v$ | $\tau_T$ | `1T` Exact $\alpha$ | `1T` PDE $\Delta\alpha$ | `1T` Norm $\omega$ err | `1R` Exact $\alpha$ | `1R` PDE $\Delta\alpha$ | `1R` Norm $\omega$ err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pure_th_tT005` | $\infty$ | `0.05` | `-0.00404` | `-0.00396` | `0.0006%` (`0.065%` raw) | `-0.01737` | `-0.01716` | `0.0008%` (`0.184%` raw) |
| `pure_th_tT025` | $\infty$ | `0.25` | `-0.01902` | `-0.01899` | `0.0033%` (`0.062%` raw) | `-0.06786` | `-0.06819` | `0.0034%` (`0.182%` raw) |
| `pure_th_tT055` | $\infty$ | `0.55` | `-0.03354` | `-0.03359` | `0.0034%` (`0.062%` raw) | `-0.07667` | `-0.07711` | `0.0055%` (`0.191%` raw) |
| `pure_th_tT200` | $\infty$ | `2.00` | `-0.02790` | `-0.02796` | `0.0022%` (`0.068%` raw) | `-0.03155` | `-0.03161` | `0.0044%` (`0.189%` raw) |
| `pure_v_tv055` ($\kappa_c=0$) | `0.55` | — | `-0.13168` | `-0.13140` | `0.0366%` (`0.029%` raw) | `-0.25278` | `-0.25287` | `0.0348%` (`0.150%` raw) |
| `coup_tT010` | `0.55` | `0.10` | `-0.13156` | `-0.13116` | `0.0405%` (`0.025%` raw) | `-0.28217` | `-0.28228` | `0.0531%` (`0.132%` raw) |
| `coup_tT055` | `0.55` | `0.55` | `-0.15916` | `-0.15889` | `0.0452%` (`0.020%` raw) | `-0.33591` | `-0.33674` | `0.0410%` (`0.144%` raw) |
| `coup_tT200` | `0.55` | `2.00` | `-0.16145` | `-0.16130` | `0.0373%` (`0.028%` raw) | `-0.28687` | `-0.28721` | `0.0402%` (`0.145%` raw) |

**Radial Refinement (`coup_tT055`, `nr = 14 → 20 → 28`):** `1T |Δα err|`: `7.50e-4 → 2.73e-4 → 4.35e-5` (norm $\omega$: `0.088% → 0.045% → 0.025%`); `1R |Δα err|`: `2.02e-3 → 8.29e-4 → 3.27e-4` (norm $\omega$: `0.098% → 0.041% → 0.019%`).

![Coupled Thermo-Viscous Marble Quartic Benchmark & Cold 48xs Bell](../results/fig_exp022_thermoviscous_marble.png)

---

### Exp 2 — Cold Frozen-Chemistry `48xs` Bell, $2\times 2$ Bare-`1T` Mechanism Decomposition, Converged Blowout Cliff & Like-for-Like Limiter/Grid Audit

**Exp 2A (Cold Frozen-Chemistry `48xs` Smooth Bell — no flame confound; actual base $\bar{p}_{\text{ch}}, T_{\text{core}}, T_\ell, Z_{\text{ch}}$ reported):**

| Cold Bell Case | $\bar{p}_{\text{ch}}$ | $T_{\text{core,end}}$ | $T_{\ell,\text{end}}$ | Actual $Z_{\text{ch}}$ | `1T` $\Delta\alpha$ (`-Δα/Z`) | Local Quartic `1T` | `1R` $\Delta\alpha$ (`-Δα/Z`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` | `0.848` | `0.807` | `0.800` | `0.000` | `0.0000` (`0.000`) | `0.0000` | `0.0000` (`0.000`) |
| `isodrag` ($\tau_v=0.55$) | `0.674` | `0.771` | `0.800` | `0.361` | **`-0.1312`** (`0.364`) | `-0.1322` | **`-0.2603`** (`0.722`) |
| `pureth` ($\tau_T=0.55$) | `0.633` | `0.775` | `0.777` | `0.429` | **`-0.0375`** (`0.087`) | `-0.0354` | **`-0.0907`** (`0.211`) |
| `coupled` ($\tau_v=\tau_T=0.55$) | `0.687` | `0.783` | `0.785` | `0.360` | **`-0.1604`** (`0.445`) | `-0.1601` | **`-0.3495`** (`0.970`) |

**Exp 2B (Hot Reacting Bare Bell — $2\times 2$ Loading vs. Thermal Decomposition & Like-for-Like `48xs`/`64xs` Limiter Audit):**

| Case | Grid | Limiter | $x_f$ | $n_{90}$ | $Z_{\text{ch}}$ | Passive Quartic $\alpha_{1T}$ | Observed $\alpha_{1T,\cos}$ | $\alpha_{1T,\text{pk}}$ | $\omega_{1T}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Isothermal ($\kappa_c = 0$) | `48xs` | `van_leer` | `0.3164` | `13` | `0.138` | `-0.0187` | `-0.01384` | `-0.01442` | `1.6937` |
| Isothermal ($\kappa_c = 0$) | `48xs` (`n_θ=60`) | `van_leer` | `0.3164` | `13` | `0.138` | `-0.0187` | `-0.01292` | `-0.01358` | `1.6925` |
| Isothermal ($\kappa_c = 0$) | `48xs` | `van_albada` | `0.3030` | `14` | `0.138` | `-0.0190` | `-0.02681` | `-0.02700` | `1.7138` |
| Isothermal ($\kappa_c = 0$) | `48xs` | `minmod` | `0.2891` | `14` | `0.136` | `-0.0193` | `-0.03745` | `-0.03686` | `1.7252` |
| **Isothermal Matched-$Z$ ($k_v = 0.143$)** | **`48xs`** | **`van_leer`** | **`0.4419`** | **`21`** | **`0.287`** | **`-0.0530`** | **`-0.05068`** | **`-0.05098`** | **`1.5891`** |
| Sensible sink ($\tau_T = 0.55$, no gate) | `48xs` | `van_leer` | `0.3459` | `12` | `0.135` | `-0.0215` | **`-0.03135`** | `-0.03254` | `1.6487` |
| Sensible sink ($\tau_T = 0.55$, no gate) | `48xs` | `van_albada` | `0.3402` | `12` | `0.135` | `-0.0215` | `-0.04946` | `-0.04987` | `1.6377` |
| Sigmoid ($\tau_T = 0.20, T_{\text{boil}} = 0.38$) | `48xs` | `van_leer` | `0.4981` | `16` | `0.286` | `-0.0372` | `-0.03945` | `-0.04138` | `1.4346` |
| **Sigmoid ($\tau_T = 0.55, T_{\text{boil}} = 0.38$)** | **`48xs`** | **`van_leer`** | **`0.4934`** | **`16`** | **`0.288`** | **`-0.0425`** | **`-0.05637`** | **`-0.05686`** | **`1.4497`** |
| Sigmoid ($\tau_T = 0.55, T_{\text{boil}} = 0.38$) | `48xs` (`n_θ=60`) | `van_leer` | `0.4934` | `16` | `0.288` | `-0.0425` | **`-0.05557`** | `-0.05590` | `1.4489` |
| Sigmoid ($\tau_T = 0.55, T_{\text{boil}} = 0.38$) | `48xs` | `van_albada` | `0.4863` | `16` | `0.286` | `-0.0421` | **`-0.05859`** | `-0.05958` | `1.4544` |
| Sigmoid ($\tau_T = 0.55, T_{\text{boil}} = 0.38$) | `48xs` | `minmod` | `0.4684` | `16` | `0.280` | `-0.0412` | `-0.07222` | `-0.07435` | `1.4720` |
| **Isothermal ($\kappa_c = 0$, like-for-like)** | **`64xs`** | **`van_leer`** | **`0.3155`** | **`17`** | **`0.136`** | **`-0.0184`** | **`+0.00011`** | `-0.00252` | **`1.7037`** |
| Isothermal ($\kappa_c = 0$, like-for-like) | **`64xs`** | `van_albada` | `0.3104` | `17` | `0.136` | `-0.0185` | `-0.00744` | `-0.00952` | `1.7066` |
| **Sigmoid ($\tau_T = 0.55$, like-for-like)** | **`64xs`** | **`van_leer`** | **`0.4919`** | **`21`** | **`0.284`** | **`-0.0418`** | **`-0.05539`** | **`-0.05653`** | **`1.4549`** |
| Sigmoid ($\tau_T = 0.55$, like-for-like) | **`64xs`** | `van_albada` | `0.4882` | `21` | `0.283` | `-0.0416` | **`-0.05681`** | `-0.05814` | `1.4567` |
| Sigmoid ($\tau_T = 1.50, T_{\text{boil}} = 0.38$) | `48xs` | `van_leer` | `0.4854` | `17` | `0.292` | `-0.0474` | `-0.07300` | `-0.07476` | `1.4971` |

**Converged Vaporization-Onset Blowout Cliff (`48xs`, `t_max = 1200`, `rhs_tol = 1e-9`):**
`T_boil = 0.36 → 0.45 → 0.46 → 0.47` remain cleanly lit (`x_f = 0.453 → 0.750 → 0.809 → 0.875`, $\bar{p}_{\text{ch}} = 0.846 → 0.842$, $T_{\text{core,end}} = 0.791 → 0.744$, `rhs = 3.7e-11 – 2.7e-4`), until **`T_boil = 0.48` blows out completely** (`t = 1125`, `rhs = 7.45e-10`, $\bar{p}_{\text{ch}} = 0.4706$, $T_{\text{core,end}} = 0.3284$, exit liquid `161%`), pinning **$T_{\text{boil,crit}} \in (0.47, 0.48)$**.

![Converged Blowout Cliff, 2x2 Mechanism Decomposition & Like-for-Like Limiter Audit](../results/fig_exp022_preheating_limiters.png)

---

### Exp 3 & Exp 4 — Cavity Retuning, Multi-Period Supercritical $k = 0$ Bracket, `t = 160` Nonlinear Runs & 3-Seed `t = 200` Stochastic Ensembles

**Exp 3B (Cavity Retuning Audit on `48xs` Heated Bell, $\beta_u = 15, \psi = 0.65$):**
- Linear `1T` ($A_0 = 10^{-4}$): detuned `wH = 1.69` gives `α_env = -0.0243` (`α_cos = -0.0490`) vs. retuned **`wH = 1.45`**: **`α_env = -0.1376` (`5.66×` stronger!)**, `α_cos = -0.3429` (`7.00×`).
- Nonlinear `A0 = 0.08` (`t = 55`): `wH = 1.45` lifts `1T` decay `3.92×` (`-0.0378 → -0.1482`), while total `p_rms_late` stays `0.35% vs. 0.37%` because residual late energy is `k = 0`.

**Exp 3C (Multi-Period Offset-Aware Linear $k = 0$ Bracket, `t = 160`, $\ge 3$ periods, `wH = 1.45`):**

| $\tau_T$ | $\psi = 0.25$ | $\psi = 0.30$ | $\psi = 0.35$ | $\psi = 0.45$ | $\psi = 0.65$ | Neutral Bracket $\psi_{\text{crit}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.55`** | **`+0.00075`** (`[+0.00075, +0.00075]`, $\omega=0.1378$) | **`-0.00334`** (`[-0.00334, -0.00334]`, $\omega=0.1339$) | **`-0.00669`** ($\omega=0.1307$) | **`-0.01189`** ($\omega=0.1259$) | **`-0.01883`** ($\omega=0.1197$) | **`≈ 0.258 ∈ (0.25, 0.30)`** |
| **`1.50`** | **`+0.00169`** (`[+0.00169, +0.00170]`, $\omega=0.1387$) | — | **`-0.00568`** ($\omega=0.1315$) | **`-0.01085`** ($\omega=0.1267$) | **`-0.01773`** ($\omega=0.1206$) | **`≈ 0.270 ∈ (0.25, 0.35)`** |

*(All 9 multi-window fits `[20,140]`, `[30,150]`, `[40,160]`, `[20,160]` achieve $R^2_{\min} \in [0.999987, 0.999999]$.)*

**Exp 3A & 3D (Bare `t = 55` Bombs & Long-Horizon `t = 160` Controlled Runs on `48xs`, `wH = 1.45`):**

| Run (`48xs`) | Config & Feed | Mode & $A_0$ | Late RMS | End RMS | `p_max/p̄` | $k = 0$ Share | Outcome / 20-Unit Peak Trend (`t = 20 → 160`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `e3_bare_iso_bu0/15/25_vl` | Bare iso, $\beta_u = 0 / 15 / 25$ | `spin_1T 0.08` | `3.37 / 6.06 / 8.16%` | `3.22 / 8.34 / 11.45%` | `1.24 / 1.34 / 1.46` | `< 1.2%` | Sustained / growing `1T` slip runaways |
| `e3_bare_iso_matchZ_bu15_vl` | Bare matched-$Z$ iso (`kv=0.143`) | `spin_1T 0.08` | **`0.55%`** | `0.43%` | `1.22` | `41.6%` | **`11.0×` cut from loading alone!** |
| `e3_bare_sink_tT055_bu15_vl` | Bare fixed-$Z$ sensible sink | `spin_1T 0.08` | **`1.23%`** | `1.24%` | `1.25` | `3.3%` | `5.0×` cut from thermal sink alone |
| `e3_bare_gate_tT055_bu0/15/25` | Bare sigmoid, $\beta_u = 0 / 15 / 25$ | `spin_1T 0.08` | `0.16 / 0.47 / 0.78%` | `0.07 / 0.17 / 0.33%` | `1.22–1.23` | `27–85%` | Clean bare quench (`VL/vA` `0.470/0.468%`) |
| `e3_bare_gate_tT055_bu15_A14` | Bare sigmoid, $\beta_u = 15$ | `spin_1T 0.14` | `1.40%` | `0.59%` | `1.37` | `90.4%` | Clean bare decay (residual $k=0$) |
| `e3_ctrl_tT055_psi025_A08_t160` | Ctrl `wH=1.45`, **$\psi=0.25$**, $t=160$ | `spin_1T 0.08` | `0.76%` (`[120,160]`) | `1.10%` | `1.22` | **`99.7%`** | **Supercritical growth:** `1.14 → 1.20 → 1.27%` |
| `e3_ctrl_tT055_psi025_A14_t160` | Ctrl `wH=1.45`, **$\psi=0.25$**, $t=160$ | `spin_1T 0.14` | `2.18%` (`[120,160]`) | `2.99%` | `1.33` | **`99.9%`** | **Supercritical growth:** `3.04 → 3.42 → 3.69%` |
| `e3_ctrl_tT150_psi025_k0_t160` | Ctrl `wH=1.45`, **$\psi=0.25$**, $t=160$ | `bulk_k0 0.15` | **`7.37%`** (`[120,160]`) | **`10.80%`** | `1.30` | **`99.93%`** | **Supercritical growth:** `10.62 → 12.18 → 12.71%` |
| `e3_ctrl_tT150_psi065_k0_t160` | Ctrl `wH=1.45`, **$\psi=0.65$**, $t=160$ | `bulk_k0 0.15` | **`0.55%`** (`[120,160]`) | **`0.59%`** | `1.31` | `99.7%` | **Clean quench (`13.5×` cut):** `6.58 → 2.58 → 0.93%` |
| `e3_ctrl_tT055_psi065_A14_t160` | Ctrl `wH=1.45`, **$\psi=0.65$**, $t=160$ | `spin_1T 0.14` | **`0.20%`** (`[120,160]`) | **`0.21%`** | `1.33` | `97.9%` | **Clean quench (`10.9×` cut):** `2.48 → 0.97 → 0.31%` |

**Exp 4 (3-Seed Long-Horizon Stochastic Ensembles on `48xs`, `wH = 1.45`, $\beta_T = 10, \beta_u = 15$):**
- **Coupled-path Brownian $\Delta t$-invariance** (`dt = 2.5e-4` vs. `5.0e-4`, shared `dW`, `t = 4.0`): **`rel_L2 = 6.21e-5`**, `rel_end = 5.66e-5` (`0.69724%` vs. `0.69720%`).
- **$\sigma = 0.0040, t = 200$ (`[100, 200]` stationary window, seeds `11 / 22 / 33`):**
  - **$\psi = 0.25$:** **`8.44 ± 2.36%`** (`7.05% / 7.10% / 11.16%`; peak max mean `17.77%`, `p_max = 1.32 / 1.34 / 1.41`, `97.3–98.8%` $k = 0$, PSD $\omega = 0.125$).
  - **$\psi = 0.65$:** **`5.55 ± 3.08%`** (`3.42% / 4.16% / 9.08%`; peak max mean `13.21%`, `p_max = 1.25 / 1.29 / 1.35`, `90.8–98.6%` $k = 0$, PSD $\omega = 0.125$) — `1.52×` lower ensemble mean than $\psi = 0.25$ across all 3 seeds' `p_max`, with large seed variance confirming an active low-frequency stochastic chugging floor.
- **$\sigma = 0.0020, t = 160$ (`[80, 160]` stationary window, seeds `11 / 22 / 33`):**
  - **$\psi = 0.65$:** **`2.56 ± 0.73%`** (`1.73% / 2.85% / 3.10%`; peak max mean `5.56%`, `p_max = 1.16–1.18`, `91.9–97.0%` $k = 0$).

![Multi-Period Supercritical k=0 Bracket, t=160 Controlled Runs & 3-Seed Stochastic Ensembles](../results/fig_exp022_nonlinear_control_stochastic.png)
