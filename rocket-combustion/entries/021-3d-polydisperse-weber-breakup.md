# Entry 021 — Polydisperse Multi-Bin Euler–Euler Spray, Deconfounded SMD Acoustic-Damping Fallacy & Limiter-/$d^2$-Law-Audited Weber Secondary Breakup

- **Date:** 2026-12-03
- **Status:** `✅ Verified (Peer Review #18 Hardened)`
- **Track:** Rocket Combustion Instability
- **Verification Script:** [`exp021_3d_polydisperse_breakup.py`](../sim/exp021_3d_polydisperse_breakup.py) (with [`c_polydisperse_3d_kernel.c`](../sim/c_polydisperse_3d_kernel.c) & [`c_polydisperse_3d_wrapper.py`](../sim/c_polydisperse_3d_wrapper.py))
- **Peer Review:** [`reviews/peer-review-18-rocket-021.md`](../../reviews/peer-review-18-rocket-021.md) (independent Claude Opus 5.5 read-only audit; all 11 checklist items hardened)
- **Metrics:** [`exp021_metrics.json`](../results/exp021_metrics.json) (deterministic, zero wall-clock fields, `KERNEL_SHA = 2c55ca59b8d2`)
- **Figures:** [`fig_exp021_polydisperse_marble_smd.png`](../results/fig_exp021_polydisperse_marble_smd.png) · [`fig_exp021_weber_breakup_paradox.png`](../results/fig_exp021_weber_breakup_paradox.png) · [`fig_exp021_control_stochastic_audit.png`](../results/fig_exp021_control_stochastic_audit.png)

---

## 1. Problem Statement & Hardened Findings Overview

Entry [`020`](020-3d-two-phase-euler-euler.md) established a 10-equation monodisperse dilute two-phase Euler–Euler smooth-bell solver. Here we upgrade to a **14-equation 2-bin polydisperse Euler–Euler C99 solver** with Pilch–Erdman / Ranger–Nicholls Weber-number secondary droplet breakup ($c \to f$) and both `van_leer` (`limiter_id=0`) and `minmod` (`limiter_id=1`) MUSCL reconstruction, testing two core multi-size spray hypotheses—and rigorously narrowing both claims after adversarial Peer Review #18:

1. **Peak-Straddling Sauter Mean Diameter ($d_{32}$) Acoustic-Damping Fallacy vs. Hot Reacting Flame-Shift Confound:** For bimodal sprays whose coarse and fine bins **straddle the $\omega\tau \approx 1$ Marble attenuation peak** ($\tau_f \ll \omega^{-1} \ll \tau_c$), collapsing to the exact Sauter Mean Diameter ($\tau_{\text{SMD}} = 0.1653$) overpredicts pure acoustic drag damping by **`2.07×` (`1T`) and `3.43×` (`1R`)** in exact quartic theory, **`2.08×` (`1T`) and `3.72×` (`1R`)** in a **cold frozen-chemistry 3D smooth bell (`48xs`, $Z = 0.35$, zero flame confound)**—whereas when both bins lie on a single convex tail of $|\alpha_{\text{drag}}(\ln\tau)|$, SMD *underpredicts* damping (`0.42×–0.83×`). Critically, in the **hot reacting smooth bell**, changing $\tau_d$ shifts the mean flame anchor $x_f$ (`0.2976 → 0.3212`), which alters Rayleigh driving by $O(0.05)$ and **overpowers and inverts** the pure Marble drag ordering (`SMD` becomes *less* damped than `coarse`, while `48xs n_θ = 60` shows *both* bimodal `+0.00272` and SMD `+0.00096` are linearly unstable, and axial `48xs → 64xs` GCI bands `±0.027` dwarf the `0.0017` gap).
2. **Limiter- & $d^2$-Law-Audited Weber Secondary Breakup:** Under exact Stokes + $d^2$-law scaling ($\tau_d \propto d^2, k_v \propto d^{-2} \implies \Lambda_v \equiv k_{v,f}/k_{v,c} = \tau_c / \tau_f$), secondary droplet breakup on an already-unstable bare chamber (`48xs`/`64xs van Leer`) **NEVER stabilizes**—both $\tau_f = 0.55$ ($\Lambda_v = 9.09 \to \mathbf{22.76\%}$, `30.6%` shattered, `p_max = 2.11 p̄`) and $\tau_f = 0.05$ ($\Lambda_v = 100 \to \mathbf{20.73\%}$ end / `30.48%` peak, `58.7%` shattered, `p_max = 4.61 p̄`) run away far harder than the no-breakup baseline (`6.65%`). An artificial constant-$k_v$ ($\Lambda_v = 1.0$) ablation merely trims growth rate without stabilizing even at $t = 100$ (`8.38% → 7.91%` at $\beta_u = 0$; `35.82% → 25.25%` at $\beta_u = 15$). Moreover, this runaway is **conditional on an already-unstable bare flame**: under diffusive `minmod` on `48xs` (`base x_f = 0.2694`, `Δx_f = -0.025`) or coarse `32xs van Leer`, the bare chamber decays (`0.77%` / `0.50%`), slip stays below threshold (`brk = 0.1%`), and breakup never self-sustains.
3. **Control-Package Quench (to $t = 110$) & Multi-Seed Stochastic Drift Audit (to $t = 70$):** Using honest `[35, 45]` late-window means (not beat-minimum endpoints), the 5-baffle + `5.0%` cavity + $\psi = 0.25$ feed package reduces Regime B $A_0 = 0.08$ amplitude **`76.0×` ($\beta_u = 0$: `0.23%`) and `48.1×` ($\beta_u = 15$: `0.45%`)** below bare, and extended to **$t = 110$** confirms **monotonic slow quench of severe $A_0 = 0.14$ bombs** on `48xs` (windowed means `1.29% [35,45] → 0.94% [50,65] → 0.64% [65,85] → 0.30% [90,110]`, max `0.45%`). Under strong stochastic turbulence (`48xs, σ = 0.0040`, 3 seeds to `t = 70`), `seed 11` (`3.01% [55,70]`, max `5.79%`) remains bounded while `seed 22` (`4.91% [55,70]`, max **`8.33%`**, `p_max = 1.59 p̄`, `2.13%` shattered) and `seed 33` (`4.61% [55,70]`, max **`7.09%`**) exhibit intermittent upward shattering excursions—retracting any "strictly bounded / zero escape" claim at $\sigma = 0.0040$.

---

## 2. Governing 14-Equation Model & Scope

- **Conserved variables (`Q[0..13]`):** 6 gas ($\rho_g, \rho_g u_g, \rho_g v_g, r\rho_g w_g, E_g, \rho_v$; exact gas-only EOS $p = (\gamma - 1)(E_g - \tfrac{1}{2}\rho_g|\mathbf{u}_g|^2) = \rho_g R T_g$, $\gamma = 1.25$, $\mathrm{Re} = 2000$, $\mathrm{Pr} = \mathrm{Sc} = 0.72$, rigid-rotation-exact axis shear $\tau_{r\theta} = \mu r\,\partial_r(w/r)$ on `r_bar`), 4 coarse parent liquid ($\rho_c, \rho_c \mathbf{u}_c$), and 4 fine daughter liquid ($\rho_f, \rho_f \mathbf{u}_f$).
- **Weber-Number Secondary Breakup ($c \to f$):**
  $$\dot{\omega}_{\text{brk}} = k_{\text{brk}}\,\rho_c\,\max\!\left(0,\;\sqrt{\rho_g}\,|\mathbf{u}_g - \mathbf{u}_c| - s_{\text{crit}}\right),$$
  with daughters inheriting parent velocity $\mathbf{u}_c$ and positive-definite mixing dissipation $+\tfrac{1}{2}\dot{\omega}_{\text{brk}}|\mathbf{u}_c - \mathbf{u}_f|^2 \cdot \mathbf{1}_{\rho_f > 10^{-12}}$ returned to $E_g$. Because fine velocity is regularized as $\mathbf{u}_f = (\mathbf{m}_f + \varepsilon\mathbf{u}_g)/(\rho_f + \varepsilon)$ with $\varepsilon = 10^{-12}$, continuous-RHS total-energy cancellation is exact to machine precision for $\rho_f \gg \varepsilon$ (and bounded by the negligible fine KE in nearly empty cells where $\rho_f \lesssim 10^{-9}$, as verified by Review #18 `m5`).
- **Exact 2-Bin Marble–Temkin–Dobbins Quartic:**
  $$s^4\tau_c\tau_f + s^3\big[(1+Z_c)\tau_f + (1+Z_f)\tau_c\big] + s^2\big[1 + Z_c + Z_f + k^2 c_g^2\tau_c\tau_f\big] + s\,k^2 c_g^2(\tau_c + \tau_f) + k^2 c_g^2 = 0.$$
- **Modeling Scope:** Dilute point-volume two-bin Euler–Euler continuum ($\phi_\ell \ll 1$), isothermal liquid enthalpy at $T_{\text{in}}$ ($L_{\text{vap}} = 0.12$), one-way $c \to f$ cascade (zero coalescence), and pressureless Rusanov spatial liquid fluxes (conserving mass/momentum exactly while dissipating spatial liquid KE gradients).

---

## 3. Verification Results

### Exp 1 — 14-Equation Kernel Parity, Empty-Bin Active-Breakup Conservation, Marble Quartic & Jensen Counterexamples

| Verification Gate | Result | Notes / Audit Reference |
| :--- | :--- | :--- |
| `14-eq → 10-eq` reduction (`limiter_id=0, f_c=1, k_brk=0`) | `0.00e+00` (`vars[0..9]` & `[10..13]`) | Bit-exact compatibility with Entry `020` |
| Pure-NumPy 14-eq source parity (all 6 sources + breakup) | `8.45e-16` (`8.35e-16` breakup sum) | Review #18 independent full-RHS parity `≤ 1.8e-15` across 6 geometries |
| Bin-swap ($c \leftrightarrow f$) flux symmetry | `0.00e+00` | Exact symmetry |
| Uniform-cylinder $O(\Delta t^2)$ energy with active breakup (`rf = 0.08`) | Mass `9.04e-16`; Energy `8.06e-7 → 1.85e-7 → 4.41e-8` (**`4.36×, 4.20×`**) | `cum_brk_mass = 0.9788` |
| Uniform-cylinder $O(\Delta t^2)$ energy **from empty fine bin (`rf = 0`)** | Mass `9.56e-16`; Energy `5.61e-8 → 1.27e-8 → 3.02e-9` (**`4.40×, 4.21×`**) | Clean positivity & exact $O(\Delta t^2)$ onset from $\rho_f = 0$ |
| Periodic wavy-duct (`periodic_bump`) invariants (active breakup `0.1739`) | Mass `2.02e-15`, $L_z$ `3.64e-17`, $\min(\rho_c,\rho_f,\rho_v) = +6.41\times 10^{-4}$ | Rusanov spatial liquid-KE loss `3.79e-5` |
| Rigid-body rotation viscous torque (`nr = 8, 16, 32, 64`) | `4.78e-18`, `3.45e-17`, `9.07e-17`, `7.60e-16` | Exact $\tau_{r\theta} = \mu r\,\partial_r(w/r)$ on `r_bar` |
| `48xs` hot equilibrium drift (`A0 = 0`, `t = 32`, open budget) | `p_rms_end = 3.52e-10`, open mass `8.18e-15` | Open spatial liquid-KE residual `4.12e-6` |

- **3D Closed-Cylinder Marble Quartic Verification (`nr = 20, nth = 40`, $Z_{\text{tot}} = 0.35$, clean-gas subtracted):**
  - `1T` `bi(5.0, 0.20)`: exact `(-0.05508, 1.70695)` vs. 3D `(-0.05471, 1.70790)` (`0.056%` $\omega$, `0.00037` $\Delta\alpha$; radial convergence `nr = 14/20/28`: `0.00081 → 0.00037 → 0.00016`).
  - `1T` `bi(5.0, 0.05)` vs. `SMD(0.1653)`: 3D `-0.02488` (exact `-0.02538`) vs. `-0.05163` (exact `-0.05248`) — **`2.07×` false SMD damping**.
  - `1R` `bi(5.0, 0.05)` vs. `SMD(0.1653)`: 3D `-0.05788` (exact `-0.06059`) vs. `-0.20481` (exact `-0.20790`) — **`3.54×` 3D (`3.43×` exact) false SMD damping**.
- **Jensen's Inequality Scope & Single-Tail Counterexamples (`1T, Z = 0.35`, 50/50 split):** The SMD overprediction theorem holds **strictly for bimodal sprays that straddle the concave $\omega\tau \approx 1$ peak** (`(5.0, 0.05) → 2.07×`). When both bins lie on a single convex tail, the SMD surrogate **underpredicts** damping: `(20, 2) → 0.83×`, `(50, 5) → 0.79×`, `(0.5, 0.05) → 0.57×`, `(0.02, 0.002) → 0.42×`.

---

### Exp 2 — Cold Deconfounded 3D Smooth Bell vs. Hot Reacting Flame-Shift Confound & Cavities

1. **Exp 2A — Cold Frozen-Chemistry 3D Smooth Bell (`48xs`, $k_v = A_{\text{rxn}} = 0, \Theta = 1.0, Z_{\text{in}} = 0.35$, zero flame confound):**

| Spray Model ($Z = 0.35$, Cold `48xs` Bell) | Exact Quartic $\alpha_{1T}$ | **Cold Bell `48xs` $\Delta\alpha_{1T,\text{drag}}$** (`r²`) | Exact Quartic $\alpha_{1R}$ | **Cold Bell `48xs` $\Delta\alpha_{1R,\text{drag}}$** (`r²`) |
| :--- | :---: | :---: | :---: | :---: |
| **True 50/50 Bimodal (`5.0 / 0.05`)** | `-0.02538` | **`-0.02164`** (`0.9993`) | `-0.06059` | **`-0.05241`** (`0.9995`) |
| **SMD Surrogate ($\tau_{\text{SMD}} = 0.1653$)** | `-0.05248` (`2.07×`) | **`-0.04499` (`2.08×`)** (`0.9997`) | `-0.20790` (`3.43×`) | **`-0.19504` (`3.72×`)** (`0.9999`) |
| **Mass-Mean Surrogate ($\tau_{\text{mm}} = 2.525$)** | `-0.06615` (`2.61×`) | **`-0.07107` (`3.28×`)** (`0.9992`) | — | — |
| Pure Coarse ($\tau_c = 5.0$) | `-0.03459` | `-0.03914` (`0.9992`) | `-0.03490` | `-0.04023` (`0.9992`) |

   In the cold 3D smooth bell without combustion, the exact quartic ordering (`Bi < Coarse < SMD < MM` for `1T`; `Coarse < Bi << SMD` for `1R`) and the `2.08×` (`1T`) / `3.72×` (`1R`) false SMD damping ratios are reproduced cleanly.

2. **Exp 2B — Hot Reacting Smooth Bell (`32xs → 48xs → 64xs`, `48xs n_θ = 60`, Common-Order GCI Band):**

| Hot Reacting Spray ($Z_{\text{ch}} \approx 0.137$) | `48xs` Base $x_f$ (`n90`) | Quartic Drag at $Z_{\text{ch}}$ | `32xs` $\alpha_{1T}$ | `48xs` $\alpha_{1T}$ | **`48xs, n_θ=60` $\alpha_{1T}$** | `64xs` $\alpha_{1T}$ | Axial GCI Band (`p=1.8`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| True 50/50 Bimodal (`5.0 / 0.05`) | `0.3107` (`12`) | `-0.0114` | `-0.03050` | `+0.00181` | **`+0.00272`** | `+0.01672` | `[-0.0108, +0.0442]` |
| SMD Surrogate (`0.1653`) | `0.3212` (`14`) | `-0.0281` | `-0.03824` | `+0.00006` | **`+0.00096`** | `+0.01427` | `[-0.0119, +0.0405]` |
| Mass-Mean Surrogate (`2.525`) | `0.3039` (`11`) | `-0.0259` | — | `-0.01117` | — | — | — |
| Pure Coarse (`5.0`) | `0.2976` (`9`) | `-0.0135` | `-0.05303` | `-0.00761` | — | `+0.00970` | `[-0.0222, +0.0416]` |

   - **Flame-shift confound dominates hot reacting ordering:** Pure drag theory at $Z_{\text{ch}} = 0.137$ predicts SMD (`-0.0281`) is more damped than pure coarse (`-0.0135`) by `-0.0146`, yet in the hot `48xs` bell SMD (`+0.00006`) is **less damped** than pure coarse (`-0.00761`) by `+0.0077`, and the `bi − SMD` gap (`0.0017`) is ~`10×` smaller than pure Marble drag (`0.0168`) and ~`9×` smaller than the `48xs → 64xs` axial shift (`+0.015`). Moving the flame downstream (`x_f = 0.2976 → 0.3212`) changes Rayleigh driving by $O(0.05)$ and overpowers acoustic drag. At `n_θ = 60`, **both** bimodal (`+0.00272`) and SMD (`+0.00096`) are linearly unstable. (Note: `48xs` hot bases span `s_we_ch_max = 0.0091` [SMD] and `0.0474–0.0605` across coarse-bearing bases; `e3_burst_bu0_48` stopped at `t = 400` with `rhs = 1.25e-6`, `e3_burst_bu15_48` at `4.35e-7`, and `k_brk > 0` bases carry a trace outer-nozzle breakup rate `1.2e-5–8.8e-5` outside the chamber.)
3. **Matched $A_0 = 0$ Floor-Subtracted `48xs` Cavity Damping (True Bimodal `50/50`, `ref0_p_rms_end = 0.066%`, all estimators reported):**
   - **`1T_sub`:** $\alpha_{\text{env}} = -0.0405$, $\alpha_{\text{pk}} = -0.0400$, $\alpha_{\text{cos}} = -0.0867$ ($r^2 = 0.827$, `32.4×` end attenuation).
   - **`1R_sub`:** $\alpha_{\text{pk}} = -0.1442$, $\alpha_{\text{cos}} = -0.0693$ ($r^2 = 0.678$, `21.5×` end attenuation). Low $r^2$ reflects coupled chamber–cavity beating.

![Deconfounded SMD Fallacy, Cold 48xs Bell, and Hot Flame-Shift Confound](../results/fig_exp021_polydisperse_marble_smd.png)

---

### Exp 3 — Limiter- & $d^2$-Law-Audited Weber Secondary Breakup & Control Quench to $t = 110$

1. **Exp 3A — Limiter & Grid Sensitivity (`β_u = 0, A_0 = 0.08, t = 55`, Regime B `τ_f = 0.05, Λ_v = 8.0, k_brk = 120`):**

| Grid & Limiter | Base $x_f$ | Final $p'_{\text{rms}}$ | `[45, 55]` Mean | Slope $d\ln p/dt$ | Shattered (`brk/inj`) | Peak $p_{\max}/\bar{p}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `48xs van Leer` (no breakup) | `0.2996` | `6.65%` | `6.57%` | `+0.0057` | `0.0%` | `1.28` |
| **`48xs van Leer` (breakup)** | `0.2946` | **`19.88%`** | **`17.67%`** | **`+0.0314`** | **`26.1%`** | **`1.91`** |
| **`64xs van Leer` (breakup)** | `0.2932` | **`16.36%`** | **`12.50%`** | **`+0.0728`** | **`16.4%`** | **`1.72`** |
| **`48xs minmod` (no breakup)** | `0.2741` | **`0.78%`** | `0.94%` | **`-0.0390`** | `0.0%` | `1.23` |
| **`48xs minmod` (breakup)** | `0.2694` | **`0.77%`** | `0.91%` | **`-0.0390`** | **`0.1%`** | `1.23` |
| **`32xs van Leer` (breakup)** | `0.2864` | **`0.50%`** | `0.69%` | **`-0.0556`** | **`0.1%`** | `1.20` |

   Secondary breakup is a **conditional nonlinear amplifier**: when the bare chamber is already unstable (`48xs`/`64xs van Leer`), shattering amplifies growth violently; when diffusive `minmod` (`Δx_f = -0.025`) or coarse `32xs` stabilizes the bare flame, acoustic slip stays below $s_{\text{crit}}$ (`brk = 0.1%`) and breakup never ignites.

2. **Exp 3B — Exact $d^2$-Law Scaling ($\Lambda_v = \tau_c/\tau_f$) vs. $t = 100$ Constant-$k_v$ Drag Ablation (`48xs van Leer, A_0 = 0.08`):**

| `48xs` Bare Case | $\tau_f$ | $\Lambda_v$ | $\beta_u$ | $t_{\text{eval}}$ | Final $p'_{\text{rms}}$ | Late Window Mean | Slope $d\ln p/dt$ | Shattered | Peak $p_{\max}/\bar{p}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| No Breakup | `0.55` | `1.0` | `0` | `55 / 100` | `6.65% / 8.38%` | `6.57% / 8.13%` | `+0.0057 / +0.0045` | `0.0%` | `1.28 / 1.33` |
| Const-$k_v$ Drag Ablation (non-$d^2$) | `0.55` | `1.0` | `0` | `55 / 100` | `6.57% / 7.91%` | `6.48% / 7.71%` | `+0.0056 / +0.0025` | `2.9% / 7.5%` | `1.28 / 1.31` |
| **Exact $d^2$-Law ($\tau_f = 0.55$)** | **`0.55`** | **`9.09`** | **`0`** | **`55`** | **`22.76%`** | **`20.36%`** | **`+0.0260`** | **`30.6%`** | **`2.11`** |
| **Exact $d^2$-Law ($\tau_f = 0.05$)** | **`0.05`** | **`100.0`** | **`0`** | **`55`** | **`20.73%`** (`30.48%` pk) | **`23.13%`** | **`+0.0143`** | **`58.7%`** | **`4.61`** |
| No Breakup ($\beta_u = 15$) | `0.55` | `1.0` | `15` | `100` | `35.82%` | `28.08%` | `+0.0230` | `0.0%` | `3.51` |
| Const-$k_v$ Drag Ablation ($\beta_u = 15$) | `0.55` | `1.0` | `15` | `100` | `25.25%` | `21.08%` | `+0.0192` | `38.9%` | `2.27` |

   Under exact $d^2$-law physics ($\Lambda_v = \tau_c / \tau_f$), **no stabilizing "Drag Rescue" regime exists**: even shattering into the optimal-Stokes $\tau_f = 0.55$ daughter ($\Lambda_v = 9.09$) drives a violent `22.76%` runaway! Even the artificial constant-$k_v$ ($\Lambda_v = 1$) ablation only trims growth rate without stabilizing at `t = 100`.

3. **Exp 3C — Controlled-Bell Quench (Windowed Means & $A_0 = 0.14$ Extended to $t = 110$, 5 Baffles + `5.0%` Cavities + $\psi = 0.25$ Feed):**
   - **`48xs, A_0 = 0.08, β_u = 0` (`t = 45`):** `[35, 45]` window mean **`0.23%`** (range `0.14%–0.35%`, end `0.20%`, `brk = 0.23%`) — **`76.0×`** below bare `[45, 55]` mean (`17.67%`).
   - **`48xs, A_0 = 0.08, β_u = 15` (`t = 45`):** `[35, 45]` window mean **`0.45%`** (range `0.19%–0.70%`, end `0.28%`, `brk = 0.15%`) — **`48.1×`** below bare `[45, 55]` mean (`21.84%`).
   - **`48xs, A_0 = 0.14, β_u = 15` (`t = 110`):** Windowed means decay monotonically **`1.29% [35,45]` → `0.94% [50,65]` → `0.64% [65,85]` → `0.30% [90,110]`** (range `0.06%–0.45%`, end `0.34%`, `brk = 0.91%` over `[0, 110]`), **confirming slow quench with zero regrowth** (`32xs` `[35, 45]` mean `0.31%`, range `0.15%–0.59%`).

![Limiter Sensitivity, Exact d^2-Law Breakup, and t=100 Ablation](../results/fig_exp021_weber_breakup_paradox.png)

---

### Exp 4 — `48xs` Coupled-Path Brownian $\Delta t$-Invariance & 3-Seed $t = 70$ Stochastic Audit

- **Coupled-path Brownian $\Delta t$-invariance on converged `48xs` base (`dt_f = 2e-4` vs. `dt_c = 4e-4`, near CFL `~5e-4`, `t = 8.0`, active Regime B breakup):** `rel_L2 = 8.46e-5` (`0.0085%`), `rel_end = 4.82e-5` (`0.0048%`, `1.8379%` vs `1.8379%`), `brk_frac = 0.07318%` vs `0.07315%`.
- **Unforced `32xs` base-residual floor check (`base_e3_burst_bu15_32`, `rhs = 1.41e-2`):** Late `[17.5, 35]` mean is `0.087%` (`5–8%` of `σ = 0.0020` levels `1.15%–1.60%` across 3 seeds).
- **`48xs` Stochastic Audit (`σ = 0.0020` to `t = 35`; 3-seed `σ = 0.0040` to `t = 70`, controlled bell under Regime B `k_brk = 120, kv_f = 2.80, β_u = 15`):**
  - `σ = 0.0020` (`seed 11`, `t = 35`): `[17.5, 35]` mean `1.82%`, $p_{99} = 2.64\%$, `brk = 0.07%`.
  - **`σ = 0.0040` (`t = 70`, 3 seeds):**
    - `seed 11`: window means `3.50% [15,35] → 3.98% [35,55] → 3.01% [55,70]`, max `5.79%`, $p_{99} = 5.73\%$, `p_max = 1.39 p̄`, `brk = 1.56%`.
    - **`seed 22`:** window means `3.85% [15,35] → 4.41% [35,55] → 4.91% [55,70]`, **max `8.33%`**, $p_{99} = 7.89\%$, **`p_max = 1.59 p̄`**, **`brk = 2.13%`**, `fine_frac_max = 7.06%`.
    - **`seed 33`:** window means `2.65% [15,35] → 3.17% [35,55] → 4.61% [55,70]`, **max `7.09%`**, $p_{99} = 6.93\%$, `p_max = 1.36 p̄`, `brk = 1.28%` (drops back to `2.53%` at `t = 70`).
  - **Honest verdict:** At $\sigma = 0.0020$, the controlled bell stays cleanly near `1.8%` with negligible shattering (`0.07%`). At strong forcing $\sigma = 0.0040$, **2 of 3 seeds (`22, 33`) exhibit large intermittent shattering excursions (`7.1%–8.3%` RMS)** with upward window-mean drift through `t = 70` — strong broadband turbulence can intermittently punch through the Weber threshold inside the controlled chamber.

![Controlled Quench to t=110, 48xs Brownian Invariance, and 3-Seed Stochastic Audit](../results/fig_exp021_control_stochastic_audit.png)
