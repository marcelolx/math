# Entry 018: Stretched-Grid Outer-Wall Stokes Layers, Subcritical $k=0$ Bell-Chugging Fold, Radial Outer-Wall Quench & Stochastic Flip

- **Date:** 2026-11-29
- **Status:** ✅ Verified (Audited & hardened per [Peer Review #15](../../reviews/peer-review-15-rocket-018.md))
- **Verification Script:** [`../sim/exp018_3d_stokes_walls_k0_fold_noise.py`](../sim/exp018_3d_stokes_walls_k0_fold_noise.py)
- **Metrics JSON:** [`../results/exp018_metrics.json`](../results/exp018_metrics.json)
- **Figures:**
  - [`../results/exp018_stokes_outer_wall_bell.png`](../results/exp018_stokes_outer_wall_bell.png)
  - [`../results/exp018_k0_subcritical_fold_all6.png`](../results/exp018_k0_subcritical_fold_all6.png)
  - [`../results/exp018_stochastic_triggering_audit.png`](../results/exp018_stochastic_triggering_audit.png)

---

## 1. Objective & Scientific Questions

Hardened Entry `017` (`d5f6e39`, Peer Review #14) achieved 5-acoustic-mode smooth-bell quench (`spin_1T`, `stand_1T`, `spin_2T`, `1R`, `1L`) at `5.0%` volume and $\psi = 0.25$ on `32×10×40` / `36×12×40`, while uncovering subcritical $k = 0$ bulk chugging at $\psi = 0.25$ and leaving the chamber/nozzle outer wall free-slip. Following [Peer Review #15](../../reviews/peer-review-15-rocket-018.md) (42 independent audit runs), this hardened entry answers four sharp questions:

1. **Outer-Wall Stokes Layers & Exact Kirchhoff–Stokes Convergence:** Can radially stretched ($\eta$) grids with an adiabatic no-slip outer chamber/nozzle wall preserve curved-bell conservation (`~1e-16`), match an independent parity-folded radial Chebyshev NS eigen-solver on same-grid wall increments (`1.5–3.3%`), and resolve radial convergence of cold-bell modes (`nr = 14 → 20`)?
2. **Free-Slip Radial Failure vs. No-Slip Outer-Wall 6-Mode Quench:** Does Entry `017`'s free-slip `5.0%` `tri50_clip` quench survive radial refinement (`nr = 10 → 14 → 20`) with exact-area cavity ports, or is the **physical adiabatic no-slip outer wall** required to obtain a radially converged `5.0%` quench of all six individual single-mode bombs (`spin_1T`, `stand_1T`, `spin_2T`, `1R`, `1L`, `bulk_k0`) at $\psi = 0.35, A_0 = 0.04$?
3. **Subcritical $k = 0$ Mechanism & Extended 2D $(\psi, A_0)$ Fold:** Which nonlinearity drives Entry `017`'s subcritical $k = 0$ bell chugging—cubic flame gain ($\kappa_{\text{nl}} = 4.5$) or nonlinear check-valve choking—and does $\psi = 0.35$ sit above the fold $\psi_{\text{fold}}$, or does a larger bulk pulse ($A_0 = 0.10$) still sustain $k = 0$ chugging?
4. **Coupled-Path Brownian $\Delta t$-Invariance & Stochastic Outer-Wall Flip:** Under broadband 3D Noiray–Schuermans stochastic forcing ($A_0 = 0$), what is the exact escape cliff $\sigma_{\text{crit}}$ on free-slip vs. physical adiabatic no-slip outer walls, and does the outer-wall boundary condition **flip** the dominant escaping mode between `1T1L` and $k = 0$?

---

## 2. Governing Equations, Hardened Upgrades & Scope

- **Stretched-Grid 3D Cylindrical Solver & Exact-Area Cavity Ports:** Generalizes hardened Entry `017`'s metric-corrected 3D cylindrical $(x, r, \theta)$ conservative compressible Navier–Stokes solver ($\gamma = 1.25$, $\mathrm{Pr} = 0.72$, $\mathrm{Re} = 500$, $L_a = 1.5$, smooth $C^2$ cosine + `logaddexp` diverging bell $L_n = 0.60, L_d = 0.45$, Crocco–Cheng inertial quadratic check-valve feed ODE + Erlang-4 high-pass cubic flame $n_p = 0.34, \omega_{\text{hp}} = 0.50, q_s = 0.045, \kappa_{\text{nl}} = 4.5$) to smooth hyperbolic-tangent stretched axial ($x$) and radial ($\eta$) grids with non-uniform van Leer MUSCL reconstruction and distance-weighted face interpolation. Following Review #15 `M4`, every faceplate cavity band is defined by **exact radial face-area overlap** (`exact_port_area = True`) rather than cell-center membership, eliminating grid-dependent port area drift (`-34%` on `1R` / `+15%` on `1T` across `nr = 10/14/20`).
- **Curved-Wall Adiabatic No-Slip Outer Wall (`outer_wall_noslip = True`):** Enforces $u = v = w = 0$ and $q_n = 0$ on $r = R(x)$ using exact normal distance $\Delta n_{\text{wall}} = \frac{1}{2} R_m \Delta\eta_{\text{cell},-1} n_{r,\text{wall}}$, exact curved-wall normal/tangential stresses ($\tau_{nn} = -\frac{4}{3}\mu u_n/\Delta n_{\text{wall}}, \tau_{n,t1} = -\mu u_{t1}/\Delta n_{\text{wall}}, \tau_{n,\theta} = -\mu w/\Delta n_{\text{wall}}$), and zero wall work (`VFe_e[:, -1] = 0.0`). All steady axisymmetric bases (`nr = 10, 14, 20`, free-slip and no-slip) are relaxed to equal tolerance **`tol = 1e-9`** (`m5`).
- **Independent Spectral, 0D & Stochastic Anchors:**
  1. **Exact parity-folded radial Chebyshev linearized cylindrical NS eigen-solver (`N = 55`, converged to 6+ digits for `N = 35–95`)** for stress-free and adiabatic no-slip outer walls at arbitrary $(m, k_x, \mathrm{Re})$.
  2. **Exact 1D axial Chebyshev faceplate no-slip NS eigen-solver (`N = 80`)** reproducing `-0.04239` ($\mathrm{Re} = \infty$) and `-0.09393` ($\mathrm{Re} = 500$).
  3. **Parameter-free (`c_ent = 0`) 0D lumped nonlinear bulk-chugging ODE** matching the exact Crocco–Cheng check-valve feed + Erlang-4 cubic flame.
  4. **Exact coupled-path Brownian $\Delta t$-invariance verification** (`dt_coarse = 6e-4` vs. `dt_fine = 3e-4`, shared Brownian increments $dW$) and analytic modal forcing-projection bias calculation (`2.916×` forcing variance into `1T1L` vs. $k = 0$).
- **Intentional Scope Limits:** Constant eddy-viscosity $\mathrm{Re} = 500$, phenomenological Erlang-4 + $\omega_{\text{hp}} = 0.50, \kappa_{\text{nl}} = 4.5$ flame, slip baffles in Exp 3 and Exp 4 (isolating outer-wall physics from coarse-$n_\theta$ baffle wake effects), and production azimuthal resolution `n_θ = 40` (carrying `O(30%)` excess free-slip `1T` and `O(100%)` excess `2T` numerical damping, quantified explicitly in Section 3.2).

---

## 3. Experiment 1: Conservation, Same-Grid Outer-Wall Kirchhoff–Stokes & Faceplate Audit

### 3.1 Stretched Curved-Bell Conservation & Consistency Checks
- **`cons_stretched_noslip_wavy` (`16×12×40`, `periodic_bump` curved wavy bell, `x_stretch = 1.5`, `eta_stretch = 1.8`, adiabatic no-slip outer wall + 5 adiabatic no-slip partial-span baffles, `Re = 500`, $t = 2.0$):**
  - Mass conservation error: **`2.28e-16`**; total energy conservation error: **`2.85e-16`**; angular momentum: `3.64e-05` (physical wall + baffle torque).
  - Telescoping metric consistency check (`m3`, exact by algebraic face-area identity): `gcl_x = 1.73e-18`, `gcl_r = 0.00e+00`.

### 3.2 Closed-Cylinder Adiabatic Outer-Wall Kirchhoff–Stokes Benchmark (`M_c = 0, Re = 500`)
Per Review #15 `M1`–`M2`, every wall increment below is computed on the **exact same radial grid** (`nr = 20` for all four modes, plus same-grid `nr = 28` for `1T`), and **absolute free-slip numerical damping errors** are listed explicitly alongside wall-increment errors:

| Mode (Grid `nr × n_θ`) | Exact Cheb SF | PDE SF (Abs. Num. Error) | Exact Cheb NS | PDE NS | Exact $\Delta\alpha_{\text{wall}}$ (KS Analytic) | Same-Grid PDE $\Delta\alpha_{\text{wall}}$ | Wall-Increment Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1T`** (`nr = 20, n_θ = 48`) | `-0.00395` | `-0.00523` (`+32.5%`) | `-0.02453` | `-0.02641` | **`-0.02058`** (`-0.01795`) | **`-0.02119`** | **`2.93%`** |
| **`1T`** (`nr = 28, n_θ = 48`) | `-0.00395` | `-0.00506` (`+28.2%`) | `-0.02453` | `-0.02594` | **`-0.02058`** (`-0.01795`) | **`-0.02089`** | **`1.47%`** |
| **`2T`** (`nr = 20, n_θ = 48`) | `-0.01256` | `-0.02611` (`+107.8%`) | `-0.05972` | `-0.07484` | **`-0.04715`** (`-0.04149`) | **`-0.04873`** | **`3.35%`** |
| **`1R`** (`nr = 20, n_θ = 8`) | `-0.02467` | `-0.03214` (`+30.3%`) | `-0.02467` | `-0.03238` | **`+0.00000`** (`0.00000`) | **`-0.00024`** | **Zero wall loss verified** |
| **`1L`** (`24×20×8`) | `-0.00737` | `-0.00809` (`+9.8%`) | `-0.05619` | `-0.05809` | **`-0.04882`** (`-0.04576`) | **`-0.05000`** | **`2.42%`** |

- **Same-Grid Convergence & Numerical-Dissipation Caveat (`M1`, `M2`):** Uniform `nr = 12` ($\Delta r = 0.083 > \delta = 0.043$) over-damps `1T` by `40%` (`-0.03438`); radial stretching ($\beta_\eta = 1.6$) converges the same-grid wall increment smoothly from `2.93%` (`nr = 20`) to **`1.47%` (`nr = 28`)** (retiring the mixed-grid `0.6%` figure from the pre-audit draft). At the same time, absolute free-slip numerical damping is **`+32.5%` on `1T`**, **`+107.8%` on `2T`**, and **`+30.3%` on `1R`** at `nr = 20, n_θ = 48` (`M1`); production `n_θ = 40` nonlinear runs therefore carry `O(100%)` excess numerical damping on `2T` and `O(30%)` on `1T`, which inflates coarse-grid quench margins.
- **Faceplate $x$-Stretch Audit (`m1`):** On `48×12×40` straight duct (`M_c = 0.12`, exact Cheb `-0.04239` at $\mathrm{Re}=\infty$ vs. `-0.09393` at $\mathrm{Re}=500$), `x_stretch = 2.0` gives actual faceplate spacing **`Δx_0 = 0.00477`** (not `0.0095`). Both uniform (`-0.08641 → -0.10211`, `Δα_ch = -0.01570`) and stretched (`-0.09643 → -0.10204`, `Δα_ch = -0.00561`) show `~2×` excess inviscid damping (`a_1T ≈ -0.1014` in all cases) and a *smaller* viscous increment when stretched because coarser downstream stretched cells over-attenuate the convected vorticity wave—confirming Peer Review #12 that resolving BOTH the faceplate Stokes layer and downstream vorticity convection requires globally fine $\Delta x \ll \lambda_{\text{vort}}$.

![Same-Grid Outer-Wall Kirchhoff-Stokes, Curved-Bell Grid Convergence & Radial Convergence of 5% 1T Quench](../results/exp018_stokes_outer_wall_bell.png)

---

## 4. Experiment 2: Subcritical $k=0$ Mechanism Ablation & Extended 2D $(\psi, A_0)$ Fold Map

### 4.1 Parameter-Free 0D & Full-3D Smooth-Bell Mechanism Ablation ($\psi = 0.25, A_0 = 0.04$)
All runs use exact-area ports (`exact_port_area = True`) and the converged `32×10×40` no-slip baffle wake (`wake_bell_40`, `rhs_max = 9.42e-10`). `ablat_full` is extended to **`t = 200`** to capture the true saturated limit-cycle amplitude rather than a `t = 140` growth snapshot (Review #15 Section 6):

| Case (`32×10×40` smooth bell, `5.0%` `tri50_clip`, no-slip wake) | 0D Lumped ODE (`c_ent = 0`) | 3D Horizon | 3D Late / Max / End $p_{\text{peak}}$ | 3D Late $E_{\text{wave}}$ | 3D Tail Slope | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ablat_full`** (cubic flame $\kappa_{\text{nl}}=4.5$ + NL check-valve) | `9.60%` (Triggers) | `t = 200` | **`7.67%` / `12.27%` / `8.52%`** | `2.19e-3` | **`+0.0006`** | **Saturated $k=0$ chugging (`99.91%` $k=0$)** |
| **`ablat_lin_flame`** (linear flame $\kappa_{\text{nl}}=0$ + NL check-valve) | **`0.47%` (Quenches)** | `t = 140` | **`0.31%` / `0.62%` / `0.31%`** | **`3.79e-6`** | **`-0.0149`** | **QUENCHED (`579×` $E_{\text{wave}}$ cut!)** |
| **`ablat_lin_feed`** (cubic flame $\kappa_{\text{nl}}=4.5$ + **linearized** feed) | **`9.21%` (Triggers)** | `t = 140` | **`6.02%` / `10.86%` / `10.86%`** | `1.39e-3` | **`+0.0110`** | **STILL triggers (`79–93%` of full)** |

**Mechanism Proven:** Subcritical $k = 0$ smooth-bell chugging at $\psi = 0.25$ is driven by **finite-amplitude cubic flame gain ($\kappa_{\text{nl}} = 4.5$) overcoming $H_{\text{hp}}(i\omega)$**, NOT by nonlinear check-valve choking. Removing $\kappa_{\text{nl}}$ while keeping full check-valve choking quenches $k = 0$ at `-0.0149` (matching the matched-configuration linear decay rate `-0.0155` below), whereas linearizing the feed law while retaining $\kappa_{\text{nl}} = 4.5$ still triggers full chugging.

### 4.2 Matched Linear $\psi_{\text{crit, bell}}$ & Extended 2D $(\psi, A_0)$ Fold Map (`C1`, `M8`)
- **Matched-configuration linear `bulk_k0` eigenvalues (`32×10×40` no-slip wake, `exact_port_area = True`, $A_0 = 10^{-4}$, `M8`):**
  - $\psi = 0.15$: **`+0.00849`** ($\omega = 0.2785$, linearly unstable)
  - $\psi = 0.20$: **`-0.00609`** ($\omega = 0.2571$, linearly stable $\implies$ exact matched linear Hopf threshold **$\psi_{\text{crit, bell}} \approx 0.179$**, `30%` below straight compact-MC `0.2574`)
  - $\psi = 0.25$: **`-0.01551`** ($\omega = 0.2500$); $\psi = 0.30$: `-0.02312` ($\omega = 0.2428$); $\psi = 0.35$: **`-0.02880`** ($\omega = 0.2357$).
- **Extended 2D $(\psi, A_0)$ Subcritical Fold Map (`32×10×40` no-slip wake, `5.0%` `tri50_clip`, `t = 140`–`200`, `C1`):**

| Feed Stiffness $\psi$ | $A_0 = 0.02$ | $A_0 = 0.04$ | $A_0 = 0.06$ | $A_0 = 0.08$ | $A_0 = 0.10$ | Bracketed $A_{\text{crit}}(\psi)$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.20`** | `0.75%` (`-0.0070`) Decays | **`9.74%` (`+0.0023`) CHUGS** | — | — | — | **`(0.02, 0.04]`** |
| **`0.25`** | `0.23%` (`-0.0148`) Decays | **`7.67%` (`+0.0006`, `t=200`) CHUGS** | — | — | — | **`(0.02, 0.04]`** |
| **`0.28`** | — | `0.59%` (`-0.0205`) Decays | **`6.70%` (`+0.0007`) CHUGS** | — | — | **`(0.04, 0.06]`** |
| **`0.30`** | — | `0.36%` (`-0.0215`) Decays | **`6.02%` (`+0.0034`) CHUGS** | — | — | **`(0.04, 0.06]`** |
| **`0.35`** | — | `0.15%` (`-0.0289`) Decays | `0.54%` (`-0.0277`) Decays | `3.75%` (`-0.0066`) Slow decay | **`5.97%` (`+0.0003`) CHUGS!** | **`(0.06, 0.10]` ($\psi_{\text{fold}} > 0.35$!)** |

**Critical Revision (`C1`):** Extending $\psi = 0.35$ past $A_0 = 0.06$ falsifies the pre-audit claim $\psi_{\text{fold}} \in (0.30, 0.35]$. While $A_0 = 0.08$ decays slowly near the separatrix (`3.75%`, `E = 4.65e-4`, `slp = -0.0066`), **`A_0 = 0.10` (`fold_p35_A10`) sustains `99.95%` pure $k = 0$ chugging (`P_late = 5.97%`, max `9.06%`, `E = 1.29e-3`, `slp = +0.0003`)**! Thus **$A_{\text{crit}}(0.35) \in (0.06, 0.10]$** and the true saddle-node fold lies at **$\psi_{\text{fold}} > 0.35$**.

![3D k=0 Mechanism Ablation, Extended 2D Fold Map & Radially Converged No-Slip Outer-Wall 6-Mode Bomb Quench](../results/exp018_k0_subcritical_fold_all6.png)

---

## 5. Experiment 3: Curved-Bell Outer-Wall Grid Convergence, Free-Slip Radial Failure & No-Slip 6-Mode Quench

### 5.1 Equal-Tolerance (`tol = 1e-9`) Steady Bases & Cold-Bell `nr = 14 → 20` Convergence (`C3`, `M9`, `m5`–`m7`)
- **Steady axisymmetric smooth-bell bases (`tol = 1e-9`, $\beta_\eta = 1.6$):**
  - `axi_32_st_sf` (`32×14`, free-slip): `rhs = 9.72e-10`, `M_throat_core = 0.802`, `M_exit_core = 1.641`, `δ* = 0.0280`.
  - `axi_32_st_ns` (`32×14`, no-slip): `rhs = 9.62e-10`, `M_throat_core = 0.792`, `M_exit_core = 1.572`, wall-adjacent cell `M_throat_wall_cell = 0.184`, `M_exit_wall_cell = 0.076`, **`δ* = 0.0851`**. Full coupled equilibrium check (`drift_bell_st_ns_eq`, `t = 40`): **`base_rhs = 9.61e-10`, `e_ch(t = 40) = 1.05e-19`**!
  - `axi_32x20_st_sf` / `_ns` (`32×20`): `rhs = 9.40e-10` / `9.32e-10`, `M_exit_core = 1.636` / `1.569`, wall-adjacent cell `M_throat_wall_cell = 0.126`, `M_exit_wall_cell = 0.051` (`m7` — cell-center values drop with thinner wall cell), **`δ* = 0.0290` / `0.0858`** (`0.8%` shift: base flow converged!).
- **Cold-bell no-slip minus free-slip damping increments across `nr = 14 → 20` (`Re = 500`):**

| Mode | `32×14` SF / NS (`α_mode`) | `32×14` `Δα_mode` (`Δα_ch`) | `32×20` SF / NS (`α_mode`) | `32×20` `Δα_mode` (`Δα_ch`) | Exact Disk $\Delta\alpha_{\text{wall}}$ | Grid-Convergence Verdict (`C3`, `M9`, `m6`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cold `1T`** | `-0.04586` / `-0.07006` | **`-0.02421`** (`-0.02420`) | `-0.04586` / `-0.06812` | **`-0.02226`** (`-0.02230`) | `-0.02058` | **Converges** (`8–17%` of exact disk; `ω = 1.885`) |
| **Cold `1L`** | `-0.12532` / `-0.17257` | **`-0.04726`** (`-0.01595`) | `-0.12503` / `-0.17133` | **`-0.04631`** (`-0.01795`) | `-0.04882` | **Converges**, but `2.6–3.0×` `α_mode` vs. `α_ch` gap (`M9`) |
| **Cold `1R`** | `-0.07828` / `-0.12508` | **`-0.04680`** (`-0.04687`) | `-0.07665` / `-0.09730` | **`-0.02065`** (`-0.02053`) | `0.00000` | **NOT converged (`-56%` drop `+60% → +27%`, `C3`!)** |
| **Hot `1T` (`tri50_clip`)** | `-0.09728` / `-0.11549` (`α_ch`: `-0.05501` / `-0.11264`) | `-0.01821` (`-0.05763`) | — | — | — | Outer-wall shear doubles hot `α_ch` (`2.05×`) |

**Critical Revision (`C3`, `M9`):** We **retract** the pre-audit claim of a "`+60%`" curved-bell `1R` outer-wall boost. Refining `nr = 14 → 20` cuts `Δα_1R` by **`56%`** (`-0.04680 → -0.02065`, `+60% → +27%`) even while the steady base is converged, and `ω_1R` *rises* (`3.889 → 3.928`, opposite to a Stokes layer). Moreover, because the no-slip and free-slip steady bells have different displacement thicknesses (`δ* = 0.0858` vs. `0.0290`), every bell `Δα` mixes acoustic wall shear with mean-flow / nozzle-admittance changes. For `1L`, the `~2.6–3.0×` gap between `Δα_mode` (`-0.0463`) and `Δα_ch` (`-0.0180`) reflects modal energy transfer out of the pure cosine `1L` projection into the wall boundary layer and coupled axial/radial profiles (`M9`).

### 5.2 Free-Slip Radial Failure (`C4`) vs. Radially Converged No-Slip Outer-Wall 6-Mode Quench (`M3`, `M7`)
All runs use exact-area `5.0%` `tri50_clip`, slip baffles, $\psi = 0.35$, and $A_0 = 0.04$:

| Run ID | Grid ($\beta_\eta$) | Outer Wall | Single-Mode Bomb | `t_end` | Late / End $p_{\text{peak}}$ | Late $E_{\text{wave}}$ | Dom. Mode | Tail Slope (`1T1L`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ow14_u_sf_1T` | `32×14×40` (`0.0` unif) | **Free-slip** | `spin_1T` | `120` | **`3.13%` / `4.52%`** | `6.43e-5` | **`1T1L` (`81.9%`)** | **`+0.0181`** (`+0.0172`) | **FAILS (regrows!)** |
| `ow14_sf_1T` | `32×14×40` (`1.6` str) | **Free-slip** | `spin_1T` | `120` | **`5.79%` / `8.60%`** | `2.76e-4` | **`1T1L` (`87.2%`)** | **`+0.0172`** (`+0.0218`) | **FAILS (regrows!)** |
| `ow20_sf_1T` | `32×20×40` (`1.6` str) | **Free-slip** | `spin_1T` | `100` | **`5.27%` / `3.77%`** | `1.93e-4` | **`1T1L` (`66.6%`)** | **`+0.0169`** (`+0.0233`) | **FAILS (regrows!)** |
| **`ow14_ns_1T`** | `32×14×40` (`1.6` str) | **No-slip** | `spin_1T` | `140` | **`0.004%` / `0.001%`** | `1.36e-10` | `k0` | **`-0.0548`** (`-0.0563`) | **Quenched** |
| **`ow20_ns_1T`** | **`32×20×40` (`1.6` str)** | **No-slip** | `spin_1T` | `120` | **`0.188%` / `0.137%`** | `1.72e-7` | `1T1L` | **`-0.0312`** (`-0.0509`) | **Quenched (grid caveat)** |
| **`ow14_ns_st1T`** | `32×14×40` (`1.6` str) | **No-slip** | `stand_1T` | `140` | **`0.041%` / `0.009%`** | `1.17e-8` | `k0` | **`-0.0729`** (`-0.0732`) | **Quenched** |
| **`ow14_ns_2T`** | `32×14×40` (`1.6` str) | **No-slip** | `spin_2T` | `120` | **`0.003%` / `0.002%`** | `1.34e-10` | `k0` | **`-0.0387`** (`-0.0563`) | **Quenched** |
| **`ow14_ns_1R`** | `32×14×40` (`1.6` str) | **No-slip** | `1R` | `140` | **`0.241%` / `0.091%`** | `5.20e-7` | `1R` | **`-0.0550`** (`-0.0034`) | **Quenched** |
| **`ow14_ns_1L`** | `32×14×40` (`1.6` str) | **No-slip** | `1L` | `140` | **`0.003%` / `0.001%`** | `3.76e-10` | `k0` | **`-0.0366`** | **Quenched** |
| **`ow14_ns_k0`** | `32×14×40` (`1.6` str) | **No-slip** | `bulk_k0` | `140` | **`0.064%` / `0.014%`** | `1.71e-7` | `k0` | **`-0.0361`** | **Quenched** |

**Key Revision (`C4`, `M3`, `M7`):** With exact-area ports and a free-slip outer wall, Entry `017`'s `5.0%` `tri50_clip` quench is **NOT radially converged**: it regrows into a `1T1L` limit cycle on uniform `nr = 14` (`+0.0181`), stretched `nr = 14` (`+0.0172`), AND stretched `nr = 20` (`+0.0169`). Only the **physical adiabatic no-slip outer wall** restores a radially converged `5.0%` quench—individually quenching all six separate single-mode bombs at $A_0 = 0.04, \psi = 0.35$ on `32×14×40` (and $k = 0$ up to $A_0 \le 0.06$, `C1`/`M7`) and surviving `32×20×40` (`ow20_ns_1T`: `0.137%` end, `slp = -0.0312`, `slp_1T1L = -0.0509`). **Grid caveat (`M3`):** the nonlinear `1T` quench rate slows by `43%` from `nr = 14` (`-0.0548`) to `nr = 20` (`-0.0312`), so exact amplitude-reduction factors (we drop the unconverged `~650×` factor) remain grid-dependent and higher-$\mathrm{Re}$ ($\mathrm{Re} = 1000+$) walls remain untested.

---

## 6. Experiment 4: Coupled-Path Brownian $\Delta t$-Invariance & No-Slip Outer-Wall Stochastic Flip (`C2`, `M5`, `M6`)

- **Exact Coupled-Path Brownian $\Delta t$-Invariance (`M5`):** Running the linear stochastic bell (`32×10×40`, $\sigma_\xi = 2\times 10^{-4}$, `t = 40`) on **identical Brownian paths** at `dt_coarse = 6.0e-4` vs. `dt_fine = 3.0e-4` yields `<E_ch>[10,40] = 9.5693e-7` vs. `9.5698e-7` (**ratio `0.99994`**) and pathwise relative $L^2$ errors **`9.19e-5`** (`E_ch`), **`4.49e-4`** (`PE_1T1L`), and **`4.67e-5`** (`p_mean`), proving exact Euler–Maruyama/Heun $\Delta t$-invariance.
- **Explicit Forcing-Projection Bias (`C2`):** Additive noise `q_noise` enters `res[4]` directly and **bypasses the Erlang-4 / $H_{\text{hp}}$ flame filter** (we retract the pre-audit $H_{\text{hp}}$ / Kramers `10×` explanation). Furthermore, our 6-mode orthonormal $(r, \theta)$ basis has two $m = 1$ patterns (`cos`, `sin`) vs. one $k = 0$ pattern, and the flame sheet $w_f(x)$ projects `1.458×` more variance onto $\cos(\pi x / L_A)$ than onto uniform axial $k = 0$ (`0.9720` vs. `0.6667`), giving an explicit **`2.916×` (`2.92×`) forcing-variance projection bias** into `1T1L` vs. $k = 0$ per unit $\sigma_\xi^2$.
- **Free-Slip Escape Cliff, Noise-Off Persistence & Adiabatic No-Slip Outer-Wall Flip (`exact_port_area = True`, $A_0 = 0$, seed `11`):**

| Run ID | Grid & Outer Wall | Config ($\psi, \sigma_\xi$) | Late / Max $p_{\text{peak}}$ | Late $E_{\text{wave}}$ ($E/\sigma^2$) | $PE_{k=0}$ (`%`) | $PE_{1T1L}$ (`%`) | Dom. Mode | Tail Slope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stoc_p25_s0005` | `32×10`, Free-slip | `ψ = 0.25, σ = 0.0005` | `1.06%` / `2.16%` | `5.18e-6` (`20.7`) | `16.7%` | `22.1%` | `1T1L` (lin) | `+0.0038` |
| `stoc_p25_s0010_lin` | `32×10`, Free-slip (`κ_nl=0`) | `ψ = 0.25, σ = 0.0010` | `2.01%` / `3.97%` | `1.88e-5` (`18.8`) | `17.8%` | `19.9%` | `1T1L` (lin) | `+0.0039` |
| **`stoc_p25_s0010`** | `32×10`, Free-slip | `ψ = 0.25, σ = 0.0010` | **`3.63%`** / `5.94%` | **`5.93e-5` (`59.3`)** | `11.0%` | **`41.6%`** | **`1T1L` (esc)** | `-0.0001` |
| **`stoc_p25_s0020_off`** | `32×10`, Free-slip (**off `t=100`**) | `ψ = 0.25, σ = 0.0020` | **`6.61%`** (`6.80%` post) | **`3.62e-4`** (`3.88e-4` post) | `5.6%` | **`82.9%`** | **`1T1L` (persists!)** | **`+0.0044`** (`+0.0062` `1T1L`) |
| `stoc_ow_sf_p25_s0020` | `32×14`, **Free-slip** | `ψ = 0.25, σ = 0.0020` | `8.14%` / `13.33%` | `4.53e-4` (`113`) | `5.7%` | **`70.5%`** | **`1T1L`** | `+0.0008` |
| **`stoc_ow_ns_p25_s0020`** | `32×14`, **No-slip wall** | `ψ = 0.25, σ = 0.0020` | **`6.32%`** / `11.07%` | **`2.88e-4` (`72`)** | **`70.8%`** | **`7.3%`** | **`k = 0` (FLIPS!)** | **`+0.0072`** |
| **`stoc_ow_ns_p35_s0020`** | `32×14`, **No-slip wall** | **`ψ = 0.35, σ = 0.0020`** | **`5.48%`** / `10.69%` | **`1.55e-4` (`39`)** | **`32.5%`** | `17.4%` | **`k = 0`** | **`+0.0051`** |

**Critical Stochastic Revision (`C2`, `M6`):**
1. **Free-slip wall only:** A genuine nonlinear noise-induced `1T1L` escape occurs at **$\sigma_{\text{crit}} \in (0.0005, 0.0010]$**: at $\sigma = 0.0005$ the response sits on the linear floor ($E/\sigma^2 = 20.7$ matching linear-flame control `18.8`, with near-equal `1T1L` `20–22%` / `k0` `17–18%` shares); at $\sigma = 0.0010$, $E/\sigma^2$ jumps `3.15×` above the linear control to `59.3` (`1T1L` `41.6%`), and switching noise OFF at `t = 100` (`stoc_p25_s0020_off`) proves the escaped `1T1L` state is **self-sustained and growing** (`E`: `3.11e-4 → 3.88e-4`, `P_peak = 6.80%`, `slope_1T1L = +0.0062`, `82.9%` `1T1L`).
2. **Physical Adiabatic No-Slip Outer Wall FLIPS Escape to $k = 0$:** On the exact same `32×14×40` grid at $\psi = 0.25, \sigma = 0.0020$ (same seed, even *despite* the `2.92×` forcing-variance bias into `1T1L`!), switching from free-slip to the **adiabatic no-slip outer wall** crushes `1T1L` (`70.5% → 7.3%`) and **flips dominant stochastic escape to $k = 0$ bulk chugging (`5.7% → 70.8%`, `slp = +0.0072`)**!
3. **Combined Fix ($\psi = 0.35$ + No-Slip Outer Wall):** Stiffening $\psi: 0.25 \to 0.35$ lowers late $E_{\text{wave}}$ (`2.88e-4 → 1.55e-4`) and $PE_{k=0}$ (`1.60e-4 → 3.18e-5`), yet $k = 0$ remains the leading growing component (`32.5%` vs. `17.4%` `1T1L`, `slp = +0.0051`)—directly reflecting `C1`'s discovery that the subcritical $k = 0$ attractor persists past $\psi = 0.35$. All single-seed ratio claims (`2.3×`, `2.5×`) from the pre-audit draft are removed (`M6`).

![Coupled Brownian dt-Invariance, Free-Slip 1T1L Escape Cliff & Adiabatic No-Slip Outer-Wall Flip to k=0](../results/exp018_stochastic_triggering_audit.png)

---

## 7. Honest Remaining Limitations & Open Frontier (`019+`)

1. **Multi-Seed Stochastic Ensembles & High-$\psi$ Fold Closure ($\psi > 0.35$):** Exp 4 uses a single seed (`seed = 11`) for the outer-wall flip and $\psi = 0.35$ comparison; quantitative ratio claims require multi-seed ensembles ($\ge 4$ seeds), and locating the upper saddle-node fold $\psi_{\text{fold}} > 0.35$ requires extending $\psi \in [0.40, 0.55]$ at $A_0 \ge 0.10$.
2. **Higher Reynolds Number & Combined No-Slip Baffle + No-Slip Outer Wall:** All curved-bell outer-wall runs here use constant eddy-viscosity $\mathrm{Re} = 500$ with slip baffles (and `ow20_ns_1T` decay slows `43%` from `nr = 14 → 20`); testing $\mathrm{Re} = 1000\text{--}2000$ and simultaneous no-slip outer wall + no-slip partial-span baffles remains open.
3. **Phenomenological Flame Replacement:** Exp 2 proved that the subcritical $k = 0$ attractor (and hence the no-slip stochastic $k = 0$ flip) is driven directly by the phenomenological cubic flame gain $\kappa_{\text{nl}} = 4.5$ at $\omega_{\text{hp}} = 0.50$. Replacing this closure with physically grounded two-phase spray vaporization / Arrhenius heat release is the primary physics leap for Entry `019+`.
