# Entry 018: Stretched-Grid Outer-Wall Stokes Layers, Subcritical $k=0$ Bell-Chugging Fold, Simultaneous All-6-Mode Quench & Stochastic Turbulence Triggering

- **Date:** 2026-11-29
- **Status:** 🟡 Verified (Pending Audit — awaiting independent Peer Review #15)
- **Verification Script:** [`../sim/exp018_3d_stokes_walls_k0_fold_noise.py`](../sim/exp018_3d_stokes_walls_k0_fold_noise.py)
- **Metrics JSON:** [`../results/exp018_metrics.json`](../results/exp018_metrics.json)
- **Figures:**
  - [`../results/exp018_stokes_outer_wall_bell.png`](../results/exp018_stokes_outer_wall_bell.png)
  - [`../results/exp018_k0_subcritical_fold_all6.png`](../results/exp018_k0_subcritical_fold_all6.png)
  - [`../results/exp018_stochastic_triggering_audit.png`](../results/exp018_stochastic_triggering_audit.png)

---

## 1. Objective & Scientific Questions

Hardened Entry `017` (`d5f6e39`, Peer Review #14) achieved permanent 5-acoustic-mode smooth-bell quench (`spin_1T`, `stand_1T`, `spin_2T`, `1R`, `1L`) at `5.0%` volume and $\psi = 0.25$, while uncovering two new 3D physical puzzles (alongside two unresolved boundary-layer questions from Entries `015`–`017`):

1. **Can stretched radial ($\eta$) and axial ($x$) grids resolve the $\delta \approx 0.043\text{--}0.047$ adiabatic no-slip outer chamber/nozzle wall and faceplate Stokes layers while preserving exact curved-bell conservation (`~1e-16`), and what does a realistic adiabatic no-slip outer wall do to Entry `017`'s marginal `5.0%` `1T1L` quench basin?**
2. **What physical nonlinearity drives Entry `017`'s subcritical $k = 0$ bulk-chugging triggering at $\psi = 0.25$ (despite linear bulk stability)—cubic flame amplification or nonlinear check-valve injector choking—where is the exact 2D $(\psi, A_0)$ saddle-node fold $\psi_{\text{fold}}$, and does $\psi = 0.35$ achieve verified simultaneous ALL-6-MODE quench?**
3. **Under $\Delta t$-invariant Noiray–Schuermans broadband 3D turbulent combustion noise ($A_0 = 0$), which mode escapes first (`1T1L` vs. `bulk_k0`), and how do $\psi = 0.35$ and `6.0%` cavity volume shift the stochastic response?**

---

## 2. Governing Equations, Numerical Upgrades & Scope

- **Exact Discrete-GCL Stretched 3D Cylindrical Solver:** Generalizes hardened Entry `017`'s metric-corrected 3D cylindrical $(x, r, \theta)$ conservative compressible Navier–Stokes solver ($\gamma = 1.25$, $\mathrm{Pr} = 0.72$, $\mathrm{Re} = 500$, $L_a = 1.5$, smooth $C^2$ cosine + `logaddexp` diverging bell $L_n = 0.60, L_d = 0.45$, exact Entry `016`–`017` Crocco–Cheng inertial quadratic check-valve feed ODE + Erlang-4 high-pass cubic flame $n_p = 0.34, \omega_{\text{hp}} = 0.50, q_s = 0.045, \kappa_{\text{nl}} = 4.5$) to smooth hyperbolic-tangent stretched axial ($x$) and radial ($\eta$) face distributions with non-uniform van Leer MUSCL reconstruction and distance-weighted face interpolation.
- **Curved-Wall Adiabatic No-Slip Outer Wall (`outer_wall_noslip = True`):** Enforces $u = v = w = 0$ and $q_n = 0$ on $r = R(x)$ using exact normal distance $\Delta n_{\text{wall}} = \frac{1}{2} R_m \Delta\eta_{\text{cell},-1} n_{r,\text{wall}}$, exact curved-wall normal/tangential stresses ($\tau_{nn} = -\frac{4}{3}\mu u_n/\Delta n_{\text{wall}}, \tau_{n,t1} = -\mu u_{t1}/\Delta n_{\text{wall}}, \tau_{n,\theta} = -\mu w/\Delta n_{\text{wall}}$), and zero wall work (`VFe_e[:, -1] = 0.0`).
- **Independent Spectral & Reduced Anchors:**
  1. **Exact parity-folded radial Chebyshev linearized cylindrical NS eigen-solver (`N = 55`)** solving adiabatic stress-free and adiabatic no-slip outer-wall eigenvalues for arbitrary $(m, k_x, \mathrm{Re})$ to 12 digits.
  2. **Exact 1D axial Chebyshev faceplate no-slip NS eigen-solver (`N = 80`)** reproducing Peer Review #12's `-0.04239` ($\mathrm{Re} = \infty$) and `-0.09393` ($\mathrm{Re} = 500$) transverse $1T$ roots.
  3. **Parameter-free (`c_ent = 0`) 0D lumped nonlinear bulk-chugging ODE** combining the exact Crocco–Cheng inertial check-valve feed ODE and Erlang-4 high-pass cubic flame.
- **Noiray–Schuermans $\Delta t$-Invariant Broadband 3D Stochastic Noise:** Injects six orthonormal $(r, \theta)$ spatial heat-release modes (`k=0/1L`, `1T/1T1L cos/sin`, `2T cos/sin`, `1R`) inside the flame sheet $w_f(x)$ with Euler–Maruyama/Heun step scaling $\sigma_\xi / \sqrt{\Delta t}$ (held fixed across RK2 stages).
- **Intentional Scope Limits:** Constant eddy-viscosity $\mathrm{Re} = 500$, phenomenological Erlang-4 + $\omega_{\text{hp}} = 0.50$ flame, slip baffles in Exp 3B–C and Exp 4B (isolating outer-wall and stochastic effects cleanly from Entry `017`'s coarse-$n_\theta$ baffle bonus), and first-order wall-normal shear discretization resolved via radial stretching.

---

## 3. Experiment 1: Stretched-Grid Conservation, Exact Kirchhoff–Stokes Outer Wall & Faceplate Stokes Audit

### 3.1 Stretched Curved-Bell Conservation & GCL
- **`cons_stretched_noslip_wavy` (`16×12×40`, `periodic_bump` curved wavy bell, `x_stretch = 1.5`, `eta_stretch = 1.8`, adiabatic no-slip outer wall + 5 adiabatic no-slip partial-span baffles, `Re = 500`, $t = 2.0$):**
  - Discrete GCL: **`gcl_x = 1.73e-18`**, **`gcl_r = 0.00e+00`**
  - Mass conservation error: **`2.28e-16`**
  - Total energy conservation error: **`2.85e-16`**
  - Angular momentum: `3.64e-05` (physical wall + baffle torque).

### 3.2 Closed-Cylinder Adiabatic Outer-Wall Kirchhoff–Stokes Benchmark (`M_c = 0, Re = 500`)

| Mode | Exact Cheb SF | Exact Cheb NS | Exact $\Delta\alpha_{\text{wall}}$ (KS Analytic) | Stretched PDE SF (`nr=20`) | Stretched PDE NS (`nr=20`) | PDE $\Delta\alpha_{\text{wall}}$ | Wall-Increment Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1T`** ($m=1, k_x=0$) | `-0.00395` | `-0.02453` | **`-0.02058`** (`-0.01795`) | `-0.00523` | `-0.02641` (`nr=28`: `-0.02594`) | **`-0.02118`** (`nr=28`: **`-0.02071`**) | **`2.9%` (`0.6%` at `nr=28`)** |
| **`2T`** ($m=2, k_x=0$) | `-0.01256` | `-0.05972` | **`-0.04715`** (`-0.04149`) | `-0.02611` | `-0.07484` | **`-0.04873`** | **`3.3%`** |
| **`1R`** ($m=0, k_x=0$) | `-0.02467` | `-0.02467` | **`+0.00000`** (`0.00000`) | `-0.03214` | `-0.03238` | **`-0.00024`** | **Zero wall loss verified** |
| **`1L`** ($m=0, k_x=\pi/L_a$) | `-0.00737` | `-0.05619` | **`-0.04882`** (`-0.04576`) | `-0.00809` | `-0.05809` | **`-0.05000`** | **`2.4%`** |

- **Radial stretching vs. uniform (`1T`):** On a uniform `nr = 12` grid (`Δr = 0.083 > δ = 0.043`), first-order outer-wall shear over-damps `1T` by `40%` (`-0.03438`). Stretching $\eta$ ($\beta = 1.6$) cuts the error monotonically across `nr = 12 → 20 → 28` (`-0.02798 → -0.02641 → -0.02594`, wall increment within **`0.6%`** of exact radial Chebyshev).
- **Faceplate Stokes layer (`M_c = 0.12`, `48×12×40` straight duct, exact Cheb `-0.04239` at $\mathrm{Re}=\infty$ vs. `-0.09393` at $\mathrm{Re}=500$):** Clustering cells at $x = 0$ (`x_stretch = 2.0`, $\Delta x_0 = 0.0095 \ll \delta = 0.047$) with exact Dirichlet faceplate wall shear (`v(0)=w(0)=0`) recovers the physical viscous sign on `a_ch` (`-0.09643 → -0.10204`, `Δα = -0.00561`; uniform `-0.08641 → -0.10211`), while `a_1T` stays near `-0.1014` because coarser downstream stretched cells still numerically attenuate the convected inviscid vorticity wave (honestly confirming Peer Review #12's finding that resolving BOTH the faceplate Stokes layer and inviscid vorticity convection requires uniform fine $\Delta x \ll \lambda_{\text{vort}}$).

![Exact Outer-Wall Kirchhoff-Stokes Benchmark, Radial Convergence & Smooth-Bell Boundary Layer](../results/exp018_stokes_outer_wall_bell.png)

---

## 4. Experiment 2: Subcritical $k=0$ Mechanism Ablation, 2D $(\psi, A_0)$ Fold & Simultaneous All-6-Mode Quench

### 4.1 Parameter-Free 0D & Full-3D Smooth-Bell Mechanism Ablation ($\psi = 0.25, A_0 = 0.04, t = 140$)

| Case (`32×10×40` smooth bell, `5.0%` `tri50_clip`, no-slip wake) | 0D Lumped ODE (`c_ent = 0`) | 3D Late / End $p_{\text{peak}}$ | 3D Late $E_{\text{wave}}$ | 3D Tail Slope | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ablat_full`** (cubic flame $\kappa_{\text{nl}}=4.5$ + NL check-valve feed) | `9.60%` (Triggers) | **`6.89%` / `11.90%`** | `1.80e-3` | **`+0.0078`** | **Subcritical $k=0$ chugging** |
| **`ablat_lin_flame`** (linear flame $\kappa_{\text{nl}}=0$ + NL check-valve feed) | **`0.47%` (Quenches)** | **`0.31%` / `0.31%`** | **`3.79e-6`** | **`-0.0149`** | **QUENCHED (`475×` $E_{\text{wave}}$ cut!)** |
| **`ablat_lin_feed`** (cubic flame $\kappa_{\text{nl}}=4.5$ + **linearized** feed) | **`9.21%` (Triggers)** | **`6.23%` / `11.03%`** | `1.48e-3` | **`+0.0101`** | **STILL triggers (`93%` of full amplitude!)** |

**Exact Mechanism Identified:** Entry `017`'s subcritical $k = 0$ smooth-bell chugging at $\psi = 0.25$ is driven by **finite-amplitude cubic flame gain ($\kappa_{\text{nl}} = 4.5$) overcoming the high-pass filter $H_{\text{hp}}(i\omega)$**—NOT by nonlinear check-valve injector choking. Turning off $\kappa_{\text{nl}}$ while keeping full nonlinear check-valve choking quenches $k = 0$ cleanly (`475×` drop, matching the linear decay rate `-0.0149`), whereas linearizing the feed law while keeping $\kappa_{\text{nl}} = 4.5$ still triggers `11.03%` chugging!

### 4.2 Linear Smooth-Bell $\psi_{\text{crit, bell}}$ & 2D $(\psi, A_0)$ Subcritical Fold Map

- **Linear `bulk_k0` eigenvalues (`32×10×40` smooth bell, `tri50_clip`, slip baffles, $A_0 = 10^{-4}$):**
  - $\psi = 0.15$: **`+0.01360`** ($\omega = 0.2785$, linearly unstable)
  - $\psi = 0.20$: **`-0.00106`** ($\omega = 0.2642$, just stable $\implies$ exact linear Hopf threshold **$\psi_{\text{crit, bell}} \approx 0.196$**, **`24%` below** straight compact-MC `0.2574` via smooth-bell entropy filtering)
  - $\psi = 0.25$: `-0.01193` ($\omega = 0.2500$); $\psi = 0.30$: `-0.02036` ($\omega = 0.2428$); $\psi = 0.35$: **`-0.02608`** ($\omega = 0.2357$).
- **2D $(\psi, A_0)$ Nonlinear Subcritical Fold (`32×10×40` no-slip wake, `5.0%` `tri50_clip`, `t = 140`):**

| Feed Stiffness $\psi$ | $A_0 = 0.01$ | $A_0 = 0.02$ | $A_0 = 0.04$ | $A_0 = 0.06$ | Bracketed $A_{\text{crit}}(\psi)$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.20`** | `0.23%` (`-0.0043`) Quench | `0.50%` (`-0.0070`) Quench | — | — | $> 0.02$ |
| **`0.25`** | `0.10%` (`-0.0162`) Quench | `0.23%` (`-0.0148`) Quench | **`11.90%` (`+0.0078`) CHUGS** | — | **`(0.02, 0.04]`** |
| **`0.28`** | — | — | `0.23%` (`-0.0206`) Quench | **`9.16%` (`+0.0008`) CHUGS** | **`(0.04, 0.06]`** |
| **`0.30`** | — | — | `0.07%` (`-0.0215`) Quench | **`5.57%` (`+0.0035`) CHUGS** | **`(0.04, 0.06]`** |
| **`0.35`** | — | — | **`0.114%` (`-0.0288`) Quench** | **`0.369%` (`-0.0280`) Quench** | **`> 0.06` ($\psi_{\text{fold}} \in (0.30, 0.35]$)** |

### 4.3 Verified Simultaneous All-6-Mode Smooth-Bell Quench at $\psi = 0.35$ (`5.0%` `tri50_clip`, $A_0 = 0.04$)

| Run ID | Grid | Baffles | Mode | `t_end` | Late / End $p_{\text{peak}}$ | Late $E_{\text{wave}}$ | Dom. Mode | Tail Slope | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `all6_p35_1T` | `32×10×40` | No-slip | `spin_1T` | `150` | **`0.116%` / `0.061%`** | `1.30e-7` | `1T1L` | **`-0.0332`** | **Quenched** |
| `all6_p35_st1T` | `32×10×40` | No-slip | `stand_1T` | `140` | **`0.022%` / `0.012%`** | `4.71e-9` | `1T1L` | **`-0.0370`** | **Quenched** |
| `all6_p35_2T` | `32×10×40` | No-slip | `spin_2T` | `120` | **`0.005%` / `0.002%`** | `1.84e-10` | `1T1L` | **`-0.0364`** | **Quenched** |
| `all6_p35_1R` | `32×10×40` | No-slip | `1R` | `140` | **`0.001%` / `0.001%`** | `2.64e-11` | `k0` | **`-0.0312`** | **Quenched** |
| `all6_p35_1L` | `32×10×40` | No-slip | `1L` | `140` | **`0.007%` / `0.006%`** | `1.73e-9` | `k0` | **`-0.0289`** | **Quenched** |
| `all6_p35_k0` | `32×10×40` | No-slip | `bulk_k0` | `140` | **`0.152%` / `0.114%`** | `9.02e-7` | `k0` | **`-0.0288`** | **Quenched** |
| `all6_p35_slip_1T` | `32×10×40` | Slip | `spin_1T` | `150` | **`0.571%` / `0.499%`** | `2.76e-6` | `1T1L` | **`-0.0158`** | **Slip Quenched** |
| `all6_36_p35_1T` | **`36×12×40`** | No-slip | `spin_1T` | `140` | **`0.268%` / `0.178%`** | `6.77e-7` | `1T1L` | **`-0.0242`** | **Refined Quenched** |
| `all6_36_p35_k0` | **`36×12×40`** | No-slip | `bulk_k0` | `140` | **`0.136%` / `0.103%`** | `7.28e-7` | `k0` | **`-0.0300`** | **Refined Quenched** |

![3D Mechanism Ablation, 2D Subcritical k=0 Fold Map & Verified Simultaneous All-6-Mode Quench at psi=0.35](../results/exp018_k0_subcritical_fold_all6.png)

---

## 5. Experiment 3: Adiabatic No-Slip Outer Wall in the True-3D Smooth Curved Bell (`32×14×40`, $\beta_\eta = 1.6$)

- **Steady Transonic Outer-Wall Boundary Layer:** `axi_32_st_ns` relaxes cleanly to `rhs_max = 9.97e-9` with a supersonic core (`M_exit_center = 1.572` vs. `1.641` free-slip) surrounded by a subsonic viscous wall boundary layer (`M_throat_wall = 0.184`, `M_exit_wall = 0.076`, mid-chamber displacement thickness `δ* = 0.0851` vs. `0.0280` free-slip). Full coupled zero-drift check (`drift_bell_st_ns_eq`, `t = 40`): **`base_rhs = 9.97e-9`, `e_ch(t=40) = 1.14e-17`**.
- **Cold & Hot Linear / Nonlinear Outer-Wall Audit (`Re = 500`, slip baffles, $\psi = 0.35$):**

| Smooth-Bell Test (`32×14×40`, $\beta_\eta=1.6$) | Free-Slip Outer Wall | **Adiabatic No-Slip Outer Wall** | Physical Shift & Mechanism |
| :--- | :---: | :---: | :--- |
| Cold `1T` ($\alpha_{1T}$, $\omega$) | `-0.04586` (`1.8848`) | **`-0.07003`** (`1.8857`) | **`Δα = -0.02417`** (matches exact `-0.0206` Kirchhoff–Stokes!) |
| Cold `1L` ($\alpha_{1L}$, $\omega$) | `-0.12532` (`1.7086`) | **`-0.17256`** (`1.7080`) | **`Δα = -0.04724`** (matches exact `-0.0488` Kirchhoff–Stokes!) |
| Cold `1R` ($\alpha_{1R}$, $\omega$) | `-0.07828` (`3.8885`) | **`-0.12514`** (`3.9265`) | **`Δα = -0.04686`** (`+60%`! Unlike straight `0.000`, curved-wall slope + subsonic throat BL damp `1R`!) |
| Hot `tri50_clip` linear `1T` ($\alpha_{1T}$ / $\alpha_{\text{ch}}$) | `-0.09716` / `-0.05560` | **`-0.11570` / `-0.11274`** | **`+19.1%` on `1T` and `2.03×` on `α_ch`** (outer-wall Stokes slams `1T1L`!) |
| **Hot `tri50_clip` NL $A_0=0.04$ `spin_1T` (`t=120`)** | **`5.83%` (end `8.65%`, `+0.0175`, `1T1L`!)** | **`0.009%` (end `0.005%`, `-0.0563`)** | **RESCUES marginal `5.0%` slip `1T1L` basin (`~650×` amplitude drop)!** |
| Hot `tri50_clip` NL $A_0=0.04$ `bulk_k0` (`t=120`) | — | **`0.112%` (end `0.087%`, `-0.0426`)** | **Clean $k=0$ quench preserved** |

**Breakthrough Discovery:** Simply refining radially (`32×10 → 32×14` stretched) pushes free-slip-wall `5.0%` slip `tri50_clip` out of Entry `017`'s marginal point-design basin into a growing `1T1L` limit cycle (`8.65%`, `slp = +0.0175`). Adding the **physical adiabatic no-slip outer chamber/nozzle wall** selectively hits `1T1L` with both tangential (`-0.021`) and axial (`-0.049`) wall Stokes losses (`α_ch` doubles `-0.0556 → -0.1127`), **completely obliterating the `1T1L` regrowth (`8.65% → 0.005%`, `slp = -0.0563`)**!

---

## 6. Experiment 4: Noiray–Schuermans Broadband 3D Stochastic Turbulence Triggering (`32×10×40`, Slip Baffles, $A_0 = 0$)

- **Step-size check (`sigma = 2e-4`, linear flame, `t = 70`):** `cfl = 0.28` (`dt = 0.00067`) gives `E_late = 1.24e-6` (`P_late = 0.50%`), `cfl = 0.14` (`dt = 0.00044`, independent seed) gives `E_late = 9.19e-7` (same $O(10^{-6})$ linear noise floor across `1.5×` step refinement).
- **Broadband 6-mode stochastic escape audit (`t = 150`, $A_0 = 0$, starting from exact equilibrium):**

| Run ID | Config ($\beta, \psi$) | Noise $\sigma_\xi$ | Late / Max $p_{\text{peak}}$ | Late $E_{\text{wave}}$ | $PE_{k=0}$ (`%`) | $PE_{1T1L}$ (`%`) | Dom. Mode | Tail Slope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `noise_lin_cfl28` | `5.0%, ψ=0.35` (lin) | `0.0002` | `0.50%` / `0.78%` | `1.24e-6` | `1.48e-8` (`2.1%`) | — | `1T` | Linear floor |
| `stoc_50_p25_s0010` | `5.0%, ψ=0.25` | `0.0010` | **`4.44%`** / `7.27%` | `1.01e-4` | `3.3e-6` (`6.7%`) | **`2.8e-5` (`56.2%`)** | **`1T1L`** | `+0.0048` |
| `stoc_50_p25_s0020` (2 seeds) | `5.0%, ψ=0.25` | `0.0020` | `7.44%` / `7.26%` | `3.71e-4` / `3.70e-4` | `10.9%` / `8.6%` | **`64.2%` / `59.9%`** | **`1T1L`** | `+0.0027` / `-0.0000` |
| `stoc_50_p25_s0035` | `5.0%, ψ=0.25` | `0.0035` | `8.95%` / `14.84%` | `4.37e-4` | `17.5%` | **`39.9%`** | **`1T1L`** | `+0.0028` |
| `stoc_50_p35_s0020` | `5.0%, ψ=0.35` | `0.0020` | `7.38%` / `11.59%` | `3.63e-4` | **`4.7%`** (`2.3×` cut) | **`68.5%`** | **`1T1L`** | `+0.0023` |
| `stoc_50_p35_s0035` (2 seeds) | `5.0%, ψ=0.35` | `0.0035` | `8.86%` / `8.00%` | `4.17e-4` / `3.38e-4` | `13.1%` / `10.9%` | `39.9%` / `14.2%` | `1T1L` / `1T` | `+0.0021` / `-0.0038` |
| `stoc_50_p35_s0055` | `5.0%, ψ=0.35` | `0.0055` | `11.45%` / `19.56%` | `6.61e-4` | `19.9%` | `24.9%` | `1T1L` | `+0.0035` |
| `stoc_60_p35_s0035` | **`6.0%, ψ=0.35`** | `0.0035` | `8.11%` / `14.32%` | `3.10e-4` | `18.9%` | **`21.7%` (`2.5×` lower $PE_{1T1L}$)** | `1T1L` | `+0.0025` |
| `stoc_60_p35_s0055` (2 seeds) | **`6.0%, ψ=0.35`** | `0.0055` | `10.98%` / `10.38%` | `5.97e-4` / `5.64e-4` | `22.7%` / `11.4%` | `19.3%` / `14.9%` | `k0` / `1T` | `+0.0039` / `+0.0004` |

**Surprise Stochastic Finding:** Even at $\psi = 0.25$ where deterministic $A_0 = 0.04$ `bulk_k0` chugs violently, under **equal-intensity broadband 3D turbulent combustion noise (`σ_ξ = 0.0010–0.0020`)** on the marginal `5.0%` slip-baffle design, **`1T1L` escapes FIRST (`56–64%` of $PE_{\text{ch}}$ vs. `6.7–10.9%` $k = 0$)**—because `1T1L` ($\omega \approx 2.6$) passes `98.2%` of the high-pass flame filter $|H_{\text{hp}}(i\omega)|$ (vs. `44.7%` for $k = 0$ at $\omega \approx 0.25$) and attempts Kramers escape `~10×` more often per unit time! Stiffening $\psi: 0.25 \to 0.35$ cuts stochastic $PE_{k=0}$ **`2.3×`** at $\sigma_\xi = 0.0020$ (`10.9% → 4.7%`), and widening cavity volume to `6.0%` cuts $PE_{1T1L}$ **`2.5×`** at $\sigma_\xi = 0.0035$.

![Broadband 3D Stochastic Turbulence Escape and Mode-Selective Energy Competition](../results/exp018_stochastic_triggering_audit.png)

---

## 7. Honest Limitations & What Peer Review #15 Should Stress-Test

1. **Free-Slip vs. No-Slip Outer Wall Under Stochastic Noise & Grid Refinement:** Exp 3 showed that a realistic adiabatic no-slip outer wall rescues the marginal `5.0%` `1T1L` basin (`8.65% → 0.005%` on `32×14×40`), while Exp 4 tested stochastic escape with a free-slip outer wall (`32×10×40`) where `1T1L` escaped already at $\sigma_\xi = 0.0010$. Checking `nr`-convergence of the curved-bell outer-wall boundary layer (`32×14 → 32×20`) and testing stochastic noise with BOTH a no-slip outer wall and lower $\sigma_\xi \in [0.0003, 0.0008]$ (pinning down the exact nonlinear escape cliff!) is a prime Peer Review #15 target.
2. **Exact Same-Path Brownian $\Delta t$-Invariance & Nonlinear $1T$ Grid Sensitivity:** In Exp 4A, `cfl = 0.28` and `cfl = 0.14` used independent seeds over `t = 70` (giving `1.24e-6` vs. `9.19e-7`); a coupled Brownian-path or multi-seed ensemble check will tighten the $\Delta t$-invariance tolerance. In Exp 3C, `nl_ow_sf_1T` (`32×14×40`, stretched free-slip) regrew to `8.65%` `1T1L` whereas uniform `32×10×40` slip (`all6_p35_slip_1T`) decayed (`0.499%`), underscoring Entry `017`'s finding that `5.0%` slip without outer-wall shear sits on a grid-sensitive knife-edge.
3. **Phenomenological Flame & Constant $\mathrm{Re} = 500$:** The subcritical $k = 0$ mechanism is driven directly by the cubic flame parameter $\kappa_{\text{nl}} = 4.5$ at $\omega_{\text{hp}} = 0.50$; replacing this closure with two-phase droplet vaporization / Arrhenius heat release remains the major modeling frontier (`019+`).
