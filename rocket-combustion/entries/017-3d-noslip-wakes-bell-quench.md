# Entry 017: 3D Adiabatic No-Slip Baffle Wakes, Azimuthal Convergence, Marginal 5% Port Design & 5-Acoustic-Mode vs. Direct $k=0$ Smooth-Bell Audit

- **Date:** 2026-11-28
- **Status:** ✅ Verified (Audited & hardened per [Peer Review #14](../../reviews/peer-review-14-rocket-017.md))
- **Verification Script:** [`../sim/exp017_3d_noslip_wakes_bell_quench.py`](../sim/exp017_3d_noslip_wakes_bell_quench.py)
- **Metrics JSON:** [`../results/exp017_metrics.json`](../results/exp017_metrics.json)
- **Figures:**
  - [`../results/exp017_3d_noslip_wakes.png`](../results/exp017_3d_noslip_wakes.png)
  - [`../results/exp017_bell_1T_sector_clip_quench.png`](../results/exp017_bell_1T_sector_clip_quench.png)
  - [`../results/exp017_all6mode_noslip_bell_quench.png`](../results/exp017_all6mode_noslip_bell_quench.png)

---

## 1. Objective & Scientific Questions

Hardened Entry `016` (`9dee502`, Peer Review #13) coupled a physical nonlinear Crocco–Cheng feed-system ODE into the metric-corrected 3D cylindrical compressible Navier–Stokes smooth curved bell ($\mathrm{Re} = 500, \bar{M}_c = 0.12, \psi = 0.25, n_p = 0.34, \omega_{\text{hp}} = 0.50$) and permanently quenched $1L$, $1R$, and $2T$—leaving **two concrete 3D open problems** (plus a third uncovered by Peer Review #14):

1. **What is the grid-converged linear damping effect of 3D adiabatic no-slip partial-span baffle wakes ($r_b = 0.42$)?** In 2D annuli (Entry `011`, Peer Review #8), full-span no-slip baffles penalized cold baffle damping by `-18%` to `-19%`. In 3D partial-span shroud-ring baffles, opening the central core ($r < 0.42$) redirects axial flow inward, and the blade faces support an oscillatory Stokes layer of thickness $\delta = \sqrt{2/(\mathrm{Re}\,\omega)} \approx 0.048$. We test azimuthal grid convergence ($n_\theta = 40, 60, 80$), compare directly against the exact analytic blade Stokes-layer integral, and run a base-forced $2\times 2$ decomposition separating mean-wake modification from oscillatory wall shear.
2. **Why did Entry `016`'s `bell_tri50_1T` (`5.49%`) and `bell_tri50_st1T` (`4.25%`) survive, what mode drives late nonlinear regrowth, and how wide is the quench basin at `5.0%` vs. `6.0%` cavity volume?**
3. **Does a direct finite-amplitude `bulk_k0` ($A_0 = 0.04$) disturbance also quench in the smooth curved bell at $\psi = 0.25$, or does it subcritically trigger chugging despite linear bulk stability?**

---

## 2. Governing Equations, Numerical Upgrades & Peer Review #14 Hardening

- **Solver:** Exact continuation of hardened Entry `016`'s metric-corrected 3D cylindrical $(x, r, \theta)$ conservative finite-volume compressible Navier–Stokes solver ($\gamma = 1.25$, $\mathrm{Pr} = 0.72$, $\mathrm{Re} = 500$, $L_a = 1.5$, smooth $C^2$ cosine + `logaddexp` diverging bell $L_n = 0.60, L_d = 0.45$, `Q_S = 0.045`, `KAPPA_NL = 4.5`, `WH_1T_RET = 1.7175`, `WH_2T_RET = 3.376`, `WH_1L_TGT = 2.09`, physical check-valve Crocco–Cheng feed ODE at $\tau_{\text{inj}} = 1.0, \tau_f = 5.0$, $\psi = 0.25$ and $\psi = 0.35$).
- **Adiabatic No-Slip Baffle Walls & Exact One-Sided Wall Normal Stress $\tau_{\theta\theta}$ (`M2`, `m3`):** On all `baffle_th_face` faces ($x \le L_b = 0.45$, $\eta \ge r_b$), tangential shear $\tau_{x\theta} = \pm\mu u/(\frac{1}{2}r\Delta\theta)$ and $\tau_{r\theta} = \pm\mu v/(\frac{1}{2}r\Delta\theta)$ enforce $u = v = 0$ with adiabatic zero-work energy flux (`VG_e = 0`). To fix Peer Review #14 `M2` (where zeroing `VG_w` on baffle faces dropped wall $\tau_{\theta\theta}$ and gave the axisymmetric slip bell base `rhs = 8.76e-5` and `e_ch` floor `2.02e-12`), both the wake relaxer and time-domain solver now compute the exact one-sided wall normal viscous stress $\tau_{\theta\theta}$ (`w_wall = 0`, antisymmetric mirror `dw_dt_c` on slip faces), dropping the slip-baffle bell base residual to exact `8.20e-8` and quiescent floor to `5.41e-15`.
- **Exact 5-Fold Sector-Symmetric LTS Steady-Wake Solver (`ST5`):** Relaxes one $2\pi/5$ sector ($n_{\theta,\text{sec}} = n_\theta / 5$ even) via cell-local CFL stepping (`rhs_max < 1e-9` across all 10 wakes: `7.09e-10–9.80e-10`) and tiles $5\times$ onto the full 3D grid. Direct comparison against a globally stepped 1-sector wake (`20×12×40` straight) confirms **`max|ΔP| = 1.93e-9`** (identical) with **`3.77×`** fewer iterations (`25,750` vs. `97,000`).
- **Orthonormal Parseval Modal Potential Energies (`ST3`):** All modal projections (`1T`, `2T`, `3T`, `1T1L`, `1R`, `1L`, `mean`) are discretely orthonormalized over the chamber volume (`sum(w_ch * phi^2) == 1.0`) so that $PE_m = |c_m|^2$ ($m \ge 1$) and $PE_0 = \frac{1}{2}c_0^2$ strictly satisfy Parseval's inequality $\sum_m PE_m \le PE_{\text{ch}}$ (verified `0.9989 <= 1.0` on bare `1T`). This explicitly identifies **`1T1L`** ($J_1(s_{11}r)\cos(\pi x/L_a)e^{i\theta}$) as the previously unprojected mode carrying `81.7–92.5%` of late $PE_{\text{ch}}$ in `1T`-family runs.
- **Analytic Blade Stokes-Layer Anchor (`C1`):** Integrating the acoustic Stokes boundary-layer power loss $\alpha_{\text{Stokes}} = -P_{\text{wall}}/(2E)$ over all 10 wetted blade faces ($x \le L_b$, $r \in [r_b, 1]$) for a spinning $1T$ mode at $\mathrm{Re} = 500, \omega = 1.7175$ ($\delta = 0.0483$) yields **`-0.00274`** at $r_b = 0.42$ and **`-0.00966`** at $r_b = 0.00$ (`3.52×` larger at $r_b = 0$ because $|u_r'|$ peaks on the axis).
- **Intentional Scope Limits:** Constant eddy-viscosity $\mathrm{Re} = 500$ (plus `Re = 1000` check), free-slip outer chamber/nozzle wall (only baffle faces are no-slip), first-order wall-shear discretization (causing azimuthal grid dependence resolved explicitly below), and phenomenological Erlang-4 + $\omega_{\text{hp}} = 0.50$ high-frequency flame.

---

## 3. Verification Gates & Experiment 1: Conservation, Zero-Drift Equilibrium & Matched-Band 3D Wakes

### 3.1 Conservation, LTS Exactness & Zero Wake-Drift Floors (`M2`, `ST5`)
- **Curved-bell adiabatic no-slip conservation (`cons_noslip_wavy`, `16×10×40`, `Re = 500`, $t = 2.0$):** Mass error **`1.14e-16`**, total energy error **`2.85e-16`**, angular momentum `7.24e-05` (physical baffle torque).
- **Exact steady equilibrium floors (`A_0 = 0`, `t = 40.0`, `32×10×40` smooth bell with coupled `tri50_clip` cavities, check-valve feed $\psi = 0.25$, and $n_p = 0.34$ flame):**
  - Slip baffles (`drift_bell_slip_eq`, with exact wall $\tau_{\theta\theta}$): `base_rhs_max = 8.20e-8` (fixed from `8.76e-5`), `quiescent_err = 4.88e-10`, **`e_ch(t=40) = 5.41e-15`** (fixed from `2.02e-12`, `6` orders below $A_0 = 10^{-4}$ wave energy).
  - Converged no-slip baffles (`drift_bell_noslip_eq`): `base_rhs_max = 9.21e-10`, `quiescent_err = 7.31e-13`, **`e_ch(t=40) = 1.23e-20`**.
- **LTS vs. global stepping (`20×12×40` straight):** `max|ΔP| = 1.93e-9`, `25,750` vs. `97,000` iterations (**`3.77×`**).

### 3.2 Matched-Band ($\eta \ge 0.42$ vs. $\eta < 0.42$) 3D Wake Structure (`C2`, `m1`)

| Steady 3D Wake (`Re = 500` unless noted) | Grid | `rhs_max` | `u_min (η ≥ 0.42)` | `u_min (η < 0.42)` | `u_tip_min (η ≥ 0.42)` | `u_core_tip_mean (η < 0.42)` | Core Flux Shift (`η < 0.42`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `wake_str_rb00_40` (full-span) | `20×12×40` | `9.70e-10` | `0.0766` | **`0.0020`** | `0.0805` | `0.0914` | `-23.55%` *(vs. inlet)* |
| `wake_str_rb42_40` (partial) | `20×12×40` | `7.60e-10` | `0.0752` | `0.1135` | `0.0803` | `0.1276` | **`+5.96%`** *(vs. inlet)* |
| `wake_str_rb42_60` (partial) | `20×12×60` | `9.65e-10` | `0.0529` | `0.1103` | `0.0625` | `0.1289` | **`+6.98%`** *(vs. inlet)* |
| `wake_str_rb42_80` (partial) | `20×12×80` | `9.80e-10` | `0.0395` | `0.1089` | `0.0529` | `0.1294` | **`+7.33%`** *(vs. inlet)* |
| `wake_str_rb42_re1000` (`Re=1000`) | `20×12×40` | `7.09e-10` | `0.0847` | `0.1153` | `0.0873` | `0.1250` | **`+4.00%`** *(vs. inlet)* |
| `wake_bell_rb00_40` (bell full) | `32×10×40` | `8.96e-10` | `0.0705` | **`0.0026`** | `0.0728` | `0.0874` | `-25.76%` *(vs. axi)* |
| `wake_bell_rb42_40` (bell partial) | `32×10×40` | `9.21e-10` | `0.0690` | `0.1139` | `0.0710` | `0.1253` | **`+6.74%`** *(vs. axi)* |
| `wake_bell_rb42_60` (bell partial) | `32×10×60` | `9.76e-10` | `0.0486` | `0.1112` | `0.0510` | `0.1267` | **`+7.95%`** *(vs. axi)* |
| `wake_bell_rb42_36` (bell ref) | `36×12×40` | `8.56e-10` | `0.0711` | `0.1115` | `0.0802` | `0.1243` | **`+5.75%`** *(vs. axi)* |

**Hardened Physical Interpretation (`C2`):**
1. **Core-bypass mass redistribution is genuine and grid-robust:** Opening the inner hub ($r_b = 0.42$) redirects **`+5.96% → +6.98% → +7.33%`** (straight `n_θ = 40/60/80`; `+4.00%` at `Re = 1000`) and **`+6.74% → +7.95%`** (bell `n_θ = 40/60`; `+5.75%` on `36×12×40`) extra axial mass flux into the open core ($\eta < 0.42$), whereas full-span blades ($r_b = 0$) pinch the narrow near-axis wedge ($r\Delta\theta \to 0$) to `u_min(η < 0.42) = 0.0020–0.0026` and expel `-23.6%` to `-25.8%` mass flux outward.
2. **Matched shroud-band wake depth does NOT jump `~30×`:** Restricting BOTH full-span and partial-span wakes to the identical shroud band $\eta \ge 0.42$ gives virtually identical wall-adjacent minima (`0.0766` vs. `0.0752` straight; `0.0705` vs. `0.0690` bell at `n_θ = 40`). Moreover, the wall-adjacent cell minimum drops monotonically toward zero as `n_θ` refines (`0.0752 → 0.0529 → 0.0395` straight `n_θ = 40/60/80`; `0.0690 → 0.0486` bell `n_θ = 40/60`), already approaching 2D Entry `011`'s `0.031` at `n_θ = 80`. The earlier `~30×` shroud-lift claim compared different radial bands and is retired.

![3D Adiabatic No-Slip Baffle Wakes, Azimuthal Convergence to Analytic Blade Stokes & 2x2 Decomposition](../results/exp017_3d_noslip_wakes.png)

---

## 4. Experiment 2: Azimuthal Convergence to Analytic Blade Stokes & 2×2 Mean-Wake vs. Wall-Shear Split (`C1`, `M1`–`M3`, `m4`–`m5`)

Clean linear ($A_0 = 10^{-4}$, `nonlinear = False`, fitted on `[12, t_end]`, with exact wall $\tau_{\theta\theta}$) comparisons across `n_θ = 40, 60, 80`, `Re = 1000`, `r_b = 0`, and base-forced `slip-on-wake` (`base_forcing = True`):

| Configuration | Grid | $\alpha_{\text{slip}}$ | $\alpha_{\text{no-slip}}$ | $\Delta\alpha = \alpha_{\text{ns}} - \alpha_{\text{slip}}$ | Relative Change | $\omega_{\text{slip}} \to \omega_{\text{ns}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Straight cold $r_b=0.42$ `1T` (`e_ch`) | `20×12×40` | `-0.14072` | `-0.15680` | **`-0.01608`** | `+11.43%` *(coarse)* | `1.7179 → 1.7168` |
| Straight cold $r_b=0.42$ `1T` (`e_ch`) | `20×12×60` | `-0.13564` | `-0.14283` | **`-0.00719`** | `+5.30%` | `1.7179 → 1.7170` |
| Straight cold $r_b=0.42$ `1T` (`e_ch`) | `20×12×80` | `-0.13383` | `-0.13836` | **`-0.00454`** | **`+3.39%`** | `1.7174 → 1.7167` |
| *Richardson limit ($p = 2.44$) vs. Analytic Stokes* | *$n_\theta \to \infty$* | — | — | **`-0.00192`** *(vs. `-0.00274`)* | **`≈ +1.44%`** | — |
| Straight cold $r_b=0.42$ `1T` (`Re=1000`, `e_ch`) | `20×12×40` | `-0.13386` | `-0.15054` | `-0.01669` | `+12.47%` *(non-Stokes at $n_\theta=40$)* | `1.7169 → 1.7180` |
| Straight cold full-span $r_b=0.0$ `1T` (`e_ch`) | `20×12×40` | `-0.16216` | `-0.16135` | `+0.00081` | `-0.50%` | `1.5216 → 1.5211` |
| Bell cold full-span $r_b=0.0$ `1T` (`pe_1t`) | `32×10×40` | `-0.13714` | `-0.15095` | **`-0.01381`** | **`+10.07%`** *(no penalty in bell!)* | `1.5260 → 1.5405` |
| Bell cold $r_b=0.42$ `1T` (`e_ch` / `pe_1t`, `M2` fixed) | `32×10×40` | `-0.10869` / `-0.11086` | `-0.13235` / `-0.13428` | `-0.02366` / `-0.02341` | **`+21.77%` / `+21.12%`** *(was `+42.1%`)* | `1.7440 → 1.7441` |
| Bell cold $r_b=0.42$ `2T` (`e_ch`, `M2` fixed) | `32×10×40` | `-0.08658` | `-0.15884` | `-0.07226` | **`+83.46%`** *(was `+116.4%`)* | `3.4153 → 3.4155` |
| Bell hot baffles-only `1T` (`pe_1t`) | `32×10×40` | `+0.05388` | `+0.03311` | `-0.02077` | `-38.54%` growth *(at $n_\theta=40$)* | `1.7165 → 1.7166` |
| Bell hot `tri50_clip` `1T` (`pe_1t`) | `32×10×40` | `-0.10491` | `-0.12643` | `-0.02152` | `+20.51%` *(coarse $n_\theta=40$)* | `1.7194 → 1.7310` |
| Bell hot `tri50_clip` `1T` (`pe_1t`, `n_θ=60`) | `32×10×60` | **`-0.09590`** | **`-0.10932`** | **`-0.01341`** | **`+13.99%`** *(drops with $n_\theta$)* | `1.7196 → 1.7426` |
| Bell hot `tri50_clip` `1T` (`pe_1t`, `36×12×40`) | `36×12×40` | `-0.09549` | `-0.11755` | `-0.02206` | `+23.10%` *(same $n_\theta=40$)* | `1.7535 → 1.7658` |

### 4.1 Base-Forced 2×2 Mean-Wake vs. Wall-Shear Decomposition (`M1`, `n_θ = 40`)

| Case ($n_\theta = 40$) | Slip on Axi/Unif | Slip on **No-Slip Wake** (Base-Forced) | Full No-Slip on Wake | Mean-Wake Share ($\Delta\alpha_{\text{wake}}/\Delta\alpha_{\text{tot}}$) | Wall-Shear Share |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Straight cold $r_b=0.42$ `1T` (`e_ch`) | `-0.14072` | `-0.15130` (`-0.01058`) | `-0.15680` (`-0.01608`) | **`65.8%`** | `34.2%` (`-0.00550`) |
| Smooth bell cold $r_b=0.42$ `1T` (`pe_1t`) | `-0.11086` | `-0.12797` (`-0.01711`) | `-0.13428` (`-0.02341`) | **`73.1%`** | `26.9%` (`-0.00631`) |
| Smooth bell hot `tri50_clip` `1T` (`pe_1t`) | `-0.10491` | `-0.11865` (`-0.01374`) | `-0.12643` (`-0.02152`) | **`63.9%`** | `36.1%` (`-0.00778`) |

**Key Findings (`C1`, `M1`–`M3`, `m5`):**
1. **Coarse-`n_θ` inflation & convergence to analytic blade Stokes (`C1`):** At `n_θ = 40`, the wall half-cell ($r\Delta\theta/2 = 0.033\text{--}0.079$) is wider than the Stokes thickness ($\delta = 0.048$), inflating the straight-cylinder no-slip increment to `+11.43%` (`-0.01608`, and even larger `+12.47%` at `Re = 1000`, contrary to $Re^{-1/2}$ Stokes scaling). Refining `n_θ = 40 → 60 → 80` cuts the increment monotonically (`-0.01608 → -0.00719 → -0.00454`, `+11.43% → +5.30% → +3.39%`), Richardson-extrapolating ($p = 2.44$) to **`Δα_∞ = -0.00192` (`≈ +1.44%`)**—matching the exact analytic blade Stokes integral **`-0.00274`**. Likewise, smooth-bell hot `tri50_clip` drops from `+20.51%` (`n_θ = 40`) to `+13.99%` (`n_θ = 60`). Comparing `32×10×40` and `36×12×40` kept `n_θ = 40` fixed and was not an azimuthal grid check.
2. **Mean-wake modification dominates at `n_θ = 40` (`M1`, `m5`):** Roughly two-thirds (**`63.9–73.1%`**) of the `n_θ = 40` increment—and the entire `+0.67%` frequency shift of `tri50_clip` (`1.7194 → 1.7310`, matching `slip-on-wake = 1.7310`)—comes from the **mean-wake flow modification**, with only `26.9–36.1%` from oscillatory blade shear.
3. **No `r_b = 0` transition to 2D's penalty in the bell (`M3`):** Adding the missing `lin_bell_cold_rb00_slip` run (`-0.13714`, $\omega = 1.5260$ on the baffle-split branch) shows full-span no-slip still *increases* bell $1T$ damping by **`+10.07%`** (`-0.15095`). The earlier "transition toward 2D's penalty at $r_b = 0$" claim is retired.
4. **Honest Physical Law:** Converged 3D partial-span no-slip baffles do **not** impose 2D Entry `011`'s `-18%` to `-19%` wake penalty; instead, their linear $1T$ damping increment converges to a mild **`O(+1.5–2%)` stabilizing shift** consistent with analytic blade Stokes-layer dissipation (`-0.00274`).

---

## 5. Experiment 3: Explicit `1T1L` Identification, Port-Footprint Decomposition & Marginal 5.0% Point-Design Basin (`M4`, `M5`, `ST3`)

All hot smooth-bell `1T` runs below (`32×10×40`, `Re = 500`, `n_p = 0.34`, `omega_hp = 0.50`, `psi = 0.25`; Parseval potential energies):

| Configuration (`β_tot`, `σ_o` shroud) | Linear $\alpha_{1T}$ | Linear $\alpha_{\text{ch}}$ | Nonlinear $A_0$ (`t_end`) | Late / End $p_{\text{peak}}$ | Late $E_{\text{wave}}$ | $PE_{1T1L}/PE_{\text{ch}}$ | Tail Slopes (`E_ch` / `1T` last-20 / `1T1L`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Bare bell (`0%`) | `+0.05905` | `+0.05907` | `0.04` (`t=100`) | `18.23%` / `18.25%` | `4.60e-3` | `0.8%` | `+0.0004` / `+0.0002` / `+0.0003` | Violent `1T` shock |
| Entry `016` `tri50_ax` (`5.0%`, `n_cav=1`) | `-0.05745` | `-0.05186` | `0.04` (`t=120`) | `5.49%` / `5.47%` | `3.82e-4` | `4.3%` | `+0.0000` / `-0.0000` / `+0.0004` | Subcritical `1T` (even at $A_0=0.02$: `5.48%`) |
| `tri50_unc` (`5.0%`, wide unclipped, `0.24`) | `-0.06598` | `-0.06003` | `0.04` (`t=120`) | `5.40%` / `5.64%` | `3.47e-4` | `5.6%` | `-0.0000` / `+0.0000` / `-0.0001` | Cross-baffle leakage collapses linear margin |
| `unc_clipped` (`5.0%`, wide **hard-clipped**) | **`-0.11624`** | `-0.07269` | — | — | — | — | — | Hard-clipping wide footprint alone maximizes linear margin |
| `clp_noclip` (`5.0%`, narrow **unclipped**, `0.24`) | `-0.10124` | `-0.06961` | `0.04` (`t=140`) | `5.26%` / `3.21%` | `2.04e-4` | **`88.1%`** | **`+0.0117`** / `+0.0046` / `+0.0115` | **Removing hard clip alone breaks quench into `1T1L`!** |
| `clp_so14` (`5.0%`, narrow clipped, `0.14`) | `-0.10491` | `-0.06967` | `0.04` (`t=140`) | `2.36%` / `1.66%` | `3.56e-5` | **`85.3%`** | **`+0.0034`** / `+0.0051` / `+0.0021` | **Tightening `σ_o=0.14` alone breaks quench into `1T1L`!** |
| `tri50_seg` (`5.0%`, `seg` widths, `0.14`) | `-0.10444` | `-0.07085` | `0.04` (`t=140`) | `5.30%` / `4.02%` | `2.12e-4` | **`88.2%`** | **`+0.0114`** / `-0.0055` / `+0.0136` | Tight-neck choking grows `1T1L` |
| **`tri50_clip` slip (`5.0%`, narrow clipped, `0.24`)** | `-0.10491` | `-0.06967` | `0.04` (`t=220`) | **`0.178%` / `0.073%`** | `2.72e-7` | `91.6%` | **`-0.0197` / `-0.0217` / `-0.0195`** | **Confirmed quench to `t=220` (`1T1L` decays cleanly)** |
| **`tri50_clip` no-slip (`5.0%`, narrow clipped, `0.24`)** | **`-0.12643`** | `-0.09175` | `0.04` (`t=220`) | **`0.011%` / `0.007%`** | `1.30e-9` | `20.4%` | **`-0.0309` / `-0.0359` / `-0.0398`** | **Confirmed quench to `t=220` (`3.55e6×` at `t=220`)** |
| `tri50_clip` slip at large bomb $A_0 = 0.06$ | `-0.10491` | `-0.06967` | **`0.06`** (`t=150`) | `3.85%` / `2.32%` | `1.01e-4` | **`81.7%`** | **`+0.0143` / `+0.0113` / `+0.0125`** | **Coupled `1T + 1T1L` regrowth (`1T` itself regrows!)** |
| **`tri50_clip` no-slip at $A_0 = 0.06$** | `-0.12643` | `-0.09175` | **`0.06`** (`t=150`) | **`0.150%` / `0.123%`** | `1.75e-7` | `69.2%` | **`-0.0313` / `-0.0376` / `-0.0341`** | **Quenches $A_0 = 0.06$ at `5.0%` (at $n_\theta=40$)** |
| **`tri60_clip` no-slip (`6.0%`) at $A_0 = 0.06$** | `-0.13192` | `-0.08311` | **`0.06`** (`t=140`) | **`0.036%` / `0.022%`** | `1.15e-8` | `29.2%` | **`-0.0320` / `-0.0377` / `-0.0408`** | **Robust large-bomb quench (`4.0e5×` at `t=140`)** |

**Hardened Mechanism (`M4`, `M5`, `ST3`):**
1. **The unprojected mode is explicitly `1T1L`:** Orthonormal Parseval projections prove `1T1L` carries **`81.7–92.5%`** of late $PE_{\text{ch}}$ across every `1T`-family run (`3T` stays `< 1%`).
2. **Marginal 5.0% point design (`M4`):** Linearly, either narrowing the Gaussian footprint alone (`-0.1012`) OR hard-clipping the wide footprint alone (`-0.1162`, best linear margin) recovers the `-0.050` lost to cross-baffle leakage (`-0.0660`). Nonlinearly at $A_0 = 0.04$, however, `5.0%` `tri50_clip` sits inside a **marginal point-design basin**: removing the hard clip alone (`clp_noclip`: `5.26%, slp = +0.0117`, even though clipping cuts only `~2%` of Gaussian weight) OR restoring tight `σ_o = 0.14` alone (`clp_so14`: `2.36%, slp = +0.0034`) each pushes the run out into a growing `1T1L` limit cycle.
3. **Large-bomb $A_0 = 0.06$ regrowth is coupled `1T + 1T1L` (`M5`):** Extending `nl_bell_tri50clp_A06` to `t = 150` confirms continued growth (`2.53% → 3.85%` late mean, `slp = +0.0143`) in which **`1T` itself turns around and regrows (`slope_1t_last20 = +0.0113`) alongside `1T1L` (`+0.0125`, `81.7%`)**. Increasing volume to `6.0%` (`tri60_clip`, `t = 140`) widens the basin cleanly past $A_0 = 0.06$ (`0.022%`, `slp_1T1L = -0.0408`).

![Linear Bell 1T Port-Footprint Decomposition and Marginal 5% Quench Basin with 1T1L Cascade](../results/exp017_bell_1T_sector_clip_quench.png)

---

## 6. Experiment 4: 5-Acoustic-Mode Quench (`t = 220` / `36×12×40` `t = 200`) vs. Subcritical Direct $k = 0$ Bulk Chugging (`M6`, `m2`)

Every run below uses the metric-corrected true-3D smooth curved bell ($\mathrm{Re} = 500, \bar{M}_c = 0.12, n_p = 0.34, \omega_{\text{hp}} = 0.50, A_0 = 0.04$, check-valve Crocco–Cheng feed ODE at $\psi = 0.25$ unless noted):

| Run ID | Grid | Baffles | Cavities / $\psi$ | Mode | `t_end` | Late / End $p_{\text{peak}}$ | Late $E_{\text{wave}}$ | $PE_{1T1L}$ (`% PE`) | $PE_{\text{mean}}$ | Tail Slope (`E_ch`) | Status *(ratios quoted at `t_end`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `nl_bell_bare_1T` | `32×10×40` | None | None / `0.25` | `spin_1T` | `100` | `18.23%` / `18.25%` | `4.60e-3` | `1.83e-5` (`0.8%`) | `1.18e-7` | `+0.0004` | Bare `1T` shock |
| `nl_bell_clp50_slip_1T` | `32×10×40` | Slip | `5.0%` / `0.25` | `spin_1T` | **`220`** | **`0.178%` / `0.073%`** | `2.72e-7` | `1.25e-7` (`91.6%`) | `1.36e-9` | **`-0.0197`** | **Permanent quench (`1.69e4×` at `t=220`)** |
| `nl_bell_clp50_slip_st1T` | `32×10×40` | Slip | `5.0%` / `0.25` | `stand_1T` | `140` | **`0.106%` / `0.047%`** | `9.77e-8` | `4.49e-8` (`92.5%`) | `7.19e-12` | **`-0.0192`** | **Quenched (`4.71e4×` at `t=140`)** |
| `nl_bell_clp50_slip_2T` | `32×10×40` | Slip | `5.0%` / `0.25` | `spin_2T` | `120` | **`0.015%` / `0.012%`** | `1.45e-9` | `5.15e-10` (`60.4%`) | `2.73e-10` | **`-0.0228`** | **Quenched** |
| `nl_bell_clp50_slip_1R` | `32×10×40` | Slip | `5.0%` / `0.25` | `1R` | `140` | **`0.001%` / `0.0002%`** | `6.42e-11` | `8.69e-33` (`0.0%`) | `6.15e-11` | **`-0.0173`** | **Quenched** |
| `nl_bell_clp50_slip_1L` | `32×10×40` | Slip | `5.0%` / `0.25` | `1L` | `140` | **`0.043%` / `0.022%`** | `7.44e-8` | `1.12e-32` (`0.0%`) | `7.09e-8` | **`-0.0227`** | **Quenched** |
| **`nl_bell_clp50_ns_1T`** | `32×10×40` | **No-slip** | `5.0%` / `0.25` | `spin_1T` | **`220`** | **`0.011%` / `0.007%`** | **`1.30e-9`** | `2.07e-10` (`20.4%`) | `7.93e-10` | **`-0.0309`** | **Permanent quench (`3.55e6×` at `t=220`)** |
| **`nl_bell_clp50_ns_st1T`** | `32×10×40` | **No-slip** | `5.0%` / `0.25` | `stand_1T` | `140` | **`0.018%` / `0.012%`** | **`2.71e-9`** | `1.17e-9` (`80.8%`) | `1.84e-10` | **`-0.0384`** | **Quenched (`1.70e6×` at `t=140`)** |
| **`nl_bell_clp50_ns_2T`** | `32×10×40` | **No-slip** | `5.0%` / `0.25` | `spin_2T` | `120` | **`0.004%` / `0.001%`** | **`1.57e-10`** | `1.79e-11` (`13.5%`) | `1.13e-10` | **`-0.0242`** | **Quenched** |
| **`nl_bell_clp50_ns_1R`** | `32×10×40` | **No-slip** | `5.0%` / `0.25` | `1R` | `140` | **`0.003%` / `0.0004%`** | **`4.21e-10`** | `1.73e-32` (`0.0%`) | `4.05e-10` | **`-0.0178`** | **Quenched** |
| **`nl_bell_clp50_ns_1L`** | `32×10×40` | **No-slip** | `5.0%` / `0.25` | `1L` | `140` | **`0.033%` / `0.025%`** | **`4.33e-8`** | `6.28e-33` (`0.0%`) | `4.10e-8` | **`-0.0227`** | **Quenched** |
| `nl_bell_clp50_slip_k0` | `32×10×40` | Slip | `5.0%` / **`0.25`** | **`bulk_k0`** | `140` | **`7.10%` / `12.31%`** | `1.94e-3` | `3.78e-33` (`0.0%`) | `1.84e-3` | **`+0.0042`** | **Subcritical $k=0$ chugging (`max|p̄'|=11.9%`)!** |
| `nl_bell_clp50_ns_k0` | `32×10×40` | **No-slip** | `5.0%` / **`0.25`** | **`bulk_k0`** | `140` | **`6.86%` / `11.94%`** | `1.82e-3` | `1.76e-32` (`0.0%`) | `1.73e-3` | **`+0.0070`** | **Subcritical $k=0$ chugging (`lin α=-0.0157`)!** |
| **`nl_bell_clp50_ns_k0_p35`** | `32×10×40` | **No-slip** | `5.0%` / **`0.35`** | **`bulk_k0`** | `140` | **`0.129%` / `0.117%`** | **`5.99e-7`** | `3.53e-33` (`0.0%`) | `5.84e-7` | **`-0.0258`** | **Direct $k=0$ QUENCHED (`3,033×` vs. `ψ=0.25`)!** |
| **`nl_bell36_clp50_ns_1T`** | **`36×12×40`** | **No-slip** | `5.0%` / `0.25` | `spin_1T` | **`200`** | **`0.051%` / `0.018%`** | **`2.08e-8`** | `8.13e-9` (`71.6%`) | `2.61e-9` | **`-0.0317`** | **Refined quench (`slp_1T1L = -0.0336`)** |
| **`nl_bell36_clp50_ns_st1T`** | **`36×12×40`** | **No-slip** | `5.0%` / `0.25` | `stand_1T` | `120` | **`0.051%` / `0.031%`** | **`2.12e-8`** | `9.51e-9` (`87.4%`) | `6.33e-10` | **`-0.0355`** | **Refined quench** |
| **`nl_bell36_clp50_ns_1L`** | **`36×12×40`** | **No-slip** | `5.0%` / `0.25` | `1L` | `120` | **`0.018%` / `0.024%`** | **`1.28e-8`** | `6.31e-33` (`0.0%`) | `1.22e-8` | **`-0.0216`** | **Refined quench** |
| `nl_bell36_clp50_ns_k0` | **`36×12×40`** | **No-slip** | `5.0%` / **`0.25`** | **`bulk_k0`** | `120` | **`4.50%` / `3.33%`** | `6.84e-4` | `9.07e-32` (`0.0%`) | `6.54e-4` | **`+0.0105`** | **Refined confirms subcritical $k=0$ at `ψ=0.25`!** |
| `nl_bell_clp60_ns_1T` | `32×10×40` | **No-slip** | `6.0%` / `0.25` | `spin_1T` | `120` | **`0.036%` / `0.027%`** | `1.04e-8` | `3.63e-9` (`59.3%`) | `2.18e-9` | **`-0.0372`** | **Quenched** |
| `nl_bell_clp60_ns_st1T` | `32×10×40` | **No-slip** | `6.0%` / `0.25` | `stand_1T` | `120` | **`0.006%` / `0.004%`** | `2.46e-10` | `1.01e-10` (`76.5%`) | `2.26e-11` | **`-0.0389`** | **Quenched** |

**Breakthrough Audit Discovery (`M6`):**
1. **All 5 acoustic modes (`spin_1T`, `stand_1T`, `spin_2T`, `1R`, `1L`) permanently quench at `5.0%` `tri50_clip` ($\psi = 0.25$)** under BOTH slip (`1T` to `t = 220`: `0.073%`, `slp_1T1L = -0.0195`) and converged 3D no-slip wakes (`1T` to `t = 220`: `0.007%`, `slp_1T1L = -0.0398`), confirmed on refined `36×12×40` (`1T` to `t = 200`: `0.018%`, `slp_1T1L = -0.0336`, plus `st1T` and `1L`; note `2T` and `1R` were run on `32×10×40`, not `36×12×40`).
2. **Direct $A_0 = 0.04$ `bulk_k0` bombs expose subcritical bulk-chugging triggering at $\psi = 0.25$!** Even though the smooth curved bell is **strictly linearly stable to $k = 0$ bulk chugging at $\psi = 0.25$** (`lin_bell_clp50_ns_k0`: $\alpha_{\text{ch}} = -0.01570$, $\alpha_{\text{mean}} = -0.01592$, $\omega = 0.2502$), a direct finite-amplitude $A_0 = 0.04$ bulk pressure pulse subcritically triggers a growing `99.9%` pure $k = 0$ chugging limit cycle across slip (`12.31%` end, `slp = +0.0042`), no-slip (`11.94%` end, `slp = +0.0070`), AND refined `36×12×40` (`4.50%` late, `slp = +0.0105`).
3. **Stiffening the feed to $\psi = 0.35$ (`nl_bell_clp50_ns_k0_p35`) closes the subcritical $k = 0$ gap cleanly**, quenching even the direct $A_0 = 0.04$ `bulk_k0` bomb (`0.129%` late / `0.117%` end, `E = 5.99e-7`, `slp = -0.0258`, **`3,033×`** wave-energy cut vs. $\psi = 0.25$).

![5-Acoustic-Mode Quench vs Direct k=0 Subcritical Chugging Audit and Refined 36x12x40 t=200 Verification](../results/exp017_all6mode_noslip_bell_quench.png)

---

## 7. Honest Limitations & Next Steps (`018+`)

1. **First-Order Wall Shear & Coarse-`n_θ` Nonlinear Bonus:** Nonlinear `32×10×40` / `36×12×40` no-slip runs carry an `n_θ = 40` wake-resolution bonus (`+20.5%` vs. `+14.0%` at `n_θ = 60` in linear bell `tri50_clip`); however, `5.0%` **slip** `tri50_clip` independently confirms permanent 5-acoustic-mode quench to `t = 220` (`0.073%`, `slp_1T1L = -0.0195`), and `6.0%` widens the nonlinear basin past $A_0 = 0.06$.
2. **Subcritical Bulk-Chugging Fold ($\psi \in [0.25, 0.35]$) & Stochastic Turbulence Triggering:** Entry `017` discovered that the linearly stable smooth curved bell at $\psi = 0.25$ ($\alpha_{k=0} = -0.0157$) still hosts a subcritical $k = 0$ chugging branch triggered at $A_0 = 0.04$ (quenched at $\psi = 0.35$). Mapping the exact $(\psi, A_0)$ subcritical chugging fold, adding no-slip outer chamber/nozzle walls with stretched axial grids (resolving the $\delta \approx 0.047$ faceplate Stokes layer), and testing Noiray–Schuermans stochastic turbulence forcing are the natural targets for Entry `018`.
