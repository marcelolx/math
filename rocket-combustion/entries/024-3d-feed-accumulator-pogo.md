# Entry 024 — Passive & Active Feed-Line Accumulator (Pogo Suppressor) for Thermal-Preheating $k = 0$ Chugging & Stochastic Resonance

- **Date:** 2026-12-06
- **Status:** `🟡 Verified (Pending Independent Audit)`
- **Verification Script:** [`exp024_3d_feed_accumulator_pogo.py`](../sim/exp024_3d_feed_accumulator_pogo.py) (`SCRIPT_SHA = 2236e0c6f377`) · C99 Kernel: [`c_pogo_3d_kernel.c`](../sim/c_pogo_3d_kernel.c) (`KERNEL_SHA = b66616a69d7d`) · Wrapper: [`c_pogo_3d_wrapper.py`](../sim/c_pogo_3d_wrapper.py)
- **Metrics & Figures:** [`exp024_metrics.json`](../results/exp024_metrics.json) (bit-exact cached rerun SHA-256 `c06c78a8caa77e3c4aff482190d00e382afb06ea13b5d889d6b5fe4d3125099e`), [`fig_exp024_passive_accumulator.png`](../results/fig_exp024_passive_accumulator.png), [`fig_exp024_active_servo_valve.png`](../results/fig_exp024_active_servo_valve.png), [`fig_exp024_3d_nonlinear_stochastic.png`](../results/fig_exp024_3d_nonlinear_stochastic.png)
- **Depends on:** Entry [`022`](022-3d-nonisothermal-spray-preheating.md) (11-equation non-isothermal 3D Euler–Euler spray smooth-bell combustor, Peer Review #19)

---

## 1. Objective & Shrunk Target

Entry [`022`](022-3d-nonisothermal-spray-preheating.md) (Peer Review #19) proved that non-isothermal droplet thermal inertia ($T_{\text{boil}} = 0.38, \tau_T = 0.55$) quenches high-frequency `1T` instabilities by `50×`, **but** doubled chamber liquid inventory ($Z_{\text{ch}} \approx 0.287$) opens a low-frequency ($\omega \approx 0.135$) **supercritical $k = 0$ chugging instability** at nominal injector pressure drop $\psi = 0.25$ ($\alpha_{k0} > 0$, growing monotonically to `10–13%` RMS) and leaves a stubborn stochastic $k = 0$ resonance floor (`8.4–9.0%` at $\psi = 0.25$; still `5.55 ± 3.08%` even after paying a `2.6×` DC pump-head penalty to stiffen the injector to $\psi = 0.65$).

**Target:** Couple a conserved, physically causal **6-state hydraulic feed-line accumulator (pogo suppressor) & 2nd-order electro-hydraulic servo-valve network** directly into Entry `022`'s 11-equation 3D smooth-bell combustor (`c_pogo_3d_kernel.c`), and establish—both analytically and in full 3D (`48×14×40`, 5 adiabatic no-slip baffles + retuned 5.0% Helmholtz cavities)—exact design laws for stabilizing thermal-preheating $k = 0$ chugging and collapsing the stochastic floor at **zero extra DC pump-head penalty**:
1. **Passive Gas-Spring Accumulator (Pogo Suppressor):** Quantify the **anti-resonance capacitance window** ($C_a \approx C_{a,\text{res}}$), the **interior two-branch coalescence optimum in orifice resistance $R_a$** (hydraulic analogue of the Helmholtz cavity Exceptional Point), the **over-compliant short-circuiting cliff**, and the **Exact Passive Impedance Magnitude Ceiling** on short-coupled injector manifolds ($\omega\tau_u \ll 1$).
2. **Active 2nd-Order Electro-Hydraulic Servo-Valve:** Quantify zero-head-penalty stabilization of Entry `022`'s exact short-coupled $\psi = 0.25, \tau_{\text{inj}} = 1.0$ combustor, the **Actuator-Lag Phase-Flip Cliff** ($\omega_v \le \omega_{v,\text{crit}}$), **causal derivative-lead rescue**, the **nonlinear stroke-saturation cliff** ($u_{\max}$), simultaneous multi-mode (`k = 0, 1T, 1R`) and slow-preheating ($\tau_T = 1.50$) quench, and full 3D 3-seed $t = 200$ stochastic floor collapse.

---

## 2. Governing Equations & Exact Analytical Anchors

The chamber physics is Entry `022`'s audited 11-equation 3D cylindrical stretched-grid compressible Navier–Stokes + non-isothermal dilute Euler–Euler spray solver ($\gamma = 1.25$, $\mathrm{Re} = 2000$, $\mathrm{Pr} = \mathrm{Sc} = 0.72$, $M_c = 0.20$, $\bar{p} = 0.80$, $\kappa_c = 1.5$, $\tau_d = 0.55$, $\tau_T = 0.55$ [plus $1.50$ check], $T_{\text{boil}} = 0.38$, $\Delta T_{\text{boil}} = 0.05$, $\beta_u = 15.0$, 5 adiabatic no-slip partial-span baffles + `CAV_5PCT_RET`: 5 outer cavities $\omega_H = 1.45, \beta = 3.5\%$ + 1 hub cavity $\omega_H = 3.50, \beta = 1.5\%$).

At the injector faceplate ($x = 0$), let $\delta p_{\text{face}}(t) \equiv (p_{\text{face}} - \bar{p}_{\text{face}})/\bar{p}$ be the area-weighted faceplate pressure perturbation (orthogonal to all azimuthal $m \ge 1$ modes) and define the quadratic/linear hydraulic orifice resistance
$$R(m) = \begin{cases}\frac{1}{2}\left(\frac{m|m|}{M_c} - M_c\right) & (f_{\text{nl}} = 1), \\ m - M_c & (f_{\text{nl}} = 0).\end{cases}$$
We couple the 6-state feed vector $\mathbf{y}_f = (\dot{m}_u, \dot{m}_{\text{inj}}, \delta p_a, u_{\text{act}}, v_{\text{act}}, p_{\text{filt}})$ (exact steady state $\mathbf{y}_{f,\text{eq}} = (M_c, M_c, 0, 0, 0, 0)$, **zero DC pump-head offset**):

1. **Mode 0 (Entry `022` Exact Single-Lump Feed):** $\tau_{\text{inj}}\dot{m}_{\text{inj}}' = -R(\dot{m}_{\text{inj}}) - \frac{M_c}{2\psi}\delta p_{\text{face}}$ (check valve $\dot{m}_{\text{inj}} \ge 0$).
2. **Mode 1 (Two-Branch Feed Line + Passive Gas-Spring Accumulator, $\psi_u + \psi_d = \psi$):**
   $$q_a = \frac{\dot{m}_u - \dot{m}_{\text{inj}}}{M_c}, \qquad \frac{d(\delta p_a)}{dt} = \frac{q_a}{C_a}, \qquad \delta p_m = \delta p_a + R_a q_a + R_{a,\text{nl}}|q_a|q_a,$$
   $$\tau_u \frac{d\dot{m}_u}{dt} = -R(\dot{m}_u) - \frac{M_c}{2\psi_u}\delta p_m, \qquad \tau_d \frac{d\dot{m}_{\text{inj}}}{dt} = -R(\dot{m}_{\text{inj}}) + \frac{M_c}{2\psi_d}(\delta p_m - \delta p_{\text{face}}).$$
   - **Exact rigid-tee limit ($C_a \to 0^+$):** Eliminating $\delta p_m$ under $q_a \equiv 0$ recovers single-lump feed identically with $\psi_{\text{tot}} = \psi_u + \psi_d$ and $\tau_{\text{eff}} = (\psi_u\tau_u + \psi_d\tau_d)/(\psi_u + \psi_d)$.
   - **Exact Passive Lyapunov Energy Law (linearized, $\delta p_{\text{face}} = 0$):**
     $$E_{\text{feed}} = \frac{1}{2}\left[\frac{2\psi_u\tau_u}{M_c^2}(m_u')^2 + \frac{2\psi_d\tau_d}{M_c^2}(m_{\text{inj}}')^2 + C_a(\delta p_a)^2\right] \implies \frac{dE_{\text{feed}}}{dt} = -\frac{2\psi_u}{M_c^2}(m_u')^2 - \frac{2\psi_d}{M_c^2}(m_{\text{inj}}')^2 - R_a q_a^2 \le 0.$$
   - **Exact Complex Feed Admittance & Anti-Resonance Law:**
     $$Y_{\text{pass}}(s) \equiv -\frac{\hat{m}_{\text{inj}}(s)/M_c}{\widehat{\delta p}_{\text{face}}(s)} = \left[Z_d(s) + \left(Z_u(s)^{-1} + Z_a(s)^{-1}\right)^{-1}\right]^{-1}, \quad Z_{u,d} = 2\psi_{u,d}(1 + s\tau_{u,d}), \quad Z_a = R_a + \frac{1}{s C_a}.$$
     Define equivalent AC stiffness $\psi_{\text{eq}}(\omega) \equiv 1/(2|Y(i\omega)|)$. When downcomer inertia is significant ($\omega\tau_u > 1$), parallel LC anti-resonance at
     $$C_{a,\text{res}} = \frac{1}{2\psi_u\tau_u\omega^2}$$
     ($C_{a,\text{res}} = 19.8$ for $\psi_u = 0.09, \tau_u = 18.0, \omega = 0.125$) drives $Z_u^{-1} + Z_a^{-1} \to 0$ (bounded by $R_a$), boosting $\psi_{\text{eq}}$ far above $\psi_u + \psi_d$ at zero DC pump head. Conversely, when $\omega\tau_u \ll 1$ (short manifold $\tau_u = 1.0, \omega\tau_u \approx 0.14$), $Z_u \approx 2\psi_u$ is resistive and placing $Z_a$ in parallel **strictly reduces $|Z_{\text{eff}}|$ below $2(\psi_u + \psi_d)$** (**Exact Passive Impedance Magnitude Ceiling**).
3. **Mode 2 (Active Causal 2nd-Order Electro-Hydraulic Servo-Valve on Single-Lump Feed, zero DC offset):**
   $$\frac{dp_{\text{filt}}}{dt} = \frac{\delta p_{\text{face}} - p_{\text{filt}}}{\tau_{df}}, \qquad u_{\text{cmd}} = \operatorname{clip}\!\left(K_p\,\delta p_{\text{face}} + K_d\frac{\delta p_{\text{face}} - p_{\text{filt}}}{\tau_{df}},\; -u_{\max},\; +u_{\max}\right),$$
   $$\frac{du_{\text{act}}}{dt} = v_{\text{act}}, \qquad \frac{dv_{\text{act}}}{dt} = \omega_v^2(u_{\text{cmd}} - u_{\text{act}}) - 2\zeta_v\omega_v v_{\text{act}}, \qquad \tau_{\text{inj}}\frac{d\dot{m}_{\text{inj}}}{dt} = -R(\dot{m}_{\text{inj}}) + \frac{M_c}{2\psi}(u_{\text{act}} - \delta p_{\text{face}}).$$
   Linearized admittance $Y_{\text{act}}(s) = \frac{1 - G_c(s)G_v(s)}{2\psi(1 + s\tau_{\text{inj}})}$ with $G_v(s) = \frac{\omega_v^2}{s^2 + 2\zeta_v\omega_v s + \omega_v^2}$ gives ideal fast stiffness $\psi_{\text{eff}} = \psi/(1 - K_p)$ ($4\times$ at $K_p = 0.75$) for $\omega \ll \omega_v$, **but** crosses $-90^\circ$ phase lag ($\operatorname{Re} G_v < 0$) when $\omega_v \lesssim \omega$, flipping $1 - \operatorname{Re}(K_p G_v) > 1$ (**Actuator-Lag Phase-Flip Cliff**).
4. **Mode 3 (Hybrid):** Simultaneous two-branch passive accumulator + downstream active servo-valve.

---

## 3. Verification & Experiment Results (`5` Bases + `82` Simulations)

### Exp 1 — Code, Conservation, Convergence & Transfer-Function Verification

| Benchmark | Measured Metric | Verdict |
| :--- | :--- | :---: |
| **Mode 0 vs. Entry `022` `NonIsoCKernel` parity** (`12×8×16` bell + baffles + 5+1 cavities) | `max|ΔQ_rhs| = 0.00e+00`, `Δcav = 0.00e+00`, `Δdm = 0.00e+00`, `Δflux = 0.00e+00` | PASS (bit-exact) |
| **Rigid-tee $C_a = 0$ parity** ($\psi_u=0.15, \psi_d=0.10, \tau_{u,d}=1.0$ vs. Mode 0) | `max|ΔQ_rhs| = 0.00e+00`, `max|Δdm| = 0.00e+00` | PASS (bit-exact) |
| **10-config independent pure-NumPy 11-eq + 6-ODE parity** (Modes 0–3, nonlinear $R_{a,\text{nl}}$, check-valve `m_inj=-0.05`, saturated/unsaturated valve, lead, baffles, cavities, noise) | `max_feed_err = 5.55e-16`, `max_pde_err = 0.00e+00` | PASS (machine $\epsilon$) |
| **Exact passive Lyapunov energy dissipation law** | `|dE_feed/dt - diss_exact| = 0.00e+00` (`dE/dt = -0.035353`) | PASS (exact) |
| **Coupled 3D PDE + 6-ODE RK2 temporal order** ($\Delta t = 2\times 10^{-3} \to 5\times 10^{-4}$) | Passive M1: $p_Q = 2.043, p_f = 2.043$; Active M2: $p_Q = 2.042, p_f = 2.074$ | PASS ($O(\Delta t^2)$) |
| **Harmonic forced transfer-function parity** ($\omega = 0.135$, Modes 0–3) | `max rel err = 1.55e-4` | PASS |
| **Continuous $C_a \to 0^+$ rigid-tee convergence** ($C_a = 10^{-1} \to 10^{-4}$) | Order `1.00005` (`5.69e-3 → 5.69e-6`) | PASS ($O(C_a)$) |
| **Coupled-path Brownian $\Delta t$-invariance** (full 3D `48×14×40`, $t = 4.0$, $\Delta t = 2.5\text{ vs }5.0\times 10^{-4}$) | Active `rel_L2 = 6.88e-5` (`rel_end = 7.47e-5`); Passive `rel_L2 = 6.96e-5` (`7.33e-5`) | PASS |
| **Bit-exact deterministic JSON rerun** | Identical SHA-256 `c06c78a8...` across consecutive cached runs | PASS |

All 5 matched axisymmetric bases converged globally to `rhs_max = 7.73e-11`–`1.38e-10` (`axi_drift_max_dp = 1.98e-10`). On the dense linear $k = 0$ parameter maps (exact axisymmetric `nth = 1` with matched 5.0% outer+hub cavities `CAV_AXI_5PCT`), every cross-check against full 3D `48×14×40` (5 no-slip baffles + 5+1 discrete cavities `CAV_5PCT_RET`) agrees closely with a small uniform baffle viscous drag offset $\Delta\alpha_{\text{baffle}} \approx -0.0008$ to $-0.0020$ (all $R^2 \ge 0.9944$). Note: in 3D, inserting 5 no-slip baffles onto an unbaffled axisymmetric base creates a tiny `0.035%` initial wake kick (`e2_3d_drift_025`), which rings at the exact bare eigenmode (`+0.00246`, $R^2 = 1.0000$, identical to `e2_3d_lin_short_bare_025`: `+0.00247`, $R^2 = 1.0000$); consequently, full 3D linear anchors are fit with an offset-aware cosine around their initial pressure rather than subtracting a mismatched bare-feed wake drift.

---

### Exp 2 — Passive Accumulator Anti-Resonance Window, Orifice Coalescence Optimum & Short-Line Ceiling

![Passive Accumulator Anti-Resonance, Orifice Coalescence & Short-Line Ceiling](../results/fig_exp024_passive_accumulator.png)

1. **Deep-Throttle Long-Downcomer Anti-Resonance Window ($\psi = 0.14 = 0.09 + 0.05$, $\tau_u = 18.0, \tau_d = 1.0$, $4.6\times$ lower DC pump head than Entry `022`'s stiff $\psi = 0.65$):**
   - Bare ($C_a = 0$): violently unstable at **$\alpha = +0.01827$** ($\omega = 0.1160$, $R^2 = 1.0000$; full 3D `48×14×40` **`+0.01747`**, $R^2 = 1.0000$).
   - Sweeping $C_a$ at $R_a = 0.15$ carves a crisp U-shaped stability window centered right on the analytical anti-resonance $C_{a,\text{res}} = 19.8$:
     - $C_a = 6$: `+0.01008` $\to$ $C_a = 12$: `+0.00084` $\to$ $C_a = 16$: **`-0.00585`** $\to$ **$C_a = 20$: `-0.01052`** ($\omega$ jumps `0.116 → 0.133`) $\to$ $C_a = 24$: `-0.00915` $\to$ $C_a = 30$: `-0.00295`.
   - **Over-Compliant Short-Circuiting Cliff:** Increasing $C_a$ past `35` short-circuits $\psi_u$ ($\psi_{\text{eq}}$ drops to `0.189` at $C_a = 40$ and `0.152` at $C_a = 60$), flipping the combustor **back to strong instability**: `+0.00420` ($C_a = 40$) and **`+0.01099`** ($C_a = 60$).

2. **Interior Orifice-Resistance Coalescence Optimum ($C_a = 20, \psi = 0.14$ — Hydraulic EP Analogue):**

| Orifice $R_a$ | Late Least-Damped $\alpha_{[50,155]}$ | Late $\omega_{[50,155]}$ | $R^2_{\text{late}}$ | Physical Regime |
| :---: | :---: | :---: | :---: | :--- |
| `0.00` | `-0.01517` | `0.1076` | `0.9967` | Under-damped standpipe branch rings weakly |
| `0.02` | `-0.01827` | `0.1082` | `0.9965` | Standpipe branch still least-damped |
| **`0.05`** | **`-0.02345`** | `0.1130` | `0.9984` | **Two-branch coalescence minimum (beats $\psi=0.65$ `-0.01599`!)** |
| **`0.08`** | **`-0.02356`** (Full 3D: **`-0.02149`**) | `0.1229` | `0.9993` | **Optimal coalescence plateau ($4.6\times$ lower DC head than $\psi=0.65$)** |
| `0.10` | `-0.02041` | `0.1282` | `0.9996` | Chamber branch takes over above coalescence |
| `0.15` | `-0.01144` | `0.1333` | `1.0000` | Over-damped anti-resonance softening |
| `0.30` | `+0.00206` | `0.1325` | `1.0000` | Orifice chokes standpipe $\to$ reverts unstable |
| `0.80` | `+0.01271` | `0.1259` | `1.0000` | Nearly recovers bare long downcomer (`+0.01827`) |

3. **Exact Passive Impedance Magnitude Ceiling on Short Feed Lines ($\tau_u = \tau_d = 1.0, \psi = 0.25 = 0.15 + 0.10$):**
   - At realistic orifice damping $R_a = 0.25$, $\psi_{\text{eq}}(0.135)$ drops monotonically from `0.2523` ($C_a = 0$) to `0.2234` ($C_a = 12$) and `0.1747` ($C_a = 60$), and **$\alpha$ remains strictly positive everywhere** (`+0.00385 → +0.00159` min at $C_a = 8$ $\to$ `+0.00554` at $C_a = 24$ $\to$ **`+0.00962`** at $C_a = 60$, `2.5×` worse than bare; full 3D bare `+0.00247`). Even an unphysically low-loss $R_a = 0.05$ edge case at $C_a = 12$ yields only a paper-thin `-0.00043` phase-shift wobble. Passive pogo suppressors fundamentally require inductive downcomer inertia ($\omega\tau_u > 1$).

4. **Full 3D (`48×14×40`) Deep-Throttle Nonlinear Shocks ($A_0 = 14\%, t = 160, \psi = 0.14$):**
   - Bare ($C_a = 0$): **erupts violently to `41.03%` late RMS (`75.53%` peak, `a1R = 7.01%`)**.
   - Tuned Passive ($C_a = 20, R_a = 0.08$, with nonlinear port drag $R_{a,\text{nl}} = 0.20$): **quenched `26.3×` down to `1.56%` late RMS** (`dp_a_peak = 0.084`), while a `14%` `spin_1T` shock is simultaneously quenched to **`0.39%`** (`a1T = 0.00%`).
   - Over-Compliant ($C_a = 60, R_a = 0.15$): short-circuits upstream $\psi_u$ and **erupts back to `16.45%` late RMS (`27.08%` peak)**.

---

### Exp 3 — Active 2nd-Order Servo-Valve on Entry `022`'s Short-Coupled Combustor ($\psi = 0.25, \tau_{\text{inj}} = 1.0$)

![Active Servo-Valve Phase-Flip Cliff, Stroke Saturation & Grid Invariance](../results/fig_exp024_active_servo_valve.png)

1. **Bandwidth Sweep, Phase-Matching Resonance & Actuator-Lag Phase-Flip Cliff ($K_p = 0.75, \zeta_v = 0.4, u_{\max} = 0.30$):**
   - Fast valve ($\omega_v = 2.00, 0.80$): $\alpha = -0.02507, -0.02843$ ($R^2 = 1.0000$) — already `1.6–1.8×` stronger than Entry `022`'s `2.6×`-head stiff pump $\psi = 0.65$ (`-0.01599`) at **zero extra DC pump head**.
   - Optimal phase-matching bandwidth ($\omega_v = 0.40 \to 0.25$): $\alpha$ plunges to **`-0.03618`** (full 3D `48×14×40` anchor: **`-0.03824`**, $R^2 = 0.9999$) and peaks at **`-0.05417`** ($\omega_v = 0.25$, $R^2 = 0.9988$, **`3.39×` stronger than $\psi = 0.65$**).
   - **Actuator-Lag Phase-Flip Cliff ($\omega_v \le 0.12$):** As valve bandwidth approaches $\omega_{k0} \approx 0.14$, 2nd-order phase lag crosses $-90^\circ$, driving $\alpha$ sharply upward: `-0.01021` ($\omega_v = 0.18$) $\to$ `-0.00146` ($0.15$) $\to$ **`+0.00356`** ($0.12$) $\to$ **`+0.00539`** ($0.10$) $\to$ **`+0.00604`** ($0.08$, **`1.57×` MORE UNSTABLE than bare `+0.00385`!**).
   - **Causal Derivative-Lead Rescue ($K_d = 3.5, \tau_{df} = 0.5$):** Adding causal band-limited phase lead rescues $\omega_v = 0.12$ back across the Hopf boundary (`+0.00356 → -0.00224`), boosts $\omega_v = 0.15$ by `5.6×` (`-0.00146 → -0.00822`), and cuts $\omega_v = 0.10$ growth `8.4×` (`+0.00539 → +0.00064`).

2. **Full 3D (`48×14×40`) Nonlinear Stroke-Saturation Cliff, Multi-Mode Quench & Slow-Heatup Robustness ($A_0 = 14\%, t = 160, \psi = 0.25$):**

| Full 3D Run ($A_0 = 14\%, t = 160$) | Late `p_rms` | `k0_ac` RMS | Global Peak | Peak `|u_act|` | Sat. Duty | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Bare $\psi = 0.25$ (`bulk_k0`) | `10.64%` | `10.54%` | `16.78%` | `0.000` | `0.0%` | Erupts (supercritical chug) |
| Sluggish $\omega_v = 0.08$ (`bulk_k0`) | **`10.94%`** | `10.51%` | **`18.55%`** | `0.062` | `0.0%` | **Phase-flip amplifies above bare!** |
| Active $\omega_v = 0.40, u_{\max} = 0.02$ | `3.17%` | `3.10%` | `14.83%` | `0.029` | **`64.4%`** | Stroke-starved (slow decay) |
| Active $\omega_v = 0.40, u_{\max} = 0.05$ | **`0.20%`** | `0.19%` | `14.83%` | `0.063` | `11.6%` | **Quenched `53×`!** |
| Active $\omega_v = 0.40, u_{\max} = 0.15$ | **`0.10%`** | `0.09%` | `14.83%` | `0.117` | **`0.0%`** | **Quenched `106×` (unsaturated)!** |
| Active `spin_1T` ($u_{\max} = 0.15$) | **`0.06%`** | `0.05%` | `9.21%` | `0.021` | `0.0%` | Simultaneous `1T` quench (`a1T=0.00%`) |
| Active `mode_1R` ($u_{\max} = 0.15$) | **`0.04%`** | `0.01%` | `6.00%` | `0.007` | `0.0%` | Simultaneous `1R` quench (`a1R=0.03%`) |
| Slow heatup $\tau_T = 1.50$: Bare $\to$ Active | `9.88% → 0.10%` | `9.85% → 0.09%` | `15.58% → 14.83%` | `0.117` | `0.0%` | **`99×` quench (robust to $\tau_T$)** |

3. **Grid (`64xs`) & Limiter (`van_albada`) Invariance:**
   - Active stabilization shift $\Delta\alpha_{\text{act}} = \alpha_{\text{act}} - \alpha_{\text{bare}}$: **`-0.04003`** (`48xs van_leer`), **`-0.03883`** (`48xs van_albada`), **`-0.04124`** (`64xs van_leer`) — invariant within `3.0%`.
   - Passive stabilization shift $\Delta\alpha_{\text{pass}} = \alpha_{C_a=20} - \alpha_{C_a=0}$: **`-0.03835`** (`48xs VL`), **`-0.03592`** (`48xs vA`), **`-0.03981`** (`64xs VL`).

---

### Exp 4 — Full 3D 3-Seed $t = 200$ Stochastic Resonance Collapse ($\sigma = 0.0040, \beta_T = 10.0$)

![Full 3D Deep-Throttle Quench & 3-Seed Stochastic Floor Collapse](../results/fig_exp024_3d_nonlinear_stochastic.png)

| 3-Seed Ensemble (`seeds 11, 22, 33`, `48×14×40`, $t = 200$) | DC Head $\psi$ | Total `p_rms_late` | Mean-Removed `k0_ac` | `k0` Share | Mean DC Shift | Actuator / Accum. Peak |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Long Downcomer Bare** ($\tau_u = 18, C_a = 0$) | `0.14` | **`38.78 ± 3.83%`** | `38.20 ± 3.63%` | `97.1%` | `+2.17%` | `—` (peaks `73.7–97.6%`) |
| **Long Downcomer Tuned Passive** ($C_a=20, R_a=0.08, R_{a,\text{nl}}=0.2$) | **`0.14`** | **`7.00 ± 2.88%`** (**`5.54×` cut**) | `6.70 ± 2.80%` | `91.1%` | `-0.30%` | `max|dp_a| = 0.164` |
| **Short Line Bare** (Entry `022` baseline) | `0.25` | **`8.96 ± 6.24%`** | `8.33 ± 5.99%` | `75.5%` | `-1.54%` | `—` (peaks `11.1–27.7%`) |
| **Entry `022` Stiff Pump Reference** (`2.6×` DC head) | `0.65` | `5.55 ± 3.08%` | — | — | — | `2.6×` pump-head penalty |
| **Short Line Active Servo-Valve** ($\omega_v=0.40, K_p=0.75, u_{\max}=0.20$) | **`0.25`** | **`4.39 ± 1.05%`** (**`2.04×` cut**) | **`4.16 ± 1.14%`** | `88.4%` | `+0.23%` | `u_rms = 0.036`, `u_pk = 0.086`, **`sat = 0.0%`** |

The zero-head-penalty active servo-valve **beats Entry `022`'s `2.6×`-pump-head-penalty stiff $\psi = 0.65$ reference (`4.39%` vs. `5.55%`)**, cuts seed-to-seed standard deviation **`5.9×` (`6.24% → 1.05%`)**, and operates with **zero valve saturation (`0.0%` duty, peak head modulation just `8.6%` of $\bar{p}$)**. Meanwhile, at deep-throttle $\psi = 0.14$ (`4.6×` lower DC head than $\psi = 0.65$), the purely passive tuned accumulator slashes stochastic chugging **`5.54×`** (`38.78% → 7.00%`).

---

## 4. Verified Scope, Limitations & Dead Ends Exposed

- **Dead End #26 (Three Hydraulic Control Failure Modes):**
  1. *Short-Line Passive Impedance Ceiling:* Placing a passive accumulator on a short-coupled manifold ($\omega\tau_u \ll 1$, $\tau_u = 1.0, \psi = 0.25$) strictly reduces $|Z_{\text{eff}}|$ below $2\psi$ and fails to stabilize at realistic orifice damping $R_a = 0.25$ (`+0.0016` to `+0.0096`).
  2. *Over-Compliant Accumulator Short-Circuiting:* Excess capacitance ($C_a \ge 40$, $C_a \gtrsim 2 C_{a,\text{res}}$) shunts upstream resistance $\psi_u$ to AC ground and flips a stabilized deep-throttle combustor back to violent `16.45%` chugging.
  3. *Actuator-Lag Phase-Flip & Stroke Starvation:* Under-specifying active servo-valve bandwidth ($\omega_v \le 0.12 \approx \omega_{k0}$) flips active feedback into active chug amplification (`+0.00604` linear, `18.55%` peak nonlinear — worse than bare), while starving stroke authority ($u_{\max} = 0.02$, `64.4%` sat. duty) stalls quench at `3.17%`.
- **Modeling Scope:** Lumped 2-branch incompressible hydraulic inertance + single-volume isothermal gas spring (no distributed feed-pipe waterhammer waves or turbopump cavitation gain $M_b$); faceplate-averaged pressure sensor (ideal zero-noise measurement, band-limited derivative $\tau_{df} = 0.5$); single-component ideal gas + dilute two-phase spray (real-gas supercritical coupling remains separate in Entry `023`).
