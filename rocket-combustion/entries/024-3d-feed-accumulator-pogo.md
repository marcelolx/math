# Entry 024 — Passive & Active Feed-Line Accumulator (Pogo Suppressor) for Thermal-Preheating $k = 0$ Chugging & Stochastic Resonance

- **Date:** 2026-12-06 (Hardened 2026-12-07 per [Peer Review #21](../../reviews/peer-review-21-rocket-024.md))
- **Status:** `✅ Verified (Audited — Peer Review #21)`
- **Verification Script:** [`exp024_3d_feed_accumulator_pogo.py`](../sim/exp024_3d_feed_accumulator_pogo.py) (`SCRIPT_SHA = f2dd696bd1b1`, live `PHYSICS_CACHE_SHA = b614c7090b3d46bc`) · C99 Kernel: [`c_pogo_3d_kernel.c`](../sim/c_pogo_3d_kernel.c) (`KERNEL_SHA = edead1a2f3c3`) · Wrapper: [`c_pogo_3d_wrapper.py`](../sim/c_pogo_3d_wrapper.py)
- **Metrics & Figures:** [`exp024_metrics.json`](../results/exp024_metrics.json) (bit-exact cached rerun SHA-256 `ae5fc15ccd8383c574140c4abb0acd17c5e578b4aca4d8666704c67409b9fe13`), [`fig_exp024_passive_accumulator.png`](../results/fig_exp024_passive_accumulator.png), [`fig_exp024_active_servo_valve.png`](../results/fig_exp024_active_servo_valve.png), [`fig_exp024_3d_nonlinear_stochastic.png`](../results/fig_exp024_3d_nonlinear_stochastic.png)
- **Depends on:** Entry [`022`](022-3d-nonisothermal-spray-preheating.md) (11-equation non-isothermal 3D Euler–Euler spray smooth-bell combustor, Peer Review #19)

---

## 1. Objective & Shrunk Target

Entry [`022`](022-3d-nonisothermal-spray-preheating.md) (Peer Review #19) proved that non-isothermal droplet thermal inertia ($T_{\text{boil}} = 0.38, \tau_T = 0.55$) quenches high-frequency `1T` instabilities by `50×`, **but** doubled chamber liquid inventory ($Z_{\text{ch}} \approx 0.287$) opens a low-frequency ($\omega \approx 0.135\text{--}0.138$) **supercritical $k = 0$ chugging instability** at nominal injector pressure drop $\psi = 0.25$ and leaves a low-frequency stochastic $k = 0$ floor even after paying a `2.6×` DC pump-head penalty to stiffen the injector to $\psi = 0.65$.

**Target:** Couple a conserved, physically causal **6-state hydraulic feed-line accumulator (pogo suppressor) & 2nd-order electro-hydraulic servo-valve network** into Entry `022`'s 11-equation 3D smooth-bell combustor (`c_pogo_3d_kernel.c`), and establish—analytically, on dense axisymmetric 5%-cavity maps (`140` runs, model-order-selected 3-pair Matrix-Pencil), and in full 3D (`48` runs at `48×14×40`, 5 adiabatic no-slip baffles + retuned 5.0% discrete Helmholtz cavities)—verified design laws for stabilizing thermal-preheating $k = 0$ chugging at **zero extra DC pump-head penalty**:
1. **Passive Gas-Spring Accumulator (Pogo Suppressor):** Quantify the deep-throttle long-downcomer **anti-resonance capacitance window** ($C_a \approx C_{a,\text{res}}$), the **broad orifice-resistance damping plateau ($R_a = 0.08\text{--}0.10$)** driven by two-branch frequency approach, the **over-compliant short-circuiting cliff**, and the **capacitive phase-shift stabilization criterion ($\arg Z_{\text{eff}}(i\omega_{k0}) < 0$)** on short-coupled manifolds ($\tau_u = 1.0, \psi = 0.25$, replacing our retracted magnitude-ceiling hypothesis per Peer Review #21 `C1`).
2. **Active 2nd-Order Electro-Hydraulic Servo-Valve:** Quantify zero-head-penalty stabilization of the $\psi = 0.25, \tau_{\text{inj}} = 1.0$ combustor (reconciled directly against Entry `022`'s `TAU_INJ_DEF = 0.35`), the **Actuator-Lag Phase-Flip Cliff** ($\omega_v \le 0.12$), the **causal derivative-lead rescue vs. fast-valve spillover trade-off**, **command saturation vs. mechanical hard-stop** decay dynamics over $t = 240\text{--}320$, matched bare vs. active transverse shock controls (`1T`, `1R`), and **common-random-number (CRN) matched stochastic ensembles** against a matched $\psi = 0.65$ stationary reference.

---

## 2. Governing Equations & Exact Analytical Anchors

The chamber physics is Entry `022`'s audited 11-equation 3D cylindrical stretched-grid compressible Navier–Stokes + non-isothermal dilute Euler–Euler spray solver ($\gamma = 1.25$, $\mathrm{Re} = 2000$, $\mathrm{Pr} = \mathrm{Sc} = 0.72$, **$M_c = 0.12$**, $\bar{p} = 0.80$, $\kappa_c = 1.5$, $\tau_d = 0.55$, $\tau_T = 0.55$ [plus $1.50$ check], $T_{\text{boil}} = 0.38$, $\Delta T_{\text{boil}} = 0.05$, $\beta_u = 15.0$, 5 adiabatic no-slip partial-span baffles + `CAV_5PCT_RET`: 5 outer cavities $\omega_H = 1.45, \beta = 3.5\%$ + 1 hub cavity $\omega_H = 3.50, \beta = 1.5\%$).

At the injector faceplate ($x = 0$), let $\delta p_{\text{face}}(t) \equiv (p_{\text{face}} - \bar{p}_{\text{face}})/\bar{p}$ be the area-weighted faceplate pressure perturbation (orthogonal to all azimuthal $m \ge 1$ modes) and define the quadratic/linear hydraulic orifice resistance
$$R(m) = \begin{cases}\frac{1}{2}\left(\frac{m|m|}{M_c} - M_c\right) & (f_{\text{nl}} = 1), \\ m - M_c & (f_{\text{nl}} = 0).\end{cases}$$
We couple the 6-state feed vector $\mathbf{y}_f = (\dot{m}_u, \dot{m}_{\text{inj}}, \delta p_a, u_{\text{act}}, v_{\text{act}}, p_{\text{filt}})$ (exact steady state $\mathbf{y}_{f,\text{eq}} = (M_c, M_c, 0, 0, 0, 0)$, **zero DC pump-head offset**):

1. **Mode 0 (Entry `022` Exact Single-Lump Feed):** $\tau_{\text{inj}}\dot{m}_{\text{inj}}' = -R(\dot{m}_{\text{inj}}) - \frac{M_c}{2\psi}\delta p_{\text{face}}$ (check valve $\dot{m}_{\text{inj}} \ge 0$). Note that Entry `022` used $\tau_{\text{inj}} = 0.35$ (`TAU_INJ_DEF`), whereas Entry `024`'s baseline short line uses $\tau_{\text{inj}} = 1.0$ (a `2.86×` larger manifold inertance; both are reconciled directly below).
2. **Mode 1 (Two-Branch Feed Line + Passive Gas-Spring Accumulator, $\psi_u + \psi_d = \psi$):**
   $$q_a = \frac{\dot{m}_u - \dot{m}_{\text{inj}}}{M_c}, \qquad \frac{d(\delta p_a)}{dt} = \frac{q_a}{C_a}, \qquad \delta p_m = \delta p_a + R_a q_a + R_{a,\text{nl}}|q_a|q_a,$$
   $$\tau_u \frac{d\dot{m}_u}{dt} = -R(\dot{m}_u) - \frac{M_c}{2\psi_u}\delta p_m, \qquad \tau_d \frac{d\dot{m}_{\text{inj}}}{dt} = -R(\dot{m}_{\text{inj}}) + \frac{M_c}{2\psi_d}(\delta p_m - \delta p_{\text{face}}).$$
   - **Exact rigid-tee limit ($C_a \to 0^+$):** Eliminating $\delta p_m$ under $q_a \equiv 0$ recovers single-lump feed identically (for both linear and quadratic orifices) with $\psi_{\text{tot}} = \psi_u + \psi_d$ and $\tau_{\text{eff}} = (\psi_u\tau_u + \psi_d\tau_d)/(\psi_u + \psi_d)$.
   - **Exact Passive Lyapunov Energy Law (linearized, $\delta p_{\text{face}} = 0$):**
     $$E_{\text{feed}} = \frac{1}{2}\left[\frac{2\psi_u\tau_u}{M_c^2}(m_u')^2 + \frac{2\psi_d\tau_d}{M_c^2}(m_{\text{inj}}')^2 + C_a(\delta p_a)^2\right] \implies \frac{dE_{\text{feed}}}{dt} = -\frac{2\psi_u}{M_c^2}(m_u')^2 - \frac{2\psi_d}{M_c^2}(m_{\text{inj}}')^2 - R_a q_a^2 \le 0.$$
   - **Exact Complex Feed Impedance & Phase/Anti-Resonance Criteria:**
     $$Z_{\text{eff}}(s) = Y_{\text{pass}}(s)^{-1} = Z_d(s) + \left(Z_u(s)^{-1} + Z_a(s)^{-1}\right)^{-1}, \qquad Z_{u,d} = 2\psi_{u,d}(1 + s\tau_{u,d}), \quad Z_a = R_a + \frac{1}{s C_a}.$$
     - In an **inductive long downcomer ($\omega\tau_u > 1$)**, parallel LC anti-resonance near $C_{a,\text{res}} = 1/(2\psi_u\tau_u\omega^2)$ ($19.8$ for $\psi_u = 0.09, \tau_u = 18.0, \omega = 0.125$) boosts effective AC stiffness $\psi_{\text{eq}} \equiv |Z_{\text{eff}}|/2$ far above $\psi$ while shifting phase cleanly into the stabilizing quadrant.
     - On a **short line ($\omega\tau_u \ll 1$, $\tau_u = 1.0, \psi = 0.25$)**, $|Z_{\text{eff}}|$ can slightly exceed $|Z_{\text{rigid}}|$ (`+0.84%` at $\psi_u=0.24, C_a=2, R_a=0$), **but stability is governed by capacitive phase lead ($\arg Z_{\text{eff}}(i\omega_{k0}) < 0$)**, not $|Z_{\text{eff}}|$: configurations with the largest $|Z_{\text{eff}}|$ remain unstable, while configurations with `15–30%` lower $|Z_{\text{eff}}|$ and $\arg Z_{\text{eff}} \in [-15^\circ, -39^\circ]$ stabilize the combustor when $\psi_u/\psi \approx 0.9$ and $R_a \le 0.10$.
3. **Mode 2 (Active Causal 2nd-Order Electro-Hydraulic Servo-Valve on Single-Lump Feed, zero DC offset):**
   $$\frac{dp_{\text{filt}}}{dt} = \frac{\delta p_{\text{face}} - p_{\text{filt}}}{\tau_{df}}, \qquad u_{\text{cmd}} = \operatorname{clip}\!\left(K_p\,\delta p_{\text{face}} + K_d\frac{\delta p_{\text{face}} - p_{\text{filt}}}{\tau_{df}},\; -u_{\max},\; +u_{\max}\right),$$
   $$\frac{du_{\text{act}}}{dt} = v_{\text{act}}, \qquad \frac{dv_{\text{act}}}{dt} = \omega_v^2(u_{\text{cmd}} - u_{\text{act}}) - 2\zeta_v\omega_v v_{\text{act}}, \qquad \tau_{\text{inj}}\frac{d\dot{m}_{\text{inj}}}{dt} = -R(\dot{m}_{\text{inj}}) + \frac{M_c}{2\psi}(u_{\text{eff}} - \delta p_{\text{face}}).$$
   Under **command saturation** (`f_hard_stop = 0`), $u_{\text{eff}} = u_{\text{act}}$ (which can overshoot $\pm u_{\max}$ by `+26–45%` for underdamped $\zeta_v = 0.4$); under a **mechanical hard stop** (`f_hard_stop = 1`), $u_{\text{eff}} = \operatorname{clip}(u_{\text{act}}, -u_{\max}, +u_{\max})$. Dedicated `f_tau_act` handles optional 1st-order actuator lag when $\omega_v = 0$.
4. **Mode 3 (Hybrid):** Simultaneous two-branch passive accumulator + downstream active servo-valve.

---

## 3. Hardened Verification & Experiment Results (`5` Bases + `188` Simulations: `48` Full 3D + `140` Axi)

### Exp 1 — Kernel, Equation-Level Jacobian, Passivity, Stiffness-Guard & Convergence Audit

| Benchmark | Measured Metric | Verdict |
| :--- | :--- | :---: |
| **Mode 0 vs. Entry `022` `NonIsoCKernel` parity** (`12×8×16` bell + baffles + 5+1 cavities) | `max|ΔQ_rhs| = 0.00e+00`, `Δcav = 0.00e+00`, `Δdm = 0.00e+00`, `Δflux = 0.00e+00` | PASS (bit-exact) |
| **Rigid-tee $C_a = 0$ parity** ($\psi_u=0.15, \psi_d=0.10, \tau_{u,d}=1.0$ vs. Mode 0) | `max|ΔQ_rhs| = 0.00e+00`, `max|Δdm| = 0.00e+00` | PASS (bit-exact) |
| **12-config transcription + PDE coupling parity** (Modes 0–3, `hard_stop ∈ {0,1}`, dedicated `tau_act`, `m_inj=-0.05` check-valve, nonlinear $R_{a,\text{nl}}$, lead, baffles, cavities, noise) | `max_feed_err = 5.55e-16`, `max_pde_err = 0.00e+00` | PASS |
| **Equation-level FD-Jacobian transfer-function parity** (7 frequencies $\omega \in [0.03, 3.0]$, all 4 modes, linear & quadratic orifices) | `max rel err = 9.44e-7` | PASS |
| **50-state linear Lyapunov + 2000-state nonlinear passivity** (`dE/dt <= 0` with check valve & $R_{a,\text{nl}}=0.2$) | `lyap rel err = 5.68e-15`; **`0 / 2000`** passivity violations | PASS |
| **576-config nonlinear RK2 stiffness-guard audit** (incl. $2 R_{a,\text{nl}}|q_a|$ & $|m|/M_c$ slopes, fixing Review #21 `M7`) | **`0 / 576`** RK2-unstable states (`max_amp = 0.999984 < 1.0`) | PASS |
| **Coupled 3D PDE + 6-ODE RK2 temporal order** ($\Delta t = 2\times 10^{-3} \to 5\times 10^{-4}$) | Passive M1: $p_Q = 2.043, p_f = 2.043$; Active M2: $p_Q = 2.042, p_f = 2.074$ | PASS ($O(\Delta t^2)$) |
| **Continuous $C_a \to 0^+$ rigid-tee convergence** ($C_a = 10^{-1} \to 10^{-4}$) | Order `1.00005` | PASS ($O(C_a)$) |
| **Coupled-path Brownian $\Delta t$-invariance** (full 3D `48×14×40`, $t = 4.0$, $\Delta t = 2.5\text{ vs }5.0\times 10^{-4}$) | Active `rel_L2 = 6.88e-5`; Passive `rel_L2 = 6.96e-5` | PASS |
| **Live `inspect.getsource` raw-trace caching & bit-exact rerun** | `PHYSICS_CACHE_SHA = b614c7090b3d46bc`, identical JSON SHA-256 `ae5fc15c...` (`3.4 s`) | PASS |

All 5 matched axisymmetric bases converged globally to `rhs_max = 7.73e-11`–`1.38e-10` (`axi_drift_max_dp = 1.98e-10`). Every linear growth rate below is extracted with a **model-order-selected 3-pair (order-6) Matrix-Pencil** (`R² = 0.9990–1.0000`) on `t = 240` axisymmetric maps and like-for-like full 3D anchors.

**Entry `022` Reconciliation (`M6`):** Running Entry `022`'s exact manifold inertance (`TAU_INJ_DEF = 0.35`, $\psi = 0.25$) in full 3D (`e2_3d_lin_e022_tau035`) gives **`α = +0.00075, ω = 0.1378` ($R^2 = 0.999999$)**, reproducing Entry `022`'s audited `+0.00075` (`ω = 0.1378`) to 4 significant digits (axisymmetric 5%-cavity proxy: `+0.00219`, uniform baffle drag offset `-0.00144`). Entry `024`'s baseline short line uses `tau_inj = 1.0` (`2.86×` larger manifold inertance), raising bare growth to `+0.00247` in full 3D (`+0.00384` axisymmetric). Across all 7 full 3D linear anchors, 5 no-slip baffles add a consistent viscous damping offset $\Delta\alpha_{\text{baffle}} \in [-0.0023, -0.0008]$ relative to the axisymmetric 5%-cavity proxy.

---

### Exp 2 — Passive Accumulator Anti-Resonance Window, $R_a$ Plateau & Short-Line Capacitive Phase Stabilization

![Passive Accumulator Anti-Resonance, R_a Plateau & Short-Line Phase Stabilization](../results/fig_exp024_passive_accumulator.png)

1. **Deep-Throttle Long-Downcomer Anti-Resonance Window ($\psi = 0.14 = 0.09 + 0.05$, $\tau_u = 18.0, \tau_d = 1.0$, $4.6\times$ lower DC head than $\psi = 0.65$):**
   - Bare ($C_a = 0$): strongly unstable at **$\alpha = +0.01827$** (full 3D **`+0.01751`**, $R^2 = 0.99999$).
   - Sweeping $C_a$ at $R_a = 0.15$ carves a crisp U-shaped stability window centered on analytical $C_{a,\text{res}} = 19.8$: `+0.01008` ($C_a=6$) $\to$ `+0.00084` ($12$) $\to$ **`-0.00585`** ($16$) $\to$ **`-0.01182`** ($20$) $\to$ `-0.00915` ($24$) $\to$ `-0.00295` ($30$).
   - **Over-Compliant Short-Circuiting Cliff:** Above $C_a \approx 35$, upstream $\psi_u$ is shunted to AC ground and the combustor flips back to strong instability (`+0.00420` at $C_a = 40$; **`+0.01099`** axi / **`+0.00954`** full 3D at $C_a = 60$).

2. **Broad Orifice-Resistance Damping Plateau at $R_a = 0.08\text{--}0.10$ ($C_a = 20, \psi = 0.14$, 3-Pair Matrix-Pencil, `C2`):**

| Orifice $R_a$ | 3-Pair MP Least-Damped $\alpha$ (`t = 240`) | Dominant $\omega$ | 2nd Pole ($\alpha_2, \omega_2$) | $R^2$ | Full 3D `48×14×40` (3-Pair MP) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | `-0.01552` | `0.1092` | `(-0.0494, 0.187)` | `0.99971` | **`-0.01527`** (`ω = 0.1083`) |
| `0.02` | `-0.01705` | `0.1109` | `(-0.0483, 0.178)` | `0.99980` | — |
| `0.05` | `-0.01956` | `0.1143` | `(-0.0470, 0.165)` | `0.99989` | — |
| **`0.08`** | **`-0.02208`** | `0.1198` | `(-0.0463, 0.151)` | `0.99994` | **`-0.02304`** (`ω = 0.1176`, $R^2 = 0.99992$) |
| **`0.10`** | **`-0.02224`** | `0.1260` | `(-0.0476, 0.140)` | `0.99996` | — |
| `0.15` | `-0.01182` | `0.1336` | `(-0.0624, 0.119)` | `0.99999` | — |
| `0.30` | `+0.00207` | `0.1325` | — | `1.00000` | — |
| `0.80` | `+0.01254` | `0.1260` | — | `0.99999` | — |

The true 3-pair Matrix-Pencil optimum is a **broad plateau at $R_a = 0.08\text{--}0.10$ (`-0.0221` to `-0.0222`, `1.39×` stronger than $\psi = 0.65$'s `-0.0160` at `4.6×` lower DC pump head)** where the two branch frequencies approach (`0.109/0.187 → 0.126/0.140`) without coalescing (retiring our earlier single-cosine `R_a = 0.05` / EP-analogue wording).

3. **Short-Line Capacitive Phase Stabilization ($\tau_u = \tau_d = 1.0, \psi = 0.25$ — Retracts Magnitude Ceiling, `C1`):**
   - At the balanced split `0.15/0.10` with $R_a = 0.25$, all $C_a$ stay unstable (`+0.00384 → +0.00159 → +0.00962`), whereas low-loss $R_a = 0.00$ stabilizes modestly (`-0.00149` at $C_a = 20, \arg Z = -15.9^\circ$, even though $\psi_{\text{eq}} = 0.2116 < 0.25$).
   - Shifting DC drop upstream to **`psi_u/psi_d = 0.22/0.03`** amplifies capacitive phase lead ($\arg Z \in [-15^\circ, -39^\circ]$) and **genuinely stabilizes the short line at zero extra DC pump head**:
     - $R_a = 0.00$: **`-0.00771`** at $C_a = 12$ (`psi_eq = 0.2174`, `arg Z = -25.6°`, $\Delta\alpha = -0.0116$, `58%` of $\psi = 0.65$'s swing!) and `-0.00754` at $C_a = 20$.
     - $R_a = 0.05$: **`-0.00570`** at $C_a = 12$ axi; **confirmed directly in full 3D `48×14×40` (`e2_3d_lin_short_022_Ca12_R05`): `-0.00755`, $R^2 = 0.99999$!**
     - $R_a = 0.10$: **`-0.00380`** at $C_a = 12$; $R_a = 0.25$: only `-0.00107` at $C_a = 8$ before reverting unstable (`+0.00571` at $C_a = 20$).
   - Thus passive short-line stabilization works via capacitive phase shift when $\psi_u/\psi \approx 0.9$ and $R_a \le 0.10$, though it remains **`~5×` weaker** than the active servo-valve (`-0.03859` full 3D).

4. **Full 3D Deep-Throttle Nonlinear Shocks ($A_0 = 14\%, \psi = 0.14$):**
   - Bare ($C_a = 0, t = 160$): erupts violently to `41.03%` late RMS (`m_max = 195.7% M_c`, check valve closes `5.8%` of time, `p_max = 1.47` — **check-valve-clipped relaxation oscillation outside lumped incompressible validity**, `M8`).
   - Tuned Passive ($C_a = 20, R_a = 0.08, R_{a,\text{nl}} = 0.20$, extended to **$t = 240$**): **monotone decay** across 40-unit bins `[7.90, 4.96, 2.23, 1.10, 0.32, 0.15%]` (`0.25%` `[160, 240]` RMS; axi `t = 320` reaches `0.028%`, `cv = 0.0%`, `m_max = 112.4%`, `M5`).
   - Over-Compliant ($C_a = 60, t = 160$): erupts to `16.45%` (`m_max = 165.4%`, `cv = 4.1%`).

---

### Exp 3 — Active 2nd-Order Servo-Valve ($\psi = 0.25, \tau_{\text{inj}} = 1.0$, Zero DC Head Penalty)

![Active Servo-Valve Phase-Flip, Lead Trade-Off, Hard-Stop & Grid Invariance](../results/fig_exp024_active_servo_valve.png)

1. **3-Pair MP Bandwidth Sweep, Phase-Flip Cliff & Causal Lead Rescue vs. Fast-Valve Spillover (`M3`):**
   - P-only ($K_p = 0.75, K_d = 0, \zeta_v = 0.4$): `-0.02509` ($\omega_v=2.0$) $\to$ `-0.02846` ($0.80$) $\to$ **`-0.03632`** ($0.40$, full 3D **`-0.03859`**, $R^2 = 0.99994$) $\to$ peak **`-0.05260`** ($0.25$) $\to$ `-0.01171` ($0.18$) $\to$ `-0.00296` ($0.15$) $\to$ **Phase-Flip Cliff** **`+0.00258`** ($0.12$) $\to$ **`+0.00464`** ($0.10$) $\to$ **`+0.00554`** ($0.08$, `1.44×` worse than bare `+0.00384`).
   - **Causal Derivative-Lead Trade-Off ($K_d = 3.5, \tau_{df} = 0.5$, 3-pair MP `R² ≥ 0.99992`):**
     - *Rescues sluggish valves cleanly* (creating a well-damped 2nd low-frequency branch at $\omega_2 \approx 0.054\text{--}0.084, \alpha_2 \approx -0.031\text{--}-0.033$): **stabilizes $\omega_v = 0.10$ (`+0.00464 → -0.00108`)**, flips $\omega_v = 0.12$ (`+0.00258 → -0.00516`), and boosts $\omega_v = 0.15$ (`-0.00296 → -0.01383`) & $\omega_v = 0.18$ (`-0.01171 → -0.02470`).
     - *Degrades adequate fast valves:* slashes $\omega_v = 0.40$ damping **`2.62×` (`-0.03632 → -0.01388`)**, slashes $\omega_v = 2.00$ **`4.90×` (`-0.02509 → -0.00512`)**, and raises the 8-seed stochastic floor (`6.64% → 7.83%`, `2.2%` command saturation). Causal lead is strictly a fix for sluggish valves.

2. **Full 3D Nonlinear Command Saturation vs. Mechanical Hard Stop, Slow Decay & Matched Bare `1T`/`1R` Controls (`M4`, `M5`, `M10`):**

| Full 3D Run ($A_0 = 14\%$, horizon) | 40-Unit `p_rms` Bins (%) | Late `p_rms` | `a1T` / `a1R` | Peak `|u_act|` (Sat %) | `m_max` / `cv` | Physical Conclusion |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Bare $\psi = 0.25$ `bulk_k0` ($t=160$) | `8.57, 8.95, 9.27, 10.95` | `10.64%` | `0.00 / 0.02%` | `—` | `125.3% / 0%` | Still growing (axi `t=320`: `22.5%`) |
| Sluggish $\omega_v = 0.08$ `bulk_k0` ($t=160$) | `7.32, 8.42, 9.66, 11.28` | `10.94%` | `0.00 / 0.02%` | `0.062` (`0%`) | `135.0% / 0%` | Phase-flip grows faster (`p_end=18.55%`) |
| Cmd clip $u_{\max}=0.02$ ($t=240$) | `8.14, 5.60, 3.89, 2.60, 0.61, 0.18` | `0.45%` | `0.00 / 0.00%` | `0.029` (`42.9%`) | `113.5% / 0%` | **Slow monotone decay** (axi `t=320`: `0.011%`) |
| **Hard stop** $u_{\max}=0.02$ ($t=160$) | `8.16, 5.87, 4.24, 3.30` | `3.74%` | `0.00 / 0.00%` | `0.029*` (`74.4%`) | `114.0% / 0%` | Slows decay slightly vs. clip (axi `t=320`: `0.020%`) |
| **Hard stop** $u_{\max}=0.05$ ($t=160$) | `7.66, 2.22, 0.67, 0.12` | **`0.24%`** | `0.00 / 0.00%` | `0.063*` (`14.5%`) | `105.2% / 0%` | **Clean rapid quench under hard stop** |
| Unsaturated $u_{\max}=0.15$ ($t=160$) | `7.12, 0.98, 0.29, 0.06` | **`0.10%`** | `0.00 / 0.00%` | `0.117` (`0.0%`) | `102.2% / 0%` | Rapid quench (`t=160` ratio `106×` vs growing bare) |
| Bare vs. Active `spin_1T` ($t=160$) | Bare `3.09..3.09` / Act `2.87..0.04` | `3.02% → 0.06%` | **`0.00%` both** | `0.021` (`0%`) | `108% → 102%` | **Baffles+cavities kill `1T`; valve kills seeded `k=0`** |
| Bare vs. Active `mode_1R` ($t=160$) | Bare `1.27..0.93` / Act `1.21..0.03` | `0.92% → 0.04%` | **`0.00%` both** | `0.007` (`0%`) | `103% → 101%` | **Baffles+cavities kill `1R`; valve kills seeded `k=0`** |
| Slow $\tau_T = 1.50$: Bare vs. Active | Bare `8.47..10.04` / Act `7.06..0.06` | `9.88% → 0.10%` | `0.00 / 0.00%` | `0.117` (`0%`) | `124% → 103%` | Robust to slower droplet heat-up |

*Under `f_hard_stop = 1`, the physical valve output $u_{\text{eff}}$ is strictly clamped to $\pm u_{\max}$ while internal state $u_{\text{act}}$ peaks at `0.029` / `0.063`.*
Grid (`64xs`) & limiter (`van_albada`) invariance of the active shift $\Delta\alpha_{\text{act}}$: `-0.04016` (`48xs VL`), `-0.03896` (`48xs vA`), `-0.04137` (`64xs VL`) — invariant within `3.0%` (`Δα_pass`: `-0.04035`, `-0.03792`, `-0.04182`). Note: in Fig. 2C the leftmost bar (`E022 tau=0.35`, `+0.0008`) is the full 3D reconciliation anchor alongside the 6 axisymmetric invariance bars.

---

### Exp 4 — Matched Stationary vs. Non-Stationary Stochastic Ensembles ($\sigma = 0.0040, \beta_T = 10.0$, Block-Size-Independent RNG)

![Full 3D Deep-Throttle Quench, 40-Unit Growth Bins & Matched Stationary Ensembles](../results/fig_exp024_3d_nonlinear_stochastic.png)

| Full 3D 4-Seed Ensemble (`seeds 11, 22, 33, 44`, $t = 200$) | $\psi$ | `[120,200]` `p_rms` (`ddof=1`) | 40-Unit Mean Bins (%) (`g52`) | `k0` Share (MoR / RoM) | `m_max` / `cv` / `p_max` | Regime |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| **Long Bare** ($\tau_u = 18, C_a = 0$) | `0.14` | `39.29 ± 4.36%` | `4.67, 11.68, 17.45, 34.32, 43.62` (`3.82×`) | `94.8 / 94.9%` | `197.9% / 4.1% / 2.12` | **Non-stationary growing** (check-valve closes!) |
| **Short Bare** ($\tau_{\text{inj}} = 1.0$) | `0.25` | `12.79 ± 5.06%` | `4.22, 9.02, 11.51, 10.54, 14.41` (`1.63×`) | `94.0 / 94.0%` | `144.7% / 0.5% / 1.27` | **Non-stationary growing** (slow $\alpha=+0.0025$) |
| **Matched Stiff Pump** (Stationary Ref.) | `0.65` | **`6.78 ± 2.52%`** | `4.01, 6.07, 4.33, 5.93, 7.19` (`1.40×`) | `94.3 / 95.1%` | `110.2% / 0.0% / 1.06` | Stationary (`2.6×` DC pump-head penalty) |
| **Long Tuned Passive** ($C_a=20, R_a=0.08$) | **`0.14`** | **`6.34 ± 3.04%`** | `3.95, 7.41, 7.11, 5.27, 6.79` (`1.02×`) | `91.5 / 94.5%` | `125.8% / 0.0% / 1.08` | **Stationary (`4.6×` lower DC head than `0.65`)** |
| **Short Active Valve** ($\omega_v=0.40, K_p=0.75$) | **`0.25`** | **`5.31 ± 1.68%`** | `3.75, 5.15, 3.48, 4.82, 5.51` (`1.26×`) | `92.6 / 94.2%` | `107.6% / 0.0% / 1.02` | **Stationary (zero DC head, `0.0%` sat.)** |

- **CRN Paired Statistical Comparison vs. Matched Stationary $\psi = 0.65$ (`M1`, `#5`, `#7`):**
  - **Full 3D 4-Seed:** Active `5.31 ± 1.68%` (`[3.67, 4.29, 7.41, 5.89%]`) vs. matched $\psi = 0.65$ `6.78 ± 2.52%` (`[4.48, 5.30, 10.15, 7.18%]`): lower on **`4/4` seeds** (`Δ = -0.81, -1.01, -2.74, -1.29%`), **`1.28×` lower (`~22%` reduction), paired CRN $t$-test $p = 0.0444$** (unpaired Welch $p = 0.376$; active vs. growing bare Welch $p = 0.054$).
  - **Axisymmetric 8-Seed (`11..88`):** Active `6.64 ± 1.95%` vs. matched $\psi = 0.65$ `7.71 ± 2.35%`: lower on **`7/8` seeds**, **`1.16×` lower, paired CRN $p = 0.0146$, Wilcoxon $p = 0.0234$** (unpaired Welch $p = 0.340$).
- **Forcing-Limited Floor Ceiling (`M9`):** In the 8-seed ensemble, pushing to stronger linear damping ($\omega_v = 0.25$, `6.60 ± 1.58%`, paired $p = 0.878$) produces no further floor reduction, higher proportional gain ($K_p = 0.90$, `6.23 ± 1.83%`, paired $p = 0.036$, `0.3%` sat) trims only `~6%`, and derivative lead ($K_d = 3.5$) degrades the floor to `7.83 ± 3.33%` (`2.2%` sat). Once the $k = 0$ mode is strongly damped, the remaining `~5–6%` amplitude is broadband forcing-limited, not damping-limited.

---

## 4. Verified Scope, Limitations & Documented Dead Ends

- **Dead End #26 (Hydraulic Control Traps & Non-Stationary Baseline Pitfalls, Hardened per Peer Review #21):**
  1. *Short-Line Impedance-Magnitude Myth (Retracted `C1`):* Passive short-line stability is governed by capacitive phase lead ($\arg Z_{\text{eff}} < 0$), not $|Z_{\text{eff}}|$; high upstream drop share ($\psi_u/\psi \approx 0.9$) and low port loss ($R_a \le 0.10$) yield real stabilization (`-0.0077` axi / `-0.0076` 3D), whereas balanced `0.15/0.10` with $R_a = 0.25$ fails.
  2. *Over-Compliant Short-Circuiting & Choked Orifices:* Excess capacitance ($C_a \ge 40$) shunts $\psi_u$ back to `16.45%` chugging, while over-damping ($R_a \ge 0.30$) chokes the standpipe (`+0.0021` to `+0.0125`).
  3. *Servo-Valve Phase-Flip Cliff & Fast-Valve Lead Spillover:* Sluggish $\omega_v \le 0.12$ crosses $-90^\circ$ into active amplification (`+0.00554`, `1.44×` bare), whereas applying derivative lead ($K_d = 3.5$) to adequate fast valves cuts $\omega_v = 0.40/2.00$ damping `2.6–4.9×` and worsens stochastic response.
  4. *Non-Stationary Bare Baselines & Check-Valve Validity Limit (`C3`, `M8`):* Uncontrolled bare runs at $\psi = 0.14$ and $\psi = 0.25$ are linearly unstable growing transients (at $\psi = 0.14$, closing the check valve `4.1–5.8%` of time with `m_inj` reaching `198% M_c` and `p_max = 2.12`, outside lumped incompressible feed validity), making raw bare-to-controlled ratios horizon-dependent; stationary comparisons must benchmark against a matched stabilized reference ($\psi = 0.65$).
  5. *Single-Cosine Multi-Pole Bias (`C2`, `M3`):* Fitting two-branch passive ($R_a \le 0.10$) or lead-compensated ($K_d = 3.5$) responses with a single damped cosine biases rates and locks onto the wrong pole; model-order-selected 3-pair Matrix-Pencil is mandatory.
- **Modeling Scope:** Lumped 2-branch incompressible hydraulic inertance + isothermal gas spring (no distributed waterhammer waves or turbopump cavitation compliance); ideal faceplate-averaged pressure sensor; single-component ideal gas + dilute two-phase non-isothermal spray.
