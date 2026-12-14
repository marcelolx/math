# 027 — Distributed 1D Compressible Waterhammer Feed-Pipe, Brennen Turbopump Cavitation ($C_b, M_b$) & Spatial Accumulator Placement for Multi-Harmonic 3D Pogo

- **Date:** 2026-12-14
- **Status:** `verified (pending audit)`
- **Verification Script:** [`../sim/exp027_3d_waterhammer_cavitation_pogo.py`](../sim/exp027_3d_waterhammer_cavitation_pogo.py)
- **Kernel & Wrapper:** [`../sim/c_waterhammer_3d_kernel.c`](../sim/c_waterhammer_3d_kernel.c) (`KERNEL_SHA = 64c06639c238`), [`../sim/c_waterhammer_3d_wrapper.py`](../sim/c_waterhammer_3d_wrapper.py) (`PHYSICS_CACHE_SHA = cb028b02c0c08025`)
- **Metrics JSON:** [`../results/exp027_metrics.json`](../results/exp027_metrics.json) (deterministic cached-rerun SHA-256: `e72d67b4fddc784e1c7c045d0538a003bfa94578ee75c39ea19ce4747b44fa18`)

---

## 1. Target & Explicit Scope

Entry [`024`](024-3d-feed-accumulator-pogo.md) solved thermal-preheating $k = 0$ chugging using a lumped incompressible-liquid feed line with a single tee-junction accumulator, explicitly deferring two core liquid-rocket pogo mechanisms:
1. **Distributed 1D compressible liquid waterhammer waves** (wave travel time $T_w = L_{\text{phys}}/a_{\text{liq}} > 0$), which introduce infinite organ-pipe resonances along long cryogenic downcomers and make the **spatial location** $\xi_a = x_a / L_p \in [0, 1]$ of an accumulator critical; and
2. **Cavitating turbopump dynamics** (Brennen 1978), where inducer cavitation introduces both passive **cavitation compliance $C_b$** and a **non-passive mass-flow gain factor $M_b$** capable of injecting net acoustic energy ($\operatorname{Re} Y_{\text{suc}}(i\omega) < 0$) even against a stiff, strictly chug-stable injector.

Here we extend Entry `024`'s 11-equation non-isothermal 3D cylindrical Euler–Euler spray C99 kernel (`feed_mode = 0..3` preserved bit-identically) with **`feed_mode = 4`**: a conserved staggered-grid $N$-cell 1D compressible waterhammer pipe coupled to an upstream Brennen (1978) cavitating turbopump, up to two movable RLC gas-spring accumulators (`loc = -1` pump suction or `0..N-1` discharge pipe cell), a nonlinear Darcy–Weisbach / check-valve injector, and optional active servo-valve.

### Explicit Modeling Scope & Reductions
- **1D linear-acoustic-wave liquid pipe with nonlinear quadratic Darcy–Weisbach friction:** Constant wave speed $a_{\text{liq}}$ (no pipe-wall fluid–structure interaction or column separation / vapor-pocket collapse inside the discharge duct; check valve prevents injector backflow $1 + q_N \ge 0$).
- **Lumped Brennen (1978) turbopump cavitation model:** Linearized inducer cavitation compliance $C_b$ and mass-flow gain factor $M_b$ coupled to quadratic suction/pump friction and dynamic pressure gain $(1 + m_p)$ (no 2D/3D rotating-cavitation stall or structural vehicle-body pogo mode).
- **3D spray chamber:** Inherits Entry `022`/`024`'s 11-equation dilute two-phase non-isothermal spray (`M_c = 0.12`, $\mathrm{Re} = 2000$, adiabatic no-slip outer wall + 5 no-slip partial-span baffles + `5.0%` retuned cavities). Linear 3D anchors run on `48×14×40`; long-horizon 3D nonlinear shocks (`t = 180`) and 4-seed fixed-`dt` CRN stochastic ensembles (`t = 150`) run on `48×14×25` (exact 5 cells per baffle sector).

---

## 2. Governing Equations & Analytical Anchors

### 2.1 Staggered-Grid 1D Waterhammer Pipe ($\xi \in [0, 1]$, $N$ Cells)
In dimensionless perturbations around steady flow $\bar{m} = M_c$ ($q(\xi, t) = (m - M_c)/M_c$, $p_w(\xi, t) = (p - \bar{p})/\bar{p}$, total pipe inertance $L_p$, wave transit time $T_w$, total acoustic compliance $C_p = T_w^2/L_p$, characteristic impedance $Z_0 = L_p/T_w$, distributed resistance $R_p$):
$$C_{\text{cell}} \frac{dp_i}{dt} = q_i - q_{i+1} - \sum_{r=1}^{2}\delta_{i, i_{a,r}}\,q_{a,r}, \qquad C_{\text{cell}} = \frac{C_p}{N}, \quad i = 0, \dots, N-1,$$
$$L_{\text{cell}} \frac{dq_k}{dt} = p_{k-1} - p_k - R_{\text{cell}}\,\mathcal{F}(q_k), \qquad L_{\text{cell}} = \frac{L_p}{N},\; R_{\text{cell}} = \frac{R_p}{N}, \quad k = 1, \dots, N-1,$$
with second-order half-cell boundary closures ($L_0 = L_{\text{pump}} + \tfrac{1}{2}L_{\text{cell}}$, $L_N = \tfrac{1}{2}L_{\text{cell}} + 2\psi_d\tau_d$, exact total inertance $\sum L_{\text{pipe}} \equiv L_p$) and globally passive quadratic friction $\mathcal{F}(q) = \tfrac{1}{2}\big((1+q)|1+q|-1\big)$ (satisfying $q\,\mathcal{F}(q) \ge 0\;\forall q \in \mathbb{R}$).

### 2.2 Brennen (1978) Cavitating Turbopump & Exact Passivity Crossover
At pump suction ($p_1, q_s$, suction duct $L_s, R_s$), inducer cavitation volume perturbation $V_b' = -C_b p_1 - M_b q_s$ yields:
$$L_s \frac{dq_s}{dt} = -p_1 - R_s\mathcal{F}(q_s), \qquad C_b \frac{dp_1}{dt} = q_s - q_0 - M_b \frac{dq_s}{dt} - \sum_{r:\,\text{loc}=-1} q_{a,r},$$
with discharge boundary $p_{\text{up}} = (1 + m_p)p_1$. Linearizing the bare suction admittance $Y_{\text{suc}}(s) = -q_0/p_1 = \frac{1 - s M_b}{R_s + s L_s} + s C_b$ at $s = i\omega$ gives the **exact Brennen passivity crossover**:
$$\operatorname{Re} Y_{\text{suc}}(i\omega) = \frac{R_s - \omega^2 M_b L_s}{R_s^2 + \omega^2 L_s^2} < 0 \quad \Longleftrightarrow \quad \omega > \omega_{\text{pass}} \equiv \sqrt{\frac{R_s}{M_b L_s}}.$$
Above $\omega_{\text{pass}}$, the cavitating turbopump becomes an **active acoustic amplifier** (negative conductance). For an isolated suction loop ($q_0 = 0$), $L_s C_b \ddot{p}_1 + (R_s C_b - M_b)\dot{p}_1 + p_1 = 0$ gives $\omega_{\text{cav,isol}} = 1/\sqrt{L_s C_b}$ and exact Hopf onset $M_{b,\text{isol}} = R_s C_b$ (algebraically identical to $\omega_{\text{cav,isol}} > \omega_{\text{pass}}$). Placing an RLC accumulator (`Ca, La, Ra`) **directly at pump suction (`loc = -1`)** adds $\operatorname{Re}(1/Z_a(i\omega)) = R_a / [R_a^2 + (\omega L_a - 1/(\omega C_a))^2] > 0$ in parallel with $Y_{\text{suc}}$, restoring strict passivity right at the source.

### 2.3 Exact Continuous Hyperbolic Transfer Matrix & Discrete Lyapunov Law
In the continuous limit $N \to \infty$, the transmission-line impedance propagates with $\gamma(s) = \sqrt{(R_p + s L_p)s C_p}$ and $Z_c(s) = \sqrt{(R_p + s L_p)/(s C_p)}$ across segments separated by pipe accumulators (`wh_feed_admittance_continuous`), while the discrete staggered energy
$$\mathcal{E}_{\text{net}} = \frac{1}{2}\sum_{i=0}^{N-1} C_{\text{cell}} p_i^2 + \frac{1}{2}\sum_{k=0}^{N} L_k q_k^2 + \frac{1}{2}L_s q_s^2 + \frac{1}{2}C_b p_1^2 + \frac{1}{2}\sum_{r=1}^{2}\big(C_{a,r}\Delta p_{a,r}^2 + L_{a,r} q_{a,r}^2\big)$$
satisfies an **exact telescoping power identity**: zero drift when lossless and $M_b = m_p = 0$, and exact active Brennen power injection $-M_b p_1 \dot{q}_s + m_p p_1 q_0$ (containing the positive-definite anti-damping term $+\frac{M_b}{L_s} p_1^2 > 0$) when $M_b > 0$.

---

## 3. Verification Results (Exp 1)

| Check | Result | Target / Benchmark |
| :--- | :---: | :---: |
| Converged axisymmetric bases (`48xs_vl`, `64xs_vl`, `48xs_va`) | `rhs = 2.99e-11`, `3.59e-11`, `7.03e-11` | `< 1e-10` |
| Bit-exact Entry `024` parity (`feed_mode = 0, 1, 2, 3`) | `max|ΔQ| = 0.00e+00`, `max|Δfeed| = 0.00e+00` | Bit-exact `0.0` |
| 12-config pure-NumPy full-RHS parity (`feed_mode = 4`) | **`0.00e+00`** across all 12 configs | `≤ 1e-14` |
| 50-state lossless passive Lyapunov conservation (`M_b = m_p = R = 0`) | `max|dE/dt| = 1.35e-16` | Machine precision |
| 50-state lossy nonlinear + active Brennen power identity | `max|dE/dt - P_exact| = 1.30e-16` | Machine precision |
| 2000-state nonlinear strict passivity (`M_b = m_p = 0`) | **`0 / 2000`** violations | `0` |
| Active Brennen energy-injection witness ($p_1 = 0.25, M_b = 2.0$) | `dE/dt = +8.3333e-02` (exact $+M_b p_1^2/L_s$) | `> 0` |
| C99 FD-Jacobian vs. exact discrete $Y_{\text{wh},N}(i\omega)$ (7 freqs) | **`4.06e-11`** max rel. error | `≤ 1e-6` |
| Discrete $N = 16 \to 128$ vs. continuous hyperbolic $Y_{\text{wh}}(i\omega)$ | $O(1/N^2)$ orders **`2.00`** ($\omega=0.15$), **`2.03`** ($0.42$), **`1.95`** ($0.78$) | `2.00` |
| Brennen passivity crossover ($\omega_{\text{pass}} = 0.134840$) | $\operatorname{Re} Y_{\text{suc}} = -2.52\times 10^{-16}$ (`+0.986` below, `-0.500` above) | Exact sign flip |
| RK2 temporal convergence ($dt = 0.002 \to 0.00025$) | Orders **`2.071` / `2.322`** | `2.0` |
| 300-config nonlinear explicit-RK2 stiffness guard stress test | **`0 / 300`** instabilities | `0` |
| Coupled-path Brownian $\Delta t$-invariance ($dt$ vs. $2\,dt$) | **`5.60e-06`** max relative difference | `≤ 1e-3` |

![Exp 1 & Exp 2 Verification and Lumped-Line Breakdown](../results/fig_exp027_waterhammer_verification.png)

---

## 4. Key Scientific Discoveries

### 4.1 Exp 2 — Lumped-Line Breakdown & Multi-Harmonic Organ-Pipe Pogo (`psi_d = 0.06, L_p = 6.0, R_p = 0.02`)
Under Entry `024`'s lumped incompressible model ($T_w = 0$), the high-inertance downcomer is **strictly stable** (`α = -0.01024, ω = 0.1175, R² = 1.0000` axi; **`-0.00820, ω = 0.1189` in full 3D `48×14×40`**). Introducing finite liquid compressibility ($T_w = L_p / a_{\text{liq}} > 0$) completely invalidates the lumped prediction by feeding higher organ-pipe harmonics into the combustor's Priem–Heidmann active gain band ($\omega \in [0.16, 0.27]$):

| Case ($T_w$) | Axi Dominant $\alpha$ | $\omega_{\text{dom}}$ | Active Harmonic | Full 3D Anchor (`48×14×40` / `×25`) |
| :--- | :---: | :---: | :--- | :---: |
| Lumped ($T_w = 0$) | **`-0.01024`** | `0.1175` | Fundamental (SAFE) | **`-0.00820`** (`ω = 0.1189`, `×40`) |
| $T_w = 6$ | `-0.01245` | `0.1101` | Fundamental | — |
| $T_w = 10$ | `-0.00965` | `0.3049` | 2nd harmonic approaching | — |
| **$T_w = 12$** | **`+0.00118`** | `0.2620` | **2nd harmonic Hopf flip** (1st stays `-0.01373`) | — |
| **$T_w = 16$** | **`+0.00838`** | `0.2163` | **2nd harmonic peak** | — |
| **$T_w = 22$** | **`+0.00548`** | `0.1794` | **2nd harmonic** (`R² = 0.9998`) | **`+0.00637`** (`ω = 0.1763`, `×40`) |
| **$T_w = 30$** | **`+0.00674`** | `0.2247` | **3rd harmonic leapfrogs 2nd** (`-0.00083`) | **`+0.00669`** (`ω = 0.2226`, `×25`) |
| **$T_w = 36$** | **`+0.00504`** | `0.1991` | **Simultaneous 3rd (`+0.00504`) + 4th (`+0.00206`) unstable** | — |

- **Pipe & combustor grid/limiter invariance at $T_w = 22$:** Pipe discretization is converged to `0.00001` (`N = 16: +0.00544`, `N = 32: +0.00548`, `N = 64: +0.00549`, all `ω = 0.1792–0.1794`), while axial refinement (`64xs: +0.00965`) and TVD limiter variation (`van_albada: +0.00206`) both preserve the unstable sign cleanly.

### 4.2 Exp 3 — Brennen Cavitation Compliance ($C_b$) vs. Non-Passive Mass-Flow Gain ($M_b$) on a Strictly Chug-Stable Stiff Injector ($\psi_d = 0.65$)
Even against Entry `022`/`024`'s **stiff, strictly chug-stable injector** ($\psi_d = 0.65$, $T_w = 10.0, L_p = 3.5, L_s = 1.5, R_s = 0.06$), turning on Brennen's non-passive mass-flow gain $M_b > 0$ drives **self-excited turbopump cavitation surge**:
- **Passive cavitation ($M_b = 0$)** shifts frequency downward with $C_b$ (`0.341 → 0.311 → 0.272`) while remaining **strictly stable** (`α_p1 = -0.03224, -0.03148, -0.03086` at $C_b = 4, 8, 14$; nonlinear `A0 = 2%` decays to `0.001%`).
- **Non-passive mass-flow gain ($M_b > M_{b,\text{crit}}$)** flips the coupled pump–pipe–combustor system cleanly unstable across all three $C_b$ values:
  - $C_b = 4.0$ ($\omega \approx 0.583$): $M_{b,\text{crit}} = 1.217$ (vs. isolated $R_s C_b = 0.24$; discharge radiation damping raises threshold `5.07×`), reaching **`α_p1 = +0.02785`** (`α_ch = +0.02775`) at $M_b = 2.2$ — confirmed across `N = 16/32/64` (`+0.02750/+0.02785/+0.02794`), `64xs` (`+0.02790`), `van_albada` (`+0.02783`), and **full 3D `48×14×40` (`α_p1 = +0.02738, ω = 0.5830`, `1.7%` match!)**. *(Scope note: on `3d_e3_Mb0.0`, `p1` decays cleanly at `-0.01647`, while unsubtracted `A0 = 2e-4` chamber mean includes a slow `+0.0070` baffled-base wake relaxation drift.)*
  - $C_b = 8.0$ ($\omega \approx 0.312$): $M_{b,\text{crit}} = 1.728$, `+0.00841` at $M_b = 2.2$.
  - $C_b = 14.0$ ($\omega \approx 0.270$): $M_{b,\text{crit}} = 2.127$, `+0.00103` at $M_b = 2.2$.
  - **Dynamic pump pressure gain ($m_p$) ablation at $C_b = 4, M_b = 1.4$:** Raising $m_p: -0.2 \to 0.0 \to +0.2$ *increases* energy radiation into the discharge pipe and lowers growth (`+0.01061 → +0.00484 → +0.00001`).
- **Nonlinear cavitation surge (`A0 = 2%, nl = True, cv = True`):** At $M_b = 2.2$, pump suction erupts to **`44.2%` late RMS (`120.2%` peak)** in axi (`2.80%` chamber) and **`8.33%` late RMS (`23.7%` peak)** by `t = 180` in full 3D (`48×14×25`, still growing).
- **Pump-discharge destabilization trap (Fig. 2b):** Adding a $C_a = 12$ accumulator to the stiff $M_b = 2.2$ surge (`bare = +0.02785`) at **pump suction (`loc = -1`)** restores passivity and annihilates the surge (**`α_p1 = -0.01861, α_ch = -0.02511`**). Placing the exact same accumulator at **pump discharge (`loc = 0`)** unloads the inducer by short-circuiting discharge radiation damping, raising $\omega$ (`0.582 → 0.827`) and **amplifying the cavitation surge `1.69×` to `+0.04707`**! Pipe 2/3 (`loc = 21`) also amplifies (`+0.03855`), while an injector-manifold accumulator (`loc = 31`) masks chamber pressure early (`-0.00316`) while leaving pump suction growing unstably (`+0.01105`).

![Exp 3 Brennen Cavitation Surge and Pump-Discharge Destabilization](../results/fig_exp027_brennen_cavitation_surge.png)

### 4.3 Exp 4 — Spatial Accumulator Placement (Node Blind-Spot Trap vs. Equal-Volume Pump-Suction Restoration), 3D `A0 = 14%` Shocks & Matched Fixed-`dt` CRN Stochastic Ensembles

1. **Pure Waterhammer Interior Node Blind-Spot Trap (`Exp 4A`, $T_w = 22$, bare `+0.00548, ω = 0.1794`):**
   - For the 2nd organ-pipe harmonic ($\omega T_w = 3.947\text{ rad}$), standing-wave theory predicts an exact interior pressure node at **$\xi_{\text{node}} = \pi/(\omega T_w) = 0.796$ (`loc = 25`)** and pressure antinode at **$\xi_{\text{anti}} = 0.398$ (`loc = 12`)**.
   - Scanning `Ca = 12, Ra = 0.20` across 13 pipe positions reproduces the standing-wave profile cleanly: `loc = 0` (`+0.00543`, tank node) and **`loc = 23–25` (`+0.00579 / +0.00564`, exact interior node trap!)** yield **zero stabilization**, manifold `loc = 31` (`-0.00037`) is **`10.8×` weaker**, and the interior antinode **`loc = 10` (`xi = 0.328`) peaks at `-0.00401`** (`Δα = -0.0095`).
   - **Full 3D `48×14×40` confirmation:** `loc = 25` fails on the 2nd harmonic (`+0.00710, ω = 0.1791`), while `loc = 10` stabilizes the 2nd harmonic cleanly (`-0.00081, ω = 0.1567`, `Δα = -0.0079`), leaving only a weak 3rd-harmonic / baffle-settling residual (`+0.00093 / +0.00067`).

2. **Combined Dual-Threat Equal-Volume ($C_{a,\text{tot}} = 24$) Architectural Proof (`Exp 4B`, $T_w = 22, \psi_d = 0.06, C_b = 4.0, M_b = 2.0$, bare `+0.00845 / p1 +0.00810`):**
   - **Every single discharge-pipe placement fails even with full $C_a = 24$:** `disch24` (`+0.00757 / p1 +0.01025, ω = 0.768`), `anti10_24` (`+0.00654`), `node25_24` (`p1 +0.00810`), `manif31_24` (`+0.00811 / p1 +0.00789`).
   - **Equal-volume pump suction (`suc24`, `loc = -1`) wins decisively (`α_ch = -0.01023, α_p1 = -0.00935`)**, stabilizing **all 3 coupled modes simultaneously** by restoring suction passivity AND converting the pipe's upstream boundary into a resistive-compliant absorbing termination! Its volume threshold crosses cleanly between `Ca = 12` (`+0.00238`) and `Ca = 16` (`-0.00292`), deepening to `-0.01629` at `Ca = 30`.
   - When suction volume is capped at $C_{a,\text{suc}} = 12$, splitting the remaining `12` to mid-pipe `loc = 16` (`dual_s12_m16: -0.00420 / p1 -0.00394`) rescues the system (`2.4×` weaker than full suction `suc24`), whereas placing the secondary at the old tank-node antinode `loc = 10` (`+0.00258`) or manifold `loc = 31` (`+0.00106`) fails because the compliant pump boundary shifts the pipe standing-wave nodes!

3. **Full 3D `48×14×25` Nonlinear `A0 = 14%` Shocks (`Exp 4C`, `t = 180`):**
   - `bare`: erupts to **`10.60%` chamber / `12.42%` suction** (`28.3%` $p_1$ peak, `34.0%` pipe peak, `1.70%` check-valve closure).
   - `manif24`: erupts **worse than bare** (`11.04%` chamber / `13.96%` suction, `4.08%` check-valve closure).
   - `disch24`: hides chamber RMS (`0.87%`) while **pump suction surges violently at `8.00%` RMS (`16.0%` peak)** — a silent turbopump killer!
   - `dual24`: decays (`2.50%` chamber / `2.46%` suction, `0%` CV closure).
   - **`suc24` (`Ca = 24` pump suction):** **quenches BOTH chamber (`0.96%`, `11.0×` cut) AND pump suction (`1.07%`, `11.6×` cut, `0%` CV closure)**, and on `spin_1T` (`suc24_1T`) baffles+cavities annihilate `1T` (`0.000%`) while suction quenches shock-seeded `k = 0`/suction to `0.079% / 0.066%`.

4. **Matched Fixed-`dt` CRN Stochastic Ensembles (`Exp 4D`, $\sigma = 0.0030$, Brownian `5.60e-6`):**
   - **Axisymmetric (`n = 8, t = 240`, `FDT_AXI = 0.0020`, `120,136` steps exact):**
     - `suc24` (**`3.33 ± 0.44%`**, `p1 = 2.29 ± 0.59%`, **`0` CFL hits**) beats non-stationary `bare` (**`7.75 ± 2.23%`**, `p1 = 10.62%`, **`2.33×`**, `8/8` wins, paired $t$-$p = 7.98\times 10^{-4}$, Wilcoxon $p = 0.0078$) and `manif24` (**`8.67 ± 2.26%`**, `p1 = 11.02%`, **`2.60×`**, `8/8` wins, paired $t$-$p = 2.47\times 10^{-4}$, Wilcoxon $p = 0.0078$), and edges `dual24` (`3.74 ± 0.69%`, `0` CFL hits, `5/8` wins, $p = 0.058$). *(Honest CFL disclosure: violent eruption spikes in `axi bare` and `axi manif24` produced `236` [0.20%] and `495` [0.41%] transient CFL hits; `axi suc24`, `axi dual24`, and all 12 full-3D runs had strictly **`0` CFL hits**.)*
   - **Full 3D `48×14×25` (`n = 4, t = 150`, `FDT_3D = 0.00072`, `208,800` steps exact, strictly `0` CFL hits across all 12 runs):**
     - `suc24` (**`2.02 ± 0.43%`**, `p1 = 1.21 ± 0.38%`, `3/4` seeds Bartlett-stationary $p_{\text{Neff}} = 0.12\text{--}0.87$) beats `bare` (`3.23 ± 0.86%`, `p1 = 3.35 ± 1.02%`) on **`4/4` seeds** (`1.60×` chamber, **`2.76×` suction**, paired $t$-$p = 0.093$, Wilcoxon $p = 0.125$ — power-limited by $n = 4$) and sits `1.50×` below `manif24` (`3.03 ± 1.17%`, `p1 = 2.95 ± 1.49%`, **`2.43×` suction cut**).

![Exp 4 Spatial Placement, Equal-Volume Proof, 3D Shocks, and CRN Stochastic Ensembles](../results/fig_exp027_spatial_placement_3d_stoch.png)

---

## 5. Summary & Next Hypothesis
- **Law #30 (Waterhammer Multi-Harmonic Breakdown, Brennen Non-Passivity & Suction-vs.-Discharge Placement):** Lumped incompressible models fail catastrophically whenever $T_w$ tunes 2nd/3rd/4th organ-pipe harmonics into the combustor gain band (even when $T_w = 0$ is strictly stable); non-passive Brennen mass-flow gain ($M_b > 0$) breaks suction passivity above $\omega_{\text{pass}} = \sqrt{R_s/(M_b L_s)}$ and drives cavitation surge even against a stiff $\psi_d = 0.65$ injector; pipe accumulators suffer exact standing-wave interior node blind spots ($\xi_{\text{node}} = \pi/(\omega T_w)$) and **pump-discharge accumulators amplify Brennen surge (`1.69×`)** by unloading the inducer; placing equal-volume compliance at **pump suction (`loc = -1`)** simultaneously restores inducer passivity and provides a resistive-compliant pipe termination, stabilizing every mode and quenching both chamber and suction pressure in full 3D.
- **Next step:** Independent read-only cross-model audit (**Peer Review #24**), hardening any Critical/Moderate findings, and advancing to dense-fluid supercritical transport (Chung et al.) or reduced multi-step methalox kinetics (`028`).
