# Peer Review #15: Rocket Combustion Entry 018 (`47b16bc`)

- **Reviewer:** Independent adversarial audit (read-only)
- **Date:** 2026-11-29
- **Scope:** `entries/018-3d-stokes-walls-k0-fold-noise.md`, `sim/exp018_3d_stokes_walls_k0_fold_noise.py`, `results/exp018_metrics.json`, `SYNTHESIS.md` (Law #21, Dead End #20, Section 3)
- **Method:** Code audit, plus 42 new runs (3 steady-base relaxations, 22 nonlinear or stochastic 3D runs, 17 linear disk and cold-bell runs; `fold_p20_A03` was cancelled to free CPU time) on an instrumented copy of the solver (`/tmp/peer_review_018/solver018.py`). The copy adds only three things: fixed `dt`, injected Brownian increments, and a noise switch-off time. The physics is unchanged.
- **Repository state:** `git status -s` was empty before and after the audit.

## Verdict: **Major Revisions**

The solver core is sound. The outer-wall no-slip fluxes, the non-uniform MUSCL, the radial Chebyshev anchor and the stochastic integrator all pass independent checks. The coupled-Brownian test shows `dt`-invariance to about `1e-4`.

Three headline claims fail or need a large qualification:

1. The fold location $\psi_{\text{fold}} \in (0.30, 0.35]$ is false. At $\psi = 0.35$, $A_0 = 0.10$ sustains $k = 0$ chugging.
2. The "`1T1L` escapes first" law holds only with a free-slip outer wall. The physical no-slip wall of Exp 3 flips the dominant escaping mode to $k = 0$. The causal explanation through $H_{\text{hp}}$ is also unsupported.
3. The curved-bell `1R` no-slip increment ("`+60%`") is not grid-converged. It falls by 56% from `nr = 14` to `nr = 20`.
4. The free-slip-wall `5.0%` quench holds only on the coarse `nr = 10` grid. It regrows into `1T1L` on uniform `nr = 14`, stretched `nr = 14` and stretched `nr = 20` (C4, Section 6).

---

## 1. Summary of New Audit Runs

All runs use the Entry 018 configuration unless the table states otherwise (`Re = 500`, `5.0%` `tri50_clip`, `n_p = 0.34`).

| Audit run | Change vs. Entry 018 | Key result |
| :--- | :--- | :--- |
| `fold_p20_A04` | $\psi = 0.20$, $A_0 = 0.04$ | **Triggers**: `P_late = 9.74%`, `E = 3.43e-3`, slope `+0.0023`, 99.9% $k=0$ |
| `fold_p35_A08` | $\psi = 0.35$, $A_0 = 0.08$ | Slow decay: `P_late = 3.64%`, `E = 4.31e-4`, slope `-0.0076` (30-unit means `7.15e-4 → 5.50e-4 → 4.90e-4 → 4.11e-4`) |
| `fold_p35_A10` | $\psi = 0.35$, $A_0 = 0.10$ | **Sustained chugging**: `P_late = 5.94%`, `E = 1.28e-3`, slope `+0.0004` (means `1.07e-3 → 9.80e-4 → 1.17e-3 → 1.36e-3`) |
| `dtpair_coarse` / `dtpair_fine` | Linear noise case, fixed `dt = 6e-4` vs. `3e-4`, **same Brownian path**, `t = 40` | `<E_ch>[10,40]`: `9.6152e-7` vs. `9.6157e-7` (ratio `0.9999`); pathwise rel. L2 `9.3e-5` (`E_ch`), `4.5e-4` (`PE_1T1L`), `4.7e-5` (`p_mean`) |
| `stoc_p25_s0010_linflame` | $\kappa_{\text{nl}} = 0$, $\sigma = 0.0010$ | Stationary `E = 1.90e-5` ($E/\sigma^2 = 19$); `1T1L 20.0%`, `k0 17.7%` |
| `stoc_p25_s0005` | Nonlinear flame, $\sigma = 0.0005$ | Stationary `E = 5.22e-6` ($E/\sigma^2 = 21$); `1T1L 21.8%`, `k0 16.6%` |
| `stoc_p25_s0020_off100` | $\sigma = 0.0020$, noise **off** at `t = 100`, run to `t = 170` | Self-sustained after switch-off: `E` `2.93e-4 (100–110) → 4.01e-4 (150–170)`, slope `+0.0035`; `PE_1T1L` slope `+0.0047` |
| `stoc_ow_sf_p25_s0020` | `32×14×40` stretched, **free-slip** outer wall, $\sigma = 0.0020$ | `E = 4.54e-4`, dominant `1T1L` (`71.6%`), `k0 5.5%` |
| `stoc_ow_ns_p25_s0020` | Same grid, **no-slip** outer wall | `E = 2.89e-4`, still rising (`1.52e-4 → 3.19e-4`), slope `+0.0074`; dominant **`k0` (`69.6%`)**, `1T1L 7.3%` |
| `axi_32x20_st_ns` / `_sf` | `nr = 20` steady bases | `δ* = 0.0858` vs. `0.0851` (`nr = 14`); `M_exit_core = 1.569` vs. `1.572`: base converged |
| `cold_nr20` | Cold bell, `32×20`, free-slip vs. no-slip | `Δα_1T = -0.02225` (was `-0.02418`); `Δα_1L` (mode fit) `= -0.04629` (was `-0.04724`); **`Δα_1R = -0.02065` (was `-0.04686`)** |
| `nl_ow_ns_1T_nr20` | `nl_ow_ns_1T` on `32×20×40`, `t = 80` | Still quenches, but slope `-0.0327` (was `-0.0563`); `E(t=80) = 7.24e-7` vs. `1.17e-8` at `nr = 14` (`62×` higher) |
| `nl_ow_sf_1T_nr20` | `nl_ow_sf_1T` on `32×20×40`, `t = 80` | Persists: `E(40,60,80) = 1.52e-4, 1.44e-4, 1.54e-4`; `PE_1T1L` slope `+0.030` |
| `disk` sweep | Closed disk, `nr = 20/28/40`, `n_θ = 48/96`, inviscid `1R` | See C3, M1 and M2 |
| `nl_ow_sf_1T_unif14`, `all6_p35_slip_1T_t200`, `ablat_full_t220`, `fold_p35_A06_slip` | Grid isolation and long horizons | See Section 6 |

---

## 2. Critical Findings

### C1. $\psi_{\text{fold}} \in (0.30, 0.35]$ is falsified: $\psi = 0.35$ still has a subcritical $k = 0$ attractor
- The entry infers the fold from only two amplitudes at $\psi = 0.35$ ($A_0 = 0.04, 0.06$). Two quenched bombs give $A_{\text{crit}}(0.35) > 0.06$. They do not bound $\psi_{\text{fold}}$ from above.
- `fold_p35_A10` ($A_0 = 0.10$) does not decay. It holds `E ≈ 1.1–1.4e-3` with tail slope `+0.0004` and `P_late = 5.94%`, and the state is 100% $k = 0$. `fold_p35_A08` decays only slowly (`-0.0076`, `E = 4.1e-4` at `t = 140`), close to the separatrix.
- **Consequence:** At $\psi = 0.35$, $A_{\text{crit}} \in (0.06, 0.10]$ (likely about `0.08`), and $\psi_{\text{fold}} > 0.35$. Three statements are overclaims: Law #21 "fold $\psi_{\text{fold}} \in (0.30, 0.35]$", the fold-map row "`> 0.06` ($\psi_{\text{fold}} \in (0.30, 0.35]$)", and Section 3 "2D fold $\psi_{\text{fold}} \in (0.30, 0.35]$".
- The "all-6-mode quench at $\psi = 0.35$" is therefore a quench for $A_0 \le 0.06$ only. A `bulk_k0` disturbance of `12.5%` mean pressure (`A_0 = 0.10`) still chugs.
- **Required:** Restate the result as $A_{\text{crit}}(0.35) \in (0.06, 0.10]$. Remove the fold bracket, or extend the $\psi$ sweep (0.40, 0.50) with $A_0 \ge 0.10$.

### C2. "`1T1L` escapes first" is a free-slip-outer-wall result, and the $H_{\text{hp}}$ explanation is unsupported
- **Outer-wall flip:** On the same `32×14×40` stretched grid at $\psi = 0.25$ and $\sigma = 0.0020$ (same seed), the free-slip wall gives dominant `1T1L` (`71.6%`, `k0 5.5%`). The adiabatic no-slip wall that Exp 3 calls "realistic" gives dominant **`k0` (`69.6%`)**, `1T1L` only `7.3%`, with `E` still rising (slope `+0.0074`). The "surprise stochastic finding" and Dead End #20(c) therefore describe the free-slip idealization. Under the physically preferred wall, $k = 0$ chugging is the mode that the noise drives.
- **Mechanism:** The noise term `q_noise` enters `res[4]` directly. It does not pass through the Erlang-4 high-pass chain (`fp`). The statement "`1T1L` passes `98.2%` of $|H_{\text{hp}}(i\omega)|$ vs. `44.7%` for $k = 0$ and attempts Kramers escape `~10×` more often" therefore does not describe how the forcing reaches each mode. In the linear-response regime the mode shares are almost equal: `1T1L 20.0%` / `k0 17.7%` (`linflame`, $\sigma = 0.001$) and `21.8%` / `16.6%` ($\sigma = 0.0005$). `1T1L` dominance appears only after the nonlinear cubic flame takes over (`56%` at $\sigma = 0.001$).
- **Noise-basis bias (ST3):** The basis has two `m = 1` patterns (cos and sin) and one uniform pattern. The flame-sheet weight $w_f(x)$ projects `1.44×` more energy onto $\cos(\pi x / L_A)$ than onto a flat axial shape (`0.270` vs. `0.187`). So the forcing variance into the `1T1L` family is about `2.9×` the forcing into bulk $k = 0$ per unit $\sigma^2$. The entry must state this bias. It must not attribute the result only to the "physical frequency and filter advantage".
- **What holds:** A genuine noise-induced escape exists on the free-slip `32×10×40` design. At $\sigma = 0.0005$ the response is linear ($E/\sigma^2 = 21$, which matches `linflame` 19). At $\sigma = 0.001$, $E/\sigma^2$ jumps to `101` and keeps rising (30-unit means `2.3e-5 → 5.1e-5 → 8.2e-5 → 1.07e-4`). With noise switched off at `t = 100`, the `1T1L` state is self-sustained and grows (`+0.0047`). The escape cliff is $\sigma_{\text{crit}} \in (0.0005, 0.0010]$.
- **Required:** Report the outer-wall flip. Replace the $H_{\text{hp}}$ and "Kramers ×10" explanation with the measured linear-response shares and the forcing-projection bias. State $\sigma_{\text{crit}} \in (0.0005, 0.001]$ for the free-slip wall only.

### C3. The curved-bell `1R` no-slip increment ("`+60%`") is not grid-converged
- `bell_cold_ns_1R` minus `bell_cold_sf_1R`: `Δα = -0.04686` at `32×14` vs. **`-0.02065` at `32×20`** (`56%` reduction). Relative boost: `+60% → +27%`.
- The other modes converge: `1T` `-0.02418 → -0.02225` (8%), `1L` (mode fit) `-0.04724 → -0.04629` (2%). The steady base also converges (`δ*` changes 0.8%). So the large `1R` shift comes from the `nr = 14` wall discretization, not from a curved-wall or throat-BL mechanism.
- Two more signs point the same way. The bell `1R` frequency rises (`3.8885 → 3.9265`) with the no-slip wall, but Stokes layers lower the frequency (exact disk Chebyshev: `1T` `1.8411 → 1.8232`, `1L` `2.0944 → 2.0485`). In addition, the no-slip and free-slip bell runs use different steady bases (`δ* = 0.085` vs. `0.028`), so every bell "Δα" mixes the acoustic wall loss with a change of mean flow and nozzle admittance.
- **Required:** Retract "`1R` `+60%` … via sloped wall + subsonic throat BL" from the entry (Section 5 table and "Breakthrough" text) and from Law #21. Report `nr = 20` values. State that the bell increments are not pure Stokes-layer increments.

---

## 3. Moderate Findings

### M1. The disk benchmark hides large absolute numerical damping behind increment cancellation
- Free-slip absolute error vs. exact Chebyshev: `1T` `-0.00523` vs. `-0.00395` (`+33%`), **`2T` `-0.02611` vs. `-0.01256` (`+108%`)**, `1R` `-0.03214` vs. `-0.02467` (`+30%`), `1L` `-0.00809` vs. `-0.00737` (`+10%`).
- This is numerical dissipation. The inviscid `1R` disk at `nr = 20` damps at `-0.00791` (`-0.00113` at `nr = 40`). The `2T` free-slip error falls to `-0.01554` at `n_θ = 96`. The wall increment stays at `-0.0493` / `-0.0492` (`n_θ = 48/96`).
- **Consequence:** All production `n_θ = 40` runs carry `O(100%)` excess `2T` damping and `O(30%)` excess `1T` damping. The "all-6-mode quench" margins on `2T` (and partly `1T`) are inflated by numerics. The entry must report absolute errors next to increment errors.

### M2. The headline "`0.6%` at `nr = 28`" subtracts free-slip `nr = 20` from no-slip `nr = 28`
- Entry 018 computes `-0.02594 − (-0.00523) = -0.02071` with mixed grids. The same-grid values are: `nr = 20`: `-0.02118` (`2.9%`); **`nr = 28`: `-0.02088` (`1.5%`)**; `nr = 40`: `-0.02077` (`0.9%`). The convergence is real. The `0.6%` figure is a grid-mismatch artifact. Correct it in the entry table, the radial-stretching bullet, and Law #21.

### M3. The outer-wall rescue holds under refinement, but the rate and the "`~650×`" figure are not converged
- `nl_ow_ns_1T` at `32×20×40` still quenches (slope `-0.0327`, `P_late = 0.52%` over `t ∈ [60, 80]`). The rate is `42%` lower than at `nr = 14` (`-0.0563`), and `E(t = 80)` is `62×` higher (`7.2e-7` vs. `1.2e-8`).
- The free-slip counterpart at `nr = 20` keeps a sustained `1T1L` state (`E ≈ 1.5e-4`, `PE_1T1L` slope `+0.030`). So the qualitative rescue is robust. The amplitude-drop factor ("`~650×`" late, `1851×` end) and the `-0.0563` slope must carry a grid caveat. Re = 1000 was not tested in this audit.

### M4. The free-slip `32×14` vs. uniform `32×10` "knife-edge" has a concrete discretization cause: cavity-port band membership
- Port masks select cell centers with `r_lo ≤ η_c ≤ r_hi`. The band areas therefore change with the grid:

  | Grid | `1R` band (0–0.30) | `1L` band (0.44–0.74) | `1T/2T` band (0.78–1.0) | Core $\Delta\eta$ |
  | :--- | :---: | :---: | :---: | :---: |
  | `nr = 10` uniform | `0.090` | `0.330` | `0.360` | `0.100` |
  | `nr = 14`, $\beta = 1.6$ | `0.059` (−34%) | `0.304` | `0.384` | `0.124` |
  | `nr = 20`, $\beta = 1.6$ | `0.113` | `0.349` | `0.413` | `0.087` |

- The pressure that drives each cavity is the band-area average. A wider `1T` band that reaches further inward lowers the coupling to the wall-peaked `J_1` mode. The stretched `nr = 14` core is also coarser than uniform `nr = 10`. Neither effect is a solver bug, but the cavity design is not grid-converged as a geometric object. Define port bands by exact face-area fractions, not by cell-center membership. The `nl_ow_sf_1T_unif14` isolation run is in Section 6.

### M5. The `dt`-invariance check in Entry 018 is statistically uninformative. The implementation itself is correct.
- The coupled-Brownian test (Section 1) shows exact Euler–Maruyama `dt`-invariance: `<E_ch>` ratio `0.9999`, pathwise error `1e-4`. Holding `q_noise` fixed across the two Heun stages is correct for additive noise.
- The entry's own check uses independent seeds and a `17.5`-unit late window, which is shorter than one $k = 0$ correlation time. It also gives a factor-10 different `k0` share (`2.4%` vs. `23.8%`) and different dominant modes (`1T` vs. `k0`). Replace it with the coupled-path test.

### M6. Single-seed ratios are within seed scatter
- "`6.0%` cuts $PE_{1T1L}$ `2.5×` at $\sigma = 0.0035$" compares `39.9%` (5%, seed 11) with `21.7%` (6%, seed 11). The 5% seed 22 gives `14.2%`, which is *lower* than the 6% value. The claim is not significant.
- "$\psi = 0.35$ cuts $PE_{k=0}$ `2.3×`" (`10.9% → 4.7%`) falls to `1.8×` with seed 22 at $\psi = 0.25$ (`8.6%`).
- **Required:** Use an ensemble of at least 4 seeds, or remove both ratios from the entry, Law #21 and the figure title.

### M7. "Simultaneous all-6-mode quench" is six separate single-mode bombs
- Each `all6_*` run starts from one mode. No run excites all six modes at once. The only multi-mode forcing in Entry 018 (Exp 4) does not quench at $\psi = 0.35$ (`P_late = 7.4–11.4%`, with slip baffles). Use "individually verified quench of each of six single-mode bombs at $A_0 = 0.04$", and add the $A_0 \le 0.06$ limit from C1.

### M8. The linear $\psi_{\text{crit, bell}} \approx 0.196$ comes from a different configuration than the fold map
- The `lin_k0_*` runs use slip baffles, the axisymmetric base and linear cavities. The fold runs use no-slip baffle wakes and nonlinear cavities. The table caption mixes both. "`ablat_lin_flame` matches the linear decay rate `-0.0149`" is circular: `-0.0149` is that run's own tail slope, while `lin_k0_p25` gives `-0.01193`. Also, `fold_p20_A04` triggers (`9.74%`), so at $\psi = 0.20$, $A_{\text{crit}} \in (0.02, 0.04]$. The table should show this.

### M9. The cold-bell `1L` increment is fit-dependent
- `alpha_mode` (Parseval `pe_1l`) gives `Δα = -0.04724`, but the total-energy fit `alpha_ch` gives **`-0.01642`** (`nr = 20`: `-0.04629` vs. `-0.01829`). The entry quotes only the value that "matches exact `-0.0488`". Report both values and explain the 3× gap (modal leakage into other modes or the BL under the no-slip wall).

---

## 4. Minor Findings

- **m1.** Faceplate stretching: the entry says $\Delta x_0 = 0.0095$. The code gives `x_stretch = 2.0` → $\Delta x_0 = 0.00477$ (the docstring "~0.005" is right). The viscous increment with stretching (`-0.00561`) is *further* from the exact `-0.05154` than uniform (`-0.01570`), and both PDE inviscid values (`-0.0864`, `-0.0964`) are about 2× the exact `-0.0424`. The docstring claim "matching no-slip Chebyshev (-0.09392)" and "Resolves Review #12 C1" are overclaims. The entry body is more careful, but it should drop "recovers the physical viscous sign" as an achievement of stretching: uniform grids have the same sign.
- **m2.** `noise_lin_cfl28` $PE_{k=0}$ share is `2.4%` (`1.478e-8 / 6.20e-7`), not `2.1%`.
- **m3.** `gcl_x = 1.73e-18` and `gcl_r = 0` hold by construction (telescoping identities of the face-area formulas). They are not a test. Present them as a consistency check.
- **m4.** `meta.runtime_sec = 3.0` records a cache-only regeneration. Record the true compute time, or flag cache use.
- **m5.** The no-slip steady base uses `tol = 1e-8` (`rhs = 9.97e-9`), but free-slip uses `1e-9`. The equilibrium floor `1.14e-17` is fine, but use the same tolerance for both.
- **m6.** Cold-bell `1T`: "`-0.02417` matches exact `-0.0206`" is a 17% gap at `nr = 14` (8% at `nr = 20`: `-0.02225`). Say "within 8–17%".
- **m7.** Grid-converged steady base (`nr = 20`): `M_throat_wall` changes `0.184 → 0.126` and `M_exit_wall` `0.076 → 0.051`. These are wall-adjacent cell values, not physical wall Mach numbers. Label them as such.

---

## 5. Items Verified Correct (No Action Needed)

- **Outer-wall fluxes:** `_outer_wall_noslip_fluxes` signs, the tangent vector `t1 = (-n_r, n_x)`, the force projection, `tau_nn = (4/3) μ ∂u_n/∂n` (correct at a no-slip wall, where `div u = ∂u_n/∂n`), zero wall work (`VFe_e = 0`), and the ghost reflection `u_e = -u_s` (mirror distance `deta_f[-1] = deta_c[-1]`) are consistent.
- **Normal distance:** `dn_wall = ½ R Δη n_r` is the correct normal distance. The curvature term in $\tau_{r\theta} = \mu(\partial w/\partial r - w/r + r^{-1}\partial v/\partial\theta)$ vanishes at the wall because `w = v = 0` there. The one-sided `-μ w_c/dn` is the correct first-order wall shear.
- **Non-uniform MUSCL:** Index and spacing alignment in `_nonuniform_muscl_x` and `_nonuniform_muscl_e` was checked face by face, including the axis-mirror and wall ghosts.
- **Radial Chebyshev anchor:** `exact_cyl_ns_root` is converged to 6 digits for `N = 35–95` for all four modes. It recovers the inviscid limit (`Re = 1e8`: `α = -2e-8`, `ω = 1.84118 = s_11`). At `Re = 1000`: `1T` SF `-0.00198`, NS `-0.01599`.
- **Stochastic integrator:** It is exactly `dt`-invariant on a coupled path (M5).
- **Reproducibility:** All 663 float fields in `exp018_metrics.json` (`ablation_3d`, `fold_map`, `all6_psi35`, `nl_outer_wall`, `dt_invariance`, `escape_runs`) recompute bit-exactly from `/tmp/exp018_cache` (max rel. diff `0`). `disk_1T_sf_20` and `disk_1T_ns_st20` reproduce bit-exactly from a fresh run (`-0.0052338`, `-0.0264115`). Every table number checked in the entry matches the JSON, except m1 and m2.
- **Ablation:** The ablation logic is valid. `ablat_lin_feed` keeps the check valve, but it stays inactive at `11%` amplitude. The `475×` ratio (`1.8006e-3 / 3.7874e-6 = 475.4`) and the `93%` ratio (`11.03 / 11.90`) are correct.

---

## 6. Grid-Isolation and Long-Horizon Runs

| Audit run | Result | Interpretation |
| :--- | :--- | :--- |
| `nl_ow_sf_1T_unif14` (`32×14×40` **uniform** $\eta$, free-slip wall, slip baffles, $\psi = 0.35$, `t = 120`) | **Regrows**: `P_late = 4.75%`, end `5.77%`, slope `+0.0166`, `1T1L` `84.7%` | Same as stretched `nr = 14` (`+0.0175`). The regrowth comes from radial refinement `10 → 14`, not from stretching or a stretched-grid bug. See C4. |
| `all6_p35_slip_1T_t200` (`32×10×40`, to `t = 200`) | Quenched: end `0.148%`, slope `-0.0172`; 30-unit `E` means fall monotonically `5.2e-5 → 3.6e-7` | The `32×10` quench is robust in time. |
| `ablat_full_t220` | Saturated limit cycle: `E` means `1.6e-3 → 3.0e-3`, slope `+0.0006`, `99.9%` $k = 0$ | Confirms subcritical $k = 0$ chugging at $\psi = 0.25$. The `t = 140` "end `11.90%`" is a growth-phase snapshot, not the saturated amplitude (`P_late = 7.88%` over `[165, 220]`). |
| `fold_p35_A06_slip` (slip baffles, $\psi = 0.35$, $A_0 = 0.06$) | Quenched: end `0.603%`, slope `-0.0271` | The baffle wall condition does not change the $A_0 = 0.06$ quench. Compare C1 for $A_0 = 0.10$. |

### C4 (added after the Section 6 runs). The free-slip-wall `5.0%` quench basin is not radially converged
- With a free-slip outer wall and slip baffles, `spin_1T` at $\psi = 0.35$, $A_0 = 0.04$ decays only on `nr = 10` (`all6_p35_slip_1T`: `-0.0158`, confirmed to `t = 200`). It **regrows** on every finer radial grid tested: `nr = 14` uniform (`+0.0166`), `nr = 14` stretched (`+0.0175`), and `nr = 20` stretched (`PE_1T1L` slope `+0.030`, `E ≈ 1.5e-4` sustained to `t = 80`).
- So the free-slip `5.0%` `tri50_clip` quench (Entry 017, and the `all6_p35_slip_1T` row here) is a coarse-radial-grid result. The likely causes are excess numerical damping at `nr = 10` (M1) and the grid-dependent port bands (M4). Entry 018 calls this a "grid-sensitive knife-edge". The evidence says more: the converged free-slip answer is **not quenched**.
- The no-slip-baffle `all6` rows use `nr = 10` and `nr = 12` only. Their radial convergence is untested. Only the adiabatic no-slip outer wall gives a quench that survives `nr = 20` (M3).
- **Required:** State that the free-slip `5.0%` basin fails under radial refinement. Make the no-slip outer wall the baseline for any `5.0%` quench claim. Re-verify the six `all6` bombs at `nr ≥ 14` with the no-slip outer wall.

---

## 7. Required Revisions (Checklist)

1. Remove $\psi_{\text{fold}} \in (0.30, 0.35]$. Report $A_{\text{crit}}(0.35) \in (0.06, 0.10]$ and limit the all-6-mode claim to $A_0 \le 0.06$ (C1, M7).
2. Restate the stochastic law as free-slip-wall-specific. Report the no-slip-wall flip to $k = 0$ (`69.6%`). Replace the $H_{\text{hp}}$ and Kramers explanation. Quantify the forcing-projection bias (`~2.9×`). State $\sigma_{\text{crit}} \in (0.0005, 0.001]$ and cite the noise-off persistence test (C2).
3. Retract the curved-bell `1R` "`+60%`" boost. Report `nr = 20` values and the base-flow confound (C3).
4. State that the free-slip `5.0%` basin is not radially converged. Re-verify the `all6` bombs at `nr ≥ 14` with the no-slip outer wall (C4).
5. Report absolute disk errors (M1) and the same-grid `nr = 28` increment `1.5%` (M2).
6. Add the grid caveat to the outer-wall rescue rate and the amplitude factors (M3). Define port bands by exact area (M4).
7. Replace the `dt`-invariance evidence with the coupled-path test (M5). Use seed ensembles for all ratio claims (M6).
8. Fix m1–m7.
