# Rocket Combustion Instability

Investigating thermoacoustic combustion instability in rocket chambers—modeling the feedback loop between acoustic pressure waves and unsteady heat release (Rayleigh criterion) to explore stabilization mechanisms, geometric damping, nonlinear triggering, and 1D/2D compressible Euler shock dynamics.

> **Consolidated Monograph:** See [`SYNTHESIS.md`](./SYNTHESIS.md) for the unified quantitative design laws, documented dead ends, and verified scope across Entries `000`–`025`. Audit receipts are archived in [`../reviews/README.md`](../reviews/README.md).

## Entries

| Entry | Title | Verification | Peer Review |
| :--- | :--- | :---: | :---: |
| [000-baseline.md](./entries/000-baseline.md) | 1D Longitudinal Combustor Baseline (Crocco $n$–$\tau$ + Choked Nozzle) | ✅ | Review #1 (`72e5c13`) |
| [001-spatial-vs-timelag.md](./entries/001-spatial-vs-timelag.md) | Finite Flame Width vs. Causal Time-Lag Dispersion | ✅ | Review #1 (`72e5c13`) |
| [002-helmholtz-cavity.md](./entries/002-helmholtz-cavity.md) | Passive Acoustic Damping: Faceplate Helmholtz Resonator & Exceptional-Point Tuning | ✅ | Review #1 (`72e5c13`) |
| [003-nonlinear-triggering.md](./entries/003-nonlinear-triggering.md) | Nonlinear Triggering (Bounded Subcritical Flame) & Calibrated Cavity Orifice Drag | ✅ | Review #1 (`72e5c13`) |
| [004-2d-transverse-baffles.md](./entries/004-2d-transverse-baffles.md) | 2D Transverse / Spinning Tangential Modes ($1T, 2T, 3T$) & Radial Faceplate Baffles | ✅ | Review #2 (`074ac25`) |
| [005-baffle-free-2d.md](./entries/005-baffle-free-2d.md) | Baffle-Free 2D Stabilization: Dual-Tuned Cavity Rings ($1/\omega^2$ Law) & Azimuthal Lag Staggering | ✅ | Review #2 (`074ac25`) |
| [006-2d-nonlinear-modes.md](./entries/006-2d-nonlinear-modes.md) | 2D Nonlinear Spinning vs. Standing Mode Selection & Verified Nonlinear Cavity Bomb Tests | ✅ | Reviews #2–#3 (`a3a1957`) |
| [007-compressible-euler-steepening.md](./entries/007-compressible-euler-steepening.md) | Compressible Nonlinear Euler Transverse Acoustics: Shock Steepening, Mode-Selection Reversal & Cavity Cascade Absorption | ✅ | Review #5 (`ea4f8f3`) |
| [008-chiral-shock-competition.md](./entries/008-chiral-shock-competition.md) | Chiral Swirl vs. Gasdynamic Shock Competition, Even-$|u|$ Coupling & Rotating-Shock Control | ✅ | Review #5 (`ea4f8f3`) |
| [009-2d-euler-throughflow.md](./entries/009-2d-euler-throughflow.md) | 2D $(x, \theta)$ Compressible Euler Annular Combustor with Physical Axial Throughflow | ✅ | [Review #6](../reviews/peer-review-06-rocket-009.md) (`2a294f4`) |
| [010-2d-throughflow-baffles-cavities.md](./entries/010-2d-throughflow-baffles-cavities.md) | 2D Compressible Euler Throughflow with Protruding Baffles & Wide-Mouth Faceplate Cavity Rings | ✅ | [Review #7](../reviews/peer-review-07-rocket-010.md) (`47ceabc`) |
| [011-2d-viscous-ns-baffle-tips.md](./entries/011-2d-viscous-ns-baffle-tips.md) | 2D Compressible Navier–Stokes: Vorticity-Wave Attenuation, Baffle Convergence & No-Slip Wakes | ✅ | [Review #8](../reviews/peer-review-08-rocket-011.md) (`8804d53`) |
| [012-2d-transonic-cd-nozzle.md](./entries/012-2d-transonic-cd-nozzle.md) | 2D Thin-Shell Transonic CD Nozzle: Bell Evanescent Collapse, Entropy Filtering & `120×300` $2T$ Cascade | ✅ | [Review #9](../reviews/peer-review-09-rocket-012.md) (`d5c03b3`) |
| [013-dual-retuning-viscous-bell.md](./entries/013-dual-retuning-viscous-bell.md) | Dual-Harmonic Baffle–Cavity Retuning & Coupled 2D NS Transonic Bell Nozzle: Breaking the $1T \to 2T$ Cascade | ✅ | [Review #10](../reviews/peer-review-10-rocket-013.md) (`e8e5796`) |
| [014-3d-cylindrical-bell-bessel.md](./entries/014-3d-cylindrical-bell-bessel.md) | Full 3D Cylindrical $(x, r, \theta)$ Chamber & Transonic Bell Nozzle: Bessel Cutoff Collapse, Meridional Bell Damping, Chiral $1T \to 1R$ & Shroud/Hub Cavities | ✅ | [Review #11](../reviews/peer-review-11-rocket-014.md) (`b95cb0d`) |
| [015-3d-ns-partial-baffles-chugging.md](./entries/015-3d-ns-partial-baffles-chugging.md) | Full 3D Cylindrical Compressible Navier–Stokes: Partial-Span Shroud-Ring Baffles, Mass-Conserving Cavities & Transverse$\to$Chugging$\to$$1L$ Cascade | ✅ | [Review #12](../reviews/peer-review-12-rocket-015.md) (`1d0fae2`) |
| [016-3d-feed-chugging-triband.md](./entries/016-3d-feed-chugging-triband.md) | Physical Crocco–Cheng Feed-System Chugging, Indirect Entropy–Chug Coupling & Tri-Band 3D Faceplate Audit | ✅ | [Review #13](../reviews/peer-review-13-rocket-016.md) (`9dee502`) |
| [017-3d-noslip-wakes-bell-quench.md](./entries/017-3d-noslip-wakes-bell-quench.md) | 3D Adiabatic No-Slip Baffle Wakes, Azimuthal Convergence, `1T1L` Port Basin & 5-Mode vs. $k=0$ Bell Audit | ✅ | [Review #14](../reviews/peer-review-14-rocket-017.md) (`d5f6e39`) |
| [018-3d-stokes-walls-k0-fold-noise.md](./entries/018-3d-stokes-walls-k0-fold-noise.md) | Stretched-Grid Outer-Wall Stokes Layers, Subcritical $k=0$ Fold, Radial Outer-Wall Quench & Stochastic Flip | ✅ | [Review #15](../reviews/peer-review-15-rocket-018.md) (`1f4afee`) |
| [019-3d-spray-arrhenius-bell.md](./entries/019-3d-spray-arrhenius-bell.md) | Conserved 3-Species 2-Step Finite-Rate Gas-Phase Kinetics in the 3D Transonic Bell: Axial Flame-Resolution, $k=0$ Scope & Stochastic Audit | ✅ | [Review #16](../reviews/peer-review-16-rocket-019.md) (`79303fb`) |
| [020-3d-two-phase-euler-euler.md](./entries/020-3d-two-phase-euler-euler.md) | True Dilute Two-Phase Euler–Euler Spray EOS, Finite-Stokes Droplet Drag, Slip-Velocity Runaway & Controlled Quench in the 3D Smooth-Bell Combustor | ✅ | [Review #17](../reviews/peer-review-17-rocket-020.md) (`54fbb2f`) |
| [021-3d-polydisperse-weber-breakup.md](./entries/021-3d-polydisperse-weber-breakup.md) | Polydisperse Multi-Bin Euler–Euler Spray, Deconfounded SMD Acoustic-Damping Fallacy & Limiter-/$d^2$-Law-Audited Weber Secondary Breakup | ✅ | [Review #18](../reviews/peer-review-18-rocket-021.md) (`3ef6192`) |
| [022-3d-nonisothermal-spray-preheating.md](./entries/022-3d-nonisothermal-spray-preheating.md) | Non-Isothermal 3D Euler–Euler Spray: Coupled Thermo-Viscous Marble Damping, Liquid-Loading vs. Preheating Decomposition & Supercritical $k = 0$ Chugging Trade-Off | ✅ | [Review #19](../reviews/peer-review-19-rocket-022.md) (`fb7c0a9`) |
| [023-3d-realgas-supercritical-eos.md](./entries/023-3d-realgas-supercritical-eos.md) | Real-Gas Supercritical Peng–Robinson EOS & Transcritical Widom-Line Thermoacoustics in the 3D Smooth-Bell Combustor | ✅ | [Review #20](../reviews/peer-review-20-rocket-023.md) (`8ad88d1`) |
| [024-3d-feed-accumulator-pogo.md](./entries/024-3d-feed-accumulator-pogo.md) | Passive & Active Feed-Line Accumulator (Pogo Suppressor) for Thermal-Preheating $k = 0$ Chugging & Stochastic Resonance | ✅ | [Review #21](../reviews/peer-review-21-rocket-024.md) (`ea99bfb`) |
| [025-3d-multisp-pr-wall-liner.md](./entries/025-3d-multisp-pr-wall-liner.md) | Binary Multi-Species Supercritical Peng–Robinson (LOX–CH4) Mixing Rules, Radial Fuel-Film Stratification & Conserved Distributed Outer-Wall Acoustic Liners | ✅ | [Review #22](../reviews/peer-review-22-rocket-025.md) (*pending*) |
