# Codebase ledger

## Module map

| Path | Responsibility |
|---|---|
| `crates/hjbkfe-core/src/lib.rs` | Rectangular grid, two-state Markov switching, CRRA control, implicit policy evaluation, stationary adjoint and nonlinear transitions |
| `crates/hjbkfe-core/src/reduction.rs` | Centered block Krylov and linear spline bases, projected derivatives, stable invariant graph, Kalman likelihood and diffusion-scale fit |
| `crates/hjbkfe-core/src/stencil.rs` | CFL-checked explicit one-asset forward update with two padded mass buffers |
| `crates/hjbkfe-cli/src` | Stationary CLI and in-process benchmark |
| `benchmarks` | Clang reference, independent SciPy stationary solve, shared forward coefficients and timing receipts |

## Verified 2026-12-30

- `scripts/verify.sh` exited 0 on macOS arm64. Formatting, Clippy with warnings denied, locked release build, five release tests, independent parity, benchmark regeneration and absence of hosted workflows passed.
- Both grids passed checks for inward controls, household resource balances, HJB and KFE residuals, unit mass, nonnegativity, income shares and the adjoint identity. Nonlinear paths satisfied both implicit interval equations.
- Resolved a boundary failure where an intermediate nonpositive backward slope forced zero liquid drift. A feasible withdrawal now allows policy evaluation to restore monotonicity. Convergence requires positive liquid slopes. The two-asset control test compares the optimized Hamiltonian against feasible perturbations at every node.
- Reduction checks cover orthonormal zero-mass directions, shock transmission and the analytical one-observation Gaussian likelihood and scale optimum. The README example compiled and ran with release LTO.
- [Raw benchmark receipt](../benchmarks/results.json) includes all nine timed samples per implementation. Floating-point evaluation order can differ. The gate compares full vectors with relative tolerance 1e-12 and absolute tolerance 1e-16, then requires identical integer checksums at 1e-12 mass resolution.
- Method provenance checked against [Ahn et al.](https://benjaminmoll.com/wp-content/uploads/2019/07/WIMM.pdf) and [Moll’s code index](https://benjaminmoll.com/codes/). External calibration replication remains unverified. The nonlinear path API takes prices as inputs.
