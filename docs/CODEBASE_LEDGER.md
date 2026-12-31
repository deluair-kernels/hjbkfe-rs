# Codebase ledger

## Module map

| Path | Responsibility |
|---|---|
| `crates/hjbkfe-core/src/lib.rs` | Rectangular grid, two-state Markov switching, CRRA control, implicit policy evaluation, stationary adjoint and nonlinear transitions |
| `crates/hjbkfe-core/src/liquid.rs` | Two-sided block elimination for positive shifts on one-asset grids |
| `crates/hjbkfe-core/src/empirical.rs` | Dated monthly inputs, SVD persistence regression, covariance estimates and nonlinear rate path |
| `crates/hjbkfe-core/src/reduction.rs` | Centered block Krylov and linear spline bases, projected derivatives, stable invariant graph, Kalman likelihood and diffusion-scale fit |
| `crates/hjbkfe-core/src/stencil.rs` | CFL-checked explicit one-asset forward update with two padded mass buffers |
| `crates/hjbkfe-cli/src` | Stationary, rates and estimate commands plus the in-process implicit KFE benchmark |
| `benchmarks` | Clang block solver, SciPy sparse and banded solves, NumPy inference checks and timing receipt |

## Verified 2026-12-31

- Replaced the uniform-mass explicit timing exercise with the full [FEDFUNDS history](../data/MANIFEST.md). One annual percentage point maps to 0.01 in model rates. Monthly price deviations are centered on the observed sample mean. Initial mass and terminal values use the stationary baseline. The nonlinear path assumes perfect foresight after the initial surprise.
- `scripts/verify.sh` passed on macOS arm64 with native release builds, five release tests and nine timed samples per engine. The [receipt](../benchmarks/results.json) records all timings, hardware, toolchains, full-precision estimates and maximum absolute errors. The README table is regenerated from that file. Rscript was absent from PATH. No hosted workflows or tracked runner files were found.
- One asset uses independent elimination chains from the two boundaries, a central block solve and outward substitution. The C reference eliminates left to right. SciPy interleaves income states for a five-diagonal solve. All include factorization. Every one of the 222,464 state-month masses and the weighted checksum agreed within absolute tolerance 1e-10. Policy construction is outside the timer.
- Independent checks reconstruct the monthly HJB and KFE from value slopes and rates, compare a sparse SciPy stationary solution, and check mass and implicit residuals on both grids. The README library example compiled and ran with fat LTO. Additional stationary smoke checks covered two nodes, odd grid sizes and 4,096 nodes.
- Reduced dynamics now reject an inconsistent stationary generator or excessive residuals. The filter mirrors its covariance triangles, predicts through unobserved months and brackets the diffusion scale before refinement. A NumPy Joseph-form recursion checked both fits and a history with a skipped month and two masked observations.
- NumPy independently reproduced the slope, intercept, HC0–HC3, year CRV1–CRV3, Bartlett HAC and year bootstrap errors. The constant-rate subset at 0.09 percent was rejected by the rank check. Rates in the source are nominal. The closure, measurement noise and household parameters remain assumptions. The likelihood checks condition on Rust's projected transition and loading.
- Resolved acceptance of an unbracketed binding control and added finite checks for derived grid widths, cash flows, time-step reciprocals and Bellman residuals. A failed binding search excludes that candidate only.

### Open limits as of 2026-12-31

- High for structural interpretation. No external calibration replication, endogenous general-equilibrium price path or joint structural inference. The CLI estimates one scale conditional on an auxiliary AR fit.
- Medium for numerical extrapolation. Grid refinement, differentiability at policy switches and uniqueness of stationary mass require calibration-specific work. Robust covariance options cover the AR slope only.
- The [manifest](../data/MANIFEST.md) identifies the exact staged bytes and matching release. An ALFRED vintage identifier was unavailable.

## Historical checks on 2026-12-30

- `scripts/verify.sh` exited 0 on macOS arm64. Formatting, Clippy with warnings denied, locked release build, five release tests, independent parity, benchmark regeneration and absence of hosted workflows passed.
- Both grids passed checks for inward controls, household resource balances, HJB and KFE residuals, unit mass, nonnegativity, income shares and the adjoint identity. Nonlinear paths satisfied both implicit interval equations.
- Resolved a boundary failure where an intermediate nonpositive backward slope forced zero liquid drift. A feasible withdrawal now allows policy evaluation to restore monotonicity. Convergence requires positive liquid slopes. The two-asset control test compares the optimized Hamiltonian against feasible perturbations at every node.
- Reduction checks cover orthonormal zero-mass directions, shock transmission and the analytical one-observation Gaussian likelihood and scale optimum. The README example compiled and ran with release LTO.
- The original explicit stencil benchmark checked rounded integer checksums and forward vectors. The implicit historical benchmark superseded that timing gate on 2026-12-31.
- Method provenance checked against [Ahn et al.](https://benjaminmoll.com/wp-content/uploads/2019/07/WIMM.pdf) and [Moll’s code index](https://benjaminmoll.com/codes/). External calibration replication remains unverified. The nonlinear path API takes prices as inputs.
