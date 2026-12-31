# hjbkfe-rs

Continuous-time household HJB and KFE solvers in Rust. The dependency-free core computes stationary policies, propagates nonlinear shocks along a supplied path, and builds a reduced linear model for aggregate risk.

## Run locally

```sh
cargo run --release --bin hjbkfe -- 100
cargo run --release --bin hjbkfe -- 50 12
scripts/verify.sh
```

The arguments count liquid and illiquid grid nodes. One illiquid node disables the second asset. The CLI prints total probability and stationary means. The local gate requires Rust with rustfmt and Clippy, Clang, and uv for Python and SciPy.

## Library

Use the workspace package `hjbkfe-core`. The example treats the income change as a surprise followed by an anticipated return to baseline. All parameter choices illustrate the API and carry no empirical calibration.

```rust
use hjbkfe_core::{Model, Result};

fn main() -> Result<()> {
    let m = Model { nb: 50, na: 12, ..Model::default() };
    let ss = m.stationary()?;
    let transfer = Model { income: [0.66, 1.46], ..m };
    let path = [(transfer, 0.25), (m, 0.5)];
    let steps = m.transition(&ss.mass, &path, &ss.value)?;
    let liquid: Vec<_> = (0..m.size()).map(|i| m.assets(i).0).collect();
    let reduced = m.reduce(&ss, std::slice::from_ref(&liquid), 4, [6, 3], 0.3,
        |dm, z| Model { liquid: m.liquid - 0.001 * dm[0] + z, ..m })?;
    let h = reduced.observation(&liquid)?;
    let filter = reduced.discretize(0.25)?;
    println!("intervals={} states={} loadings={}", steps.len(), filter.transition.len(), h.len());
    Ok(())
}
```

Call `filter.log_likelihood(&observations, &h, sigma, noise)` for a series of deviations from the steady-state mean. `fit_sigma(&observations, &h, noise, upper)` estimates the shock diffusion scale on a bounded interval by ternary search, assuming a unimodal objective. Noise is a standard deviation. The initial state is known and zero.

## Numerical model

The grid runs fastest over liquid wealth $b$, then illiquid wealth $a$, then two Poisson income states. Arrays contain probability masses. With consumption $c$ and deposit $d$,

$$
\dot b=y+r_b b-c-d-\chi_0|d|-\frac{\chi_1 d^2}{2\max(a,a_0)},
\qquad \dot a=r_a a+d.
$$

- **Households.** Howard iteration solves $\rho V=\max_{c,d}\{u(c)+A(c,d)V\}$ with normalized CRRA utility and its log limit. Upwind rates are absolute drift divided by grid spacing. The optimizer compares drift directions, applies a soft threshold for deposits, and solves for the shadow price by bisection at zero liquid drift. Boundary controls must point inward or be tangent.
- **Distribution.** The same generator supplies $A^T g=0$ with unit mass. Symmetric Gauss-Seidel sweeps solve the shifted systems. Stationary adjoint sweeps normalize mass. Nonlinear paths solve $[(\rho+1/\Delta t)I-A_t]V_t=u_t+V_{t+1}/\Delta t$ backward and $(I-\Delta t A_t^T)g_{t+1}=g_t$ forward. Each returned step pairs beginning-of-interval policy and value with ending mass.
- **Aggregate risk.** Reorthogonalized block Arnoldi spans centered observation vectors and their successive images under $A$. Value directions are tensor products of linear spline hats, separated by income. Central directional differences project the optimized equations without forming a full Jacobian. A matrix-sign stable projector determines value feedback on distribution coordinates and one mean-reverting shock. Implicit Euler discretization feeds a scalar-observation Gaussian Kalman filter.

Method references include [Moll’s continuous-time numerical codes](https://benjaminmoll.com/codes/) and [Ahn et al., sections on distribution and value reduction](https://benjaminmoll.com/wp-content/uploads/2019/07/WIMM.pdf).

## Forward kernel benchmark

[Measured samples and versions](benchmarks/results.json) on Apple M5 Max. Each timing covers 1,000 explicit KFE updates over 8,192 states, starting from uniform mass with a solved one-asset policy and a step of 0.9 divided by the maximum exit rate. Each implementation runs one warmup and nine timed trials in process.

| Implementation | Median (ms) | Median divided by Rust |
|---|---:|---:|
| Rust release | 3.798125 | 1.000× |
| Clang -O3 | 3.731000 | 0.982× |
| SciPy CSR | 12.788542 | 3.367× |

All three yield the integer checksum `3570804212786146`, the sum of one-based indices times masses rounded to trillionths. The gate also compares unrounded vectors and independently solves the default one-asset stationary problem with SciPy. Timing excludes policy solution, matrix preparation, file I/O and process startup. The implicit transition solver has a different cost profile.

## Limits

Uniform finite grids truncate wealth. Check grid and time-step convergence for each calibration. Stationary iteration assumes a unique invariant distribution. A supplied price or income path determines nonlinear household responses. Market clearing and the monetary or fiscal rule belong in the caller’s model. Local reduction depends on moment selection, spline resolution and differentiability near policy switches. Check sensitivity before estimation. This implementation has no published-calibration replication or end-to-end performance claim.

MIT license.
