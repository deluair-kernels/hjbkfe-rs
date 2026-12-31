# hjbkfe-rs

Solve continuous-time household saving and portfolio problems on a finite grid. The Rust library computes stationary policies and distributions, solves nonlinear transitions along supplied prices, and reduces the system for aggregate-risk likelihoods. The CLI also reads the [monthly US federal funds rate](data/MANIFEST.md).

## Run locally

```sh
cargo build --release --locked
target/release/hjbkfe 100
target/release/hjbkfe 50 12
target/release/hjbkfe rates data/FEDFUNDS.csv
target/release/hjbkfe estimate data/FEDFUNDS.csv 128
target/release/hjbkfe estimate data/FEDFUNDS.csv 40 6
./scripts/verify.sh
```

Grid arguments count liquid and illiquid nodes. One illiquid node disables the second asset. The stationary command prints probability and means. `rates` prints an AR(1) fit and slope standard errors. `estimate` adds the reduced transition matrix, observation loadings, fitted diffusion scale, stationary residuals and, for complete histories, a nonlinear scenario.

Use CSV headers `observation_date,FEDFUNDS` or a JSON array of objects with those keys. Dates must increase strictly and use `YYYY-MM-01`. Rates are in percent. Empty fields, `.`, `NA`, `N/A`, `NaN`, JSON null and skipped months create missing slots. The filter predicts through them. The regression uses consecutive observed pairs and keeps calendar distances for HAC. A nonlinear price path requires all months. The CLI requires enough data for a 12-lag covariance and multiple year clusters. It rejects rank-deficient designs and singular leverage corrections.

## US rate history

The [Board of Governors H.15 series via FRED](https://fred.stlouisfed.org/series/FEDFUNDS) contains monthly averages of daily figures, without seasonal adjustment. These statistics use the [committed observations](data/FEDFUNDS.csv) at equal monthly weights.

| Statistic | Result | Period |
|---|---:|---|
| Observations | 869 | July 1954 through November 2026 |
| Mean | 4.592232% | Full sample |
| Median | 4.24% | Full sample |
| Lowest monthly average | 0.05% | April and May 2020 |
| Highest monthly average | 19.10% | June 1981 |

The lag coefficient is **0.990153** across 868 consecutive pairs. The intercept is 0.048777 percentage points. The SVD fit uses an intercept and one lag. Inference on the slope depends on how the covariance treats serial dependence.

| Slope standard errors | Estimate |
|---|---:|
| HC0 / HC1 / HC2 / HC3 | 0.012131 / 0.012145 / 0.012219 / 0.012307 |
| CRV1 / CRV2 / CRV3, 73 calendar years | 0.008361 / 0.008964 / 0.009639 |
| Bartlett HAC, 12 lags | 0.008424 |
| Year bootstrap, 999 draws | 0.008420 |

CRV1 uses the degrees-of-freedom adjustment. CRV2 and CRV3 use inverse square-root and inverse cluster residual leverage, respectively, with the CRV3 factor `(G-1)/G`. The bootstrap resamples years of lag-response pairs by response date with replacement (xorshift64 seed `20261230`). These errors describe the auxiliary regression only.

### Conditional household responses

The nonlinear experiment adds each month's deviation from the sample mean, divided by 100, to the baseline annual liquid rate of 0.02. Households learn the entire path at the start. Initial mass and terminal continuation values come from the baseline stationary solution. Wealth is in model units.

| Grid per income state | Initial mean liquid wealth | Final mean liquid wealth | Fitted diffusion scale | Log likelihood |
|---|---:|---:|---:|---:|
| 128 liquid | 0.994957 | 0.646048 | 0.017130 | 3369.208790 |
| 40 liquid × 6 illiquid | 0.822140 | 0.460054 | 0.017130 | 3369.213451 |

The final two columns use a separate local stochastic model. The observed annual rate deviation in decimal units equals the shock minus 0.001 times the mean liquid wealth deviation, plus Gaussian noise with standard deviation 0.001. Monthly implicit Euler maps the AR slope φ to annual mean reversion `12(1/φ - 1)`. The diffusion scale is in decimal rate units per square root of a year. The fit holds that reversion, measurement noise and household parameters fixed. It starts at zero deviations and uses four Krylov levels and six liquid spline knots, plus three illiquid knots for the second grid. All inputs and unrounded results are in the [receipt](benchmarks/results.json) and [model defaults](crates/hjbkfe-core/src/lib.rs).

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

Call `filter.log_likelihood(&observations, &h, sigma, noise)` for a series of deviations from the steady-state mean. `fit_sigma(&observations, &h, noise, upper)` estimates the shock diffusion scale on a bounded interval using a 33-point scan and golden-section refinement around the best grid point. The empirical command searches [0, 0.2]. A narrow secondary peak can be missed. Noise is a standard deviation. The initial state is known and zero.

## Numerical model

The grid runs fastest over liquid wealth $b$, then illiquid wealth $a$, then two Poisson income states. Arrays contain probability masses. With consumption $c$ and deposit $d$,

$$
\dot b=y+r_b b-c-d-\chi_0|d|-\frac{\chi_1 d^2}{2\max(a,a_0)},
\qquad \dot a=r_a a+d.
$$

- **Households.** Howard iteration solves $\rho V=\max_{c,d}\{u(c)+A(c,d)V\}$ with normalized CRRA utility and its log limit. Upwind rates are absolute drift divided by grid spacing. The optimizer compares drift directions, applies a soft threshold for deposits, and solves for the shadow price by bisection at zero liquid drift. Boundary controls must point inward or be tangent.
- **Distribution.** The same generator supplies $A^T g=0$ with unit mass. For positive shifts with one asset, block elimination proceeds simultaneously from both wealth boundaries to a central pivot. Each block couples the two income states. Symmetric Gauss-Seidel sweeps solve the two-asset systems and the stationary adjoints. Stationary sweeps normalize mass. Nonlinear paths solve $[(\rho+1/\Delta t)I-A_t]V_t=u_t+V_{t+1}/\Delta t$ backward and $(I-\Delta t A_t^T)g_{t+1}=g_t$ forward. Each returned step pairs beginning-of-interval policy and value with ending mass.
- **Aggregate risk.** Reorthogonalized block Arnoldi spans centered observation vectors and their successive images under $A$. Value directions are tensor products of linear spline hats, separated by income. Central directional differences project the optimized equations without forming a full Jacobian. A matrix-sign stable projector determines value feedback on distribution coordinates and one mean-reverting shock. Implicit Euler discretization feeds a scalar-observation Gaussian Kalman filter.

Method references include [Moll’s continuous-time numerical codes](https://benjaminmoll.com/codes/) and [Ahn et al., sections on distribution and value reduction](https://benjaminmoll.com/wp-content/uploads/2019/07/WIMM.pdf).

## Same-host implicit KFE benchmark

The [receipt](benchmarks/results.json) records native compiler flags, hardware, versions, the data digest and all nine samples after one warmup per engine. The measured run used an Apple M5 Max. Rscript was absent from PATH.

<!-- timings -->
| Engine | Median (ms) | Time / Rust | Checksum | Absolute checksum difference | Max absolute mass difference |
|---|---:|---:|---:|---:|---:|
| Rust release | 0.425250 | 1.000× | 256.72692536873836 | 0.0 | 0.0 |
| Clang -O3 -mcpu=native | 0.722000 | 1.698× | 256.7269253687384 | 5.684341886080802e-14 | 1.0408340855860843e-17 |
| SciPy solve_banded | 11.760292 | 27.655× | 256.72692536873814 | 2.2737367544323206e-13 | 3.885780586188048e-16 |
<!-- /timings -->

Each trial solves and stores 869 successive implicit systems over 256 states, or **222,464 state-months**. Every month has a policy from the nonlinear backward solve. There are 869 distinct calendar observations. The count of state-months measures computational work.

Rust uses two-sided block elimination and reuses scratch memory. Clang uses a one-sided block Thomas solve with the same zero-flow shortcut. SciPy uses `solve_banded((2, 2), ...)` with interleaved income states. Each engine factors the preassembled operators inside its timer. Timings exclude startup, file I/O, HJB solution, layout conversion, checksums and likelihood estimation. The ratios compare these implementations on this kernel alone.

The checksum sums each monthly mass times its one-based income-major state index divided by 256. The local gate compares every mass and the checksum with absolute tolerance `1e-10`. It also checks the backward and forward equations from raw prices, a separate SciPy stationary solve, NumPy regression and covariance estimates, and an independent Kalman recursion with the Joseph covariance update.

Verification requires Rust with rustfmt and Clippy, Clang with native CPU support, and Python 3.11+ with NumPy and SciPy. It uses `/tmp/sota-venv/bin/python` when available and otherwise `python3`. The script regenerates the receipt and timing table locally.

## Limits

Uniform finite grids truncate wealth. Check grid and time-step convergence for each calibration. Stationary iteration assumes a unique invariant distribution. A supplied price or income path determines nonlinear household responses. Market clearing and the monetary or fiscal rule belong in the caller’s model. Local reduction depends on moment selection, spline resolution and differentiability near policy switches. Check sensitivity before estimation. The two grids differ in resolution as well as asset choice. The scenario is a conditional experiment with a nominal rate proxy. The single-series fit cannot identify a full HANK model. Published calibrations and general-equilibrium aggregate paths have not been replicated.

MIT license.
