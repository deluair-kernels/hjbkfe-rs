//! Local aggregate dynamics in orthonormal value and distribution coordinates.
use crate::{Model, Result, Solution};
type Matrix = Vec<Vec<f64>>;
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn zeros(m: usize, n: usize) -> Matrix {
    vec![vec![0.; n]; m]
}
fn eye(n: usize) -> Matrix {
    let mut a = zeros(n, n);
    for (i, r) in a.iter_mut().enumerate() {
        r[i] = 1.
    }
    a
}
fn mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Matrix {
    let mut c = zeros(a.len(), b[0].len());
    for (row, out) in a.iter().zip(&mut c) {
        for (x, r) in row.iter().zip(b) {
            for (y, z) in out.iter_mut().zip(r) {
                *y += x * z
            }
        }
    }
    c
}
fn inverse(mut a: Matrix) -> Result<Matrix> {
    let n = a.len();
    let mut b = eye(n);
    for i in 0..n {
        let k = (i..n)
            .max_by(|&j, &k| a[j][i].abs().total_cmp(&a[k][i].abs()))
            .unwrap();
        a.swap(i, k);
        b.swap(i, k);
        let pivot = a[i][i];
        if !pivot.is_finite() || pivot.abs() < 1e-13 {
            return Err("singular reduced system");
        }
        for j in 0..n {
            a[i][j] /= pivot;
            b[i][j] /= pivot
        }
        for k in 0..n {
            if k != i {
                let t = a[k][i];
                for j in 0..n {
                    a[k][j] -= t * a[i][j];
                    b[k][j] -= t * b[i][j]
                }
            }
        }
    }
    Ok(b)
}
fn append(q: &mut Matrix, mut v: Vec<f64>, center: bool) {
    let norm = dot(&v, &v).sqrt();
    for _ in 0..2 {
        if center {
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            for x in &mut v {
                *x -= mean
            }
        }
        for u in q.iter() {
            let w = dot(&v, u);
            for (x, y) in v.iter_mut().zip(u) {
                *x -= w * y
            }
        }
    }
    let length = dot(&v, &v).sqrt();
    if length > norm * 1e-11 {
        for x in &mut v {
            *x /= length
        }
        q.push(v)
    }
}
fn hat(i: usize, n: usize, k: usize, count: usize) -> f64 {
    if n == 1 {
        return 1.;
    }
    (1. - (i as f64 * (count - 1) as f64 / (n - 1) as f64 - k as f64).abs()).max(0.)
}

#[derive(Clone, Debug)]
pub struct Reduced {
    pub distribution: Matrix,
    pub splines: Matrix,
    /// Maps distribution coordinates and the shock to spline coefficients.
    pub feedback: Matrix,
    /// Continuous-time drift of the reduced state, shock last.
    pub drift: Matrix,
}
impl Model {
    /// Moment vectors are in grid order. Closure receives moment deviations and shock.
    pub fn reduce<F: Fn(&[f64], f64) -> Model>(
        &self,
        ss: &Solution,
        moments: &[Vec<f64>],
        depth: usize,
        knots: [usize; 2],
        reversion: f64,
        closure: F,
    ) -> Result<Reduced> {
        self.validate()?;
        let n = self.size();
        if ss.mass.len() != n
            || ss.value.len() != n
            || ss.policy.rows.len() != n
            || moments.is_empty()
            || moments
                .iter()
                .any(|v| v.len() != n || v.iter().any(|x| !x.is_finite()))
            || depth == 0
            || !(2..=self.nb).contains(&knots[0])
            || !(self.na.min(2)..=self.na).contains(&knots[1])
            || reversion <= 0.
            || !reversion.is_finite()
        {
            return Err("invalid reduction inputs");
        }
        let diagnostics = self.diagnostics(ss)?;
        if diagnostics.hjb > 1e-8 || diagnostics.kfe > 1e-9 || diagnostics.mass_error > 1e-9 {
            return Err("reduction requires stationary solution");
        }
        let mut q = vec![];
        for m in moments {
            append(&mut q, m.clone(), true)
        }
        if q.is_empty() {
            return Err("constant moments");
        }
        let mut start = 0;
        for _ in 1..depth {
            let end = q.len();
            if start == end {
                break;
            }
            for j in start..end {
                let mut v = vec![0.; n];
                self.apply(&ss.policy.rows, &q[j], &mut v, false);
                append(&mut q, v, true)
            }
            start = end
        }
        let mut b = vec![];
        for z in 0..2 {
            for a in 0..knots[1] {
                for l in 0..knots[0] {
                    let mut v = vec![0.; n];
                    for i in 0..n / 2 {
                        v[i + z * n / 2] = hat(i % self.nb, self.nb, l, knots[0])
                            * hat(i / self.nb, self.na, a, knots[1])
                    }
                    append(&mut b, v, false)
                }
            }
        }
        let p = b.len();
        let r = q.len() + 1;
        let dim = p + r;
        let mut jac = zeros(dim, dim);
        let base = closure(&vec![0.; moments.len()], 0.);
        if base != *self {
            return Err("closure must reproduce baseline");
        }
        // Directional differences of the optimized HJB and the adjoint, without an n by n Jacobian.
        for col in 0..dim {
            let mut v = ss.value.clone();
            let mut g = ss.mass.clone();
            let mut pol = self.empty_policy();
            let mut dv = vec![0.; n];
            let mut dg = dv.clone();
            let eps = 1e-6;
            for h in [-eps, eps] {
                let mut dm = vec![0.; moments.len()];
                if col < p {
                    for i in 0..n {
                        v[i] = ss.value[i] + h * b[col][i]
                    }
                } else if col + 1 < dim {
                    let u = &q[col - p];
                    for i in 0..n {
                        g[i] = ss.mass[i] + h * u[i]
                    }
                    for (x, m) in dm.iter_mut().zip(moments) {
                        *x = h * dot(m, u)
                    }
                }
                let z = if col + 1 == dim { h } else { 0. };
                let m = closure(&dm, z);
                m.validate()?;
                if (m.nb, m.na, m.b_min, m.b_max, m.a_max)
                    != (self.nb, self.na, self.b_min, self.b_max, self.a_max)
                {
                    return Err("closure changed grid");
                }
                m.improve(&v, &mut pol)?;
                m.apply(&pol.rows, &v, &mut dv, false);
                m.apply(&pol.rows, &g, &mut dg, true);
                for i in 0..n {
                    dv[i] = m.rho * v[i] - pol.utility[i] - dv[i]
                }
                for (i, u) in b.iter().enumerate() {
                    jac[i][col] += dot(u, &dv) / (2. * h)
                }
                for (i, u) in q.iter().enumerate() {
                    jac[p + i][col] += dot(u, &dg) / (2. * h)
                }
            }
        }
        jac[dim - 1][dim - 1] = -reversion;
        let (feedback, drift) = stable_graph(&jac, p)?;
        Ok(Reduced {
            distribution: q,
            splines: b,
            feedback,
            drift,
        })
    }
}

// The stable spectral projector is (I - sign(J))/2.
fn stable_graph(j: &Matrix, p: usize) -> Result<(Matrix, Matrix)> {
    let n = j.len();
    let mut sign = j.clone();
    for _ in 0..80 {
        let inv = inverse(sign.clone())?;
        let mut change = 0_f64;
        for i in 0..n {
            for k in 0..n {
                let delta = (inv[i][k] - sign[i][k]) * 0.5;
                change = change.max(delta.abs());
                sign[i][k] += delta
            }
        }
        if change < 1e-11 {
            let mut proj = eye(n);
            for i in 0..n {
                for k in 0..n {
                    proj[i][k] = (proj[i][k] - sign[i][k]) * 0.5
                }
            }
            let trace = (0..n).map(|i| proj[i][i]).sum::<f64>();
            if (trace - (n - p) as f64).abs() > 1e-6 {
                return Err("incorrect stable dimension");
            }
            let slice =
                |rows: &[Vec<f64>]| -> Matrix { rows.iter().map(|v| v[p..].to_vec()).collect() };
            let f = mul(&slice(&proj[..p]), &inverse(slice(&proj[p..]))?);
            let mut graph = f.clone();
            graph.extend(eye(n - p));
            let product = mul(j, &graph);
            let d = product[p..].to_vec();
            let check = mul(&graph, &d);
            for (a, b) in product.iter().flatten().zip(check.iter().flatten()) {
                if !a.is_finite() || !b.is_finite() || (a - b).abs() > 1e-7 * (1. + a.abs()) {
                    return Err("unstable invariant graph");
                }
            }
            return Ok((f, d));
        }
    }
    Err("matrix sign iteration limit")
}

impl Reduced {
    /// Load a fixed household statistic on distribution coordinates.
    pub fn observation(&self, weights: &[f64]) -> Result<Vec<f64>> {
        if self.distribution.is_empty()
            || weights.len() != self.distribution[0].len()
            || weights.iter().any(|x| !x.is_finite())
        {
            return Err("observation length");
        }
        let mut h: Vec<_> = self.distribution.iter().map(|q| dot(weights, q)).collect();
        h.push(0.);
        Ok(h)
    }
    pub fn discretize(&self, dt: f64) -> Result<Filter> {
        if !dt.is_finite() || dt <= 0. {
            return Err("invalid step");
        }
        let mut a = eye(self.drift.len());
        for (x, y) in a.iter_mut().flatten().zip(self.drift.iter().flatten()) {
            *x -= dt * y
        }
        Ok(Filter {
            transition: inverse(a)?,
            dt,
        })
    }
}
pub struct Filter {
    pub transition: Matrix,
    dt: f64,
}
impl Filter {
    /// Gaussian likelihood, known zero initial deviations, independent observation errors.
    pub fn log_likelihood(&self, data: &[f64], h: &[f64], sigma: f64, noise: f64) -> Result<f64> {
        let t = &self.transition;
        let n = t.len();
        if data.iter().all(|y| y.is_nan())
            || data.iter().any(|y| y.is_infinite())
            || t.iter().any(|r| r.len() != n)
            || n == 0
            || h.len() != n
            || sigma < 0.
            || noise <= 0.
            || ![sigma, noise].iter().chain(h).all(|x| x.is_finite())
        {
            return Err("invalid likelihood input");
        }
        let mut x = vec![0.; n];
        let mut cov = zeros(n, n);
        let mut tmp = zeros(n, n);
        let mut pred = x.clone();
        let mut ph = x.clone();
        let mut ll = 0.;
        for y in data {
            for i in 0..n {
                pred[i] = dot(&t[i], &x);
                for j in 0..n {
                    tmp[i][j] = dot(&t[i], &cov[j])
                }
            }
            for i in 0..n {
                for j in 0..=i {
                    let a =
                        dot(&tmp[i], &t[j]) + self.dt * sigma * sigma * t[i][n - 1] * t[j][n - 1];
                    cov[i][j] = a;
                    cov[j][i] = a;
                }
            }
            if y.is_nan() {
                std::mem::swap(&mut x, &mut pred);
                continue;
            }
            for i in 0..n {
                ph[i] = dot(&cov[i], h);
            }
            let s = dot(&ph, h) + noise * noise;
            let e = y - dot(h, &pred);
            if s <= 0. || !s.is_finite() {
                return Err("invalid innovation variance");
            }
            ll -= 0.5 * (std::f64::consts::TAU.ln() + s.ln() + e * e / s);
            for i in 0..n {
                x[i] = pred[i] + ph[i] * e / s;
                for j in 0..=i {
                    let a = cov[i][j] - ph[i] * ph[j] / s;
                    cov[i][j] = a;
                    cov[j][i] = a;
                }
            }
        }
        if !ll.is_finite() {
            return Err("nonfinite likelihood");
        }
        Ok(ll)
    }
    /// Bounded maximum likelihood for the aggregate diffusion scale.
    pub fn fit_sigma(&self, data: &[f64], h: &[f64], noise: f64, upper: f64) -> Result<(f64, f64)> {
        if !upper.is_finite() || upper <= 0. {
            return Err("invalid bound");
        }
        let eval = |x| self.log_likelihood(data, h, x, noise);
        let mut best = (0., eval(0.)?);
        let grid = upper / 32.;
        for i in 1..=32 {
            let x = grid * i as f64;
            let y = eval(x)?;
            if y > best.1 {
                best = (x, y);
            }
        }
        let (mut lo, mut hi) = ((best.0 - grid).max(0.), (best.0 + grid).min(upper));
        let tau = (5_f64.sqrt() - 1.) / 2.;
        let (mut l, mut r) = (hi - tau * (hi - lo), lo + tau * (hi - lo));
        let (mut a, mut b) = (eval(l)?, eval(r)?);
        for _ in 0..48 {
            if a > b {
                hi = r;
                r = l;
                b = a;
                l = hi - tau * (hi - lo);
                a = eval(l)?;
            } else {
                lo = l;
                l = r;
                a = b;
                r = lo + tau * (hi - lo);
                b = eval(r)?;
            }
        }
        for candidate in [(l, a), (r, b)] {
            if candidate.1 > best.1 {
                best = candidate;
            }
        }
        Ok(best)
    }
}
