//! Continuous-time household problems on rectangular grids.
pub mod empirical;
pub mod liquid;
pub mod reduction;
pub mod stencil;
use liquid::LiquidSystem;
pub type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Model {
    pub nb: usize,
    pub na: usize,
    pub b_min: f64,
    pub b_max: f64,
    pub a_max: f64,
    pub income: [f64; 2],
    pub switch: [f64; 2],
    pub rho: f64,
    pub gamma: f64,
    pub liquid: f64,
    pub illiquid: f64,
    pub linear: f64,
    pub quadratic: f64,
    pub floor: f64,
}
impl Default for Model {
    fn default() -> Self {
        Self {
            nb: 100,
            na: 1,
            b_min: -0.5,
            b_max: 12.,
            a_max: 20.,
            income: [0.6, 1.4],
            switch: [0.3, 0.4],
            rho: 0.05,
            gamma: 2.,
            liquid: 0.02,
            illiquid: 0.045,
            linear: 0.03,
            quadratic: 3.,
            floor: 0.5,
        }
    }
}
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Row {
    pub down: f64,
    pub up: f64,
    pub sell: f64,
    pub buy: f64,
    pub switch: f64,
}
impl Row {
    pub fn exit(self) -> f64 {
        self.down + self.up + self.sell + self.buy + self.switch
    }
}
#[derive(Clone, Debug)]
pub struct Policy {
    pub rows: Vec<Row>,
    pub consumption: Vec<f64>,
    pub deposits: Vec<f64>,
    utility: Vec<f64>,
}
#[derive(Clone, Debug)]
pub struct Solution {
    pub value: Vec<f64>,
    pub policy: Policy,
    pub mass: Vec<f64>,
}
#[derive(Debug, serde::Serialize)]
pub struct Diagnostics {
    pub hjb: f64,
    pub kfe: f64,
    pub mass_error: f64,
}
impl Model {
    /// Re-optimize the supplied value and check stationarity on this exact grid.
    pub fn diagnostics(&self, s: &Solution) -> Result<Diagnostics> {
        self.validate()?;
        let n = self.size();
        if s.value.len() != n
            || s.mass.len() != n
            || s.policy.rows.len() != n
            || s.mass.iter().any(|x| !x.is_finite() || *x < 0.)
            || s.value.iter().any(|x| !x.is_finite())
        {
            return Err("invalid stationary vectors");
        }
        let mut p = self.empty_policy();
        self.improve(&s.value, &mut p)?;
        let mut tmp = vec![0.; n];
        self.apply(&p.rows, &s.value, &mut tmp, false);
        let mut hjb = 0_f64;
        for (i, av) in tmp.iter().enumerate() {
            let e = (self.rho * s.value[i] - p.utility[i] - av).abs();
            if !e.is_finite() || p.rows[i] != s.policy.rows[i] {
                return Err("invalid stationary policy");
            }
            hjb = hjb.max(e);
        }
        self.apply(&p.rows, &s.mass, &mut tmp, true);
        if tmp.iter().any(|x| !x.is_finite()) {
            return Err("invalid stationary mass");
        }
        Ok(Diagnostics {
            hjb,
            kfe: tmp.iter().fold(0_f64, |a, x| a.max(x.abs())),
            mass_error: (s.mass.iter().sum::<f64>() - 1.).abs(),
        })
    }

    pub fn size(&self) -> usize {
        2 * self.nb * self.na
    }
    fn db(&self) -> f64 {
        (self.b_max - self.b_min) / (self.nb - 1) as f64
    }
    fn da(&self) -> f64 {
        if self.na == 1 {
            1.
        } else {
            self.a_max / (self.na - 1) as f64
        }
    }
    pub fn assets(&self, i: usize) -> (f64, f64) {
        (
            self.b_min + (i % self.nb) as f64 * self.db(),
            (i / self.nb % self.na) as f64 * self.da(),
        )
    }
    fn validate(&self) -> Result<()> {
        if self.nb < 2
            || self.na == 0
            || self
                .nb
                .checked_mul(self.na)
                .and_then(|n| n.checked_mul(2 * std::mem::size_of::<[f64; 10]>()))
                .filter(|&bytes| bytes <= isize::MAX as usize)
                .is_none()
            || ![
                self.b_min,
                self.b_max,
                self.a_max,
                self.rho,
                self.gamma,
                self.liquid,
                self.illiquid,
                self.linear,
                self.quadratic,
                self.floor,
                self.income[0],
                self.income[1],
                self.switch[0],
                self.switch[1],
            ]
            .iter()
            .all(|x| x.is_finite())
            || self.b_min >= self.b_max
            || self.a_max <= 0.
            || !self.db().is_finite()
            || self.db() <= 0.
            || self.da() <= 0.
            || !(self.illiquid * self.a_max).is_finite()
            || !(self.quadratic / self.floor).is_finite()
            || self.rho <= 0.
            || self.gamma <= 0.
            || self.linear < 0.
            || self.quadratic <= 0.
            || self.floor <= 0.
            || self.switch.iter().any(|x| *x <= 0.)
            || self.income.iter().any(|y| {
                [self.b_min, self.b_max].iter().any(|b| {
                    let cash = y + self.liquid * b;
                    cash <= 0. || !cash.is_finite()
                })
            })
        {
            return Err("invalid grid, preferences, rates or cash flow");
        }
        Ok(())
    }
    fn utility(&self, c: f64) -> f64 {
        if self.gamma == 1. {
            c.ln()
        } else {
            ((1. - self.gamma) * c.ln()).exp_m1() / (1. - self.gamma)
        }
    }
    fn edges(&self, i: usize, r: Row) -> [(usize, f64); 5] {
        let h = self.size() / 2;
        [
            (i.saturating_sub(1), r.down),
            ((i + 1).min(2 * h - 1), r.up),
            (i.saturating_sub(self.nb), r.sell),
            ((i + self.nb).min(2 * h - 1), r.buy),
            ((i + h) % (2 * h), r.switch),
        ]
    }
    pub fn apply(&self, rows: &[Row], x: &[f64], out: &mut [f64], transpose: bool) {
        assert_eq!(
            (rows.len(), x.len(), out.len()),
            (self.size(), self.size(), self.size())
        );
        out.fill(0.);
        for (i, &r) in rows.iter().enumerate() {
            for (j, k) in self.edges(i, r) {
                if transpose {
                    out[j] += k * x[i];
                    out[i] -= k * x[i]
                } else {
                    out[i] += k * (x[j] - x[i])
                }
            }
        }
    }
    fn empty_policy(&self) -> Policy {
        let n = self.size();
        Policy {
            rows: vec![Row::default(); n],
            consumption: vec![0.; n],
            deposits: vec![0.; n],
            utility: vec![0.; n],
        }
    }
    fn improve(&self, v: &[f64], pol: &mut Policy) -> Result<()> {
        let db = self.db();
        let da = self.da();
        let h = self.size() / 2;
        for i in 0..self.size() {
            let (b, a) = self.assets(i);
            let z = i / h;
            let cash = self.income[z] + self.liquid * b;
            let j = i % self.nb;
            let k = i / self.nb % self.na;
            let mut best = f64::NEG_INFINITY;
            // Split both drift signs. Each branch has a concave budget frontier.
            let carry = self.illiquid * a;
            let cost = self.quadratic / a.max(self.floor);
            for positive in [false, true] {
                if (positive && k + 1 == self.na) || (!positive && k == 0 && self.na > 1) {
                    continue;
                }
                let q = if self.na == 1 {
                    0.
                } else if positive {
                    (v[i + self.nb] - v[i]) / da
                } else {
                    (v[i] - v[i - self.nb]) / da
                };
                let deposit = |p: f64| {
                    if self.na == 1 {
                        return 0.;
                    }
                    let t = q / p - 1.;
                    let d = (t - self.linear).max(0.) / cost + (t + self.linear).min(0.) / cost;
                    if positive {
                        d.max(-carry)
                    } else {
                        d.min(-carry)
                    }
                };
                let budget = |d: f64| cash - d - self.linear * d.abs() - 0.5 * cost * d * d;
                let consumption = |p: f64| {
                    if self.gamma == 2. {
                        1. / p.sqrt()
                    } else {
                        p.powf(-1. / self.gamma)
                    }
                };
                let mut kink = None;
                for forward in [false, true] {
                    let interior = if forward { j + 1 < self.nb } else { j > 0 };
                    let p = if !interior {
                        0.
                    } else if forward {
                        (v[i + 1] - v[i]) / db
                    } else {
                        (v[i] - v[i - 1]) / db
                    };
                    // A nonmonotone trial value has no finite unconstrained
                    // withdrawal optimum. Take a feasible descent in assets
                    // until policy evaluation restores a positive slope.
                    let trial = if interior && !forward && p <= 0. {
                        (2. * (cash + 0.5 / cost)).powf(-self.gamma)
                    } else {
                        p.max(1e-14)
                    };
                    let mut d = deposit(trial);
                    let mut c = consumption(trial);
                    let mut s = budget(d) - c;
                    if !interior || (forward && p <= 0.) || forward != (s > 0.) {
                        // Binding liquid constraint: find the shadow price clearing the budget.
                        let (dk, ck) = *kink.get_or_insert_with(|| {
                            if self.na == 1 {
                                return (0., cash);
                            }
                            let mut hi = 1.;
                            for _ in 0..80 {
                                if budget(deposit(hi)) >= consumption(hi) {
                                    break;
                                }
                                hi *= 2.
                            }
                            if budget(deposit(hi)) < consumption(hi) {
                                return (0., 0.);
                            }
                            let mut lo = 0.;
                            for _ in 0..60 {
                                let mid = (lo + hi) * 0.5;
                                if budget(deposit(mid)) < consumption(mid) {
                                    lo = mid
                                } else {
                                    hi = mid
                                }
                            }
                            let d = deposit(hi);
                            (d, budget(d))
                        });
                        d = dk;
                        c = ck;
                        s = 0.;
                    }
                    if c <= 0. || !c.is_finite() {
                        continue;
                    }
                    let u = self.utility(c);
                    let drift = d + carry;
                    let score = u + p * s + q * drift;
                    if score > best {
                        best = score;
                        pol.consumption[i] = c;
                        pol.deposits[i] = d;
                        pol.utility[i] = u;
                        pol.rows[i] = Row {
                            down: (-s).max(0.) / db,
                            up: s.max(0.) / db,
                            sell: (-drift).max(0.) / da,
                            buy: drift.max(0.) / da,
                            switch: self.switch[z],
                        };
                    }
                }
            }
            if !best.is_finite() || !pol.rows[i].exit().is_finite() {
                return Err("infeasible or nonfinite Hamiltonian");
            }
        }
        Ok(())
    }
    // Symmetric Gauss-Seidel on the shifted generator or its adjoint.
    fn solve(&self, rows: &[Row], shift: f64, rhs: &[f64], x: &mut [f64], adj: bool) -> Result<()> {
        let n = self.size();
        let mut incoming = vec![];
        if adj {
            incoming = vec![[(0, 0.); 5]; n];
            for (i, &r) in rows.iter().enumerate() {
                for (slot, (j, w)) in self.edges(i, r).into_iter().enumerate() {
                    if w > 0. {
                        incoming[j][slot] = (i, w)
                    }
                }
            }
        }
        for _ in 0..50000 {
            let mut err = 0_f64;
            for i in (0..n).chain((0..n).rev()) {
                let edges = if adj {
                    incoming[i]
                } else {
                    self.edges(i, rows[i])
                };
                let mut s = rhs[i];
                for (j, w) in edges {
                    s += w * x[j]
                }
                let diag = shift + rows[i].exit();
                let next = s / diag;
                if !next.is_finite() {
                    return Err("nonfinite linear solve");
                }
                err = err.max((next - x[i]).abs() * diag);
                x[i] = next;
            }
            if shift == 0. {
                let sum = x.iter().sum::<f64>();
                if sum <= 0. || !sum.is_finite() {
                    return Err("lost stationary mass");
                }
                for v in x.iter_mut() {
                    *v /= sum
                }
            }
            if err < if shift == 0. { 2e-14 } else { 1e-12 } {
                return Ok(());
            }
        }
        Err("linear iteration limit")
    }
    fn backward(&self, terminal: Option<(&[f64], f64)>) -> Result<(Vec<f64>, Policy)> {
        self.validate()?;
        let n = self.size();
        let mut v = if let Some((x, _)) = terminal {
            x.to_vec()
        } else {
            (0..n)
                .map(|i| {
                    self.utility(self.income[i / (n / 2)] + self.liquid * self.assets(i).0)
                        / self.rho
                })
                .collect()
        };
        let mut pol = self.empty_policy();
        let mut rhs = vec![0.; n];
        let mut av = rhs.clone();
        let shift = self.rho + terminal.map_or(0., |(_, dt)| 1. / dt);
        let mut liquid = LiquidSystem::default();
        let mut scratch = if self.na == 1 {
            vec![[0.; 6]; self.nb]
        } else {
            Vec::new()
        };
        for _ in 0..200 {
            self.improve(&v, &mut pol)?;
            self.apply(&pol.rows, &v, &mut av, false);
            let mut residual = 0_f64;
            for i in 0..n {
                rhs[i] = pol.utility[i] + terminal.map_or(0., |(x, dt)| x[i] / dt);
                let error = (rhs[i] + av[i] - shift * v[i]).abs();
                if !error.is_finite() {
                    return Err("nonfinite Bellman residual");
                }
                residual = residual.max(error)
            }
            if residual < 1e-11 {
                if v.chunks_exact(self.nb)
                    .any(|row| row.windows(2).any(|pair| pair[1] <= pair[0]))
                {
                    return Err("nonpositive liquid marginal value");
                }
                return Ok((v, pol));
            }
            if self.na == 1 {
                liquid.assemble(&pol.rows, shift, 1., false)?;
                liquid.solve(&rhs, &mut v, &mut scratch)?;
            } else {
                self.solve(&pol.rows, shift, &rhs, &mut v, false)?;
            }
        }
        Err("policy iteration limit")
    }
    pub fn stationary(&self) -> Result<Solution> {
        let (value, policy) = self.backward(None)?;
        let n = self.size();
        let mut mass = vec![1. / n as f64; n];
        self.solve(&policy.rows, 0., &vec![0.; n], &mut mass, true)?;
        let mut residual = vec![0.; n];
        self.apply(&policy.rows, &mass, &mut residual, true);
        if residual.iter().any(|r| !r.is_finite() || r.abs() > 1e-10) {
            return Err("stationary residual");
        }
        Ok(Solution {
            value,
            policy,
            mass,
        })
    }
    pub fn transition(
        &self,
        initial: &[f64],
        path: &[(Model, f64)],
        terminal: &[f64],
    ) -> Result<Vec<Solution>> {
        self.validate()?;
        let n = self.size();
        if initial.len() != n
            || terminal.len() != n
            || initial.iter().any(|x| !x.is_finite() || *x < 0.)
            || (initial.iter().sum::<f64>() - 1.).abs() > 1e-9
            || terminal.iter().any(|x| !x.is_finite())
        {
            return Err("invalid endpoint");
        }
        let mut result: Vec<Solution> = Vec::with_capacity(path.len());
        for (m, dt) in path.iter().rev() {
            if (m.nb, m.na, m.b_min, m.b_max, m.a_max)
                != (self.nb, self.na, self.b_min, self.b_max, self.a_max)
                || !dt.is_finite()
                || *dt <= 0.
                || !(1. / dt).is_finite()
            {
                return Err("invalid path grid or time step");
            }
            let next = result.last().map_or(terminal, |s| &s.value[..]);
            let (value, policy) = m.backward(Some((next, *dt)))?;
            result.push(Solution {
                value,
                policy,
                mass: Vec::new(),
            })
        }
        result.reverse();
        let mut g = initial.to_vec();
        let mut rhs = vec![0.; n];
        let mut liquid = LiquidSystem::default();
        let mut scratch = vec![[0.; 6]; self.nb];
        for (s, (m, dt)) in result.iter_mut().zip(path) {
            if m.na == 1 {
                liquid.assemble(&s.policy.rows, 1., *dt, true)?;
                liquid.solve(&g, &mut rhs, &mut scratch)?;
                std::mem::swap(&mut g, &mut rhs);
            } else {
                for i in 0..n {
                    rhs[i] = g[i] / dt;
                }
                m.solve(&s.policy.rows, 1. / dt, &rhs, &mut g, true)?;
            }
            if g.iter().any(|v| !v.is_finite() || *v < 0.)
                || (g.iter().sum::<f64>() - 1.).abs() > 1e-9
            {
                return Err("forward mass error");
            }
            s.mass = g.clone()
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() < tol, "{a} != {b}")
    }
    #[test]
    fn equilibrium_and_adjoint() {
        for na in [1, 9] {
            let m = Model {
                nb: 44,
                na,
                ..Model::default()
            };
            let s = m.stationary().unwrap();
            let n = m.size();
            let mut av = vec![0.; n];
            let mut atg = av.clone();
            m.apply(&s.policy.rows, &s.value, &mut av, false);
            m.apply(&s.policy.rows, &s.mass, &mut atg, true);
            close(s.mass.iter().sum(), 1., 1e-11);
            close(
                s.mass[..n / 2].iter().sum(),
                m.switch[1] / (m.switch[0] + m.switch[1]),
                1e-8,
            );
            let mut flow = 0.;
            for (i, r) in s.policy.rows.iter().enumerate() {
                let (b, a) = m.assets(i);
                let d = s.policy.deposits[i];
                let c = s.policy.consumption[i];
                assert!(s.mass[i] >= 0. && c > 0.);
                assert!(r.down >= 0. && r.up >= 0. && r.buy >= 0. && r.sell >= 0.);
                if i % m.nb == 0 {
                    assert_eq!(r.down, 0.)
                }
                if i % m.nb == m.nb - 1 {
                    assert_eq!(r.up, 0.)
                }
                if (i / m.nb).is_multiple_of(na) {
                    assert_eq!(r.sell, 0.)
                }
                if i / m.nb % na == na - 1 {
                    assert_eq!(r.buy, 0.)
                }
                let cost = m.linear * d.abs() + 0.5 * m.quadratic * d * d / a.max(m.floor);
                let resources = m.income[i / (n / 2)] + m.liquid * b + m.illiquid * a - c - cost;
                close(
                    resources,
                    (r.up - r.down) * m.db() + (r.buy - r.sell) * m.da(),
                    1e-10,
                );
                flow += resources * s.mass[i];
                close(m.rho * s.value[i], m.utility(c) + av[i], 1e-9);
                close(atg[i], 0., 1e-9);
            }
            close(flow, 0., 1e-8);
            let x: Vec<_> = (0..n).map(|i| 1. / (i + 1) as f64).collect();
            m.apply(&s.policy.rows, &x, &mut atg, true);
            close(
                x.iter().zip(&av).map(|(a, b)| a * b).sum(),
                s.value.iter().zip(&atg).map(|(a, b)| a * b).sum(),
                1e-10,
            );
        }
    }
    #[test]
    fn two_asset_hamiltonian_dominates_feasible_alternatives() {
        let m = Model {
            nb: 32,
            na: 7,
            ..Model::default()
        };
        let ss = m.stationary().unwrap();
        for i in 0..m.size() {
            let (b, a) = m.assets(i);
            let z = i / (m.size() / 2);
            let other = (i + m.size() / 2) % m.size();
            let target = m.rho * ss.value[i] - m.switch[z] * (ss.value[other] - ss.value[i]);
            let slope = |step: usize, dx: f64, drift: f64| {
                if drift > 0. {
                    drift * (ss.value[i + step] - ss.value[i]) / dx
                } else if drift < 0. {
                    drift * (ss.value[i] - ss.value[i - step]) / dx
                } else {
                    0.
                }
            };
            for j in -25..=25 {
                let d = ss.policy.deposits[i] + j as f64 * 0.02;
                let da = d + m.illiquid * a;
                if (da > 0. && i / m.nb % m.na == m.na - 1)
                    || (da < 0. && (i / m.nb).is_multiple_of(m.na))
                {
                    continue;
                }
                let cash = m.income[z] + m.liquid * b
                    - d
                    - m.linear * d.abs()
                    - m.quadratic * d * d / (2. * a.max(m.floor));
                for k in -20..=20 {
                    let c = ss.policy.consumption[i] * (1. + 0.04 * k as f64);
                    let db = cash - c;
                    if (db > 0. && i % m.nb == m.nb - 1) || (db < 0. && i.is_multiple_of(m.nb)) {
                        continue;
                    }
                    let score = m.utility(c) + slope(1, m.db(), db) + slope(m.nb, m.da(), da);
                    assert!(score <= target + 1e-8,"i={i} a={a} b={b} c={c} d={d} da={da} db={db} score={score} target={target} chosen c={} d={} rates={:?}",ss.policy.consumption[i],ss.policy.deposits[i],ss.policy.rows[i]);
                }
            }
        }
    }
    #[test]
    fn nonlinear_transition() {
        for na in [1, 6] {
            let m = Model {
                nb: 30,
                na,
                gamma: 1.,
                ..Model::default()
            };
            let s = m.stationary().unwrap();
            let tax = Model {
                income: [0.66, 1.36],
                ..m
            };
            let path = [(tax, 0.25), (m, 0.5)];
            let steps = m.transition(&s.mass, &path, &s.value).unwrap();
            assert!((steps[0].value[0] - s.value[0]).abs() > 1e-5);
            let mut prior = &s.mass;
            for (t, sol) in steps.iter().enumerate() {
                let (model, dt) = path[t];
                let mut dg = vec![0.; m.size()];
                let mut dv = dg.clone();
                let next = steps.get(t + 1).unwrap_or(&s);
                model.apply(&sol.policy.rows, &sol.mass, &mut dg, true);
                model.apply(&sol.policy.rows, &sol.value, &mut dv, false);
                for i in 0..m.size() {
                    assert!(sol.mass[i] >= 0.);
                    close(sol.mass[i] - prior[i], dt * dg[i], 1e-10);
                    close(
                        model.rho * sol.value[i],
                        model.utility(sol.policy.consumption[i])
                            + dv[i]
                            + (next.value[i] - sol.value[i]) / dt,
                        1e-9,
                    )
                }
                prior = &sol.mass;
            }
        }
    }
    #[test]
    fn reduction_and_likelihood() {
        for na in [1, 5] {
            let m = Model {
                nb: 24,
                na,
                ..Model::default()
            };
            let s = m.stationary().unwrap();
            let b: Vec<_> = (0..m.size()).map(|i| m.assets(i).0).collect();
            let reduced = m
                .reduce(
                    &s,
                    std::slice::from_ref(&b),
                    4,
                    [6, na.min(3)],
                    0.3,
                    |dm, z| Model {
                        liquid: m.liquid - 0.001 * dm[0] + z,
                        ..m
                    },
                )
                .unwrap();
            for (i, u) in reduced.distribution.iter().enumerate() {
                close(u.iter().sum(), 0., 1e-10);
                for (j, v) in reduced.distribution.iter().enumerate() {
                    close(
                        u.iter().zip(v).map(|(x, y)| x * y).sum(),
                        if i == j { 1. } else { 0. },
                        1e-10,
                    )
                }
            }
            let mut h = reduced.observation(&b).unwrap();
            let filter = reduced.discretize(0.25).unwrap();
            let last = h.len() - 1;
            assert!(
                h.iter()
                    .zip(&filter.transition)
                    .map(|(x, r)| x * r[last])
                    .sum::<f64>()
                    .abs()
                    > 1e-8
            );
            h.fill(0.);
            h[last] = 1.;
            let (sigma, noise, y) = (0.02_f64, 0.01_f64, 0.03_f64);
            let variance = 0.25 * sigma.powi(2) / (1. + 0.3_f64 * 0.25).powi(2) + noise.powi(2);
            close(
                filter.log_likelihood(&[y], &h, sigma, noise).unwrap(),
                -0.5 * ((std::f64::consts::TAU * variance).ln() + y * y / variance),
                1e-10,
            );
            let (fit, _) = filter.fit_sigma(&[y], &h, noise, 0.2).unwrap();
            close(
                fit,
                ((y * y - noise * noise) / 0.25).sqrt() * (1. + 0.3 * 0.25),
                1e-7,
            );
        }
    }
    #[test]
    fn invalid_inputs() {
        assert!(Model {
            nb: 1,
            ..Model::default()
        }
        .stationary()
        .is_err());
        assert!(Model {
            gamma: f64::NAN,
            ..Model::default()
        }
        .stationary()
        .is_err());
        assert!(stencil::Stencil::new(
            &[Row {
                switch: 2.,
                ..Row::default()
            }; 4],
            1.
        )
        .is_err());
    }
}
