//! Monthly H.15 inputs, auxiliary persistence estimates and historical scenarios.
use crate::{Model, Result, Solution};
use nalgebra::{DMatrix, Matrix2, Vector2};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path};

#[derive(Deserialize)]
struct Record {
    observation_date: String,
    #[serde(rename = "FEDFUNDS", deserialize_with = "rate")]
    value: Option<f64>,
}

fn rate<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<f64>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Field {
        Number(f64),
        Text(String),
    }
    let x = match Option::<Field>::deserialize(d)? {
        None => return Ok(None),
        Some(Field::Number(x)) => x,
        Some(Field::Text(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "" | "." | "nan" | "na" | "n/a" | "null" => return Ok(None),
            v => v.parse().map_err(serde::de::Error::custom)?,
        },
    };
    if !x.is_finite() {
        return Err(serde::de::Error::custom("nonfinite rate"));
    }
    Ok(Some(x))
}

pub struct History {
    start: usize,
    rates: Vec<Option<f64>>,
}

impl History {
    /// Monthly percent rates. Unreported dates are retained as missing slots.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|_| "cannot open rate file")?;
        let rows: Vec<Record> = match path.extension().and_then(|s| s.to_str()) {
            Some("json") => serde_json::from_reader(std::io::BufReader::new(file))
                .map_err(|_| "invalid JSON rate records")?,
            Some("csv") => csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_reader(file)
                .deserialize()
                .collect::<std::result::Result<_, _>>()
                .map_err(|_| "invalid CSV rate records")?,
            _ => return Err("expected .csv or .json"),
        };
        let mut start = 0;
        let mut rates = vec![];
        for r in rows {
            let s = r.observation_date.as_bytes();
            if s.len() != 10
                || s[4] != b'-'
                || &s[7..] != b"-01"
                || !s[..4].iter().chain(&s[5..7]).all(u8::is_ascii_digit)
            {
                return Err("expected YYYY-MM-01");
            }
            let year: usize = r.observation_date[..4]
                .parse()
                .map_err(|_| "invalid year")?;
            let month: usize = r.observation_date[5..7]
                .parse()
                .map_err(|_| "invalid month")?;
            if year == 0 || !(1..=12).contains(&month) {
                return Err("invalid monthly date");
            }
            let t = year * 12 + month - 1;
            if rates.is_empty() {
                start = t;
            }
            if t < start + rates.len() {
                return Err("duplicate or unordered date");
            }
            rates.resize(t - start, None);
            rates.push(r.value);
        }
        if rates.iter().all(Option::is_none) {
            return Err("no observed rates");
        }
        Ok(Self { start, rates })
    }
    pub fn rates(&self) -> &[Option<f64>] {
        &self.rates
    }
    pub fn mean(&self) -> f64 {
        self.rates.iter().flatten().sum::<f64>() / self.rates.iter().flatten().count() as f64
    }
    pub fn deviations(&self) -> Vec<f64> {
        let mean = self.mean();
        self.rates
            .iter()
            .map(|x| x.map_or(f64::NAN, |v| (v - mean) / 100.))
            .collect()
    }
    /// Perfect foresight after the initial surprise. No imputation for price paths.
    pub fn scenario(&self, m: &Model, ss: &Solution) -> Result<Vec<Solution>> {
        let path = self
            .deviations()
            .into_iter()
            .map(|z| {
                if !z.is_finite() {
                    return Err("scenario requires complete monthly rates");
                }
                Ok((
                    Model {
                        liquid: m.liquid + z,
                        ..*m
                    },
                    1. / 12.,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        m.transition(&ss.mass, &path, &ss.value)
    }
    /// AR(1) with intercept on consecutive observed pairs. Standard errors refer to the slope.
    pub fn persistence(&self, lag: usize, draws: usize, seed: u64) -> Result<Persistence> {
        let pairs: Vec<_> = self
            .rates
            .windows(2)
            .enumerate()
            .filter_map(|(i, p)| Some((self.start + i + 1, p[0]?, p[1]?)))
            .collect();
        let n = pairs.len();
        if n < 3 || lag >= self.rates.len() - 1 || draws < 2 || seed == 0 {
            return Err("invalid AR sample, lag or bootstrap settings");
        }
        let design = DMatrix::from_fn(n, 2, |i, j| if j == 0 { 1. } else { pairs[i].1 });
        let svd = design
            .try_svd(true, true, 1e-15, 100)
            .ok_or("AR SVD did not converge")?;
        let s = svd.singular_values;
        if !s[0].is_finite() || s[1] <= s[0] * n as f64 * f64::EPSILON {
            return Err("rank deficient AR design");
        }
        let u = svd.u.unwrap();
        let vt = svd.v_t.unwrap();
        let direction = |j| Vector2::new(vt[(0, j)] / s[0], vt[(1, j)] / s[1]);
        let row = |i| Vector2::new(u[(i, 0)], u[(i, 1)]);
        let fit = pairs
            .iter()
            .enumerate()
            .fold(Vector2::zeros(), |v, (i, p)| v + row(i) * p.2);
        let w = direction(1);
        let slope = w.dot(&fit);
        let intercept = direction(0).dot(&fit);
        let mut hc = [0.; 4];
        let mut score = vec![0.; self.rates.len()];
        let mut years = BTreeMap::<usize, Cluster>::new();
        for (i, &(t, x, y)) in pairs.iter().enumerate() {
            let r = row(i);
            let e = y - intercept - slope * x;
            let a = w.dot(&r) * e;
            let d = 1. - r.norm_squared();
            if d <= 1e-12 {
                return Err("unit leverage in AR");
            }
            hc[0] += a * a;
            hc[2] += a * a / d;
            hc[3] += (a / d).powi(2);
            score[t - self.start] = a;
            let g = years.entry(t / 12).or_default();
            g.gram += r * r.transpose();
            g.residual += r * e;
            g.add(x, y);
        }
        let nf = n as f64;
        hc[1] = hc[0] * nf / (nf - 2.);
        let mut hac = hc[0];
        for k in 1..=lag {
            let prod: f64 = score[k..].iter().zip(&score).map(|(x, y)| x * y).sum();
            hac += 2. * (1. - k as f64 / (lag + 1) as f64) * prod;
        }
        let groups: Vec<_> = years.into_values().collect();
        let g = groups.len() as f64;
        if g < 2. {
            return Err("need multiple calendar years");
        }
        let mut crv = [0.; 3];
        for cluster in &groups {
            let eig = cluster.gram.symmetric_eigen();
            let gap = eig.eigenvalues.map(|x| 1. - x);
            if gap.min() <= 1e-12 {
                return Err("singular cluster leverage");
            }
            let a = eig.eigenvectors.transpose() * w;
            let b = eig.eigenvectors.transpose() * cluster.residual;
            crv[0] += a.dot(&b).powi(2);
            crv[1] += a.dot(&b.component_div(&gap.map(f64::sqrt))).powi(2);
            crv[2] += a.dot(&b.component_div(&gap)).powi(2);
        }
        crv[0] *= g / (g - 1.) * (nf - 1.) / (nf - 2.);
        crv[2] *= (g - 1.) / g;
        let bootstrap = bootstrap(&groups, draws, seed)?;
        if !hc
            .iter()
            .chain(&crv)
            .chain([&hac, &bootstrap, &intercept, &slope])
            .all(|v| v.is_finite())
            || hac < 0.
        {
            return Err("invalid AR estimates");
        }
        Ok(Persistence {
            pairs: n,
            years: groups.len(),
            intercept,
            slope,
            hc: hc.map(f64::sqrt),
            crv: crv.map(f64::sqrt),
            hac: hac.sqrt(),
            bootstrap,
        })
    }
}

#[derive(Serialize)]
pub struct Persistence {
    pub pairs: usize,
    pub years: usize,
    pub intercept: f64,
    pub slope: f64,
    pub hc: [f64; 4],
    pub crv: [f64; 3],
    pub hac: f64,
    pub bootstrap: f64,
}

#[derive(Default)]
struct Cluster {
    gram: Matrix2<f64>,
    residual: Vector2<f64>,
    n: f64,
    x: f64,
    y: f64,
    xx: f64,
    xy: f64,
}
impl Cluster {
    fn add(&mut self, x: f64, y: f64) {
        self.n += 1.;
        let dx = x - self.x;
        self.x += dx / self.n;
        self.y += (y - self.y) / self.n;
        self.xx += dx * (x - self.x);
        self.xy += dx * (y - self.y);
    }
    fn merge(&mut self, b: &Self) {
        let n = self.n + b.n;
        let dx = b.x - self.x;
        let dy = b.y - self.y;
        let k = self.n * b.n / n;
        self.xx += b.xx + k * dx * dx;
        self.xy += b.xy + k * dx * dy;
        self.x += dx * b.n / n;
        self.y += dy * b.n / n;
        self.n = n;
    }
}
fn bootstrap(groups: &[Cluster], draws: usize, mut seed: u64) -> Result<f64> {
    let mut sample = Cluster::default();
    for _ in 0..draws {
        let mut fit = Cluster::default();
        for _ in groups {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let idx = ((seed as u128 * groups.len() as u128) >> 64) as usize;
            fit.merge(&groups[idx]);
        }
        if fit.xx <= 0. {
            return Err("singular year bootstrap draw");
        }
        sample.add(fit.xy / fit.xx, 0.);
    }
    Ok((sample.xx / (sample.n - 1.)).sqrt())
}
