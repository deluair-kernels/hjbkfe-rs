//! Explicit forward step for two income blocks, with padded mass buffers.
use crate::{Result, Row};
pub struct Stencil {
    pub stay: Vec<f64>,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
    pub cross: Vec<f64>,
}
impl Stencil {
    pub fn new(rows: &[Row], dt: f64) -> Result<Self> {
        let n = rows.len();
        let h = n / 2;
        if h < 2 || !n.is_multiple_of(2) || dt <= 0. || !dt.is_finite() {
            return Err("invalid stencil dimensions or step");
        }
        let mut s = Self {
            stay: vec![0.; n],
            left: vec![0.; n],
            right: vec![0.; n],
            cross: vec![0.; n],
        };
        for (i, r) in rows.iter().enumerate() {
            if r.buy != 0.
                || r.sell != 0.
                || r.down < 0.
                || r.up < 0.
                || r.switch < 0.
                || !(dt * r.exit()).is_finite()
                || dt * r.exit() > 1.
                || (i % h == 0 && r.down != 0.)
                || (i % h == h - 1 && r.up != 0.)
            {
                return Err("invalid rates or CFL violation");
            }
            s.stay[i] = 1. - dt * r.exit();
            if i % h > 0 {
                s.left[i] = dt * rows[i - 1].up
            }
            if i % h + 1 < h {
                s.right[i] = dt * rows[i + 1].down
            }
            s.cross[i] = dt * rows[(i + h) % n].switch;
        }
        Ok(s)
    }
    pub fn step(&self, x: &[f64], y: &mut [f64]) {
        let n = self.stay.len();
        let h = n / 2;
        assert_eq!((x.len(), y.len()), (n + 2, n + 2));
        for base in [0, h] {
            let other = h - base;
            for j in 0..h {
                let i = base + j;
                y[i + 1] = (self.stay[i] * x[i + 1] + self.left[i] * x[i])
                    + (self.right[i] * x[i + 2])
                    + self.cross[i] * x[other + j + 1];
            }
        }
    }
}
