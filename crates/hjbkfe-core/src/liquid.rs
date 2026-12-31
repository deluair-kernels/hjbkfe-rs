//! Block tridiagonal elimination in liquid wealth, with two income states per block.
use crate::{Result, Row};

#[derive(Default)]
pub struct LiquidSystem {
    blocks: Vec<[f64; 8]>,
}
impl LiquidSystem {
    /// Construct I - dt A^T for a one-asset policy.
    pub fn forward(rows: &[Row], dt: f64) -> Result<Self> {
        let mut s = Self::default();
        s.assemble(rows, 1., dt, true)?;
        Ok(s)
    }

    pub(crate) fn assemble(
        &mut self,
        rows: &[Row],
        shift: f64,
        scale: f64,
        adjoint: bool,
    ) -> Result<()> {
        let n = rows.len() / 2;
        if n < 2
            || rows.len() != 2 * n
            || !shift.is_finite()
            || shift <= 0.
            || !scale.is_finite()
            || scale <= 0.
        {
            return Err("invalid liquid system");
        }
        self.blocks.clear();
        self.blocks.reserve(n);
        for j in 0..n {
            let mut block = [0.; 8];
            for z in 0..2 {
                let i = j + z * n;
                let r = rows[i];
                if r.buy != 0.
                    || r.sell != 0.
                    || r.down < 0.
                    || r.up < 0.
                    || r.switch < 0.
                    || (j == 0 && r.down != 0.)
                    || (j + 1 == n && r.up != 0.)
                {
                    return Err("invalid one-asset generator");
                }
                block[z] = shift + scale * r.exit();
                if !block[z].is_finite() {
                    return Err("nonfinite liquid system");
                }
                if adjoint {
                    block[2 + z] = scale * rows[j + (1 - z) * n].switch;
                    if j > 0 {
                        block[4 + z] = scale * rows[i - 1].up;
                    }
                    if j + 1 < n {
                        block[6 + z] = scale * rows[i + 1].down;
                    }
                } else {
                    block[2 + z] = scale * r.switch;
                    block[4 + z] = scale * r.down;
                    block[6 + z] = scale * r.up;
                }
            }
            self.blocks.push(block);
        }
        Ok(())
    }

    pub fn blocks(&self) -> &[[f64; 8]] {
        &self.blocks
    }

    /// RHS and result in income-major order. Scratch holds the transformed upper block and RHS.
    pub fn solve(&self, rhs: &[f64], out: &mut [f64], scratch: &mut [[f64; 6]]) -> Result<()> {
        let n = self.blocks.len();
        if n == 0 || rhs.len() != 2 * n || out.len() != 2 * n || scratch.len() != n {
            return Err("liquid solve dimensions");
        }
        let (low, high) = rhs.split_at(n);
        // Independent elimination chains from both ends meet at a single pivot.
        let mid = n / 2;
        let mut left = [0.; 6];
        let mut right = [0.; 6];
        for i in 0..(n - 1) / 2 {
            let j = n - 1 - i;
            left = eliminate(self.blocks[i], low[i], high[i], left)?;
            right = eliminate(reverse(self.blocks[j]), low[j], high[j], right)?;
            scratch[i] = left;
            scratch[j] = right;
        }
        if n.is_multiple_of(2) {
            let i = mid - 1;
            left = eliminate(self.blocks[i], low[i], high[i], left)?;
            scratch[i] = left;
        }
        let [a, d, b, c, l, m, u, v] = self.blocks[mid];
        let center = [
            a - u * right[0],
            d - v * right[3],
            b + u * right[1],
            c + v * right[2],
            l,
            m,
            0.,
            0.,
        ];
        let pivot = eliminate(
            center,
            low[mid] + u * right[4],
            high[mid] + v * right[5],
            left,
        )?;
        let (low, high) = out.split_at_mut(n);
        let mut below = (pivot[4], pivot[5]);
        let mut above = below;
        (low[mid], high[mid]) = below;
        for k in 1..=(n - 1) / 2 {
            let (i, j) = (mid - k, mid + k);
            below = substitute(scratch[i], below);
            above = substitute(scratch[j], above);
            (low[i], high[i]) = below;
            (low[j], high[j]) = above;
        }
        if n.is_multiple_of(2) {
            (low[0], high[0]) = substitute(scratch[0], below);
        }
        if !low[0].is_finite()
            || !high[0].is_finite()
            || !low[n - 1].is_finite()
            || !high[n - 1].is_finite()
        {
            return Err("nonfinite block solution");
        }
        Ok(())
    }
}

#[inline(always)]
fn reverse([a, d, b, c, l, m, u, v]: [f64; 8]) -> [f64; 8] {
    [a, d, b, c, u, v, l, m]
}

#[inline(always)]
fn substitute([a, b, c, d, e, f]: [f64; 6], (x, y): (f64, f64)) -> (f64, f64) {
    (b.mul_add(y, a.mul_add(x, e)), d.mul_add(y, c.mul_add(x, f)))
}

#[inline(always)]
fn eliminate(
    [a, d, b, c, l, m, u, v]: [f64; 8],
    x: f64,
    y: f64,
    prev: [f64; 6],
) -> Result<[f64; 6]> {
    // Off-diagonal magnitudes are positive in the input.
    // A one-sided flow cuts the elimination chain at this node.
    let (a, b, c, d, x, y) = if l == 0. && m == 0. {
        (a, b, c, d, x, y)
    } else {
        (
            (-l).mul_add(prev[0], a),
            l.mul_add(prev[1], b),
            m.mul_add(prev[2], c),
            (-m).mul_add(prev[3], d),
            l.mul_add(prev[4], x),
            m.mul_add(prev[5], y),
        )
    };
    let det = a.mul_add(d, -b * c);
    if det <= 0. || !det.is_finite() {
        return Err("invalid block pivot");
    }
    let k = 1. / det;
    Ok([
        d * u * k,
        b * v * k,
        c * u * k,
        a * v * k,
        d.mul_add(x, b * y) * k,
        c.mul_add(x, a * y) * k,
    ])
}
