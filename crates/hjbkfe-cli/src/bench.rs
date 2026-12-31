use hjbkfe_core::{stencil::Stencil, Model, Result};
use std::{hint::black_box, io::Write, time::Instant};
fn main() -> Result<()> {
    let m = Model {
        nb: 4096,
        ..Model::default()
    };
    let sol = m.stationary()?;
    let dt = 0.9 / sol.policy.rows.iter().map(|r| r.exit()).fold(0., f64::max);
    let s = Stencil::new(&sol.policy.rows, dt)?;
    let n = m.size();
    let mut input = vec![0.; n + 2];
    input[1..=n].fill(1. / n as f64);
    let mut file = std::fs::File::create("target/stencil.bin").map_err(|_| "open")?;
    for col in [&s.stay, &s.left, &s.right, &s.cross] {
        for value in col {
            file.write_all(&value.to_ne_bytes()).map_err(|_| "write")?
        }
    }
    let mut x = input.clone();
    let mut y = x.clone();
    for trial in 0..10 {
        x.copy_from_slice(&input);
        let start = Instant::now();
        for _ in 0..1000 {
            s.step(&x, &mut y);
            std::mem::swap(&mut x, &mut y)
        }
        let elapsed = start.elapsed().as_nanos();
        let sum: u64 = black_box(&x)
            .iter()
            .enumerate()
            .map(|(i, v)| i as u64 * (v * 1e12).round() as u64)
            .sum();
        if trial > 0 {
            println!("{elapsed} {sum}")
        }
    }
    let mut output = std::fs::File::create("target/rust.bin").map_err(|_| "open")?;
    for v in &x[1..=n] {
        output.write_all(&v.to_ne_bytes()).map_err(|_| "write")?
    }
    Ok(())
}
