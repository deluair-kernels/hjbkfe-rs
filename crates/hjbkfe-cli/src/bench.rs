use hjbkfe_core::{empirical::History, liquid::LiquidSystem, Model, Result};
use std::{
    hint::black_box,
    io::{BufWriter, Write},
    time::Instant,
};

fn write(path: &str, values: impl Iterator<Item = f64>) -> Result<()> {
    let mut f = BufWriter::new(std::fs::File::create(path).map_err(|_| "open benchmark file")?);
    for x in values {
        f.write_all(&x.to_ne_bytes())
            .map_err(|_| "write benchmark file")?;
    }
    f.flush().map_err(|_| "flush benchmark file")
}

fn main() -> Result<()> {
    let history = History::load("data/FEDFUNDS.csv")?;
    let m = Model {
        nb: 128,
        ..Model::default()
    };
    let ss = m.stationary()?;
    let path = history.scenario(&m, &ss)?;
    let systems: Vec<_> = path
        .iter()
        .map(|s| LiquidSystem::forward(&s.policy.rows, 1. / 12.))
        .collect::<Result<_>>()?;
    write(
        "target/blocks.bin",
        ss.mass.iter().copied().chain(
            systems
                .iter()
                .flat_map(|s| s.blocks().iter().flatten().copied()),
        ),
    )?;
    write(
        "target/values.bin",
        path.iter()
            .flat_map(|s| s.value.iter().copied())
            .chain(ss.value.iter().copied()),
    )?;
    let n = m.size();
    let mut scratch = vec![[0.; 6]; m.nb];
    let mut mass = vec![0.; n * systems.len()];
    for trial in 0..10 {
        let mut g = ss.mass.as_slice();
        let start = Instant::now();
        for (system, out) in systems.iter().zip(mass.chunks_exact_mut(n)) {
            system.solve(g, out, &mut scratch)?;
            g = out;
        }
        let elapsed = start.elapsed().as_nanos();
        let checksum: f64 = black_box(&mass)
            .iter()
            .enumerate()
            .map(|(i, x)| x * ((i % n) + 1) as f64 / n as f64)
            .sum();
        if trial > 0 {
            println!("{elapsed} {checksum:.17}");
        }
    }
    if mass
        .iter()
        .copied()
        .ne(path.iter().flat_map(|s| s.mass.iter().copied()))
    {
        return Err("transition mismatch");
    }
    write("target/rust.bin", mass.into_iter())
}
