use hjbkfe_core::{Model, Result};
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut m = Model::default();
    if let Some(nb) = args.next() {
        m.nb = nb.parse().map_err(|_| "expected liquid node count")?
    }
    if let Some(na) = args.next() {
        m.na = na.parse().map_err(|_| "expected illiquid node count")?
    }
    if args.next().is_some() {
        return Err("usage: hjbkfe [nb [na]]");
    }
    let s = m.stationary()?;
    let (mut b, mut a, mut c) = (0., 0., 0.);
    for (i, g) in s.mass.iter().enumerate() {
        let (x, y) = m.assets(i);
        b += g * x;
        a += g * y;
        c += g * s.policy.consumption[i]
    }
    println!(
        "states={} mass={:.12} liquid={b:.9} illiquid={a:.9} consumption={c:.9}",
        m.size(),
        s.mass.iter().sum::<f64>()
    );
    Ok(())
}
