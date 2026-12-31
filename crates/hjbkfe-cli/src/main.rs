use hjbkfe_core::{empirical::History, Model, Result};
use serde_json::json;
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let first = args.next();
    let file = match first.as_deref() {
        Some("estimate") => Some(args.next().ok_or("expected monthly file")?),
        Some("rates") => {
            let file = args.next().ok_or("expected monthly file")?;
            if args.next().is_some() {
                return Err("usage: hjbkfe rates FILE");
            }
            let history = History::load(file)?;
            println!(
                "{}",
                json!({"ar":history.persistence(12,999,20261230)?,"mean_percent":history.mean(),"months":history.rates().len()})
            );
            return Ok(());
        }
        _ => None,
    };
    let mut m = Model::default();
    if let Some(nb) = if file.is_some() { args.next() } else { first } {
        m.nb = nb.parse().map_err(|_| "expected liquid node count")?
    }
    if let Some(na) = args.next() {
        m.na = na.parse().map_err(|_| "expected illiquid node count")?
    }
    if args.next().is_some() {
        return Err("usage: hjbkfe [estimate FILE] [nb [na]]");
    }
    if let Some(file) = file {
        return estimate(m, History::load(file)?);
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
        "states={} mass={:.12} liquid={b:.17} illiquid={a:.17} consumption={c:.17}",
        m.size(),
        s.mass.iter().sum::<f64>()
    );
    Ok(())
}

fn estimate(m: Model, history: History) -> Result<()> {
    let ar = history.persistence(12, 999, 20261230)?;
    if ar.slope <= 0. || ar.slope >= 1. {
        return Err("AR slope incompatible with mean reversion");
    }
    let reversion = 12. * (1. / ar.slope - 1.);
    let ss = m.stationary()?;
    let weights: Vec<_> = (0..m.size()).map(|i| m.assets(i).0).collect();
    let reduced = m.reduce(
        &ss,
        std::slice::from_ref(&weights),
        4,
        [m.nb.min(6), m.na.min(3)],
        reversion,
        |dm, z| Model {
            liquid: m.liquid - 0.001 * dm[0] + z,
            ..m
        },
    )?;
    let mut h = reduced.observation(&weights)?;
    for x in &mut h {
        *x *= -0.001;
    }
    *h.last_mut().unwrap() = 1.;
    let filter = reduced.discretize(1. / 12.)?;
    let data = history.deviations();
    let (sigma, ll) = filter.fit_sigma(&data, &h, 0.001, 0.2)?;
    let mut report = json!({"grid":[m.nb,m.na],"ar":ar,"mean_percent":history.mean(),"months":data.len(),
        "observed":data.iter().filter(|x|x.is_finite()).count(),"reversion":reversion,
        "sigma":sigma,"log_likelihood":ll,"measurement_sd":0.001,
        "transition":filter.transition,"loading":h,"stationary":m.diagnostics(&ss)?});
    if data.iter().all(|x| x.is_finite()) {
        let path = history.scenario(&m, &ss)?;
        let liquid = |g: &[f64]| g.iter().zip(&weights).map(|(x, b)| x * b).sum::<f64>();
        let mut prior = ss.mass.as_slice();
        let mut adjoint = vec![0.; m.size()];
        let mut max_error = 0_f64;
        for step in &path {
            m.apply(&step.policy.rows, &step.mass, &mut adjoint, true);
            for ((g, old), flow) in step.mass.iter().zip(prior).zip(&adjoint) {
                let err = (g - old - flow / 12.).abs();
                if !err.is_finite() {
                    return Err("nonfinite monthly residual");
                }
                max_error = max_error.max(err);
            }
            prior = &step.mass;
        }
        report["scenario"] = json!({"max_kfe_error":max_error,"initial_liquid":liquid(&ss.mass),
            "final_liquid":liquid(&path.last().unwrap().mass),
            "max_mass_error":path.iter().map(|s|(s.mass.iter().sum::<f64>()-1.).abs()).fold(0.,f64::max)});
    }
    println!("{report}");
    Ok(())
}
