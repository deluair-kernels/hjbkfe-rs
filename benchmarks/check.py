"""Reproduce the historical path, independent numerical checks and local timings."""

import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.linalg import solve_banded
from scipy.sparse.linalg import spsolve

FILE = Path("data/FEDFUNDS.csv")
SHA = "7e5e2231b51b81124cf04ec3b8bb9c0fa789fa61a18d0de72560683ab8c02849"
CLI = "target/release/hjbkfe"
H = 128
N = 2 * H
TOL = 1e-10


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=TOL, equal_nan=False)
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def stationary():
    b = np.linspace(-0.5, 12, H)
    db = b[1] - b[0]
    cash = np.array([[0.6], [1.4]]) + 0.02 * b
    value = (1 - 1 / cash) / 0.05
    identity = sparse.eye(N, format="csr")
    switch = sparse.kron([[-0.3, 0.3], [0.4, -0.4]], sparse.eye(H))
    for _ in range(100):
        gradient = np.diff(value) / db
        assert gradient.min() > 0
        cf = np.column_stack((gradient**-0.5, cash[:, -1]))
        cb = np.column_stack((cash[:, 0], gradient**-0.5))
        c = np.where(cash > cf, cf, np.where(cash < cb, cb, cash))
        drift = (cash - c).ravel() / db
        generator = switch + sparse.diags(
            [np.maximum(-drift[1:], 0), -abs(drift), np.maximum(drift[:-1], 0)],
            [-1, 0, 1],
        )
        new = spsolve(0.05 * identity - generator, (1 - 1 / c).ravel()).reshape(2, H)
        if np.max(abs(new - value)) < 1e-11:
            break
        value = new
    else:
        raise RuntimeError("SciPy policy iteration failed")
    system = generator.T.tolil()
    system[0, :] = 1
    mass = spsolve(system.tocsr(), np.eye(1, N)[0])
    close(generator.T @ mass, 0)
    result = dict(item.split("=") for item in command(CLI, str(H)).split())
    diff = close(
        [float(result[key]) for key in ("mass", "liquid", "consumption")],
        [mass.sum(), mass @ np.tile(b, 2), mass @ c.ravel()],
    )
    return mass, new, diff


def path_equations(rates, blocks, initial, mass):
    """Reconstruct optimal controls from the saved values and raw prices."""
    ref, terminal, mean_diff = stationary()
    values = np.fromfile("target/values.bin").reshape(-1, 2, H)
    v = values[:-1]
    b = np.linspace(-0.5, 12, H)
    db = b[1] - b[0]
    price = 0.02 + (rates - rates.mean()) / 100
    cash = np.array([[0.6], [1.4]]) + price[:, None, None] * b
    slope = np.diff(v, axis=2) / db
    assert slope.min() > 0
    c = slope**-0.5
    up = np.zeros_like(v)
    down = np.zeros_like(v)
    up[:, :, :-1] = np.maximum(cash[:, :, :-1] - c, 0) / db
    down[:, :, 1:] = np.maximum(c - cash[:, :, 1:], 0) / db
    consumption = cash + (down - up) * db
    switch = np.array([[0.3], [0.4]])
    av = switch * (v[:, ::-1] - v)
    av[:, :, :-1] += up[:, :, :-1] * np.diff(v, axis=2)
    av[:, :, 1:] -= down[:, :, 1:] * np.diff(v, axis=2)
    hjb = 0.05 * v - (1 - 1 / consumption) - av - 12 * np.diff(values, axis=0)
    g = mass.reshape(-1, 2, H)
    adj = -(up + down + switch) * g + (switch * g)[:, ::-1]
    adj[:, :, 1:] += (up * g)[:, :, :-1]
    adj[:, :, :-1] += (down * g)[:, :, 1:]
    kfe = np.diff(g, axis=0, prepend=initial.reshape(1, 2, H)) - adj / 12
    diag = 1 + (up + down + switch) / 12
    return {
        "stationary_moments": mean_diff,
        "initial_mass": close(initial, ref),
        "terminal_value": close(values[-1], terminal),
        "hjb": close(hjb, 0),
        "implicit_kfe": close(kfe, 0),
        "diagonal": close(blocks[:, :, :2], diag.transpose(0, 2, 1)),
        "mass_error": close(mass.sum(axis=1), 1),
    }


def likelihood(report, rates):
    transition = np.array(report["transition"])
    h = np.array(report["loading"])
    x = np.zeros_like(h)
    cov = np.zeros_like(transition)
    q = np.outer(transition[:, -1], transition[:, -1]) * report["sigma"] ** 2 / 12
    noise = report["measurement_sd"] ** 2
    ll = 0
    for y in (rates - np.nanmean(rates)) / 100:
        x = transition @ x
        cov = transition @ cov @ transition.T + q
        if np.isnan(y):
            continue
        err = y - h @ x
        variance = h @ cov @ h + noise
        gain = cov @ h / variance
        ll -= (np.log(2 * np.pi * variance) + err**2 / variance) / 2
        x += gain * err
        a = np.eye(len(h)) - np.outer(gain, h)
        cov = a @ cov @ a.T + noise * np.outer(gain, gain)
    return close(ll, report["log_likelihood"])


def persistence(ar, rates, years):
    """Independent OLS influence and full within-year leverage matrices."""
    x = np.stack([np.ones(len(rates) - 1), rates[:-1]], axis=1)
    y = rates[1:]
    n = len(y)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    u = y - x @ beta
    inverse = np.linalg.pinv(x)
    w = inverse[1]
    score = w * u
    gap = 1 - np.sum(x * inverse.T, axis=1)
    v = score @ score
    hc = [v, v * n / (n - 2), (score**2 / gap).sum(), ((score / gap) ** 2).sum()]
    hac = v + 2 * sum((1 - k / 13) * (score[k:] @ score[:-k]) for k in range(1, 13))
    groups = [np.flatnonzero(years == yr) for yr in np.unique(years)]
    count = len(groups)
    crv = np.zeros(3)
    for idx in groups:
        mat = np.eye(len(idx)) - x[idx] @ inverse[:, idx]
        eig, q = np.linalg.eigh(mat)
        crv[0] += score[idx].sum() ** 2
        crv[1] += (w[idx] @ q @ ((q.T @ u[idx]) / np.sqrt(eig))) ** 2
        crv[2] += (w[idx] @ np.linalg.solve(mat, u[idx])) ** 2
    crv[0] *= count / (count - 1) * (n - 1) / (n - 2)
    crv[2] *= (count - 1) / count
    seed = 20261230
    slopes = []
    for _ in range(999):
        draw = []
        for _ in groups:
            seed ^= (seed << 13) % 2**64
            seed ^= seed >> 7
            seed ^= (seed << 17) % 2**64
            draw.extend(groups[seed * count >> 64])
        slopes.append(np.linalg.lstsq(x[draw], y[draw], rcond=None)[0][1])
    assert (n, count) == (ar["pairs"], ar["years"])
    return max(
        close(beta, [ar["intercept"], ar["slope"]]),
        close(np.sqrt(hc), ar["hc"]),
        close(np.sqrt(hac), ar["hac"]),
        close(np.sqrt(crv), ar["crv"]),
        close(np.std(slopes, ddof=1), ar["bootstrap"]),
    )


def empirical():
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == SHA
    with FILE.open() as stream:
        rows = list(csv.DictReader(stream))
    dates = [r["observation_date"] for r in rows]
    assert dates == [
        str(d) + "-01" for d in np.arange("1954-07", "2026-12", dtype="datetime64[M]")
    ]
    rates = np.array([float(r["FEDFUNDS"]) for r in rows])
    years = np.array([int(s[:4]) for s in dates[1:]])
    report = json.loads(command(CLI, "estimate", FILE, str(H)))
    two = json.loads(command(CLI, "estimate", FILE, "40", "6"))
    assert report["observed"] == report["months"] == len(rows)
    close(report["mean_percent"], rates.mean())
    for r in (report, two):
        close(list(r["stationary"].values()), 0)
        close(r["scenario"]["max_mass_error"], 0)
        close(r["scenario"]["max_kfe_error"], 0)
        close(r["transition"][-1][-1], r["ar"]["slope"])
    flat = Path("target/flat.json")
    flat.write_text(json.dumps([r for r in rows if r["FEDFUNDS"] == "0.09"]))
    rejected = subprocess.run(
        [CLI, "rates", flat], check=False, capture_output=True, text=True
    )
    assert rejected.returncode and "rank deficient AR design" in rejected.stderr
    # Remove one actual date and mask two others. Prediction must still span every month.
    missing = rates.copy()
    missing[[5, 50, 100]] = np.nan
    rows[5]["FEDFUNDS"] = None
    rows[50]["FEDFUNDS"] = "NaN"
    del rows[100]
    path = Path("target/gaps.json")
    path.write_text(json.dumps(rows))
    gaps = json.loads(command(CLI, "estimate", path, str(H)))
    assert gaps["months"] == len(rates) and gaps["observed"] == len(rates) - 3
    assert "scenario" not in gaps and gaps["ar"]["pairs"] == len(rates) - 7
    checks = {
        "ar_and_standard_errors": persistence(report["ar"], rates, years),
        "log_likelihood": likelihood(report, rates),
        "two_asset_log_likelihood": likelihood(two, rates),
        "gapped_log_likelihood": likelihood(gaps, missing),
    }
    summary = {
        "first": dates[0],
        "last": dates[-1],
        "rows": len(rates),
        "columns": 2,
        "sha256": SHA,
        "file": str(FILE),
        "median_percent": float(np.median(rates)),
        "min_percent": float(rates.min()),
        "max_percent": float(rates.max()),
        "min_dates": [dates[i] for i in np.flatnonzero(rates == rates.min())],
        "max_dates": [dates[i] for i in np.flatnonzero(rates == rates.max())],
    }
    return rates, summary, report, two, checks


def native(*args):
    records = [line.split() for line in command(*args).splitlines()]
    samples = [int(r[0]) for r in records]
    checks = [float(r[1]) for r in records]
    assert len(set(checks)) == 1
    return samples, checks[0]


def banded(initial, blocks):
    # Interleave income states so the scalar band has two diagonals on either side.
    bands = np.zeros((len(blocks), 5, N))
    bands[:, 2] = blocks[:, :, :2].reshape(-1, N)
    bands[:, 1, 1::2] = -blocks[:, :, 2]
    bands[:, 3, ::2] = -blocks[:, :, 3]
    bands[:, 0, 2:] = -blocks[:, :-1, 6:].reshape(len(blocks), -1)
    bands[:, 4, :-2] = -blocks[:, 1:, 4:6].reshape(len(blocks), -1)
    first = initial.reshape(2, H).T.flatten()
    result = np.empty((len(blocks), N))
    samples = []
    for trial in range(10):
        g = first
        start = time.perf_counter_ns()
        for ab, out in zip(bands, result):
            g = solve_banded((2, 2), ab, g, check_finite=False)
            out[:] = g
        elapsed = time.perf_counter_ns() - start
        if trial:
            samples.append(elapsed)
    return samples, result.reshape(-1, H, 2).transpose(0, 2, 1).reshape(-1, N)


def benchmark():
    rates, summary, report, two, checks = empirical()
    rust = native("target/release/kernel-bench")
    clang = native("target/reference", str(H), str(len(rates)))
    raw = np.fromfile("target/blocks.bin")
    initial = raw[:N]
    blocks = raw[N:].reshape(len(rates), H, 8)
    samples, ref = banded(initial, blocks)
    timings = {"rust": rust[0], "clang": clang[0], "scipy": samples}
    arrays = {
        name: np.fromfile(f"target/{name}.bin").reshape(-1, N)
        for name in ("rust", "clang")
    }
    arrays["scipy"] = ref
    weights = np.arange(1, N + 1) / N
    sums = {k: math.fsum((v * weights).ravel()) for k, v in arrays.items()}
    close(rust[1], sums["rust"])
    close(clang[1], sums["clang"])
    for k, a in arrays.items():
        assert a.min() >= 0 and len(timings[k]) == 9 and min(timings[k]) > 0
        close(a.sum(axis=1), 1)
    checks.update(path_equations(rates, blocks, initial, arrays["rust"]))
    checks["final_liquid"] = close(
        ref[-1] @ np.tile(np.linspace(-0.5, 12, H), 2),
        report["scenario"]["final_liquid"],
    )
    med = {k: statistics.median(v) / 1e6 for k, v in timings.items()}
    mac = platform.system() == "Darwin"
    result = {
        "measured_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": platform.platform(),
        "architecture": platform.machine(),
        "cpu": command("sysctl", "-n", "machdep.cpu.brand_string")
        if mac
        else platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "memory_bytes": int(command("sysctl", "-n", "hw.memsize"))
        if mac
        else os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "rust": command("rustc", "-V"),
        "rustflags": os.environ["RUSTFLAGS"],
        "clang": command("clang", "--version").splitlines()[0],
        "cflags": os.environ["CFLAGS"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "Rscript": shutil.which("Rscript"),
        "data": summary,
        "one_asset": report,
        "two_asset": two,
        "kernel": "implicit KFE, solve and store all monthly masses, preassembled operators",
        "states": N,
        "months": len(rates),
        "state_months": N * len(rates),
        "warmups": 1,
        "runs": 9,
        "samples_ns": timings,
        "median_ms": med,
        "rust_speedup": {k: v / med["rust"] for k, v in med.items()},
        "checksum": sums,
        "checksum_abs_diff_vs_rust": {
            k: close(v, sums["rust"]) for k, v in sums.items()
        },
        "max_abs_diff_vs_rust": {
            k: close(v, arrays["rust"]) for k, v in arrays.items()
        },
        "independent_abs_errors": checks,
    }
    Path("benchmarks/results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    update_table(json.loads(Path("benchmarks/results.json").read_text()))
    print(med, result["rust_speedup"], checks)


def update_table(result):
    rows = [
        "| Engine | Median (ms) | Time / Rust | Checksum | Absolute checksum difference | Max absolute mass difference |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, name in (
        ("rust", "Rust release"),
        ("clang", "Clang -O3 -mcpu=native"),
        ("scipy", "SciPy solve_banded"),
    ):
        rows.append(
            f"| {name} | {result['median_ms'][key]:.6f} | {result['rust_speedup'][key]:.3f}× "
            f"| {result['checksum'][key]} | {result['checksum_abs_diff_vs_rust'][key]} "
            f"| {result['max_abs_diff_vs_rust'][key]} |"
        )
    readme = Path("README.md")
    start, end = "<!-- timings -->", "<!-- /timings -->"
    before, rest = readme.read_text().split(start)
    _, after = rest.split(end)
    readme.write_text(before + start + "\n" + "\n".join(rows) + "\n" + end + after)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    benchmark()
