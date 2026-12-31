"""Independent one-asset policy iteration and forward operator benchmark."""
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import spsolve


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def parity():
    h = 100
    b = np.linspace(-0.5, 12, h)
    db = b[1] - b[0]
    cash = np.array([[0.6], [1.4]]) + 0.02 * b
    value = (1 - 1 / cash) / 0.05
    identity = sparse.eye(2 * h, format="csr")
    switch = sparse.kron([[-0.3, 0.3], [0.4, -0.4]], sparse.eye(h))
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
        new = spsolve(0.05 * identity - generator, (1 - 1 / c).ravel()).reshape(2, h)
        if np.max(abs(new - value)) < 1e-10:
            break
        value = new
    else:
        raise RuntimeError("SciPy policy iteration failed")
    system = generator.T.tolil()
    system[0, :] = 1
    mass = spsolve(system.tocsr(), identity.toarray()[0])
    assert np.max(abs(generator.T @ mass)) < 1e-11
    result = dict(item.split("=") for item in command("target/release/hjbkfe").split())
    np.testing.assert_allclose(
        [float(result[key]) for key in ("mass", "liquid", "consumption")],
        [mass.sum(), mass @ np.tile(b, 2), mass @ c.ravel()],
        atol=2e-8, rtol=0,
    )


def native(path):
    records = [line.split() for line in command(path).splitlines()]
    return [int(r[0]) for r in records], [int(r[1]) for r in records]


def benchmark():
    parity()
    data = {"rust": native("target/release/kernel-bench"), "clang": native("target/reference")}
    n = 8192
    i = np.arange(n)
    weights = np.fromfile("target/stencil.bin").reshape(4, n)
    indices = np.stack([i, (i-1) % n, (i+1) % n, (i+n//2) % n])
    matrix = sparse.csr_matrix((weights.T.ravel(), indices.T.ravel(), np.arange(n+1)*4))
    np.testing.assert_allclose(np.asarray(matrix.sum(axis=0)), 1, atol=1e-15, rtol=0)
    times, sums = [], []
    for trial in range(10):
        x = np.full(n, 1 / n)
        start = time.perf_counter_ns()
        for _ in range(1000):
            x = matrix @ x
        elapsed = time.perf_counter_ns() - start
        assert x.min() >= 0 and abs(x.sum() - 1) < 1e-12
        if trial:
            times.append(elapsed)
            sums.append(sum(int(v * 1e12 + 0.5) * j for j, v in enumerate(x, 1)))
    for name in data:
        np.testing.assert_allclose(np.fromfile(f"target/{name}.bin"), x, rtol=1e-12, atol=1e-16)
    data["scipy"] = times, sums
    assert all(len(t) == 9 for t, _ in data.values())
    assert len({v for _, checks in data.values() for v in checks}) == 1, data
    med = {k: statistics.median(v[0]) for k, v in data.items()}
    report = {
        "host": platform.platform(), "cpu": command("sysctl", "-n", "machdep.cpu.brand_string")
        if platform.system() == "Darwin" else platform.processor() or platform.machine(),
        "rust": command("rustc", "-V"), "clang": command("clang", "--version").splitlines()[0],
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "states": n, "steps": 1000, "warmups": 1, "runs": 9,
        "samples_ns": {k: v[0] for k, v in data.items()}, "median_ns": med,
        "checksum": {k: v[1][0] for k, v in data.items()},
        "rust_speedup": {k: v / med["rust"] for k, v in med.items() if k != "rust"},
    }
    Path("benchmarks/results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(med, report["rust_speedup"])


if __name__ == "__main__":
    benchmark()
