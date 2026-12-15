import math
import tempfile
import shutil
import psutil
from scipy.fft import next_fast_len
import numpy as np
from numpy.polynomial.legendre import leggauss
from common import (
    C,
    REFERENCE,
    CHECK,
    Galerkin,
    Packed,
    SparseInitial,
    samples,
    crosscheck,
    checkpoint,
    mode,
    out,
    read,
    save,
    table,
    sci,
)

BLOCK = 262144


def distance(a, b):
    total = 0.0
    for k in range(0, len(a), BLOCK):
        delta = a[k : k + BLOCK] - b[k : k + BLOCK]
        total += float(np.vdot(delta, delta).real)
    return math.sqrt(total)


def frozen_steps(n, rhos, out):
    orders = (8, 12) if n == 1024 else (6, 8)
    tau = C / math.sqrt(1 + n * n)
    modes = sum(2 * math.isqrt(n * n - y * y) + 1 for y in range(-n, n + 1))
    workspace = 16 * next_fast_len(8 * n + 1) * (n + 1) + 24 * modes
    if psutil.virtual_memory().available < workspace + 1_600_000_000:
        raise MemoryError(f"Free more memory before N={n} and use --resume")
    if shutil.disk_usage(out).free < 48 * len(rhos) * modes + 500_000_000:
        raise OSError(f"Not enough scratch space for N={n}")
    g = Packed(n)
    sp = SparseInitial(g)
    radius = 1.01 * sp.U
    assert max(rhos) * tau**2 * g.a_l1 * radius**3 / 2 < radius - sp.U
    linear = sp.phase(tau)

    def rotated_force(t):
        f = g.force(sparse=sp, t=t)
        for k in range(0, g.modes, BLOCK):
            sl = slice(k, k + BLOCK)
            f[sl] *= np.exp(1j * (tau - t) * g.w[sl])
        return f

    with tempfile.TemporaryFile(dir=out) as file:
        vectors = np.memmap(
            file, dtype=complex, mode="w+", shape=(3, len(rhos), g.modes)
        )
        strang, check, ref = vectors
        mid = rotated_force(tau / 2)
        for rho, y in zip(rhos, strang):
            np.multiply(mid, 1j * rho * tau, out=y)
            y[sp.indices] += linear
        del mid
        for order, group in zip(orders, (check, ref)):
            group[:] = 0
            group[:, sp.indices] = linear
            nodes, weights = leggauss(order)
            for j, (node, weight) in enumerate(zip(nodes, weights), 1):
                f = rotated_force((node + 1) * tau / 2)
                for k in range(0, g.modes, BLOCK):
                    sl = slice(k, k + BLOCK)
                    for rho, v in zip(rhos, group):
                        v[sl] += 1j * rho * tau * weight / 2 * f[sl]
                del f
                print("Gauss", n, order, j, flush=True)

        rows = []
        for rho, y, low, high in zip(rhos, strang, check, ref):
            gap = distance(low, high)
            err = distance(y, high)
            nonlinear = 0.5 * rho**2 * g.a_l1**2 * radius**5 * tau**3
            quad = 2 * rho * tau * g.a_l1 * sp.U**3 / math.factorial(2 * orders[-1])
            rounding = max(64 * np.finfo(float).eps * (1 + sp.energy), 10 * gap)
            rows.append(
                dict(
                    N=n,
                    rho=rho,
                    tau=tau,
                    retained_modes=g.modes,
                    energy_error=err,
                    allowance=nonlinear + quad + rounding,
                )
            )
        return rows


def first_steps(rows):
    done = {int(x["N"]) for x in rows}
    for n in (64, 128, 256):
        if n in done:
            continue
        g = Galerkin(n)
        z0 = g.initial()
        tau = C / math.sqrt(1 + n * n)
        half = np.exp(0.5j * tau * g.w)
        mid = half * z0
        force = g.force(mid)
        phase = np.exp(1j * tau * g.w)
        for rho in (1.0, 0.25):
            step = half * (mid + 1j * rho * tau * force)
            low = next(samples(g, z0, tau, rho, CHECK, [tau]))
            high = next(samples(g, z0, tau, rho, REFERENCE, [tau]))
            rows.append(
                dict(
                    N=n,
                    rho=rho,
                    tau=tau,
                    retained_modes=len(g.w),
                    energy_error=float(np.linalg.norm(step - phase * high)),
                    allowance=float(np.linalg.norm(high - low)),
                )
            )
        save("large", rows)
    for n in (1024, 2048, 5793):
        if n in done:
            continue
        rows.extend(frozen_steps(n, (1.0, 0.25) if n == 5793 else (0.25,), out))
        save("large", rows)


def main(option):
    if option == "--archive":
        large = read("large")
    else:
        checkpoint("ex3", ("large",), option)
        crosscheck()
        large = read("large", out) if (out / "large.csv").exists() else []
        first_steps(large)
    assert len(large) == 10
    t3 = [["N", "rho", "retained_modes", "E1", "1e4_scaled_E1"]]
    for x in large:
        n = int(x["N"])
        err = x["energy_error"]
        offset = x["allowance"]
        scale = 10000.0 / (x["rho"] * x["tau"] ** 1.5)
        assert 0 < err < math.inf and 0 <= offset <= 0.01 * (
            err - offset if n >= 1024 else err
        )
        modes = sum((2 * math.isqrt(n * n - k * k) + 1 for k in range(-n, n + 1)))
        assert modes == x["retained_modes"]
        if n < 1024:
            value = f"{err * scale:.3f}"
            meas = sci(err)
        else:
            value = f"[{math.floor(100 * (err - offset) * scale) / 100:.2f},{math.ceil(100 * (err + offset) * scale) / 100:.2f}]"
            meas = format(err, ".0e" if n == 1024 else ".1e")
        t3.append([n, x["rho"], modes, meas, value])
    table("3", t3)


if __name__ == "__main__":
    main(mode())
