import math
import numpy as np
from common import (
    C,
    CHECK,
    REFERENCE,
    Galerkin,
    Packed,
    SparseInitial,
    samples,
    checkpoint,
    crosscheck,
    mode,
    out,
    read,
    save,
    table,
    order,
    sci,
)
from plots import plots

T = 0.5
RHO_VALUES = (1.0, 0.5, 0.25)
LONG_N = (8, 16, 32, 64, 128)
LEVELS = (1, 2, 4)
HISTORY_N = 64


def trajectory(g, z0, rho, end, base, keep):
    refinement = max(LEVELS)
    finest = base * refinement
    times = np.arange(1, finest + 1) * (end / finest)
    times[-1] = end
    check = samples(g, z0, end, rho, CHECK, times)
    ref = samples(g, z0, end, rho, REFERENCE, times)
    states = {lev: z0.copy() for lev in LEVELS}
    steps = {lev: end / (base * lev) for lev in LEVELS}
    phases = {lev: np.exp(0.5j * dt * g.w) for lev, dt in steps.items()}
    kicks = {lev: 1j * rho * dt for lev, dt in steps.items()}
    maxima = dict.fromkeys(LEVELS, 0.0)
    gap = 0.0
    hist = []
    if keep:
        hist.append(dict(rho=rho, n=0, error=0.0))

    for j, (t, coarse, fine) in enumerate(zip(times, check, ref, strict=True), 1):
        diff = np.linalg.norm(fine - coarse)
        exact = fine * np.exp(1j * t * g.w)
        if not math.isfinite(diff):
            raise ArithmeticError((g.n, rho, j))
        gap = max(gap, diff)
        for lev, state in states.items():
            if j % (refinement // lev):
                continue
            half = phases[lev]
            state *= half
            state += kicks[lev] * g.force(state)
            state *= half
            err = float(np.linalg.norm(state - exact))
            if not math.isfinite(err):
                raise ArithmeticError((g.n, rho, j, lev))
            maxima[lev] = max(maxima[lev], err)
            if keep and lev == 1:
                hist.append(dict(rho=rho, n=j // refinement, error=err))
    return maxima, float(gap), hist


def long_time():
    rows, history = [], []
    for n in LONG_N:
        if n < 128:
            g = Galerkin(n)
            z0 = g.initial()
        else:
            g = Packed(n)
            sp = SparseInitial(g)
            z0 = np.zeros(g.modes, complex)
            z0[sp.indices] = sp.values
        for rho in RHO_VALUES:
            end = T / rho
            base = math.ceil(end * math.sqrt(1 + n * n) / C)
            maxima, gap, hist = trajectory(g, z0, rho, end, base, n == HISTORY_N)
            history.extend(hist)
            for lev, err in maxima.items():
                steps = base * lev
                rows.append(
                    dict(
                        N=n,
                        rho=rho,
                        tau=end / steps,
                        steps=steps,
                        energy_error_max=err,
                        refinement_difference_max=gap,
                    )
                )
            print("Long time", n, rho, maxima, gap, flush=True)
    return rows, history


def main(option):
    if option == "--archive":
        long, hist = read("long"), read("history")
    else:
        checkpoint("ex2", ("long", "history"), option)
        crosscheck()
        if (out / "long.csv").exists():
            long, hist = read("long", out), read("history", out)
        else:
            long, hist = long_time()
            save("history", hist)
            save("long", long)
    assert len(long) == 45 and len(hist) == 454
    assert all(
        (x["refinement_difference_max"] <= 0.01 * x["energy_error_max"] for x in long)
    )
    t2 = [["rho", "tau_16", "E_16", "order_16", "tau_128", "E_128", "order_128"]]
    maxima = []
    for rho in RHO_VALUES:
        rows = [[rho] for _ in LEVELS]
        for n in LONG_N:
            batch = sorted(
                [x for x in long if x["rho"] == rho and x["N"] == n],
                key=lambda x: x["steps"],
            )
            assert len(batch) == len(LEVELS)
            a = batch[0]
            scale = rho * a["tau"] ** 2 * (1 + math.sqrt(n))
            maxima.append(
                dict(N=n, rho=rho, normalized_error=a["energy_error_max"] / scale)
            )
            if n == HISTORY_N:
                for item in hist:
                    if item["rho"] == rho:
                        item.update(
                            scaled_time=rho * item["n"] * a["tau"],
                            normalized_error=item["error"] / scale,
                        )
            if n in [16, 128]:
                prev = None
                for row, x in zip(rows, batch):
                    row.extend(
                        [
                            sci(x["tau"]),
                            sci(x["energy_error_max"]),
                            order(prev, x, "energy_error_max"),
                        ]
                    )
                    prev = x
        t2 += rows
    table("2", t2)
    plots(2, maxima, out, hist)


if __name__ == "__main__":
    main(mode())
