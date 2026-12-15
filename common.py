from pathlib import Path
import csv
import hashlib
import sys
import math
import numpy as np

from scipy.fft import fft, ifft, rfft, irfft, fft2, ifft2, next_fast_len
from scipy.integrate import DOP853

LAM = 0.3
C = 0.5
REFERENCE = (2.5e-13, 2e-15, 0.25)
CHECK = (2e-11, 2e-13, 0.5)


def initial_coefficients(n):
    yield 0, 0, 0.7, 0
    for (x, y), a in [((1, 0), 0.1), ((0, 1), 0.08), ((1, 1), 0.05)]:
        yield x, y, a / 2, 0
        yield -x, -y, a / 2, 0
    for sx in (-1, 1):
        yield sx, -sx, 0, sx * 0.04 / 2j
    for m in range(2, math.isqrt(n * n // 2) + 1):
        for sx in (-1, 1):
            for sy in (-1, 1):
                yield sx * m, sy * m, 0.01 * m ** (-1.8) / 4, 0.003 * m ** (
                    -0.8
                ) * sx / 4j


def strip(n, size, mean):
    ell = np.arange(-4 * n, 4 * n + 1)
    a = np.zeros(size, complex)
    a[0] = mean
    odd = ell[ell % 2 != 0]
    a[odd % size] = LAM / (np.pi * 1j * odd)
    return a


class Galerkin:

    def __init__(self, n):
        self.n = n
        rr = np.arange(-n, n + 1)
        aa, bb = np.meshgrid(rr, rr, indexing="ij")
        keep = aa * aa + bb * bb <= n * n
        self.k1 = aa[keep]
        self.k2 = bb[keep]
        self.w = np.sqrt(1.0 + self.k1**2 + self.k2**2)
        self.shape = (next_fast_len(8 * n + 1), next_fast_len(4 * n + 1))
        self.size = np.prod(self.shape)
        self.ix = self.k1 % self.shape[0]
        self.iy = self.k2 % self.shape[1]
        agrid = strip(n, self.shape[0], 1.5 * LAM)
        self.apoly = (np.fft.ifft(agrid) * self.shape[0]).real[:, None]

    def force(self, z):
        spec = np.zeros(self.shape, complex)
        spec[self.ix, self.iy] = z / self.w
        u = (ifft2(spec) * self.size).real
        fc = fft2(self.apoly * u**3) / self.size
        return fc[self.ix, self.iy]

    def initial(self):
        lookup = {(x, y): k for k, (x, y) in enumerate(zip(self.k1, self.k2))}
        z = np.zeros(len(self.w), complex)
        for x, y, u, v in initial_coefficients(self.n):
            k = lookup[x, y]
            z[k] = self.w[k] * u - 1j * v
        return z


def crosscheck():
    g = Galerkin(2)
    rng = np.random.default_rng(6712)
    u = (rng.normal(size=len(g.w)) + 1j * rng.normal(size=len(g.w))) * 0.01
    dic = {(int(x), int(y)): q for x, y, q in zip(g.k1, g.k2, u)}
    realdic = {k: 0.5 * (q + np.conj(dic[-k[0], -k[1]])) for k, q in dic.items()}
    cube = {}
    for k1, u1 in realdic.items():
        for k2, u2 in realdic.items():
            for k3, u3 in realdic.items():
                pos = (k1[0] + k2[0] + k3[0], k1[1] + k2[1] + k3[1])
                cube[pos] = cube.get(pos, 0) + u1 * u2 * u3
    out = []
    for k1, k2 in zip(g.k1, g.k2):
        val = 0j
        for (j1, j2), q in cube.items():
            ell = int(k1 - j1)
            if j2 != k2:
                continue
            coeff = (
                1.5 * LAM if ell == 0 else LAM / (np.pi * 1j * ell) if ell % 2 else 0
            )
            val += coeff * q
        out.append(val)
    residual = float(np.linalg.norm(g.force(g.w * u) - np.array(out)))
    assert residual < 1e-12
    assert (
        np.linalg.norm([realdic[k] - np.conj(realdic[-k[0], -k[1]]) for k in realdic])
        < 1e-12
    )
    print("Direct convolution residual", residual)


class SparseInitial:
    def __init__(self, g):
        values = {}
        for x, y, u, v in initial_coefficients(g.n):
            k = g.index(x, y)
            values[k] = g.w[k] * u - 1j * v
        self.indices = np.array(sorted(values), dtype=np.int64)
        self.values = np.array([values[k] for k in self.indices], dtype=complex)
        self.w = g.w[self.indices]
        col = np.searchsorted(g.offset, self.indices, side="right") - 1
        self.y = col - g.n
        self.x = self.indices - g.offset[col] - g.rad[col]
        self.pos = np.flatnonzero(self.y >= 0)
        self.mirror = np.searchsorted(self.indices, g.modes - 1 - self.indices)
        assert np.array_equal(self.indices[self.mirror], g.modes - 1 - self.indices)
        self.U = float(np.abs(self.values / self.w).sum())
        self.energy = float(np.linalg.norm(self.values))

    def coefficients(self, t):
        values = self.phase(t)
        p = self.pos
        real = (values[p] + np.conj(values[self.mirror[p]])) / (2 * self.w[p])
        return (self.x[p], self.y[p], real)

    def phase(self, t):
        return self.values * np.exp(1j * t * self.w)


class Packed:

    def __init__(self, n, workers=4, batch=64, rows=128):
        self.n = n
        self.workers = workers
        self.batch = batch
        self.rows = rows
        self.rad = np.array(
            [math.isqrt(n * n - y * y) for y in range(-n, n + 1)], dtype=np.int64
        )
        self.offset = np.r_[0, np.cumsum(2 * self.rad + 1)]
        self.modes = int(self.offset[-1])
        self.w = np.empty(self.modes, dtype=float)
        for col, y in enumerate(range(-n, n + 1)):
            x = np.arange(-self.rad[col], self.rad[col] + 1, dtype=float)
            self.w[self.offset[col] : self.offset[col + 1]] = np.sqrt(1 + x * x + y * y)
        self.shape = (next_fast_len(8 * n + 1), next_fast_len(4 * n + 1))
        ac = strip(n, self.shape[0], 0.45)
        self.a_l1 = float(np.abs(ac).sum())
        self.apoly = ifft(ac, norm="forward").real
        self.work = np.empty((self.shape[0], n + 1), complex)

    def index(self, x, y):
        c = y + self.n
        if not -self.n <= y <= self.n or abs(x) > self.rad[c]:
            raise IndexError((x, y))
        return int(self.offset[c] + x + self.rad[c])

    def force(self, z=None, *, sparse=None, t=0):
        m1, m2 = self.shape
        n = self.n
        triples = sparse.coefficients(t) if sparse is not None else None
        for low in range(0, n + 1, self.batch):
            high = min(low + self.batch, n + 1)
            block = np.zeros((m1, high - low), complex)
            if triples is not None:
                x, y, v = triples
                keep = (y >= low) & (y < high)
                block[x[keep] % m1, y[keep] - low] = v[keep]
            else:
                for y in range(low, high):
                    c = y + n
                    a = int(self.offset[c])
                    b = int(self.offset[c + 1])
                    r = int(self.rad[c])
                    vals = (
                        z[a:b] + np.conj(z[self.modes - b : self.modes - a][::-1])
                    ) / (2 * self.w[a:b])
                    block[: r + 1, y - low] = vals[r:]
                    if r:
                        block[-r:, y - low] = vals[:r]
            self.work[:, low:high] = ifft(
                block, axis=0, norm="forward", workers=self.workers, overwrite_x=True
            )
            del block
        for low in range(0, m1, self.rows):
            high = min(low + self.rows, m1)
            block = np.zeros((high - low, m2 // 2 + 1), complex)
            block[:, : n + 1] = self.work[low:high, :]
            u = irfft(
                block,
                n=m2,
                axis=1,
                norm="forward",
                workers=self.workers,
                overwrite_x=True,
            )
            del block
            np.power(u, 3, out=u)
            u *= self.apoly[low:high, None]
            f = rfft(u, axis=1, norm="forward", workers=self.workers, overwrite_x=True)
            self.work[low:high, :] = f[:, : n + 1]
            del u, f
        out = np.empty(self.modes, complex)
        for low in range(0, n + 1, self.batch):
            high = min(low + self.batch, n + 1)
            block = fft(
                self.work[:, low:high], axis=0, norm="forward", workers=self.workers
            )
            for y in range(low, high):
                c = y + n
                a = int(self.offset[c])
                b = int(self.offset[c + 1])
                r = int(self.rad[c])
                vals = np.r_[
                    block[-r:, y - low] if r else np.empty(0, complex),
                    block[: r + 1, y - low],
                ]
                out[a:b] = vals
                if y:
                    out[self.modes - b : self.modes - a] = np.conj(vals[::-1])
            del block
        return out


def samples(g, z0, end, rho, settings, times):
    def rhs(t, z):
        phase = np.exp(1j * t * g.w)
        f = g.force(phase * z)
        if isinstance(g, Packed):
            return (f * np.conj(phase)) * (1j * rho)
        return 1j * rho * np.conj(phase) * f

    rtol, atol, limit = settings
    solver = DOP853(
        rhs, 0.0, z0, end, rtol=rtol, atol=atol, max_step=limit / math.sqrt(1 + g.n**2)
    )
    for t in times:
        while solver.t < t:
            message = solver.step()
            if solver.status == "failed":
                raise RuntimeError(message)
            dense = solver.dense_output()
        yield dense(t)


root = Path(__file__).resolve().parent
out = root / "build"
out.mkdir(exist_ok=True)


def read(n, folder=root / "data"):
    with (folder / (n + ".csv")).open(encoding="utf8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def table(n, rows):
    with (out / ("table" + n + ".csv")).open("w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows(rows)


def save(name, rows):
    target = out / (name + ".csv")
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(target)


def sci(x):
    return f"{x:.3e}"


def order(prev, x, field):
    if not prev:
        return "--"
    return format(
        math.log(prev[field] / x[field]) / math.log(prev["tau"] / x["tau"]), ".3f"
    )


def mode():
    if sys.argv[1:] not in ([], ["--archive"], ["--resume"]):
        raise SystemExit("Use no argument, --archive or --resume.")
    return sys.argv[1] if len(sys.argv) > 1 else "compute"


def checkpoint(section, files, option):
    stamp = out / f"{section}.sha256"
    digest = hashlib.sha256(
        b"".join(f.read_bytes() for f in sorted(root.glob("*.py")))
    ).hexdigest()
    if option == "--resume" and stamp.exists():
        if stamp.read_text() != digest:
            raise ValueError(f"Run {section} again after a source change.")
        return
    for file in files:
        (out / (file + ".csv")).unlink(missing_ok=True)
    stamp.write_text(digest)
