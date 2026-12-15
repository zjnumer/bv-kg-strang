import math
import matplotlib as mpl

mpl.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

mpl.rcParams.update(
    {
        "pgf.texsystem": "xelatex",
        "pgf.rcfonts": False,
        "pgf.preamble": "\\usepackage{fix-cm,amsmath}",
        "text.usetex": True,
        "font.family": "serif",
        "axes.unicode_minus": False,
        "path.simplify": False,
    }
)


def plots(number, first, out, second=None):
    W = 469.57 * 0.48 / 72
    left, right, bottom, top = (31.0, 4.0, 17.8, 11.6)
    width = W * 72 - left - right
    height = width * 3 / 4
    H = (height + bottom + top) / 72
    rect = [left / (W * 72), bottom / (H * 72), width / (W * 72), height / (H * 72)]
    assert math.isclose(width / height, 4 / 3)
    assert rect[2] * rect[3] >= 0.62
    u = 72.27 / 72
    for i, (name, x, y, xlab, ylab, loc, xl, yl) in enumerate(
        [
            (
                "fig1a",
                "tau",
                "energy_error",
                "$\\tau_N$",
                "$E_1$",
                "upper left",
                (0.0008, 0.045),
                (4e-11, 6e-06),
            ),
            (
                "fig1b",
                "N",
                "scaled_energy_error",
                "$N$",
                "$\\widetilde E_1$",
                "lower left",
                (13, 650),
                (0, 0.00046),
            ),
            (
                "fig2a",
                "N",
                "normalized_error",
                "$N$",
                "$\\widetilde E_{N,\\rho,\\tau}$",
                "upper right",
                (6.5, 160),
                (0, 0.0105),
            ),
            (
                "fig2b",
                "scaled_time",
                "normalized_error",
                "$\\rho t_n$",
                "$\\widetilde e_n$",
                "upper left",
                (0, 0.51),
                (0, 0.0036),
            ),
        ]
    ):
        if i // 2 + 1 != number:
            continue
        series = second if i == 3 else first
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes(rect)
        ax.set(
            xscale="log" if i < 3 else "linear",
            yscale="linear" if i else "log",
            xlim=xl,
            ylim=yl,
        )
        ax.spines[["top", "right"]].set_visible(False)
        for s in ax.spines.values():
            s.set_linewidth(0.55)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e5e8", lw=0.42)
        ax.tick_params(
            which="both",
            direction="in",
            width=0.52,
            length=2.5,
            pad=2,
            labelsize=6.5 * u,
        )
        ax.tick_params(which="minor", length=1.35, width=0.38)
        if i:
            fmt = ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((0, 0) if i == 1 else (-3, -3))
            ax.yaxis.set_major_formatter(fmt)
            ax.yaxis.offsetText.set_fontsize(6.5 * u)
        if i in [1, 2]:
            ns = sorted({int(row["N"]) for row in series})
            ax.set_xticks(ns, [f"${n}$" for n in ns])
            ax.set_xticks([], minor=True)
        if i == 2:
            ax.set_yticks([0, 0.002, 0.004, 0.006, 0.008, 0.01])
        if i == 3:
            ax.set_yticks([0, 0.001, 0.002, 0.003])
            ax.set_xticks(
                [j / 10 for j in range(6)], ["$0$"] + [f"$0.{k}$" for k in range(1, 6)]
            )
        for j, rho in enumerate(sorted({row["rho"] for row in series}, reverse=True)):
            g = sorted([r for r in series if r["rho"] == rho], key=lambda r: r[x])
            assert len(g) == [6, 6, 5, [66, 130, 258][j]][i], len(g)
            if i == 3:
                assert math.isclose(
                    max((r[y] for r in g)),
                    next((r[y] for r in first if r["rho"] == rho and r["N"] == 64)),
                )
            ax.plot(
                [r[x] for r in g],
                [r[y] for r in g],
                lw=0.8,
                ls=[(0, (4, 2.6)), "-", (0, (1.5, 2))][j],
                color=["#ef2327", "#2249ef", "#f38826"][j],
                zorder=(6 if i == 1 and j == 2 else 5 - j),
                label=f"$\\rho={rho:g}$",
            )
        if not i:
            ax.plot(
                [0.00095, 0.029],
                [1.1e-05 * t**1.5 for t in (0.00095, 0.029)],
                ":",
                lw=0.8,
                color=".24",
                label="$3/2$ slope",
            )
        ax.set_xlabel(xlab, fontsize=7 * u, labelpad=1.5)
        ax.set_ylabel(ylab, fontsize=7 * u, labelpad=1)
        leg = ax.legend(
            loc=loc,
            frameon=False,
            fontsize=6.5 * u,
            handlelength=1.7,
            handletextpad=0.45,
            labelspacing=0.25,
            borderpad=0.15,
        )
        fig.draw_without_rendering()
        ren = fig.canvas.get_renderer()
        for line in ax.lines:
            assert (
                not line.get_path()
                .transformed(line.get_transform())
                .intersects_bbox(leg.get_window_extent(ren), filled=False)
            ), name
        labels = [ax.xaxis.label, ax.yaxis.label, ax.yaxis.offsetText]
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = axis.get_view_interval()
            labels.extend(
                (
                    a
                    for v, a in zip(axis.get_ticklocs(), axis.get_ticklabels())
                    if lo <= v <= hi
                )
            )
        for a in labels:
            box = a.get_window_extent(ren)
            if a.get_text():
                assert fig.bbox.contains(*box.p0) and fig.bbox.contains(*box.p1), (
                    name,
                    a.get_text(),
                    box,
                )
        fig.savefig(out / (name + ".pdf"))
        plt.close(fig)
