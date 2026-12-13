"""Rebuild LitePert-MV Figures 2 through 5 from the published summary tables.

Run python scripts/plot.py for all four or python scripts/plot.py 2 4 for a subset.
The script reads results/*.csv and writes PDF, SVG and 600 dpi PNG to replots/.
Text metrics can vary across systems. The original print figures use Arial.
"""

from pathlib import Path
import argparse
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator
from PIL import Image
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "results"
OUT = ROOT / "replots"
INK = "#242427"
RED = "#8B3645"
LIGHT = "#C7C9CB"
GREY = "#54575C"
GRID = "#D9DADB"
FAINT = "#B7B8BA"


def table(name):
    return pd.read_csv(HOME / (name + ".csv"), float_precision="round_trip")


def canvas(h):
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 9.0,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "axes.titleweight": "normal",
            "axes.labelsize": 9,
            "axes.titlesize": 9.6,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.4,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.linewidth": 0.60,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "axes.spines.right": True,
            "axes.spines.top": True,
            "axes.axisbelow": True,
            "legend.fontsize": 8.9,
            "legend.frameon": False,
            "legend.borderpad": 0.35,
            "svg.fonttype": "none",
            "svg.hashsalt": "LP2026",
            "pdf.fonttype": 42,
            "pdf.use14corefonts": False,
            "savefig.facecolor": "white",
        }
    )
    return plt.figure(figsize=(5.57, h), dpi=160)


def mark(m, c, label, white=False):
    return Line2D(
        [],
        [],
        marker=m,
        ls="none",
        ms=5.8 if m == "o" else 5.1,
        markerfacecolor="white" if white else c,
        markeredgecolor=c,
        mew=1.05,
        label=label,
    )


def legend(f, items, x=0.54, y=1.0):
    f.legend(
        handles=items,
        loc="upper center",
        bbox_to_anchor=(x, y),
        ncol=len(items),
        columnspacing=1.55,
        handlelength=1.3,
        handletextpad=0.38,
        borderaxespad=0.18,
    )


def grid(a, axis="y"):
    a.grid(visible=True, axis=axis, alpha=1, color=GRID, lw=0.48, ls="-")


def title(a, t):
    a.set_title(t, pad=5, fontsize=9.7, fontweight="bold")


def finish(f, n):
    f.canvas.draw()
    render = f.canvas.get_renderer()
    for t in f.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text().strip():
            box = t.get_window_extent(render)
            assert t.get_size() >= 8.0 and not any("\u3400" <= x <= "\u9fff" for x in t.get_text())
            assert (
                box.xmin >= 0
                and box.ymin >= 0
                and box.xmax <= f.bbox.width + 1
                and box.ymax <= f.bbox.height + 1
            ), (t.get_text(), box, f.bbox)
    path = OUT / f"fig{n}"
    for ext in ("pdf", "svg", "png"):
        f.savefig(path.with_suffix("." + ext), bbox_inches="tight", pad_inches=0.035, dpi=600)
    plt.close(f)
    png = path.with_suffix(".png")
    with Image.open(png) as rgba:
        img = rgba.convert("RGB")
    img.save(png, dpi=(600, 600))
    print(f"Saved Figure {n} to {OUT.name}/ ({img.width} x {img.height} px)")


def performance():
    """Paired bootstrap reductions relative to each baseline on the same scale."""
    df = table("mv_independent_summary")
    df = df[
        (df.metric == "mse_reduction_pct")
        & (df["first"] == "mv")
        & df.second.isin(["litepert", "hybrid50"])
    ]
    assert not df.duplicated(["kind", "dataset", "second"]).any()
    assert len(df) == 16 and (df.resamples == 10000).all() and (df.confidence == 0.95).all()
    f = canvas(2.43)
    labels = ["Adamson", "Norman", "RPE1", "Overall"]
    legend(f, [mark("o", RED, "vs. LitePert"), mark("s", GREY, "vs. equal mix", True)], x=0.55)
    for i, (k, t) in enumerate(
        [("standard", "(a)  Standard split"), ("module", "(b)  GO holdout")]
    ):
        a = f.add_axes([0.145 + 0.433 * i, 0.228, 0.399, 0.476])
        title(a, t)
        a.set(xlim=(-8, 34), ylim=(-0.55, 3.55))
        a.set_xticks([0, 10, 20, 30])
        a.set_yticks([3, 2, 1, 0], labels if i == 0 else [""] * 4)
        a.tick_params(axis="y", length=0, pad=4)
        if i == 0:
            a.get_yticklabels()[-1].set_fontweight("bold")
        grid(a, "x")
        a.axvline(0, color="#78797A", lw=0.74, ls="--")
        a.axhline(0.5, color=FAINT, lw=0.68)
        for pos, ds in zip([3, 2, 1, 0], ["adamson", "norman", "replogle_rpe1_essential", "all"]):
            u = df[(df.kind == k) & (df.dataset == ds)].set_index("second")
            for name, y, m, c, fill in [
                ("litepert", pos + 0.155, "o", RED, RED),
                ("hybrid50", pos - 0.155, "s", GREY, "white"),
            ]:
                r = u.loc[name]
                assert -8 <= r.ci_low <= r.estimate <= r.ci_high <= 34
                a.errorbar(
                    r.estimate,
                    y,
                    xerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]],
                    fmt=m,
                    ms=5.0 if m == "o" else 4.45,
                    mfc=fill,
                    mec=c,
                    mew=0.93,
                    elinewidth=1.05,
                    ecolor=c,
                    capsize=2.05,
                    ls="none",
                    zorder=4,
                )
    f.text(0.56, 0.023, "MSE reduction (%)", ha="center", va="bottom", fontsize=9.3)
    finish(f, 2)


def transfer():
    """Compare annotations and matched references with nominal 95% intervals."""
    d = table("reverse_contrasts")
    raw = table("reverse_summary")

    def matched(x):
        return x[(x.task == "matched") & (x.panel == "full") & (x.budget == "all")]

    d = matched(d)
    d = d[
        d.edge.isin(
            [
                "annotation_given_reference",
                "reference_given_annotation",
                "annotation_alone",
                "reference_alone",
            ]
        )
    ]
    raw = matched(raw)
    raw = raw[raw.arm.isin(["none", "annotation", "reference", "both"])]
    assert len(d) == len(raw) == 8
    assert not d.duplicated(["dataset", "first", "second"]).any()
    assert not raw.duplicated(["dataset", "arm"]).any()
    assert (d.n_boot == 10000).all() and (d.n_folds == 5).all() and (d.n_test == 843).all()
    f = canvas(2.22)
    legend(f, [mark("o", RED, "K562"), mark("s", GREY, "RPE1", True)], x=0.55)
    for j, (ttl, lab, comparison) in enumerate(
        [
            (
                "(a)  Adding annotations",
                ["No reference", "With reference"],
                [("annotation", "none"), ("both", "reference")],
            ),
            (
                "(b)  Adding a reference",
                ["No annotations", "With annotations"],
                [("reference", "none"), ("both", "annotation")],
            ),
        ]
    ):
        a = f.add_axes([0.112 + j * 0.459, 0.171, 0.414, 0.515])
        title(a, ttl)
        a.set(xlim=(-0.4, 1.4), ylim=(-1.5, 32))
        a.set_yticks([0, 10, 20, 30])
        a.set_xticks([0, 1], lab)
        if not j:
            a.set_ylabel("MSE reduction (%)", labelpad=4)
        else:
            a.tick_params(labelleft=False)
        grid(a)
        for ds, m, c, fc, delta, ls in [
            ("rpe1", "s", GREY, "white", 0.06, "--"),
            ("k562", "o", RED, RED, -0.06, "-"),
        ]:
            ep = []
            data = raw[raw.dataset == ds].set_index("arm").mse
            for x, (first, second) in enumerate(comparison):
                r = d[(d.dataset == ds) & (d["first"] == first) & (d.second == second)].iloc[0]
                v, lo, hi = r.mse_reduction_pct, r.mse_reduction_pct_lo95, r.mse_reduction_pct_hi95
                assert (
                    np.isclose(v, 100 * (1 - data[first] / data[second])) and 0 <= lo < v < hi <= 32
                )
                ep.append(v)
                a.errorbar(
                    x + delta,
                    v,
                    yerr=[[v - lo], [hi - v]],
                    fmt=m,
                    ms=5.25 if m == "o" else 4.75,
                    mfc=fc,
                    mec=c,
                    mew=1,
                    ecolor=c,
                    elinewidth=1,
                    capsize=2.3,
                    zorder=5,
                )
            a.plot([delta, 1 + delta], ep, ls=ls, lw=1.0, color=c, zorder=2)
    finish(f, 3)


def runtime():
    """Keep the five fold scores and sum the fold medians for elapsed time."""
    main = table("joint_summary").set_index("arm")
    parts = table("joint_folds")
    arms = ["neural300", "prior300", "prior8", "base", "mv300", "mv8", "joint300", "joint8"]
    assert (main.n_test == 843).all() and (main.n_timings == 15).all() and len(parts) == 40
    f = canvas(3.03)
    legend(f, [mark("o", GREY, "Test group", True), mark("D", RED, "Overall")], x=0.55)
    fields = [
        ("mse", "1,000 × MSE", 1000, (3.72, 6.47), [4, 5, 6]),
        ("delta_pearson", "ΔPearson", 1, (0.379, 0.592), [0.40, 0.48, 0.56]),
        ("sum_fold_median_ms", "Time (s)", 0.001, (0.055, 100), [0.1, 1, 10, 100]),
    ]
    pos = np.array([0, 1.1, 2.0, 3.1, 4.2, 5.1, 6.2, 7.1])
    for k, (col, name, fac, lim, tick) in enumerate(fields):
        a = f.add_axes([0.211, 0.662 - 0.244 * k, 0.763, 0.212])
        a.set_xlim(-0.51, 7.59)
        if k == 2:
            a.set_yscale("log")
            a.yaxis.set_minor_locator(NullLocator())
        a.set_ylim(*lim)
        a.set_yticks(tick, [str(i) if k != 1 else "%.2f" % i for i in tick])
        a.set_xticks(
            pos,
            (
                [
                    "LitePert\n300",
                    "Prior\n300",
                    "Prior\n8",
                    "Reg.\n–",
                    "Mix\n300",
                    "Mix\n8",
                    "Mix+\n300",
                    "Mix+\n8",
                ]
                if k == 2
                else [""] * 8
            ),
        )
        a.tick_params(axis="x", length=0, pad=4)
        a.tick_params(axis="y", pad=2)
        a.text(-0.078, 0.50, name, ha="right", va="center", transform=a.transAxes, fontsize=8.4)
        grid(a)
        for sep in [0.55, 2.55, 3.65, 5.65]:
            a.axvline(sep, lw=0.48, ls="--", color=FAINT)
        for x, arm in zip(pos, arms):
            g = parts[parts.arm == arm].sort_values("fold")
            assert len(g) == 5 and g.n_test.sum() == 843 and g.n_reps.sum() == 15
            est = main.at[arm, col] * fac
            if k < 2:
                pts = g[col].to_numpy() * fac
                assert (
                    np.isclose(np.average(pts, weights=g.n_test), est)
                    and (pts > lim[0]).all()
                    and (pts < lim[1]).all()
                )
                a.plot(
                    x + np.linspace(-0.31, 0.09, 5),
                    pts,
                    ls="none",
                    marker="o",
                    mec=GREY,
                    mew=0.72,
                    mfc="white",
                    ms=3.1,
                )
            else:
                assert np.isclose(est, g.median_ms.sum() / 1000)
            a.plot(
                x + 0.24 if k < 2 else x,
                est,
                marker="D",
                mec="white",
                mew=0.42,
                mfc=RED,
                ms=5.7,
                ls="none",
                zorder=6,
            )
    finish(f, 4)


def language():
    """Bars show the two-round mean. Whiskers span the observed round scores."""
    d = table("arena")
    assert d.n.sum() == 4416 and (d.full - d.n).sum() == 16
    f = canvas(2.45)
    labels = ["Cell type", "Generation", "Description", "Perturbation", "Science QA"]
    cols = [("ds", "deepseek-v4-pro", RED), ("gpt", "gpt-6.2-sol", LIGHT)]
    legend(
        f, [Patch(facecolor=c, edgecolor=INK, lw=0.55, label=title) for m, title, c in cols], x=0.54
    )
    a = f.add_axes([0.109, 0.16, 0.863, 0.658])
    x = np.arange(5)
    a.set(xlim=(-0.52, 4.52), ylim=(0, 100))
    a.set_yticks([0, 20, 40, 60, 80, 100])
    a.set_ylabel("Score", labelpad=3)
    a.set_xticks(x, labels)
    a.tick_params(axis="x", length=0, pad=5)
    grid(a)
    for j, (model, label, c) in enumerate(cols):
        frame = d[d.model == model].set_index("task").loc[["CTA", "CG", "CC", "PP", "SQA"]]
        limits = frame[["run1_raw", "run2_raw"]].to_numpy() * 20 / frame.n.to_numpy()[:, None]
        assert np.allclose(limits.mean(axis=1), frame.score)
        for i, (mean, runs) in enumerate(zip(frame.score, limits)):
            center = x[i] + (j - 0.5) * 0.368
            a.bar(center, mean, 0.336, color=c, edgecolor=INK, lw=0.5, zorder=2)
            a.vlines(center, min(runs), max(runs), color=INK, lw=0.78, zorder=3)
            for y in runs:
                a.hlines(y, center - 0.056, center + 0.056, lw=0.61, color=INK, zorder=3)
            a.text(center, max(runs) + 2, f"{mean:.2f}", ha="center", va="bottom", fontsize=8.05)
    finish(f, 5)


def main():
    funcs = {2: performance, 3: transfer, 4: runtime, 5: language}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "figures", type=int, nargs="*", metavar="N", help="Any of 2, 3, 4, 5. Default: all."
    )
    ns = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O to keep validation enabled.")
    if any(i not in funcs for i in ns.figures):
        parser.error("Select figures 2 through 5.")
    OUT.mkdir(exist_ok=True)
    for number in dict.fromkeys(ns.figures or funcs):
        funcs[number]()


if __name__ == "__main__":
    main()
