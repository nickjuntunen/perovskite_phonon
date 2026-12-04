"""Explanatory schematic (no data) of the five core design targets
(evaluate_proposals.py) and where they live in the structure and the vDOS,
plus what a "hit" means. Labels only; the explanation is in
descriptor_selection.md.

    (a) ABX3 cell: A in its X cage, B in the BX6 octahedron
    (b) cartoon vDOS with the A/B/X projections and the four scalar targets
        log_omega_log, rel_centroid_A, rel_width_A, rel_centroid_B
    (c) the shape axis: log-W2 distance between a structure's and the target's
        ln Q(p)/omega_log (the two lowest levels, p < 1/32, dropped)
    (d) a target is a point; a hit is within 2 MLIP-noise units on every axis,
        the shape axis being a distance (>= 0)

Usage:
    uv run python3 scripts/analysis/plot_target_schematic.py [--out PATH]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GREY, BLUE, ORANGE, AQUA, INK = "#8a8984", "#2a78d6", "#eb6834", "#1baf7a", "#333333"
MUTED = "#6b6a66"
COL = {"A": ORANGE, "B": BLUE, "X": AQUA}


def arrow(ax, p, q, color=INK, style="<|-|>", lw=1.4, ms=10, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, **kw))


def structure(ax):
    """Cubic ABX3, viewed down [001]: B at the centre, X on the face centres
    (in-plane four plus the apical pair, drawn as one), A on the corners."""
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec="#cfcfca", lw=1.0, ls="--"))
    oct_ = Polygon([(0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)], closed=True,
                   fc=BLUE, alpha=0.10, ec=BLUE, lw=1.2)
    ax.add_patch(oct_)
    for x, y in [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)]:
        ax.plot([0.5, x], [0.5, y], color=BLUE, lw=2, alpha=0.5, zorder=1)
    for x, y in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        ax.add_patch(Circle((x, y), 0.105, fc=ORANGE, ec="white", lw=2, zorder=3))
    for x, y in [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)]:
        ax.add_patch(Circle((x, y), 0.065, fc=AQUA, ec="white", lw=2, zorder=3))
    ax.add_patch(Circle((0.5, 0.5), 0.075, fc=BLUE, ec="white", lw=2, zorder=4))

    # A rattling in its cage
    arrow(ax, (-0.17, -0.17), (0.17, 0.17), color=ORANGE, lw=1.8, zorder=5)
    ax.text(-0.04, -0.29, "A rattling", ha="center", va="top", fontsize=9.5, color=INK)
    # B-X stretch
    arrow(ax, (1.0, 0.5), (1.22, 0.5), color=AQUA, lw=1.8, zorder=5)
    arrow(ax, (0.5, 0.5), (0.68, 0.5), color=BLUE, style="-|>", lw=1.8, zorder=5)
    ax.text(1.27, 0.5, "B–X stretch", ha="left", va="center", fontsize=9.5, color=INK)
    ax.text(0.5, 1.2, "BX$_6$ octahedron", ha="center", va="bottom", fontsize=9.5, color=BLUE)
    ax.plot([0.5, 0.5], [1.07, 1.18], color=BLUE, lw=0.8)

    for i, (s, name) in enumerate([("A", "A cation"), ("B", "B cation"), ("X", "X anion")]):
        y = -0.62 - 0.12 * i
        ax.add_patch(Circle((-0.12, y), 0.04, fc=COL[s], ec="none"))
        ax.text(-0.04, y, name, va="center", fontsize=9.5, color=INK)
    ax.set_xlim(-0.35, 1.75)
    ax.set_ylim(-1.0, 1.4)
    ax.set_title("(a) ABX$_3$", loc="left", fontsize=11.5, color=INK)


def g(w, mu, sig, amp):
    return amp * np.exp(-0.5 * ((w - mu) / sig) ** 2)


def cartoon(w, stretch=7.9):
    """Cartoon A/B/X projected DOS; `stretch` is the B-X stretching band centre."""
    return {"A": g(w, 1.6, 0.35, 0.9),
            "B": g(w, 3.0, 0.7, 0.45) + g(w, stretch, 0.5, 0.06),
            "X": g(w, 4.2, 1.0, 0.55) + g(w, 2.4, 0.6, 0.25) + g(w, stretch, 0.5, 0.75)}


def quantile(w, dos, p):
    cdf = np.cumsum(dos)
    return np.interp(p, cdf / cdf[-1], w)


def vdos(ax):
    w = np.linspace(0, 10, 800)
    pd = cartoon(w)
    tot = sum(pd.values())
    for s in ("X", "B", "A"):
        ax.fill_between(w, 0, pd[s], color=COL[s], alpha=0.22, lw=0)
        ax.plot(w, pd[s], color=COL[s], lw=1.6)
    ax.plot(w, tot, color=INK, lw=2, label="total")

    norm = tot / np.trapezoid(tot, w)
    wbar = np.trapezoid(w * norm, w)
    wlog = np.exp(np.trapezoid(np.log(np.clip(w, 1e-3, None)) * norm, w))
    cen = {s: np.trapezoid(w * pd[s], w) / np.trapezoid(pd[s], w) for s in pd}
    top = tot.max() * 1.05

    ax.axvline(wlog, color=INK, ls="--", lw=1.3)
    ax.text(wlog - 0.08, top * 1.40, r"$\omega_{\log}=e^{\langle\ln\omega\rangle}$", fontsize=10, color=INK,
            va="top", ha="right")
    ax.axvline(wbar, color=GREY, ls=":", lw=1.3)
    ax.text(wbar + 0.08, top * 1.40, r"$\bar\omega=\langle\omega\rangle$", fontsize=10, color=MUTED, va="top")

    # A centroid + width
    yA = tot.max() * 1.04
    ax.plot([cen["A"]], [yA], "v", color=ORANGE, ms=8)
    ax.text(0.15, top * 1.25, r"rel_centroid_A $=\langle\omega\rangle_A/\bar\omega$",
            fontsize=9.5, color=INK, va="center")
    ax.plot([cen["A"], cen["A"]], [yA + 0.03, top * 1.21], color=ORANGE, lw=0.8)
    hm = 0.45
    arrow(ax, (cen["A"] - 0.41, hm), (cen["A"] + 0.41, hm), color=ORANGE, lw=1.3, ms=8)
    ax.text(2.0, top * 1.08, r"rel_width_A $=\sigma_A/\bar\omega$",
            fontsize=9.5, color=INK, va="center", bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9), zorder=6)
    ax.plot([cen["A"] + 0.41, 2.05], [hm, top * 1.04], color=ORANGE, lw=0.8)

    # B centroid
    yB = np.interp(cen["B"], w, tot) + 0.12
    ax.plot([cen["B"]], [yB], "v", color=BLUE, ms=8)
    ax.text(cen["B"] + 0.15, yB + 0.02, r"rel_centroid_B $=\langle\omega\rangle_B/\bar\omega$",
            fontsize=9.5, color=INK, va="center", bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9), zorder=6)

    ax.text(0.95, 0.08, "A", color=ORANGE, fontsize=11, fontweight="bold")
    ax.text(3.1, 0.15, "B", color=BLUE, fontsize=11, fontweight="bold")
    ax.text(4.9, 0.22, "X", color=AQUA, fontsize=11, fontweight="bold")
    ax.text(8.6, 0.55, "total", color=INK, fontsize=10)

    ax.set_xlim(0, 10)
    ax.set_ylim(0, top * 1.45)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("frequency ω  →", fontsize=10.5, color=INK)
    ax.set_ylabel("phonon DOS", fontsize=10.5, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.set_title("(b) scalar targets", loc="left", fontsize=11.5, color=INK)


def log_shape(q, keep):
    lq = np.log(q[keep])
    return lq - lq.mean()


def shape_panel(ax):
    """ln Q(p) - <ln Q> = ln Q(p)/omega_log for a target and a candidate cartoon;
    the shaded area between them is what log-W2 integrates (squared)."""
    w = np.linspace(0, 10, 4000)
    p = (np.arange(256) + 0.5) / 256
    keep = p >= 1 / 32
    target = log_shape(quantile(w, sum(cartoon(w).values()), p), keep)
    cand_dos = cartoon(w, stretch=7.2)
    cand_dos["A"] = g(w, 1.25, 0.3, 0.9)
    cand = log_shape(quantile(w, sum(cand_dos.values()), p), keep)
    pk = p[keep]
    ax.fill_between(pk, target, cand, color=ORANGE, alpha=0.18, lw=0)
    ax.plot(pk, target, color=INK, lw=2, label="target")
    ax.plot(pk, cand, color=ORANGE, lw=2, label="candidate")
    ax.axvspan(0, 1 / 32, color="#eeede9", lw=0, zorder=0)
    ax.axhline(0, color="#e6e5e0", lw=0.8, zorder=0)
    ax.text(0.5, 0.97, r"$W_2^{\log}=\left[\int\!\left(\ln\tilde Q-\ln\tilde Q_t\right)^2 dp\right]^{1/2}$,"
            "\n" r"$\tilde Q(p)=Q(p)/\omega_{\log}$",
            transform=ax.transAxes, ha="center", va="top", fontsize=10, color=INK)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel("fraction of modes below, p", fontsize=10, color=INK)
    ax.set_ylabel(r"$\ln\,[Q(p)/\omega_{\log}]$", fontsize=10, color=INK)
    lo, hi = min(target.min(), cand.min()), max(target.max(), cand.max())
    ax.set_ylim(lo - 0.1, hi + 0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.set_title("(c) shape target: log-W2 distance", loc="left", fontsize=11.5, color=INK)


def target_box(ax):
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((-3, 0), 6, 3, fc="none", ec=GREY, lw=0.8, ls=":"))
    ax.add_patch(Rectangle((-2, 0), 4, 2, fc=AQUA, alpha=0.12, ec=AQUA, lw=1.5))
    ax.plot(0, 0, "*", color=INK, ms=16, zorder=5, clip_on=False)
    ax.text(0.15, 0.2, "target", fontsize=10, color=INK)
    hit, miss = np.array([1.2, 1.1]), np.array([-1.0, 3.7])
    ax.plot(*hit, "o", color=AQUA, ms=9, mec="white", mew=1.5, zorder=5)
    ax.text(hit[0] + 0.25, hit[1], "hit", fontsize=10, color=INK, va="center")
    ax.plot(*miss, "o", color=ORANGE, ms=9, mec="white", mew=1.5, zorder=5)
    ax.text(miss[0] + 0.3, miss[1], "miss = 3.7", fontsize=9.5, color=INK, va="center")
    ax.plot([miss[0], miss[0]], [0, miss[1]], color=ORANGE, lw=1, ls="--")
    ax.text(2.05, 2.05, "2", fontsize=9.5, color=AQUA, ha="left")
    ax.text(3.05, 3.05, "3", fontsize=9.5, color=MUTED, ha="left")
    ax.axvline(0, color="#e6e5e0", lw=0.8, zorder=0)
    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(0, 5.0)
    ax.set_xlabel("rel_centroid_A − target (noise units)", fontsize=10, color=INK)
    ax.set_ylabel("log-W2 to target (noise units)", fontsize=10, color=INK)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([0, 2, 4])
    ax.tick_params(colors=MUTED, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY)
    ax.set_title("(d) miss = max over axes", loc="left", fontsize=11.5, color=INK)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "data/target_clusters/target_schematic.png")
    args = ap.parse_args()
    fig = plt.figure(figsize=(22, 6.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.75, 0.95, 0.95], wspace=0.22)
    structure(fig.add_subplot(gs[0]))
    vdos(fig.add_subplot(gs[1]))
    shape_panel(fig.add_subplot(gs[2]))
    target_box(fig.add_subplot(gs[3]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170, bbox_inches="tight", facecolor="white")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
