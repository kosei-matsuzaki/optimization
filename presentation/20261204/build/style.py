"""Shared visual language for every figure and animation of the 2026-12-04 deck.

* Colours (Okabe–Ito, fixed meaning): ES = BLUE, DE = VERM, hybrids / neutral = GRAY.
* Landscapes: filled contours in one cool-gray ramp (low = darker), thin white contour lines,
  no axes, the optimum as a small dark star.
* Points: filled, white edge. Text: Arial; maths: Computer Modern (as in the 2026-07-14 deck).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)

BLUE, VERM, GRAY, DARK, LIGHT = "#0072B2", "#D55E00", "#7A7A7A", "#1A1A1A", "#C8CED4"
BLUE_SOFT, VERM_SOFT = "#9CC3DE", "#EDB48A"
PANEL, PANEL_EDGE = "#F5F7F9", "#DDE3E9"   # the box fill and its thin edge, shared with the slides
LAND = LinearSegmentedColormap.from_list("land", ["#6C89A5", "#A6BACC", "#D3DDE7", "#F3F6F9"])

plt.rcParams.update({
    "font.family": "Arial", "font.size": 20, "mathtext.fontset": "cm",
    "axes.linewidth": 1.2, "axes.edgecolor": GRAY, "axes.labelcolor": DARK,
    "xtick.color": DARK, "ytick.color": DARK, "xtick.labelsize": 18, "ytick.labelsize": 18,
    "axes.labelsize": 20, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def landscape(ax, f, lim, n_levels=14, center=(0.0, 0.0), log=True, star=True, res=400):
    """Draw f on [-lim, lim]^2 (shifted by center) in the deck's landscape style."""
    cx, cy = center
    g = np.linspace(-lim, lim, res)
    X, Y = np.meshgrid(g + cx, g + cy)
    F = np.vectorize(lambda a, b: f(np.array([a, b])))(X, Y) if not hasattr(f, "grid") else f.grid(X, Y)
    Z = np.log10(F - F.min() + 1e-2) if log else F
    levels = np.linspace(Z.min(), Z.max(), n_levels)
    ax.contourf(X, Y, Z, levels=levels, cmap=LAND)
    # white contour lines, leaving out the tiny closed rings around local peaks and dips: at slide size
    # they look like hollow points, which the figures use as markers. The small islands of colour inside
    # the rings around peaks look like faded points, so they are painted over in the colour of the band around.
    from matplotlib.path import Path as MPath
    from matplotlib.patches import Polygon
    cs = ax.contour(X, Y, Z, levels=levels, colors="none")
    small = 0.09 * 2 * lim
    band = lambda i: LAND((0.5 * (levels[i] + levels[i + 1]) - levels[0]) / (levels[-1] - levels[0]))
    painted = []
    for li, path in enumerate(cs.get_paths()):
        path.should_simplify = False         # to_polygons would otherwise thin the line in data units
        for poly in path.to_polygons(closed_only=False):
            if len(poly) < 2:
                continue
            ext = np.ptp(poly, axis=0).max()
            closed = np.allclose(poly[0], poly[-1])
            if closed and ext < small:
                c = poly.mean(axis=0)
                if any(p.contains_point(c) for p in painted):
                    continue                 # inside an island already painted over
                j = np.clip(np.searchsorted(g + cx, c[0]), 0, res - 1), np.clip(np.searchsorted(g + cy, c[1]), 0, res - 1)
                if Z[j[1], j[0]] <= levels[li]:
                    continue                 # a dip: its darker core shows a local minimum, so it stays
                i = min(max(li - 1, 0), len(levels) - 2)
                ax.add_patch(Polygon(poly, closed=True, fc=band(i), ec=band(i), lw=0.8, zorder=1.2))
                painted.append(MPath(poly))
                continue
            ax.plot(poly[:, 0], poly[:, 1], color="white", lw=0.9, zorder=1.5, solid_capstyle="round")
    cs.remove()
    if star:
        i = np.unravel_index(np.argmin(F), F.shape)
        ax.plot(X[i], Y[i], marker="*", ms=20, color=DARK, mec="white", mew=1.0, zorder=4)
    ax.set_xlim(cx - lim, cx + lim); ax.set_ylim(cy - lim, cy + lim)
    ax.set_aspect("equal"); ax.axis("off")


def M(v):
    """Numbers and formulas in figures use the maths font (Computer Modern), like -grad f."""
    import re
    t = re.sub(r"(?<!\\),", "{,}", str(v))      # thousands separators only, not the \, space
    t = t.replace("%", r"\%").replace("×", r"\times").replace("−", "-")
    return f"${t}$"


def math_ticks(ax, x=True, y=True):
    """Draw the current numeric tick labels in the maths font."""
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: M(f"{v:g}"))
    if x:
        ax.xaxis.set_major_formatter(fmt)
    if y:
        ax.yaxis.set_major_formatter(fmt)


def points(ax, xy, color, s=80, alpha=1.0, z=5):
    xy = np.atleast_2d(xy)
    return ax.scatter(xy[:, 0], xy[:, 1], s=s, color=color, edgecolors="white",
                      linewidths=1.3, alpha=alpha, zorder=z)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


class Quadratic:
    """x^T H x with vectorized grid evaluation."""
    def __init__(self, H):
        self.H = H

    def __call__(self, x):
        return float(x @ self.H @ x)

    def grid(self, X, Y):
        H = self.H
        return H[0, 0] * X * X + 2 * H[0, 1] * X * Y + H[1, 1] * Y * Y


class Rastrigin:
    def __call__(self, x):
        return float(10 * len(x) + np.sum(x * x - 10 * np.cos(2 * np.pi * x)))

    def grid(self, X, Y):
        return 20 + X * X + Y * Y - 10 * np.cos(2 * np.pi * X) - 10 * np.cos(2 * np.pi * Y)


def rotated_valley(theta=35, cond=300.0):
    th = np.deg2rad(theta)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return Quadratic(R @ np.diag([1.0, cond]) @ R.T), R
