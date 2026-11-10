"""Slide figures for the 2026-12-04 survey deck (PNG, Arial, colour-blind-safe Okabe–Ito colours).

Colour meaning is fixed deck-wide: ES lineage = BLUE (#0072B2), DE lineage = VERMILLION (#D55E00),
hybrids = GRAY. Labels are placed directly on the data instead of legends, and every text in a
figure is >= 18 pt at the size the figure is shown on the slide.
Fig. data for the COCO comparison comes from ../figs/data/coco_ert10d.json.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)
DATA = HERE.parent / "figs" / "data" / "coco_ert10d.json"

BLUE, VERM, GRAY = "#0072B2", "#D55E00", "#595959"
DARK, LIGHT, TINT = "#1A1A1A", "#BFBFBF", "#F2F2F2"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 20, "axes.linewidth": 1.2,
    "axes.edgecolor": GRAY, "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
    "xtick.labelsize": 18, "ytick.labelsize": 18, "axes.labelsize": 20,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "savefig.dpi": 220,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
})


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def equations():
    eqs = {
        "eq_es": (r"$\mathbf{x}_k = \mathbf{m} + \sigma\,\mathcal{N}(\mathbf{0},\,\mathbf{C})$", BLUE),
        "eq_de": (r"$\mathbf{v}_i = \mathbf{x}_{r_1} + F\,(\mathbf{x}_{r_2} - \mathbf{x}_{r_3})$", VERM),
        "eq_cma": (r"$\mathbf{C} \leftarrow (1 - c_1 - c_\mu)\,\mathbf{C} \;+\; c_1\,\mathbf{p}_c \mathbf{p}_c^{\top}"
                   r" \;+\; c_\mu \sum_{i} w_i\, \mathbf{y}_{i} \mathbf{y}_{i}^{\top}$", BLUE),
        "eq_lehmer": (r"$\mathrm{mean}(S_F) = \sum_k w_k F_k^2 \,/\, \sum_k w_k F_k,\quad w_k \propto \Delta f_k$", VERM),
        "eq_lpsr": (r"$N = \mathrm{round}\left(N_{\mathrm{init}} + (N_{\min} - N_{\mathrm{init}})\,"
                    r"\frac{\mathit{nfe}}{\mathit{nfe}_{\max}}\right)$", VERM),
    }
    for name, (tex, col) in eqs.items():
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, tex, fontsize=30, color=col)
        fig.savefig(OUT / f"{name}.png", dpi=250, bbox_inches="tight", pad_inches=0.04,
                    transparent=True)
        plt.close(fig)


def _valley():
    th = np.deg2rad(35)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    H = R @ np.diag([1.0, 30.0]) @ R.T
    g = np.linspace(-3, 3, 300)
    X, Y = np.meshgrid(g, g)
    P = np.stack([X, Y], -1)
    F = np.einsum("...i,ij,...j->...", P, H, P)
    return R, H, X, Y, F


def _square(ax, title):
    ax.set_title(title, fontsize=22, color=DARK)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_color(LIGHT)


def ill_conditioned():
    rng = np.random.default_rng(1)
    R, H, X, Y, F = _valley()
    m = np.array([-1.6, -1.3])
    iso = m + 0.35 * rng.standard_normal((40, 2))
    C = np.linalg.inv(H); C /= np.sqrt(np.linalg.det(C))
    ada = m + 0.35 * rng.standard_normal((40, 2)) @ np.linalg.cholesky(C).T
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.4), sharex=True, sharey=True)
    for ax, pts, title in zip(axes, [iso, ada], ["isotropic", r"adapted  $\mathbf{C} \propto \mathbf{H}^{-1}$"]):
        ax.contour(X, Y, F, levels=np.geomspace(0.3, 200, 9), colors=LIGHT, linewidths=1.2)
        ax.scatter(*pts.T, s=26, color=BLUE, zorder=3)
        ax.plot(0, 0, marker="*", color=DARK, ms=20)
        _square(ax, title)
    fig.savefig(OUT / "ill_conditioned.png")
    plt.close(fig)


def crossover_frames():
    """Binomial crossover moves along the axes; eigen crossover moves along the valley."""
    R, H, X, Y, F = _valley()
    p = np.array([-1.4, -1.2])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.4), sharex=True, sharey=True)
    for ax, title, dirs, col in [
            (axes[0], "axis frame", [np.array([1.0, 0.0]), np.array([0.0, 1.0])], GRAY),
            (axes[1], "eigenvector frame", [R[:, 0], R[:, 1]], VERM)]:
        ax.contour(X, Y, F, levels=np.geomspace(0.3, 200, 9), colors=LIGHT, linewidths=1.2)
        for d, ln in zip(dirs, [1.6, 0.6]):
            for sgn in (1, -1):
                ax.annotate("", xy=p + sgn * ln * d, xytext=p,
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=3, mutation_scale=20))
        ax.plot(*p, "o", color=DARK, ms=9)
        ax.plot(0, 0, marker="*", color=DARK, ms=20)
        _square(ax, title)
    fig.savefig(OUT / "crossover_frames.png")
    plt.close(fig)


def rastrigin():
    x = np.linspace(-5, 5, 1000)
    f = 10 + x**2 - 10 * np.cos(2 * np.pi * x)
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(x, f, color=GRAY, lw=1.8)
    ax.plot(x, x**2, color=BLUE, lw=3.2, ls="--")
    ax.text(5.1, 26, "Rastrigin", color=GRAY, fontsize=20, ha="left", va="center")
    ax.text(-2.2, -6, "global structure  x²", color=BLUE, fontsize=20, ha="center",
            fontweight="bold")
    ax.set_xlabel("x"); ax.set_ylabel("f(x)")
    ax.set_ylim(-9, 42)
    _clean(ax)
    fig.savefig(OUT / "rastrigin.png")
    plt.close(fig)


def population_schedules():
    D, budget = 10, 100_000
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    lam = 4 + int(3 * np.log(D)); t = 0; xs, ys = [], []
    for L in [6000, 9000, 14000, 21000, 50000]:
        xs += [t, min(t + L, budget)]; ys += [lam, lam]; t += L; lam *= 2
    ax.step(xs, ys, where="post", color=BLUE, lw=3.2)
    e = np.linspace(0, budget, 200)
    ax.plot(e, np.round(18 * D + (4 - 18 * D) * e / budget), color=VERM, lw=3.2)
    ax.text(57_000, 172, "IPOP: ×2 per restart", color=BLUE, fontsize=20, fontweight="bold")
    ax.text(3_000, 192, "L-SHADE: linear reduction", color=VERM, fontsize=20, fontweight="bold")
    ax.set_xlabel("function evaluations"); ax.set_ylabel("population size")
    ax.set_xlim(0, budget); ax.set_ylim(0, 215)
    ax.set_xticks(np.arange(0, budget + 1, 25_000))
    ax.set_xticklabels(["0", "25k", "50k", "75k", "100k"])
    _clean(ax)
    fig.savefig(OUT / "population_schedules.png")
    plt.close(fig)


def problem_dependence():
    d = json.loads(DATA.read_text())
    algs = [("2010/IPOP-CMA-ES_ros_noiseless", BLUE, "o", -0.17),
            ("2015/RL-SHADE-10e5_Tanabe", VERM, "s", 0.17)]
    D = 10
    fig, ax = plt.subplots(figsize=(12.0, 4.3))
    groups = [(1, 5, "separable"), (6, 9, "moderate"), (10, 14, "ill-conditioned"),
              (15, 19, "multimodal,\nglobal structure"), (20, 24, "multimodal,\nweak structure")]
    for k, (a, b, lab) in enumerate(groups):
        if k % 2 == 0:
            ax.axvspan(a - 0.5, b + 0.5, color=TINT, zorder=0)
        ax.text((a + b) / 2, 1.02, lab, ha="center", va="bottom", fontsize=18, color=GRAY,
                transform=ax.get_xaxis_transform())
    top = 1.2e7
    for key, c, mk, dx in algs:
        xs, ys, xu = [], [], []
        for f in range(1, 25):
            r = d[key][str(f)]
            if np.isfinite(r["ert"]):
                xs.append(f + dx); ys.append(r["ert"] / D)
            else:
                xu.append(f + dx)
        ax.scatter(xs, ys, s=80, marker=mk, color=c, zorder=3)
        ax.scatter(xu, [top] * len(xu), s=110, marker="x", color=c, linewidths=3, zorder=3)
    ax.text(6.2, 1.3e2, "IPOP-CMA-ES", color=BLUE, fontsize=20, fontweight="bold")
    ax.text(6.2, 1.4e4, "L-SHADE", color=VERM, fontsize=20, fontweight="bold")
    ax.set_yscale("log"); ax.set_ylim(5, 4e7); ax.set_xlim(0.5, 24.5)
    ax.set_xticks(range(1, 25)); ax.set_xticklabels([str(f) for f in range(1, 25)], fontsize=18)
    ax.set_xlabel("BBOB function")
    ax.set_ylabel("evaluations / D")
    ax.text(24.75, top, "× not\n   solved", fontsize=18, va="center", ha="left", color=GRAY)
    _clean(ax)
    fig.savefig(OUT / "problem_dependence.png")
    plt.close(fig)


def timeline():
    def X(y):
        return (y - 1990) if y >= 1990 else -9 + (y - 1970) * 0.35
    es = [(1973, "1/5 rule", 1), (1981, "self-adaptation", -1), (1994, "derandomized", 1),
          (2001, "CMA-ES", -1), (2005, "IPOP", 1), (2009, "BIPOP", -1)]
    hy = [(2009, "AMALGAM-SO", -1), (2017, "LSHADE-SPACMA", 1), (2018, "HSES", -1),
          (2022, "EA4eig", -1)]
    de = [(1997, "DE", -1), (2006, "jDE", 1), (2009, "JADE", -1), (2013, "SHADE", 1),
          (2014, "L-SHADE", -1), (2017, "jSO", 1), (2024, "L-SRTDE", -1)]
    rows = [(es, 2.0, BLUE, "ES"), (hy, 1.0, GRAY, "Hybrid"), (de, 0.0, VERM, "DE")]
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    x0, x1 = X(1970) - 0.5, X(2025) + 0.5
    for items, y, c, name in rows:
        ax.plot([x0, x1], [y, y], color=c, lw=2.4)
        ax.text(x0 - 0.5, y, name, ha="right", va="center", fontsize=20, color=c, fontweight="bold")
        for yr, lab, side in items:
            x = X(yr)
            ax.plot(x, y, "o", color=c, ms=10)
            ax.text(x, y + 0.13 * side, lab, ha="center", va="bottom" if side > 0 else "top",
                    fontsize=18, color=c)
    for yr in [1970, 1980, 1990, 2000, 2010, 2020]:
        ax.text(X(yr), -0.78, str(yr), ha="center", va="top", fontsize=18, color=GRAY)
    ax.plot([x0, X(1986)], [-0.68, -0.68], color=LIGHT, lw=1.2)
    ax.plot([X(1989), x1], [-0.68, -0.68], color=LIGHT, lw=1.2)
    kw = dict(arrowstyle="-|>", color=GRAY, lw=1.6, ls="--", mutation_scale=18)
    ax.annotate("", xy=(X(2006) - 1.8, 0.22), xytext=(X(1981) + 1.8, 1.7),
                arrowprops=dict(**kw, connectionstyle="arc3,rad=0.15"))
    ax.annotate("", xy=(X(2017) - 4.4, 1.3), xytext=(X(2001) + 0.8, 1.7), arrowprops=kw)
    ax.set_xlim(x0 - 3.2, x1 + 0.3); ax.set_ylim(-1.15, 2.55)
    ax.axis("off")
    fig.savefig(OUT / "timeline.png")
    plt.close(fig)


if __name__ == "__main__":
    equations(); ill_conditioned(); crossover_frames(); rastrigin(); population_schedules()
    problem_dependence(); timeline()
