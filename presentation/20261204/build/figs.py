"""Static figures for the 2026-12-04 deck, in the shared style of style.py.

Diagrams made of boxes and arrows are drawn natively in build_deck.py; this file draws
everything that needs data or geometry. All text in a figure is >= 18 pt at slide size.
"""
import json
import re

import cma
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch

from style import (LAND, BLUE, BLUE_SOFT, DARK, GRAY, LIGHT, OUT, PANEL, PANEL_EDGE, VERM, VERM_SOFT, M, Quadratic, Rastrigin, math_ticks,
                   clean, landscape, points, rotated_valley)

DATA = OUT.parent.parent / "figs" / "data" / "coco_ert10d.json"
EQ_FS, EQ_DPI = 28, 220


def _arrow(ax, a, b, color, lw=3, ms=22, ls="-"):
    """An arrow whose head never outgrows its shaft: on a short arrow the head shrinks with it, and a very
    short one is drawn as a plain line (so no arrow looks crushed)."""
    fig = ax.figure
    p0, p1 = ax.transData.transform(a), ax.transData.transform(b)
    L = np.hypot(*(p1 - p0)) * 72 / fig.dpi             # length in points
    ms = min(ms, L / 2.4)
    if ms < 5:
        ax.plot(*np.c_[a, b], color=color, lw=lw, ls=ls, zorder=7, solid_capstyle="round")
        return
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, zorder=7, shrinkA=0, shrinkB=min(4, L * 0.08)))


# ── equations (Computer Modern, native size, same as the 2026-07-14 deck) ─────
def _crop_alpha(path, dpi, pad=4):
    from PIL import Image
    im = Image.open(path)
    bbox = im.getchannel("A").getbbox()
    if bbox:
        l, t, r, b = bbox
        im = im.crop((max(0, l - pad), max(0, t - pad), min(im.width, r + pad),
                      min(im.height, b + pad)))
    im.save(path, dpi=(dpi, dpi))


def equations():
    eqs = {
        "eq_cma": (r"$\mathbfit{C} \leftarrow (1 - c_\mu)\,\mathbfit{C} \;+\; c_\mu \sum_{i=1}^{\mu}"
                   r" w_i\, \mathbfit{y}_{i} \mathbfit{y}_{i}^{\top}$", BLUE),
        "eq_lehmer": (r"$\mathrm{mean}(S_F) = \sum_k w_k F_k^2 \,/\, \sum_k w_k F_k$", VERM),
        "eq_lpsr": (r"$N = \mathrm{round}\left(N_{\mathrm{init}} + (N_{\min} - N_{\mathrm{init}})\,"
                    r"\frac{\mathit{nfe}}{\mathit{nfe}_{\max}}\right)$", VERM),
        "eq_pm": (r"$p_k = p_{\min} + (1 - K p_{\min})\,\dfrac{q_k}{\sum_j q_j}$", DARK),
        "eq_ap": (r"$P_{a^*} \leftarrow P_{a^*} + \beta\,(p_{\max} - P_{a^*})$", DARK),
        "eq_ucb": (r"$k^* = \arg\max_k \; \hat{q}_k + C\sqrt{\dfrac{2\ln \sum_j n_j}{n_k}}$", DARK),
        "eq_imode": (r"$p_k = \min\left(0.9,\ \max\left(0.1,\ q_k / \sum_j q_j\right)\right)$", VERM),
    }
    small = {"eq_pm", "eq_ap", "eq_ucb"}       # the three AOS rules share one smaller size
    for name, (tex, col) in eqs.items():
        fig = plt.figure(figsize=(12, 1.6))
        fig.patch.set_alpha(0)
        fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=20 if name in small else EQ_FS,
                 color=col)
        dst = OUT / f"{name}.png"
        fig.savefig(dst, dpi=EQ_DPI, transparent=True, bbox_inches=None)
        plt.close(fig)
        _crop_alpha(dst, EQ_DPI)


# ── introduction ─────────────────────────────────────────────────────────────
def es_vs_de():
    """Left: ES samples from N(m, σ²C). Right: DE adds a scaled difference to a member."""
    f, R = rotated_valley(cond=30)
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    ax = axes[0]
    landscape(ax, f, 3.0)
    m = np.array([-1.3, -1.0])
    C = R @ np.diag([1.0, 0.12]) @ R.T
    X = m + 0.55 * rng.standard_normal((12, 2)) @ np.linalg.cholesky(C).T
    w, V = np.linalg.eigh(C * 0.55 ** 2)
    ax.add_patch(Ellipse(m, 4 * np.sqrt(w[1]), 4 * np.sqrt(w[0]),
                         angle=np.degrees(np.arctan2(V[1, 1], V[0, 1])), fill=False, ec=BLUE,
                         lw=3.2, zorder=6))
    points(ax, X, BLUE, s=90)
    ax.plot(*m, "+", color=DARK, ms=20, mew=3, zorder=8)
    ax.text(m[0] + 0.9, m[1] - 0.9, r"mean $\mathbfit{m}$", fontsize=22, color=DARK, ha="center")
    ax.set_title("evolution strategy", fontsize=24, color=BLUE, pad=10)
    ax = axes[1]
    landscape(ax, f, 3.0)
    pop = rng.uniform(-2.6, 2.6, (16, 2))
    r1, r2, r3 = np.array([-1.6, -0.7]), np.array([1.1, 1.5]), np.array([0.1, 0.9])
    v = r1 + 0.8 * (r2 - r3)
    keep = np.min([np.linalg.norm(pop - q, axis=1) for q in (r1, r2, r3, v)], axis=0) > 0.7
    points(ax, pop[keep], VERM_SOFT, s=70)
    points(ax, np.vstack([r1, r2, r3]), VERM, s=110)
    _arrow(ax, r3, r2, DARK, lw=2.4)
    _arrow(ax, r1, v, VERM, lw=3.4)
    ax.plot(*v, "o", ms=14, mfc="white", mec=VERM, mew=3, zorder=9)
    for p, t, off in [(r1, r"$\mathbfit{x}_{r_1}$", (-0.15, -0.5)),
                      (r2, r"$\mathbfit{x}_{r_2}$", (0.25, 0.15)),
                      (r3, r"$\mathbfit{x}_{r_3}$", (0.3, -0.4)),
                      ]:
        ax.text(p[0] + off[0], p[1] + off[1], t, fontsize=22, color=DARK, ha="center")
    ax.text(v[0] + 0.25, v[1] - 0.3, "new point", fontsize=22, color=VERM, ha="left", va="top")
    ax.text((r2[0] + r3[0]) / 2 + 0.25, (r2[1] + r3[1]) / 2 - 0.15, "difference", fontsize=20,
            color=DARK, ha="left", va="top")
    ax.set_title("differential evolution", fontsize=24, color=VERM, pad=10)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.9, wspace=0.05)
    fig.savefig(OUT / "es_vs_de.png")
    plt.close(fig)


def icons():
    """One small picture per difficulty (C1–C4), same size and style."""
    def new():
        return plt.subplots(figsize=(3.2, 2.4))

    fig, ax = new()
    f, _ = rotated_valley(cond=60)
    landscape(ax, f, 3.0)
    fig.savefig(OUT / "icon_c1.png", transparent=True); plt.close(fig)
    fig, ax = new()
    for k, (lab, pos) in enumerate([("F", 0.35), ("CR", 0.8), ("N", 0.55)]):
        y = 2 - k
        ax.plot([0, 1], [y, y], color=LIGHT, lw=6, solid_capstyle="round")
        ax.plot(pos, y, "o", ms=20, color=VERM if lab != "N" else DARK, mec="white", mew=2)
        ax.text(-0.1, y, lab, ha="right", va="center", fontsize=24, color=DARK)
    ax.set_xlim(-0.45, 1.1); ax.set_ylim(-0.5, 2.5); ax.axis("off")
    fig.savefig(OUT / "icon_c2.png", transparent=True); plt.close(fig)
    fig, ax = new()
    x = np.linspace(-4.5, 4.5, 600)
    ax.plot(x, 10 + x ** 2 - 10 * np.cos(2 * np.pi * x), color=DARK, lw=2.4)
    ax.plot(x, x ** 2, color=BLUE, lw=2.4, ls="--")
    ax.axis("off")
    fig.savefig(OUT / "icon_c3.png", transparent=True); plt.close(fig)
    fig, ax = new()
    rng = np.random.default_rng(3)
    win = rng.random((4, 6)) < 0.5
    for i in range(4):
        for j in range(6):
            ax.add_patch(plt.Rectangle((j, -i), 0.86, 0.86, color=BLUE if win[i, j] else VERM, lw=0))
    ax.set_xlim(-0.2, 6); ax.set_ylim(-3.3, 1.1); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(OUT / "icon_c4.png", transparent=True); plt.close(fig)


def timeline():
    def X(y):
        return (y - 1990) if y >= 1990 else -9 + (y - 1970) * 0.35
    es = [(1973, "1/5 rule", -1), (1981, "self-adaptation", 1), (1994, "derandomized", -1),
          (2001, "CMA-ES", 1, "right"), (2005, "IPOP", 1), (2009, "BIPOP", 1)]
    hy = [(2009, "AMALGAM-SO", 1, "rightend"), (2017, "LSHADE-SPACMA", -1, "rightend"),
          (2018, "HSES", -1, "leftstart"), (2022, "EA4eig", 1)]
    de = [(1997, "DE", -1), (2006, "jDE", -1), (2009, "JADE", 1), (2013, "SHADE", -1),
          (2014, "L-SHADE", 1), (2017, "jSO", -1), (2024, "L-SRTDE", 1)]
    rows = [(es, 2.0, BLUE, "ES"), (hy, 1.0, GRAY, "Hybrid"), (de, 0.0, VERM, "DE")]
    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    x0, x1 = X(1970) - 0.5, X(2025) + 0.5
    for items, y, c, name in rows:
        ax.plot([x0, x1], [y, y], color=c, lw=2.4, solid_capstyle="round")
        ax.text(x0 - 0.5, y, name, ha="right", va="center", fontsize=22, color=c, fontweight="bold")
        for yr, lab, side, *ha in items:
            x = X(yr)
            ax.plot(x, y, "o", color=c, ms=11, mec="white", mew=1.6, zorder=5)
            ha = ha[0] if ha else "center"
            if ha == "rightend":
                ha = "right"; dx = 0.3
            elif ha == "leftstart":
                ha = "left"; dx = 0.3
            else:
                dx = {"center": 0, "right": 0.6, "left": -0.4}[ha]
            ax.text(x + dx, y + 0.14 * side, lab, ha=ha, va="bottom" if side > 0 else "top",
                    fontsize=19, color=c)
    for yr in [1970, 1980, 1990, 2000, 2010, 2020]:
        ax.text(X(yr), -0.78, str(yr), ha="center", va="top", fontsize=18, color=GRAY)
    ax.plot([x0, X(1986)], [-0.68, -0.68], color=LIGHT, lw=1.2)
    ax.plot([X(1989), x1], [-0.68, -0.68], color=LIGHT, lw=1.2)
    ax.text((X(1986) + X(1989)) / 2, -0.68, "//", ha="center", va="center", fontsize=18, color=GRAY)
    kw = dict(arrowstyle="-|>", color=GRAY, lw=1.8, ls="--", mutation_scale=18)
    ax.annotate("", xy=(X(2006) - 0.25, 0.07), xytext=(X(1981) + 0.25, 1.93),
                arrowprops=dict(**kw, connectionstyle="arc3,rad=0.15"))
    ax.annotate("", xy=(X(2017) - 0.25, 1.06), xytext=(X(2001) + 0.25, 1.94), arrowprops=kw)
    ax.set_xlim(x0 - 3.2, x1 + 0.3); ax.set_ylim(-1.15, 2.55)
    ax.axis("off")
    fig.savefig(OUT / "timeline.png")
    plt.close(fig)


# ── C1 ──────────────────────────────────────────────────────────────────────
def cma_steps():
    """Three panels: sample → keep the best → stretch C toward their steps."""
    f, R = rotated_valley(cond=300)
    rng = np.random.default_rng(7)
    m = -1.9 * R[:, 0] + 0.1 * R[:, 1]; sig = 0.75      # on the valley floor, away from the optimum
    X = m + sig * rng.standard_normal((20, 2))
    fx = np.array([f(x) for x in X]); best = np.argsort(fx)[:6]
    Y = (X[best] - m) / sig
    C1 = 0.1 * np.eye(2) + 0.9 * (Y.T @ Y) / len(Y)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for k, ax in enumerate(axes):
        landscape(ax, f, 2.6, center=tuple(m * 0.55))
        ax.set_title(["1  Sample", "2  Keep the best", r"3  Update $m$ and $C$"][k], fontsize=24,
                     color=DARK, pad=10)
    axes[0].add_patch(Ellipse(m, 4 * sig, 4 * sig, fill=False, ec=BLUE, lw=3, zorder=6))
    points(axes[0], X, BLUE, s=90)
    axes[1].add_patch(Ellipse(m, 4 * sig, 4 * sig, fill=False, ec=BLUE_SOFT, lw=2.5, zorder=6))
    points(axes[1], np.delete(X, best, 0), LIGHT, s=80)
    for i in best:
        _arrow(axes[1], m, X[i], BLUE, lw=2.4, ms=16)
    points(axes[1], X[best], BLUE, s=110, z=8)
    w, V = np.linalg.eigh(C1 * sig ** 2)
    axes[2].add_patch(Ellipse(m, 4 * sig, 4 * sig, fill=False, ec=BLUE_SOFT, lw=2.5, ls="--",
                              zorder=6))
    axes[2].add_patch(Ellipse(m, 4 * np.sqrt(w[1]), 4 * np.sqrt(w[0]),
                              angle=np.degrees(np.arctan2(V[1, 1], V[0, 1])), fill=False, ec=BLUE,
                              lw=3.6, zorder=7))
    for ax in axes[1:]:
        ax.plot(*m, "+", color=DARK, ms=18, mew=3, zorder=9)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.9, wspace=0.05)
    fig.savefig(OUT / "cma_steps.png")
    plt.close(fig)


def _de_run(f, D, budget, CR, seed, n=50, F=0.5):
    rng = np.random.default_rng(seed)
    P = rng.uniform(-5, 5, (n, D)); fit = np.array([f(x) for x in P]); nfe = n; hist = []
    while nfe < budget:
        for i in range(n):
            a, b, c = rng.choice([j for j in range(n) if j != i], 3, replace=False)
            v = P[a] + F * (P[b] - P[c])
            mask = rng.random(D) < CR; mask[rng.integers(D)] = True
            u = np.where(mask, v, P[i]); fu = f(u); nfe += 1
            if fu <= fit[i]:
                P[i], fit[i] = u, fu
        hist.append((nfe, fit.min()))
    return hist


def _cma_run(f, D, budget, seed):
    es = cma.CMAEvolutionStrategy(D * [3.0], 2.0, dict(verbose=-9, seed=seed, maxfevals=budget,
                                                       tolfun=0, tolx=0, tolfunhist=0))
    hist = []
    while not es.stop() and es.countevals < budget:
        X = es.ask(); es.tell(X, [f(np.asarray(x)) for x in X])
        hist.append((es.countevals, es.result.fbest))
    return hist


def rotation():
    """Best f vs evaluations on a separable and a rotated ellipsoid (D = 10, condition 10^4),
    median of 5 runs. DE = rand/1/bin, F = 0.5, CR = 0.1, N = 50. Our own runs."""
    D, budget, cond = 10, 40_000, 1e4
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    scales = cond ** (np.arange(D) / (D - 1))
    sep = lambda x: float(np.sum(scales * x * x))
    rot = lambda x: float(np.sum(scales * (Q @ x) ** 2))
    grid = np.linspace(500, budget, 80)

    def med(runs):
        out = []
        for h in runs:
            e, v = np.array(h).T
            out.append([v[max(0, np.searchsorted(e, g) - 1)] for g in grid])
        return np.median(np.maximum(np.array(out), 1e-10), 0)

    curves = {
        ("CMA-ES", "separable"): med([_cma_run(sep, D, budget, s) for s in range(1, 6)]),
        ("CMA-ES", "rotated"): med([_cma_run(rot, D, budget, s) for s in range(1, 6)]),
        ("DE", "separable"): med([_de_run(sep, D, budget, 0.1, s) for s in range(1, 6)]),
        ("DE", "rotated"): med([_de_run(rot, D, budget, 0.1, s) for s in range(1, 6)]),
    }
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for (alg, kind), y in curves.items():
        c = BLUE if alg == "CMA-ES" else VERM
        ax.plot(grid, y, color=c, lw=3.2, ls="-" if kind == "separable" else "--")
    ax.text(4_200, 1e-8, "CMA-ES", color=BLUE, fontsize=20, fontweight="bold", va="center")
    ax.text(12_500, 1e-3, "DE axis-aligned", color=VERM, fontsize=20, fontweight="bold")
    ax.text(17_000, 3e3, "DE rotated", color=VERM, fontsize=20, fontweight="bold")
    ax.set_yscale("log"); ax.set_xlim(0, budget); ax.set_ylim(1e-10, 1e7)
    ax.set_yticks([1e-10, 1e-5, 1, 1e5]); ax.set_xticks([0, 20_000, 40_000])
    ax.set_yticklabels([M("10^{-10}"), M("10^{-5}"), M("1"), M("10^{5}")])
    ax.set_xticklabels([M("0"), M(r"20{,}000"), M(r"40{,}000")])
    ax.set_xlabel("Evaluations"); ax.set_ylabel("best f")
    clean(ax)
    fig.savefig(OUT / "rotation.png")
    plt.close(fig)
    return {f"{a} {k}": float(v[-1]) for (a, k), v in curves.items()}, {
        f"{a} {k}": [float(v[i]) for i in (10, 40, 79)] for (a, k), v in curves.items()}


def crossover_frames():
    f, R = rotated_valley(cond=30)
    p = np.array([-1.4, -1.2])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.4))
    for ax, title, dirs, col in [
            (axes[0], "binomial: along the axes", [np.array([1.0, 0.0]), np.array([0.0, 1.0])], DARK),
            (axes[1], "eigen: along the valley", [R[:, 0], R[:, 1]], VERM)]:
        landscape(ax, f, 3.0)
        for d, ln in zip(dirs, [1.6, 0.6]):
            for sgn in (1, -1):
                _arrow(ax, p, p + sgn * ln * d, col, lw=3.4)
        ax.plot(*p, "o", color=DARK, ms=12, mec="white", mew=2, zorder=9)
        ax.set_title(title, fontsize=24, color=col, pad=10)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.9, wspace=0.05)
    fig.savefig(OUT / "crossover_frames.png")
    plt.close(fig)


# ── C3 ──────────────────────────────────────────────────────────────────────
def restarts():
    """IPOP vs BIPOP restarts: bar width = evaluations, bar height = population size."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True)
    lam0 = 10
    x = 0
    for k in range(5):
        lam = lam0 * 2 ** k; L = 4 * lam
        axes[0].bar(x, lam, width=L, align="edge", color=BLUE, ec="white", lw=2)
        x += L
    rng = np.random.default_rng(5)
    x, used, k = 0, {"L": 0, "S": 0}, 0
    while x < 620:
        kind = "L" if used["L"] <= used["S"] else "S"
        if kind == "L":
            lam = lam0 * 2 ** k; k += 1
        else:
            lam = max(6, int(lam0 * (0.5 * 2 ** k) ** (rng.random() ** 2)))
        L = 4 * lam
        axes[1].bar(x, lam, width=L, align="edge", color=BLUE if kind == "L" else BLUE_SOFT,
                    ec="white", lw=2)
        x += L; used[kind] += L
    for ax, name in zip(axes, ["IPOP", "BIPOP"]):
        ax.text(-14, 30, name, ha="right", va="center", fontsize=22, color=BLUE, fontweight="bold")
        ax.set_ylim(0, 170); ax.axis("off")
    axes[1].set_xlim(0, 620)
    axes[1].text(640, 120, "large", color=BLUE, fontsize=19)
    axes[1].text(640, 40, "small", color="#4F8FBF", fontsize=19)
    fig.subplots_adjust(0.11, 0.02, 0.92, 0.98, hspace=0.12)
    fig.savefig(OUT / "restarts.png")
    plt.close(fig)


def population_schedules():
    D, budget = 10, 100_000
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    lam = 4 + int(3 * np.log(D)); t = 0; xs, ys = [], []
    for L in [6000, 9000, 14000, 21000, 50000]:
        xs += [t, min(t + L, budget)]; ys += [lam, lam]; t += L; lam *= 2
    ax.step(xs, ys, where="post", color=BLUE, lw=3.4)
    e = np.linspace(0, budget, 200)
    ax.plot(e, 18 * D + (4 - 18 * D) * e / budget, color=VERM, lw=3.4)
    ax.text(53_000, 170, "IPOP grows", color=BLUE, fontsize=22, fontweight="bold")
    ax.text(3_000, 192, "L-SHADE shrinks", color=VERM, fontsize=22, fontweight="bold")
    ax.set_xlabel("Evaluations"); ax.set_ylabel("population size")
    ax.set_xlim(0, budget); ax.set_ylim(0, 215)
    ax.set_xticks([0, 50_000, 100_000]); ax.set_xticklabels(["0", "50k", "100k"])
    ax.set_yticks([0, 100, 200])
    clean(ax)
    fig.savefig(OUT / "population_schedules.png")
    plt.close(fig)


# ── C4 ──────────────────────────────────────────────────────────────────────
def problem_dependence():
    """Who is faster on each BBOB function: log10 of the ERT ratio (COCO data archive)."""
    d = json.loads(DATA.read_text())
    ip, ls = d["2010/IPOP-CMA-ES_ros_noiseless"], d["2015/RL-SHADE-10e5_Tanabe"]
    cap = 3.2
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    groups = [(1, 5, "Independent\nvariables"), (6, 9, "Moderate"), (10, 14, "Elongated"),
              (15, 19, "Many minima,\nclear trend"), (20, 24, "Many minima,\nno trend")]
    for k, (a, b, lab) in enumerate(groups):
        if k % 2 == 0:
            ax.axvspan(a - 0.5, b + 0.5, color="#F2F4F6", zorder=0, lw=0)
        ax.text((a + b) / 2, cap + 0.35, lab, ha="center", va="bottom", fontsize=18, color=GRAY)
    for fn in range(1, 25):
        a, b = ip[str(fn)]["ert"], ls[str(fn)]["ert"]
        if not np.isfinite(a) and not np.isfinite(b):
            ax.plot(fn, 0, "o", ms=10, mfc="white", mec=GRAY, mew=2, zorder=4)
            continue
        r = np.log10(b / a) if np.isfinite(a) and np.isfinite(b) else (cap if np.isfinite(a) else -cap)
        r = float(np.clip(r, -cap, cap))
        c = BLUE if r > 0 else VERM
        ax.bar(fn, r, width=0.7, color=c, zorder=3)
        if abs(r) >= cap:   # the other algorithm never reached the target
            ax.plot(fn, r, marker="^" if r > 0 else "v", ms=14, color=c, zorder=4)
    ax.axhline(0, color=DARK, lw=1.2)
    ax.text(25.0, 1.8, "IPOP-CMA-ES\nfaster", color=BLUE, fontsize=20, fontweight="bold", va="center")
    ax.text(25.0, -1.8, "L-SHADE\nfaster", color=VERM, fontsize=20, fontweight="bold", va="center")
    ax.set_xlim(0.4, 24.6); ax.set_ylim(-cap - 0.6, cap + 1.2)
    ax.set_xticks(range(1, 25)); ax.set_xticklabels([M(i) for i in range(1, 25)])
    ax.set_yticks([-3, 0, 3]); ax.set_yticklabels([M("1000×"), "same", M("1000×")])
    ax.set_xlabel("BBOB function")
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0)
    fig.savefig(OUT / "problem_dependence.png")
    plt.close(fig)


if __name__ == "__main__":
    equations(); es_vs_de(); icons(); timeline(); cma_steps(); crossover_frames()
    restarts(); population_schedules(); problem_dependence()
    print("rotation:", rotation())


# ── combination / selection figures (narrowed talk) ─────────────────────────
OP_COL = ["#EDB48A", VERM, BLUE]          # DE rand/1, DE current-to-pbest/1, Gaussian (ES-like)


def alloc_shares():
    """Share of each operator over the run, IMODE's rule, mean of 5 seeds (rolling 10 gens)."""
    from alloc import run
    D, budget = 10, 30_000
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    sc = 1e3 ** (np.arange(D) / (D - 1))
    funcs = [("Elongated valley", lambda x: float(np.sum(sc * (Q @ x) ** 2))),
             ("Many local minima", lambda x: float(10 * D + np.sum(x * x - 10 * np.cos(2 * np.pi * x))))]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    grid = np.linspace(0, budget, 120)
    for ax, (name, f) in zip(axes, funcs):
        S = []
        for seed in range(1, 6):
            h = run(f, D, budget, seed)
            e = np.array([x[0] for x in h]); P = np.array([x[1] for x in h])
            R = np.array([P[max(0, i - 10):i + 1].mean(0) for i in range(len(P))])
            S.append(np.array([R[min(len(R) - 1, np.searchsorted(e, g))] for g in grid]))
        S = np.mean(S, 0)
        ax.stackplot(grid, S.T, colors=OP_COL, edgecolor="white", linewidth=0.8)
        ax.set_title(name, fontsize=22, color=DARK, pad=8)
        ax.set_xlim(0, budget); ax.set_ylim(0, 1)
        ax.set_xticks([0, 15_000, 30_000]); ax.set_xticklabels([M("0"), M("15{,}000"), M("30{,}000")])
        if ax is axes[1]:                        # the panels touch: drop the right panel's 0
            ax.set_xticks([15_000, 30_000]); ax.set_xticklabels([M("15{,}000"), M("30{,}000")])
        ax.set_xlabel("Evaluations")
        clean(ax)
    axes[0].set_ylabel("Fraction of new points")
    axes[0].set_yticks([0, 0.5, 1]); axes[0].set_yticklabels([M("0"), M("50%"), M("100%")])
    for y, lab, c in [(0.12, "DE from random points", DARK), (0.5, "DE toward the best", "white"),
                      (0.93, "ES-like Gaussian sampling", "white")]:
        axes[0].text(1500, y, lab, color=c, fontsize=18, fontweight="bold", va="center")
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(OUT / "alloc_shares.png")
    plt.close(fig)


def biedrzycki_bars():
    """CEC 2022 points of EA4eig configurations (Biedrzycki 2026, Table 2; 10-D and 20-D, 30 runs)."""
    rows = [("IDEbd + jSO only", 221_912, VERM), ("All 4 components", 159_090, GRAY), ("CoBiDE alone", 97_200, VERM_SOFT)]
    ranks = [f"Rank {r} of 17 variants" for r in (1, 15, 17)]   # among the 17 combinations of components, not CEC
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    fig.subplots_adjust(0.36, 0.04, 0.83, 0.86)
    for i, (lab, v, c) in enumerate(rows):
        ax.barh(i, v, color=c, height=0.62)
        ax.text(v + 4_000, i, M(f"{v:,}"), va="center", fontsize=22, color=DARK)
        ax.text(-6_000, i - 0.13, lab, va="center", ha="right", fontsize=22,
                color=VERM if i == 0 else DARK, fontweight="bold")
        ax.text(-6_000, i + 0.27, ranks[i], va="center", ha="right", fontsize=18, color="#5A5A5A")
    ax.invert_yaxis(); ax.set_xlim(0, 225_000); ax.axis("off")
    ax.text(225_000 / 2, -0.62, "CEC 2022 score, the higher the better", fontsize=20, color=GRAY, ha="center",
            va="bottom")                                         # centred over the bars
    fig.savefig(OUT / "biedrzycki.png", bbox_inches=None, transparent=True)
    plt.close(fig)

def selection_bars():
    """Kerschke & Trautmann 2019: mean relative ERT (lower is better)."""
    rows = [("best single algorithm", 30.37, GRAY), ("selector with sampling cost", 16.67, BLUE),
            ("selector without sampling cost", 13.60, BLUE_SOFT)]
    fig, ax = plt.subplots(figsize=(8.6, 3.0))
    for i, (lab, v, c) in enumerate(rows):
        ax.barh(i, v, color=c, height=0.62)
        ax.text(v + 0.5, i, M(f"{v:.2f}"), va="center", fontsize=21, color=DARK)
        ax.text(-0.6, i, lab, va="center", ha="right", fontsize=20, color=DARK)
    ax.invert_yaxis(); ax.set_xlim(0, 36); ax.axis("off")
    fig.savefig(OUT / "selection.png")
    plt.close(fig)


def llamea_bars():
    """LLaMEA (van Stein & Bäck 2025): anytime performance on BBOB 5-D (higher is better)."""
    rows = [("tuned CMA-ES", 0.742, BLUE), ("LLM-written", 0.733, VERM),
            ("default CMA-ES", 0.703, BLUE_SOFT), ("default DE", 0.628, VERM_SOFT)]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    for i, (lab, v, c) in enumerate(rows):
        ax.barh(i, v - 0.55, left=0.55, color=c, height=0.62)
        ax.text(v + 0.004, i, M(f"{v:.3f}"), va="center", fontsize=24, color=DARK)
        ax.text(0.545, i, lab, va="center", ha="right", fontsize=22, color=DARK,
                fontweight="bold" if i == 1 else "normal")
    ax.plot([0.55, 0.55], [-0.45, 3.45], color=GRAY, lw=1.5)
    ax.text(0.55, 3.75, M("0.55"), ha="center", va="top", fontsize=21, color=GRAY)
    ax.invert_yaxis(); ax.set_xlim(0.55, 0.78); ax.set_ylim(4.0, -0.6); ax.axis("off")
    fig.savefig(OUT / "llamea.png")
    plt.close(fig)


def aos_rules():
    """Same credits, three selection rules: how each turns credit into shares (illustrative)."""
    q = np.array([0.5, 0.3, 0.2])
    K, pmin = 3, 0.1
    pm = pmin + (1 - K * pmin) * q / q.sum()
    pmax = 1 - (K - 1) * pmin
    ap = np.array([pmax, pmin, pmin])                       # pursuit after convergence
    n = np.array([40, 15, 3]); C = 0.35
    bonus = C * np.sqrt(2 * np.log(n.sum()) / n)
    cols = ["#3D3D3D", "#8A8A8A", "#C4C4C4"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.6), gridspec_kw=dict(wspace=0.45))
    fig.subplots_adjust(bottom=0.2)
    titles = ["Reward", "Probability\nmatching", "Adaptive\npursuit", "UCB bandit"]
    data = [q, pm, ap, None]
    for ax, t, d in zip(axes, titles, data):
        ax.set_title(t, fontsize=24, color=DARK, pad=8)
        x = np.arange(3)
        if d is not None:
            ax.bar(x, d, color=cols, width=0.7)
            for i, v in enumerate(d):
                ax.text(i, v + 0.02, M(f"{v:.2f}"), ha="center", fontsize=22, color=DARK)
            ax.set_ylim(0, 1.0)
        else:
            ax.bar(x, q, color=cols, width=0.7)
            ax.bar(x, bonus, bottom=q, color="white", edgecolor=cols, hatch="//", width=0.7, lw=1.5)
            best = int(np.argmax(q + bonus))
            ax.annotate("Selected", xy=(best, q[best] + bonus[best] + 0.02), xytext=(best, 1.05),
                        ha="center", fontsize=20, color=DARK,
                        arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.5))
            ax.set_ylim(0, 1.15)
        ax.set_xticks(x); ax.set_xticklabels(["A", "B", "C"], fontsize=20)
        ax.set_yticks([]); clean(ax); ax.spines["left"].set_visible(False)
    axes[0].text(1.0, -0.2, "Input", ha="center", va="top", fontsize=20, color=GRAY,
                 transform=axes[0].get_xaxis_transform())
    l, r = axes[1].get_position().x0, axes[3].get_position().x1
    fig.text((l + r) / 2, 0.0, "Output: probability of each operator", ha="center", va="bottom", fontsize=20,
             color=GRAY)
    x0 = axes[0].get_position().x1; x1 = axes[1].get_position().x0
    fig.add_artist(FancyArrowPatch((x0 + 0.005, 0.45), (x1 - 0.005, 0.45), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=26, color=DARK, lw=2.8))
    axes[3].annotate("Bonus", xy=(0.85, q[1] + bonus[1] * 0.6), xytext=(-0.45, 0.95), fontsize=20, color=GRAY,
                     ha="left", arrowprops=dict(arrowstyle="-", color=GRAY, lw=1.2))
    fig.savefig(OUT / "aos_rules.png")
    plt.close(fig)


def valleys():
    """Two small landscapes for the rotation slide: the same valley, axis-aligned and tilted."""
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.5))
    for ax, th, name in [(axes[0], 0, "axis-aligned"), (axes[1], 35, "rotated")]:
        f, _ = rotated_valley(theta=th, cond=30)
        landscape(ax, f, 3.0, star=False)
        g = np.linspace(-3, 3, 200); X, Y = np.meshgrid(g, g)
        ax.contour(X, Y, f.grid(X, Y), levels=[0.5, 2, 5], colors=GRAY, linewidths=2.2)
        ax.set_title(name, fontsize=20, color=DARK, pad=6)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.84, wspace=0.08)
    fig.savefig(OUT / "valleys.png")
    plt.close(fig)


# ── pictograms for text cards (same size, same style; native boxes hold the words) ──
ICON = (2.0, 1.25)          # inches; placed at about this size on the slide


def _icon_ax():
    fig, ax = plt.subplots(figsize=ICON)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 2.0); ax.set_ylim(0, 1.25); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def _save_icon(fig, name):
    fig.savefig(OUT / f"{name}.png", transparent=True, bbox_inches=None, pad_inches=0)
    plt.close(fig)
    _crop_alpha(OUT / f"{name}.png", 200, pad=2)      # trim to the drawing, so edges align on the slide


def card_icons():
    from matplotlib.patches import FancyBboxPatch, Wedge
    # CoDE: one parent, three new points, the best one kept
    fig, ax = _icon_ax()
    p = np.array([0.3, 0.62])
    kids = [np.array([1.45, 1.02]), np.array([1.6, 0.62]), np.array([1.45, 0.22])]
    for k in kids:
        _arrow(ax, p, k, GRAY, lw=2.2, ms=14)
    ax.plot(*p, "o", ms=16, color=DARK, mec="white", mew=1.5, zorder=8)
    for i, k in enumerate(kids):
        ax.plot(*k, "o", ms=15, color=VERM if i == 1 else VERM_SOFT, mec="white", mew=1.5, zorder=8)
    ax.add_patch(Circle(kids[1], 0.17, fill=False, ec=VERM, lw=2.4, zorder=9))
    _save_icon(fig, "icon_code")
    # PAP: two separate populations, good points copied between them
    fig, ax = _icon_ax()
    rng = np.random.default_rng(2)
    for cx, col in [(0.42, BLUE), (1.58, VERM)]:
        ax.add_patch(FancyBboxPatch((cx - 0.36, 0.2), 0.72, 0.85, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc="white", ec=col, lw=2.2))
        pts = np.c_[cx + rng.uniform(-0.24, 0.24, 6), rng.uniform(0.33, 0.92, 6)]
        points(ax, pts, col, s=55, z=8)
    _arrow(ax, (0.82, 0.78), (1.18, 0.78), DARK, lw=2.2, ms=14)
    _arrow(ax, (1.18, 0.47), (0.82, 0.47), DARK, lw=2.2, ms=14)
    _save_icon(fig, "icon_pap")
    # HSES: three stages in a fixed order
    fig, ax = _icon_ax()
    for x0, w, col in [(0.05, 0.5, LIGHT), (0.6, 0.8, BLUE), (1.45, 0.5, LIGHT)]:
        ax.add_patch(FancyBboxPatch((x0, 0.45), w, 0.4, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=col, ec="none"))
    _arrow(ax, (0.05, 0.22), (1.95, 0.22), GRAY, lw=2.0, ms=13)
    _save_icon(fig, "icon_hses")
    # SaDE: roulette over 4 DE operators, slices sized by success
    fig, ax = _icon_ax()
    shares = [0.45, 0.25, 0.18, 0.12]
    cols = [VERM, "#E38A4F", VERM_SOFT, "#F6D8C2"]
    a0 = 90
    for sh, c in zip(shares, cols):
        ax.add_patch(Wedge((1.0, 0.6), 0.55, a0 - 360 * sh, a0, fc=c, ec="white", lw=2))
        a0 -= 360 * sh
    ax.add_patch(plt.Polygon([[1.0, 1.08], [0.9, 1.24], [1.1, 1.24]], color=DARK, zorder=9))
    _save_icon(fig, "icon_sade")
    # AMALGAM-SO: several algorithms' points in one population
    fig, ax = _icon_ax()
    ax.add_patch(FancyBboxPatch((0.25, 0.1), 1.5, 1.05, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="white", ec=GRAY, lw=2.2))
    rng = np.random.default_rng(5)
    for col, n in [(BLUE, 7), (VERM, 5), (GRAY, 3)]:
        points(ax, np.c_[rng.uniform(0.4, 1.6, n), rng.uniform(0.25, 1.0, n)], col, s=55, z=8)
    _save_icon(fig, "icon_amalgam")
    # MOS: DE and CMA-ES take turns; the share moves interval by interval
    fig, ax = _icon_ax()
    sh = [0.5, 0.6, 0.72, 0.8, 0.85]
    for i, v in enumerate(sh):
        x0 = 0.12 + i * 0.36
        ax.add_patch(plt.Rectangle((x0, 0.15), 0.3, 1.0 * v, color=VERM, lw=0))
        ax.add_patch(plt.Rectangle((x0, 0.15 + 1.0 * v), 0.3, 1.0 * (1 - v), color=BLUE, lw=0))
    _save_icon(fig, "icon_mos")


def signal_icons():
    """One picture per signal on the summary slide, echoing the slide where it was introduced."""
    from matplotlib.patches import FancyBboxPatch
    # recent success: shares over time (as on the IMODE slide)
    fig, ax = _icon_ax()
    t = np.linspace(0.05, 1.95, 60)
    rng = np.random.default_rng(1)
    a = 0.3 + 0.08 * np.sin(5 * t) + 0.03 * rng.standard_normal(60)
    b = 0.45 + 0.06 * np.cos(4 * t)
    ax.stackplot(t, 1.15 * a, 1.15 * b, 1.15 * (1 - a - b), colors=[VERM_SOFT, VERM, BLUE],
                 baseline="zero", edgecolor="white", linewidth=0.6)
    _save_icon(fig, "sig_success")
    # reward signals: the same three operators, a different winner under each way of counting
    fig, ax = _icon_ax()
    for g, hs in enumerate([(0.9, 0.55, 0.45), (0.35, 0.5, 0.95)]):
        for i, (h, c) in enumerate(zip(hs, OP_COL)):
            ax.add_patch(plt.Rectangle((0.12 + g * 0.98 + i * 0.27, 0.1), 0.22, h, color=c, lw=0))
    ax.plot([0.12, 0.88], [0.1, 0.1], color=DARK, lw=1.5); ax.plot([1.1, 1.86], [0.1, 0.1], color=DARK, lw=1.5)
    _save_icon(fig, "sig_reward")
    # problem features: random samples on a landscape
    fig, ax = plt.subplots(figsize=ICON); fig.subplots_adjust(0, 0, 1, 1)
    f, _ = rotated_valley(cond=8)
    landscape(ax, f, 4.8, star=False)
    ax.set_aspect("auto"); ax.set_ylim(-3.0, 3.0)        # 9.6 x 6 matches the 2.0 x 1.25 in icon
    points(ax, np.random.default_rng(3).uniform([-4.6, -2.8], [4.6, 2.8], (16, 2)), DARK, s=30, z=8)
    _save_icon(fig, "sig_features")
    # learned rule: a rule box above the optimizer, trained offline
    fig, ax = _icon_ax()
    ax.add_patch(FancyBboxPatch((0.45, 0.78), 1.1, 0.36, boxstyle="round,pad=0,rounding_size=0.08", fc=DARK, ec="none"))
    ax.add_patch(FancyBboxPatch((0.45, 0.1), 1.1, 0.36, boxstyle="round,pad=0,rounding_size=0.08", fc=VERM_SOFT, ec="none"))
    _arrow(ax, (0.8, 0.76), (0.8, 0.48), DARK, lw=2.2, ms=13)
    _arrow(ax, (1.2, 0.48), (1.2, 0.76), DARK, lw=2.2, ms=13)
    _save_icon(fig, "sig_learned")
    # LLM-written code: lines of code
    fig, ax = _icon_ax()
    for i, (ind, ln) in enumerate([(0, 1.2), (0.2, 1.0), (0.4, 0.8), (0.4, 1.1), (0.2, 0.6), (0, 0.9)]):
        y = 1.08 - i * 0.18
        ax.plot([0.3 + ind, 0.3 + ind + ln], [y, y], color=GRAY if i % 3 else DARK, lw=6, solid_capstyle="round")
    _save_icon(fig, "sig_llm")


def ela_figs():
    """ELA slide: random samples on an unknown landscape, and one small landscape per property."""
    class Trend:                     # many local minima on top of one overall bowl
        def __call__(self, x):
            return float(0.4 * (x @ x) + 3 * (2 - np.cos(2.2 * x[0]) - np.cos(2.2 * x[1])))

        def grid(self, X, Y):
            return 0.4 * (X * X + Y * Y) + 3 * (2 - np.cos(2.2 * X) - np.cos(2.2 * Y))
    fig, ax = plt.subplots(figsize=(3.0, 3.0)); fig.subplots_adjust(0, 0, 1, 1)
    landscape(ax, Trend(), 4.0, log=False, star=False)
    points(ax, np.random.default_rng(11).uniform(-3.8, 3.8, (40, 2)), DARK, s=46, z=8)
    fig.savefig(OUT / "ela_samples.png", bbox_inches=None, pad_inches=0); plt.close(fig)
    sph = Quadratic(np.eye(2))
    sep, _ = rotated_valley(theta=0, cond=8)
    for name, f, lim, log in [("ela_multi", Trend(), 3.0, False), ("ela_bowl", sph, 3.0, False),
                              ("ela_sep", sep, 3.0, False)]:
        fig, ax = plt.subplots(figsize=(1.2, 1.2)); fig.subplots_adjust(0, 0, 1, 1)
        landscape(ax, f, lim, n_levels=6, log=log, star=False)
        fig.savefig(OUT / f"{name}.png", bbox_inches=None, pad_inches=0); plt.close(fig)


def blackbox():
    """Slide 2: the function as it is, and what an optimizer knows after a few evaluations."""
    PATH = "#2F3A45"                    # neutral ink: this path is not DE, and vermillion means DE
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    class Trend:                     # many local minima on one overall bowl, minimum off-centre
        c = np.array([0.9, -0.6])

        def __call__(self, x):
            return self.grid(x[0], x[1])

        def grid(self, X, Y):
            X, Y = X - self.c[0], Y - self.c[1]
            return 0.35 * (X * X + Y * Y) + 2.2 * (2 - np.cos(1.9 * X) - np.cos(1.9 * Y))
    f = Trend()
    lim = 4.0

    def grad(x, h=1e-5):
        return np.array([(f(x + e) - f(x - e)) / (2 * h) for e in np.eye(2) * h])
    x0 = np.array([-0.85, 1.1])                      # far from the optimum but inside its basin
    path = [x0]
    for _ in range(40):
        path.append(path[-1] - 0.12 * grad(path[-1]))
    path = np.array(path)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    steps = path[[int(np.searchsorted(seg, t * seg[-1])) for t in (0, 0.33, 0.6, 0.8)]]
    view = (x0 + f.c) / 2; lim = 2.4                 # zoom onto the descent so the steps read large
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.4))
    ax = axes[0]
    landscape(ax, f, lim, n_levels=12, log=False, center=tuple(view))
    for a, b in zip(steps[:-1], steps[1:]):
        _arrow(ax, a, b, PATH, lw=3.4, ms=22)
    points(ax, steps[1:-1], PATH, s=70, z=8)
    ax.plot(*x0, "o", ms=16, color="white", mec=DARK, mew=3, zorder=9)
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=5, foreground="white")]
    ax.text(x0[0] + 0.25, x0[1] + 0.25, M(f"f = {f(x0):.1f}"), fontsize=27, color=DARK, ha="left",
            va="bottom", fontweight="bold", path_effects=halo)
    mid = (steps[0] + steps[1]) / 2
    ax.text(mid[0] + 0.22, mid[1] + 0.05, r"$-\nabla f$", fontsize=30, color=PATH, ha="left",
            va="center", path_effects=halo)
    ax.text(0.5, -0.03, "Formula known", transform=ax.transAxes, ha="center", va="top", fontsize=24, color=DARK)
    ax = axes[1]
    BOX = "#2E3B48"
    # the same view as the left panel, so the start point sits at the same place on both
    ax.add_patch(Rectangle((view[0] - lim, view[1] - lim), 2 * lim, 2 * lim, fc=BOX, ec="none"))
    probes = x0 + np.array([[0.0, 0.0], [1.9, 0.45], [-1.2, -0.9], [2.4, -0.7], [0.5, -1.7],
                            [2.1, -2.6], [-0.9, -2.9]])
    for k, q in enumerate(probes):
        ax.plot(*q, "o", ms=16 if k == 0 else 13, color="white", mec=DARK, mew=3 if k == 0 else 2, zorder=9)
        ax.text(q[0] + 0.22, q[1] + 0.2, M(f"f = {f(q):.1f}" if k == 0 else f"{f(q):.1f}"), fontsize=27 if k == 0 else 25, color="white",
                ha="left", va="bottom", fontweight="bold")
    ax.set_xlim(view[0] - lim, view[0] + lim); ax.set_ylim(view[1] - lim, view[1] + lim); ax.set_aspect("equal"); ax.axis("off")
    ax.text(0.5, -0.03, "Black box", transform=ax.transAxes, ha="center", va="top", fontsize=24, color=DARK)
    fig.subplots_adjust(0.01, 0.1, 0.99, 0.99, wspace=0.12)          # captions below the panels
    fig.savefig(OUT / "blackbox.png", transparent=True)
    plt.close(fig)


def _budget(v, cmap, n=20):
    """The budget as cells: the used ones take the colour of the value they returned (same order
    and colours as the points of `blackbox`), the rest are still to be given out."""
    used = len(v)
    fig, ax = plt.subplots(figsize=(9.6, 1.25))
    fig.subplots_adjust(0, 0, 1, 1)
    w, gap = 0.36, 0.08
    x0 = 1.55
    ax.text(x0 - 0.2, 0.62, "budget", fontsize=22, fontweight="bold", color=DARK, ha="right", va="center")
    norm = (v - v.min()) / (v.max() - v.min())
    for k in range(n):
        x = x0 + k * (w + gap)
        if k < used:
            ax.add_patch(plt.Rectangle((x, 0.42), w, 0.4, fc=cmap(norm[k]), ec="white", lw=1.5))
        else:
            ax.add_patch(plt.Rectangle((x, 0.42), w, 0.4, fc="white", ec=GRAY, lw=1.5, ls=(0, (3, 2))))

    def bracket(k0, k1, label, col, bold=False):
        xa, xb = x0 + k0 * (w + gap), x0 + k1 * (w + gap) - gap
        ax.plot([xa, xa, xb, xb], [0.33, 0.27, 0.27, 0.33], color=col, lw=1.8)
        ax.text((xa + xb) / 2, 0.2, label, fontsize=19, color=col, ha="center", va="top",
                fontweight="bold" if bold else "normal")
    bracket(0, used, f"{used} used", GRAY)
    bracket(used, n, f"who gets the other {n - used}?", DARK, bold=True)
    ax.set_xlim(0, x0 + n * (w + gap) + 0.1); ax.set_ylim(-0.12, 0.9); ax.axis("off")
    fig.savefig(OUT / "budget.png", bbox_inches="tight", pad_inches=0.02, transparent=True)
    plt.close(fig)


# ── beginner background and step-by-step method figures ─────────────────────
class _Trend:
    """Many local minima on one overall bowl, minimum off-centre (shared by several figures)."""
    c = np.array([0.9, -0.6])

    def __call__(self, x):
        return self.grid(x[0], x[1])

    def grid(self, X, Y):
        X, Y = X - self.c[0], Y - self.c[1]
        return 0.35 * (X * X + Y * Y) + 2.2 * (2 - np.cos(1.9 * X) - np.cos(1.9 * Y))


def example_icons():
    """Three real uses of black-box optimization, one pictogram each."""
    # a neural network
    fig, ax = _icon_ax()
    layers = [[0.35, 0.65, 0.95], [0.2, 0.5, 0.8, 1.1], [0.45, 0.85]]
    xs = [0.45, 1.0, 1.55]
    for (xa, la), (xb, lb) in zip(zip(xs, layers), zip(xs[1:], layers[1:])):
        for ya in la:
            for yb in lb:
                ax.plot([xa, xb], [ya, yb], color=LIGHT, lw=1.4, zorder=1)
    for x, la in zip(xs, layers):
        points(ax, np.c_[[x] * len(la), la], BLUE, s=110, z=5)
    _save_icon(fig, "ex_nn")
    # an evolved wire antenna on a ground plate
    fig, ax = _icon_ax()
    ax.add_patch(plt.Rectangle((0.55, 0.12), 0.9, 0.08, color=GRAY, lw=0))
    wire = np.array([[1.0, 0.2], [1.0, 0.45], [0.75, 0.6], [1.15, 0.75], [0.85, 0.92], [1.25, 1.05],
                     [1.05, 1.18]])
    ax.plot(*wire.T, color=VERM, lw=4, solid_capstyle="round", solid_joinstyle="round")
    from matplotlib.patches import Arc
    for r_ in (0.22, 0.38, 0.54):                  # radiated waves on both sides
        for th in (0, 180):
            ax.add_patch(Arc((1.0, 0.75), 2 * r_ + 0.5, 2 * r_ + 0.5, theta1=th - 35, theta2=th + 35,
                             color=GRAY, lw=2.2))
    _save_icon(fig, "ex_antenna")
    # a walking robot in a simulator
    fig, ax = _icon_ax()
    ax.plot([0.15, 1.85], [0.12, 0.12], color=LIGHT, lw=3)
    body = dict(color=DARK, lw=4, solid_capstyle="round")
    ax.add_patch(Circle((1.02, 1.05), 0.12, color=DARK))
    ax.plot([1.0, 0.95], [0.92, 0.55], **body)                       # torso
    ax.plot([0.95, 0.75, 0.68], [0.55, 0.35, 0.13], **body)          # back leg
    ax.plot([0.95, 1.15, 1.32], [0.55, 0.33, 0.16], **body)          # front leg
    ax.plot([0.98, 0.8, 0.72], [0.82, 0.68, 0.78], **body)           # arm
    ax.plot([0.98, 1.18, 1.3], [0.82, 0.7, 0.58], **body)
    _arrow(ax, (1.45, 0.75), (1.85, 0.75), GRAY, lw=2.4, ms=14)
    _save_icon(fig, "ex_robot")


def difficulties():
    """What makes f hard: many traps, a narrow tilted valley, and both at once without knowing."""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6))
    f2, _ = rotated_valley(theta=35, cond=60)
    panels = [(Rastrigin(), 3.2, False, "Many local minima"),
              (f2, 3.0, True, "a narrow tilted valley"),
              (_Trend(), 4.0, False, "real problems mix them")]
    for ax, (f, lim, log, title) in zip(axes, panels):
        landscape(ax, f, lim, n_levels=9 if not log else 14, log=log)
        ax.set_title(title, fontsize=22, color=DARK, pad=10)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.9, wspace=0.08)
    fig.savefig(OUT / "difficulties.png", transparent=True)
    plt.close(fig)


def ea_strip():
    """A real DE run on the mixed landscape: the population at three moments."""
    f = _Trend()
    rng = np.random.default_rng(3)
    n, F, CR = 24, 0.6, 0.9
    P = rng.uniform(-3.8, 3.8, (n, 2)); fit = np.array([f(p) for p in P])
    snaps = {0: P.copy()}
    for g in range(1, 13):
        for i in range(n):
            a, b, c = rng.choice([j for j in range(n) if j != i], 3, replace=False)
            v = P[a] + F * (P[b] - P[c])
            m = rng.random(2) < CR; m[rng.integers(2)] = True
            u = np.clip(np.where(m, v, P[i]), -4, 4); fu = f(u)
            if fu <= fit[i]:
                P[i], fit[i] = u, fu
        if g in (4, 12):
            snaps[g] = P.copy()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5))
    for ax, (g, X) in zip(axes, snaps.items()):
        landscape(ax, f, 4.0, n_levels=10, log=False)
        points(ax, X, VERM, s=70, z=8)
        ax.set_title(f"generation {g}", fontsize=22, color=DARK, pad=10)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.88, wspace=0.08)
    fig.savefig(OUT / "ea_strip.png", transparent=True)
    plt.close(fig)


def imode_step():
    """One IMODE generation with illustrative numbers: shares -> improvement -> new shares."""
    p = np.array([0.40, 0.35, 0.25]); q = np.array([0.5, 1.2, 0.3])
    new = np.clip(q / q.sum(), 0.1, 0.9); new = new / new.sum()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4), gridspec_kw=dict(wspace=0.55))
    data = [(p, "shares now", lambda v: M(f"{v:.0%}")), (q, "mean improvement", lambda v: M(f"{v:.1f}%")),
            (new, "new shares", lambda v: M(f"{v:.0%}"))]
    for ax, (d, title, fmt) in zip(axes, data):
        ax.bar(range(3), d, color=OP_COL, width=0.7)
        for i, v in enumerate(d):
            ax.text(i, v + max(d) * 0.04, fmt(v), ha="center", va="bottom", fontsize=20, color=DARK)
        ax.set_title(title, fontsize=22, color=DARK, pad=14)
        ax.set_ylim(0, max(d) * 1.3); ax.set_yticks([])
        ax.set_xticks(range(3)); ax.set_xticklabels(["rand", "best", "ES"], fontsize=19)
        clean(ax); ax.spines["left"].set_visible(False)
    for x, t in [(0.355, "make and score\n" + M("100") + " new points"), (0.655, "normalize and\nkeep in " + M("10") + "–" + M("90%"))]:
        fig.add_artist(FancyArrowPatch((x - 0.035, 0.5), (x + 0.035, 0.5), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=24, color=DARK, lw=2.6))
        fig.text(x, 0.58, t, ha="center", va="bottom", fontsize=17, color=GRAY)
    fig.savefig(OUT / "imode_step.png", transparent=True)
    plt.close(fig)


def ea4eig_wheel():
    """EA4eig's roulette: four algorithms, slices sized by success counts."""
    from matplotlib.patches import Wedge
    counts = [("IDEbd", 9, VERM), ("jSO", 6, "#E38A4F"), ("CMA-ES", 4, BLUE), ("CoBiDE", 3, VERM_SOFT)]
    tot = sum(c for _, c, _ in counts)
    fig, ax = plt.subplots(figsize=(4.6, 4.6)); fig.subplots_adjust(0, 0, 1, 1)
    a0 = 90 + 180 * counts[0][1] / tot          # the pointer lands in the middle of the first slice
    for name, c, col in counts:
        a1 = a0 - 360 * c / tot
        ax.add_patch(Wedge((0, 0), 1.0, a1, a0, fc=col, ec="white", lw=3))
        mid = np.deg2rad((a0 + a1) / 2)
        x, y = 1.12 * np.cos(mid), 1.12 * np.sin(mid)
        if abs(x) < 0.15 and y > 0:              # the slice under the pointer: label above it
            y = 1.45
        ax.text(x, y, name, ha="left" if x > 0.15 else "right" if x < -0.15 else "center",
                va="center", fontsize=20, color=DARK, fontweight="bold")
        a0 = a1
    ax.add_patch(plt.Polygon([[0, 1.02], [-0.11, 1.24], [0.11, 1.24]], color=DARK))
    ax.set_xlim(-2.1, 2.1); ax.set_ylim(-1.35, 1.65); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(OUT / "ea4eig_wheel.png", transparent=True)
    plt.close(fig)


def hidden_kinds():
    """Slide 4: two kinds of hard landscape (top) and what the optimizer sees of each (bottom)."""
    from matplotlib.patches import Rectangle
    lim = 3.0
    ras = Rastrigin()
    val, _ = rotated_valley(theta=35, cond=40)

    class Scaled:                                 # same shape, values in a range like the first
        def __init__(self, g, a):
            self.g, self.a = g, a

        def __call__(self, x):
            return self.a * self.g(x)

        def grid(self, X, Y):
            return self.a * self.g.grid(X, Y)
    kinds = [("Many local minima", ras, False), ("Elongated valley", Scaled(val, 0.12), True)]
    P = np.array([[-2.1, 1.3], [0.3, 1.8], [1.5, 0.8], [-0.9, 0.0], [1.0, -0.9], [-1.9, -1.6],
                  [0.1, -2.2]])
    fig = plt.figure(figsize=(13.0, 3.25))
    w, gap, pair_gap = 0.205, 0.055, 0.09
    lefts = [0.0, w + gap, 2 * w + gap + pair_gap, 3 * w + 2 * gap + pair_gap]
    BOX = "#2E3B48"
    for c, (name, f, log) in enumerate(kinds):
        ax = fig.add_axes([lefts[2 * c], 0.0, w, 0.82])
        landscape(ax, f, lim, n_levels=10 if not log else 14, log=log)
        ax.scatter(P[:, 0], P[:, 1], s=90, fc="none", ec="white", lw=2.4, zorder=6)
        bx = fig.add_axes([lefts[2 * c + 1], 0.0, w, 0.82])
        bx.add_patch(Rectangle((-lim, -lim), 2 * lim, 2 * lim, fc=BOX, ec="none"))
        for q in P:
            bx.plot(*q, "o", ms=12, color="white", mec=DARK, mew=2, zorder=9)
            bx.text(q[0] + 0.2, q[1] + 0.18, M(f"{f(q):.1f}"), fontsize=23, color="white",
                    ha="left", va="bottom")
        bx.set_xlim(-lim, lim); bx.set_ylim(-lim, lim); bx.set_aspect("equal"); bx.axis("off")
        mid = (lefts[2 * c] + lefts[2 * c + 1] + w) / 2
        fig.text(mid, 0.87, name, ha="center", va="bottom", fontsize=24, color=DARK)
        a0 = lefts[2 * c] + w
        fig.add_artist(FancyArrowPatch((a0 + 0.008, 0.41), (a0 + gap - 0.008, 0.41),
                                       transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=22, color=DARK, lw=2.6))
    fig.savefig(OUT / "hidden_kinds.png", transparent=True)
    plt.close(fig)


def slope_fails():
    """Slide 4 (A): plain slope-following on the two kinds of landscape."""
    PATH = "#2F3A45"                    # neutral ink: this path is not DE, and vermillion means DE
    ras = Rastrigin()
    val, R = rotated_valley(theta=35, cond=60)

    def compass(f, x0, step, evals, shrink=0.5):
        """Try the four neighbours along the axes; move to the first better one, else halve the step.
        This is the "try nearby, move if better" search the slide talks about (no gradient). Stops after
        `evals` evaluations, the same budget on both landscapes."""
        x = np.array(x0, float); fx = f(x); p = [x.copy()]; n = 1
        while n < evals:
            for d in (np.array([1, 0]), np.array([0, 1]), np.array([-1, 0]), np.array([0, -1])):
                y = x + step * d; n += 1
                if f(y) < fx:
                    x, fx = y, f(y); p.append(x.copy()); break
                if n >= evals:
                    break
            else:
                step *= shrink
        return np.array(p)
    pa = compass(ras, [-0.56, 0.6], 0.15, 100)
    pb = compass(val, -2.6 * R[:, 0] + 0.7 * R[:, 1], 0.45, 100)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.4))
    for ax, f, path, log, lim, title in [(axes[0], ras, pa, False, 2.0, "Many local minima"),
                                          (axes[1], val, pb, True, 3.0, "Elongated valley")]:
        landscape(ax, f, lim, n_levels=10 if not log else 14, log=log)
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        # the whole path as searched (steps along the axes), and a head at the end pointing the way it went
        ax.plot(*path.T, color=PATH, lw=3.2, zorder=7, solid_joinstyle="round", solid_capstyle="round")
        need = 0.3 if not log else 0.6
        k = max(i for i in range(len(path)) if np.linalg.norm(path[-1] - path[i]) >= need)
        d = path[-1] - path[k]
        ax.plot(*path[-1], marker=(3, 0, np.degrees(np.arctan2(d[1], d[0])) - 90), ms=16, color=PATH,
                mec="none", zorder=8)
        ax.plot(*path[0], "o", ms=15, color="white", mec=DARK, mew=3, zorder=9)
        ax.text(0.5, -0.03, title, transform=ax.transAxes, ha="center", va="top", fontsize=24, color=DARK)
    fig.subplots_adjust(0.01, 0.1, 0.99, 0.99, wspace=0.12)          # captions below the panels
    fig.savefig(OUT / "slope_fails.png", transparent=True)
    plt.close(fig)


def two_kinds():
    """Slide 4 (B): the two kinds of landscape, large."""
    val, _ = rotated_valley(theta=35, cond=40)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.4))
    for ax, f, log, title in [(axes[0], Rastrigin(), False, "Many local minima"),
                              (axes[1], val, True, "Elongated valley")]:
        landscape(ax, f, 3.0, n_levels=10 if not log else 14, log=log)
        ax.set_title(title, fontsize=24, color=DARK, pad=10)
    fig.subplots_adjust(0.01, 0.02, 0.99, 0.9, wspace=0.12)
    fig.savefig(OUT / "two_kinds.png", transparent=True)
    plt.close(fig)


# ── method slides: DE, SHADE, LSHADE-SPACMA ─────────────────────────────────
def de_step():
    """DE's three steps on one member: mutate, cross over, select."""
    f = _Trend()
    rng = np.random.default_rng(4)
    pop = rng.uniform(-3.4, 3.4, (14, 2))
    xi = np.array([-2.2, 1.6]); r1, r2, r3 = np.array([-1.0, -2.6]), np.array([3.2, 0.4]), np.array([2.4, -0.4])
    v = r1 + 0.8 * (r2 - r3)
    u = np.array([v[0], xi[1]])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.0))
    for ax, t in zip(axes, ["1  Mutation", "2  Crossover", "3  Selection"]):
        landscape(ax, f, 3.8, n_levels=10, log=False)
        points(ax, pop, VERM_SOFT, s=60)
        ax.set_title(t, fontsize=24, color=DARK, pad=10)
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=4, foreground="white")]
    ax = axes[0]
    points(ax, np.vstack([r1, r2, r3]), VERM, s=110, z=8)
    _arrow(ax, r3, r2, DARK, lw=2.6)
    _arrow(ax, r1, v, VERM, lw=3.4)
    ax.plot(*v, "o", ms=14, mfc="white", mec=VERM, mew=3, zorder=9)
    for p_, t, dx, dy in [(r1, r"$x_{r1}$", -0.2, 0.35), (r2, r"$x_{r2}$", 0.3, -0.45), (r3, r"$x_{r3}$", 0.0, -0.6),
                          (v, r"$v$", 0.35, 0.2)]:
        ax.text(p_[0] + dx, p_[1] + dy, t, fontsize=24, color=DARK, ha="center", path_effects=halo)
    ax = axes[1]
    ax.plot(*xi, "o", ms=14, color=DARK, mec="white", mew=2, zorder=9)
    ax.plot(*v, "o", ms=14, mfc="white", mec=VERM, mew=3, zorder=9)
    ax.plot([v[0], v[0]], [v[1], u[1]], color=DARK, lw=1.8, ls=(0, (4, 3)), zorder=6)
    ax.plot([xi[0], u[0]], [xi[1], u[1]], color=DARK, lw=1.8, ls=(0, (4, 3)), zorder=6)
    ax.plot(*u, "s", ms=13, color=VERM, mec="white", mew=2, zorder=9)
    for p_, t, dx, dy in [(xi, r"$x_i$", -0.1, 0.35), (v, r"$v$", 0.35, 0.2), (u, r"$u$", 0.35, 0.25)]:
        ax.text(p_[0] + dx, p_[1] + dy, t, fontsize=24, color=DARK, ha="center", path_effects=halo)
    ax = axes[2]
    ax.plot(*xi, "o", ms=14, color=LIGHT, mec="white", mew=2, zorder=9)
    ax.plot(*u, "s", ms=13, color=VERM, mec="white", mew=2, zorder=9)
    _arrow(ax, xi, u, DARK, lw=2.4, ms=18)
    ax.text(*(u + np.array([0.0, 0.45])), r"$f(u) \leq f(x_i)$", fontsize=22, color=DARK, ha="center",
            path_effects=halo)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.9, wspace=0.06)
    fig.savefig(OUT / "de_step.png", transparent=True)
    plt.close(fig)


def shade_memory():
    """SHADE: tried F values, the successful ones weighted by improvement, and the new memory value."""
    rng = np.random.default_rng(2)
    F = np.clip(0.5 + 0.1 * np.tan(np.pi * (rng.random(16) - 0.5)), 0.05, 1.0)
    ok = (np.abs(F - 0.72) < 0.17) & (rng.random(16) < 0.85)
    gain = np.where(ok, rng.uniform(0.2, 1.0, 16) * (1.2 - np.abs(F - 0.72)), 0)
    w = gain[ok] / gain[ok].sum()
    new = np.sum(w * F[ok] ** 2) / np.sum(w * F[ok])
    fig, ax = plt.subplots(figsize=(11.0, 3.6))
    ax.plot([0, 1], [0, 0], color=GRAY, lw=1.6)
    for t in (0, 0.5, 1):
        ax.plot([t, t], [-0.05, 0.05], color=GRAY, lw=1.6)
        ax.text(t, -0.16, M(f"{t:g}"), ha="center", va="top", fontsize=22, color=DARK)
    ax.scatter(F[~ok], np.zeros((~ok).sum()) + 0.35, s=90, color=LIGHT, edgecolors="white", zorder=5)
    ax.scatter(F[ok], np.zeros(ok.sum()) + 0.35, s=120 + 900 * gain[ok], color=VERM, edgecolors="white",
               zorder=6)
    ax.plot([0.5, 0.5], [0.02, 0.7], color=GRAY, lw=2, ls=(0, (4, 3)))
    ax.plot([new, new], [0.02, 0.7], color=VERM, lw=3)
    ax.text(0.49, 0.78, M(r"M_F^{\mathrm{old}}"), ha="right", va="bottom", fontsize=26, color=GRAY)
    ax.text(new + 0.01, 0.78, M(r"M_F^{\mathrm{new}}"), ha="left", va="bottom", fontsize=26, color=VERM)
    ax.text(1.04, 0, M("F"), ha="left", va="center", fontsize=26, color=DARK)
    ax.set_xlim(-0.05, 1.12); ax.set_ylim(-0.4, 1.0); ax.axis("off")
    fig.savefig(OUT / "shade_memory.png", transparent=True)
    plt.close(fig)


def spacma_fcp():
    """Share of L-SHADE trials (FCP) over the run of our simplified LSHADE-SPACMA, mean of 5 runs."""
    from spacma import run
    D, budget = 10, 30_000
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    sc = 1e4 ** (np.arange(D) / (D - 1))
    funcs = [("Many local minima", lambda x: float(10 * D + np.sum(x * x - 10 * np.cos(2 * np.pi * x)))),
             ("Elongated valley", lambda x: float(np.sum(sc * (Q @ x) ** 2)))]
    grid = np.linspace(0, budget, 120)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    for ax, (name, f) in zip(axes, funcs):
        S = []
        for seed in range(1, 6):
            h = run(f, D, budget, seed)
            S.append(np.interp(grid, h[:, 0], h[:, 1]))
        S = np.mean(S, 0)
        ax.fill_between(grid, 0, S, color=VERM, lw=0)
        ax.fill_between(grid, S, 1, color=BLUE, lw=0)
        for lim_ in (0.2, 0.8):                      # FCP is kept in [0.2, 0.8]
            ax.axhline(lim_, color="white", lw=1.6, ls=(0, (5, 4)), zorder=3)
        ax.annotate(name, (0.5, 0), xycoords="axes fraction", xytext=(0, -58), textcoords="offset points",
                    ha="center", va="top", fontsize=21, color=DARK)    # each panel's caption under its axis label
        ax.set_xlim(0, budget); ax.set_ylim(0, 1)
        ax.set_xticks([0, 15_000, 30_000]); ax.set_xticklabels([M("0"), M("15{,}000"), M("30{,}000")])
        ax.set_xlabel("Evaluations", fontsize=18, color="#4A4A4A")      # as on the other charts
        clean(ax)
    axes[1].tick_params(axis="y", length=0)          # the shared axis is labelled on the left panel only
    axes[0].set_yticks([0, 0.5, 1]); axes[0].set_yticklabels([M("0%"), M("50%"), M("100%")])
    axes[0].set_ylabel("Share of new points", fontsize=18, color="#4A4A4A")
    axes[0].text(1500, 0.42, "L-SHADE", color="white", fontsize=20, fontweight="bold", va="center")
    axes[0].text(1500, 0.9, "CMA-ES", color="white", fontsize=20, fontweight="bold", va="center")
    axes[0].text(28_500, 0.87, "Upper limit", color="white", fontsize=18, ha="right", va="bottom")
    axes[0].text(28_500, 0.13, "Lower limit", color="white", fontsize=18, ha="right", va="top")
    fig.subplots_adjust(wspace=0.3)                  # room for both panels' end labels, 30,000 and 0
    fig.savefig(OUT / "spacma_fcp.png")
    plt.close(fig)


def agenda_icons():
    """Pictures for the agenda cards, bare like the CMA-ES and DE flow icons: the card is the only box."""
    def base():
        return _icon_ax()
    # combining: the share of new points of each operator over a run
    fig, ax = base()
    t = np.linspace(0.18, 1.82, 60)
    rng = np.random.default_rng(1)
    a = 0.3 + 0.08 * np.sin(5 * t) + 0.03 * rng.standard_normal(60)
    b = 0.45 + 0.06 * np.cos(4 * t)
    y0, h = 0.16, 0.93
    lo = y0 + 0 * t
    for part, c in [(a, VERM_SOFT), (b, VERM), (1 - a - b, BLUE)]:
        ax.fill_between(t, lo, lo + h * part, color=c, lw=0)
        lo = lo + h * part
        ax.plot(t, lo, color="white", lw=0.8)
    _save_icon(fig, "agenda_comb")
    # do components help: the full method against one with components removed (also bare, for cards and rows
    # that are already tinted)
    for name, framed in (("agenda_parts", True), ("icon_parts", False)):
        fig, ax = base() if framed else _icon_ax()
        for x, hgt, c, n in [(0.55, 0.5, GRAY, 4), (1.15, 0.75, VERM, 2)]:     # bar = score, dots = components
            ax.add_patch(plt.Rectangle((x, 0.18), 0.32, hgt, color=c, lw=0))
            for j in range(n):
                ax.plot(x + 0.16 - 0.06 * (n - 1) + 0.12 * j, 0.18 + hgt + 0.11, "o", ms=5, color=DARK, zorder=8)
        ax.plot([0.4, 1.62], [0.18, 0.18], color=DARK, lw=1.6)
        _save_icon(fig, name)


def flow_icons():
    """One small picture above each box of the DE (slide 7) and CMA-ES (slide 12) flowcharts."""
    from matplotlib.patches import Ellipse as El
    rng = np.random.default_rng(6)
    pop = rng.uniform([0.15, 0.15], [1.85, 1.1], (12, 2))

    def base():                                  # bare: the agenda card is already a tinted box
        return _icon_ax()
    # DE
    fig, ax = base(); points(ax, pop, VERM_SOFT, s=60); _save_icon(fig, "flow_de_pop")
    fig, ax = base(); points(ax, pop, VERM_SOFT, s=45, alpha=0.6)
    a, b, c = np.array([0.35, 0.3]), np.array([1.6, 1.0]), np.array([1.0, 0.75])
    points(ax, np.vstack([a, b, c]), VERM, s=70, z=8)
    _arrow(ax, c, b, DARK, lw=2.2, ms=13); _arrow(ax, a, a + 0.9 * (b - c), VERM, lw=2.6, ms=15)
    ax.plot(*(a + 0.9 * (b - c)), "o", ms=10, mfc="white", mec=VERM, mew=2.4, zorder=9)
    _save_icon(fig, "flow_de_mut")
    fig, ax = base()
    xi, v = np.array([0.45, 0.95]), np.array([1.5, 0.35]); u = np.array([v[0], xi[1]])
    ax.plot([xi[0], u[0]], [xi[1], u[1]], color=DARK, lw=1.6, ls=(0, (3, 2)))
    ax.plot([v[0], u[0]], [v[1], u[1]], color=DARK, lw=1.6, ls=(0, (3, 2)))
    ax.plot(*xi, "o", ms=11, color=DARK, mec="white", mew=1.5, zorder=9)
    ax.plot(*v, "o", ms=10, mfc="white", mec=VERM, mew=2.4, zorder=9)
    ax.plot(*u, "s", ms=11, color=VERM, mec="white", mew=1.5, zorder=9)
    _save_icon(fig, "flow_de_cx")
    fig, ax = base()
    ax.plot(0.6, 0.62, "o", ms=13, color=LIGHT, mec="white", mew=1.5, zorder=9)
    ax.plot(1.4, 0.62, "s", ms=13, color=VERM, mec="white", mew=1.5, zorder=9)
    _arrow(ax, (0.75, 0.62), (1.25, 0.62), DARK, lw=2.4, ms=15)
    _save_icon(fig, "flow_de_sel")
    # CMA-ES
    def ell(ax, w_, h_, ang, col=BLUE, ls="-"):
        ax.add_patch(El((1.0, 0.62), w_ * 0.8, h_ * 0.8, angle=ang, fill=False, ec=col, lw=2.4, ls=ls, zorder=6))
    S = np.clip(np.random.default_rng(3).standard_normal((12, 2)), -1.6, 1.6) @ np.diag([0.26, 0.15])
    S = S @ np.array([[np.cos(0.5), np.sin(0.5)], [-np.sin(0.5), np.cos(0.5)]]) + [1.0, 0.62]
    fig, ax = base(); ell(ax, 1.4, 0.8, 28); points(ax, S, BLUE, s=45); _save_icon(fig, "flow_cma_sample")
    shade = [BLUE if k % 2 == 0 else BLUE_SOFT for k in range(12)]
    fig, ax = base(); ell(ax, 1.4, 0.8, 28, col=BLUE_SOFT)
    ax.scatter(S[:, 0], S[:, 1], s=45, c=shade, edgecolors="white", linewidths=1.2, zorder=7)
    _save_icon(fig, "flow_cma_eval")
    best = S[np.argsort(S[:, 0] + S[:, 1])[-5:]]
    fig, ax = base(); ell(ax, 1.4, 0.8, 28, col=BLUE_SOFT)
    points(ax, S, LIGHT, s=35); points(ax, best, BLUE, s=55, z=8); _save_icon(fig, "flow_cma_best")
    fig, ax = base(); ell(ax, 1.4, 0.8, 28, col=BLUE_SOFT, ls="--")
    ax.add_patch(El((1.1, 0.68), 1.45, 0.34, angle=28, fill=False, ec=BLUE, lw=2.8, zorder=7))
    _save_icon(fig, "flow_cma_update")


def _ea_gen():
    """One run of a plain evolutionary algorithm on _Trend (shared by slide 6 and the design-choices slide):
    10 points, the best 5 each make two new points nearby, the best 10 of all 20 are kept."""
    f = _Trend()
    rng = np.random.default_rng(11)
    n, lim, sig = 10, 4.0, 0.75
    P = rng.uniform(-3.0, 3.0, (n, 2)); fit = np.array([f(p) for p in P])
    snaps = {0: P.copy()}

    def step(P, fit, sig):
        order = np.argsort(fit); par = P[order[: n // 2]]; rest = P[order[n // 2:]]
        kids = np.clip(np.repeat(par, 2, 0) + sig * rng.standard_normal((n, 2)), -lim + 0.4, lim - 0.4)
        kf = np.array([f(k) for k in kids])
        allP, allf = np.vstack([P, kids]), np.r_[fit, kf]
        keep = np.argsort(allf)[:n]
        return par, rest, kids, allP, keep, allP[keep], allf[keep]
    par, rest, kids, allP, keep, P1, f1 = step(P, fit, sig)
    P, fit = P1, f1
    for g in range(2, 13):
        *_, P, fit = step(P, fit, sig * 0.85 ** g)
        if g in (4, 12):
            snaps[g] = P.copy()
    snaps = {0: snaps[0], 1: P1, 4: snaps[4], 12: snaps[12]}
    return dict(f=f, lim=lim, par=par, rest=rest, kids=kids, allP=allP, keep=keep, P1=P1, snaps=snaps)


EA_PT = "#2F3A45"           # a generic algorithm: neutral points (vermillion means DE)


def _ea_step(a, k, E, scale=1.0):
    """Step k of the plain EA's generation: 0 parent selection, 1 new points, 2 survivor selection."""
    landscape(a, E["f"], E["lim"], n_levels=9, log=False, star=False)
    PT = EA_PT
    if k == 0:
        points(a, E["par"], PT, s=40 * scale, z=8)
        a.scatter(*E["rest"].T, s=24 * scale, color="white", alpha=0.5, lw=0, zorder=6)   # dropped, as in step 3
    elif k == 1:
        points(a, E["par"], PT, s=40 * scale, z=8)
        for p_, c_ in zip(np.repeat(E["par"], 2, 0), E["kids"]):
            a.plot([p_[0], c_[0]], [p_[1], c_[1]], color="white", lw=1.3 * scale, zorder=6)
        a.scatter(*E["kids"].T, s=36 * scale, facecolors="white", edgecolors=PT, linewidths=1.8 * scale, zorder=8)
    else:
        lost = np.delete(E["allP"], E["keep"], 0)
        a.scatter(*lost.T, s=24 * scale, color="white", alpha=0.5, lw=0, zorder=6)
        points(a, E["P1"], PT, s=40 * scale, z=8)


EA_STEPS = ["Parent selection", "Generation of new points", "Survivor selection"]   # the standard terms


def ea_cycle():
    """Slide 6: a plain evolutionary algorithm. Top: the population over generations; below, one generation
    magnified out of the first arrow, its three steps named with the standard terms."""
    E = _ea_gen()
    f, lim, snaps = E["f"], E["lim"], E["snaps"]
    from matplotlib.patches import FancyArrowPatch as FAP, FancyBboxPatch
    PT = EA_PT
    # top: the population over generations (the main element)
    # bottom: one generation, magnified out of the first arrow
    # each panel's caption below it; the box's title centred over its three panels
    S = 1.75
    bh = 0.25 + 0.32 + S + 0.22 + 0.36 + 0.1          # caption row, panels (badges above them), title row
    P, G = 1.95, 0.95
    by = 0.05; yt = by + bh + 0.5
    FW, FH = 12.0, yt + P + 0.06
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    xs = [(FW - 4 * P - 3 * G) / 2 + k * (P + G) for k in range(4)]
    for k, (g, X) in enumerate(snaps.items()):
        a = fig.add_axes([xs[k] / FW, yt / FH, P / FW, P / FH])
        landscape(a, f, lim, n_levels=9, log=False)
        points(a, X, PT, s=45, z=8)
        ax0.text(xs[k] + P / 2, yt - CAP_GAP, M(f"g = {g}"), ha="center", va="top", fontsize=21, color=DARK)
        if k < 3:
            hot = k == 0
            ax0.add_patch(FAP((xs[k] + P + 0.08, yt + P / 2), (xs[k + 1] - 0.08, yt + P / 2), arrowstyle="-|>",
                              mutation_scale=26 if hot else 22, color=DARK, lw=3.4 if hot else 2.4))
    # magnified box for the first arrow: as wide as the row above
    bx, bw = xs[0], xs[3] + P - xs[0]
    # one tinted panel, no border, with a wedge rising between the first two snapshots up to the arrow it opens
    TINT6 = "#EAEFF4"
    ax0.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.15", fc=TINT6,
                                 ec="none", zorder=0))
    xm = xs[0] + P + G / 2
    ax0.add_patch(plt.Polygon([[xm - 0.3, by + bh - 0.01], [xm + 0.3, by + bh - 0.01], [xm, yt + P / 2 - 0.14]],
                              closed=True, fc=TINT6, ec="none", zorder=0))
    ax0.text(bx + bw / 2, by + bh - 0.12, "One generation", ha="center", va="top", fontsize=20, color=DARK,
             fontweight="bold")
    Gs = 1.1; left = bx + bw / 2 - (3 * S + 2 * Gs) / 2
    py = by + 0.25 + 0.32
    titles = EA_STEPS                    # numbered by badges, as on the rings; the specifics are in the notes
    for k in range(3):
        x = left + k * (S + Gs)
        a = fig.add_axes([x / FW, py / FH, S / FW, S / FH])
        _ea_step(a, k, E)
        ax0.text(x + S / 2, py - CAP_GAP, titles[k], ha="center", va="top", fontsize=18, color=DARK)
        _badge(ax0, x, py + S, k + 1, PT)
        if k < 2:
            ax0.add_patch(FAP((x + S + 0.15, py + S / 2), (x + S + Gs - 0.15, py + S / 2),
                              arrowstyle="-|>", mutation_scale=18, color=DARK, lw=2.2))
    fig.savefig(OUT / "ea_cycle.png", transparent=True, bbox_inches=None)
    plt.close(fig)

def de_flow():
    """Slide 7: DE as data flow. The population is a row of slots; three random picks feed mutate,
    x_i feeds cross over and select, and the better of u and x_i goes back into slot i."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(12.6, 4.55))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(-0.3, 12.6); ax.set_ylim(1.6, 6.15); ax.axis("off")
    TINT_DE_ = "#FBEEE5"
    xs_ = {k: 1.45 + (k - 1) * 1.17 for k in range(1, 9)}
    role = {2: "r1", 3: "r2", 4: "r3", 6: "i"}
    ax.add_patch(FancyBboxPatch((0.9, 4.45), 9.3, 1.0, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=PANEL, ec=PANEL_EDGE, lw=1.2))
    ax.text(0.75, 4.95, "Population", ha="right", va="center", fontsize=22, color=DARK, fontweight="bold")
    for k, x in xs_.items():
        r = role.get(k)
        fc = DARK if r == "i" else (VERM if r else VERM_SOFT)
        ax.plot(x, 5.08, "o", ms=22, color=fc, mec="white", mew=2, zorder=6)
        ax.text(x, 4.68, M(f"x_{{{r}}}" if r else f"x_{k}"), ha="center", va="center", fontsize=22,
                color=DARK if r else GRAY)

    def box(cx, w, t):
        ax.add_patch(FancyBboxPatch((cx - w / 2, 2.35), w, 0.95, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc=TINT_DE_, ec="none", zorder=3))
        ax.text(cx, 2.82, t, ha="center", va="center", fontsize=24, color=VERM, fontweight="bold", zorder=4)
    cm, cc, cs = xs_[3], xs_[6], 11.1
    box(cm, 2.6, "Mutation"); box(cc, 2.4, "Crossover"); box(cs, 2.2, "Selection")

    def cells(x, y, cols, cw=0.15, ch=0.3):
        """A point drawn as its coordinates: one cell per coordinate, coloured by where it came from."""
        x0 = x - len(cols) * cw / 2
        for k_, c_ in enumerate(cols):
            ax.add_patch(plt.Rectangle((x0 + k_ * cw, y), cw * 0.86, ch, color=c_, lw=0, zorder=7))
    take = [True, False, True, True, False]            # which coordinates u takes from v
    kw = dict(arrowstyle="-|>", mutation_scale=20, lw=2.4, zorder=5)
    for k in (2, 3, 4):
        ax.add_patch(FancyArrowPatch((xs_[k], 4.4), (xs_[k], 3.33), color=VERM, **kw))
    ax.add_patch(FancyArrowPatch((cc, 4.4), (cc, 3.33), color=DARK, **kw))
    ax.add_patch(FancyArrowPatch((cc + 0.25, 4.4), (cs - 0.4, 3.33), color=DARK, ls=(0, (4, 3)), **kw))
    ax.add_patch(FancyArrowPatch((cm + 1.3, 2.82), (cc - 1.2, 2.82), color=DARK, **kw))
    mv = (cm + 1.3 + cc - 1.2) / 2
    ax.text(mv, 2.95, M("v"), ha="center", va="bottom", fontsize=26, color=VERM)
    ax.add_patch(FancyArrowPatch((cc + 1.2, 2.82), (cs - 1.1, 2.82), color=DARK, **kw))
    mu_ = (cc + 1.2 + cs - 1.1) / 2
    ax.text(mu_, 2.95, M("u"), ha="center", va="bottom", fontsize=26, color=VERM)
    # the winner goes back into slot i, around the outside
    yt = 5.8
    ax.plot([cs + 1.1, 12.45, 12.45, cc], [2.82, 2.82, yt, yt], color=DARK, lw=2.4, solid_joinstyle="round")
    ax.add_patch(FancyArrowPatch((cc, yt), (cc, 5.35), color=DARK, **kw))
    ax.text(9.2, yt + 0.08, "The better returns to slot " + M("i") + ", then the next " + M("i"),
            ha="center", va="bottom", fontsize=20, color=GRAY)
    # parameters where they act
    ax.text(cm, 2.2, "Add a scaled difference", ha="center", va="top", fontsize=20, color=DARK)
    ax.text(cc, 2.2, "Mix coordinates", ha="center", va="top", fontsize=20, color=DARK)
    ax.text(cs, 2.2, "Keep the better", ha="center", va="top", fontsize=20, color=DARK)
    fig.savefig(OUT / "de_flow.png", transparent=True)
    plt.close(fig)


# ── DE step by step (slides 8-10) ──────────────────────────────────────────
def _halo():
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=5, foreground="white")]


def de_mutation():
    """Mutation in a spread and in a gathered population: the same rule makes big and small steps."""
    f = _Trend(); lim = 4.0; F = 0.8
    rng = np.random.default_rng(2)
    cases = [("Spread out, so large steps", rng.uniform(-3.3, 3.3, (14, 2)),
              np.array([-2.8, -2.4]), np.array([2.4, 1.6]), np.array([1.0, -2.6])),
             ("Gathered, so small steps", f.c + 0.55 * rng.standard_normal((14, 2)),
              f.c + np.array([-0.55, -0.35]), f.c + np.array([0.6, 0.55]), f.c + np.array([0.05, 0.15]))]
    FW, FH, P, G, E = 8.8, 5.05, 4.0, 0.6, 0.6     # inches, drawn at slide size
    fig = plt.figure(figsize=(FW, FH))
    axes = [fig.add_axes([(k * (P + G) + (FW - 2 * P - G) / 2) / FW, E / FH, P / FW, P / FH]) for k in range(2)]
    for ax, (title, pop, r1, r2, r3) in zip(axes, cases):
        landscape(ax, f, lim, n_levels=10, log=False)
        points(ax, pop, VERM_SOFT, s=75, z=6, alpha=0.8)
        d = r2 - r3; v = r1 + F * d
        _arrow(ax, r3, r2, DARK, lw=2.6, ms=18)
        ax.plot(*np.c_[r1, r1 + d], color=DARK, lw=1.8, ls=(0, (4, 3)), alpha=0.6, zorder=6)
        _arrow(ax, r1, v, VERM, lw=3.6, ms=22)
        points(ax, np.vstack([r1, r2, r3]), VERM, s=150, z=8)
        ax.plot(*v, "o", ms=14, mfc="white", mec=VERM, mew=3, zorder=9)
        big = title.startswith("Spread")
        for p_, t, dx, dy in [(r1, r"$x_{r1}$", 0.0, -0.75), (r2, r"$x_{r2}$", 0.45, 0.3), (r3, r"$x_{r3}$", 0.6, -0.55),
                              (v, r"$v$", -0.45, 0.2)]:
            if big:
                ax.text(p_[0] + dx, p_[1] + dy, t, fontsize=24, color=DARK, ha="center", path_effects=_halo(), zorder=10)
        if not big:
            ax.text(*(v + np.array([-1.1, 0.9])), r"$v$", fontsize=24, color=DARK, ha="left", path_effects=_halo(), zorder=10)
        ax.set_title(title, fontsize=22, color=DARK, pad=8)
    fig.text(0.5, 0.0, M(r"v = x_{r1} + F\,(x_{r2} - x_{r3})"), ha="center", va="bottom", fontsize=30, color=DARK)
    fig.savefig(OUT / "de_mutation.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def de_crossover():
    """Crossover with coordinate cells (left) and in two dimensions (right)."""
    from matplotlib.patches import Rectangle as Rc
    fig = plt.figure(figsize=(11.6, 5.05))
    ax = fig.add_axes([0.0, 0.14, 0.62, 0.86]); ax.axis("off")
    ax.set_xlim(-1.9, 6.3); ax.set_ylim(-0.4, 4.6)
    r = [0.31, 0.82, 0.12, 0.95, 0.44, 0.67]; CR = 0.6
    take = [x < CR for x in r]
    XI = "#3A3A3A"
    rows = [(3.7, r"$x_i$", [XI] * 6), (2.75, r"$v$", [VERM] * 6), (0.25, r"$u$", [VERM if t else XI for t in take])]
    for y, lab, cols in rows:
        ax.text(-0.25, y + 0.3, lab, fontsize=28, ha="right", va="center", color=DARK)
        for j, c in enumerate(cols):
            ax.add_patch(Rc((j * 0.95, y), 0.82, 0.6, color=c, lw=0))
    ax.text(-0.25, 1.55, r"$r_j$", fontsize=28, ha="right", va="center", color=DARK)
    for j, x in enumerate(r):
        ax.text(j * 0.95 + 0.41, 1.55, f"${x:.2f}$", fontsize=22, ha="center", va="center",
                color=VERM if take[j] else GRAY, fontweight="bold")
        if take[j]:
            ax.add_patch(FancyArrowPatch((j * 0.95 + 0.41, 1.25), (j * 0.95 + 0.41, 0.88), arrowstyle="-|>",
                                         mutation_scale=16, color=VERM, lw=2))
    ax.text(5.95, 1.55, r"$< CR = 0.6\ ?$", fontsize=22, ha="left", va="center", color=DARK)
    ax.set_xlim(-1.3, 8.6)
    # 2-D view
    bx = fig.add_axes([0.655, 0.17, 0.33, 0.33 * 11.6 / 5.05])
    f = _Trend(); landscape(bx, f, 4.0, n_levels=10, log=False)
    xi, v = np.array([-2.4, 1.8]), np.array([1.6, -1.4])
    bx.plot([xi[0], v[0], v[0], xi[0], xi[0]], [xi[1], xi[1], v[1], v[1], xi[1]], color="white", lw=2,
            ls=(0, (4, 3)), zorder=6)
    for c in (np.array([v[0], xi[1]]), np.array([xi[0], v[1]])):
        bx.plot(*c, "s", ms=13, color=VERM, mec="white", mew=1.8, zorder=9)
    bx.plot(*xi, "o", ms=15, color=XI, mec="white", mew=2, zorder=9)
    bx.plot(*v, "o", ms=14, mfc="white", mec=VERM, mew=3, zorder=9)
    for p_, t, dx, dy in [(xi, r"$x_i$", -0.1, 0.4), (v, r"$v$", 0.35, -0.5),
                          (np.array([v[0], xi[1]]), r"$u$", 0.35, 0.3), (np.array([xi[0], v[1]]), r"$u$", -0.35, -0.6)]:
        bx.text(p_[0] + dx, p_[1] + dy, t, fontsize=24, color=DARK, ha="center", path_effects=_halo(), zorder=10)
    bx.set_title("In two dimensions", fontsize=22, color=DARK, pad=8)
    fig.text(0.5, 0.0, M(r"u_j = v_j\ \ \mathrm{if}\ r_j < CR,\quad \mathrm{else}\ \ x_{i,j}"), ha="center",
             va="bottom", fontsize=30, color=DARK)
    fig.savefig(OUT / "de_crossover.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def de_selection():
    """Selection: the trial point replaces x_i only if it is at least as good."""
    f = _Trend(); lim = 4.0
    cases = [("Better, so replace", np.array([-2.3, 1.7]), np.array([-0.3, 0.2]), True),
             ("Worse, so keep", np.array([0.2, -1.6]), np.array([2.6, 2.6]), False)]
    FW, FH, P, G, E = 8.8, 5.05, 4.0, 0.6, 0.6     # inches, drawn at slide size
    fig = plt.figure(figsize=(FW, FH))
    axes = [fig.add_axes([(k * (P + G) + (FW - 2 * P - G) / 2) / FW, E / FH, P / FW, P / FH]) for k in range(2)]
    for ax, (title, xi, u, win) in zip(axes, cases):
        landscape(ax, f, lim, n_levels=10, log=False)
        fx, fu = f(xi), f(u)
        if win:
            _arrow(ax, xi, u, DARK, lw=2.8, ms=20)
            ax.plot(*xi, "o", ms=15, color=LIGHT, mec="white", mew=2, zorder=9)
            ax.plot(*u, "s", ms=15, color=VERM, mec="white", mew=2, zorder=9)
        else:
            ax.plot(*u, "s", ms=15, color="white", alpha=0.7, mec=VERM, mew=2, zorder=9)
            ax.plot(*u, "x", ms=22, color=DARK, mew=3, zorder=10)
            ax.plot(*xi, "o", ms=15, color="#3A3A3A", mec="white", mew=2, zorder=9)
        ax.text(xi[0], xi[1] + (0.45 if win else -0.85), M(f"f(x_i) = {fx:.1f}"), fontsize=22, color=DARK, ha="center",
                path_effects=_halo(), zorder=11)
        ax.text(u[0] + (-0.35 if win else 0.0), u[1] + (-0.15 if win else -0.85), M(f"f(u) = {fu:.1f}"), fontsize=22,
                color=VERM, ha="right" if win else "center", va="top" if win else "baseline",
                path_effects=_halo(), zorder=11)
        ax.set_title(title, fontsize=22, color=DARK, pad=8)
    fig.text(0.5, 0.0, M(r"x_i \leftarrow u\quad \mathrm{if}\ \ f(u) \leq f(x_i)"), ha="center", va="bottom", fontsize=30, color=DARK)
    fig.savefig(OUT / "de_selection.png", transparent=True, bbox_inches=None)
    plt.close(fig)


# ── CMA-ES and SHADE step by step ───────────────────────────────────────────
def _pair(titles):
    """Two square panels at slide size with room for a formula underneath."""
    FW, FH, P, G, E = 8.8, 5.05, 3.55, 0.7, 1.05
    fig = plt.figure(figsize=(FW, FH))
    axes = [fig.add_axes([(k * (P + G) + (FW - 2 * P - G) / 2) / FW, E / FH, P / FW, P / FH]) for k in range(2)]
    return fig, axes


def _finish(fig, axes, titles, name, eq, fs=30):
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=22, color=DARK, pad=8)
    fig.text(0.5, 0.0, f"${eq}$", ha="center", va="bottom", fontsize=fs, color=DARK)
    fig.savefig(OUT / f"{name}.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def _cland(ax, f, m):
    """The valley, framed on the distribution and the optimum."""
    landscape(ax, f, 2.7, center=tuple(m * 0.55), n_levels=16)


def _ellipse(ax, m, S, color, ls="-", lw=3.0, z=7):
    w, V = np.linalg.eigh(S)
    ax.add_patch(Ellipse(m, 4 * np.sqrt(w[1]), 4 * np.sqrt(w[0]), angle=np.degrees(np.arctan2(V[1, 1], V[0, 1])),
                         fill=False, ec=color, lw=lw, ls=ls, zorder=z))


def _cma_generation():
    """One generation on a tilted valley, shared by the sampling, mean and covariance figures."""
    f, R = rotated_valley(theta=35, cond=30)
    rng = np.random.default_rng(4)
    m = -2.0 * R[:, 0] + 0.3 * R[:, 1]; sig, lam, mu = 0.85, 12, 6
    Y = rng.standard_normal((lam, 2)); X = m + sig * Y
    order = np.argsort([f(x) for x in X])
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
    best, Yb = X[order[:mu]], Y[order[:mu]]
    m2 = w @ best
    C2 = 0.35 * np.eye(2) + 0.65 * (Yb.T * w) @ Yb       # illustrative large learning rate
    return f, m, sig, X, order, w, best, Yb, m2, C2


def cma_sample():
    f, m, sig, X, *_ = _cma_generation()
    fig, axes = _pair(None)
    for ax in axes:
        _cland(ax, f, m)
    ax = axes[0]
    _ellipse(ax, m, sig ** 2 * np.eye(2), BLUE)
    ax.plot(*m, "+", ms=22, mew=3.5, color=DARK, zorder=9)
    ax.text(m[0] - 0.25, m[1] + 0.25, r"$m$", fontsize=26, color=DARK, ha="right", path_effects=_halo(), zorder=10)
    _arrow(ax, m, m + np.array([2 * sig, 0]), BLUE, lw=2.6, ms=18)
    ax.text(m[0] + sig, m[1] - 0.45, r"$\sigma$", fontsize=26, color=BLUE, ha="center", path_effects=_halo(), zorder=10)
    ax = axes[1]
    _ellipse(ax, m, sig ** 2 * np.eye(2), BLUE_SOFT, lw=2.4)
    points(ax, X, BLUE, s=90, z=8)
    ax.plot(*m, "+", ms=22, mew=3.5, color=DARK, zorder=9)
    _finish(fig, axes, ["Mean, step size, covariance", r"$\lambda = 12$ new points"], "cma_sample",
            r"x_k = m + \sigma\, y_k,\quad y_k \sim \mathcal{N}(0,\ C)")


def cma_mean():
    f, m, sig, X, order, w, best, Yb, m2, C2 = _cma_generation()
    fig, axes = _pair(None)
    ax = axes[0]
    _cland(ax, f, m)
    rest = X[order[len(w):]]
    ax.scatter(*rest.T, s=60, color="white", alpha=0.6, lw=0, zorder=6)
    for k, (p_, wk) in enumerate(zip(best, w)):
        points(ax, p_, BLUE, s=60 + 900 * wk, z=8)
    ax.plot(*m, "+", ms=22, mew=3.5, color=DARK, zorder=9)
    _arrow(ax, m, m2, DARK, lw=3, ms=22)
    ax.plot(*m2, "o", ms=13, mfc="white", mec=DARK, mew=3, zorder=10)
    ax.text(m2[0] + 0.3, m2[1] - 0.75, r"New $m$", fontsize=22, color=DARK, path_effects=_halo(), zorder=11)
    ax = axes[1]
    ax.bar(range(1, len(w) + 1), w, color=BLUE, width=0.65)
    for k, wk in enumerate(w, 1):
        ax.text(k, wk + 0.01, M(f"{wk:.2f}"), ha="center", va="bottom", fontsize=20, color=DARK)
    ax.set_xticks(range(1, len(w) + 1)); ax.set_xticklabels([M(k) for k in range(1, len(w) + 1)], fontsize=20)
    ax.set_yticks([]); clean(ax); ax.spines["left"].set_visible(False)
    ax.set_ylim(0, max(w) * 1.25)
    _finish(fig, axes, [r"Best $\mu = 6$ points", r"Weight $w_i$ by rank $i$"], "cma_mean",
            r"m \leftarrow \sum_{i=1}^{\mu}\, w_i\, x_{i:\lambda}")


def cma_cov():
    f, m, sig, X, order, w, best, Yb, m2, C2 = _cma_generation()
    fig, axes = _pair(None)
    for ax in axes:
        _cland(ax, f, m)
    ax = axes[0]
    _ellipse(ax, m, sig ** 2 * np.eye(2), BLUE_SOFT, lw=2.4)
    for p_ in best:
        _arrow(ax, m, p_, BLUE, lw=2.4, ms=16)
    points(ax, best, BLUE, s=80, z=8)
    ax.plot(*m, "+", ms=22, mew=3.5, color=DARK, zorder=9)
    ax = axes[1]
    _ellipse(ax, m2, sig ** 2 * np.eye(2), BLUE_SOFT, ls="--", lw=2.4)
    _ellipse(ax, m2, sig ** 2 * C2, BLUE, lw=3.4)
    ax.plot(*m2, "+", ms=22, mew=3.5, color=DARK, zorder=9)
    _finish(fig, axes, [r"Steps $y_i$ to the best", r"New covariance $C$"], "cma_cov",
            r"C \leftarrow (1 - c_\mu)\, C + c_\mu \sum_{i=1}^{\mu}\, w_i\, y_{i:\lambda}\, y_{i:\lambda}^{\top}", fs=25)


def cma_sigma():
    """Step-size control: consistent steps make a long path (sigma grows), cancelling steps a short one."""
    from matplotlib.patches import FancyBboxPatch
    fig, axes = _pair(None)
    steps = [np.array([[0.75, 0.05], [0.45, 0.6], [0.75, 0.1], [0.4, 0.65]]),
             np.array([[1.25, 0.6], [-1.1, 0.45], [1.05, -1.0], [-1.0, 0.7]])]
    starts = [np.array([0.55, 0.95]), np.array([1.25, 1.55])]
    for ax, st, start0 in zip(axes, steps, starts):
        ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.02, 0.02), 3.96, 3.96, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc="#EEF2F6", ec="none"))
        p = start0.copy(); start = p.copy()
        for s_ in st:
            _arrow(ax, p, p + s_, BLUE, lw=3.0, ms=20); p = p + s_
        _arrow(ax, start, p, VERM, lw=4, ms=26, ls=(0, (5, 3)))
        ax.plot(*start, "o", ms=10, color=DARK, zorder=9)
    axes[0].text(2.0, 0.35, r"Long path, so increase $\sigma$", ha="center", fontsize=21, color=DARK)
    axes[1].text(2.0, 0.35, r"Short path, so decrease $\sigma$", ha="center", fontsize=21, color=DARK)
    _finish(fig, axes, ["Steps in the same direction", "Steps in opposite directions"], "cma_sigma",
            r"\sigma \leftarrow \sigma \exp\left(\frac{c_\sigma}{d_\sigma}\left(\frac{\|p_\sigma\|}{E\|\mathcal{N}(0,I)\|} - 1\right)\right)",
            fs=26)


def shade_draw():
    """SHADE: a memory of H past (M_F, M_CR) pairs; each point picks a slot and draws F and CR around it."""
    from matplotlib.patches import FancyBboxPatch
    FW, FH = 11.6, 5.05
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0.0, 0.17, 0.42, 0.78]); ax.axis("off")
    ax.set_xlim(-1.6, 5.6); ax.set_ylim(-0.6, 3.6)
    MF = [0.50, 0.62, 0.71, 0.55, 0.66]; MCR = [0.50, 0.84, 0.90, 0.71, 0.78]; r = 2
    ax.text(-0.15, 2.45, r"$M_F$", fontsize=26, ha="right", va="center", color=DARK)
    ax.text(-0.15, 1.35, r"$M_{CR}$", fontsize=26, ha="right", va="center", color=DARK)
    for k in range(5):
        hot = k == r
        for y, v in ((2.0, MF[k]), (0.9, MCR[k])):
            ax.add_patch(FancyBboxPatch((k * 1.1, y), 0.95, 0.9, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=VERM if hot else PANEL, ec="none" if hot else PANEL_EDGE, lw=1.2))
            ax.text(k * 1.1 + 0.475, y + 0.45, M(f"{v:.2f}"), ha="center", va="center", fontsize=20,
                    color="white" if hot else DARK)
        ax.text(k * 1.1 + 0.475, 3.15, M(k + 1), ha="center", va="center", fontsize=20, color=GRAY)
    ax.text(r * 1.1 + 0.475, 0.35, r"Choose slot $r$", ha="center", va="center", fontsize=20, color=VERM)
    xs = np.linspace(0, 1, 400)
    for row, (name, c, pdf, val, smp) in enumerate([
            ("F", MF[r], lambda x: 1 / (np.pi * 0.1 * (1 + ((x - MF[r]) / 0.1) ** 2)), "Cauchy distribution", [0.58, 0.69, 0.95]),
            ("CR", MCR[r], lambda x: np.exp(-0.5 * ((x - MCR[r]) / 0.1) ** 2) / (0.1 * np.sqrt(2 * np.pi)), "Normal distribution",
             [0.83, 0.92, 0.97])]):
        bx = fig.add_axes([0.52, 0.62 - row * 0.42, 0.44, 0.3])
        bx.fill_between(xs, pdf(xs), color=VERM_SOFT, lw=0)
        bx.plot(xs, pdf(xs), color=VERM, lw=2.4)
        bx.axvline(c, color=VERM, lw=2, ls=(0, (4, 3)))
        for v in smp:
            bx.plot(v, 0, "o", ms=11, color=DARK, mec="white", mew=1.5, zorder=5, clip_on=False)
        bx.set_xlim(0, 1); bx.set_ylim(0, None); bx.set_yticks([])
        bx.set_xticks([0, 0.5, 1]); bx.set_xticklabels([M(0), M(0.5), M(1)], fontsize=20)
        for sp in ("top", "right", "left"):
            bx.spines[sp].set_visible(False)
        bx.text(-0.04, 0.5, M(name), transform=bx.transAxes, ha="right", va="center", fontsize=26, color=DARK)
        bx.text(0.02, 1.0, val, transform=bx.transAxes, ha="left", va="top", fontsize=20, color=GRAY)
    fig.add_artist(FancyArrowPatch((0.425, 0.6), (0.49, 0.6), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=24, color=DARK, lw=2.6))
    fig.text(0.5, 0.0, r"$F \sim \mathrm{Cauchy}(M_{F,r},\ 0.1),\qquad CR \sim \mathcal{N}(M_{CR,r},\ 0.1)$",
             ha="center", va="bottom", fontsize=28, color=DARK)
    fig.savefig(OUT / "shade_draw.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def cma_flow():
    """CMA-ES intro: the distribution (m, sigma, C) drawn and labelled on the left, one generation's
    four steps in a 2 x 2 grid on the right, with the update feeding back into the distribution."""
    from matplotlib.patches import FancyArrowPatch as FAP, Circle as Circ
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=5, foreground="white")]
    f, m, sig, X, order, w, best, Yb, m2, C2 = _cma_generation()
    FW, FH = 4.4 + 1.35 + 2 * 1.75 + 0.55 + 0.2, 5.0
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    # the distribution, labelled
    L = 4.3; xl, yl = 0.1, 0.2
    a = fig.add_axes([xl / FW, yl / FH, L / FW, L / FH])
    c0 = tuple(m2 * 0.55)
    landscape(a, f, 2.7, center=c0, n_levels=16)
    S2 = sig ** 2 * C2
    wv, V = np.linalg.eigh(S2)
    _ellipse(a, m2, S2, BLUE, lw=3.4)
    a.add_patch(Circ(m2, 2 * sig * np.sqrt(np.mean(wv)) / sig * sig, fill=False, ec=BLUE_SOFT, lw=2.2, ls=(0, (5, 4)), zorder=6))
    a.plot(*m2, "+", ms=24, mew=3.5, color=DARK, zorder=9)
    major = V[:, 1] * 2 * np.sqrt(wv[1])
    if np.dot(major, -m2) < 0:                      # point the long axis toward the optimum
        major = -major
    a.annotate("", xy=m2 + major, xytext=m2, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.6), zorder=8)
    a.text(m2[0] + 0.15, m2[1] - 0.25, r"$m$  mean", fontsize=22, color=DARK, ha="left", va="top",
           path_effects=halo, zorder=10)
    r = 2 * np.sqrt(np.mean(wv))
    a.text(m2[0], m2[1] - r - 0.12, r"$\sigma$  overall size", fontsize=21, color="#4F8FBF", ha="center", va="top",
           path_effects=halo, zorder=10)
    tip = m2 + major
    a.text(tip[0] - 0.35, tip[1] + 0.35, r"$C$  shape and direction", fontsize=21, color=BLUE,
           ha="right", va="bottom", path_effects=halo, zorder=10)
    ax0.text(xl + L / 2, yl + L + 0.1, "The distribution", ha="center", va="bottom", fontsize=22, color=BLUE,
             fontweight="bold")
    # one generation, 2 x 2
    P, G, GV = 1.75, 0.55, 0.8
    gx = xl + L + 1.35; gy = [yl + P + GV, yl]
    pos = [(gx, gy[0]), (gx + P + G, gy[0]), (gx + P + G, gy[1]), (gx, gy[1])]
    titles = [r"1  Sample $\lambda$", "2  Evaluate", r"3  Keep best $\mu$", "4  Update"]
    for k, (x, y) in enumerate(pos):
        b = fig.add_axes([x / FW, y / FH, P / FW, P / FH])
        _cland(b, f, m)
        if k == 0:
            _ellipse(b, m, sig ** 2 * np.eye(2), BLUE, lw=2)
            points(b, X, BLUE, s=22, z=8)
        elif k == 1:
            rank = np.empty(len(X)); rank[order] = np.arange(len(X))
            b.scatter(*X.T, s=30, c=plt.get_cmap("Blues_r")(0.1 + 0.75 * rank / len(X)), edgecolors="white",
                      linewidths=1, zorder=8)
        elif k == 2:
            b.scatter(*X[order[len(w):]].T, s=18, color="white", alpha=0.6, lw=0, zorder=6)
            points(b, best, BLUE, s=30, z=8)
        else:
            _ellipse(b, m, sig ** 2 * np.eye(2), BLUE_SOFT, ls="--", lw=1.6)
            _ellipse(b, m2, S2, BLUE, lw=2.2)
        b.set_title(titles[k], fontsize=18, color=DARK, pad=4)
    AR = dict(arrowstyle="-|>", mutation_scale=18, color=DARK, lw=2.2)
    cy0, cy1 = gy[0] + P / 2, gy[1] + P / 2
    ax0.add_patch(FAP((gx + P + 0.06, cy0), (gx + P + G - 0.06, cy0), **AR))
    ax0.add_patch(FAP((gx + P + G + P / 2, gy[0] - 0.06), (gx + P + G + P / 2, gy[1] + P + 0.38), **AR))
    ax0.add_patch(FAP((gx + P + G - 0.06, cy1), (gx + P + 0.06, cy1), **AR))
    # update feeds the distribution; the distribution feeds sampling
    ax0.add_patch(FAP((gx - 0.08, cy1), (xl + L + 0.08, cy1), **AR))
    ax0.add_patch(FAP((xl + L + 0.08, cy0), (gx - 0.08, cy0), **AR))
    ax0.text((xl + L + gx) / 2, cy1 - 0.12, "Every\ngeneration", ha="center", va="top", fontsize=17, color=GRAY,
             linespacing=1.1)
    fig.savefig(OUT / "cma_flow.png", transparent=True, bbox_inches=None)
    plt.close(fig)

def _one_split_generation(ops, shares, seed=5, n=16):
    """One real generation where each point is handed to an operator by the shares.
    ops: list of names in {"rand", "best", "gauss"}. Returns parents, op index, trials, kept, gain per op."""
    f = _Trend(); lim = 4.0
    rng = np.random.default_rng(seed)
    P = rng.uniform(-3.4, 3.4, (n, 2)); fit = np.array([f(p) for p in P])
    order = np.argsort(fit); half = P[order[: n // 2]]; best = P[order[0]]
    m, C = half.mean(0), np.cov(half.T) + 1e-9 * np.eye(2)
    L = np.linalg.cholesky(1.5 * C)
    who = rng.choice(len(ops), size=n, p=shares)
    U = np.zeros_like(P)
    for i in range(n):
        a, b, c = rng.choice([j for j in range(n) if j != i], 3, replace=False)
        kind = ops[who[i]]
        if kind == "rand":
            U[i] = P[a] + 0.5 * (P[b] - P[c])
        elif kind == "best":
            U[i] = P[i] + 0.5 * (best - P[i]) + 0.5 * (P[a] - P[b])
        else:
            U[i] = m + L @ rng.standard_normal(2)
    U = np.clip(U, -lim + 0.3, lim - 0.3)
    fu = np.array([f(u) for u in U])
    win = fu <= fit
    gain = np.array([np.sum(np.maximum(0, fit - fu)[who == k]) for k in range(len(ops))])
    return f, P, who, U, win, gain


def split_flow(name, ops, labels, colors, shares, state, credit, credit_sym, seed=5):
    """The combining loop drawn like the CMA-ES flow: shares as the state on top, one generation below."""
    from matplotlib.patches import FancyBboxPatch
    f, P, who, U, win, gain = _one_split_generation(ops, shares, seed)
    new_sh = np.clip(gain / gain.sum(), 0.1, 0.9); new_sh /= new_sh.sum()
    P_, G, y0 = 2.35, 0.62, 0.55                 # captions below the panels, so the state box sits closer
    bx0, bw, bh = 2.6, 6.8, 1.1; by = y0 + P_ + 0.62
    FW, FH = 12.0, by + bh + 0.05
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis("off")
    ax.add_patch(FancyBboxPatch((bx0, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.15", fc=PANEL,
                                ec=PANEL_EDGE, lw=1.2, zorder=1))
    ax.text(bx0 + 0.25, by + bh / 2, state, ha="left", va="center", fontsize=22, color=DARK, fontweight="bold")
    x = bx0 + 2.55; W = 3.9
    for k, (sh, c, lab) in enumerate(zip(shares, colors, labels)):
        ax.add_patch(plt.Rectangle((x, by + 0.3), W * sh, 0.5, color=c, lw=0, zorder=3))
        if sh > 0.18:
            ax.text(x + W * sh / 2, by + 0.55, lab, ha="center", va="center", fontsize=18, color="white",
                    fontweight="bold", zorder=4)
        x += W * sh
    x0 = (FW - 4 * P_ - 3 * G) / 2
    titles = ["Operator assignment", "New points", "Replacement", f"Reward {credit_sym}"]
    xs = []
    for k in range(4):
        px = x0 + k * (P_ + G); xs.append(px)
        nb = 0.4 if k == 3 else 0.0                  # the bars leave room for their names inside the panel height
        a = fig.add_axes([px / FW, (y0 + nb) / FH, P_ / FW, (P_ - nb) / FH])
        if k < 3:
            landscape(a, f, 4.0, n_levels=10, log=False)
        cols = np.array(colors)[who]
        if k == 0:
            a.scatter(*P.T, s=70, c=cols, edgecolors="white", linewidths=1.3, zorder=8)
        elif k == 1:
            a.scatter(*P.T, s=30, color="#8E99A4", alpha=0.75, lw=0, zorder=6)   # parents, in the grey of left-out points
            a.scatter(*U.T, s=70, facecolors="white", edgecolors=cols, linewidths=2.4, zorder=8)
        elif k == 2:
            K = np.where(win[:, None], U, P)
            a.scatter(*K.T, s=70, c=cols, edgecolors="white", linewidths=1.3, zorder=8)
            a.scatter(*U[win].T, s=18, color="white", lw=0, zorder=9)
        else:
            a.bar(range(len(ops)), gain / gain.max(), color=colors, width=0.62)
            a.set_ylim(0, 1.15); a.set_xlim(-0.6, len(ops) - 0.4)
            a.set_xticks(range(len(ops))); a.set_xticklabels(labels, fontsize=18)   # the deck minimum
            a.set_yticks([]); clean(a); a.spines["left"].set_visible(False)
            a.tick_params(length=0)                  # names only, no tick marks above them
            a.set_facecolor("none")
        ax.text(px + P_ / 2, y0 - CAP_GAP, titles[k], ha="center", va="top", fontsize=20, color=DARK)   # caption below
        _badge(ax, px, y0 + P_, k + 1, HYB)          # the step's number at the top-left corner, as on the rings
        if k < 3:
            ax.add_patch(FancyArrowPatch((px + P_ + 0.06, y0 + P_ / 2), (px + P_ + G - 0.06, y0 + P_ / 2),
                                         arrowstyle="-|>", mutation_scale=22, color=DARK, lw=2.6))
    kw = dict(arrowstyle="-|>", mutation_scale=22, color=DARK, lw=2.6)
    xa, xb = xs[0] + P_ / 2, xs[3] + P_ / 2
    ax.plot([bx0, xa, xa], [by + bh / 2] * 2 + [y0 + P_ + 0.3], color=DARK, lw=2.6)
    ax.add_patch(FancyArrowPatch((xa, y0 + P_ + 0.3), (xa, y0 + P_ + 0.08), **kw))
    ax.plot([xb, xb], [y0 + P_ + 0.08, by + bh / 2], color=DARK, lw=2.6)
    ax.add_patch(FancyArrowPatch((xb, by + bh / 2), (bx0 + bw + 0.04, by + bh / 2), **kw))
    if credit:
        ax.text(xb - 0.15, (by + y0 + P_) / 2 + 0.05, credit.replace("\n", " "), ha="right", va="center", fontsize=19,
                color=GRAY)
    fig.savefig(OUT / f"{name}.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def combine_flows():
    split_flow("loop_flow", ["rand", "best", "gauss"], ["DE 1", "DE 2", "ES"], [VERM_SOFT, VERM, BLUE],
               [0.3, 0.4, 0.3], "Probabilities " + r"$p_k$", "", r"$q_k$", seed=5)   # the arrow back says it
    split_flow("spacma_flow", ["best", "gauss"], ["L-SHADE", "CMA-ES"], [VERM, BLUE], [0.5, 0.5],
               r"$\mathrm{FCP}$", "Update\nFCP", r"$\Delta_1, \Delta_2$", seed=8)


def lpsr_strip():
    """L-SHADE's population on many local minima at three moments, and the linear size schedule."""
    from matplotlib.patches import ConnectionPatch
    rng = np.random.default_rng(4)
    f = Rastrigin()
    lo, hi, n0, nmin, budget = -5.0, 5.0, 80, 4, 800
    P = rng.uniform(lo, hi, (n0, 2)); fit = np.array([f(x) for x in P]); nfe = n0
    frames = [(P.copy(), nfe)]
    while nfe < budget:
        n = len(P); order = np.argsort(fit); pbest = P[order[:max(2, n // 10)]]
        new = P.copy(); newf = fit.copy()
        for i in range(n):
            r1, r2 = rng.choice([j for j in range(n) if j != i], 2, replace=False)
            v = P[i] + 0.5 * (pbest[rng.integers(len(pbest))] - P[i]) + 0.5 * (P[r1] - P[r2])
            mask = rng.random(2) < 0.9; mask[rng.integers(2)] = True
            u = np.clip(np.where(mask, v, P[i]), lo, hi); fu = f(u); nfe += 1
            if fu <= fit[i]:
                new[i], newf[i] = u, fu
        P, fit = new, newf
        target = round(n0 + (nmin - n0) * nfe / budget)
        if target < len(P):
            keep = np.argsort(fit)[:max(target, nmin)]; P, fit = P[keep], fit[keep]
        frames.append((P.copy(), nfe))
    nfes = np.array([n for _, n in frames])
    picks = [frames[int(np.searchsorted(nfes, t))] for t in (0, 0.45 * budget, 0.9 * budget)]
    FW, FH = 11.0, 4.86
    fig = plt.figure(figsize=(FW, FH))
    P_, G = 2.55, 0.8
    x0 = (FW - 3 * P_ - 2 * G) / 2 + 0.25; y0 = 2.27
    chart = fig.add_axes([x0 / FW, 0.55 / FH, (3 * P_ + 2 * G) / FW, 1.0 / FH])
    steps_x = [0] + [n_ for _, n_ in frames]           # the size the run actually had, so the snapshots sit on it
    steps_y = [n0] + [len(X) for X, _ in frames]
    chart.plot(steps_x, steps_y, color=VERM, lw=3, drawstyle="steps-post")
    chart.set_xlim(-budget * 0.02, budget * 1.02); chart.set_ylim(0, n0 * 1.1)
    chart.set_yticks([nmin, n0]); chart.set_yticklabels([M(f"{nmin}"), M(f"{n0}")], fontsize=20)
    chart.set_xticks([0, budget]); chart.set_xticklabels([M(0), "Budget"], fontsize=18)
    chart.get_xticklabels()[1].set_horizontalalignment("right")
    chart.set_xlabel("Evaluations", fontsize=18, color="#4A4A4A", labelpad=-14)
    chart.set_ylabel("Population size", fontsize=18, color="#4A4A4A", labelpad=6)
    clean(chart)
    for k, (X, n_) in enumerate(picks):
        px = x0 + k * (P_ + G)
        a = fig.add_axes([px / FW, y0 / FH, P_ / FW, P_ / FH])
        landscape(a, f, 5.3, n_levels=7, log=False)          # a little wider than the bounds: no point on the edge
        points(a, X, VERM, s=40 if len(X) > 20 else 90, z=9)
        fig.text((px + P_ / 2) / FW, (y0 - CAP_GAP) / FH, M(f"N = {len(X)}"), ha="center", va="top", fontsize=22,
                 color=DARK)                     # each snapshot's caption below it
        nn = len(X)
        if np.ptp(X, axis=0).max() < 0.3:          # the points sit on top of each other, so say how many
            c_ = X.mean(0)
            a.annotate(f"All {nn} points", xy=(c_[0] + 0.35, c_[1] + 0.35), xytext=(c_[0] + 1.3, c_[1] + 1.9),
                       fontsize=19, color=DARK, ha="center", va="bottom", path_effects=_halo(), zorder=12,
                       arrowprops=dict(arrowstyle="-", color=DARK, lw=1.5, shrinkA=2, shrinkB=0))
        chart.plot(n_, nn, "o", ms=12, color=VERM, mec="white", mew=2, zorder=5)
        fig.add_artist(ConnectionPatch(xyA=(n_, nn), coordsA=chart.transData, xyB=((px + P_ / 2) / FW, (y0 - 0.44) / FH),
                                       coordsB=fig.transFigure, color=GRAY, lw=1.5, ls=(0, (4, 3)),
                                       shrinkA=7, shrinkB=0))      # from the panel's bottom centre to the dot
    fig.savefig(OUT / "lpsr_strip.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def icon_fair():
    """Three methods, the same tuning budget bracket over each."""
    fig, ax = _icon_ax()
    for k, (h, c) in enumerate([(0.75, VERM), (0.6, BLUE), (0.85, GRAY)]):
        ax.add_patch(plt.Rectangle((0.3 + k * 0.5, 0.12), 0.34, h, color=c, lw=0))
        ax.plot([0.3 + k * 0.5, 0.3 + k * 0.5, 0.64 + k * 0.5, 0.64 + k * 0.5], [1.0, 1.08, 1.08, 1.0],
                color=DARK, lw=2)
    ax.plot([0.15, 1.79], [0.12, 0.12], color=DARK, lw=1.6)     # a baseline, as on the other two icons
    _save_icon(fig, "icon_fair")


def best_depends():
    """Slide 7: on two BBOB functions (10-D, COCO archive) the faster algorithm swaps. Evaluations to
    get within 1e-8 of the optimum, log scale, with a small landscape of each type."""
    d = json.loads(DATA.read_text())
    ip, ls = d["2010/IPOP-CMA-ES_ros_noiseless"], d["2015/RL-SHADE-10e5_Tanabe"]
    rows = [("Many local minima", 3, Rastrigin(), 2.2, False),
            ("Elongated valley", 10, rotated_valley(theta=35, cond=40)[0], 3.0, True)]
    FW, FH = 7.8, 4.6
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    S = 1.4; lo, hi = 2.0, 8.4
    xl, x0, x1 = 1.75, 3.55, FW - 0.1

    def X(v):
        return x0 + (np.log10(v) - lo) / (hi - lo) * (x1 - x0)
    for r, (name, fn, f, lim, log) in enumerate(rows):
        ytop = FH - 0.15 - r * 2.2
        a = fig.add_axes([0.1 / FW, (ytop - 0.45 - S) / FH, S / FW, S / FH])
        landscape(a, f, lim, n_levels=9 if not log else 14, log=log, star=False)
        ax0.text(0.1, ytop, name, ha="left", va="top", fontsize=20, color=DARK, fontweight="bold")
        # not named yet on this slide: A is IPOP-CMA-ES, B is L-SHADE (named later in the talk)
        vals = [("Algorithm A", ip[str(fn)]["ert"], DARK), ("Algorithm B", ls[str(fn)]["ert"], DARK)]
        win = int(np.argmin([v for _, v, _ in vals]))
        ratio = max(v for _, v, _ in vals) / min(v for _, v, _ in vals)
        for k, (alg, v, c) in enumerate(vals):
            y = ytop - 0.85 - k * 0.6
            ax0.text(xl, y, alg, ha="left", va="center", fontsize=18, color=DARK, fontweight="bold")
            ax0.add_patch(plt.Rectangle((x0, y - 0.2), X(v) - x0, 0.4, color="#3D3D3D" if k == win else "#CDD2D7", lw=0))
            e = int(np.floor(np.log10(v))); m_ = v / 10 ** e
            t = M(rf"{m_:.1f}\times 10^{{{e}}}")
            ax0.text(X(v) + 0.08, y, t, ha="left", va="center", fontsize=19, color=DARK)
            if k == win:
                ax0.text(X(v) + 1.45, y, M(f"{ratio:.0f}") + r"$\times$ faster", ha="left", va="center",
                         fontsize=19, color=c, fontweight="bold")
    ax0.text(x0, 0.05, "Evaluations to reach the optimum, log scale", ha="left", va="bottom", fontsize=17,
             color=GRAY)
    fig.savefig(OUT / "best_depends.png", transparent=True, bbox_inches=None)
    plt.close(fig)



def shares_neutral():
    """Slide 7: shares of three unnamed algorithms over a run, in neutral greys (methods not yet introduced)."""
    fig, ax = _icon_ax()
    t = np.linspace(0.05, 1.95, 60)
    rng = np.random.default_rng(1)
    a = 0.3 + 0.08 * np.sin(5 * t) + 0.03 * rng.standard_normal(60)
    b = 0.45 + 0.06 * np.cos(4 * t)
    ax.stackplot(t, 1.15 * a, 1.15 * b, 1.15 * (1 - a - b), colors=["#CDD2D7", "#8A949E", "#3D4650"],
                 baseline="zero", edgecolor="white", linewidth=0.6)
    _save_icon(fig, "shares_neutral")


def needs_two():
    """Slide 7: the two landscapes of slide 4 each need a different way of searching."""
    rng = np.random.default_rng(3)
    val, R = rotated_valley(theta=35, cond=40)
    FW, FH, P, G, E = 6.2, 3.95, 2.75, 0.7, 0.55
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    x0 = (FW - 2 * P - G) / 2
    a = fig.add_axes([x0 / FW, E / FH, P / FW, P / FH])
    landscape(a, Rastrigin(), 3.2, n_levels=8, log=False)
    points(a, rng.uniform(-2.9, 2.9, (14, 2)), VERM_SOFT if False else "#3D4650", s=45, z=8)
    a.set_title("Many local minima", fontsize=20, color=DARK, pad=6)
    b = fig.add_axes([(x0 + P + G) / FW, E / FH, P / FW, P / FH])
    landscape(b, val, 3.0)
    m = -1.6 * R[:, 0]
    C = R @ np.diag([1.0, 0.04]) @ R.T
    _ellipse(b, m, 0.45 * C, "#3D4650", lw=2.6)
    points(b, m + rng.standard_normal((10, 2)) @ np.linalg.cholesky(0.1 * C).T, "#3D4650", s=40, z=8)
    _arrow(b, m, m + 0.9 * R[:, 0], "#3D4650", lw=2.6, ms=18)
    b.set_title("Elongated valley", fontsize=20, color=DARK, pad=6, linespacing=1.1)
    for k, t in enumerate(["Spread points widely", "Step along the diagonal"]):
        ax0.text(x0 + k * (P + G) + P / 2, E - 0.12, t, ha="center", va="top", fontsize=19, color=DARK,
                 fontweight="bold")
    fig.savefig(OUT / "needs_two.png", transparent=True, bbox_inches=None)
    plt.close(fig)


# Goal, Problem and Approach as (left, right) in figure inches; build_deck.s_purpose centres each header over its
# group, so the spans leave room for the header's sub-line on both sides
GROUPS = ((0.575, 2.625), (3.59, 8.04), (8.63, 11.8))
BLOCKS = ((0.0, 3.2), (3.39, 8.24), (8.43, 12.0))   # the tinted block behind each group, 0.19 apart


def p7_body():
    """Slide 7 body: the goal (a search that finds the optimum on many functions) and the problem (each search fits
    only some landscapes). The approach, three directions of research, is native text on the slide."""
    from matplotlib.patches import FancyArrowPatch as FAP
    rng = np.random.default_rng(3)
    val, R = rotated_valley(theta=35, cond=40)
    INKC, MID = "#2F3A45", "#7F8E9C"
    P, y0 = 2.05, 1.1                              # panels, with captions and keys below them
    FW, FH = 12.0, y0 + P + 0.03                   # no empty band above the panels: the headers sit right on top
    # the groups sit in tinted blocks drawn on the slide, so they need no arrows between them
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    cap = dict(ha="center", va="top", fontsize=19, color=DARK, linespacing=1.0)
    # goal: one population converging to the optimum, whatever the landscape
    xg = GROUPS[0][0]
    g = fig.add_axes([xg / FW, y0 / FH, P / FW, P / FH])
    f = _Trend()
    landscape(g, f, 4.0, n_levels=9, log=False)
    start = rng.uniform(-3.3, 3.3, (12, 2))
    end = f.c + 0.35 * rng.standard_normal((12, 2))
    for a_, b_ in zip(start, end):
        g.plot(*np.c_[a_, b_], color="white", lw=0.9, alpha=0.55, zorder=5)
    g.scatter(*start.T, s=26, facecolors="white", edgecolors=INKC, linewidths=1.2, zorder=6)
    points(g, end, INKC, s=38, z=8)
    ax0.text(xg + P / 2, y0 - CAP_GAP, "Rules for new points\nand the population", **cap)
    # problem: two landscapes, each needing a different search
    xs = [GROUPS[1][0], GROUPS[1][0] + P + 0.35]
    a = fig.add_axes([xs[0] / FW, y0 / FH, P / FW, P / FH])
    landscape(a, Rastrigin(), 3.2, n_levels=8, log=False)
    points(a, rng.uniform(-2.9, 2.9, (14, 2)), INKC, s=40, z=8)
    b = fig.add_axes([xs[1] / FW, y0 / FH, P / FW, P / FH])
    landscape(b, val, 3.0)
    m = -1.6 * R[:, 0]; C = R @ np.diag([1.0, 0.04]) @ R.T
    _ellipse(b, m, 0.45 * C, MID, lw=2.6)
    points(b, m + rng.standard_normal((10, 2)) @ np.linalg.cholesky(0.2 * C).T, MID, s=60, z=8)
    _arrow(b, m, m + 0.9 * R[:, 0], MID, lw=2.6, ms=18)
    # under each landscape: its name, then the search that suits it in that search's colour (as drawn above)
    for k, (title, need, c) in enumerate([("Many local minima", "Wide spread", INKC),
                                          ("Elongated valley", "Diagonal steps", MID)]):
        ax0.text(xs[k] + P / 2, y0 - CAP_GAP, title, ha="center", va="top", fontsize=19, color=DARK)
        ax0.text(xs[k] + P / 2, y0 - CAP_GAP - 0.34, need, ha="center", va="top", fontsize=18, color=c,
                 fontweight="bold")
    # approach: the three directions of the field are written on the slide (build_deck.s_purpose)
    fig.savefig(OUT / "p7_body.png", transparent=True, bbox_inches=None)
    plt.close(fig)


# ── CMA-ES pages on one template (slides 9-13) ──────────────────────────────
def cma_page(stage):
    """Left: the distribution on the valley, showing what this stage is about. Right: the generation
    loop (2 x 2) with the active step outlined and the rest faded, and this stage's formula below it.
    stage in {"intro", "sample", "mean", "cov", "sigma"}."""
    from matplotlib.patches import FancyArrowPatch as FAP, Circle as Circ, FancyBboxPatch
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=5, foreground="white")]
    f, m, sig, X, order, w, best, Yb, m2, C2 = _cma_generation()
    S2 = sig ** 2 * C2
    from matplotlib.patches import FancyBboxPatch as FBP
    L = 4.0
    lw_, gap = 4.55, 0.7
    xl = lw_ + gap; yl = 0.75
    FW, FH = xl + L + 0.1, 5.0
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    # ---- left: the distribution
    a = fig.add_axes([xl / FW, yl / FH, L / FW, L / FH])
    _cland(a, f, m)
    lab = dict(fontsize=21, path_effects=halo, zorder=11)
    if stage == "intro":
        wv, V = np.linalg.eigh(S2)
        r = 2 * np.sqrt(np.mean(wv))
        _ellipse(a, m2, S2, BLUE, lw=3.2)
        a.add_patch(Circ(m2, r, fill=False, ec=BLUE_SOFT, lw=2.2, ls=(0, (5, 4)), zorder=6))
        a.plot(*m2, "+", ms=24, mew=3.5, color=DARK, zorder=9)
        major = V[:, 1] * 2 * np.sqrt(wv[1]); major = major if np.dot(major, -m2) > 0 else -major
        a.annotate("", xy=m2 + major, xytext=m2, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.6), zorder=8)
        a.text(m2[0] + 0.15, m2[1] - 0.25, r"$m$  mean", color=DARK, ha="left", va="top", **lab)
        a.text(m2[0], m2[1] - r - 0.12, r"$\sigma$  overall size", color="#4F8FBF", ha="center", va="top", **lab)
        tip = m2 + major
        a.text(tip[0] - 0.35, tip[1] + 0.35, r"$C$  shape and direction", color=BLUE, ha="right", va="bottom", **lab)
        title, act, eq = "The distribution", None, None
    elif stage == "sample":
        a.add_patch(Circ(m, 2 * sig, fill=False, ec=BLUE, lw=3, zorder=6))
        points(a, X, BLUE, s=70, z=8)
        a.plot(*m, "+", ms=24, mew=3.5, color=DARK, zorder=9)
        a.text(m[0] - 0.2, m[1] + 0.25, r"$m$", color=DARK, ha="right", **lab)
        a.annotate("", xy=m + np.array([2 * sig, 0]), xytext=m, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.4))
        a.text(m[0] + sig, m[1] - 0.45, r"$\sigma$", color=BLUE, ha="center", **lab)
        title, act = r"$\lambda = 12$ new points", 0
        eq = r"x_k = m + \sigma\, y_k,\quad y_k \sim \mathcal{N}(0,\ C)"
    elif stage == "mean":
        a.scatter(*X[order[len(w):]].T, s=50, color="white", alpha=0.6, lw=0, zorder=6)
        for p_, wk in zip(best, w):
            points(a, p_, BLUE, s=50 + 800 * wk, z=8)
        a.plot(*m, "+", ms=24, mew=3.5, color=DARK, zorder=9)
        _arrow(a, m, m2, DARK, lw=3, ms=22)
        a.plot(*m2, "o", ms=13, mfc="white", mec=DARK, mew=3, zorder=10)
        a.text(m2[0] + 0.25, m2[1] - 0.5, r"New $m$", color=DARK, ha="left", **lab)
        a.text(m[0] - 0.6, m[1] + 1.35, "Bigger = more weight", color=BLUE, ha="center", fontsize=19,
               path_effects=halo, zorder=11)
        title, act = r"Weighted mean of the best $\mu$", 3
        eq = r"m \leftarrow \sum_{i=1}^{\mu}\, w_i\, x_{i:\lambda}"
    elif stage == "cov":
        a.add_patch(Circ(m, 2 * sig, fill=False, ec=BLUE_SOFT, lw=2.2, ls=(0, (5, 4)), zorder=6))
        for p_ in best:
            _arrow(a, m, p_, BLUE, lw=2.2, ms=15)
        points(a, best, BLUE, s=60, z=8)
        _ellipse(a, m, S2, BLUE, lw=3.4)
        a.plot(*m, "+", ms=24, mew=3.5, color=DARK, zorder=9)
        a.text(m[0] - 0.3, m[1] + 0.95, r"Steps $y_i$", color=BLUE, ha="right", **lab)
        a.text(m[0] + 0.2, m[1] - 1.25, r"New $C$", color=BLUE, ha="left", **lab)
        title, act = "Stretch toward good steps", 3
        eq = r"C \leftarrow (1 - c_\mu)\, C + c_\mu \sum_{i=1}^{\mu}\, w_i\, y_{i:\lambda}\, y_{i:\lambda}^{\top}"
    else:  # sigma
        d = -m / np.linalg.norm(m) * 0.5
        ms_ = [m + k * d for k in range(4)]
        for k, mm in enumerate(ms_):
            a.add_patch(Circ(mm, 2 * sig * (0.38 + 0.14 * k), fill=False, ec=BLUE if k == 3 else BLUE_SOFT,
                             lw=3 if k == 3 else 1.8, ls="-" if k == 3 else (0, (5, 4)), zorder=6))
        for p0, p1 in zip(ms_[:-1], ms_[1:]):
            _arrow(a, p0, p1, VERM, lw=3, ms=20)
        for mm in ms_:
            a.plot(*mm, "+", ms=16, mew=3, color=DARK, zorder=9)
        a.text(ms_[0][0], ms_[0][1] - 1.15, "Steps keep the\nsame direction", color=VERM, ha="center", va="top",
               fontsize=19, path_effects=halo, zorder=11, linespacing=1.1)
        a.text(ms_[3][0] + 0.3, ms_[3][1] + 1.05, r"so $\sigma$ grows", color=BLUE, ha="center", **lab)
        title, act = r"Step size $\sigma$", 3
        eq = r"\sigma \leftarrow \sigma\, \exp\!\left(\frac{c_\sigma}{d_\sigma}\left(\frac{\|p_\sigma\|}{E\|\mathcal{N}(0,I)\|} - 1\right)\right)"
    ax0.text(xl + L / 2, yl + L + 0.1, title, ha="center", va="bottom", fontsize=22, color=BLUE, fontweight="bold")
    # ---- left: the generation as a list of steps, the same on every page
    steps = [r"Sample $\lambda$ points", r"Keep the best $\mu$", r"Update the mean $m$",
             r"Update the covariance $C$", r"Update the step size $\sigma$"]
    active = {"intro": [], "sample": [0], "mean": [1, 2], "cov": [3], "sigma": [4]}[stage]
    rh, rg = 0.62, 0.14
    ytop = yl + L - 0.05
    rows_y = [ytop - (k + 1) * rh - k * rg for k in range(5)]
    x0 = 0.55
    ax0.text(x0, ytop + 0.15, "One generation", ha="left", va="bottom", fontsize=20, color=DARK, fontweight="bold")
    if active:
        ya, yb_ = rows_y[active[-1]], rows_y[active[0]] + rh
        ax0.add_patch(FBP((x0 - 0.1, ya - 0.04), lw_ - x0 + 0.1, yb_ - ya + 0.08,
                          boxstyle="round,pad=0,rounding_size=0.1", fc="#E6F1F8", ec=BLUE, lw=2.2, zorder=1))
        # pointer from the active rows to the large view
        ym = (ya + yb_) / 2
        ax0.add_patch(plt.Polygon([[lw_, ym + 0.22], [lw_, ym - 0.22], [xl - 0.08, yl + L / 2]], color="#E6F1F8",
                                  ec=BLUE, lw=1.5, zorder=0))
    for k, (t, y) in enumerate(zip(steps, rows_y)):
        on = not active or k in active
        ax0.text(x0 + 0.1, y + rh / 2, f"{k + 1}", ha="left", va="center", fontsize=20,
                 color=BLUE if k in active else (DARK if on else "#A8A8A8"), fontweight="bold", zorder=3)
        ax0.text(x0 + 0.5, y + rh / 2, t, ha="left", va="center", fontsize=20,
                 color=BLUE if k in active else (DARK if on else "#A8A8A8"), zorder=3)
        if k < 4:
            ax0.add_patch(FAP((x0 + 0.22, y - 0.01), (x0 + 0.22, rows_y[k + 1] + rh + 0.01), arrowstyle="-|>",
                              mutation_scale=12, color="#B8B8B8", lw=1.4, zorder=2))
    # loop back from step 5 to step 1
    xr = 0.2
    ax0.plot([x0 - 0.05, xr, xr, x0 - 0.05], [rows_y[4] + rh / 2, rows_y[4] + rh / 2, rows_y[0] + rh / 2,
                                               rows_y[0] + rh / 2], color="#B8B8B8", lw=1.6, zorder=2)
    ax0.add_patch(FAP((xr, rows_y[0] + rh / 2), (x0 - 0.02, rows_y[0] + rh / 2), arrowstyle="-|>", mutation_scale=12,
                      color="#B8B8B8", lw=1.6, zorder=2))
    if eq:
        ax0.text(xl + L / 2, yl - 0.4, f"${eq}$", ha="center", va="center", fontsize=21, color=DARK)
    fig.savefig(OUT / f"cma_page_{stage}.png", transparent=True, bbox_inches=None)
    plt.close(fig)


from matplotlib.transforms import Bbox


def _carousel(sizes, focus, G, FW):
    """Left edges of a row of panels. With no focus the row is centred; otherwise the focused panel sits in
    the middle and the others keep their order on both sides, running off the edges when there is no room."""
    if focus is None:
        return (FW - sum(sizes) - G * (len(sizes) - 1)) / 2 + np.cumsum([0] + [sz + G for sz in sizes[:-1]])
    xf = FW / 2 - sizes[focus] / 2
    xs = []
    for k, sz in enumerate(sizes):
        if k < focus:
            xs.append(xf - sum(sizes[j] + G for j in range(k, focus)))
        elif k == focus:
            xs.append(xf)
        else:
            xs.append(xf + sum(sizes[j] + G for j in range(focus, k)))
    return np.array(xs)


def _loop_back(ax0, xs, sizes, tops, yl, FW, label):
    """One line from the last step back to the first, ending in a triangle, with the label just above the
    middle of its visible part. Parts outside the canvas are cut off with the panels."""
    xf, xl = xs[0] + sizes[0] / 2, xs[-1] + sizes[-1] / 2
    tip = tops[0] + 0.07
    ax0.plot([xl, xl, xf, xf], [tops[-1], yl, yl, tip], color=GRAY, lw=1.8, solid_joinstyle="miter",
             solid_capstyle="butt", zorder=3)
    ax0.plot(xf, tip, marker="v", ms=11, color=GRAY, mec="none", zorder=3)
    ax0.text((max(xf, 0.4) + min(xl, FW - 0.4)) / 2, yl + 0.05, label, ha="center", va="bottom", fontsize=18,
             color=GRAY, zorder=4)


def cma_strip(stage):
    """All five steps of one CMA-ES generation in a row. 'intro' draws them the same size; otherwise the
    step being explained is enlarged (with labels and its formula) and the others shrink and fade."""
    from matplotlib.patches import FancyArrowPatch as FAP, Circle as Circ
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=4, foreground="white")]
    f, m, sig, X, order, w, best, Yb, m2, C2 = _cma_generation()
    S2 = sig ** 2 * C2
    # four steps: selecting the best mu points is part of updating the mean, so it has no step of its own
    focus = {"intro": None, "sample": 0, "mean": 1, "cov": 2, "sigma": 3}[stage]
    names = [r"1 Sampling $\lambda$", r"2 Mean $m$ from best $\mu$", r"3 Covariance $C$", r"4 Step size $\sigma$"]
    STEP = [0, 2, 3, 4]                          # the drawing (and card) of each ring position
    eqs = [r"x_k = m + \sigma\, y_k,\ \ y_k \sim \mathcal{N}(0,\ C)", None,
           r"m \leftarrow \sum_{i=1}^{\mu}\, w_i\, x_{i:\lambda}",
           r"C \leftarrow (1 - c_\mu)\, C + c_\mu \sum_{i=1}^{\mu}\, w_i\, y_{i:\lambda}\, y_{i:\lambda}^{\top}",
           r"\sigma \leftarrow \sigma\, \exp\!\left(\frac{c_\sigma}{d_\sigma}\left(\frac{\|p_\sigma\|}{E\|\mathcal{N}(0,I)\|} - 1\right)\right)"]
    descs = ["Draw new points from the distribution", None, r"Move $m$ to a weighted mean of the best points",
             r"Stretch $C$ toward the successful steps", r"Grow $\sigma$ when steps keep one direction"]
    FW, G = 13.333, 0.42                         # the full slide width: panels may run off the edges
    if focus is None:
        FH, yc, sizes = 3.6, 1.6, [2.0] * 5
    else:
        FH, yc = 4.72, 2.12
        sizes = [2.8 if k == focus else 1.75 for k in range(5)]
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    xs = _carousel(sizes, focus, G, FW)
    tops = []
    for k, (x, sz) in enumerate(zip(xs, sizes)):
        y = yc - sz / 2
        a = fig.add_axes([x / FW, y / FH, sz / FW, sz / FH])
        _cland(a, f, m)
        big = k == focus
        lab = dict(fontsize=20, path_effects=halo, zorder=11)
        if k == 0:
            a.add_patch(Circ(m, 2 * sig, fill=False, ec=BLUE, lw=2.6 if big else 1.6, zorder=6))
            points(a, X, BLUE, s=60 if big else 14, z=8)
            if big:
                a.plot(*m, "+", ms=22, mew=3.5, color=DARK, zorder=9)
                a.annotate("", xy=m + np.array([2 * sig, 0]), xytext=m, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.4))
                cands = [np.array(d) for d in [(-0.45, 0.45), (-0.55, -0.1), (0.0, 0.6), (-0.4, -0.6), (0.0, -0.65)]]
                off = max(cands, key=lambda d: np.min(np.linalg.norm(X - (m + d), axis=1)))   # the clearest spot
                a.text(*(m + off), r"$m$", color=DARK, ha="center", va="center", **lab)
                a.text(m[0] + sig, m[1] - 0.45, r"$\sigma$", color=BLUE, ha="center", **lab)
        elif k == 1:
            a.scatter(*X[order[len(w):]].T, s=40 if big else 10, color="#8E99A4", alpha=0.75, lw=0, zorder=6)   # left out, still visible
            points(a, best, BLUE, s=60 if big else 16, z=8)
        elif k == 2:
            for p_, wk in zip(best, w):
                points(a, p_, BLUE, s=(50 + 800 * wk) if big else (10 + 120 * wk), z=8)
            _arrow(a, m, m2, DARK, lw=3 if big else 1.6, ms=20 if big else 10)
            a.plot(*m2, "o", ms=12 if big else 6, mfc="white", mec=DARK, mew=2.6 if big else 1.4, zorder=10)
            if big:
                a.plot(*m, "+", ms=22, mew=3.5, color=DARK, zorder=9)
                a.text(m2[0] + 0.25, m2[1] - 0.55, r"New $m$", color=DARK, ha="left", **lab)
                a.text(m[0] - 0.6, m[1] + 1.35, "Bigger = more weight", color=BLUE, ha="center", fontsize=18,
                       path_effects=halo, zorder=11)
        elif k == 3:
            a.add_patch(Circ(m, 2 * sig, fill=False, ec=BLUE_SOFT, lw=2 if big else 1.2, ls=(0, (5, 4)), zorder=6))
            for p_ in best:
                _arrow(a, m, p_, BLUE, lw=2 if big else 1, ms=13 if big else 6)
            _ellipse(a, m, S2, BLUE, lw=3.2 if big else 1.8)
            if big:
                a.text(m[0] - 0.3, m[1] + 0.95, r"Steps $y_i$", color=BLUE, ha="right", **lab)
                a.text(m[0] + 0.2, m[1] - 1.25, r"New $C$", color=BLUE, ha="left", **lab)
        else:
            d = -m / np.linalg.norm(m) * 0.5
            ms_ = [m + j * d for j in range(4)]
            for j, mm in enumerate(ms_):
                a.add_patch(Circ(mm, 2 * sig * (0.38 + 0.14 * j), fill=False, ec=BLUE if j == 3 else BLUE_SOFT,
                                 lw=(2.8 if big else 1.6) if j == 3 else (1.6 if big else 1),
                                 ls="-" if j == 3 else (0, (5, 4)), zorder=6))
            for p0, p1 in zip(ms_[:-1], ms_[1:]):
                _arrow(a, p0, p1, VERM, lw=2.8 if big else 1.4, ms=18 if big else 8)
            if big:
                a.text(ms_[0][0], ms_[0][1] - 1.15, "Steps keep the\nsame direction", color=VERM, ha="center",
                       va="top", fontsize=18, path_effects=halo, zorder=11, linespacing=1.1)
                a.text(ms_[3][0] + 0.3, ms_[3][1] + 1.05, r"so $\sigma$ grows", color=BLUE, ha="center", **lab)
        faded = focus is not None and not big
        if faded:
            a.add_patch(plt.Rectangle((0, 0), 1, 1, transform=a.transAxes, color="white", alpha=0.38, zorder=20))
        if big:                                  # the step's name, and one line on what it does
            ax0.text(x + sz / 2, y + sz + 0.08, descs[k], ha="center", va="bottom", fontsize=18, color="#5A5A5A")
            ax0.text(x + sz / 2, y + sz + 0.42, names[k], ha="center", va="bottom", fontsize=21, color=BLUE,
                     fontweight="bold")
            ax0.text(x + sz / 2, y - 0.1, f"${eqs[k]}$", ha="center", va="top", fontsize=20, color=DARK)
            ax0.add_patch(plt.Rectangle((x, y), sz, sz, fill=False, ec=BLUE, lw=3, zorder=5))
            tops.append(y + sz + 0.73)
        else:
            ax0.text(x + sz / 2, y + sz + 0.08, names[k], ha="center", va="bottom", fontsize=17,
                     color="#9A9A9A" if faded else DARK)
            tops.append(y + sz + 0.45)
        if k < 4:                                # a small triangle between panels instead of a short arrow
            ax0.plot(x + sz + G / 2, yc, marker=">", ms=13, color=DARK, mec="none", zorder=4)
    _loop_back(ax0, xs, sizes, tops, max(tops) + 0.15, FW, "Every generation")
    if focus is None:                            # what the distribution is made of
        ax0.text(FW / 2, yc - sizes[0] / 2 - 0.4,
                 r"$m$  mean          $\sigma$  step size          $C$  covariance", ha="center", va="center",
                 fontsize=21, color=DARK)
    fig.savefig(OUT / f"cma_strip_{stage}.png", transparent=True,
                bbox_inches=Bbox([[0, 0], [FW, FH]]))   # the canvas as drawn, panels off the edges cut
    plt.close(fig)



def de_strip(stage):
    """DE in the CMA-ES template: mutation, crossover and selection in a row. 'intro' draws them the same
    size with a key; otherwise the step being explained is enlarged (labels and formula), the others shrink."""
    from matplotlib.patches import FancyArrowPatch as FAP
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=4, foreground="white")]
    f = _Trend()
    rng = np.random.default_rng(4)
    pop = rng.uniform(-3.4, 3.4, (14, 2))
    xi = np.array([-2.2, 1.6]); r1, r2, r3 = np.array([-1.0, -2.6]), np.array([3.2, 0.4]), np.array([2.4, -0.4])
    v = r1 + 0.8 * (r2 - r3)
    corners = [np.array([v[0], xi[1]]), np.array([xi[0], v[1]])]
    u = min(corners, key=f)
    focus = {"intro": None, "mut": 0, "cx": 1, "sel": 2}[stage]
    names = ["1 Mutation", "2 Crossover", "3 Selection"]
    eqs = [r"v = x_{r1} + F\,(x_{r2} - x_{r3})", r"u_j = v_j\ \ \mathrm{if}\ r_j < CR,\ \ \mathrm{else}\ \ x_{i,j}",
           r"x_i \leftarrow u\ \ \mathrm{if}\ \ f(u) \leq f(x_i)"]
    descs = ["Add a scaled difference of two points", r"Take each coordinate from $v$ or $x_i$",
             r"Keep $u$ if it is at least as good"]
    FW, G = 13.333, 0.55                         # the full slide width: panels may run off the edges
    if focus is None:
        FH, yc, sizes = 4.75, 2.2, [3.2] * 3
    else:
        FH, yc = 4.76, 2.035
        sizes = [3.05 if k == focus else 2.3 for k in range(3)]
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    xs = _carousel(sizes, focus, G, FW)
    tops = []
    for k, (x, sz) in enumerate(zip(xs, sizes)):
        y = yc - sz / 2
        a = fig.add_axes([x / FW, y / FH, sz / FW, sz / FH])
        landscape(a, f, 4.0, n_levels=10, log=False)
        big = k == focus
        sc = 1.0 if big else (0.75 if focus is None else 0.5)
        lab = dict(fontsize=22 if big else 18, color=DARK, ha="center", path_effects=halo, zorder=11)
        show = big or focus is None
        if k == 0:
            points(a, pop, VERM_SOFT, s=50 * sc, z=6, alpha=0.8)
            _arrow(a, r3, r2, DARK, lw=2.4 * sc, ms=18 * sc)
            _arrow(a, r1, v, VERM, lw=3.2 * sc, ms=20 * sc)
            points(a, np.vstack([r1, r2, r3]), VERM, s=110 * sc, z=8)
            a.plot(*v, "o", ms=13 * sc, mfc="white", mec=VERM, mew=2.8 * sc, zorder=9)
            if show:
                for p_, t, dx, dy in [(r1, r"$x_{r1}$", 0.0, -0.75), (r2, r"$x_{r2}$", -0.2, 0.55),
                                      (r3, r"$x_{r3}$", 0.6, -0.55), (v, r"$v$", -0.45, 0.2)]:
                    a.text(p_[0] + dx, p_[1] + dy, t, **lab)
        elif k == 1:
            a.plot([xi[0], v[0], v[0], xi[0], xi[0]], [xi[1], xi[1], v[1], v[1], xi[1]], color="white",
                   lw=2 * sc + 0.5, ls=(0, (4, 3)), zorder=6)
            a.plot(*xi, "o", ms=14 * sc, color="#3A3A3A", mec="white", mew=2, zorder=9)
            a.plot(*v, "o", ms=13 * sc, mfc="white", mec=VERM, mew=2.8 * sc, zorder=9)
            a.plot(*u, "s", ms=14 * sc, color=VERM, mec="white", mew=2, zorder=9)
            if show:
                for p_, t, dx, dy in [(xi, r"$x_i$", -0.1, 0.4), (v, r"$v$", 0.45, -0.3), (u, r"$u$", 0.45, -0.35)]:
                    a.text(p_[0] + dx, p_[1] + dy, t, **lab)
        else:
            a.plot(*xi, "o", ms=14 * sc, color=LIGHT, mec="white", mew=2, zorder=9)
            a.plot(*u, "s", ms=14 * sc, color=VERM, mec="white", mew=2, zorder=9)
            _arrow(a, xi, u, DARK, lw=2.4 * sc, ms=18 * sc)
            if big:
                a.text(xi[0] + 0.1, xi[1] + 0.45, M(f"f(x_i) = {f(xi):.1f}"), **lab)
                a.text(u[0] + 2.0, u[1] - 0.15, M(f"f(u) = {f(u):.1f}"), **dict(lab, color=VERM))
            elif show:
                a.text(xi[0], xi[1] + 0.45, r"$x_i$", **lab); a.text(u[0] + 0.5, u[1] - 0.2, r"$u$", **lab)
        faded = focus is not None and not big
        if faded:
            a.add_patch(plt.Rectangle((0, 0), 1, 1, transform=a.transAxes, color="white", alpha=0.38, zorder=20))
        if big:                                  # the step's name, and one line on what it does
            ax0.text(x + sz / 2, y + sz + 0.08, descs[k], ha="center", va="bottom", fontsize=18, color="#5A5A5A")
            ax0.text(x + sz / 2, y + sz + 0.42, names[k], ha="center", va="bottom", fontsize=21, color=VERM,
                     fontweight="bold")
            ax0.add_patch(plt.Rectangle((x, y), sz, sz, fill=False, ec=VERM, lw=3, zorder=5))
            ax0.text(x + sz / 2, y - 0.1, f"${eqs[k]}$", ha="center", va="top", fontsize=21, color=DARK)
            tops.append(y + sz + 0.73)
        else:
            ax0.text(x + sz / 2, y + sz + 0.08, names[k], ha="center", va="bottom", fontsize=19,
                     color="#9A9A9A" if faded else DARK)
            tops.append(y + sz + 0.47)
        if k < 2:
            ax0.plot(x + sz + G / 2, yc, marker=">", ms=15, color=DARK, mec="none", zorder=4)
    _loop_back(ax0, xs, sizes, tops, max(tops) + 0.15, FW, "For every point, every generation")
    if focus is None:
        ax0.text(FW / 2, yc - sizes[0] / 2 - 0.4,
                 r"$x_i$  current point          $v$  mutant          $u$  trial point", ha="center", va="center",
                 fontsize=21, color=DARK)
    fig.savefig(OUT / f"de_strip_{stage}.png", transparent=True,
                bbox_inches=Bbox([[0, 0], [FW, FH]]))   # the canvas as drawn, panels off the edges cut
    plt.close(fig)


# ── a method's steps on a ring (2026-11-27) ─────────────────────────────────
# The steps sit on a ring on the left. On a step page the ring is turned so that step is on the right,
# where it is drawn large; the space to its right holds the formula, the symbols and one extra figure.
WFW, WFH = 13.333, 5.0


def _save_opaque(fig, path):
    """Save a full-width strip on white instead of transparent: a transparent edge next to the card's tint shows
    as a grey hairline in the PDF. Axes keep a clear background, so the card's tint shows through them."""
    for a in fig.axes:
        a.patch.set_facecolor("none")
    fig.savefig(path, facecolor="white", bbox_inches=Bbox([[0, 0], [WFW, WFH]]))


def _check_margin(fig, name, right=12.68, left=0.65):
    """Report any text of the figure that crosses the slide's side margins (the canvas is the full slide)."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W = fig.get_figwidth()
    for t in fig.findobj(plt.Text):
        if not t.get_text() or not t.get_visible():
            continue
        bb = t.get_window_extent(r)
        x0, x1 = bb.x0 / fig.dpi, bb.x1 / fig.dpi
        if (x1 > right + 0.01 or x0 < left - 0.01) and 0 < x1 and x0 < W:
            print(f"  {name}: '{t.get_text()[:40]}' spans {x0:.2f}-{x1:.2f} in")


def _put(ax0, x, y, s, **kw):
    """Text with its top at y; returns the y of its bottom so the next line can follow."""
    t = ax0.text(x, y, s, va="top", **kw)
    bb = t.get_window_extent(ax0.figure.canvas.get_renderer()).transformed(ax0.transData.inverted())
    return bb.y0


def _badge(ax0, x, y, num, color, r=0.17):
    """A step number in a filled circle: on the ring's panels and before the card's heading, so the two match."""
    from matplotlib.patches import Circle as Circ
    fig = ax0.figure                             # figure-level artists, drawn above the panels' axes
    fig.add_artist(Circ((x, y), r, color=color, zorder=31, clip_on=False, transform=ax0.transData))
    fig.text(x, y - 0.005, str(num), ha="center", va="center", fontsize=15 if r >= 0.17 else 13, color="white",
             fontweight="bold", zorder=32, transform=ax0.transData)


def _wheel_panels(fig, ax0, pos, focus, cy, names, color, draw, marked=()):
    """Draw each step's panel with its number in a circle at the top-left corner. On the overview (no focus)
    each step's name is its caption, below the panel. On a step page the panels carry the number only: the
    focused one is framed and named by the card beside it, and the others fade. Returns the boxes of the
    panels, badges and captions, which the ring's arrows keep clear of."""
    boxes = []
    rend = fig.canvas.get_renderer(); inv = ax0.transData.inverted()
    for k, (x, y, sz) in enumerate(pos):
        a = fig.add_axes([(x - sz / 2) / WFW, (y - sz / 2) / WFH, sz / WFW, sz / WFH])
        big = k == focus
        draw(a, k, big)
        if k in marked:                          # a step that is new or changed on this page
            a.add_patch(plt.Rectangle((0, 0), 1, 1, transform=a.transAxes, fill=False, ec=color, lw=3,
                                      clip_on=False, zorder=30))
        faded = focus is not None and not big
        if faded:
            a.add_patch(plt.Rectangle((0, 0), 1, 1, transform=a.transAxes, color="white", alpha=0.38, zorder=20))
        if big:
            a.add_patch(plt.Rectangle((0, 0), 1, 1, transform=a.transAxes, fill=False, ec=color, lw=3.5,
                                      clip_on=False, zorder=30))
        r = 0.2 if big else (0.17 if focus is None else 0.14)
        _badge(ax0, x - sz / 2, y + sz / 2, k + 1, "#A9B0B7" if faded else color, r)
        boxes.append((x - sz / 2 - r, y + sz / 2 - r, x - sz / 2 + r, y + sz / 2 + r))
        if focus is None:                        # the overview names every step under its panel
            name = re.sub(r"^\d+\s+", "", names[k])
            t = ax0.text(x, y - sz / 2 - CAP_GAP, name, ha="center", va="top", fontsize=19, linespacing=1.05,
                         color=color if k in marked else DARK, fontweight="bold" if k in marked else "normal")
            bb = t.get_window_extent(rend).transformed(inv)
            boxes.append((bb.x0, bb.y0, bb.x1, bb.y1))
        boxes.append((x - sz / 2, y - sz / 2, x + sz / 2, y + sz / 2))
    return boxes


def _minis(fig, x0, y0, n, size, gap, titles, title_fs=18):
    """n small square panels in a row with titles above; returns the axes."""
    axes = []
    for k in range(n):
        a = fig.add_axes([(x0 + k * (size + gap)) / WFW, y0 / WFH, size / WFW, size / WFH])
        a.set_title(titles[k], fontsize=title_fs, color=DARK, pad=5)
        axes.append(a)
    return axes


def _cma_draw(a, k, big, G):
    """Step k of one CMA-ES generation on the valley (shared by every CMA-ES page)."""
    from matplotlib.patches import Circle as Circ
    f, m, sig, X, order, w, best, Yb, m2, C2 = G
    S2 = sig ** 2 * C2
    halo = _halo()
    _cland(a, f, m)
    lab = dict(fontsize=20, path_effects=halo, zorder=11)
    if k == 0:
        a.add_patch(Circ(m, 2 * sig, fill=False, ec=BLUE, lw=2.6 if big else 1.6, zorder=6))
        points(a, X, BLUE, s=60 if big else 14, z=8)
        if big:
            a.plot(*m, "+", ms=22, mew=3.5, color=DARK, zorder=9)
            a.annotate("", xy=m + np.array([2 * sig, 0]), xytext=m, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.4))
            cands = [np.array(d) for d in [(-0.45, 0.45), (-0.55, -0.1), (0.0, 0.6), (-0.4, -0.6), (0.0, -0.65)]]
            off = max(cands, key=lambda d: np.min(np.linalg.norm(X - (m + d), axis=1)))   # the clearest spot
            a.text(*(m + off), r"$m$", color=DARK, ha="center", va="center", **lab)
            a.text(m[0] + sig, m[1] - 0.45, r"$\sigma$", color=BLUE, ha="center", **lab)
    elif k == 1:
        a.scatter(*X[order[len(w):]].T, s=40 if big else 10, color="#8E99A4", alpha=0.75, lw=0, zorder=6)   # left out, still visible
        points(a, best, BLUE, s=60 if big else 16, z=8)
    elif k == 2:
        a.scatter(*X[order[len(w):]].T, s=40 if big else 10, color="#8E99A4", alpha=0.75, lw=0, zorder=6)   # not among the best mu
        for p_, wk in zip(best, w):
            if big:                              # each good point pulls the new mean by its weight
                a.plot(*np.c_[p_, m2], color=BLUE, lw=1 + 9 * wk, alpha=0.45, zorder=7, solid_capstyle="round")
            points(a, p_, BLUE, s=(50 + 800 * wk) if big else (10 + 120 * wk), z=8)
        a.plot(*m2, "o", ms=12 if big else 6, mfc="white", mec=DARK, mew=2.6 if big else 1.4, zorder=10)
        if big:
            a.plot(*m, "+", ms=18, mew=3, color="#5A5A5A", zorder=10)
            a.text(m[0], m[1] + 0.22, r"Old $m$", color="#5A5A5A", ha="right", va="bottom", **lab)   # above-left of its +
            a.text(m2[0] + 0.3, m2[1] - 0.55, r"New $m$", color=DARK, ha="left", **lab)
    elif k == 3:
        a.add_patch(Circ(m, 2 * sig, fill=False, ec=BLUE_SOFT, lw=2 if big else 1.2, ls=(0, (5, 4)), zorder=6))
        for p_ in best:
            _arrow(a, m, p_, BLUE, lw=1.6 if big else 1, ms=11 if big else 6)
        if big:
            points(a, best, BLUE, s=30, z=8)
            a.plot(*m, "+", ms=16, mew=2.6, color=DARK, zorder=9)
        _ellipse(a, m, S2, BLUE, lw=3.2 if big else 1.8)
        if big:
            a.text(0.06, 0.93, r"Steps $y_{i:\lambda}$", transform=a.transAxes, color=BLUE, ha="left", va="top", **lab)
            a.text(0.94, 0.06, r"New $C$", transform=a.transAxes, color=BLUE, ha="right", va="bottom", **lab)
    else:
        d = -m / np.linalg.norm(m) * 0.5
        ms_ = [m + j * d for j in range(4)]
        for j, mm in enumerate(ms_):
            a.add_patch(Circ(mm, 2 * sig * (0.38 + 0.14 * j), fill=False, ec=BLUE if j == 3 else BLUE_SOFT,
                             lw=(2.8 if big else 1.6) if j == 3 else (1.6 if big else 1),
                             ls="-" if j == 3 else (0, (5, 4)), zorder=6))
        for p0, p1 in zip(ms_[:-1], ms_[1:]):
            _arrow(a, p0, p1, DARK, lw=2.8 if big else 1.4, ms=18 if big else 8)
        if big:
            a.text(ms_[0][0], ms_[0][1] - 1.1, "Steps in the\nsame direction", color=DARK, ha="center",
                   va="top", fontsize=18, path_effects=halo, zorder=11, linespacing=1.1)
            a.text(0.95, 0.95, r"Larger $\sigma$", transform=a.transAxes, color=BLUE, ha="right", va="top", **lab)


def _cma_real_run(gens=60):
    """A real CMA-ES run (pycma, 2 variables, lambda = 12) on the same valley: mean, step size, covariance."""
    f, R = rotated_valley(theta=35, cond=30)
    m0 = -2.0 * R[:, 0] + 0.3 * R[:, 1]
    es = cma.CMAEvolutionStrategy(list(m0), 0.85, dict(verbose=-9, seed=3, popsize=12, tolfun=1e-14, tolx=1e-14))
    hist = []
    for g in range(gens):
        hist.append((np.array(es.mean), es.sigma, np.array(es.sm.C)))
        X = es.ask(); es.tell(X, [f(np.asarray(x)) for x in X])
    return f, hist


def _de_setup():
    f = _Trend()
    rng = np.random.default_rng(4)
    pop = rng.uniform(-3.4, 3.4, (14, 2))
    xi = np.array([-2.2, 1.6]); r1, r2, r3 = np.array([-1.6, -2.7]), np.array([3.0, 1.3]), np.array([1.7, -0.9])
    v = r1 + 0.8 * (r2 - r3)
    u = min([np.array([v[0], xi[1]]), np.array([xi[0], v[1]])], key=f)
    return f, pop, xi, r1, r2, r3, v, u


def _de_draw(a, k, big, S, sc):
    f, pop, xi, r1, r2, r3, v, u = S
    halo = _halo()
    landscape(a, f, 4.0, n_levels=10, log=False)
    lab = dict(fontsize=22, color=DARK, ha="center", path_effects=halo, zorder=11)
    if k == 0:
        points(a, pop, VERM_SOFT, s=50 * sc, z=6, alpha=0.8)
        _arrow(a, r3, r2, DARK, lw=2.4 * sc, ms=18 * sc)
        _arrow(a, r1, v, VERM, lw=3.2 * sc, ms=20 * sc)
        points(a, np.vstack([r1, r2, r3]), VERM, s=110 * sc, z=8)
        a.plot(*v, "o", ms=13 * sc, mfc="white", mec=VERM, mew=2.8 * sc, zorder=9)
        if big:
            for p_, t, dx, dy in [(r1, r"$x_{r1}$", 0.0, -0.85), (r2, r"$x_{r2}$", 0.0, 0.5),
                                  (r3, r"$x_{r3}$", 0.65, -0.6), (v, r"$v$", -0.5, 0.4)]:   # v clear of its circle
                a.text(p_[0] + dx, p_[1] + dy, t, **lab)
    elif k == 1:
        a.plot([xi[0], v[0], v[0], xi[0], xi[0]], [xi[1], xi[1], v[1], v[1], xi[1]], color="white",
               lw=2 * sc + 0.5, ls=(0, (4, 3)) if big else "-", alpha=1 if big else 0.8, zorder=6)
        a.plot(*xi, "o", ms=14 * sc, color="#3A3A3A", mec="white", mew=2, zorder=9)
        a.plot(*v, "o", ms=13 * sc, mfc="white", mec=VERM, mew=2.8 * sc, zorder=9)
        a.plot(*u, "s", ms=14 * sc, color=VERM, mec="white", mew=2, zorder=9)
        if big:
            for p_, t, dx, dy in [(xi, r"$x_i$", -0.1, 0.45), (v, r"$v$", 0.25, -0.75), (u, r"$u$", -0.2, -0.85)]:
                a.text(p_[0] + dx, p_[1] + dy, t, **lab)
    else:
        a.plot(*xi, "o", ms=14 * sc, color=LIGHT, mec="white", mew=2, zorder=9)
        a.plot(*u, "s", ms=14 * sc, color=VERM, mec="white", mew=2, zorder=9)
        _arrow(a, xi, u, DARK, lw=2.4 * sc, ms=18 * sc)
        if big:
            tag = dict(fontsize=22, zorder=11, va="center",
                       bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.2", fc="white", ec="none", alpha=0.92))
            a.text(xi[0] + 0.45, xi[1] + 0.75, M(f"f(x_i) = {f(xi):.1f}"), color=DARK, ha="left", **tag)
            a.text(u[0] + 0.45, u[1] - 0.75, M(f"f(u) = {f(u):.1f}"), color=VERM, ha="left", **tag)


def _de_rastrigin(seed, G, lim=3.2, n=30, F=0.5, CR=0.9):
    """DE/rand/1/bin on the 2-D Rastrigin function; the population after every generation."""
    f = Rastrigin()
    rng = np.random.default_rng(seed)
    P = rng.uniform(-lim, lim, (n, 2)); fit = np.array([f(p) for p in P])
    frames = [P.copy()]
    for _ in range(G):
        for i in range(n):
            a, b, c = rng.choice([j for j in range(n) if j != i], 3, replace=False)
            v = P[a] + F * (P[b] - P[c])
            m = rng.random(2) < CR; m[rng.integers(2)] = True
            u = np.clip(np.where(m, v, P[i]), -lim, lim); fu = f(u)
            if fu <= fit[i]:
                P[i], fit[i] = u, fu
        frames.append(P.copy())
    return frames, fit


def _cma_rastrigin(seed, evals, lim=3.2, sigma0=1.6):
    """pycma with its default 6 points per generation on the same function, started at a random point."""
    import cma
    f = Rastrigin()
    rng = np.random.default_rng(seed)
    es = cma.CMAEvolutionStrategy(list(rng.uniform(-lim, lim, 2)), sigma0,
                                  dict(verbose=-9, seed=seed + 1, bounds=[-lim, lim]))
    out, n = [], 0
    while n < evals:
        X = np.array(es.ask())
        out.append((np.array(es.mean), es.sigma, np.array(es.C), X))
        es.tell(list(X), [f(x) for x in X]); n += len(X)
    return out, np.array(es.result.xbest)


def de_run_strip(runs=100):
    """Slide 21: DE and CMA-ES on many local minima with the same evaluations. Columns are evaluations, so
    the two rows can be compared; the rows say how often each reached the optimum's valley in `runs` runs."""
    lim, gens = 3.2, [0, 3, 10, 30]
    evals = [30 * (g + 1) for g in gens]                       # 30 points per DE generation
    hit = lambda x: np.linalg.norm(x) < 0.5                    # inside the valley of the optimum
    de_ok = sum(hit(fr[-1][np.argmin(ft)]) for fr, ft in (_de_rastrigin(s_, 30) for s_ in range(runs)))
    cma_ok = sum(hit(_cma_rastrigin(s_, evals[-1])[1]) for s_ in range(runs))
    de_frames, _ = _de_rastrigin(5, 30)
    def typical(s_):                                           # a run that misses, its whole path inside the panel
        run, xb = _cma_rastrigin(s_, evals[-1])
        path = np.array([r[0] for r in run])
        return not hit(xb) and np.abs(path).max() < 2.9 and np.linalg.norm(path[0] - path[-1]) > 1.0
    seed = next(s_ for s_ in range(runs) if typical(s_))
    cma_run, _ = _cma_rastrigin(seed, evals[-1])
    f = Rastrigin()
    FW, FH, P, Gp, L = 12.0, 4.75, 1.9, 0.3, 2.35
    fig = plt.figure(figsize=(FW, FH))
    x0p = L + (FW - L - 4 * P - 3 * Gp) / 2
    rows = [("DE", VERM, de_ok), ("CMA-ES", BLUE, cma_ok)]
    for r_, (name, col, ok) in enumerate(rows):
        y = FH - 0.55 - (r_ + 1) * P - r_ * 0.25
        fig.text(0.1 / FW, (y + P / 2 + 0.22) / FH, name, ha="left", va="center", fontsize=21, color=col,
                 fontweight="bold")
        fig.text(0.1 / FW, (y + P / 2 - 0.25) / FH, f"Near the optimum\nin {ok} of {runs} runs", ha="left",
                 va="top", fontsize=18, color="#4A4A4A", linespacing=1.0)
        for k, e in enumerate(evals):
            a = fig.add_axes([(x0p + k * (P + Gp)) / FW, y / FH, P / FW, P / FH])
            landscape(a, f, 1.06 * lim, n_levels=7, log=False)   # a little wider than the bounds, so points
            if r_ == 0:                                           # on the boundary sit inside the panel
                points(a, de_frames[gens[k]], VERM, s=40, z=8)
                a.set_title(M(f"{e:,}"), fontsize=21, color=DARK, pad=6)
            else:
                j = max(0, int(np.ceil(e / 6)) - 1)
                path = np.array([cma_run[i][0] for i in range(j + 1)])
                a.plot(*path.T, color=DARK, lw=1.8, alpha=0.7, zorder=5)
                m, s_, C, X = cma_run[j]
                _ellipse(a, m, 0.25 * s_ * s_ * C, BLUE, lw=2.6)   # one standard deviation, so it stays inside
                points(a, X, BLUE, s=40, z=8)
            a.plot(0, 0, marker="*", ms=20, color=DARK, mec="white", mew=1.4, zorder=9)
            a.set_xlim(-1.06 * lim, 1.06 * lim); a.set_ylim(-1.06 * lim, 1.06 * lim)
            if k < 3:
                fig.add_artist(plt.Line2D([(x0p + k * (P + Gp) + P + Gp / 2) / FW], [(y + P / 2) / FH], marker=">",
                                          ms=11, color=DARK, mec="none"))
    fig.text(0.1 / FW, (FH - 0.55 + 6 / 72) / FH, "Evaluations", ha="left", va="baseline", fontsize=19,
             color="#4A4A4A")                        # on the baseline of the column titles
    fig.savefig(OUT / "de_run_strip.png", transparent=True, bbox_inches=None)
    plt.close(fig)
    print("de_run_strip: DE", de_ok, "CMA-ES", cma_ok, "of", runs, "; CMA-ES seed", seed)


def de_only_strip():
    """Slide: DE alone on many local minima, the population after 30, 120, 330 and 930 evaluations (the run of
    de_run_strip, which the handout keeps with CMA-ES under it). The comparison with CMA-ES is on its own slide."""
    lim, gens = 3.2, [0, 3, 10, 30]
    evals = [30 * (g + 1) for g in gens]
    de_frames, _ = _de_rastrigin(5, 30)
    f = Rastrigin()
    FW, P, Gp = 12.0, 2.45, 0.42
    FH = P + 0.45
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    x0p = (FW - 4 * P - 3 * Gp) / 2; y = FH - P - 0.02
    for k, e in enumerate(evals):
        x = x0p + k * (P + Gp)
        a = fig.add_axes([x / FW, y / FH, P / FW, P / FH])
        landscape(a, f, 1.06 * lim, n_levels=7, log=False)
        points(a, de_frames[gens[k]], VERM, s=55, z=8)
        a.plot(0, 0, marker="*", ms=22, color=DARK, mec="white", mew=1.4, zorder=9)
        a.set_xlim(-1.06 * lim, 1.06 * lim); a.set_ylim(-1.06 * lim, 1.06 * lim)
        ax0.text(x + P / 2, y - CAP_GAP, M(f"{e:,}") + " evaluations", ha="center", va="top", fontsize=19,
                 color=DARK)
        if k < 3:
            ax0.plot(x + P + Gp / 2, y + P / 2, marker=">", ms=12, color=DARK, mec="none")
    fig.savefig(OUT / "de_only_strip.png", transparent=True, bbox_inches=None)
    plt.close(fig)


# ── what SHADE and L-SHADE change in DE (2026-11-27) ─────────────────────────
def _sci(v):
    if v < 1e-3:
        return M(f"10^{{{int(np.floor(np.log10(max(v, 1e-300))))}}}")
    return M(f"{v:.2g}" if v < 100 else f"{v:.0f}")


def de_tuning():
    """DE/rand/1/bin with nine (F, CR) settings on the two landscapes of the background: the best cell differs."""
    import algos
    D, B, seeds = 10, 20000, range(5)
    Fs, CRs = [0.3, 0.5, 0.9], [0.1, 0.5, 0.9]
    cases = [("Many local minima", algos.rastrigin), ("Elongated valley", algos.rotated_ellipsoid(D))]
    FW, FH = 12.0, 4.7
    fig = plt.figure(figsize=(FW, FH))
    C, Gx = 1.05, 2.0
    x0 = (FW - 2 * 3 * C - Gx) / 2 + 0.35
    out = {}
    for j, (name, f) in enumerate(cases):
        E = np.array([[np.median([algos.de(f, D, B, s, F=F, CR=CR) for s in seeds]) for CR in CRs] for F in Fs])
        out[name] = E.tolist()
        L = np.log10(np.maximum(E, 1e-12))
        a = fig.add_axes([(x0 + j * (3 * C + Gx)) / FW, 1.12 / FH, 3 * C / FW, 3 * C / FH])
        a.imshow(L[::-1], cmap=LAND, vmin=-12, vmax=3, extent=(0, 3, 0, 3), aspect="equal")   # low error = dark
        bi = np.unravel_index(np.argmin(E), E.shape)
        for (i, k), v in np.ndenumerate(E):
            yy = i + 0.5
            best = (i, k) == bi
            a.text(k + 0.5, yy, _sci(v), ha="center", va="center", fontsize=20,
                   color="white" if L[i, k] < -8 else DARK)
            if best:
                a.add_patch(plt.Rectangle((k + 0.04, i + 0.04), 0.92, 0.92, fill=False, ec=VERM, lw=4, zorder=5))
        a.set_xlim(0, 3); a.set_ylim(0, 3)
        a.set_xticks([0.5, 1.5, 2.5]); a.set_xticklabels([M(c) for c in CRs], fontsize=20)
        a.set_yticks([0.5, 1.5, 2.5]); a.set_yticklabels([M(F) for F in Fs], fontsize=20)
        a.tick_params(length=0)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_xlabel(M("CR"), fontsize=22, labelpad=4)
        a.set_ylabel(M("F"), fontsize=22, rotation=0, labelpad=26, va="center")
        a.text(0.5, -0.62 / (3 * C), name, transform=a.transAxes, ha="center", va="top", fontsize=21,
               color=DARK)                       # each map's caption under its CR axis
    # what the numbers are, read before the maps (a figure title, not a caption under the figure)
    fig.text((FW / 2 + 0.35) / FW, 1.0, "Error after 20,000 evaluations, darker for lower, a frame on the best", ha="center",
             va="top", fontsize=18, color=GRAY)
    fig.savefig(OUT / "de_tuning.png", transparent=True, bbox_inches=None)
    plt.close(fig)
    (OUT.parent.parent / "figs" / "data").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT.parent.parent / "figs" / "data" / "de_tuning.json", "w"), indent=1)


def de_tuning_bars():
    """The F x CR results of de_tuning (cached in figs/data/de_tuning.json) read as one question: which CR works?
    For each CR the error with the best F, on a log axis; a lower bar is better and the best one is coloured."""
    d = json.load(open(OUT.parent.parent / "figs" / "data" / "de_tuning.json"))
    CRs = [0.1, 0.5, 0.9]
    FW, FH = 11.0, 4.25
    fig = plt.figure(figsize=(FW, FH))
    P, G = 3.4, 1.9
    x0 = (FW - 2 * P - G) / 2 + 0.3
    for j, name in enumerate(["Many local minima", "Elongated valley"]):
        E = np.array(d[name]); best = E.min(axis=0)          # rows are F, columns CR
        a = fig.add_axes([(x0 + j * (P + G)) / FW, 1.0 / FH, P / FW, 2.85 / FH])
        k = int(np.argmin(best))
        lo = 1e-14
        a.bar(range(3), best - lo, bottom=lo, width=0.6, color=[VERM if i == k else "#A3ABB3" for i in range(3)])
        a.set_yscale("log"); a.set_ylim(lo, 1e5); a.minorticks_off()
        a.set_yticks([1e-12, 1e-6, 1, 1e3]); a.set_yticklabels([M(r"10^{-12}"), M(r"10^{-6}"), M("1"), M(r"10^{3}")])
        a.set_xticks(range(3)); a.set_xticklabels([M(c) for c in CRs]); a.set_xlim(-0.6, 2.6)
        for i, v in enumerate(best):
            a.text(i, v * 3, _sci(v), ha="center", va="bottom", fontsize=18, color=VERM if i == k else DARK)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(labelsize=18, length=0)
        a.set_xlabel(M("CR"), fontsize=20, labelpad=2)
        if j == 0:
            a.set_ylabel("Error", fontsize=18, color="#4A4A4A")
        a.annotate(name, (0.5, 0), xycoords="axes fraction", xytext=(0, -52), textcoords="offset points",
                   ha="center", va="top", fontsize=21, color=DARK)   # caption just under the CR label
    fig.text((x0 + P + G / 2) / FW, 1.0, r"Error with the best $F$ for each $CR$, lower is better", ha="center",
             va="top", fontsize=18, color=GRAY)
    fig.savefig(OUT / "de_tuning_bars.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def shade_memory_run():
    """SHADE's memory during real runs on the two landscapes: the mean of M_CR heads to each one's best CR."""
    import algos
    D, B = 10, 100000
    cases = [("Many local minima", algos.rastrigin, VERM, 0.1),
             ("Elongated valley", algos.rotated_ellipsoid(D), "#3A3A3A", 0.9)]
    FW, FH = 10.5, 4.6
    fig = plt.figure(figsize=(FW, FH))
    a = fig.add_axes([1.1 / FW, 0.85 / FH, 6.3 / FW, 3.55 / FH])
    for name, f, col, best in cases:
        ends = []
        for sd in range(5):
            h = algos.shade(f, D, B, sd, N0=100)
            stop = np.argmax(h[:, 1] < 1e-8) if np.any(h[:, 1] < 1e-8) else len(h)
            a.plot(h[:stop + 1, 0], h[:stop + 1, 3], color=col, lw=2, alpha=0.75)
            a.plot(h[stop, 0], h[stop, 3], "o", ms=7, color=col, mec="white", zorder=5)
            ends.append(h[stop, 0])
        a.axhline(best, color=col, lw=1.6, ls=(0, (5, 4)), alpha=0.8)
        a.text(15000 if best > 0.5 else 31000, best + (-0.04 if best > 0.5 else 0.04), r"Best fixed $CR$ " + M(best),
               fontsize=18, color=col, va="top" if best > 0.5 else "bottom", ha="left")
        if best > 0.5:                           # the label right after the lines end, not across the plot
            a.text(max(ends) + 1500, 0.965, name, fontsize=18, color=col, va="center", ha="left")
        else:
            a.text(46500, 0.52, name, fontsize=18, color=col, va="center", ha="left", clip_on=False)
    a.text(36500, 0.6, "Second rise late in the run", fontsize=18, color=VERM, ha="right", va="center")
    a.plot(47300, 0.3, "o", ms=7, color="#4A4A4A", mec="white", clip_on=False)   # what the end dots mean, once
    a.text(48500, 0.3, "Error below " + M(r"10^{-8}"), fontsize=18, color="#4A4A4A", va="center", ha="left",
           clip_on=False)
    a.set_xlim(0, 45000); a.set_ylim(0, 1.05)
    a.set_xticks([0, 20000, 40000]); a.set_xticklabels([M("0"), M("20,000"), M("40,000")])
    a.set_yticks([0, 0.5, 1]); a.set_yticklabels([M("0"), M("0.5"), M("1")])
    a.tick_params(labelsize=18)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    a.set_xlabel("Evaluations", fontsize=18, color="#4A4A4A")
    a.set_ylabel(r"Mean of $M_{CR}$", fontsize=18, color="#4A4A4A")      # the same as the x label
    fig.savefig(OUT / "shade_memory_run.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def lshade_effect():
    """Fixed small, fixed large and linearly shrinking populations (SHADE's rules otherwise) on a rotated
    Rastrigin function, as three columns: the population size over the run (top) and the error (bottom, median
    of 7 runs). Each column draws its own run in colour over the other two in light grey, so the three can be
    compared at a glance; the final error is written at the end of its line."""
    import algos
    cache = OUT.parent.parent / "figs" / "data" / "lshade_effect.json"
    D, B, seeds = 10, 100000, range(7)
    grid = np.linspace(0, B, 201)
    runs = [("Fixed, 20 points", 20, False, "#5A5A5A", "Early stall"),
            ("Fixed, 180 points", 180, False, "#2A2A2A", "Slow finish"),
            ("L-SHADE, 180 to 4", 180, True, VERM, "Lowest error")]
    if cache.exists():
        data = json.loads(cache.read_text())
    else:
        Q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((D, D)))
        f = lambda X: algos.rastrigin(X @ Q.T)
        data = {}
        for name, N0, l, _, _ in runs:
            H = [algos.shade(f, D, B, sd, N0=N0, lpsr=l) for sd in seeds]
            data[name] = {"E": np.median([np.interp(grid, h[:, 0], h[:, 1]) for h in H], axis=0).tolist(),
                          "N": np.interp(grid, H[0][:, 0], H[0][:, 4]).tolist()}
        cache.write_text(json.dumps(data))
    FW, FH = 11.0, 4.55
    fig = plt.figure(figsize=(FW, FH))
    W, G, x0 = 2.75, 0.55, 1.0
    yE, hE, yN, hN = 0.95, 2.3, 3.4, 0.75
    for c, (name, _, _, col, note) in enumerate(runs):
        xa = x0 + c * (W + G)
        top = fig.add_axes([xa / FW, yN / FH, W / FW, hN / FH])
        bot = fig.add_axes([xa / FW, yE / FH, W / FW, hE / FH])
        for other, _, _, _, _ in runs:                       # the other two in light grey, behind
            if other != name:
                bot.semilogy(grid[2:], data[other]["E"][2:], color="#C9CED3", lw=1.6)
                top.plot(grid, data[other]["N"], color="#C9CED3", lw=1.6)
        E = np.array(data[name]["E"])
        bot.semilogy(grid[2:], E[2:], color=col, lw=3.0)
        top.plot(grid, data[name]["N"], color=col, lw=3.0)
        low = E[-1] < min(data[o]["E"][-1] for o, *_ in runs if o != name)    # the lowest: label below, clear of grey
        bot.text(B, E[-1] * (0.8 if low else 1.25), M(f"{E[-1]:.1f}"), ha="right", va="top" if low else "bottom",
                 fontsize=20, color=col)
        Nn = data[name]["N"]
        top.text(B * 1.02, Nn[-1], M(int(round(Nn[-1]))), ha="left", va="center", fontsize=18, color=col,
                 clip_on=False)                     # the size at the end of the run
        bot.text(0.5, 0.95, note, transform=bot.transAxes, ha="center", va="top", fontsize=18, color=col)
        for ax_ in (top, bot):
            for sp in ("top", "right"):
                ax_.spines[sp].set_visible(False)
            ax_.set_xlim(0, B); ax_.tick_params(labelsize=18, length=3)
        top.set_ylim(0, 200); top.set_xticks([]); top.set_yticks([0, 180])
        top.set_yticklabels([M(0), M(180)] if c == 0 else [])
        bot.set_ylim(2.0, 300); bot.minorticks_off()
        bot.set_yticks([3, 10, 30, 100]); bot.set_yticklabels([M(v) for v in (3, 10, 30, 100)] if c == 0 else [])
        bot.set_xticks([0, B]); bot.set_xticklabels([M(0), M("10^5")])
        bot.annotate(name, (0.5, 0), xycoords="axes fraction", xytext=(0, -30), textcoords="offset points",
                     ha="center", va="top", fontsize=20, color=col, fontweight="bold")   # each column's caption
        if c == 0:
            top.set_ylabel("Points", fontsize=18, color="#4A4A4A")
            bot.set_ylabel("Error", fontsize=18, color="#4A4A4A")
    fig.savefig(OUT / "lshade_effect.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def cma_de_visual():
    """CMA-ES and DE as a 2 x 3 grid: rows are the methods, columns two landscapes and BBOB. Each landscape cell is
    a real run with the same budget for both methods (path of the mean or of the best point, the final points),
    its result written under it; the last column counts the BBOB functions each solved faster (COCO data)."""
    d = json.loads(DATA.read_text())
    ip, ls = d["2010/IPOP-CMA-ES_ros_noiseless"], d["2015/RL-SHADE-10e5_Tanabe"]
    win = {}
    for fn in range(1, 25):
        a_, b_ = ip[str(fn)]["ert"], ls[str(fn)]["ert"]
        win[fn] = None if not (np.isfinite(a_) or np.isfinite(b_)) else ("cma" if a_ < b_ else "de")
    fv, R = rotated_valley(theta=35, cond=30)
    ras = Rastrigin()

    def de_run(f, lim, n, G, seed):                # DE/rand/1/bin, F = 0.5, CR = 0.9; the best point's path
        rng = np.random.default_rng(seed); P = rng.uniform(-lim, lim, (n, 2)); fit = np.array([f(p) for p in P])
        path = [P[np.argmin(fit)].copy()]
        for _ in range(G):
            for i_ in range(n):
                a1, b1, c1 = rng.choice([j_ for j_ in range(n) if j_ != i_], 3, replace=False)
                v = P[a1] + 0.5 * (P[b1] - P[c1]); m_ = rng.random(2) < 0.9; m_[rng.integers(2)] = True
                u = np.clip(np.where(m_, v, P[i_]), -lim, lim); fu = f(u)
                if fu <= fit[i_]:
                    P[i_], fit[i_] = u, fu
            path.append(P[np.argmin(fit)].copy())
        return P, fit, np.array(path)
    # valley: 480 evaluations each (CMA-ES 40 generations of 12, DE 24 generations of 20)
    _, hist = _cma_real_run(40)
    cma_v = (np.array([h[0] for h in hist]), hist[-1], fv(hist[-1][0]))
    Pd, fd, pathd = de_run(fv, 3.0, 20, 24, 0)
    # many local minima: 930 evaluations each, the runs of the DE slide
    de_frames, de_fit = _de_rastrigin(5, 30)
    cma_r, _ = _cma_rastrigin(6, 930)
    # 2 x 2: rows the methods, columns the landscapes; wide cells (the runs spread along x), result below each
    Ph, Pw, capH, gx = 1.62, 3.3, 0.42, 0.75
    FW = 1.75 + 2 * Pw + gx; FH = 0.42 + 2 * (Ph + capH) + 0.12
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    xs = [1.75, 1.75 + Pw + gx]
    ys = [FH - 0.42 - Ph, FH - 0.42 - 2 * Ph - capH]
    for x, t in ((xs[0], "Elongated valley"), (xs[1], "Many local minima")):
        ax0.text(x + Pw / 2, FH - 0.02, t, ha="center", va="top", fontsize=20, color=DARK)
    for r_, (name, col) in enumerate((("CMA-ES", BLUE), ("DE", VERM))):
        y = ys[r_]
        ax0.text(0.05, y + Ph / 2, name, ha="left", va="center", fontsize=24, color=col, fontweight="bold")
        for c_ in range(2):
            a = fig.add_axes([xs[c_] / FW, y / FH, Pw / FW, Ph / FH])
            hy = 2.3 if c_ == 0 else 3.0; hx = hy * Pw / Ph
            if c_ == 0:
                landscape(a, fv, hx)
                if r_ == 0:
                    path, (m, s_, C), err = cma_v
                    a.plot(*path.T, color=DARK, lw=2.0, alpha=0.8, zorder=5)
                    a.plot(*path[0], "o", ms=10, color="white", mec=DARK, mew=2, zorder=9)
                    a.plot(*path[-1], "o", ms=10, color=BLUE, mec="white", mew=1.3, zorder=9)
                    cap = "Error " + _sci(err)
                else:
                    a.plot(*pathd.T, color=DARK, lw=2.0, alpha=0.8, zorder=5)
                    a.plot(*pathd[0], "o", ms=10, color="white", mec=DARK, mew=2, zorder=9)
                    points(a, Pd, VERM, s=36, z=8)
                    cap = "Error " + _sci(fd.min())
            else:
                class _Wide:                         # display only: the same minima, a gentler bowl, so a wide
                    def grid(self, X, Y):            # panel is not dominated by the bowl's outer rings
                        return 20 + 0.5 * (X * X + Y * Y) - 10 * np.cos(2 * np.pi * X) - 10 * np.cos(2 * np.pi * Y)
                    __call__ = lambda self, x: self.grid(x[0], x[1])
                landscape(a, _Wide(), hx, n_levels=7, log=False)
                if r_ == 0:
                    path = np.array([q[0] for q in cma_r])
                    a.plot(*path.T, color=DARK, lw=2.0, alpha=0.8, zorder=5)
                    a.plot(*path[0], "o", ms=10, color="white", mec=DARK, mew=2, zorder=9)
                    m, s_, C, X = cma_r[-1]
                    _ellipse(a, m, s_ * s_ * C, BLUE, lw=2.4); points(a, X, BLUE, s=30, z=8)
                    cap = "Near the optimum in 28 of 100 runs"
                else:
                    points(a, de_frames[-1], VERM, s=36, z=8)
                    cap = "Near the optimum in 96 of 100 runs"
            a.set_xlim(-hx, hx); a.set_ylim(-hy, hy); a.set_aspect("auto")
            better = (r_ == 0) == (c_ == 0)               # CMA-ES on the valley, DE on local minima
            ax0.text(xs[c_] + Pw / 2, y - CAP_GAP, cap, ha="center", va="top", fontsize=19,
                     color=col if better else DARK, fontweight="bold" if better else "normal")
    fig.savefig(OUT / "cma_de_visual.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def cma_de_table():
    """CMA-ES and DE side by side: what each keeps and learns, and where it is faster (COCO, 10 variables)."""
    d = json.loads(DATA.read_text())
    ip, ls = d["2010/IPOP-CMA-ES_ros_noiseless"], d["2015/RL-SHADE-10e5_Tanabe"]
    win = {}
    for fn in range(1, 25):
        a, b = ip[str(fn)]["ert"], ls[str(fn)]["ert"]
        win[fn] = None if not (np.isfinite(a) or np.isfinite(b)) else ("cma" if a < b else "de")
    FW, FH = 12.0, 4.55
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis("off")
    x0, c1, c2, w = 0.1, 2.35, 7.15, 4.65         # row headers, then the two columns
    rows = [("State", "One normal distribution", "A population of points"),
            ("New points", "Drawn from the distribution", "Built from differences of points"),
            ("Step size", r"$\sigma$, set by the path of the mean", "Spread of the points"),
            ("Learned", r"Covariance $C$, the shape of the valley", r"$F$ and $CR$, in SHADE"),
            ("Strengths", "Elongated valleys,\nin any direction", "Many local minima,\nindependent variables"),
            ("Faster on BBOB", None, None)]
    top = 3.75
    rhs = [0.55, 0.55, 0.55, 0.55, 0.9, 0.55]     # the landscape row is taller, so its pictures read
    edges = top - np.concatenate([[0], np.cumsum(rhs)])
    # column heads with small icons
    for cx_, name, col in ((c1, "CMA-ES", BLUE), (c2, "DE", VERM)):
        ax.text(cx_ + 0.55, top + 0.36, name, ha="left", va="center", fontsize=24, color=col, fontweight="bold")
        ic = fig.add_axes([cx_ / FW, (top + 0.08) / FH, 0.45 / FW, 0.55 / FH]); ic.axis("off")
        ic.set_xlim(-1, 1); ic.set_ylim(-1.2, 1.2); ic.set_aspect("equal")
        if col == BLUE:
            ic.add_patch(Ellipse((0, 0), 1.9, 0.9, angle=35, fill=False, ec=BLUE, lw=2.5))
            ic.plot(0, 0, "+", ms=10, mew=2.2, color=DARK)
        else:
            for p_ in ((-0.7, -0.6), (0.6, 0.7), (0.2, -0.2), (-0.5, 0.5), (0.7, -0.7)):
                ic.plot(*p_, "o", ms=6, color=VERM, mec="white", mew=0.8)
            ic.annotate("", xy=(0.6, 0.7), xytext=(-0.7, -0.6), arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.6))
    ax.plot([x0, c2 + w], [top, top], color=DARK, lw=1.4)
    for i, (head, a, b) in enumerate(rows):
        y = (edges[i] + edges[i + 1]) / 2
        ax.text(x0, y, head, ha="left", va="center", fontsize=19, color=DARK, fontweight="bold")
        if head == "Strengths":                  # a thumbnail of the landscape, as in the background
            for cx_, (ff, lim, lg) in ((c1, (rotated_valley(theta=35, cond=30)[0], 2.7, True)),
                                       (c2, (Rastrigin(), 1.6, False))):
                th = fig.add_axes([cx_ / FW, (y - 0.38) / FH, 0.76 / FW, 0.76 / FH])
                landscape(th, ff, lim, n_levels=6 if not lg else 12, log=lg, star=False, res=160)
        dx = 0.95 if head == "Strengths" else 0.0
        if a is not None:
            ax.text(c1 + dx, y, a, ha="left", va="center", fontsize=18, color=DARK, linespacing=1.15)
            ax.text(c2 + dx, y, b, ha="left", va="center", fontsize=18, color=DARK, linespacing=1.15)
        else:                                    # one square per BBOB function, filled where this one is faster
            for cx_, key, col in ((c1, "cma", BLUE), (c2, "de", VERM)):
                n = 0
                for fn in range(1, 25):
                    hit = win[fn] == key; n += hit
                    ax.add_patch(plt.Rectangle((cx_ + (fn - 1) * 0.135, y - 0.13), 0.11, 0.26,
                                               fc=col if hit else "#E6EAEE", ec="none"))
                ax.text(cx_ + 24 * 0.135 + 0.12, y, f"{n} of 24", ha="left", va="center", fontsize=18,
                        color=col, fontweight="bold")
        ax.plot([x0, c2 + w], [edges[i + 1]] * 2, color="#D5DBE1", lw=1)
    # what the squares are goes to the slide's source line, not under the table
    fig.savefig(OUT / "cma_de_table.png", transparent=True, bbox_inches=None)
    plt.close(fig)


# ── how combining methods split the new points (2026-11-27) ─────────────────
OPS3 = [("DE 1", "#EDB48A"), ("DE 2", VERM), ("ES", BLUE)]


FIXED_GEOM = (0.6, 3.4, 0.55)          # x of the first panel, panel width, gap (inches); the slide sets the names by it


def fixed_shares(named=False):
    """Three ways to fix the split before the run, as the share of new points over the run (schematic).
    named: the method's name above each panel, for the handout (the slide sets the names as text)."""
    FW, FH, H = 12.0, (4.0 if named else 3.55), 2.45
    x0, P, Gp = FIXED_GEOM
    fig = plt.figure(figsize=(FW, FH))
    e = np.linspace(0, 1, 200)
    titles = ["Separate populations and budgets", "Every operator on each point", "Stages in a fixed order"]
    for k in range(3):
        a = fig.add_axes([(x0 + k * (P + Gp)) / FW, 0.98 / FH, P / FW, H / FH])
        if k == 0:                               # PAP: each algorithm runs its own population on its own budget
            shares = [0.4, 0.35, 0.25]; gap = 0.045
            lows = np.cumsum([0] + shares[:-1])
            for (nm, col), lo, sh in zip(OPS3, lows, shares):
                a.fill_between(e, lo + (gap / 2 if lo > 0 else 0), lo + sh - (gap / 2 if lo + sh < 1 else 0),
                               color=col, lw=0)
                a.text(0.66, lo + sh / 2, nm, ha="center", va="center", fontsize=18,
                       color="white" if col != OPS3[0][1] else DARK, fontweight="bold")
            for xm in (0.42, 0.9):              # every so often the populations exchange good points
                a.annotate("", xy=(xm, 0.97), xytext=(xm, 0.03),
                           arrowprops=dict(arrowstyle="<|-|>", color=DARK, lw=1.8, mutation_scale=14))
            a.text(0.39, lows[0] + shares[0] / 2, "Exchange", ha="right", va="center", fontsize=18, color=DARK)
        elif k == 1:                             # CoDE: three DE strategies make a trial for every point
            for j, (nm, col) in enumerate([("One difference", VERM_SOFT), ("Two differences", VERM),
                                            ("No crossover", "#8A3B0A")]):   # CoDE's three DE strategies, in plain words
                a.fill_between(e, j / 3, (j + 1) / 3, color=col, lw=0)
                a.text(0.5, (j + 0.5) / 3, nm, ha="center", va="center", fontsize=18,
                       color="white" if j else DARK, fontweight="bold")
        else:                                    # HSES: one stage after another
            c1, c2 = 0.345, 0.655                # wide enough for "Sampling" and "CMA-ES" at 18 pt
            a.fill_between(e, 0, 1, where=e <= c1, color="#B8C2CC", lw=0)
            a.fill_between(e, 0, 1, where=(e >= c1) & (e <= c2), color=BLUE, lw=0)
            a.fill_between(e, 0, 1, where=e >= c2, color="#B8C2CC", lw=0)
            a.plot([c1, c1], [0, 1], color="white", lw=2); a.plot([c2, c2], [0, 1], color="white", lw=2)
            for xm in (c1 / 2, (1 + c2) / 2):    # HSES's univariate sampling stage, in the words of the winners slide
                a.text(xm, 0.5, "Sampling\nper\nvariable", ha="center", va="center", fontsize=18, color=DARK,
                       linespacing=1.0)
            a.text(0.5, 0.5, "CMA-ES", ha="center", va="center", fontsize=18, color="white", fontweight="bold")
        a.set_xlim(0, 1); a.set_ylim(0, 1)
        a.set_xticks([]); a.set_yticks([])
        a.tick_params(labelsize=18, length=0)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.set_xlabel("Evaluations", fontsize=18, color="#4A4A4A", labelpad=4)
        a.text(0.5, -0.4 / H, titles[k], transform=a.transAxes, ha="center", va="top", fontsize=19,
               color=DARK)                       # each panel's caption under its axis label
        if named:
            a.text(0.5, 1.0 + 0.1 / H, ["PAP", "CoDE", "HSES"][k], transform=a.transAxes, ha="center", va="bottom",
                   fontsize=21, color=DARK, fontweight="bold")
        if k == 0:
            a.set_ylabel("Share of\nnew points", fontsize=18, color="#4A4A4A", labelpad=2)
    fig.savefig(OUT / ("fixed_shares_named.png" if named else "fixed_shares.png"), transparent=True, bbox_inches=None)
    plt.close(fig)


REWARD_BLOCKS = dict(FW=12.0, FH=4.45, bw=3.76, gap=0.36, by=0.0, bh=2.6, used=0.1)   # shared with build_deck.s_reward


def reward_kinds():
    """Top: the new points of one generation, one row per operator. Below: three side-by-side blocks, one per way
    of measuring success: its name and what it counts, then the rewards as bars with the top operator in full
    colour. The slide writes the methods that use each measure at the bottom of its block."""
    from matplotlib.colors import to_rgba
    from matplotlib.patches import FancyBboxPatch
    g_ = REWARD_BLOCKS
    trials = {"DE 1": [0.05, 0.22, 0.1, 0.25, 0.08] + [0] * 5,   # improvement of each trial (0 = no gain)
              "DE 2": [0.2, 0.65, 0.35] + [0] * 7,                 # sums 0.7, 1.2 and 2.0 as before
              "ES": [2.0] + [0] * 3}
    rad = lambda g: 0.05 + 0.22 * np.sqrt(g / 2.0) if g > 0 else 0.085    # area grows with the improvement
    FW, FH = g_["FW"], g_["FH"]
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis("off")
    # top: all new points in one row, each operator's points on its own tinted band, its name under the band
    tints = {"DE 1": "#FBF0E7", "DE 2": "#F7DECB", "ES": "#E2EEF7"}
    sp_, pad_, gseg = 0.1, 0.12, 0.22                # gap between points, inner margin, gap between bands
    slots = {nm: [2 * rad(g) for g in trials[nm]] for nm, _ in OPS3}
    widths = [sum(slots[nm]) + sp_ * (len(slots[nm]) - 1) + 2 * pad_ for nm, _ in OPS3]
    x = FW / 2 - (sum(widths) + 2 * gseg) / 2
    yr, hr = FH - 0.72, 0.68                         # centre of the row, band height
    ax.text(FW / 2, FH - 0.04, "New points of one generation", ha="center", va="top", fontsize=19, color=DARK)
    for (nm, col), w in zip(OPS3, widths):
        ax.add_patch(FancyBboxPatch((x, yr - hr / 2), w, hr, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=tints[nm], ec="none", zorder=1))
        cx = x + pad_
        for g in trials[nm]:
            r = rad(g); cx += r
            if g > 0:
                ax.add_patch(Circle((cx, yr), r, color=col, ec="white", lw=1.2, zorder=3))
            else:
                ax.add_patch(Circle((cx, yr), r, fc="white", ec="#B8C0C8", lw=1.5, zorder=3))
            cx += r + sp_
        ax.text(x + w / 2, yr - hr / 2 - CAP_GAP, nm, ha="center", va="top", fontsize=18, color=DARK,
                fontweight="bold")
        x += w + gseg
    # three blocks
    defs = [("Success rate", "Improved / made", lambda t: np.mean(np.array(t) > 0), "{:.2f}"),
            ("Survivors", "Points kept", lambda t: float(np.sum(np.array(t) > 0)), "{:.0f}"),
            ("Improvement", "Sum of the gains", lambda t: float(np.sum(t)), "{:.1f}")]
    by, bh, bw, gap = g_["by"], g_["bh"], g_["bw"], g_["gap"]
    top_band = FH - 0.28 - 2 * 0.44 - 0.3
    for k, (name, what, fn, fmt) in enumerate(defs):
        bx = k * (bw + gap)
        ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.12", fc=PANEL,
                                    ec="none", zorder=0))
        ax.text(bx + bw / 2, by + bh - 0.22, name, ha="center", va="center", fontsize=19, color=DARK,
                fontweight="bold")
        q = [fn(trials[nm]) for nm, _ in OPS3]
        best = int(np.argmax(q))
        u = g_["used"]                               # room at the bottom of the block for the slide's "Used by"
        a = fig.add_axes([(bx + 0.55) / FW, (by + u + 0.32) / FH, (bw - 1.1) / FW, (bh - u - 0.82) / FH])
        a.set_facecolor("none")
        a.bar(range(3), q, color=[c for _, c in OPS3], width=0.62)   # colours keep their operator on every bar
        for i, v in enumerate(q):
            a.text(i, v + max(q) * 0.04, M(fmt.format(v)), ha="center", va="bottom", fontsize=18, color=DARK)
        a.set_ylim(0, max(q) * 1.3); a.set_yticks([]); a.set_xticks([])
        for i, (nm, _) in enumerate(OPS3):
            a.annotate(nm, (i, 0), xycoords=("data", "axes fraction"), xytext=(0, -6), textcoords="offset points",
                       ha="center", va="top", fontsize=18, color=DARK if i == best else GRAY,
                       fontweight="bold" if i == best else "normal")       # the top operator: bold name only
        for sp in ("top", "right", "left"):
            a.spines[sp].set_visible(False)
        a.tick_params(length=0)
    fig.savefig(OUT / "reward_kinds.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def rule_kinds(bars_only=False):
    """In the form of the reward slide: top, the rewards (success rates) of the three operators; below, three
    side-by-side blocks, one per rule, each with its name, the probabilities it gives as bars (the operator it
    favours in full colour) and its formula under the bars. bars_only is kept for old callers."""
    from matplotlib.colors import to_rgba
    from matplotlib.patches import FancyBboxPatch
    g_ = REWARD_BLOCKS
    q = np.array([0.5, 0.3, 0.25]); K, pmin = 3, 0.1
    pm = pmin + (1 - K * pmin) * q / q.sum()
    pmax = 1 - (K - 1) * pmin; ap = np.array([pmax, pmin, pmin])
    n = np.array([40, 15, 3]); c = 0.35 * np.sqrt(2); bonus = c * np.sqrt(np.log(n.sum()) / n)   # t = n.sum()
    cols = [c for _, c in OPS3]; names = [nm for nm, _ in OPS3]
    FW, FH = 12.0, 5.0                               # the rewards on top, GROUP_GAP clear of the blocks
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis("off")

    def bars(a, vals, hi, fmt="{:.2f}", top=1.0, extra=None):
        # every bar keeps its operator's colour; the operator a rule favours is marked by its bold name only
        a.bar(range(3), vals, color=cols, width=0.62)
        if extra is not None:                    # UCB: the bonus on top of the reward, hatched
            # no outline (it would stick out past the bar below); a light tint of the colour marks the area
            a.bar(range(3), extra, bottom=vals, color=[to_rgba(c, 0.15) for c in cols], edgecolor=cols, hatch="//",
                  width=0.62, lw=0)
        tops = vals + (extra if extra is not None else 0)
        if extra is not None:                    # a score, not a probability: one operator is chosen
            a.text(0, tops[0] + 0.03, "Bonus", ha="center", va="bottom", fontsize=18, color=GRAY)
            a.text(hi, tops[hi] + 0.03, "Chosen", ha="center", va="bottom", fontsize=18, color=DARK,
                   fontweight="bold")
        for i, v in enumerate(vals):
            if extra is None:
                a.text(i, tops[i] + 0.03, M(fmt.format(v)), ha="center", va="bottom", fontsize=18, color=DARK)
        a.set_ylim(0, top); a.set_yticks([]); a.set_xticks([]); a.set_facecolor("none")
        for i, nm in enumerate(names):
            a.annotate(nm, (i, 0), xycoords=("data", "axes fraction"), xytext=(0, -6), textcoords="offset points",
                       ha="center", va="top", fontsize=18, color=DARK if (hi is None or i == hi) else GRAY,
                       fontweight="bold" if i == hi else "normal")
        for sp in ("top", "right", "left"):
            a.spines[sp].set_visible(False)
        a.tick_params(length=0)
    # top: the rewards, a small chart centred, its title above
    ax.text(FW / 2, FH - 0.04, "Success rate " + r"$q_k$", ha="center", va="top", fontsize=19, color=DARK)
    a = fig.add_axes([(FW / 2 - 1.1) / FW, (FH - 1.42) / FH, 2.2 / FW, 0.92 / FH])
    bars(a, q, None, top=0.78)
    # three blocks: two give probabilities, UCB picks one operator
    bw, gap, bh = g_["bw"], g_["gap"], 2.8
    specs = [("Probability matching", pm, 0, None,
              r"p_k = p_{\min} + (1 - K p_{\min})\,\dfrac{q_k}{\Sigma_j\, q_j}"),
             ("Adaptive pursuit", ap, 0, None, r"p_{\mathrm{best}} \rightarrow p_{\max}"),
             ("UCB bandit", q, int(np.argmax(q + bonus)), bonus,
              r"k^* = \arg\max_k\ \hat{q}_k + c \sqrt{\ln t / n_k}")]
    for k, (name, vals, hi, extra, eq) in enumerate(specs):
        bx = k * (bw + gap)
        ax.add_patch(FancyBboxPatch((bx, 0), bw, bh, boxstyle="round,pad=0,rounding_size=0.12", fc=PANEL,
                                    ec="none", zorder=0))
        ax.text(bx + bw / 2, bh - 0.22, name, ha="center", va="center", fontsize=19, color=DARK, fontweight="bold")
        a = fig.add_axes([(bx + 0.55) / FW, 1.12 / FH, (bw - 1.1) / FW, (bh - 1.62) / FH])
        bars(a, vals, hi, top=1.08, extra=extra)
        ax.text(bx + bw / 2, 0.4, f"${eq}$", ha="center", va="center", fontsize=19, color=DARK)
    fig.savefig(OUT / ("rule_bars.png" if bars_only else "rule_kinds.png"), transparent=True, bbox_inches=None)
    plt.close(fig)


def summary_thumbs():
    """Small pictures for the summary, each the twin of one on slide 7 (problem / approach) and what the talk
    found for it (who fits which landscape / a learned split from our LSHADE-SPACMA run)."""
    rng = np.random.default_rng(3)
    val, R = rotated_valley(theta=35, cond=40)
    INKC, MID = "#2F3A45", "#7F8E9C"
    W, H, P = 2.75, 1.3, 1.3

    def pair(name, draw_a, draw_b):
        fig = plt.figure(figsize=(W, H))
        a = fig.add_axes([0, 0, P / W, 1]); b = fig.add_axes([(W - P) / W, 0, P / W, 1])
        landscape(a, Rastrigin(), 3.2, n_levels=8, log=False, res=200); landscape(b, val, 3.0, res=200)
        draw_a(a); draw_b(b)
        fig.savefig(OUT / f"{name}.png", transparent=True, bbox_inches=None)
        plt.close(fig)

    m = -1.6 * R[:, 0]; C = R @ np.diag([1.0, 0.04]) @ R.T
    spread = rng.uniform(-2.9, 2.9, (12, 2))
    pair("sum_problem", lambda a: points(a, spread, INKC, s=22, z=8),
         lambda b: (_ellipse(b, m, 0.45 * C, MID, lw=2), points(b, m + rng.standard_normal((8, 2)) @ np.linalg.cholesky(0.1 * C).T, MID, s=18, z=8)))

    def de_pts(a):
        P_ = 0.9 * rng.standard_normal((12, 2)); points(a, P_, VERM, s=22, z=8)
        _arrow(a, P_[0], P_[0] + 0.8 * (P_[1] - P_[2]), DARK, lw=1.4, ms=8)
    pair("sum_found1", de_pts, lambda b: (_ellipse(b, 0.3 * m, 0.6 * C, BLUE, lw=2.4), b.plot(*(0.3 * m), "+", ms=9, mew=2, color=DARK)))
    # approach: evaluations per rule at the start, middle and end (as on slide 7)
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    for k, sh in enumerate([0.5, 0.25, 0.1]):
        x = 0.02 + k * 0.8                        # from the left edge, so the picture lines up in its column
        ax.add_patch(plt.Rectangle((x, H * (1 - sh)), 0.5, H * sh, color=INKC, lw=0))
        ax.add_patch(plt.Rectangle((x, 0), 0.5, H * (1 - sh), color=MID, lw=0))
    fig.savefig(OUT / "sum_approach.png", transparent=True, bbox_inches=None); plt.close(fig)
    # found: the learned split of our LSHADE-SPACMA run on the elongated landscape (slide 34)
    from spacma import run
    D, budget = 10, 30_000
    Q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((D, D)))
    sc = 1e4 ** (np.arange(D) / (D - 1))
    f = lambda x: float(np.sum(sc * (Q @ x) ** 2))
    grid = np.linspace(0, budget, 120)
    S = np.mean([np.interp(grid, h[:, 0], h[:, 1]) for h in (run(f, D, budget, sd) for sd in range(1, 6))], 0)
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])
    ax.fill_between(grid, 0, S, color=VERM, lw=0); ax.fill_between(grid, S, 1, color=BLUE, lw=0)
    ax.set_xlim(0, budget); ax.set_ylim(0, 1); ax.axis("off")
    fig.savefig(OUT / "sum_found2.png", transparent=True, bbox_inches=None); plt.close(fig)
    # found: two of EA4eig's components scored higher than all four (Biedrzycki 2026, as on its slide)
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    top = 221_912
    for k, (n_, v, c) in enumerate([("Two", 221_912, VERM), ("All four", 159_090, GRAY)]):
        x = 0.02 + k * 1.4                        # from the left edge, like the other pictures in its column
        hh = (H - 0.5) * v / top
        ax.add_patch(plt.Rectangle((x, 0.5), 1.25, hh, color=c, lw=0))
        ax.text(x + 0.625, 0.22, n_, ha="center", va="center", fontsize=24, color=DARK)
    fig.savefig(OUT / "sum_found3.png", transparent=True, bbox_inches=None); plt.close(fig)


def summary_cols():
    """Pictures for the three summary blocks, each 3.3 x 1.75 in: (1) the three directions of research, the
    combination lit; (2) allocation (LSHADE-SPACMA's share over a run) and cooperation (C from all points);
    (3) a hard BBOB function the combination solved and two components against four."""
    from matplotlib.patches import FancyBboxPatch
    W, H = 3.3, 1.75
    # 1: the three directions, as on the background slide
    fig = plt.figure(figsize=(W, H)); ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, W); ax0.set_ylim(0, H); ax0.axis("off")
    for k, t in enumerate(["New components", "Improved components", "Combination of methods"]):
        y = H - 0.05 - (k + 1) * 0.5 - k * 0.07
        on = k == 2
        ax0.add_patch(FancyBboxPatch((0.08, y), W - 0.16, 0.5, boxstyle="round,pad=0,rounding_size=0.08",
                                     fc="white" if on else "none", ec=DARK if on else PANEL_EDGE, lw=2.0 if on else 1.2))
        ax0.text(W / 2, y + 0.25, t, ha="center", va="center", fontsize=18, color=DARK if on else GRAY,
                 fontweight="bold" if on else "normal")
    fig.savefig(OUT / "sum_col1.png", transparent=True, bbox_inches=None); plt.close(fig)
    # 2: allocation and cooperation, each a small picture of its slide with its name under it
    from spacma import run
    D, budget = 10, 30_000
    Q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((D, D)))
    sc = 1e4 ** (np.arange(D) / (D - 1))
    f = lambda x: float(np.sum(sc * (Q @ x) ** 2))
    grid = np.linspace(0, budget, 120)
    S = np.mean([np.interp(grid, h[:, 0], h[:, 1]) for h in (run(f, D, budget, sd) for sd in range(1, 6))], 0)
    fig = plt.figure(figsize=(W, H)); ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, W); ax0.set_ylim(0, H); ax0.axis("off")
    P = 1.3; ys = H - P - 0.02
    a = fig.add_axes([0.12 / W, ys / H, P / W, P / H])
    a.fill_between(grid, 0, S, color=VERM, lw=0); a.fill_between(grid, S, 1, color=BLUE, lw=0)
    a.set_xlim(0, budget); a.set_ylim(0, 1); a.axis("off")
    ax0.text(0.12 + P / 2, ys - CAP_GAP, "Allocation", ha="center", va="top", fontsize=18, color=DARK)
    val, R = rotated_valley(theta=35, cond=30)
    b = fig.add_axes([(W - 0.12 - P) / W, ys / H, P / W, P / H])
    landscape(b, val, 2.6, star=True, res=200)
    rng = np.random.default_rng(3)
    pts = (rng.standard_normal((9, 2)) * [1.0, 0.12]) @ R.T - 0.5 * R[:, 0]
    points(b, pts[:5], VERM, s=22, z=8); points(b, pts[5:], BLUE, s=22, z=8)
    _ellipse(b, -1.0 * R[:, 0], R @ np.diag([0.7, 0.012]) @ R.T, BLUE, lw=2.0)
    ax0.text(W - 0.12 - P / 2, ys - CAP_GAP, "Cooperation", ha="center", va="top", fontsize=18, color=DARK)
    fig.savefig(OUT / "sum_col2.png", transparent=True, bbox_inches=None); plt.close(fig)
    # 3: f17, solved by LSHADE-SPACMA in 15 of 20 runs and by neither component; two components against four
    fig = plt.figure(figsize=(W, H)); ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, W); ax0.set_ylim(0, H); ax0.axis("off")
    a = fig.add_axes([0.12 / W, ys / H, P / W, P / H])
    _bbob_thumb(a, 17, res=140)
    ax0.text(0.12 + P / 2, ys - CAP_GAP, M("f_{17}") + " solved", ha="center", va="top", fontsize=18, color=DARK)
    x0 = W - 0.12 - P; top = 221_912
    for k, (v, c) in enumerate([(221_912, VERM), (159_090, GRAY)]):
        hh = (P - 0.05) * v / top
        ax0.add_patch(plt.Rectangle((x0 + 0.12 + k * 0.6, ys), 0.46, hh, color=c, lw=0))
    ax0.plot([x0, x0 + P], [ys, ys], color=GRAY, lw=1.2)
    ax0.text(x0 + P / 2, ys - CAP_GAP, "Two vs four", ha="center", va="top", fontsize=18, color=DARK)
    fig.savefig(OUT / "sum_col3.png", transparent=True, bbox_inches=None); plt.close(fig)


def cma_vs_iso_strip():
    """Slide 14 as snapshots of the same two runs as the GIF: a fixed circular distribution and CMA-ES on the
    elongated valley, at four generations (points, distribution and the path of the mean)."""
    from anim import _run_cma
    f, R = rotated_valley()
    x0 = -4.0 * R[:, 0] + 0.25 * R[:, 1]
    G = 26
    runs = [("Circle only", _run_cma(f, x0, 0.25, G, seed=5, popsize=10, CMA_on=0), "#5A5A5A"),   # dark enough on the valley
            ("CMA-ES", _run_cma(f, x0, 0.25, G, seed=5, popsize=10, CMA_active=False), BLUE)]
    gens = [0, 4, 9, 18]
    FW, FH, P, Gp, L = 12.0, 4.75, 2.05, 0.3, 1.85
    fig = plt.figure(figsize=(FW, FH))
    x0p = L + (FW - L - 4 * P - 3 * Gp) / 2
    for r_, (name, run, col) in enumerate(runs):
        y = FH - 0.4 - (r_ + 1) * P - r_ * 0.25
        fig.text(0.1 / FW, (y + P / 2) / FH, name, ha="left", va="center", fontsize=21, color=col, fontweight="bold")
        for k, g in enumerate(gens):
            a = fig.add_axes([(x0p + k * (P + Gp)) / FW, y / FH, P / FW, P / FH])
            landscape(a, f, 4.8, res=250)
            path = np.array([run[j][0] for j in range(g + 1)])
            a.plot(*path.T, color=DARK, lw=2.0, alpha=0.7, zorder=5)
            m, s_, C, X = run[g]
            points(a, X, col, s=16, z=8)
            _ellipse(a, m, s_ * s_ * C, col, lw=2.2, z=9)          # over the points, so small circles still show
            if r_ == 0:
                a.set_title(M(f"g = {g}"), fontsize=21, color=DARK, pad=6)
            if k < 3:
                fig.add_artist(plt.Line2D([(x0p + k * (P + Gp) + P + Gp / 2) / FW], [(y + P / 2) / FH], marker=">",
                                          ms=11, color=DARK, mec="none"))
    fig.savefig(OUT / "cma_vs_iso_strip.png", transparent=True, bbox_inches=None)
    plt.close(fig)


ARCS = []
CX0, CX1 = 7.2, 12.68                # the explanation card, the same place on every page of a method
CARD_IN = (CX0 + 0.3, CX1 - 0.3)
PAD = 0.3                                   # inner margin of a card, the same on every side


def _cycle(fig, ax0, focus, geom, names, color, draw, label, marked=()):
    """Steps on an ellipse, joined by curved arrows that run only in the gaps between the panels.
    geom = (cx, cy, Rx, Ry, angles, sizes, label_xy). With a focus, angles are relative to the focused step
    (which sits at 0 degrees, on the right) and sizes = (focused, other)."""
    from matplotlib.path import Path
    cx, cy, Rx, Ry, angles, sizes, lxy = geom
    n = len(names)
    if focus is None:
        phis, szs = list(angles), [sizes] * n
    else:
        phis = [angles[(k - focus) % n] for k in range(n)]
        szs = [sizes[0] if k == focus else sizes[1] for k in range(n)]
    pos = [(cx + Rx * np.cos(np.radians(p)), cy + Ry * np.sin(np.radians(p)), s_) for p, s_ in zip(phis, szs)]
    boxes = _wheel_panels(fig, ax0, pos, focus, cy, names, color, draw, marked)
    # nothing inside the ring. On the overview page only, what the ring repeats is said once, under it
    if focus is None and label:
        low = min(b_[1] for b_ in boxes)
        ax0.text(cx, low - 0.12, label, ha="center", va="top", fontsize=18, color=GRAY)
    pad = 0.1
    for k in range(n):
        a, b = phis[k], phis[(k + 1) % n]
        while b >= a:
            b -= 360
        th = np.radians(np.linspace(a, b, 700))
        P = np.c_[cx + Rx * np.cos(th), cy + Ry * np.sin(th)]
        free = np.array([all(not (b0 - pad < x < b2 + pad and b1 - pad < y < b3 + pad) for b0, b1, b2, b3 in boxes)
                         for x, y in P])
        runs, i = [], 0
        while i < len(free):                     # the longest stretch of the arc outside every box
            if free[i]:
                j = i
                while j + 1 < len(free) and free[j + 1]:
                    j += 1
                runs.append((i, j)); i = j + 1
            else:
                i += 1
        if not runs:
            continue
        i0, i1 = max(runs, key=lambda r: r[1] - r[0])
        seg = P[i0:i1 + 1]
        L = np.sum(np.hypot(*np.diff(seg, axis=0).T))
        ARCS.append(round(float(L), 2))
        if L > 0.35:
            ax0.add_patch(FancyArrowPatch(path=Path(seg), arrowstyle="-|>", mutation_scale=17, lw=2.0,
                                          color="#5A5A5A", shrinkA=0, shrinkB=0, joinstyle="round", zorder=2))
        else:                                    # too short for an arrow: a triangle pointing the same way
            mid = seg[len(seg) // 2]; d = seg[-1] - seg[0]
            ax0.plot(*mid, marker=(3, 0, np.degrees(np.arctan2(d[1], d[0])) - 90), ms=13, color="#5A5A5A",
                     mec="none", zorder=2)


HYB = "#4A4A4A"                      # methods that combine an ES and DE
TINTS = {BLUE: "#E6F1F8", VERM: "#FBEEE5", HYB: "#ECEFF2"}


def _card(ax0, color, heading, num=None, bottom=0.04):
    """The card behind the explanation: one plain tinted box, the heading in the method's colour. On a step page
    the heading starts with the step's number in the same circle as on the ring."""
    from matplotlib.patches import FancyBboxPatch
    y0, y1 = bottom, WFH - 0.04
    ax0.add_patch(FancyBboxPatch((CX0, y0), CX1 - CX0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.12",
                                 fc=PANEL, ec="none", zorder=0))
    x = CX0 + PAD
    if num is not None:
        _badge(ax0, x + 0.17, y1 - 0.36, num, color)
        x += 0.46
    ax0.text(x, y1 - 0.36, heading, ha="left", va="center", fontsize=19, color=color, fontweight="bold")


def _formula_box(ax0, eq, y0=3.36, h=0.86, fs=22, box=True):
    """The step's formula on a white strip. eq may be a list (one line each); a line starting with "~" is
    set as plain text (which may hold $...$ pieces). box=False sets the formula only (in a box drawn by the caller)."""
    from matplotlib.patches import FancyBboxPatch
    if box:
        ax0.add_patch(FancyBboxPatch((CX0 + PAD, y0), CX1 - CX0 - 2 * PAD, h, boxstyle="round,pad=0,rounding_size=0.08",
                                     fc="white", ec="none", zorder=1))
    lines = eq if isinstance(eq, list) else [eq]
    r = ax0.figure.canvas.get_renderer(); inv = ax0.transData.inverted()
    for i, e in enumerate(lines):
        yy = y0 + h / 2 + (len(lines) - 1 - 2 * i) * h / (2 * len(lines)) * 0.95
        t = ax0.text((CX0 + CX1) / 2, yy, e[1:] if e.startswith("~") else f"${e}$", ha="center", va="center",
                     fontsize=fs, color=DARK, zorder=2)
        bb = t.get_window_extent(r).transformed(inv)   # one size on every card: never shrunk to fit, so a formula
        if bb.height > h / len(lines) - 0.04 or bb.width > CX1 - CX0 - 2 * PAD - 0.3:   # that does not fit is reported
            print(f"FORMULA DOES NOT FIT ({bb.width:.2f} x {bb.height:.2f} in): {e}")


def _sym_rows(ax0, rows, x, y, col, dy=0.33, fs=20, rule_to=None):
    """Symbol and meaning, one per row, the meanings starting on one line; thin rules between the rows."""
    for i, (sym, txt) in enumerate(rows):
        yy = y - i * dy
        ax0.text(x, yy, sym[1:] if sym.startswith("~") else f"${sym}$", ha="left", va="center",
                 fontsize=fs if not sym.startswith("~") else 18, color=DARK, zorder=2)
        ax0.text(x + col, yy, txt, ha="left", va="center", fontsize=18, color="#4A4A4A", zorder=2)
        if rule_to and i < len(rows) - 1:
            ax0.plot([x - 0.05, rule_to], [yy - dy / 2] * 2, color=PANEL_EDGE, lw=1.0, zorder=1)


# A step card from the top: heading; the white box (formula block, then the symbol rows, the same inner margin
# above the formula and below the last row); a clear gap; the example's title close above the example.
# The gap above the title is about three times the gap below it, so the title reads as part of the example.
# Gaps by relation (inches): a figure and its caption below are closest, a title and its figure next, and a
# title and the element above it (another group) farthest.
CAP_GAP, TITLE_GAP, GROUP_GAP = 0.1, 0.16, 0.45
FBOX = (2.64, 4.30)          # the white box of a step card: 0.16 inside above the formula and below the rows
FORM = (3.42, 0.72)          # formula block (bottom, height) inside the box; fractions fit at 22 pt, never shrunk
SYM_Y, SYM_DY = 3.19, 0.27   # the symbol rows: set apart from the formula, smaller, grey and tight together
SUB_Y = 2.07                 # centre of the example's title: GROUP_GAP below the box
EX_TOP = 1.79                # top of the example area: TITLE_GAP below the title


def _legend_rows(ax0, rows, xr, y, dy=0.27):
    """What the formula's symbols mean, read as a note under it: the symbols right-aligned on one line and
    the meanings left-aligned after them, both in grey and a little smaller than the formula. The block as a
    whole is centred under the formula (xr is unused and kept for the callers)."""
    r = ax0.figure.canvas.get_renderer(); inv = ax0.transData.inverted()
    ts, tt = [], []
    for i, (sym, txt) in enumerate(rows):
        yy = y - i * dy
        ts.append(ax0.text(0, yy, sym[1:] if sym.startswith("~") else f"${sym}$", ha="right", va="center",
                           fontsize=18, color="#6A6A6A", zorder=2))
        tt.append(ax0.text(0, yy, txt, ha="left", va="center", fontsize=18, color="#6A6A6A", zorder=2))
    wid = lambda t: (lambda bb: bb.x1 - bb.x0)(t.get_window_extent(r).transformed(inv))
    ws, wt, gap = max(wid(t) for t in ts), max(wid(t) for t in tt), 0.2
    x_sym = (CX0 + CX1) / 2 - (ws + gap + wt) / 2 + ws     # right edge of the symbols
    for a_, b_ in zip(ts, tt):
        a_.set_x(x_sym); b_.set_x(x_sym + gap)


def _card_step(ax0, color, heading, eq, rows, sub, eq_fs=22, num=None):
    """The card of a step page: heading; one white box with the formula and, under it, what its symbols mean;
    then the example with its title centred over it. Every part keeps its place on every page.
    Returns the area (x0, y0, x1, y1) for the example."""
    from matplotlib.patches import FancyBboxPatch
    _card(ax0, color, heading, num, bottom=0.04 if sub else FBOX[0] - PAD)   # no example: the card ends under the box
    ax0.add_patch(FancyBboxPatch((CX0 + PAD, FBOX[0]), CX1 - CX0 - 2 * PAD, FBOX[1] - FBOX[0],
                                 boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec="none", zorder=1))
    _formula_box(ax0, eq, y0=FORM[0], h=FORM[1], fs=eq_fs, box=False)
    assert len(rows) <= 2, "two symbols at most: the rest goes to the notes"
    _legend_rows(ax0, rows, CX0 + PAD + 1.35, SYM_Y, dy=SYM_DY)
    if sub:
        ax0.text((CARD_IN[0] + CARD_IN[1]) / 2, SUB_Y, sub, ha="center", va="center", fontsize=18, color=GRAY)
    return (CARD_IN[0], 0.04 + PAD, CARD_IN[1], EX_TOP)


def _minis_in(fig, area, n, titles, gap=0.4):
    """n square panels centred in the area, each with its caption below."""
    x0, y0, x1, y1 = area
    cap = CAP_GAP + 0.28                         # room under the panels for their captions
    P = min(y1 - y0 - cap, (x1 - x0 - (n - 1) * gap) / n)
    xs = (x0 + x1) / 2 - (n * P + (n - 1) * gap) / 2
    axes = []
    for k in range(n):
        a = fig.add_axes([(xs + k * (P + gap)) / WFW, (y0 + cap) / WFH, P / WFW, P / WFH])
        a.text(0.5, -CAP_GAP / P, titles[k], transform=a.transAxes, ha="center", va="top", fontsize=18, color=DARK)
        axes.append(a)
    return axes


# (cx, cy, Rx, Ry, angles, sizes, label position): rings close to a circle (Rx / Ry about 1.15 to 1.2)
# (cx, cy, Rx, Ry, angles, sizes, unused): radii and angles searched so the gaps on each ring (ARCS) are about
# equal, the rings close to a circle (Rx / Ry <= 1.25), and each ring centred between the slide's left margin
# and the card. Nothing is written inside a ring; the overview pages say what it repeats under it.
GEOM_FIVE = (3.85, 2.62, 1.95, 1.6, [90, 18, -61, -119, 162], 0.9, None)                 # SHADE's five steps
GEOM_CMA_INTRO = (3.85, 2.8, 1.7, 2.0, [138, 42, -42, -138], 1.3, None)     # panels as large as the height allows
GEOM_CMA_STEP = (3.5, 2.45, 1.9, 1.85, [0, -104, 180, 104], (2.6, 1.0), None)
GEOM_DE_INTRO = (3.6, 2.38, 1.95, 1.62, [90, -30, -150], 1.5, None)      # the earlier, better-balanced ring
GEOM_DE_STEP = (3.3, 2.5, 2.15, 1.85, [0, -125, 125], (2.8, 1.35), None)


def cma_wheel(stage):
    """CMA-ES: the five steps of a generation on a loop ('intro'), or turned so one step is large on the right,
    with the explanation card beside it."""
    G = _cma_generation()
    f, m, sig = G[0], G[1], G[2]
    # four steps: selecting the best mu points is part of updating the mean, so it has no step of its own
    focus = {"intro": None, "sample": 0, "mean": 1, "cov": 2, "sigma": 3}[stage]
    names = [r"1 Sampling $\lambda$", r"2 Mean $m$ from best $\mu$", r"3 Covariance $C$", r"4 Step size $\sigma$"]
    STEP = [0, 2, 3, 4]                          # the drawing (and card) of each ring position
    fig = plt.figure(figsize=(WFW, WFH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, WFW); ax0.set_ylim(0, WFH); ax0.axis("off")
    _cycle(fig, ax0, focus, GEOM_CMA_INTRO if focus is None else GEOM_CMA_STEP, names, BLUE,
           lambda a, k, big: _cma_draw(a, STEP[k], big, G), "Repeated every generation")
    if focus is None:
        _card(ax0, BLUE, "One normal distribution")
        _formula_box(ax0, r"x_k \sim \mathcal{N}(m,\ \sigma^2 C)")
        P = 3.4 - 0.25 - (0.04 + PAD)
        a = fig.add_axes([(CX0 + PAD) / WFW, (0.04 + PAD) / WFH, P / WFW, P / WFH])
        _cland(a, f, m)
        S = sig ** 2 * np.array([[1.0, 0.55], [0.55, 0.75]])
        _ellipse(a, m, S, BLUE, lw=3.2)
        points(a, G[3], BLUE, s=45, z=8)
        a.plot(*m, "+", ms=22, mew=3.5, color=DARK, zorder=9)
        # sigma as on the sampling page: a dashed circle of radius 2 sigma (the size before any shape) with a
        # horizontal arrow; the solid ellipse is the shape C gives it
        from matplotlib.patches import Circle as Circ
        a.add_patch(Circ(m, 2 * sig, fill=False, ec=BLUE_SOFT, lw=2.0, ls=(0, (5, 4)), zorder=6))
        _arrow(a, m, m + np.array([2 * sig, 0]), BLUE, lw=2.6, ms=18)
        a.text(m[0] - 0.42, m[1] + 0.05, r"$m$", fontsize=22, color=DARK, ha="center", va="center",
               path_effects=_halo(), zorder=11)
        a.text(m[0] + sig, m[1] - 0.42, r"$\sigma$", fontsize=22, color=BLUE, ha="center", va="center",
               path_effects=_halo(), zorder=11)
        a.text(0.06, 0.06, r"Covariance $C$", transform=a.transAxes, fontsize=18, color=BLUE, ha="left", va="bottom",
               path_effects=_halo(), zorder=11)
        _sym_rows(ax0, [("m", "Mean"), (r"\sigma", "Step size"), ("C", "Covariance"),
                        (r"\lambda", "New points"), (r"\mu", "Points kept")], CX0 + 3.3, 2.58, 0.45, dy=0.42)
    else:
        card = {
            0: ("Sampling from the distribution",
                r"x_k = m + \sigma\, y_k,\ \ y_k \sim \mathcal{N}(0,\ C)",
                [(r"y_k", "Random step"), (r"C", "Covariance of the steps")],
                r"Example of $\sigma$ and $C$"),
            2: (r"Mean $m$, toward the best $\mu$ points",
                r"m \leftarrow {\sum}_{i=1}^{\mu}\, w_i\, x_{i:\lambda}",
                [(r"x_{i:\lambda}", r"The $i$-th best point"), (r"w_i", "Weight, larger if better")],
                r"Example of weights, $\mu = 6$"),
            3: (r"Covariance $C$, along good steps",
                r"C \leftarrow (1 - c_\mu)\, C + c_\mu {\sum}_{i}\, w_i\, y_{i:\lambda}\, y_{i:\lambda}^{\top}",
                [(r"y_{i:\lambda}", r"Step to $i$-th best, over $\sigma$"), (r"c_\mu", "Learning rate")],
                "Example of a real run, zoomed in"),
            4: (r"Step size $\sigma$, from the path of $m$",
                # the damping constant c_sigma / d_sigma is left out here and named in the notes
                r"\sigma \leftarrow \sigma\, \exp\!\left(\dfrac{\|p_\sigma\|}{\ell} - 1\right)",
                [(r"p_\sigma", "Path of the mean"),
                 (r"\ell", "Length of a random path")], "Example of a real run"),
        }[STEP[focus]]
        area = _card_step(ax0, BLUE, *card, num=focus + 1)          # every card formula at 22 pt
        _cma_extra(fig, ax0, STEP[focus], area, G)
    _check_margin(fig, f"cma_wheel_{stage}", right=CX1 - 0.12)
    _save_opaque(fig, OUT / f"cma_wheel_{stage}.png")
    plt.close(fig)


def _cma_extra(fig, ax0, focus, area, G):
    """The example under the card's rule: what sigma and C do, the weights, or a real run."""
    f, m, sig, X, order, w, best, Yb, m2, C2 = G
    x0, y0, x1, y1 = area
    if focus == 0:
        axes = _minis_in(fig, area, 3, ["Small " + r"$\sigma$", "Large " + r"$\sigma$", "Learned " + r"$C$"])
        Sv = np.linalg.eigh(C2)[1][:, 1]
        cases = [(0.45 ** 2 * np.eye(2)), (0.85 ** 2 * np.eye(2)), 0.6 ** 2 * (np.eye(2) * 0.25 + 2.2 * np.outer(Sv, Sv))]
        for a, S in zip(axes, cases):
            _cland(a, f, m); _ellipse(a, m, S, BLUE, lw=2.4); a.plot(*m, "+", ms=14, mew=2.5, color=DARK, zorder=9)
    elif focus == 2:                             # the weights as point sizes, as in the big panel
        from matplotlib.patches import Circle as Circ
        mu = len(w); xs = np.linspace(x0 + 1.3, x1 - 0.3, mu); yc = (y0 + y1) / 2 - 0.05
        for i, (xx, wi) in enumerate(zip(xs, w)):
            rr = 0.05 + 0.25 * np.sqrt(wi / w.max())
            ax0.add_patch(Circ((xx, yc), rr, color=BLUE, ec="white", lw=1.5, zorder=3))
            ax0.text(xx, yc + 0.6, M(f"{wi:.2f}"), ha="center", va="center", fontsize=18, color=DARK)
            ax0.text(xx, yc - 0.6, M(i + 1), ha="center", va="center", fontsize=18, color=DARK)
        for yy, lab in ((yc + 0.6, "Weight"), (yc - 0.6, "Rank")):   # row names in a left column
            ax0.text(x0 + 0.02, yy, lab, ha="left", va="center", fontsize=18, color=GRAY)
    elif focus == 3:
        fr, hist = _cma_real_run()
        gens = [0, 6, 20]
        axes = _minis_in(fig, area, 3, [M(f"g = {k}") for k in gens])
        for a, k in zip(axes, gens):
            mk, sk, Ck = hist[k]
            lim = 3.2 * sk * np.sqrt(np.linalg.eigvalsh(Ck).max())
            sq = type("Sq", (), {"grid": staticmethod(lambda X, Y: np.sqrt(fr.grid(X, Y)))})()
            landscape(a, sq, lim, center=tuple(mk), n_levels=12, log=False)   # sqrt keeps the shading even
            _ellipse(a, mk, sk ** 2 * Ck, BLUE, lw=2.4)
    else:
        # the first 20 generations on a linear axis, so both behaviours of the card show: sigma grows while the
        # steps point the same way (far from the optimum), then shrinks once they turn back and forth
        fr, hist = _cma_real_run(21)
        a = fig.add_axes([(x0 + 0.75) / WFW, (y0 + 0.55) / WFH, (x1 - x0 - 1.0) / WFW, (y1 - y0 - 0.6) / WFH])
        s_ = np.array([h[1] for h in hist])
        a.plot(np.arange(len(s_)), s_, color=BLUE, lw=2.6)
        k = int(np.argmax(s_))
        a.set_yticks([0, 1]); a.set_yticklabels([M("0"), M("1")])
        a.set_xticks([0, 10, 20]); a.set_xticklabels([M(0), M(10), M(20)])
        a.set_xlim(0, 20); a.set_ylim(0, s_.max() * 1.6)       # room above the peak for its label
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(labelsize=18, pad=2)
        a.set_ylabel(r"$\sigma$", fontsize=22, rotation=0, labelpad=12, va="center")
        a.set_xlabel("Generation", fontsize=18, color="#4A4A4A", labelpad=0)
        # the two behaviours named in the words of the big panel, each beside its part of the line
        a.text(k + 0.3, s_[k] + 0.1, r"Larger $\sigma$", ha="center", va="bottom", fontsize=18, color=BLUE)
        j = k + 7
        a.text(j + 0.3, s_[j] + 0.12, r"Smaller $\sigma$", ha="left", va="bottom", fontsize=18, color=BLUE)


def de_wheel(stage):
    """DE: mutation, crossover and selection on a loop ('intro'), or turned so one step is large on the right,
    with the explanation card beside it."""
    S = _de_setup()
    f, pop, xi, r1, r2, r3, v, u = S
    focus = {"intro": None, "mut": 0, "cx": 1, "sel": 2}[stage]
    names = ["1 Mutation", "2 Crossover", "3 Selection"]
    fig = plt.figure(figsize=(WFW, WFH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, WFW); ax0.set_ylim(0, WFH); ax0.axis("off")
    _cycle(fig, ax0, focus, GEOM_DE_INTRO if focus is None else GEOM_DE_STEP, names, VERM,
           lambda a, k, big: _de_draw(a, k, big, S, 1.0 if big else (0.6 if focus is None else 0.5)),
           "Repeated for each point, every generation")
    if focus is None:
        _card(ax0, VERM, r"A population of $N$ points")
        _formula_box(ax0, r"x_1,\ x_2,\ \dots,\ x_N")
        P = 3.4 - 0.25 - (0.04 + PAD)
        a = fig.add_axes([(CX0 + PAD) / WFW, (0.04 + PAD) / WFH, P / WFW, P / WFH])
        landscape(a, f, 4.0, n_levels=10, log=False)
        points(a, pop, VERM_SOFT, s=60, z=6, alpha=0.9)
        a.plot(*xi, "o", ms=15, color="#3A3A3A", mec="white", mew=2, zorder=9)
        a.text(xi[0] - 0.1, xi[1] + 0.5, r"$x_i$", fontsize=22, color=DARK, ha="center", path_effects=_halo(), zorder=11)
        # the mutant and the trial point of x_i, in the marks the ring uses, so every symbol of the key is drawn
        a.plot(*v, "o", ms=14, mfc="white", mec=VERM, mew=2.8, zorder=9)
        a.plot(*u, "s", ms=14, color=VERM, mec="white", mew=2, zorder=9)
        for p_, t in ((v, r"$v$"), (u, r"$u$")):
            a.text(p_[0], p_[1] - 0.6, t, fontsize=22, color=DARK, ha="center", va="center",
                   path_effects=_halo(), zorder=11)
        _sym_rows(ax0, [("x_i", "Current"), ("v", "Mutant"), ("u", "Trial")], CX0 + 3.6, 2.3, 0.5, dy=0.5)
        mk = CX0 + 3.38                          # the marks the wheel uses for each symbol
        ax0.plot(mk, 2.3, "o", ms=13, color="#3A3A3A", mec="white", mew=2, zorder=9)
        ax0.plot(mk, 1.8, "o", ms=12, mfc="white", mec=VERM, mew=2.6, zorder=9)
        ax0.plot(mk, 1.3, "s", ms=12, color=VERM, mec="white", mew=2, zorder=9)
    else:
        card = {
            0: ("A scaled difference of two points",
                r"v = x_{r1} + F\,(x_{r2} - x_{r3})",
                [(r"~$x_{r1},\ x_{r2},\ x_{r3}$", "Random other points"), ("F", "Scale factor, 0.8 here")],
                "Example of spread and step size"),
            1: (r"Coordinates from $v$ or $x_i$",
                r"u_j = v_j\ \ \mathrm{if}\ r_j < CR,\ \ \mathrm{else}\ x_{i,j}",
                [(r"r_j", r"Random number in $[0,\,1]$"), (r"CR", "Crossover rate")],
                r"Example of six coordinates, $CR = 0.6$"),
            2: (r"The better of $u$ and $x_i$",
                r"x_i \leftarrow u\ \ \mathrm{if}\ \ f(u) \leq f(x_i)",
                [(r"u", "Trial point from step 2"), (r"f", "Objective value")],
                r"Example of a better and a worse $u$"),
        }[focus]
        area = _card_step(ax0, VERM, *card, num=focus + 1)
        _de_extra(fig, ax0, focus, area, S)
    _check_margin(fig, f"de_wheel_{stage}", right=CX1 - 0.12)
    _save_opaque(fig, OUT / f"de_wheel_{stage}.png")
    plt.close(fig)


def _de_extra(fig, ax0, focus, area, S):
    f = S[0]

    x0, y0, x1, y1 = area
    if focus == 0:
        # the big panel's picture at two spreads, the same scale: the population (light), the difference x_r3 -> x_r2 (black) and the same difference times F added to x_r1 (orange).
        # Wide panels, so the picture is as large as the card allows.
        from matplotlib.patches import Circle as Circ
        rng = np.random.default_rng(2); F = 0.8
        c2 = f.c + np.array([-0.4, 0.2])
        cases = [("Spread out", np.c_[rng.uniform(-3.4, 3.4, 14), rng.uniform(-1.7, 1.7, 14)], np.zeros(2), 2.6,
                  np.array([-2.9, -1.2]), np.array([3.0, 1.5]), np.array([1.4, -1.6])),
                 ("Gathered", c2 + 0.5 * rng.standard_normal((14, 2)), c2, 0.95,
                  c2 + np.array([-0.75, -0.45]), c2 + np.array([0.7, 0.55]), c2 + np.array([0.05, -0.55]))]
        cap = CAP_GAP + 0.28
        Ph = y1 - y0 - cap; gap_ = 0.35; Pw = (x1 - x0 - gap_) / 2
        for k, (name, pop, cen, rad, a1, a2, a3) in enumerate(cases):
            ax_x = x0 + k * (Pw + gap_)
            a = fig.add_axes([ax_x / WFW, (y0 + cap) / WFH, Pw / WFW, Ph / WFH])
            hy = 4.0 * Ph / Pw
            landscape(a, f, 4.0, n_levels=8, log=False, star=False)
            a.set_xlim(-4.0, 4.0); a.set_ylim(-hy, hy); a.set_aspect("auto")
            points(a, pop, VERM_SOFT, s=24, z=6, alpha=0.9)
            vv = a1 + F * (a2 - a3)
            points(a, np.vstack([a1, a2, a3]), VERM, s=50, z=7)
            _arrow(a, a3, a2, DARK, lw=2.0, ms=13); _arrow(a, a1, vv, VERM, lw=2.6, ms=15)
            a.plot(*vv, "o", ms=10, mfc="white", mec=VERM, mew=2.2, zorder=9)
            a.text(0.5, -CAP_GAP / Ph, name, transform=a.transAxes, ha="center", va="top", fontsize=18, color=DARK)
    elif focus == 1:
        # each coordinate's random number r_j as a bar against the line CR: below the line the coordinate of u
        # comes from v (orange), above it from x_i (dark). The u row underneath shows the result, named in its cells
        from matplotlib.patches import Rectangle as Rc
        r = [0.31, 0.82, 0.12, 0.95, 0.44, 0.67]; CRv = 0.6; take = [x < CRv for x in r]
        XI = "#3A3A3A"; cw, gx = 0.47, 0.19
        gx0 = x0 + 0.62
        xs_ = [gx0 + j * (cw + gx) for j in range(6)]
        yu, hu = y0 + 0.02, 0.34                 # the u row
        yn = yu + hu + 0.17                      # the numbers
        yb, hb = yn + 0.16, 0.8                  # the bars: base and height of r = 1
        for j, (xx, rj, t) in enumerate(zip(xs_, r, take)):
            ax0.add_patch(Rc((xx, yb), cw, hb * rj, color=VERM if t else "#A3ABB3", lw=0, zorder=2))   # light, so the CR line shows
            ax0.text(xx + cw / 2, yn, M(f"{rj:.2f}"), ha="center", va="center", fontsize=18,
                     color=VERM if t else XI)
            ax0.add_patch(Rc((xx, yu), cw, hu, color=VERM if t else XI, lw=0, zorder=2))
            ax0.text(xx + cw / 2, yu + hu / 2, r"$v$" if t else r"$x_i$", ha="center", va="center", fontsize=18,
                     color="white", zorder=3)
        xl = xs_[-1] + cw + 0.05
        ax0.plot([gx0 - 0.08, xl], [yb + hb * CRv] * 2, color=DARK, lw=1.6, ls=(0, (4, 3)), zorder=3)
        ax0.text(xl + 0.04, yb + hb * CRv, r"$CR$", ha="left", va="center", fontsize=18, color=DARK)
        ax0.text(gx0 - 0.15, yb + hb * 0.4, r"$r_j$", ha="right", va="center", fontsize=20, color=DARK)
        ax0.text(gx0 - 0.15, yu + hu / 2, r"$u$", ha="right", va="center", fontsize=20, color=DARK)
    else:
        cases = [(r"Better $u$", np.array([-2.3, 1.7]), np.array([-0.3, 0.2]), True),
                 (r"Worse $u$", np.array([0.2, -1.6]), np.array([2.2, 2.0]), False)]   # clear of the edge
        axes = _minis_in(fig, area, 2, [c[0] for c in cases], gap=0.8)
        for a, (_, xi, u, win) in zip(axes, cases):
            landscape(a, f, 4.0, n_levels=10, log=False)
            if win:
                _arrow(a, xi, u, DARK, lw=2, ms=14)
                a.plot(*xi, "o", ms=10, color=LIGHT, mec="white", mew=1.5, zorder=9)
                a.plot(*u, "s", ms=10, color=VERM, mec="white", mew=1.5, zorder=9)
            else:
                a.plot(*u, "s", ms=10, color="white", alpha=0.7, mec=VERM, mew=1.5, zorder=9)
                a.plot(*u, "x", ms=14, color=DARK, mew=2.5, zorder=10)
                a.plot(*xi, "o", ms=10, color="#3A3A3A", mec="white", mew=1.5, zorder=9)


def shade_wheel():
    """SHADE = DE's ring with a memory of F and CR: the new and changed steps are framed."""
    S = _de_setup()
    names = ["1 $F$, $CR$ sampling", "2 Mutation", "3 Crossover", "4 Selection", "5 Memory update"]
    fig = plt.figure(figsize=(WFW, WFH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, WFW); ax0.set_ylim(0, WFH); ax0.axis("off")
    xs = np.linspace(0, 1, 300)

    def draw(a, k, big):
        if k in (1, 2, 3):
            _de_draw(a, k - 1, False, S, 0.6)
            return
        a.set_facecolor(PANEL); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(PANEL_EDGE)
        if k == 0:                               # a Cauchy curve around the chosen slot, with draws on it
            pdf = 1 / (1 + ((xs - 0.6) / 0.1) ** 2)
            a.fill_between(xs, pdf * 0.75 + 0.12, 0.12, color=VERM_SOFT, lw=0)
            a.plot(xs, pdf * 0.75 + 0.12, color=VERM, lw=2)
            for v in (0.5, 0.63, 0.9):
                a.plot(v, 0.12, "o", ms=7, color=DARK, mec="white", mew=1, zorder=5)
        else:                                    # the memory slots, the next one written with the new mean
            vals = [0.50, 0.62, 0.71, 0.55, 0.66]
            for j, v in enumerate(vals):
                x = 0.1 + j * 0.17
                a.add_patch(plt.Rectangle((x, 0.1), 0.13, 0.62 * v, color=VERM if j == 3 else LIGHT, lw=0))
            a.annotate("", xy=(0.1 + 3 * 0.17 + 0.065, 0.1 + 0.62 * 0.55 + 0.04), xytext=(0.1 + 3 * 0.17 + 0.065, 0.92),
                       arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.8, mutation_scale=12))
        a.set_xlim(0, 1); a.set_ylim(0, 1)

    _cycle(fig, ax0, None, GEOM_FIVE, names, VERM, draw, "Repeated every generation", marked=(0, 1, 4))
    # two parallel sections, each headed by the numbers of the steps it explains: (1, 5) the memory, (2) mutation
    from matplotlib.patches import FancyBboxPatch
    for y0_, y1_ in ((2.16, WFH - 0.04), (0.04, 1.98)):      # two cards, one per section, 0.18 apart
        ax0.add_patch(FancyBboxPatch((CX0, y0_), CX1 - CX0, y1_ - y0_, boxstyle="round,pad=0,rounding_size=0.12",
                                     fc=PANEL, ec="none", zorder=0))

    def head(y, nums, title):
        x = CX0 + PAD + 0.17
        for n_ in nums:
            _badge(ax0, x, y, n_, VERM, r=0.15); x += 0.37
        ax0.text(x - 0.1, y, title, ha="left", va="center", fontsize=19, color=VERM, fontweight="bold")

    def wbox(y0_, y1_):
        ax0.add_patch(FancyBboxPatch((CX0 + PAD, y0_), CX1 - CX0 - 2 * PAD, y1_ - y0_,
                                     boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec="none", zorder=1))
    # (1, 5) the memory, shown on CR alone: draw around slot r, write the mean of the successful draws to slot t
    head(WFH - 0.4, (1, 5), r"Parameter control by a memory")   # the design choice of the background
    bx0, bx1, by0, by1 = CX0 + PAD, CX1 - PAD, 2.62, 4.3
    wbox(by0, by1)
    MCR = [0.50, 0.84, 0.71, 0.62, 0.78]; r, t_ = 1, 2; new_t = 0.85
    cw, ch, gap = 0.6, 0.32, 0.06
    gx0 = (bx0 + bx1) / 2 - (5 * cw + 4 * gap) / 2 + 0.3
    yy = by1 - 0.4 - ch                          # the r and t marks sit above the cells
    ax0.text(gx0 - 0.15, yy + ch / 2, r"$M_{CR}$", ha="right", va="center", fontsize=20, color=DARK, zorder=3)
    X = lambda k: gx0 + k * (cw + gap)
    for k, v in enumerate(MCR):
        if k == r:
            fc, ec, tc, txt = VERM, "none", "white", v
        elif k == t_:
            fc, ec, tc, txt = "white", VERM, VERM, new_t
        else:
            fc, ec, tc, txt = PANEL, PANEL_EDGE, DARK, v
        ax0.add_patch(plt.Rectangle((X(k), yy), cw, ch, fc=fc, ec=ec, lw=2 if k == t_ else 1, zorder=2))
        ax0.text(X(k) + cw / 2, yy + ch / 2, M(f"{txt:.2f}"), ha="center", va="center", fontsize=18, color=tc, zorder=3)
    for k, lab in ((r, r"$r$"), (t_, r"$t$")):
        ax0.text(X(k) + cw / 2, yy + ch + 0.04, lab, ha="center", va="bottom", fontsize=20, color=VERM, zorder=3)
    base, sc, hc = by0 + 0.16, 4.4, 0.36        # low enough to leave the arrows room
    mu = MCR[r]; xc0 = (bx0 + bx1) / 2 + 0.15
    xs_ = np.linspace(mu - 0.3, mu + 0.3, 200)
    px = xc0 + (xs_ - mu) * sc
    ax0.fill_between(px, base, base + hc * np.exp(-0.5 * ((xs_ - mu) / 0.1) ** 2), color=VERM_SOFT, lw=0, zorder=2)
    ax0.plot([px[0], px[-1]], [base, base], color=GRAY, lw=1.2, zorder=3)
    for v, ok in [(0.66, False), (0.75, True), (0.82, True), (0.89, False), (0.95, True), (0.99, False)]:
        x_ = xc0 + (v - mu) * sc
        if ok:
            ax0.plot(x_, base, "o", ms=11, color=VERM, mec="white", mew=1.2, zorder=4)
        else:
            ax0.plot(x_, base, "o", ms=10, mfc="white", mec=GRAY, mew=1.5, zorder=4)
    ax0.text(px[0] - 0.1, base, r"$CR_i$", ha="right", va="center", fontsize=18, color=DARK, zorder=3)
    ytop = base + hc
    ax0.add_patch(FancyArrowPatch((X(r) + cw / 2, yy - 0.06), (xc0 - 0.45, ytop - 0.04), arrowstyle="-|>",
                                  mutation_scale=16, color=DARK, lw=1.8, zorder=4, connectionstyle="arc3,rad=0.2"))
    ax0.add_patch(FancyArrowPatch((xc0 + 0.45, ytop - 0.04), (X(t_) + cw / 2 + 0.1, yy - 0.06), arrowstyle="-|>",
                                  mutation_scale=16, color=VERM, lw=1.8, zorder=4, connectionstyle="arc3,rad=0.2"))
    ym = (yy - 0.06 + ytop) / 2
    ax0.text(bx0 + 0.2, ym, r"Draw $CR_i$", ha="left", va="center", fontsize=18, color=DARK, zorder=4)
    ax0.text(bx1 - 1.3, ym, "Mean of", ha="left", va="center", fontsize=18, color=DARK, zorder=4)
    ax0.plot(bx1 - 0.25, ym, "o", ms=11, color=VERM, mec="white", mew=1.2, zorder=4)
    # a small key under the box: the two marks of the draws (M_F, drawn from a Cauchy curve, is in the notes)
    rr_ = fig.canvas.get_renderer(); inv_ = ax0.transData.inverted(); yk = by0 - 0.24; items = []; x = 0.0
    for filled, t in ((True, "Improved"), (False, "Not improved")):
        mk = (ax0.plot(x, yk, "o", ms=11, color=VERM, mec="white", mew=1.2, zorder=4)[0] if filled else
              ax0.plot(x, yk, "o", ms=10, mfc="white", mec=GRAY, mew=1.5, zorder=4)[0])
        tt = ax0.text(x + 0.17, yk, t, ha="left", va="center", fontsize=18, color="#4A4A4A")
        x = tt.get_window_extent(rr_).transformed(inv_).x1 + 0.4
        items.append((mk, tt))
    dx = (bx0 + bx1) / 2 - (x - 0.4) / 2
    for mk, tt in items:
        mk.set_xdata([v + dx for v in mk.get_xdata()]); tt.set_x(tt.get_position()[0] + dx)
    # (2) the changed mutation: a small picture beside the formula, in the same form as the card above
    head(1.98 - 0.36, (2,), "Mutation toward a top point")   # the same place in its card as the heading above
    Pm = 1.05; mx0, my0 = CX0 + PAD, 0.28
    am = fig.add_axes([mx0 / WFW, my0 / WFH, Pm / WFW, Pm / WFH])
    fv, _ = rotated_valley(theta=35, cond=8)
    landscape(am, fv, 3.0, n_levels=7, star=False)          # a plain bowl: no rings that look like points
    xi_, pb = np.array([-2.3, -1.9]), np.array([1.7, 1.6])
    mid = xi_ + 0.55 * (pb - xi_); vv = mid + np.array([1.0, -1.1])
    _arrow(am, xi_, mid, VERM, lw=2.0, ms=11)     # both added steps in orange, as the step to v on the DE pages
    _arrow(am, mid, vv, VERM, lw=2.0, ms=11)
    am.plot(*xi_, "o", ms=9, color="#3A3A3A", mec="white", mew=1.3, zorder=9)
    am.plot(*pb, "*", ms=16, color=DARK, mec="white", mew=1.0, zorder=9)    # the top point, as on the other figures
    am.plot(*vv, "o", ms=9, mfc="white", mec=VERM, mew=2.2, zorder=9)
    wbox(my0, my0 + Pm)
    fx = mx0 + Pm + 0.2
    ax0.add_patch(FancyBboxPatch((mx0 + Pm + 0.12, my0), CX1 - PAD - (mx0 + Pm + 0.12), Pm,
                                 boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec="none", zorder=1))
    ax0.text(fx + 0.1, my0 + Pm * 0.7, r"$v = x_i + F_i\,(x_{\mathrm{pbest}} - x_i)$", ha="left", va="center",
             fontsize=19, color=DARK, zorder=2)
    ax0.text(fx + 0.55, my0 + Pm * 0.3, r"$+\ F_i\,(x_{r1} - x_{r2})$", ha="left", va="center", fontsize=19,
             color=DARK, zorder=2)
    _check_margin(fig, "shade_wheel", right=CX1 - 0.12)
    _save_opaque(fig, OUT / "shade_wheel.png")
    plt.close(fig)


# ── LSHADE-SPACMA and EA4eig on the same template (2026-11-27) ───────────────


def _spacma_setup():
    """One illustrative generation of LSHADE-SPACMA on the DE landscape (not a run)."""
    f = _Trend()
    rng = np.random.default_rng(7)
    pop = f.c + np.array([-1.2, 0.9]) + 1.25 * rng.standard_normal((16, 2))
    to_de = rng.random(16) < 0.6                     # FCP = 0.6
    fit = np.array([f(p) for p in pop])
    best = pop[np.argsort(fit)[:8]]
    m = best.mean(0); C = np.cov(best.T) + 0.05 * np.eye(2)
    pb = best[0]
    trials = []
    for i in np.where(to_de)[0]:
        r1, r2 = rng.choice(16, 2, replace=False)
        trials.append((pop[i], pop[i] + 0.5 * (pb - pop[i]) + 0.5 * (pop[r1] - pop[r2])))
    samples = m + rng.standard_normal((int((~to_de).sum()), 2)) @ np.linalg.cholesky(C).T
    return f, pop, to_de, fit, best, m, C, trials, samples


def _spacma_draw(a, k, big, S):
    f, pop, to_de, fit, best, m, C, trials, samples = S
    sc = 1.0 if big else 0.55
    lab = dict(fontsize=20, path_effects=_halo(), zorder=11)
    if k == 3:                                       # update FCP: the two improvements and the new share
        a.set_facecolor(PANEL); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(PANEL_EDGE)
        a.bar([0.3, 0.7], [0.75, 0.25], width=0.28, color=[VERM, BLUE], bottom=0.12)
        if big:
            a.text(0.3, 0.9, r"$\Delta_1$", ha="center", va="bottom", **lab)
            a.text(0.7, 0.4, r"$\Delta_2$", ha="center", va="bottom", **lab)
        a.set_xlim(0, 1); a.set_ylim(0, 1.1)
        return
    landscape(a, f, 4.0, n_levels=10, log=False)
    col = np.where(to_de, VERM, BLUE)
    if k == 0:                                       # assign each point to a method
        points(a, pop[to_de], VERM, s=70 * sc, z=8); points(a, pop[~to_de], BLUE, s=70 * sc, z=8)
    elif k == 1:                                     # generate: L-SHADE trials and CMA-ES samples
        points(a, pop, LIGHT, s=40 * sc, z=6)
        for p0, p1 in (trials[:4] if big else trials):
            _arrow(a, p0, p1, VERM, lw=2.2 * sc, ms=14 * sc)
        _ellipse(a, m, C, BLUE, lw=2.6 * sc)
        points(a, samples, BLUE, s=60 * sc, z=8)
        if big:
            a.plot(*m, "+", ms=18, mew=3, color=DARK, zorder=9)
    elif k == 2:                                     # keep the better of parent and new point
        new = np.vstack([t[1] for t in trials] + [samples])
        keep = np.argsort([f(p) for p in new])[:7]
        points(a, pop, LIGHT, s=40 * sc, z=6)
        for j in keep:
            a.plot(*new[j], "s", ms=9 * sc + 2, color=VERM if j < len(trials) else BLUE, mec="white", mew=1, zorder=8)
    else:                                            # shrink: the worst points leave
        o = np.argsort(fit)
        points(a, pop[o[:11]], DARK, s=50 * sc, z=8)
        for p in pop[o[11:]]:
            a.plot(*p, "x", ms=10 * sc + 3, mew=2 * sc + 0.5, color=GRAY, zorder=8)


EA4 = [("CoBiDE", VERM_SOFT), ("IDEbd", VERM), ("CMA-ES", BLUE), ("jSO", "#6E3510")]


def _ea4_draw(a, k, big, counts=(3, 9, 4, 6)):
    from matplotlib.patches import Wedge
    sc = 1.0 if big else 0.55
    lab = dict(fontsize=18, path_effects=_halo(), zorder=11)
    if k == 1:                                       # the chosen algorithm runs a generation
        f = _Trend(); rng = np.random.default_rng(3)
        landscape(a, f, 4.0, n_levels=10, log=False)
        P = f.c + 1.6 * rng.standard_normal((12, 2))
        points(a, P, LIGHT, s=45 * sc, z=6)
        for p in P[:6]:
            _arrow(a, p, p + 0.45 * (f.c - p) + 0.4 * rng.standard_normal(2), VERM, lw=2.2 * sc, ms=14 * sc)
        if big:
            a.text(0.05, 0.95, "IDEbd this generation", transform=a.transAxes, color=VERM, ha="left", va="top", **lab)
        return
    a.set_facecolor(PANEL); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color(PANEL_EDGE)
    if k == 0:                                       # the roulette
        tot = sum(counts); a0 = 90 + 180 * counts[1] / tot
        order = [1, 3, 2, 0]
        for j in order:
            a1 = a0 - 360 * counts[j] / tot
            a.add_patch(Wedge((0, 0), 0.82, a1, a0, fc=EA4[j][1], ec="white", lw=2 * sc + 0.5))
            a0 = a1
        a.add_patch(plt.Polygon([[0, 0.84], [-0.09, 1.0], [0.09, 1.0]], color=DARK))
        a.set_xlim(-1.05, 1.05); a.set_ylim(-1.0, 1.1); a.set_aspect("equal")
        return
    c = np.array(counts, float)
    if k == 2:                                       # successes are added to the chosen one's count
        a.bar(range(4), c, color=[e[1] for e in EA4], width=0.62)
        from matplotlib.colors import to_rgba
        a.bar(1, 4, bottom=c[1], color=to_rgba(VERM, 0.15), edgecolor=VERM, hatch="//", width=0.62, lw=0)   # no outline
        a.set_ylim(0, 16)
        if big:
            a.text(1, c[1] + 4.3, "+4", ha="center", va="bottom", fontsize=20, color=VERM)
    else:                                            # a share below 1/20 resets every count to 2
        c = np.array([3, 30, 1, 14], float)
        a.bar(range(4), c / c.sum(), color=[e[1] for e in EA4], width=0.62)
        a.axhline(1 / 20, color=DARK, lw=1.6, ls=(0, (3, 3)))
        a.set_ylim(0, 0.75)
        if big:
            a.text(4.65, 1 / 20 + 0.015, r"$1/20$", ha="right", va="bottom", fontsize=20, color=DARK)
            a.text(2, 1 / 20 + 0.03, "Too\nrare", ha="center", va="bottom", fontsize=18, color=BLUE, linespacing=1.0,
                   path_effects=_halo())
    a.set_xlim(-0.6, 3.6 if k == 2 else 4.7)


def _ea4_sim(G=160, seed=2):
    """The success-count rule with made-up success rates (an illustration, not EA4eig's components)."""
    rng = np.random.default_rng(seed)
    rate = np.array([0.12, 0.3, 0.07, 0.22]); N = 20
    s = np.full(4, 2.0); P, resets = [], []
    for g in range(G):
        p = s / s.sum(); P.append(p.copy())
        h = rng.choice(4, p=p)
        s[h] += rng.binomial(N, rate[h])
        if (s / s.sum()).min() < 1 / 20:
            s[:] = 2.0; resets.append(g)
    return np.array(P), resets


def _canvas():
    fig = plt.figure(figsize=(WFW, WFH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, WFW); ax0.set_ylim(0, WFH); ax0.axis("off")
    return fig, ax0


def _save_page(fig, name):
    _check_margin(fig, name, right=CX1 - 0.12)
    _save_opaque(fig, OUT / f"{name}.png")
    plt.close(fig)


def spacma_page(stage):
    """LSHADE-SPACMA. 'intro': the population coloured by the method each point goes to; 'fcp': the points
    that improved and each method's total improvement, beside the FCP rule."""
    S = _spacma_setup()
    f, pop, to_de, fit, best, m, C, trials, samples = S
    fig, ax0 = _canvas()
    if stage == "intro":
        # left: the population, the key in one row under it
        P = 3.55; xl = (0.65 + 7.05) / 2 - P / 2; yl = 0.92
        a = fig.add_axes([xl / WFW, yl / WFH, P / WFW, P / WFH])
        landscape(a, f, 4.0, n_levels=10, log=False)
        # L-SHADE's points are members of the population; CMA-ES's are new points drawn from N(m, C), so they
        # lie in its ellipse (two standard deviations), drawn over the points so no point hides its outline
        # the samples drawn inside the outline (two standard deviations), so none sits on the line; the outline is
        # a solid line with a white halo above the points, which reads as one ellipse at any size
        Lc = np.linalg.cholesky(C); rng_ = np.random.default_rng(11); inside = []
        while len(inside) < len(samples):              # as many samples as the generation has, none on the outline
            z = rng_.standard_normal(2)
            if np.linalg.norm(z) < 1.6:
                inside.append(m + Lc @ z)
        inside = np.array(inside)
        points(a, pop[to_de], VERM, s=70, z=8); points(a, inside, BLUE, s=70, z=8)
        import matplotlib.patheffects as pe_
        w_, V_ = np.linalg.eigh(C)
        a.add_patch(Ellipse(m, 4 * np.sqrt(w_[1]), 4 * np.sqrt(w_[0]), angle=np.degrees(np.arctan2(V_[1, 1], V_[0, 1])),
                            fill=False, ec=BLUE, lw=2.4, zorder=9,
                            path_effects=[pe_.Stroke(linewidth=5, foreground="white"), pe_.Normal()]))
        ax0.text(xl + P / 2, yl + P + TITLE_GAP, r"Points of one generation, $\mathrm{FCP} = 0.6$", ha="center",
                 va="bottom", fontsize=19, color=DARK)
        r_ = fig.canvas.get_renderer(); inv = ax0.transData.inverted()
        # the key under the figure in two short rows, each centred
        for row, entries in enumerate(((("o", VERM, "To L-SHADE"), ("o", BLUE, "To CMA-ES")),
                                       (("--", BLUE, "CMA-ES distribution"),))):
            yk = yl - CAP_GAP - 0.17 - row * 0.34; items = []; x = 0.0
            for kind, c, t in entries:
                mk = (ax0.plot(x + 0.1, yk, "o", ms=12, color=c, mec="white", mew=1.5)[0] if kind == "o" else
                      ax0.plot([x - 0.05, x + 0.27], [yk, yk], color=c, lw=2.4)[0])
                tt = ax0.text(x + 0.36, yk, t, ha="left", va="center", fontsize=18, color="#4A4A4A")
                x = tt.get_window_extent(r_).transformed(inv).x1 + 0.4
                items.append((mk, tt))
            dx = xl + P / 2 - (x - 0.4) / 2
            for mk, tt in items:
                mk.set_xdata([v + dx for v in mk.get_xdata()]); tt.set_x(tt.get_position()[0] + dx)
        # right: the share as a split bar in the white box, then what each method makes
        area = _card_step(ax0, HYB, "One population, two methods", "~",          # the split bar takes the formula's place
                          [(r"\mathrm{FCP}", "L-SHADE’s share of points"),
                           (r"N", "Points, shrinking as in L-SHADE")],
                          "Example of new points of each method")
        bx0, bx1 = CX0 + PAD + 0.25, CX1 - PAD - 0.25; yb_, hb_ = FORM[0] + 0.1, 0.42
        cut = bx0 + 0.6 * (bx1 - bx0)
        ax0.add_patch(plt.Rectangle((bx0, yb_), cut - bx0, hb_, color=VERM, lw=0, zorder=2))
        ax0.add_patch(plt.Rectangle((cut, yb_), bx1 - cut, hb_, color=BLUE, lw=0, zorder=2))
        ax0.text((bx0 + cut) / 2, yb_ + hb_ / 2, r"L-SHADE  $0.6$", ha="center", va="center", fontsize=18,
                 color="white", fontweight="bold", zorder=3)
        ax0.text((cut + bx1) / 2, yb_ + hb_ / 2, r"CMA-ES  $0.4$", ha="center", va="center", fontsize=18, color="white",
                 fontweight="bold", zorder=3)
        x0, y0, x1, y1 = area
        cap = CAP_GAP + 0.28; gap_ = 0.35
        Pw = (x1 - x0 - gap_) / 2; Ph = y1 - y0 - cap
        for k, de in enumerate((True, False)):
            a = fig.add_axes([(x0 + k * (Pw + gap_)) / WFW, (y0 + cap) / WFH, Pw / WFW, Ph / WFH])
            hy = 3.2; hx = hy * Pw / Ph
            landscape(a, f, hx, n_levels=9, log=False)
            a.set_xlim(-hx, hx); a.set_ylim(-hy, hy); a.set_aspect("auto")
            points(a, pop, LIGHT, s=16, z=6)
            if de:
                for p0, p1 in trials[:4]:
                    _arrow(a, p0, p1, VERM, lw=2.2, ms=13)
            else:
                _ellipse(a, m, C, BLUE, lw=2.2); points(a, samples, BLUE, s=26, z=8)
            a.text(0.5, -CAP_GAP / Ph, "From L-SHADE" if de else "From CMA-ES", transform=a.transAxes,
                   ha="center", va="top", fontsize=18, color=DARK)
    else:
        new = [(t[1], True) for t in trials] + [(p, False) for p in samples]
        gain = []
        for p, de in new:                            # gain over the parent's value, illustrative
            gain.append(max(0.0, np.median(fit) - f(p)))
        # the title's top on the card's top, TITLE_GAP above the map; the caption under the map ends at the card's
        # bottom; the bars stand on the map's bottom line and their title sits on the map title's line
        ym = 0.04 + 0.27 + CAP_GAP; P = WFH - 0.04 - 0.27 - TITLE_GAP - ym
        a = fig.add_axes([0.75 / WFW, ym / WFH, P / WFW, P / WFH])
        landscape(a, f, 4.0, n_levels=10, log=False)   # only the new points that improved, nothing unlabelled
        order = np.argsort(gain)[::-1]                # large squares first, so the small ones stay visible on top
        for z_, i in enumerate(order):
            (p, de), g = new[i], gain[i]
            if g > 0:                                # circles: in DE the square is the trial point u
                a.plot(*p, "o", ms=9 + 11 * np.sqrt(g / max(gain)), color=VERM if de else BLUE, mec="white",
                       mew=1.8, zorder=8 + 0.01 * z_)
        ax0.text(0.75 + P / 2, WFH - 0.04, "Example of improved new points", ha="center", va="top", fontsize=19,
                 color=DARK)
        ax0.text(0.75 + P / 2, ym - CAP_GAP, "Size = improvement", ha="center", va="top", fontsize=18, color=GRAY)   # below
        xa = 0.75 + P + 0.15; bxl = 5.55
        ax0.add_patch(FancyArrowPatch((xa, ym + P * 0.4), (bxl - 0.1, ym + P * 0.4), arrowstyle="-|>",
                                      mutation_scale=20, color=DARK, lw=2.2))   # between the two, at the bars' middle
        b = fig.add_axes([bxl / WFW, ym / WFH, 1.4 / WFW, P / WFH])
        b.bar([0, 1], [3, 1], color=[VERM, BLUE], width=0.6)
        b.set_xticks([0, 1]); b.set_xticklabels([r"$\Delta_1$", r"$\Delta_2$"], fontsize=22)
        b.set_yticks([]); b.set_ylim(0, 3.45); b.set_xlim(-0.6, 1.6); b.tick_params(length=0)
        for sp in ("top", "right", "left"):
            b.spines[sp].set_visible(False)
        for i, v in enumerate([3, 1]):
            b.text(i, v + 0.08, M(v), ha="center", va="bottom", fontsize=20, color=DARK)
        ax0.text(bxl + 0.7, WFH - 0.04, "Total\nimprovement", ha="center", va="top", fontsize=19, color=DARK,
                 linespacing=1.0)                    # two lines: one would run into the card
        area = _card_step(ax0, HYB, "FCP update by the improvements",
                          r"\mathrm{FCP} \leftarrow 0.8\, \mathrm{FCP} + 0.2\, \dfrac{\Delta_1}{\Delta_1 + \Delta_2}",
                          [(r"\Delta_1", "Improvement by L-SHADE"), (r"\Delta_2", "Improvement by CMA-ES")],
                          r"Example of $\Delta_1 = 3$ and $\Delta_2 = 1$")
        x0, y0, x1, y1 = area
        bx0, bw = x0 + 1.0, x1 - x0 - 1.0
        for r_, (lab, v) in enumerate([("Before", 0.5), ("After", 0.55)]):
            y = y1 - 0.5 - r_ * 0.52
            ax0.text(bx0 - 0.15, y + 0.17, lab, ha="right", va="center", fontsize=18, color=DARK)
            ax0.add_patch(plt.Rectangle((bx0, y), bw * v, 0.34, color=VERM, lw=0))
            ax0.add_patch(plt.Rectangle((bx0 + bw * v, y), bw * (1 - v), 0.34, color=BLUE, lw=0))
            ax0.text(bx0 + bw * v - 0.08, y + 0.17, M(f"{v:.2f}"), ha="right", va="center", fontsize=18, color="white")
        for lim in (0.2, 0.8):
            xx = bx0 + bw * lim
            ax0.plot([xx, xx], [y0 + 0.3, y1 - 0.1], color=DARK, lw=1.4, ls=(0, (3, 3)))
            ax0.text(xx, y0 + 0.25, M(lim), ha="center", va="top", fontsize=18, color=DARK)
        ax0.text(bx0 - 0.15, y0 + 0.13, "Limits", ha="right", va="center", fontsize=18, color="#4A4A4A")
    _save_page(fig, f"spacma_page_{stage}")


def ea4_page(stage):
    """EA4eig. 'intro': the roulette and how a success is counted; 'reset': the reset rule run with made-up
    success rates, beside the rule."""
    from matplotlib.patches import Wedge
    fig, ax0 = _canvas()
    counts = (3, 9, 4, 6)
    if stage in ("intro", "both"):
        a = fig.add_axes([1.2 / WFW, 0.04 / WFH, 4.4 / WFW, 4.4 / WFH])
        tot = sum(counts); a0 = 90 + 180 * counts[1] / tot
        for j in [1, 3, 2, 0]:
            a1 = a0 - 360 * counts[j] / tot
            a.add_patch(Wedge((0, 0), 1.0, a1, a0, fc=EA4[j][1], ec="white", lw=3))
            mid = np.radians((a0 + a1) / 2)
            a.text(0.62 * np.cos(mid), 0.62 * np.sin(mid), M(f"{counts[j] / tot:.2f}"), ha="center", va="center",
                   fontsize=20, color="white" if j != 0 else DARK)
            x, y = 1.16 * np.cos(mid), 1.16 * np.sin(mid)
            if abs(x) < 0.3 and y > 0:               # the slice under the pointer: name beside the pointer
                x, y = 0.22, 1.36
            a.text(x, y, EA4[j][0], ha="left" if x > 0.2 else "right" if x < -0.2 else "center",
                   va="center", fontsize=20, color=DARK, fontweight="bold")
            a0 = a1
        a.add_patch(plt.Polygon([[0, 1.03], [-0.1, 1.24], [0.1, 1.24]], color=DARK))
        a.set_xlim(-1.75, 1.75); a.set_ylim(-1.45, 1.55); a.set_aspect("equal"); a.axis("off")
        ax0.text(3.4, WFH - 0.04, r"Chance $p_h$ of the next generation", ha="center", va="top", fontsize=19, color=DARK)
    if stage == "both":
        # one card: the chance from the success counts, the reset under it, and an example of a reset
        from matplotlib.patches import FancyBboxPatch
        _card(ax0, HYB, "Success counts with a reset")
        top, bot = FBOX[1], 2.4
        ax0.add_patch(FancyBboxPatch((CX0 + PAD, bot), CX1 - CX0 - 2 * PAD, top - bot,
                                     boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec="none", zorder=1))
        _formula_box(ax0, r"p_h = s_h \,/\, \Sigma_j\, s_j", y0=3.62, h=0.52, box=False)
        _legend_rows(ax0, [(r"s_h", r"Successes of component $h$, at first 2")], 0, 3.4)
        _formula_box(ax0, r"\min_h\, p_h < 1/20 \ \Rightarrow\ s_h \leftarrow 2\ \ \mathrm{for\ all}\ h",
                     y0=2.56, h=0.6, box=False)
        sub_y = bot - GROUP_GAP - 0.12
        ax0.text((CARD_IN[0] + CARD_IN[1]) / 2, sub_y, "Example of a reset", ha="center", va="center", fontsize=18,
                 color=GRAY)
        x0, y0, x1, y1 = CARD_IN[0], 0.04 + PAD, CARD_IN[1], sub_y - 0.12 - TITLE_GAP
        w = (x1 - x0 - 0.6) / 2
        for k, (title, c) in enumerate([("Before", np.array([3, 30, 1, 14], float)), ("After", np.full(4, 2.0))]):
            b = fig.add_axes([(x0 + 0.1 + k * (w + 0.4)) / WFW, (y0 + 0.34) / WFH, w / WFW, (y1 - y0 - 0.38) / WFH])
            b.bar(range(4), c / c.sum(), color=[e[1] for e in EA4], width=0.62)
            b.axhline(1 / 20, color=DARK, lw=1.4, ls=(0, (3, 3)))
            b.set_ylim(0, 0.7); b.set_xlim(-1.45, 3.6); b.set_xticks([]); b.set_yticks([])
            for sp in ("top", "right", "left"):
                b.spines[sp].set_visible(False)
            b.text(0.5, -0.06, title, transform=b.transAxes, ha="center", va="top", fontsize=18, color=DARK)
            if k == 0:
                b.text(2, 1 / 20 + 0.03, "Too\nrare", ha="center", va="bottom", fontsize=18, color=BLUE, linespacing=1.0)
                b.text(-1.4, 1 / 20 + 0.02, M("1/20"), ha="left", va="bottom", fontsize=18, color=DARK)
        ax0.add_patch(FancyArrowPatch((x0 + 0.1 + w + 0.05, y0 + 0.62), (x0 + 0.1 + w + 0.36, y0 + 0.62),
                                      arrowstyle="-|>", mutation_scale=20, color=DARK, lw=2.2))
    elif stage == "intro":
        area = _card_step(ax0, HYB, "One component per generation",
                          r"p_h = s_h \,/\, \Sigma_j\, s_j",
                          [(r"s_h", "Successes, initial value 2"), (r"p_h", r"Chance of component $h$")],
                          "Example of IDEbd with 4 successes")
        a = fig.add_axes([(area[0] + 0.15) / WFW, (area[1] + 0.35) / WFH, (area[2] - area[0] - 0.3) / WFW,
                          (area[3] - area[1] - 0.45) / WFH])
        _ea4_draw(a, 2, True)
        a.set_facecolor("none")
        for sp_ in ("top", "right", "left"):
            a.spines[sp_].set_visible(False)
        a.spines["bottom"].set_color(GRAY)
        a.set_xticks([]); a.tick_params(length=0)  # names on one baseline (tick labels align by their tops)
        for i, (nm, _) in enumerate(EA4):
            a.annotate(nm, (i, 0), xycoords=("data", "axes fraction"), xytext=(0, -19), textcoords="offset points",
                       ha="center", va="baseline", fontsize=18, color=DARK, annotation_clip=False)
    else:
        Pr, resets = _ea4_sim(G=60)
        # title and key centred over the chart, as the title of the page before is over its roulette
        ax0.text(1.25 + 5.6 / 2, WFH - 0.04, "Simulation with assumed success rates", ha="center", va="top",
                 fontsize=19, color=DARK)
        x = 0.8; rr = fig.canvas.get_renderer(); inv = ax0.transData.inverted(); key = []
        for nm, c in EA4:
            key.append(ax0.add_patch(plt.Rectangle((x, 4.07), 0.22, 0.22, color=c, lw=0)))
            t = ax0.text(x + 0.3, 4.18, nm, ha="left", va="center", fontsize=18, color="#4A4A4A"); key.append(t)
            x = t.get_window_extent(rr).transformed(inv).x1 + 0.24
        a = fig.add_axes([1.25 / WFW, 0.65 / WFH, 5.6 / WFW, 2.95 / WFH])
        a.stackplot(np.arange(len(Pr)), Pr.T, colors=[e[1] for e in EA4], edgecolor="white", lw=0.8)
        for sp in ("top", "right"):                   # axes like the other charts: left and bottom only
            a.spines[sp].set_visible(False)
        for g in resets:
            a.plot(g, 1.05, marker="v", ms=11, color=DARK, clip_on=False)
        a.set_xlim(0, len(Pr) - 1); a.set_ylim(0, 1)
        a.set_yticks([0, 1]); a.set_yticklabels([M("0"), M("1")])
        a.set_xticks([20, 40, 59]); a.set_xticklabels([M(20), M(40), M(60)])
        a.tick_params(labelsize=18, length=0)
        a.set_ylabel(r"$p_h$", fontsize=22, rotation=0, labelpad=14, va="center")
        a.set_xlabel("Generation", fontsize=18, color="#4A4A4A", labelpad=4)
        key.append(ax0.plot(x + 0.08, 4.18, marker="v", ms=11, color=DARK)[0])
        t = ax0.text(x + 0.23, 4.18, "Reset", ha="left", va="center", fontsize=18, color="#4A4A4A"); key.append(t)
        dx = (1.25 + 5.6 / 2) - (0.8 + t.get_window_extent(rr).transformed(inv).x1) / 2
        for k_ in key:                               # shift the whole key so it is centred over the chart
            if isinstance(k_, plt.Rectangle):
                k_.set_x(k_.get_x() + dx)
            elif isinstance(k_, plt.Line2D):
                k_.set_xdata([v + dx for v in k_.get_xdata()])
            else:
                k_.set_x(k_.get_position()[0] + dx)
        area = _card_step(ax0, HYB, "Reset at a probability below 1/20",
                          r"\min_h\, p_h < 1/20 \ \Rightarrow\ s_h \leftarrow 2\ \ \mathrm{for\ all}\ h",
                          [(r"\min_h\, p_h", "Lowest of the four"), (r"s_h", r"Successes of component $h$")],
                          "Example of a reset")
        x0, y0, x1, y1 = area
        w = (x1 - x0 - 0.6) / 2
        for k, (title, c) in enumerate([("Before", np.array([3, 30, 1, 14], float)), ("After", np.full(4, 2.0))]):
            b = fig.add_axes([(x0 + 0.1 + k * (w + 0.4)) / WFW, (y0 + 0.34) / WFH, w / WFW, (y1 - y0 - 0.44) / WFH])
            b.bar(range(4), c / c.sum(), color=[e[1] for e in EA4], width=0.62)
            b.axhline(1 / 20, color=DARK, lw=1.4, ls=(0, (3, 3)))
            b.set_ylim(0, 0.7); b.set_xlim(-1.45, 3.6); b.set_xticks([]); b.set_yticks([])   # room for the 1/20 label
            for sp in ("top", "right", "left"):
                b.spines[sp].set_visible(False)
            b.text(0.5, -0.06, title, transform=b.transAxes, ha="center", va="top", fontsize=18, color=DARK)   # caption below
            if k == 0:
                b.text(2, 1 / 20 + 0.03, "Too\nrare", ha="center", va="bottom", fontsize=18, color=BLUE, linespacing=1.0)
                b.text(-1.4, 1 / 20 + 0.02, M("1/20"), ha="left", va="bottom", fontsize=18, color=DARK)   # the dashed line, clear of the bars
        ax0.add_patch(FancyArrowPatch((x0 + 0.1 + w + 0.05, y0 + 0.62), (x0 + 0.1 + w + 0.36, y0 + 0.62),
                                      arrowstyle="-|>", mutation_scale=20, color=DARK, lw=2.2))
    _save_page(fig, f"ea4_page_{stage}")


def handout_crops():
    """The handout shows only the run of EA4eig's rule; the card beside it would print too small."""
    from PIL import Image
    im = Image.open(OUT / "ea4_page_reset.png")
    w, h = im.size
    im.crop((0, 0, int(w * (CX0 - 0.15) / WFW), h)).save(OUT / "ea4_reset_plot.png")


def combo_results():
    """The two combinations and their components side by side on the 24 BBOB functions (our runs, 10 variables,
    20 runs each): functions solved, functions where each is best and worst in its block, and the average rank in
    its block. One block of rows per combination, its own row on a tinted band; a bar and its value per cell."""
    d = json.loads((OUT.parent.parent / "figs" / "data" / "combo_results.json").read_text())["blocks"]
    name = {"EA4eig-Simpl": "IDEbd"}
    colour = lambda m, k: HYB if k == 0 else (BLUE if m == "CMA-ES" else VERM)
    cols = [("Solved", "solved", 24, "More is better"), ("Best", "best", 24, "More is better"),   # which way is
            ("Worst", "worst", 24, "Fewer is better"), ("Average rank", "rank", 5, "Lower is better")]  # good, per column
    rh, bgap, head = 0.42, 0.28, 0.85
    nrow = sum(len(b) for b in d)
    FW = 12.0; FH = head + nrow * rh + bgap + 0.05
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis("off")
    L, cw, cg = 2.95, 1.95, 0.25                     # names, then four columns of bars
    for c, (title, _, _, sub) in enumerate(cols):     # column heads left-aligned with their bars
        x0 = L + c * (cw + cg)
        ax.text(x0, FH - 0.08, title, ha="left", va="top", fontsize=20, color=DARK, fontweight="bold")
        ax.text(x0, FH - 0.43, sub, ha="left", va="top", fontsize=18, color=GRAY)
    y = FH - head
    for b, blk in enumerate(d):
        if b:
            y -= bgap
            ax.plot([0.05, FW - 0.05], [y + bgap / 2] * 2, color=LIGHT, lw=1.2)
        for k, r in enumerate(blk):
            yc = y - rh / 2
            col = colour(r["method"], k)
            if k == 0:                              # the combination's row on a tinted band
                ax.add_patch(plt.Rectangle((0.05, y - rh), FW - 0.1, rh, fc=PANEL, ec="none", lw=0, zorder=0))
            ax.text(0.15, yc, name.get(r["method"], r["method"]), ha="left", va="center", fontsize=20,
                    color=col, fontweight="bold")
            for c, (_, key, vmax, _) in enumerate(cols):
                x0 = L + c * (cw + cg); v = r[key]
                w = (cw - 0.55) * v / vmax
                ax.add_patch(plt.Rectangle((x0, yc - 0.13), max(w, 0.02), 0.26, fc=col, ec="none", lw=0, zorder=2))
                ax.text(x0 + w + 0.08, yc, M(f"{v:.2f}" if key == "rank" else v), ha="left", va="center",
                        fontsize=20, color=DARK, zorder=3)
            y -= rh
    fig.savefig(OUT / "combo_results.png", transparent=True, bbox_inches=None)
    plt.close(fig)


# ── 2026-12-01 restructure: design choices, BBOB, cooperation ───────────────
def _pieces(ax0, x, y, pieces, ha="center", va="top", fs=18):
    """One line made of differently coloured pieces [(text, colour, bold)], laid out by their measured widths."""
    r = ax0.figure.canvas.get_renderer(); inv = ax0.transData.inverted()
    ts = []
    for t, c, b in pieces:
        t = t.replace(" ", "\u00a0") if not t.startswith("$") else t    # keep the spaces at the joins
        ts.append(ax0.text(0, y, t, ha="left", va=va, fontsize=fs, color=c, fontweight="bold" if b else "normal"))
    ws = [(lambda bb: bb.x1 - bb.x0)(t.get_window_extent(r).transformed(inv)) for t in ts]
    x0 = x - sum(ws) / 2 if ha == "center" else x
    for t, w in zip(ts, ws):
        t.set_x(x0); x0 += w
    return sum(ws)


# geometry of the design-choices figure in its own inches (FW 12); build_deck places the cited examples by it
DC = dict(FW=12.0, FH=4.7, S=1.45, left_x=(0.0, 6.8), right_x=(7.0, 12.0), icon=(1.3, 0.95), row=1.36)


def _dc_layout():
    FW, FH, S = DC["FW"], DC["FH"], DC["S"]
    lx0, lx1 = DC["left_x"]; pitch = 2.0
    xs = [(lx0 + lx1) / 2 - pitch + k * pitch - S / 2 for k in range(3)]   # panel left edges
    py = FH - 1.05 - S                                                      # panel bottom
    rx0, rx1 = DC["right_x"]; iw, ih = DC["icon"]
    ix = rx0 + 0.8
    rows = [FH - 0.72 - k * DC["row"] for k in range(3)]                   # top of each icon
    return xs, py, ix, rows


def _ipop_run(seed=1):
    """IPOP-CMA-ES with pycma on a rotated Rastrigin function, 5 variables: best value per iteration and the
    evaluations at each restart (population doubled at each restart)."""
    D = 5
    Q, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((D, D)))
    f = lambda x: float(10 * D + np.sum((Q @ x) ** 2 - 10 * np.cos(2 * np.pi * (Q @ x))))
    rng = np.random.default_rng(seed)
    lam0 = 4 + int(3 * np.log(D)); E, F, starts, best, nfe = [], [], [], np.inf, 0
    for r in range(8):
        lam = lam0 * 2 ** r; starts.append((nfe, lam))
        es = cma.CMAEvolutionStrategy(list(rng.uniform(-4, 4, D)), 2.0,
                                      dict(popsize=lam, verbose=-9, seed=seed * 100 + r, tolfun=1e-11, tolx=1e-12))
        while not es.stop():
            X = es.ask(); v = [f(np.asarray(x)) for x in X]; es.tell(X, v); nfe += lam
            best = min(best, min(v)); E.append(nfe); F.append(best)
        if best < 1e-8:
            break
    return np.array(E), np.array(F), starts


def _run_data():
    """The small real runs of the run-level design choices: SHADE's memory of CR (rotated ellipsoid, 10 variables),
    and IPOP-CMA-ES with restarts (rotated Rastrigin, 5 variables)."""
    import algos
    D = 10
    return dict(shade=algos.shade(algos.rotated_ellipsoid(D), D, 30000, 0), ipop=_ipop_run())


def _run_icon(a, k, runs, xlabel=True):
    """k = 0 parameter control (the CR memory of SHADE), 1 population size (L-SHADE's line), 2 restart (IPOP)."""
    if k == 0:
        h = runs["shade"]
        a.plot(h[:, 0], h[:, 3], color=VERM, lw=2.4)
        a.set_ylim(0, 1.05); a.set_yticks([0, 1]); a.set_yticklabels([M(0), M(1)])
        a.set_ylabel(M("CR"), fontsize=19, rotation=0, labelpad=16, va="center", ha="right")
    elif k == 1:
        a.plot([0, 1], [180, 4], color=VERM, lw=2.4)
        a.set_ylim(0, 195); a.set_yticks([4, 180]); a.set_yticklabels([M(4), M(180)])
        a.set_ylabel(M("N"), fontsize=19, rotation=0, labelpad=16, va="center", ha="right")
    else:
        ev, ff, starts = runs["ipop"]
        a.plot(ev, np.log10(np.maximum(ff, 1e-9)), color=BLUE, lw=2.4)
        for s_, lam in starts[1:]:
            a.axvline(s_, color=GRAY, lw=1.2, ls=(0, (3, 3)))
        a.set_yticks([0, -8]); a.set_yticklabels([M(1), M(r"10^{-8}")]); a.set_ylim(-9, 2.2)
        a.set_ylabel("Error", fontsize=18, color="#4A4A4A", labelpad=2)
    a.set_xticks([]); a.tick_params(labelsize=18, length=0, pad=2)
    if xlabel:
        a.set_xlabel("Evaluations", fontsize=18, color="#4A4A4A", labelpad=2)
    clean(a)


def design_choices():
    """The design choices of an evolutionary algorithm: the three steps of one generation (the panels of slide 6)
    and, over the run, parameter control, population size and restart, each with a small real run."""
    import algos
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch as FAP
    E = _ea_gen()
    FW, FH, S = DC["FW"], DC["FH"], DC["S"]
    xs, py, ix, rows = _dc_layout()
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    for (x0, x1), title in ((DC["left_x"], "Every generation"), (DC["right_x"], "Over the run")):
        ax0.add_patch(FancyBboxPatch((x0, 0.02), x1 - x0, FH - 0.04, boxstyle="round,pad=0,rounding_size=0.15",
                                     fc=PANEL, ec=PANEL_EDGE, lw=1.0, zorder=0))
        ax0.text((x0 + x1) / 2, FH - 0.2, title, ha="center", va="top", fontsize=20, color=DARK, fontweight="bold")
    names = ["Parent\nselection", "Generation of\nnew points", "Survivor\nselection"]
    for k in range(3):
        a = fig.add_axes([xs[k] / FW, py / FH, S / FW, S / FH])
        _ea_step(a, k, E, scale=0.9)
        _badge(ax0, xs[k], py + S, k + 1, EA_PT)
        ax0.text(xs[k] + S / 2, py - CAP_GAP, names[k], ha="center", va="top", fontsize=19, color=DARK,
                 fontweight="bold", linespacing=1.0)
        if k < 2:
            ax0.add_patch(FAP((xs[k] + S + 0.12, py + S / 2), (xs[k + 1] - 0.12, py + S / 2), arrowstyle="-|>",
                              mutation_scale=18, color=DARK, lw=2.2))
    # back to the first step: one line over the panels, under the title
    yl = py + S + 0.32
    cx0, cx2 = xs[0] + S / 2 + 0.3, xs[2] + S / 2
    ax0.plot([cx2, cx2, cx0], [py + S + 0.08, yl, yl], color=DARK, lw=2.2, solid_capstyle="round")
    ax0.add_patch(FAP((cx0, yl), (cx0, py + S + 0.26), arrowstyle="-|>", mutation_scale=18, color=DARK, lw=2.2))
    ax0.plot([cx0, cx0 + 0.001], [yl, yl], color=DARK, lw=2.2)
    # survivor selection: two examples without a citation, in the figure
    ys = py - CAP_GAP - 0.68
    _pieces(ax0, xs[2] + S / 2, ys, [("One-to-one in ", "#4A4A4A", False), ("DE", VERM, True)])
    _pieces(ax0, xs[2] + S / 2, ys - 0.3, [("Best ", "#4A4A4A", False), (r"$\mu$", "#4A4A4A", False), (" of ", "#4A4A4A", False),
                                         (r"$\lambda$", "#4A4A4A", False), (" in ", "#4A4A4A", False), ("CMA-ES", BLUE, True)])
    # over the run: a small real run for each choice
    iw, ih = DC["icon"]
    runs = _run_data()
    items = [("Parameter control", "Learned in the run"),
             ("Population size", "Fewer points later"),
             ("Restart", "More points each time")]
    for k, (nm, what) in enumerate(items):
        top = rows[k]
        a = fig.add_axes([ix / FW, (top - ih) / FH, iw / FW, ih / FH])
        _run_icon(a, k, runs)
        tx = ix + iw + 0.3
        ax0.text(tx, top + 0.02, nm, ha="left", va="top", fontsize=19, color=DARK, fontweight="bold")
        ax0.text(tx, top - 0.32, what, ha="left", va="top", fontsize=18, color="#4A4A4A")
    DC["text_x"] = ix + iw + 0.3
    _check_margin(fig, "design_choices", right=FW, left=0)
    fig.savefig(OUT / "design_choices.png", transparent=True, bbox_inches=None)
    plt.close(fig)


BBOB_GROUPS = [(("Separable", ""), [1, 2, 3, 4, 5]),
               (("Low or moderate", "conditioning"), [6, 7, 8, 9]),
               (("High conditioning", "unimodal"), [10, 11, 12, 13, 14]),
               (("Multimodal", "global structure"), [15, 16, 17, 18, 19]),
               (("Multimodal", "weak structure"), [20, 21, 22, 23, 24])]


def _bbob_thumb(a, fid, res=170):
    """The BBOB function fid in 2 variables (instance 1, the project's ioh implementation), in the deck's
    landscape style on [-5, 5]^2, with a small star at the optimum."""
    import ioh
    p = ioh.get_problem(fid, instance=1, dimension=2, problem_class=ioh.ProblemClass.BBOB)

    class _F:                                    # shaded by rank, so every function uses the whole colour ramp
        def grid(self, X, Y):
            v = np.array(p(np.c_[X.ravel(), Y.ravel()].tolist())) - p.optimum.y
            return (np.argsort(np.argsort(v)) / v.size).reshape(X.shape)
    landscape(a, _F(), 5.0, n_levels=8, log=False, star=False, res=res)
    o = np.asarray(p.optimum.x)
    if np.all(np.abs(o) < 4.8):
        a.plot(*o, marker="*", ms=11, color=DARK, mec="white", mew=0.8, zorder=4)


def bbob_groups():
    """The 24 BBOB functions in their five groups, each drawn in 2 variables."""
    from matplotlib.patches import FancyBboxPatch
    FW, FH = 12.0, 4.55
    T, G, cg = 0.82, 0.22, 0.14                       # thumbnail, gap between thumbnails, gap between groups
    cw = (FW - 4 * cg) / 5
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    for g, ((l1, l2), fids) in enumerate(BBOB_GROUPS):
        x0 = g * (cw + cg)
        ax0.add_patch(FancyBboxPatch((x0, 0.02), cw, FH - 0.04, boxstyle="round,pad=0,rounding_size=0.12",
                                     fc=PANEL, ec=PANEL_EDGE, lw=1.0, zorder=0))
        ax0.text(x0 + cw / 2, FH - 0.16, l1, ha="center", va="top", fontsize=18, color=DARK, fontweight="bold")
        if l2:
            ax0.text(x0 + cw / 2, FH - 0.45, l2, ha="center", va="top", fontsize=18, color=DARK, fontweight="bold")
        top = FH - 0.9
        for k, fid in enumerate(fids):
            r, c = divmod(k, 2)
            n_in_row = min(2, len(fids) - 2 * r)
            xx = x0 + cw / 2 - (n_in_row * T + (n_in_row - 1) * G) / 2 + c * (T + G)
            yy = top - T - r * (T + 0.4)
            a = fig.add_axes([xx / FW, yy / FH, T / FW, T / FH])
            _bbob_thumb(a, fid)
            ax0.text(xx + T / 2, yy - 0.06, M(f"f_{{{fid}}}"), ha="center", va="top", fontsize=18, color=DARK)
    _check_margin(fig, "bbob_groups", right=FW, left=0)
    fig.savefig(OUT / "bbob_groups.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def _combo_counts():
    """Runs of 20 with a final error at or below 1e-8, per function and method, from the run behind the
    combination results (our implementations, BBOB, 10 variables, 25,000 evaluations). Cached as json."""
    cache = OUT.parent.parent / "figs" / "data" / "hard_functions.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import glob
    import pandas as pd
    run = OUT.parents[3] / "runs" / "20261013_145739_allmethods3_d10_quick" / "dim10" / "stats"
    ms = ["LSHADE-SPACMA", "L-SHADE", "CMA-ES", "EA4eig", "CoBiDE", "EA4eig-Simpl", "jSO"]
    out = {"run": "runs/20261013_145739_allmethods3_d10_quick", "threshold": 1e-8, "counts": {}}
    for f in sorted(glob.glob(str(run / "*.csv.gz"))):
        s = pd.read_csv(f); fid = int(f.split("/")[-1][1:3])
        s = s[s.method.isin(ms)]
        out["counts"][fid] = {m: int((s[s.method == m].best_f <= 1e-8).sum()) for m in ms}
        out["n_runs"] = int(s.groupby("method").size().min())
    cache.write_text(json.dumps(out, indent=1))
    return json.loads(cache.read_text())


HARD_COLS = [(17, "Schaffer F7"), (20, "Schwefel"), (21, "Gallagher 101"), (12, "Bent cigar"), (4, "Büche-Rastrigin")]


def hard_functions():
    """Functions where a combination reached the optimum in more runs than its components, and two where it
    reached it in fewer: a 2-variable picture of each, and per method the runs of 20 with an error <= 1e-8.
    A frame marks the combination's cell where it beats every one of its components."""
    d = _combo_counts()["counts"]
    blocks = [[("LSHADE-SPACMA", HYB), ("L-SHADE", VERM), ("CMA-ES", BLUE)],
              [("EA4eig", HYB), ("CoBiDE", VERM), ("EA4eig-Simpl", VERM), ("CMA-ES", BLUE), ("jSO", VERM)]]
    name = {"EA4eig-Simpl": "IDEbd"}
    T, rh, bg = 0.95, 0.335, 0.2
    L = 2.75; cw = (12.0 - L) / len(HARD_COLS)
    nrow = sum(len(b) for b in blocks)
    FW = 12.0; FH = T + 0.72 + nrow * rh + bg + 0.08
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    for c, (fid, nm) in enumerate(HARD_COLS):
        xc = L + c * cw + cw / 2
        a = fig.add_axes([(xc - T / 2) / FW, (FH - T) / FH, T / FW, T / FH])
        _bbob_thumb(a, fid)
        ax0.text(xc, FH - T - CAP_GAP, M(f"f_{{{fid}}}"), ha="center", va="top", fontsize=18, color=DARK)
        ax0.text(xc, FH - T - CAP_GAP - 0.3, nm, ha="center", va="top", fontsize=18, color=DARK)
    ax0.text(0.1, FH - 0.08, "Runs of 20 that\nreached an error\n" + r"of $10^{-8}$", ha="left", va="top",
             fontsize=18, color=GRAY, linespacing=1.05)
    y = FH - T - 0.72
    for b, blk in enumerate(blocks):
        if b:
            y -= bg
            ax0.plot([0.05, FW - 0.05], [y + bg / 2] * 2, color=LIGHT, lw=1.2)
        comb = blk[0][0]
        for k, (m, col) in enumerate(blk):
            yc = y - rh / 2
            if k == 0:
                ax0.add_patch(plt.Rectangle((0.05, y - rh), FW - 0.1, rh, fc=PANEL, ec="none", zorder=0))
            ax0.text(0.15, yc, name.get(m, m), ha="left", va="center", fontsize=19, color=col, fontweight="bold")
            for c, (fid, _) in enumerate(HARD_COLS):
                v = d[str(fid)][m]; xc = L + c * cw + cw / 2
                if v > 0:
                    ax0.add_patch(plt.Rectangle((xc - 0.42, yc - 0.13), 0.84, 0.26, fc=TINTS.get(col, "#ECEFF2"),
                                                ec="none", zorder=1))
                ax0.text(xc, yc, M(v), ha="center", va="center", fontsize=19, color=DARK if v else GRAY, zorder=2,
                         fontweight="bold" if k == 0 else "normal")
                if k == 0 and v > max(d[str(fid)][mm] for mm, _ in blk[1:]):
                    ax0.add_patch(plt.Rectangle((xc - 0.42, yc - 0.13), 0.84, 0.26, fill=False, ec=DARK, lw=2.0,
                                                zorder=3))
            y -= rh
    _check_margin(fig, "hard_functions", right=FW, left=0)
    fig.savefig(OUT / "hard_functions.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def _eig_data():
    """Basic DE (DE/rand/1/bin) and the same DE with eigen crossover, F = 0.5, 50 points, 10 variables,
    20,000 evaluations, median final error of 7 runs, on the two landscapes of the best-CR slide. Cached."""
    cache = OUT.parent.parent / "figs" / "data" / "eig_crossover.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import algos
    D, B, seeds = 10, 20000, range(7)
    cases = {"Many local minima": algos.rastrigin, "Elongated valley": algos.rotated_ellipsoid(D)}
    out = {"setup": "DE/rand/1/bin, F 0.5, 50 points, 10 variables, 20000 evaluations, median of 7 runs; eigen "
                    "crossover in the eigenvectors of the covariance of the best half, every generation"}
    for name, f in cases.items():
        out[name] = {f"{cr}": {k: float(np.median([algos.de(f, D, B, s, CR=cr, eig=e) for s in seeds]))
                                for k, e in (("basic", False), ("eigen", True))} for cr in (0.1, 0.9)}
    cache.write_text(json.dumps(out, indent=1))
    return out


def eig_crossover():
    """Left: binomial crossover in the coordinate axes and in the eigenvectors of the population, on the
    elongated valley (an example). Right: basic DE and DE with eigen crossover on the two landscapes."""
    d = _eig_data()
    FW, FH = 12.0, 4.6
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    # the example: one population along the valley, one point and its mutant, the two possible trial points
    val, R = rotated_valley(theta=35, cond=30)
    rng = np.random.default_rng(4)
    pop = (rng.standard_normal((22, 2)) * [1.1, 0.2]) @ R.T - 0.9 * R[:, 0]
    xi = -2.0 * R[:, 0] - 0.45 * R[:, 1]; v = xi + 1.05 * R[:, 0] + 0.62 * R[:, 1]
    B = np.linalg.eigh(np.cov(pop.T))[1]
    P, G, y0 = 2.45, 0.45, 0.82
    x0 = 0.25
    ax0.text(x0 + P + G / 2, FH - 0.04, "Example of crossover on the valley", ha="center", va="top", fontsize=19,
             color=DARK)
    for k, (title, basis) in enumerate((("Basic crossover", np.eye(2)), ("Eigen crossover", B))):
        a = fig.add_axes([(x0 + k * (P + G)) / FW, y0 / FH, P / FW, P / FH])
        landscape(a, val, 2.6, star=True)
        a.scatter(*pop.T, s=26, color="#5A6470", alpha=0.55, lw=0, zorder=5)
        cx, cv = basis.T @ xi, basis.T @ v                  # coordinates in the basis
        corners = [basis @ np.array([cv[0], cx[1]]), basis @ np.array([cx[0], cv[1]])]
        rect = [xi, corners[0], v, corners[1], xi]
        a.plot(*np.array(rect).T, color=VERM, lw=1.6, ls=(0, (4, 3)), zorder=6)
        a.plot(*xi, "o", ms=10, color=DARK, mec="white", mew=1.5, zorder=8)
        a.plot(*v, "o", ms=10, mfc="white", mec=VERM, mew=2.4, zorder=8)
        for c_ in corners:
            a.plot(*c_, "s", ms=10, color=VERM, mec="white", mew=1.2, zorder=8)
        ax0.text(x0 + k * (P + G) + P / 2, y0 - CAP_GAP, title, ha="center", va="top", fontsize=19, color=DARK)
    # key under the two panels
    r_ = fig.canvas.get_renderer(); inv = ax0.transData.inverted()
    yk = y0 - CAP_GAP - 0.45; x = 0.0; items = []
    for kind, t in (("x", r"$x_i$"), ("v", r"$v$"), ("u", r"Trial points $u$")):
        if kind == "x":
            mk = ax0.plot(x + 0.1, yk, "o", ms=10, color=DARK, mec="white", mew=1.5)[0]
        elif kind == "v":
            mk = ax0.plot(x + 0.1, yk, "o", ms=10, mfc="white", mec=VERM, mew=2.4)[0]
        else:
            mk = ax0.plot(x + 0.1, yk, "s", ms=10, color=VERM, mec="white", mew=1.2)[0]
        tt = ax0.text(x + 0.3, yk, t, ha="left", va="center", fontsize=18, color="#4A4A4A")
        x = tt.get_window_extent(r_).transformed(inv).x1 + 0.35; items.append((mk, tt))
    dx = x0 + P + G / 2 - (x - 0.35) / 2
    for mk, tt in items:
        mk.set_xdata([mk.get_xdata()[0] + dx]); tt.set_x(tt.get_position()[0] + dx)
    # the measured result
    bx0 = 6.3; bw, bg = 2.25, 1.15
    ax0.text(bx0 + bw + bg / 2, FH - 0.04, "Error after 20,000 evaluations, lower is better", ha="center", va="top",
             fontsize=19, color=DARK)
    lo = 1e-14
    for j, name in enumerate(["Many local minima", "Elongated valley"]):
        b = fig.add_axes([(bx0 + j * (bw + bg)) / FW, 1.35 / FH, bw / FW, 2.55 / FH])
        for i, cr in enumerate(("0.1", "0.9")):
            for k, (key, col) in enumerate((("basic", "#A3ABB3"), ("eigen", VERM))):
                val_ = d[name][cr][key]
                b.bar(i + (k - 0.5) * 0.44, val_ - lo, bottom=lo, width=0.36, color=col)
                b.text(i + (k - 0.5) * 0.44, val_ * 3, _sci(val_), ha="center", va="bottom", fontsize=16,
                       color=DARK)
        b.set_yscale("log"); b.set_ylim(lo, 1e6); b.minorticks_off()
        b.set_yticks([1e-12, 1e-6, 1, 1e3])                  # the same axis on both charts
        b.set_yticklabels([M(r"10^{-12}"), M(r"10^{-6}"), M(r"10^{0}"), M(r"10^{3}")])
        b.set_xticks([0, 1]); b.set_xticklabels([M("0.1"), M("0.9")]); b.set_xlim(-0.65, 1.65)
        for sp in ("top", "right"):
            b.spines[sp].set_visible(False)
        b.tick_params(labelsize=18, length=0)
        b.set_xlabel(M("CR"), fontsize=20, labelpad=2)
        b.annotate(name if j == 0 else "Elongated valley", (0.5, 0), xycoords="axes fraction", xytext=(0, -50),
                   textcoords="offset points", ha="center", va="top", fontsize=19, color=DARK)
    # key for the bars, centred under their title
    yk = FH - 0.48; x = 0.0; items = []
    for col, t in (("#A3ABB3", "Basic DE"), (VERM, "With eigen crossover")):
        mk = ax0.add_patch(plt.Rectangle((x, yk - 0.1), 0.22, 0.22, color=col, lw=0))
        tt = ax0.text(x + 0.3, yk, t, ha="left", va="center", fontsize=18, color="#4A4A4A")
        x = tt.get_window_extent(r_).transformed(inv).x1 + 0.35; items.append((mk, tt))
    dx = bx0 + bw + bg / 2 - (x - 0.35) / 2
    for mk, tt in items:
        mk.set_x(mk.get_x() + dx); tt.set_x(tt.get_position()[0] + dx)
    _check_margin(fig, "eig_crossover", right=FW, left=0)
    fig.savefig(OUT / "eig_crossover.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def _shared_data():
    """Our fixed-share hybrid (spacma.run_shared) on a rotated ellipsoid, 10 variables, condition 1e4, 7 runs:
    the median over runs of the shape mismatch of C and of the best error, on a grid of evaluations. Cached."""
    cache = OUT.parent.parent / "figs" / "data" / "shared_population.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import spacma
    D, B, seeds = 10, 15000, range(7)
    Q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((D, D)))
    H = Q.T @ np.diag(1e4 ** (np.arange(D) / (D - 1))) @ Q
    f = lambda x: float(x @ H @ x)
    grid = np.linspace(60, B, 120)
    out = {"setup": "60 points, half to L-SHADE trials and half to CMA-ES samples (fixed), CMA-ES with CSA, "
                    "rotated ellipsoid 10 variables condition 1e4, 15000 evaluations, median of 7 runs",
           "grid": grid.tolist()}
    for key, sh in (("own", False), ("shared", True)):
        hs = [spacma.run_shared(f, D, B, s, shared=sh, H=H) for s in seeds]
        out[key] = {"cond": np.median([np.interp(grid, h[:, 0], h[:, 2]) for h in hs], axis=0).tolist(),
                    "err": np.median([np.exp(np.interp(grid, h[:, 0], np.log(np.maximum(h[:, 1], 1e-300))))
                                      for h in hs], axis=0).tolist()}
    cache.write_text(json.dumps(out))
    return out


def shared_population():
    """Left: one generation on the valley (an example), the covariance estimated from CMA-ES's own samples and
    from the best half of the whole population. Right: our runs, how fast C takes the valley's shape, and the
    error, for the two sources."""
    d = _shared_data()
    FW, FH = 12.0, 4.6
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    # example generation: CMA-ES samples around its mean, L-SHADE's points along the valley; the seed is one
    # where the own estimate is still round, as early in a run
    val, R = rotated_valley(theta=35, cond=30)
    m = -1.4 * R[:, 0]; sig = 0.5

    def est(P, fP, k):
        top = np.argsort(fP)[:k]
        w = np.log(k + 0.5) - np.log(np.arange(1, k + 1)); w /= w.sum()
        Y = (P[top] - m) / sig
        return top, (Y.T * w) @ Y
    for seed in range(40):
        rng = np.random.default_rng(seed)
        own = m + sig * rng.standard_normal((8, 2))
        de = (rng.standard_normal((12, 2)) * [1.1, 0.12]) @ R.T - 0.5 * R[:, 0]
        fo = np.array([val(p) for p in own]); fd = np.array([val(p) for p in de])
        top_o, C_own = est(own, fo, 4)
        allP, allf = np.vstack([own, de]), np.r_[fo, fd]
        top_a, C_sh = est(allP, allf, 10)
        if np.linalg.cond(C_own) < 2.5 and np.linalg.cond(C_sh) > 8:
            break
    P, G, x0, y0 = 2.45, 0.4, 0.3, 0.8
    ax0.text(x0 + P + G / 2, FH - 0.04, "Example of one generation", ha="center", va="top", fontsize=19, color=DARK)
    for k, (title, CC, chosen) in enumerate((("C from own points", C_own, ("own", top_o)),
                                             ("C from all points", C_sh, ("all", top_a)))):
        a = fig.add_axes([(x0 + k * (P + G)) / FW, y0 / FH, P / FW, P / FH])
        landscape(a, val, 2.6)
        sel = set(chosen[1].tolist())
        if chosen[0] == "own":                    # its own samples only; L-SHADE's points are not used
            a.scatter(*de.T, s=26, color="#8E99A4", alpha=0.75, lw=0, zorder=6)
            for i, p in enumerate(own):
                if i in sel:
                    points(a, p, BLUE, s=70, z=8)
                else:
                    a.scatter(*p, s=26, color="#8E99A4", alpha=0.75, lw=0, zorder=6)
        else:
            for i, p in enumerate(allP):
                col = BLUE if i < len(own) else VERM
                if i in sel:
                    points(a, p, col, s=70, z=8)
                else:
                    a.scatter(*p, s=26, color="#8E99A4", alpha=0.75, lw=0, zorder=6)
        _ellipse(a, m, CC / np.sqrt(np.linalg.det(CC)) * 0.045, BLUE, lw=2.8, z=9)
        a.plot(*m, "+", ms=16, mew=2.6, color=DARK, zorder=10)
        ax0.text(x0 + k * (P + G) + P / 2, y0 - CAP_GAP, title.replace("C ", "$C$ "), ha="center", va="top",
                 fontsize=19, color=DARK)
    r_ = fig.canvas.get_renderer(); inv = ax0.transData.inverted()
    yk = y0 - CAP_GAP - 0.45; items = []; x = 0.0
    for kind, c, t in (("o", VERM, "From L-SHADE"), ("o", BLUE, "From CMA-ES"), ("g", "#8E99A4", "Not used")):
        mk = (ax0.plot(x + 0.1, yk, "o", ms=11, color=c, mec="white", mew=1.5)[0] if kind == "o" else
              ax0.plot(x + 0.1, yk, "o", ms=7, color=c, alpha=0.75, mew=0)[0])
        tt = ax0.text(x + 0.3, yk, t, ha="left", va="center", fontsize=18, color="#4A4A4A")
        x = tt.get_window_extent(r_).transformed(inv).x1 + 0.3; items.append((mk, tt))
    dx = x0 + P + G / 2 - (x - 0.3) / 2
    for mk, tt in items:
        mk.set_xdata([v + dx for v in mk.get_xdata()]); tt.set_x(tt.get_position()[0] + dx)
    # measured: shape mismatch and error over evaluations
    g = np.array(d["grid"])
    specs = [("cond", r"Shape mismatch of $C$", (1, 2e4), [1, 100, 1e4],
              [M(r"10^{0}"), M(r"10^{2}"), M(r"10^{4}")]),
             ("err", "Error", (1e-16, 1e5), [1e-15, 1e-10, 1e-5, 1],
              [M(r"10^{-15}"), M(r"10^{-10}"), M(r"10^{-5}"), M(r"10^{0}")])]
    bx0, bw, bg = 6.45, 2.25, 1.05
    for j, (key, title, ylim, ticks, labs) in enumerate(specs):
        b = fig.add_axes([(bx0 + j * (bw + bg)) / FW, 1.1 / FH, bw / FW, 2.95 / FH])
        for src, col, ls in (("own", BLUE_SOFT, (0, (4, 3))), ("shared", BLUE, "-")):
            b.plot(g, d[src][key], color=col, lw=2.8, ls=ls)
        b.set_yscale("log"); b.set_ylim(*ylim); b.minorticks_off()
        b.set_yticks(ticks); b.set_yticklabels(labs)
        b.set_xlim(0, g[-1]); b.set_xticks([0, 15000]); b.set_xticklabels([M("0"), M("15,000")])
        b.get_xticklabels()[1].set_horizontalalignment("right")
        clean(b); b.tick_params(labelsize=18, length=0)
        b.set_xlabel("Evaluations", fontsize=18, color="#4A4A4A", labelpad=2)
        ax0.text(bx0 + j * (bw + bg) + bw / 2, FH - 0.04, title, ha="center", va="top", fontsize=19, color=DARK)
        # direct labels at the lines
        i = 40 if key == "cond" else 55
        b.annotate("Own", (g[i], d["own"][key][i]), xytext=(8, 8), textcoords="offset points", fontsize=18,
                   color="#4A82AE", ha="left", va="bottom")
        b.annotate("All", (g[i], d["shared"][key][i]), xytext=(-8, -8), textcoords="offset points", fontsize=18,
                   color=BLUE, ha="right", va="top", fontweight="bold")
    _check_margin(fig, "shared_population", right=FW, left=0)
    fig.savefig(OUT / "shared_population.png", transparent=True, bbox_inches=None)
    plt.close(fig)


HANDOVER_GEOM = dict(FW=12.0, FH=3.32, P=3.6, G=0.6)     # three panels; build_deck names them above by this


def handover():
    """Three ways information passes between methods (illustrative): PAP copies its best points between the
    populations of its methods at set intervals; HSES starts each stage from the population of the stage before;
    RL-DAS keeps one population and saves and restores each algorithm's own state when it switches."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch as FAP
    g = HANDOVER_GEOM; FW, FH, P, G = g["FW"], g["FH"], g["P"], g["G"]
    x0s = [(FW - 3 * P - 2 * G) / 2 + k * (P + G) for k in range(3)]
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    rng = np.random.default_rng(5)
    PT, MID = "#2F3A45", "#8E99A4"
    cap_y = 0.86                                  # top of the captions; the drawings sit above
    top = FH - 0.05

    def pbox(x, y, w, h, fc=PANEL):
        ax0.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc=fc,
                                     ec=PANEL_EDGE, lw=1.2, zorder=1))

    def dots(x, y, w, h, n, col, s=40, seed=0):
        r = np.random.default_rng(seed)
        P_ = np.c_[x + 0.18 + (w - 0.36) * r.random(n), y + 0.18 + (h - 0.36) * r.random(n)]
        ax0.scatter(*P_.T, s=s, color=col, edgecolors="white", linewidths=1.0, zorder=3)
        return P_

    def caption(k, lines):
        ax0.text(x0s[k] + P / 2, cap_y - 0.1, "\n".join(lines), ha="center", va="top", fontsize=18, color=DARK,
                 linespacing=1.0)
    # PAP: two populations, the best points copied both ways
    x = x0s[0]; bw, bh = 1.35, 1.55; yb = cap_y + 0.8
    for j in range(2):
        bx = x + 0.2 + j * (bw + 0.5)
        pbox(bx, yb, bw, bh)
        D = dots(bx, yb, bw, bh, 7, MID, seed=j + 1)
        ax0.scatter(*D[0], s=90, color=PT, edgecolors="white", linewidths=1.3, zorder=4)   # its best point
        ax0.text(bx + bw / 2, yb - CAP_GAP, f"Method {j + 1}", ha="center", va="top", fontsize=18, color=DARK)
    xm = x + 0.2 + bw + 0.25
    for dy, rad in ((0.35, -0.35), (-0.35, -0.35)):
        a_, b_ = ((xm - 0.35, yb + bh / 2 + dy), (xm + 0.35, yb + bh / 2 + dy)) if dy > 0 else \
                 ((xm + 0.35, yb + bh / 2 + dy), (xm - 0.35, yb + bh / 2 + dy))
        ax0.add_patch(FAP(a_, b_, arrowstyle="-|>", mutation_scale=16, color=DARK, lw=2.0,
                          connectionstyle=f"arc3,rad={rad}", zorder=5))
    caption(0, ["Exchange of the best points", "at set intervals"])
    # HSES: three stages, each starting from the population left by the one before
    x = x0s[1]; sw, sh = 0.86, 1.55; gap = (P - 3 * sw - 0.1) / 2
    names = [("Per", "variable"), ("CMA-ES", ""), ("Per", "variable")]
    for j in range(3):
        sx = x + 0.05 + j * (sw + gap)
        pbox(sx, yb, sw, sh, fc=TINTS[BLUE] if j == 1 else PANEL)
        dots(sx, yb, sw, sh, 5, BLUE if j == 1 else MID, s=34, seed=10 + j)
        ax0.text(sx + sw / 2, yb - CAP_GAP, "\n".join(t for t in names[j] if t), ha="center", va="top",
                 fontsize=18, color=BLUE if j == 1 else DARK, linespacing=1.0)
        if j < 2:
            ax0.add_patch(FAP((sx + sw + 0.08, yb + sh / 2), (sx + sw + gap - 0.08, yb + sh / 2), arrowstyle="-|>",
                              mutation_scale=16, color=DARK, lw=2.0, zorder=5))
    caption(1, ["Population of one stage", "as the start of the next"])
    # RL-DAS: one population; the algorithm in use switches, its state saved and the next one's restored
    x = x0s[2]; cw_, ch_ = 1.0, 0.42
    algs = ["DE 1", "DE 2", "DE 3"]
    ytop = yb + bh - ch_
    for j, nm in enumerate(algs):
        cx = x + 0.15 + j * (cw_ + 0.15)
        on = j == 1
        ax0.add_patch(FancyBboxPatch((cx, ytop), cw_, ch_, boxstyle="round,pad=0,rounding_size=0.08",
                                     fc=VERM if on else TINTS[VERM], ec="none", zorder=2))
        ax0.text(cx + cw_ / 2, ytop + ch_ / 2, nm, ha="center", va="center", fontsize=17, fontweight="bold",
                 color="white" if on else VERM, zorder=3)
        # the state of each algorithm in the memory below, as a small slot
        ax0.add_patch(FancyBboxPatch((cx + 0.15, yb), cw_ - 0.3, 0.42, boxstyle="round,pad=0,rounding_size=0.06",
                                     fc="white", ec=VERM if on else PANEL_EDGE, lw=1.6, zorder=3))
        for b_ in range(3):
            hh = 0.08 + 0.22 * np.random.default_rng(j * 3 + b_).random()
            ax0.add_patch(plt.Rectangle((cx + 0.27 + b_ * 0.17, yb + 0.07), 0.11, hh, color=VERM if on else
                                        VERM_SOFT, lw=0, zorder=4))
    pbox(x + 0.1, yb - 0.08, 3 * cw_ + 0.4, 0.58, fc=PANEL)
    ax0.text(x + 0.1 + (3 * cw_ + 0.4) / 2, yb - 0.08 - CAP_GAP, "Saved states", ha="center", va="top", fontsize=18,
             color=DARK)
    ax0.add_patch(FAP((x + 0.15 + 1.5 * cw_ + 0.15, ytop - 0.05), (x + 0.15 + 1.5 * cw_ + 0.15, yb + 0.56),
                      arrowstyle="<|-|>", mutation_scale=14, color=DARK, lw=1.8, zorder=5))
    ax0.text(x + 0.15 + 1.5 * cw_ + 0.28, (ytop + yb + 0.5) / 2, "Save, restore", ha="left", va="center",
             fontsize=18, color=DARK)
    caption(2, ["Each method’s own state", "kept across switches"])
    _check_margin(fig, "handover", right=FW, left=0)
    fig.savefig(OUT / "handover.png", transparent=True, bbox_inches=None)
    plt.close(fig)


# ── 2026-12-01 background end on two slides: goal and problem, then the approaches of the field ──────────
GP = dict(FW=12.0, P=2.8, y0=1.05, blocks=((0.0, 4.3), (4.5, 12.0)))   # build_deck.s_goal places the headers


def goal_problem():
    """Slide 7: the goal (a population that reaches the optimum) and the problem (two landscapes that need
    different searches), as on the old Goal / Problem / Approach slide but larger."""
    rng = np.random.default_rng(3)
    val, R = rotated_valley(theta=35, cond=40)
    INKC, MID = "#2F3A45", "#7F8E9C"
    P, y0 = GP["P"], GP["y0"]
    FW, FH = GP["FW"], y0 + P + 0.03
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    cap = dict(ha="center", va="top", fontsize=19, color=DARK, linespacing=1.0)
    (g0, g1), (p0, p1) = GP["blocks"]
    xg = (g0 + g1) / 2 - P / 2
    g = fig.add_axes([xg / FW, y0 / FH, P / FW, P / FH])
    f = _Trend()
    landscape(g, f, 4.0, n_levels=9, log=False)
    start = rng.uniform(-3.3, 3.3, (12, 2))
    end = f.c + 0.35 * rng.standard_normal((12, 2))
    for a_, b_ in zip(start, end):
        g.plot(*np.c_[a_, b_], color="white", lw=0.9, alpha=0.55, zorder=5)
    g.scatter(*start.T, s=34, facecolors="white", edgecolors=INKC, linewidths=1.3, zorder=6)
    points(g, end, INKC, s=48, z=8)
    ax0.text(xg + P / 2, y0 - CAP_GAP, "Rules for new points\nand the population", **cap)
    G = 0.55
    xs = [(p0 + p1) / 2 - P - G / 2, (p0 + p1) / 2 + G / 2]
    a = fig.add_axes([xs[0] / FW, y0 / FH, P / FW, P / FH])
    landscape(a, Rastrigin(), 3.2, n_levels=8, log=False)
    points(a, rng.uniform(-2.9, 2.9, (14, 2)), INKC, s=50, z=8)
    b = fig.add_axes([xs[1] / FW, y0 / FH, P / FW, P / FH])
    landscape(b, val, 3.0)
    m = -1.6 * R[:, 0]; C = R @ np.diag([1.0, 0.04]) @ R.T
    _ellipse(b, m, 0.45 * C, INKC, lw=2.8)      # the same dark as the spread points: two searches, neither
    points(b, m + rng.standard_normal((10, 2)) @ np.linalg.cholesky(0.2 * C).T, INKC, s=70, z=8)   # one greyed out
    _arrow(b, m, m + 0.9 * R[:, 0], INKC, lw=2.8, ms=20)
    for k, (title, need, c) in enumerate([("Many local minima", "Wide spread", INKC),
                                          ("Elongated valley", "Diagonal steps", INKC)]):
        ax0.text(xs[k] + P / 2, y0 - CAP_GAP, title, ha="center", va="top", fontsize=19, color=DARK)
        ax0.text(xs[k] + P / 2, y0 - CAP_GAP - 0.36, need, ha="center", va="top", fontsize=19, color=c,
                 fontweight="bold")
    fig.savefig(OUT / "goal_problem.png", transparent=True, bbox_inches=None)
    plt.close(fig)


# three cards in figure inches; the titles, sub-lines and the captions under the panels are slide text (they carry
# citation numbers). Card 1 holds a 2 x 2 grid of small panels, cards 2 and 3 two larger panels each.
AP = dict(FW=12.0, FH=4.7, cards=((0.0, 4.1), (4.25, 8.05), (8.2, 12.0)), head=1.0, P1=1.27, P2=1.65, gap=0.25,
          cap1=0.34, cap2=0.62)
AP_PARENTS = [0, 1, 3, 4, 7, 9]        # six of the ten points of slide 6 at g = 0
AP_DE = (1, 3, 7)                       # x_r1, x_r3 -> x_r2 of the difference rule
OTHER = "#CC79A7"                       # Okabe-Ito reddish purple: rules that are neither ES nor DE (PSO, GA)


def _ap_layout():
    """Panels as (card, x, y, size), and caption positions (x centre, y top, lines). Card 1: a 2 x 2 grid with
    one-line captions; cards 2 and 3: two panels with two-line captions, centred in the body."""
    FH, head = AP["FH"], AP["head"]
    body_top, body_bot = FH - head, 0.15
    pan = []
    x0, x1 = AP["cards"][0]; P = AP["P1"]; g = AP["gap"]
    pitch1 = 1.8                                  # wide enough for the one-line captions "CMA-ES 2001 [n]" and "DE 1997 [n]"
    xl = (x0 + x1) / 2 - pitch1 / 2 - P / 2
    h1 = 2 * (P + CAP_GAP + AP["cap1"]) + 0.1
    ytop = body_bot + (body_top - body_bot + h1) / 2
    for r in range(2):
        for c in range(2):
            y = ytop - P - r * (P + CAP_GAP + AP["cap1"] + 0.1)
            pan.append((0, xl + c * pitch1, y, P))
    P = AP["P2"]
    h2 = P + CAP_GAP + AP["cap2"]
    y = body_bot + (body_top - body_bot - h2) / 2 + CAP_GAP + AP["cap2"]
    for k in (1, 2):
        x0, x1 = AP["cards"][k]
        xl = (x0 + x1) / 2 - P - g / 2
        for c in range(2):
            pan.append((k, xl + c * (P + g), y, P))
    return pan


def _ap_ipop():
    """Real pycma runs on the landscape of slide 6 from the parent at (-2.58, -2.22): 6 points per generation with
    sigma 0.5 (stops in the local minimum next to the optimum), and a restart with 24 points and sigma 1.5 (the
    IPOP idea: restart with a larger population), which reaches the optimum. Seed 2. Returns the two mean paths."""
    E = _ea_gen(); f = E["f"]; x0 = E["snaps"][0][AP_PARENTS][2]

    def run(s0, lam):
        es = cma.CMAEvolutionStrategy(list(x0), s0, dict(popsize=lam, verbose=-9, seed=2, tolfun=1e-10, tolx=1e-10))
        path = [np.array(es.mean)]
        while not es.stop() and len(path) < 300:
            X = es.ask(); es.tell(X, [f(np.asarray(x)) for x in X]); path.append(np.array(es.mean))
        return np.array(path)
    return run(0.5, 6), run(1.5, 24)


def approaches():
    """Slide 8: the three directions of research on the same landscape and the same six parents (slide 6, g = 0).
    1 new rules for new points: normal distribution (CMA-ES), difference of two points (DE), velocity toward the
    bests (PSO), crossover of two parents (GA, blend crossover). 2 an existing method improved: CMA-ES with 6
    points stops in a local minimum; a restart with a larger population (IPOP) reaches the optimum (real runs).
    3 both rules on one population and the share of new points."""
    from matplotlib.patches import FancyBboxPatch
    E = _ea_gen()
    f, lim = E["f"], E["lim"]
    P0 = E["snaps"][0]; Par = P0[AP_PARENTS]
    fit = np.array([f(p) for p in Par])
    FW, FH = AP["FW"], AP["FH"]
    fig = plt.figure(figsize=(FW, FH))
    ax0 = fig.add_axes([0, 0, 1, 1]); ax0.set_xlim(0, FW); ax0.set_ylim(0, FH); ax0.axis("off")
    for k, (x0, x1) in enumerate(AP["cards"]):
        lit = k == 2
        ax0.add_patch(FancyBboxPatch((x0 + 0.01, 0.02), x1 - x0 - 0.02, FH - 0.04,
                                     boxstyle="round,pad=0,rounding_size=0.15", fc="white" if lit else PANEL,
                                     ec=DARK if lit else PANEL_EDGE, lw=2.2 if lit else 1.0, zorder=0))
    PG = "#5A6470"
    pan = _ap_layout()

    def panel(i, parents=True):
        _, x, y, P = pan[i]
        a = fig.add_axes([x / FW, y / FH, P / FW, P / FH])
        landscape(a, f, lim, n_levels=7, log=False)
        a.add_patch(plt.Rectangle((0, 0), 1, 1, transform=a.transAxes, color="white", alpha=0.4, lw=0, zorder=3))
        if parents:
            points(a, Par, PG, s=30 if P < 1.5 else 40, z=6)
        return a
    small = lambda a: a.get_position().width * FW < 1.5
    best = Par[np.argsort(fit)[:3]]
    m, C = best.mean(0), np.cov(best.T) + 0.15 * np.eye(2)
    C = C * (2.0 / (2 * np.sqrt(np.linalg.eigvalsh(C).max()))) ** 2
    for sd in range(200):
        rng = np.random.default_rng(sd)
        samples = m + rng.standard_normal((4, 2)) @ np.linalg.cholesky(0.45 * C).T
        d = np.linalg.norm(samples[:, None] - np.vstack([Par, samples])[None], axis=2)
        d[np.arange(4), len(Par) + np.arange(4)] = 9
        if d.min() > 0.55 and np.all(np.abs(samples) < lim - 0.4) and np.linalg.norm(samples - f.c, axis=1).min() > 0.45:
            break
    r1, r3, r2 = (P0[i] for i in AP_DE)
    # card 1: four rules
    a = panel(0)                                              # normal distribution
    _ellipse(a, m, C, BLUE, lw=2.0, z=7); points(a, samples, BLUE, s=34, z=8)
    a = panel(1)                                              # difference of two points
    _arrow(a, r3, r2, DARK, lw=1.6, ms=10)
    v = r1 + 0.5 * (r2 - r3); _arrow(a, r1, v, VERM, lw=2.0, ms=11); points(a, v, VERM, s=46, z=9)
    a = panel(2)                                              # PSO: velocity pulled toward the own and the swarm best
    x = Par[1]; pb = x + np.array([1.0, 1.23]); gb = Par[np.argmin(fit)]   # own best (hollow), swarm best (a parent)
    vold = np.array([0.3, 0.5])
    vnew = 0.4 * vold + 0.6 * (pb - x) + 0.35 * (gb - x)
    for t_ in (pb, gb):
        a.plot(*np.c_[x, t_], color=OTHER, lw=1.2, ls=(0, (3, 2)), zorder=7)
    a.scatter(*pb, s=40, facecolors="white", edgecolors=OTHER, linewidths=1.8, zorder=8)
    _arrow(a, x, x + vnew, OTHER, lw=2.0, ms=11); points(a, x + vnew, OTHER, s=46, z=9)
    a = panel(3)                                              # GA: blend crossover of the two best parents
    p1, p2 = Par[np.argsort(fit)[:2]]
    lo, hi = np.minimum(p1, p2), np.maximum(p1, p2); ext = 0.25 * (hi - lo)
    a.add_patch(plt.Rectangle(lo - ext, *(hi - lo + 2 * ext), fill=False, ec=OTHER, lw=1.4, ls=(0, (3, 2)), zorder=7))
    for sd in range(100):                         # three children in the box, clear of the star and the parents
        rng = np.random.default_rng(sd)
        kids = lo - ext + rng.random((3, 2)) * (hi - lo + 2 * ext)
        dk = np.linalg.norm(kids[:, None] - np.vstack([Par, kids])[None], axis=2); dk[np.arange(3), len(Par) + np.arange(3)] = 9
        if np.linalg.norm(kids - f.c, axis=1).min() > 0.6 and dk.min() > 0.6:
            break
    points(a, kids, OTHER, s=40, z=9)
    # card 2: CMA-ES and the same CMA-ES with a restart with a larger population
    pa, pb_ = _ap_ipop()
    for i, paths in ((4, [(pa, BLUE, 1.0)]), (5, [(pa, "#9AA5B0", 0.9), (pb_, BLUE, 1.0)])):
        a = panel(i, parents=False)
        points(a, Par, PG, s=40, z=6)
        for p_, col, al in paths:
            a.plot(*p_.T, color=col, lw=2.4, alpha=al, zorder=7, solid_capstyle="round")
            a.plot(*p_[-1], "o", ms=9, color=col, mec="white", mew=1.4, zorder=9)
        a.plot(*pa[0], "o", ms=10, mfc="white", mec=DARK, mew=2.0, zorder=10)
    # card 3: both rules on one population, and the share of new points
    import itertools
    a = panel(6)
    _ellipse(a, m, C, BLUE, lw=2.4, z=7); points(a, samples[:3], BLUE, s=50, z=8)
    V = []
    for i, j, k in itertools.permutations(range(len(Par)), 3):
        w = Par[i] + 0.5 * (Par[j] - Par[k])
        if (np.all(np.abs(w) < lim - 0.5) and np.min(np.linalg.norm(Par - w, axis=1)) > 0.6
                and np.linalg.norm(w - f.c) > 0.6 and all(np.linalg.norm(w - u) > 1.0 for u in V + list(samples[:3]))):
            V.append(w)
        if len(V) == 3:
            break
    points(a, np.array(V), VERM, s=50, z=8)
    _, xb, yb, P = pan[7]
    bx = xb + P / 2 - 0.3
    for y0_, h_, c_ in ((yb, 0.6 * P, VERM), (yb + 0.6 * P, 0.4 * P, BLUE)):
        ax0.add_patch(plt.Rectangle((bx, y0_), 0.6, h_, color=c_, lw=0, zorder=2))
    _check_margin(fig, "approaches", right=FW, left=0)
    fig.savefig(OUT / "approaches.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def reward_rule():
    """The two focuses of the learned methods as three columns read left to right: the new points of one
    generation (one strip per operator), the three measures of reward computed from them, and the three rules that
    turn the success rates into a choice. The values are those of reward_kinds and rule_kinds."""
    from matplotlib.colors import to_rgba
    from matplotlib.patches import FancyBboxPatch
    trials = {"DE 1": [0.05, 0.22, 0.1, 0.25, 0.08] + [0] * 5,
              "DE 2": [0.2, 0.65, 0.35] + [0] * 7,
              "ES": [2.0] + [0] * 3}
    cols = [c for _, c in OPS3]; names = [nm for nm, _ in OPS3]
    FW, FH = 12.0, 4.68
    head, bh, bg = 0.45, 1.33, 0.11                   # column titles, block height, gap between blocks
    X = [(0.0, 2.0), (2.55, 5.0), (6.25, 11.95)]     # the three columns
    ys = [FH - head - (k + 1) * bh - k * bg for k in range(3)]   # block bottoms, top to bottom
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis("off")
    for (x0, x1), t in zip(X, ["New points", "Reward", "Operator choice"]):
        ax.text((x0 + x1) / 2, FH - head + 0.12, t, ha="center", va="bottom", fontsize=19, color=DARK,
                fontweight="bold", linespacing=1.0)

    def block(c, k, title=None, fc=PANEL):
        x0, x1 = X[c]
        ax.add_patch(FancyBboxPatch((x0, ys[k]), x1 - x0, bh, boxstyle="round,pad=0,rounding_size=0.1", fc=fc,
                                    ec="none", zorder=0))
        if title:
            ax.text((x0 + x1) / 2, ys[k] + bh - 0.2, title, ha="center", va="center", fontsize=18, color=DARK,
                    fontweight="bold")

    def bars(rect, vals, hi, fmt="{:.2f}", top=None, extra=None):
        a = fig.add_axes([rect[0] / FW, rect[1] / FH, rect[2] / FW, rect[3] / FH])
        a.bar(range(3), vals, color=cols, width=0.6)
        if extra is not None:
            a.bar(range(3), extra, bottom=vals, color=[to_rgba(c, 0.15) for c in cols], edgecolor=cols, hatch="//",
                  width=0.6, lw=0)
        tops = vals + (extra if extra is not None else 0)
        top = top or max(tops) * 1.45
        if extra is None:
            for i, v in enumerate(vals):
                a.text(i, tops[i] + top * 0.03, M(fmt.format(v)), ha="center", va="bottom", fontsize=18, color=DARK)
        a.set_ylim(0, top); a.set_yticks([]); a.set_xticks([]); a.set_facecolor("none"); a.set_xlim(-0.6, 2.6)
        for i, nm in enumerate(names):
            a.annotate(nm, (i, 0), xycoords=("data", "axes fraction"), xytext=(0, -4), textcoords="offset points",
                       ha="center", va="top", fontsize=18, color=DARK if i == hi else GRAY,
                       fontweight="bold" if i == hi else "normal")
        for sp in ("top", "right", "left"):
            a.spines[sp].set_visible(False)
        a.tick_params(length=0)
    # column 1: one strip per operator, its name on top, its new points below (filled = improved, size = gain)
    tints = {"DE 1": "#FBF0E7", "DE 2": "#F7DECB", "ES": "#E2EEF7"}
    rad = lambda g: 0.075 + 0.11 * np.sqrt(g / 2.0) if g > 0 else 0.045   # smallest improved > not improved
    for k, (nm, col) in enumerate(OPS3):
        block(0, k, nm, fc=tints[nm])
        rs = [rad(g) for g in trials[nm]]; sp_ = 0.035
        w = sum(2 * r for r in rs) + sp_ * (len(rs) - 1)
        cx = sum(X[0]) / 2 - w / 2; yc = ys[k] + 0.5
        for g, r in zip(trials[nm], rs):
            cx += r
            if g > 0:
                ax.add_patch(Circle((cx, yc), r, color=col, ec="white", lw=1.0, zorder=3))
            else:
                ax.add_patch(Circle((cx, yc), r, fc="white", ec="#B8C0C8", lw=1.3, zorder=3))
            cx += r + sp_
    # column 2: three measures of reward from the same points
    defs = [("Success rate", lambda t: np.mean(np.array(t) > 0), "{:.2f}"),
            ("Survivors", lambda t: float(np.sum(np.array(t) > 0)), "{:.0f}"),
            ("Improvement", lambda t: float(np.sum(t)), "{:.1f}")]
    for k, (name, fn, fmt) in enumerate(defs):
        block(1, k, name)
        q = np.array([fn(trials[nm]) for nm, _ in OPS3])
        bars((X[1][0] + 0.15, ys[k] + 0.31, X[1][1] - X[1][0] - 0.3, bh - 0.7), q, int(np.argmax(q)), fmt=fmt)
    # column 3: three rules fed with the success rates; bars on the left, the formula on the right
    q = np.array([0.5, 0.3, 0.25]); K, pmin = 3, 0.1
    pm = pmin + (1 - K * pmin) * q / q.sum()
    pmax = 1 - (K - 1) * pmin; ap = np.array([pmax, pmin, pmin])
    n = np.array([40, 15, 3]); c = 0.35 * np.sqrt(2); bonus = c * np.sqrt(np.log(n.sum()) / n)   # t = n.sum()
    specs = [("Probability matching", pm, 0, None, r"p_k = p_{\min} + (1 - K p_{\min})\,\dfrac{q_k}{\Sigma_j\, q_j}"),
             ("Adaptive pursuit", ap, 0, None, r"p_{\mathrm{best}} \rightarrow p_{\max}"),
             ("UCB bandit", q, int(np.argmax(q + bonus)), bonus, r"k^* = \arg\max_k\ \hat{q}_k + c \sqrt{\ln t / n_k}")]
    bwid = 1.95
    for k, (name, vals, hi, extra, eq) in enumerate(specs):
        block(2, k, name)
        bars((X[2][0] + 0.1, ys[k] + 0.31, bwid, bh - 0.7), vals, hi, top=1.1, extra=extra)
        ax.text((X[2][0] + 0.1 + bwid + X[2][1]) / 2, ys[k] + 0.58, f"${eq}$", ha="center", va="center", fontsize=18,
                color=DARK)
    # arrows: the points feed every measure; the success rates feed every rule
    def bracket(x, label=None, src=None):
        ya, yb = ys[2] + bh / 2, ys[0] + bh / 2
        ax.plot([x, x], [ya, yb], color=GRAY, lw=1.6, solid_capstyle="round")
        for k in range(3):
            ax.add_patch(FancyArrowPatch((x, ys[k] + bh / 2), (x + 0.22, ys[k] + bh / 2), arrowstyle="-|>",
                                         mutation_scale=13, color=GRAY, lw=1.6, shrinkA=0, shrinkB=0))
    xb1 = X[1][0] - 0.27
    ax.add_patch(FancyArrowPatch((X[0][1] + 0.06, ys[1] + bh / 2), (xb1, ys[1] + bh / 2), arrowstyle="-",
                                 color=GRAY, lw=1.6, shrinkA=0, shrinkB=0))
    bracket(xb1)
    xb2 = X[2][0] - 0.27
    ax.add_patch(FancyArrowPatch((X[1][1] + 0.06, ys[0] + bh / 2), (xb2, ys[0] + bh / 2), arrowstyle="-",
                                 color=GRAY, lw=1.6, shrinkA=0, shrinkB=0))
    bracket(xb2)
    ax.text((X[1][1] + xb2) / 2 - 0.09, ys[0] + bh / 2 - 0.12, "Success\nrates\n" + r"$q_k$", ha="center", va="top",
            fontsize=18, color=GRAY, linespacing=1.0)
    _check_margin(fig, "reward_rule", right=FW, left=0)
    fig.savefig(OUT / "reward_rule.png", transparent=True, bbox_inches=None)
    plt.close(fig)


def coop_icons():
    """Five small pictures for the cooperation side of the bridge slide (coop_icon_0..4.png): shared population,
    eigen crossover, exchange of best points, stage handover and saved states."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch as FAP
    W, H = 1.4, 0.9

    def canvas():
        fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H)
        ax.axis("off"); ax.set_aspect("equal"); return fig, ax

    def box(ax, x, y, w, h, fc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=PANEL_EDGE,
                                    lw=1.2))
    dot = lambda ax, x, y, c, s=40: ax.scatter([x], [y], s=s, color=c, edgecolors="white", linewidths=0.8, zorder=5)
    # 0 shared population: one ellipse learned from blue and vermillion points
    fig, ax = canvas()
    ax.add_patch(Ellipse((0.7, 0.45), 1.15, 0.42, angle=25, fill=False, ec=BLUE, lw=2.0, zorder=4))
    for (x, y), c in zip([(0.35, 0.3), (0.55, 0.42), (0.9, 0.57), (0.62, 0.52), (0.8, 0.43), (1.05, 0.62)],
                         [VERM, BLUE, VERM, VERM, BLUE, BLUE]):
        dot(ax, x, y, c)
    fig.savefig(OUT / "coop_icon_0.png", transparent=True); plt.close(fig)
    # 1 eigen crossover: the crossover rectangle turned along the valley
    fig, ax = canvas()
    R = np.array([[np.cos(0.55), -np.sin(0.55)], [np.sin(0.55), np.cos(0.55)]])
    xi, v = np.array([0.35, 0.22]), np.array([0.35, 0.22]) + R @ np.array([0.62, 0.3])
    c1, c2 = xi + R @ np.array([0.62, 0]), xi + R @ np.array([0, 0.3])
    ax.plot(*np.array([xi, c1, v, c2, xi]).T, color=VERM, lw=1.6, ls=(0, (3, 2)))
    dot(ax, *xi, DARK, 46); ax.scatter(*v, s=46, facecolors="white", edgecolors=VERM, linewidths=2, zorder=5)
    for c_ in (c1, c2):
        ax.scatter(*c_, s=46, marker="s", color=VERM, edgecolors="white", linewidths=0.8, zorder=5)
    fig.savefig(OUT / "coop_icon_1.png", transparent=True); plt.close(fig)
    # 2 exchange of best points between two populations
    fig, ax = canvas()
    box(ax, 0.05, 0.12, 0.5, 0.66); box(ax, 0.85, 0.12, 0.5, 0.66)
    dot(ax, 0.3, 0.45, DARK, 50); dot(ax, 1.1, 0.45, DARK, 50)
    ax.add_patch(FAP((0.58, 0.6), (0.82, 0.6), arrowstyle="-|>", mutation_scale=10, color=DARK, lw=1.4))
    ax.add_patch(FAP((0.82, 0.3), (0.58, 0.3), arrowstyle="-|>", mutation_scale=10, color=DARK, lw=1.4))
    fig.savefig(OUT / "coop_icon_2.png", transparent=True); plt.close(fig)
    # 3 stage handover: three stages in a row
    fig, ax = canvas()
    for k in range(3):
        box(ax, 0.05 + k * 0.47, 0.15, 0.32, 0.6, fc=TINTS[BLUE] if k == 1 else "white")
        if k < 2:
            ax.add_patch(FAP((0.39 + k * 0.47, 0.45), (0.5 + k * 0.47, 0.45), arrowstyle="-|>", mutation_scale=9,
                             color=DARK, lw=1.3))
    fig.savefig(OUT / "coop_icon_3.png", transparent=True); plt.close(fig)
    # 4 saved states: one slot per algorithm, the one in use outlined
    fig, ax = canvas()
    for k in range(3):
        x = 0.05 + k * 0.46
        ax.add_patch(FancyBboxPatch((x, 0.2), 0.38, 0.5, boxstyle="round,pad=0,rounding_size=0.05", fc="white",
                                    ec=VERM if k == 1 else PANEL_EDGE, lw=1.8 if k == 1 else 1.2))
        for j, h in enumerate([0.18, 0.3, 0.22]):
            ax.add_patch(plt.Rectangle((x + 0.06 + j * 0.1, 0.27), 0.07, h, color=VERM if k == 1 else VERM_SOFT, lw=0))
    fig.savefig(OUT / "coop_icon_4.png", transparent=True); plt.close(fig)
