"""Animated figures (GIF) made from real algorithm runs, plus the last frame as PNG
(the PNG is used for the PDF export, where GIFs cannot play).

  cma_vs_iso   : isotropic ES (step-size adaptation only) vs CMA-ES on a rotated valley
  popsize      : CMA-ES with a small vs a large population on 2-D Rastrigin
  lpsr         : DE with linear population size reduction (L-SHADE's schedule) on Rastrigin
"""
import cma
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Ellipse

from style import (BLUE, DARK, GRAY, OUT, VERM, M, Rastrigin, landscape, points,
                   rotated_valley)

FPS = 4


def _save(fig, anim, name, still):
    anim.save(OUT / f"{name}.gif", writer=PillowWriter(fps=FPS), dpi=100 if name != "lpsr" else 140)
    still()     # the PNG (PDF export) shows an informative intermediate frame
    fig.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(fig)


def _run_cma(f, x0, sigma0, gens, **opts):
    es = cma.CMAEvolutionStrategy(list(x0), sigma0, dict(verbose=-9, **opts))
    out = []
    for _ in range(gens):
        X = np.array(es.ask())
        out.append((np.array(es.mean), es.sigma, np.array(es.C), X))
        es.tell(list(X), [f(x) for x in X])
    return out


def _ellipse(ax, color):
    e = Ellipse((0, 0), 1, 1, fill=False, ec=color, lw=3.2, zorder=6)
    ax.add_patch(e)
    return e


def _set_ellipse(e, m, s, C):
    w, V = np.linalg.eigh(C * s * s)
    e.set_center(m); e.width = 4 * np.sqrt(w[1]); e.height = 4 * np.sqrt(w[0])
    e.angle = np.degrees(np.arctan2(V[1, 1], V[0, 1]))


def cma_vs_iso():
    f, R = rotated_valley()
    along, across = R[:, 0], R[:, 1]
    x0 = -4.0 * along + 0.25 * across
    G = 26
    runs = [("Fixed circular distribution", _run_cma(f, x0, 0.25, G, seed=5, popsize=10, CMA_on=0)),
            ("CMA-ES learns the covariance", _run_cma(f, x0, 0.25, G, seed=5, popsize=10, CMA_active=False))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    arts = []
    for ax, (name, _) in zip(axes, runs):
        landscape(ax, f, 4.8)
        ax.set_title(name, fontsize=24, color=BLUE if name.startswith("CMA") else GRAY, pad=8)
        pts = points(ax, np.zeros((1, 2)), BLUE if name.startswith("CMA") else GRAY, s=70)
        ell = _ellipse(ax, BLUE if name.startswith("CMA") else GRAY)
        trail, = ax.plot([], [], color=DARK, lw=1.4, alpha=0.5, zorder=4)
        arts.append((pts, ell, trail, []))
    lab = fig.text(0.5, 0.02, "", ha="center", fontsize=20, color=GRAY)

    def draw(i):
        for (pts, ell, trail, path), (_, run) in zip(arts, runs):
            m, s, C, X = run[i]
            pts.set_offsets(X); _set_ellipse(ell, m, s, C)
            path.append(m); trail.set_data(*np.array(path).T)
        lab.set_text("")

    fig.subplots_adjust(0.01, 0.11, 0.99, 0.93, wspace=0.04)
    anim = FuncAnimation(fig, draw, frames=G)
    _save(fig, anim, "cma_vs_iso", lambda: draw(9))


def popsize():
    f = Rastrigin()
    x0 = np.array([3.6, -3.1])
    G = 30
    runs = [("λ = 6", _run_cma(f, x0, 2.0, G, seed=4, popsize=6)),
            ("λ = 100", _run_cma(f, x0, 2.0, G, seed=4, popsize=100))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    arts = []
    for ax, (name, _) in zip(axes, runs):
        landscape(ax, f, 5.0, n_levels=7, log=False)
        ax.set_title(f"CMA-ES, {name}", fontsize=24, color=BLUE, pad=8)
        arts.append((points(ax, np.zeros((1, 2)), BLUE, s=36), _ellipse(ax, BLUE)))
    lab = fig.text(0.5, 0.02, "", ha="center", fontsize=20, color=GRAY)

    def draw(i):
        for (pts, ell), (_, run) in zip(arts, runs):
            m, s, C, X = run[i]
            pts.set_offsets(X); _set_ellipse(ell, m, s, C)
        lab.set_text(f"generation {i + 1}  ·  2-D Rastrigin  ·  one run each")

    fig.subplots_adjust(0.01, 0.07, 0.99, 0.93, wspace=0.04)
    anim = FuncAnimation(fig, draw, frames=G)
    _save(fig, anim, "popsize", lambda: draw(11))


def lpsr():
    """DE (current-to-pbest/1/bin, F = 0.5, CR = 0.9) with L-SHADE's linear size reduction."""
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
            u = np.clip(np.where(mask, v, P[i]), lo, hi)
            fu = f(u); nfe += 1
            if fu <= fit[i]:
                new[i], newf[i] = u, fu
        P, fit = new, newf
        target = round(n0 + (nmin - n0) * nfe / budget)
        if target < len(P):
            keep = np.argsort(fit)[:max(target, nmin)]
            P, fit = P[keep], fit[keep]
        frames.append((P.copy(), nfe))
    # frames evenly spaced in evaluations, so the animation runs at the pace of the budget
    marks = np.linspace(0, budget, 40)
    nfes = np.array([n for _, n in frames])
    frames = [frames[int(np.searchsorted(nfes, m))] if m <= nfes[-1] else frames[-1]
              for m in marks] + [frames[-1]] * 6
    # sized close to its place on the slide (about 4.8 in tall), so labels stay >= 18 pt
    fig = plt.figure(figsize=(4.9, 5.6))
    ax = fig.add_axes([0.06, 0.3, 0.88, 0.62])
    landscape(ax, f, 5.0, n_levels=7, log=False)
    ax.set_title("Many local minima", fontsize=20, color=DARK, pad=6)
    ax.add_patch(plt.Rectangle((-5, -5), 10, 10, color="white", alpha=0.45, zorder=5))   # quiet background
    pts = points(ax, frames[0][0], VERM, s=60, z=9)
    bx = fig.add_axes([0.2, 0.07, 0.74, 0.15])
    e = np.linspace(0, budget, 100)
    bx.plot(e, n0 + (nmin - n0) * e / budget, color=VERM, lw=2.4)
    dot, = bx.plot([], [], "o", color=VERM, ms=11, mec="white", mew=1.5)
    bx.set_xlim(0, budget); bx.set_ylim(0, n0 * 1.1)
    bx.set_xticks([]); bx.set_yticks([0, n0])
    bx.set_yticklabels([M(0), M(n0)])
    bx.tick_params(labelsize=21)
    bx.set_ylabel("points", fontsize=21)
    bx.set_xlabel("evaluations used", fontsize=21)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)

    def draw(i):
        X, n = frames[i]
        pts.set_offsets(X)
        dot.set_data([n], [len(X)])

    anim = FuncAnimation(fig, draw, frames=len(frames))
    _save(fig, anim, "lpsr", lambda: draw(14))


if __name__ == "__main__":
    cma_vs_iso(); popsize(); lpsr()


def de_run():
    """DE/rand/1/bin on many local minima (the landscape of slide 4): the population over the run."""
    f = Rastrigin()
    rng = np.random.default_rng(5)
    n, F, CR, G, lim = 30, 0.5, 0.9, 40, 3.2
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
    frames += [frames[-1]] * 6
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    fig.subplots_adjust(0, 0, 1, 1)
    landscape(ax, f, lim, n_levels=7, log=False)
    ax.add_patch(plt.Rectangle((-lim, -lim), 2 * lim, 2 * lim, color="white", alpha=0.4, zorder=5))
    pts = points(ax, frames[0], VERM, s=80, z=8)

    def draw(i):
        pts.set_offsets(frames[i])

    anim = FuncAnimation(fig, draw, frames=len(frames))
    _save(fig, anim, "de_run", lambda: draw(36))
