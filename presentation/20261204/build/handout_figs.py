"""Handout versions of three slide figures, drawn for one column of the A4 handout (about 85 mm wide), so the
labels print at about 7 pt instead of 5 pt. Same runs as the slide figures; only the layout differs: the row
labels sit above each row instead of in a left column, so the panels can use the whole width.

    cd presentation/20261204/build && ../../../.venv/bin/python3 handout_figs.py

Writes figs/de_run_strip_handout.png, figs/cma_vs_iso_strip_handout.png and figs/spacma_fcp_handout.png.
The FCP figure uses core/optimizers/lshade_spacma.py, the implementation behind the BBOB results (not the
simplified spacma.py of the slides); its data are cached in ../figs/data/spacma_fcp_full.json.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from style import BLUE, DARK, GRAY, OUT, VERM, M, Rastrigin, clean, landscape, points, rotated_valley
from figs import _cma_rastrigin, _de_rastrigin, _ellipse

FW = 7.2            # inches; printed at about 3.35 in, so 15 pt here is about 7 pt on paper
FS, FS_T = 15, 16   # label and title sizes
DATA = OUT.parent.parent / "figs" / "data"


def _strip(rows, titles, draw, path, P_lim, head="", gap=0.18):
    """Two rows of four panels with a label line above each row and the column titles above the first."""
    Gp, side = 0.22, 0.05
    P = (FW - 2 * side - 3 * Gp) / 4
    lab, top = 0.34, 0.36
    FH = top + 2 * (lab + P) + gap + 0.05
    fig = plt.figure(figsize=(FW, FH))
    for r_, (name, col, note) in enumerate(rows):
        y = FH - top - (r_ + 1) * (lab + P) - r_ * gap
        t = fig.text(side / FW, (y + P + 0.07) / FH, name, ha="left", va="bottom", fontsize=FS_T, color=col,
                     fontweight="bold")
        if note:                                     # right after the name, one space apart
            x1 = t.get_window_extent(fig.canvas.get_renderer()).x1 / fig.dpi + 0.12
            fig.text(x1 / FW, (y + P + 0.07) / FH, note, ha="left", va="bottom", fontsize=FS, color="#4A4A4A")
        for k in range(4):
            a = fig.add_axes([(side + k * (P + Gp)) / FW, y / FH, P / FW, P / FH])
            draw(a, r_, k)
            a.set_xlim(-P_lim, P_lim); a.set_ylim(-P_lim, P_lim)
            if r_ == 0:
                fig.text((side + k * (P + Gp) + P / 2) / FW, (FH - top + 0.08) / FH, titles[k], ha="center",
                         va="bottom", fontsize=FS_T, color=DARK)
            if k < 3:
                fig.add_artist(plt.Line2D([(side + k * (P + Gp) + P + Gp / 2) / FW], [(y + P / 2) / FH],
                                          marker=">", ms=7, color=DARK, mec="none"))
    if head:
        fig.text(side / FW, (FH - top + 0.08) / FH, head, ha="left", va="bottom", fontsize=FS, color="#4A4A4A")
    fig.savefig(path, transparent=True, bbox_inches=None)
    plt.close(fig)


def de_run_strip_handout(runs=100):
    """As figs.de_run_strip: DE (30 points) and pycma (6 points) on the 2-D Rastrigin function."""
    lim, gens = 3.2, [0, 3, 10, 30]
    evals = [30 * (g + 1) for g in gens]
    hit = lambda x: np.linalg.norm(x) < 0.5
    de_ok = sum(hit(fr[-1][np.argmin(ft)]) for fr, ft in (_de_rastrigin(s_, 30) for s_ in range(runs)))
    cma_ok = sum(hit(_cma_rastrigin(s_, evals[-1])[1]) for s_ in range(runs))
    de_frames, _ = _de_rastrigin(5, 30)

    def typical(s_):
        run, xb = _cma_rastrigin(s_, evals[-1])
        path = np.array([r[0] for r in run])
        return not hit(xb) and np.abs(path).max() < 2.9 and np.linalg.norm(path[0] - path[-1]) > 1.0
    seed = next(s_ for s_ in range(runs) if typical(s_))
    cma_run, _ = _cma_rastrigin(seed, evals[-1])
    f = Rastrigin()

    def draw(a, r_, k):
        landscape(a, f, 1.06 * lim, n_levels=7, log=False)
        e = evals[k]
        if r_ == 0:
            points(a, de_frames[gens[k]], VERM, s=14, z=8)
        else:
            j = max(0, int(np.ceil(e / 6)) - 1)
            path = np.array([cma_run[i][0] for i in range(j + 1)])
            a.plot(*path.T, color=DARK, lw=1.0, alpha=0.7, zorder=5)
            m, s_, C, X = cma_run[j]
            _ellipse(a, m, 0.25 * s_ * s_ * C, BLUE, lw=1.4)
            points(a, X, BLUE, s=14, z=8)
        a.plot(0, 0, marker="*", ms=9, color=DARK, mec="white", mew=0.8, zorder=9)

    rows = [("DE", VERM, f"near the optimum in {de_ok} of {runs} runs"),
            ("CMA-ES", BLUE, f"near the optimum in {cma_ok} of {runs} runs")]
    _strip(rows, [M(f"{evals[0]}") + " evaluations"] + [M(f"{e:,}") for e in evals[1:]], draw, OUT / "de_run_strip_handout.png", 1.06 * lim)
    print("de_run_strip_handout: DE", de_ok, "CMA-ES", cma_ok, "of", runs)


def cma_vs_iso_strip_handout():
    """As figs.cma_vs_iso_strip: a fixed circular distribution and CMA-ES on the elongated valley."""
    from anim import _run_cma
    f, R = rotated_valley()
    x0 = -4.0 * R[:, 0] + 0.25 * R[:, 1]
    G = 26
    runs = [_run_cma(f, x0, 0.25, G, seed=5, popsize=10, CMA_on=0),
            _run_cma(f, x0, 0.25, G, seed=5, popsize=10, CMA_active=False)]
    cols = ["#5A5A5A", BLUE]
    gens = [0, 4, 9, 18]

    def draw(a, r_, k):
        g = gens[k]
        landscape(a, f, 4.8, res=250)
        path = np.array([runs[r_][j][0] for j in range(g + 1)])
        a.plot(*path.T, color=DARK, lw=1.1, alpha=0.7, zorder=5)
        m, s_, C, X = runs[r_][g]
        points(a, X, cols[r_], s=7, z=8)
        _ellipse(a, m, s_ * s_ * C, cols[r_], lw=1.3, z=9)

    rows = [("Circle only", cols[0], "covariance learning off"), ("CMA-ES", BLUE, "")]
    _strip(rows, [M(f"g = {g}") for g in gens], draw, OUT / "cma_vs_iso_strip_handout.png", 4.8)


def _fcp_data():
    """FCP over the run of core/optimizers/lshade_spacma.py, 10 variables, 30,000 evaluations, seeds 1-5."""
    cache = DATA / "spacma_fcp_full.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        if "solved_at" in d.get("Many local minima", {}):
            return d
    sys.path.insert(0, str(OUT.parents[3]))
    from core.benchmarks import BenchmarkFunction
    from core.optimizers.lshade_spacma import LSHADESPACMAOptimizer
    D, budget = 10, 30_000
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    sc = 1e4 ** (np.arange(D) / (D - 1))
    funcs = {"Many local minima": lambda x: float(10 * D + np.sum(x * x - 10 * np.cos(2 * np.pi * x))),
             "Elongated in a diagonal direction": lambda x: float(np.sum(sc * (Q @ x) ** 2))}
    grid = np.linspace(0, budget, 241)
    out = {"setup": "core/optimizers/lshade_spacma.py (the implementation behind the BBOB results), D 10, "
                    "30000 evaluations, bounds [-5, 5], seeds 1-5. fcp = mean of the FCP memory, the expected "
                    "share of new points from L-SHADE; share = the realised share; solved_at = evaluations "
                    "when the error first fell below 1e-8", "grid": grid.tolist()}
    for name, f in funcs.items():
        S, Fm, T = [], [], []
        for seed in range(1, 6):
            b = BenchmarkFunction(name=name, func=f, bounds=(-5.0, 5.0), optimum=0.0, category="x", dim=D)
            o = LSHADESPACMAOptimizer(b, seed=seed)
            r = o.optimize(max_evals=budget)
            L = np.array(o.fcp_log)
            S.append(np.interp(grid, L[:, 0], L[:, 2])); Fm.append(np.interp(grid, L[:, 0], L[:, 1]))
            hb = np.minimum.accumulate(np.array(r.history_f))
            T.append(int(np.argmax(hb < 1e-8)) + 1 if (hb < 1e-8).any() else None)
        out[name] = {"fcp": np.mean(Fm, 0).tolist(), "share": np.mean(S, 0).tolist(), "solved_at": T}
    cache.write_text(json.dumps(out, indent=1))
    return out


def spacma_fcp_handout():
    """FCP over the run on two landscapes; the part after the error fell below 1e-8 is shaded."""
    d = _fcp_data()
    grid = np.array(d["grid"])
    names = [("Many local minima", "Rastrigin"), ("Elongated in a diagonal direction", "Rotated ellipsoid")]
    fig, axes = plt.subplots(1, 2, figsize=(FW, 2.75), sharey=True)
    for ax, (key, label) in zip(axes, names):
        S = np.array(d[key]["fcp"])
        ax.fill_between(grid, 0, S, color=VERM, lw=0)
        ax.fill_between(grid, S, 1, color=BLUE, lw=0)
        for lim_ in (0.2, 0.8):
            ax.axhline(lim_, color="white", lw=1.0, ls=(0, (4, 3)), zorder=3)
        t = float(np.median(d[key]["solved_at"]))
        ax.axvspan(t, grid[-1], color="white", alpha=0.72, lw=0, zorder=4)
        if grid[-1] - t > 10_000:                    # only where the pale part is wide enough for the label
            ax.text((t + grid[-1]) / 2, 0.5, "error\n" + M(r"< 10^{-8}"), ha="center", va="center", fontsize=FS,
                    color=DARK, zorder=5, linespacing=1.1)
        ax.set_xlim(0, grid[-1]); ax.set_ylim(0, 1)
        ax.set_xticks([0, 15_000, 30_000]); ax.set_xticklabels([M("0"), M("15{,}000"), M("30{,}000")], fontsize=FS)
        ax.get_xticklabels()[0].set_ha("left"); ax.get_xticklabels()[-1].set_ha("right")   # clear of the other panel
        ax.set_xlabel("Evaluations", fontsize=FS, color="#4A4A4A", labelpad=2)
        ax.set_title(label, fontsize=FS_T, color=DARK, pad=5)
        clean(ax)
    axes[1].tick_params(axis="y", length=0)
    axes[0].set_yticks([0, 0.2, 0.5, 0.8, 1]); axes[0].set_yticklabels([M(v) for v in ("0", "0.2", "0.5", "0.8", "1")],
                                                                        fontsize=FS)
    axes[0].text(600, 0.1, "L-SHADE", color="white", fontsize=FS, fontweight="bold", va="center", zorder=6)
    axes[0].text(600, 0.9, "CMA-ES", color="white", fontsize=FS, fontweight="bold", va="center", zorder=6)
    fig.subplots_adjust(wspace=0.12, left=0.07, right=0.98, bottom=0.2, top=0.88)
    fig.savefig(OUT / "spacma_fcp_handout.png", transparent=True, bbox_inches=None)
    plt.close(fig)
    for key, _ in names:
        g = np.array(d["grid"]); s = np.array(d[key]["fcp"])
        print(key, "solved at", d[key]["solved_at"], "FCP every 1,250:", np.round(s[::10], 2))


if __name__ == "__main__":
    de_run_strip_handout(); cma_vs_iso_strip_handout(); spacma_fcp_handout()
