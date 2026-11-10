"""Figures for the survey handout / slides (English labels only)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.linewidth": 0.6,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
BLUE, ORANGE, GRAY = "#2b6cb0", "#dd6b20", "#718096"


def ill_conditioned():
    """Isotropic vs adapted Gaussian sampling on a rotated ellipsoid."""
    rng = np.random.default_rng(1)
    th = np.deg2rad(35)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    H = R @ np.diag([1.0, 30.0]) @ R.T  # Hessian, condition number 30
    g = np.linspace(-3, 3, 300)
    X, Y = np.meshgrid(g, g)
    P = np.stack([X, Y], -1)
    F = np.einsum("...i,ij,...j->...", P, H, P)
    m = np.array([-1.6, -1.3])
    iso = m + 0.35 * rng.standard_normal((40, 2))
    C = np.linalg.inv(H)
    C /= np.sqrt(np.linalg.det(C))
    ada = m + 0.35 * rng.standard_normal((40, 2)) @ np.linalg.cholesky(C).T

    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.75), sharex=True, sharey=True)
    for ax, pts, title in zip(axes, [iso, ada],
                              ["(a) isotropic N(m, σ²I)", "(b) adapted N(m, σ²C)"]):
        ax.contour(X, Y, F, levels=np.geomspace(0.3, 200, 9), colors=GRAY, linewidths=0.5)
        ax.scatter(*pts.T, s=5, color=ORANGE, zorder=3)
        ax.plot(*m, "k+", ms=7, mew=1.2)
        ax.plot(0, 0, marker="*", color=BLUE, ms=8)
        ax.set_title(title, fontsize=8)
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    fig.savefig(OUT / "ill_conditioned.pdf")
    fig.savefig(OUT / "ill_conditioned.png", dpi=300)


def population_schedules():
    """Population size over the run: IPOP restarts vs L-SHADE linear reduction."""
    D, budget = 10, 100_000
    fig, ax = plt.subplots(figsize=(3.4, 1.5))
    # IPOP: lambda doubles at each restart (restart lengths illustrative)
    lam0 = 4 + int(3 * np.log(D))
    t, lam, xs, ys = 0, lam0, [], []
    lengths = [6000, 9000, 14000, 21000, 50000]
    for L in lengths:
        xs += [t, min(t + L, budget)]
        ys += [lam, lam]
        t += L
        lam *= 2
        if t >= budget:
            break
    ax.step(xs, ys, where="post", color=BLUE, lw=1.2, label="IPOP-CMA-ES (×2 per restart)")
    # L-SHADE: N_init = 18D -> N_min = 4 linearly in evaluations
    e = np.linspace(0, budget, 200)
    ax.plot(e, np.round(18 * D + (4 - 18 * D) * e / budget), color=ORANGE, lw=1.2,
            label="L-SHADE (linear reduction)")
    ax.set_xlabel("function evaluations")
    ax.set_ylabel("population size")
    ax.set_xlim(0, budget); ax.set_ylim(0, 200)
    ax.set_xticks(np.arange(0, budget + 1, 20_000))
    ax.set_xticklabels([f"{v // 1000}k" for v in range(0, budget + 1, 20_000)])
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(OUT / "population_schedules.pdf")
    fig.savefig(OUT / "population_schedules.png", dpi=300)


def rastrigin_structure():
    """1-D Rastrigin: many local optima on top of a global parabola."""
    x = np.linspace(-5, 5, 1000)
    f = 10 + x**2 - 10 * np.cos(2 * np.pi * x)
    fig, ax = plt.subplots(figsize=(3.4, 1.5))
    ax.plot(x, f, color=GRAY, lw=0.9, label="Rastrigin f(x)")
    ax.plot(x, x**2, color=BLUE, lw=1.2, ls="--", label="global structure x²")
    ax.set_xlabel("x"); ax.set_ylabel("f(x)")
    ax.legend(frameon=False, fontsize=7, loc="upper center")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(OUT / "rastrigin.pdf")
    fig.savefig(OUT / "rastrigin.png", dpi=300)


def problem_dependence():
    """ERT to reach f - f_opt <= 1e-8 on all 24 BBOB functions in 10-D, from the COCO archive.

    IPOP-CMA-ES (Ros, BBOB-2010) vs RL-SHADE-10e5 (Tanabe & Fukunaga, BBOB-2015).
    Data extracted by coco_extract.py into data/coco_ert10d.json.
    """
    import json
    d = json.loads((OUT / "data" / "coco_ert10d.json").read_text())
    algs = [("2010/IPOP-CMA-ES_ros_noiseless", "IPOP-CMA-ES", BLUE, "o", -0.17),
            ("2015/RL-SHADE-10e5_Tanabe", "L-SHADE (with restarts)", ORANGE, "s", 0.17)]
    D = 10
    fig, ax = plt.subplots(figsize=(7.0, 1.55))
    groups = [(1, 5, "separable"), (6, 9, "moderate"), (10, 14, "ill-conditioned"),
              (15, 19, "multimodal,\nglobal structure"), (20, 24, "multimodal,\nweak structure")]
    for k, (a, b, lab) in enumerate(groups):
        if k % 2 == 0:
            ax.axvspan(a - 0.5, b + 0.5, color="#edf2f7", zorder=0)
        ax.text((a + b) / 2, 1.02, lab, ha="center", va="bottom", fontsize=6.5, color="#4a5568",
                transform=ax.get_xaxis_transform())
    top = 1.2e7
    for key, lab, c, mk, dx in algs:
        xs, ys, xu = [], [], []
        for f in range(1, 25):
            r = d[key][str(f)]
            if np.isfinite(r["ert"]):
                xs.append(f + dx); ys.append(r["ert"] / D)
            else:
                xu.append(f + dx)
        ax.scatter(xs, ys, s=14, marker=mk, color=c, label=lab, zorder=3)
        ax.scatter(xu, [top] * len(xu), s=22, marker="x", color=c, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(5, 4e7)
    ax.set_xlim(0.5, 24.5)
    ax.set_xticks(range(1, 25))
    ax.set_xticklabels([f"f{f}" for f in range(1, 25)], fontsize=6.5)
    ax.set_ylabel("ERT / D")
    ax.text(24.6, top, "not\nsolved", fontsize=6, va="center", ha="left", color="#4a5568")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.savefig(OUT / "problem_dependence.pdf")
    fig.savefig(OUT / "problem_dependence.png", dpi=300)


if __name__ == "__main__":
    problem_dependence()
    ill_conditioned()
    population_schedules()

