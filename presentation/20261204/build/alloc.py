"""A small multi-operator optimizer with IMODE's allocation rule, used only as an illustration.

One shared population; each generation every member is assigned to one of three operators
with probabilities p_k. After the generation, each operator's mean relative improvement
mean(max(0, f_old - f_new) / |f_old|) is normalised over operators and clipped to [0.1, 0.9]
(IMODE, Sallam et al. 2020, as in the authors' code). Operators:
  DE/rand/1/bin              -- explorative DE
  DE/current-to-pbest/1/bin  -- exploitative DE (JADE / SHADE style)
  Gaussian (ES-like)         -- sample N(m, 2^2 C) from the mean and covariance of the better half
                               (variance inflated to avoid EMNA's premature shrinking)
"""
import numpy as np

OPS = ["DE rand/1", "DE current-to-pbest/1", "Gaussian (ES-like)"]


def run(f, D, budget, seed, n=None, lo=-5.0, hi=5.0, record_pop=False):
    rng = np.random.default_rng(seed)
    n = n or 10 * D
    P = rng.uniform(lo, hi, (n, D)); fit = np.array([f(x) for x in P]); nfe = n
    p = np.ones(3) / 3
    hist = []                      # (nfe, p, best, pop, op_of_member)
    while nfe < budget:
        order = np.argsort(fit)
        pbest = P[order[:max(2, n // 10)]]
        half = P[order[: n // 2]]
        m, C = half.mean(0), np.cov(half.T) + 1e-12 * np.eye(D)
        L = np.linalg.cholesky(C)
        ops = rng.choice(3, size=n, p=p)
        gain = [[], [], []]
        trials = np.zeros((n, D))
        newP, newf = P.copy(), fit.copy()
        for i in range(n):
            k = ops[i]
            if k == 2:
                u = m + 2.0 * (L @ rng.standard_normal(D))
            else:
                r1, r2, r3 = rng.choice([j for j in range(n) if j != i], 3, replace=False)
                v = (P[r1] + 0.5 * (P[r2] - P[r3]) if k == 0 else
                     P[i] + 0.5 * (pbest[rng.integers(len(pbest))] - P[i]) + 0.5 * (P[r1] - P[r2]))
                mask = rng.random(D) < 0.9; mask[rng.integers(D)] = True
                u = np.where(mask, v, P[i])
            u = np.clip(u, lo, hi); fu = f(u); nfe += 1
            trials[i] = u
            gain[k].append(max(0.0, fit[i] - fu) / (abs(fit[i]) + 1e-300))
            if fu <= fit[i]:
                newP[i], newf[i] = u, fu
        P, fit = newP, newf
        g = np.array([np.mean(x) if x else 0.0 for x in gain])
        p = np.clip(g / g.sum(), 0.1, 0.9) if g.sum() > 0 else np.ones(3) / 3
        p = p / p.sum()
        hist.append((nfe, p.copy(), float(fit.min()), trials.copy() if record_pop else None,
                     ops.copy() if record_pop else None))
    return hist
