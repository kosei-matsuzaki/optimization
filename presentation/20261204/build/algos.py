"""Small vectorised re-implementations used for the figures of the DE chapter (not the project's optimizers).

  de       : DE/rand/1/bin, one generation at a time; eig=True does the binomial crossover in the coordinates
             of the eigenvectors of the covariance of the best half of the population (eigen crossover,
             Guo & Yang 2015, with the best half as in CoBiDE), in every generation
  shade    : SHADE (Tanabe & Fukunaga 2013) with current-to-pbest/1, archive and a success-history memory;
             lpsr=True gives L-SHADE's linear population size reduction (Tanabe & Fukunaga 2014)
Test functions take a matrix of points (one per row) and return one value per row.
"""
import numpy as np

LO, HI = -5.0, 5.0


def rastrigin(X):
    return 10 * X.shape[1] + np.sum(X * X - 10 * np.cos(2 * np.pi * X), axis=1)


def rotated_ellipsoid(D, seed=0, cond=1e4):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((D, D)))
    w = cond ** (np.arange(D) / (D - 1))
    return lambda X: np.sum(w * (X @ Q.T) ** 2, axis=1)


def _repair(V, X):
    """Out-of-range coordinates go halfway between the parent and the bound (as in L-SHADE)."""
    V = np.where(V < LO, (X + LO) / 2, V)
    return np.where(V > HI, (X + HI) / 2, V)


def de(f, D, budget, seed, N=50, F=0.5, CR=0.9, eig=False, hist=False):
    """Returns the best value at the end, or with hist=True the history (evaluations, best value)."""
    rng = np.random.default_rng(seed)
    P = rng.uniform(LO, HI, (N, D)); fit = f(P); nfe = N
    H = [(nfe, fit.min())]
    while nfe + N <= budget:
        idx = np.array([rng.choice(np.delete(np.arange(N), i), 3, replace=False) for i in range(N)])
        V = P[idx[:, 0]] + F * (P[idx[:, 1]] - P[idx[:, 2]])
        mask = rng.random((N, D)) < CR; mask[np.arange(N), rng.integers(D, size=N)] = True
        if eig:                                    # crossover along the axes of the population's covariance
            B = np.linalg.eigh(np.cov(P[np.argsort(fit)[:N // 2]].T))[1]
            U = np.where(mask, V @ B, P @ B) @ B.T
        else:
            U = np.where(mask, V, P)
        U = _repair(U, P); fu = f(U); nfe += N
        better = fu <= fit
        P[better], fit[better] = U[better], fu[better]
        H.append((nfe, fit.min()))
    return np.array(H) if hist else fit.min()


def rotated_rastrigin(D, seed=1):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((D, D)))
    return lambda X: rastrigin(X @ Q.T)


def shade(f, D, budget, seed, N0=100, lpsr=False, H=6, p=0.11, arc=2.6, Nmin=4, weighted=True):
    """Returns the history: (evaluations, best value, mean of M_F, mean of M_CR, population size).
    weighted=False averages the successful F and CR with equal weights instead of by improvement."""
    rng = np.random.default_rng(seed)
    P = rng.uniform(LO, HI, (N0, D)); fit = f(P); nfe = N0
    MF, MCR = np.full(H, 0.5), np.full(H, 0.5); k = 0
    A = np.empty((0, D)); hist = [(nfe, fit.min(), MF.mean(), MCR.mean(), N0)]
    while nfe < budget:
        N = len(P)
        r = rng.integers(H, size=N)
        CR = np.clip(rng.normal(MCR[r], 0.1), 0, 1)
        F = MF[r] + 0.1 * rng.standard_cauchy(N)
        while np.any(F <= 0):
            bad = F <= 0; F[bad] = MF[r[bad]] + 0.1 * rng.standard_cauchy(bad.sum())
        F = np.minimum(F, 1.0)
        order = np.argsort(fit); top = order[:max(2, int(round(p * N)))]
        pb = P[rng.choice(top, N)]
        r1 = (np.arange(N) + rng.integers(1, N, N)) % N
        PA = np.vstack([P, A]); r2 = rng.integers(len(PA), size=N)
        V = _repair(P + F[:, None] * (pb - P) + F[:, None] * (P[r1] - PA[r2]), P)
        mask = rng.random((N, D)) < CR[:, None]; mask[np.arange(N), rng.integers(D, size=N)] = True
        U = np.where(mask, V, P); fu = f(U); nfe += N
        imp = fu < fit
        if imp.any():
            w = (fit[imp] - fu[imp]) if weighted else np.ones(imp.sum()); w = w / w.sum()
            MF[k] = np.sum(w * F[imp] ** 2) / np.sum(w * F[imp])
            MCR[k] = np.sum(w * CR[imp]); k = (k + 1) % H
            A = np.vstack([A, P[imp]])
        keep = fu <= fit
        P[keep], fit[keep] = U[keep], fu[keep]
        if lpsr:
            Nn = int(round((Nmin - N0) / budget * nfe + N0))
            if Nn < N:
                o = np.argsort(fit)[:max(Nn, Nmin)]; P, fit = P[o], fit[o]
        amax = int(round(arc * len(P)))
        if len(A) > amax:
            A = A[rng.choice(len(A), amax, replace=False)]
        hist.append((nfe, fit.min(), MF.mean(), MCR.mean(), len(P)))
    return np.array(hist)
