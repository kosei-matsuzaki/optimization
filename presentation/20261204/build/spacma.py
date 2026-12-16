"""A small LSHADE-SPACMA-style hybrid for the slides (our simplified re-implementation).

One population. Each generation, a share FCP of the members makes a trial with L-SHADE's
current-to-pbest/1/bin (F and CR drawn from a SHADE memory), the rest sample from N(m, sigma^2 C). As in
the paper, the CMA-ES part learns from the shared population: each generation m moves to the weighted
mean of the best mu points, C gets a rank-mu update from their steps, and sigma follows a 1/5 success
rule on the CMA-ES samples (the paper uses CSA; this is our simplification). Delta_1 and Delta_2 are the summed improvements of the two
classes; FCP <- 0.8 FCP + 0.2 Delta_1 / (Delta_1 + Delta_2), clipped to [0.2, 0.8] (as in the paper's
code). The population shrinks linearly from 18 D to 4 (L-SHADE's LPSR).
"""
import numpy as np


def run(f, D, budget, seed, lo=-5.0, hi=5.0):
    rng = np.random.default_rng(seed)
    n0, nmin, H = 18 * D, 4, 5
    P = rng.uniform(lo, hi, (n0, D)); fit = np.array([f(x) for x in P]); nfe = n0
    MF, MCR, hk = np.full(H, 0.5), np.full(H, 0.5), 0
    fcp = 0.5
    hist = [(nfe, fcp)]
    order = np.argsort(fit)
    m = P[order[:max(2, len(P) // 2)]].mean(0); sigma = 0.3 * (hi - lo); C = np.eye(D)
    while nfe < budget:
        n = len(P); order = np.argsort(fit)
        pbest = P[order[:max(2, n // 10)]]
        mu = max(2, n // 2)
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
        mueff = 1 / np.sum(w ** 2); cmu = min(1 - 1e-9, 2 * (mueff - 2 + 1 / mueff) / ((D + 2) ** 2 + mueff))
        top = P[order[:mu]]
        Y = (top - m) / sigma
        m = w @ top
        C = (1 - cmu) * C + cmu * (Y.T * w) @ Y
        C = (C + C.T) / 2 + 1e-14 * np.eye(D)
        L = np.linalg.cholesky(C)
        n_cma = n_ok = 0
        newP, newf = P.copy(), fit.copy()
        d1 = d2 = 0.0; SF, SCR, W = [], [], []
        for i in range(n):
            if rng.random() < fcp:                      # L-SHADE trial
                r = rng.integers(H)
                F = -1.0
                while F <= 0:
                    F = MF[r] + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
                F = min(F, 1.0)
                CR = float(np.clip(rng.normal(MCR[r], 0.1), 0, 1))
                a, b = rng.choice([j for j in range(n) if j != i], 2, replace=False)
                v = P[i] + F * (pbest[rng.integers(len(pbest))] - P[i]) + F * (P[a] - P[b])
                mask = rng.random(D) < CR; mask[rng.integers(D)] = True
                u = np.clip(np.where(mask, v, P[i]), lo, hi); fu = f(u); nfe += 1
                if fu < fit[i]:
                    d1 += fit[i] - fu; SF.append(F); SCR.append(CR); W.append(fit[i] - fu)
            else:                                       # CMA-ES sample
                u = np.clip(m + sigma * (L @ rng.standard_normal(D)), lo, hi); fu = f(u); nfe += 1
                n_cma += 1
                if fu < fit[i]:
                    d2 += fit[i] - fu; n_ok += 1
            if fu <= fit[i]:
                newP[i], newf[i] = u, fu
        P, fit = newP, newf
        if SF:
            w = np.array(W) / np.sum(W); SF, SCR = np.array(SF), np.array(SCR)
            MF[hk] = np.sum(w * SF ** 2) / np.sum(w * SF); MCR[hk] = np.sum(w * SCR); hk = (hk + 1) % H
        if n_cma:
            sigma *= np.exp((n_ok / n_cma - 0.2) / 0.6)
        if d1 + d2 > 0:
            fcp = float(np.clip(0.8 * fcp + 0.2 * d1 / (d1 + d2), 0.2, 0.8))
        target = round(n0 + (nmin - n0) * nfe / budget)
        if target < len(P):
            keep = np.argsort(fit)[:max(target, nmin)]
            P, fit = P[keep], fit[keep]
        hist.append((nfe, fcp))
    return np.array(hist)


def run_shared(f, D, budget, seed, shared=True, N=60, fcp=0.5, H=None, lo=-5.0, hi=5.0):
    """One population, a fixed share fcp of the points makes L-SHADE-style trials (current-to-pbest/1/bin with a
    SHADE memory), the rest are samples of a CMA-ES with the standard rules (rank-one and rank-mu updates of C,
    cumulative step-size adaptation for sigma, as in Hansen 2016). The only difference between the two settings
    is what the CMA-ES learns m and C from:
      shared=True  : the best half of the whole population after selection, L-SHADE's points included
                     (as LSHADE-SPACMA does);
      shared=False : the best half of its own samples of this generation (a plain CMA-ES).
    With H (the Hessian of a quadratic) given, the history also holds the condition number of C^1/2 H C^1/2,
    which is 1 when the shape of C matches the valley. f takes one point. Returns rows (evaluations, best f,
    condition number, sigma)."""
    rng = np.random.default_rng(seed)
    P = rng.uniform(lo, hi, (N, D)); fit = np.array([f(x) for x in P]); nfe = N
    MF, MCR, hk, Hm = np.full(5, 0.5), np.full(5, 0.5), 0, 5
    m = P[np.argsort(fit)[:N // 2]].mean(0); sigma = 0.3 * (hi - lo)
    C = np.eye(D); pc = np.zeros(D); ps = np.zeros(D)
    chiN = np.sqrt(D) * (1 - 1 / (4 * D) + 1 / (21 * D * D))

    def cond():
        if H is None:
            return np.nan
        w_, V_ = np.linalg.eigh(C); R = V_ @ np.diag(np.sqrt(np.maximum(w_, 1e-300))) @ V_.T
        e = np.linalg.eigvalsh(R @ H @ R)
        return float(e.max() / e.min())
    hist = [(nfe, fit.min(), cond(), sigma)]
    while nfe < budget:
        n = N; order = np.argsort(fit)
        pbest = P[order[:max(2, n // 10)]]
        w_, V_ = np.linalg.eigh(C); w_ = np.maximum(w_, 1e-300)
        Bd = V_ * np.sqrt(w_)                     # C^1/2 as B D
        newP, newf = P.copy(), fit.copy()
        SF, SCR, W = [], [], []
        own, ownf = [], []
        for i in range(n):
            if rng.random() < fcp:                  # L-SHADE trial
                r = rng.integers(Hm)
                F = -1.0
                while F <= 0:
                    F = MF[r] + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
                F = min(F, 1.0)
                CR = float(np.clip(rng.normal(MCR[r], 0.1), 0, 1))
                a, b = rng.choice([j for j in range(n) if j != i], 2, replace=False)
                v = P[i] + F * (pbest[rng.integers(len(pbest))] - P[i]) + F * (P[a] - P[b])
                mask = rng.random(D) < CR; mask[rng.integers(D)] = True
                u = np.clip(np.where(mask, v, P[i]), lo, hi); fu = f(u); nfe += 1
                if fu < fit[i]:
                    SF.append(F); SCR.append(CR); W.append(fit[i] - fu)
            else:                                   # CMA-ES sample
                u = m + sigma * (Bd @ rng.standard_normal(D)); fu = f(u); nfe += 1
                own.append(u); ownf.append(fu)
            if fu <= fit[i]:
                newP[i], newf[i] = u, fu
        P, fit = newP, newf
        if SF:
            ww = np.array(W) / np.sum(W); SF, SCR = np.array(SF), np.array(SCR)
            MF[hk] = np.sum(ww * SF ** 2) / np.sum(ww * SF); MCR[hk] = np.sum(ww * SCR); hk = (hk + 1) % Hm
        # what the CMA-ES learns from
        if shared:
            L, Lf = P, fit
        else:
            L, Lf = np.array(own), np.array(ownf)
        if len(L) >= 4:
            mu = len(L) // 2
            top = L[np.argsort(Lf)[:mu]]
            w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
            mueff = 1 / np.sum(w ** 2)
            cs = (mueff + 2) / (D + mueff + 5); ds = 1 + 2 * max(0, np.sqrt((mueff - 1) / (D + 1)) - 1) + cs
            cc = (4 + mueff / D) / (D + 4 + 2 * mueff / D)
            c1 = 2 / ((D + 1.3) ** 2 + mueff)
            cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((D + 2) ** 2 + mueff))
            m_old = m; m = w @ top
            Y = (top - m_old) / sigma; ym = (m - m_old) / sigma
            Cinvh = V_ @ np.diag(1 / np.sqrt(w_)) @ V_.T
            ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (Cinvh @ ym)
            hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * nfe / N)) / chiN < 1.4 + 2 / (D + 1)
            pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * ym
            C = (1 - c1 - cmu) * C + c1 * np.outer(pc, pc) + cmu * (Y.T * w) @ Y
            C = (C + C.T) / 2
            sigma *= np.exp(min(1.0, (cs / ds) * (np.linalg.norm(ps) / chiN - 1)))
        hist.append((nfe, fit.min(), cond(), sigma))
    return np.array(hist)
