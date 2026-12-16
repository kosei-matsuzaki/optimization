"""Share of EA4eig's evaluations that each component receives, for the notes of "Results of the two combinations".

Runs core/optimizers/ea4eig.py (the implementation behind the BBOB results) on BBOB functions in 10 variables,
instance 1, 25,000 evaluations, seeds 0-19, and logs which component the roulette picks each generation. The
evaluations of a generation are counted for the component that ran it. Writes figs/data/ea4eig_cma_share.json.
Needs the project's environment (pynmmso etc.):

  ../../../.venv/bin/python ea4eig_share.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import core.optimizers.ea4eig as m                     # noqa: E402
from core.benchmarks import _make_bbob                  # noqa: E402

FIDS = [1, 6, 8, 9, 10, 12, 13, 21]     # f6-f13: CMA-ES solves them alone and EA4eig does not; f1, f21 for contrast
D, BUDGET, SEEDS = 10, 25_000, range(20)

# the same class with one line added: log (evaluations so far, component) when the roulette picks a component
src = Path(m.__file__).read_text()
hook = "            alg = comps[hh]\n"
assert src.count(hook) == 1
src = src.replace(hook, hook + "            self._log.append((fes(), alg))\n")
ns = dict(m.__dict__)
exec(compile(src, m.__file__, "exec"), ns)
Opt = ns["EA4eigOptimizer"]

out = {"setup": f"core/optimizers/ea4eig.py, BBOB instance 1, D {D}, {BUDGET} evaluations, seeds 0-19 (local "
                "machine, not the canonical environment); share_of_evals = mean over runs of the evaluations spent "
                "in generations run by each component; reached = runs with a final error <= 1e-8",
       "functions": {}}
for fid in FIDS:
    ev_runs, best = [], []
    for seed in SEEDS:
        o = Opt(_make_bbob(fid, f"f{fid}", "x", D, 1), seed=seed)
        o._log = []
        r = o.optimize(max_evals=BUDGET)
        ev = {}
        for k, (f0, a) in enumerate(o._log):
            f1 = o._log[k + 1][0] if k + 1 < len(o._log) else BUDGET
            ev[a] = ev.get(a, 0) + f1 - f0
        ev_runs.append(ev); best.append(float(np.min(r.history_f)))
    share = {a: float(np.mean([e.get(a, 0) for e in ev_runs]) / BUDGET) for a in ("cobide", "idebd", "cmaes", "jso")}
    out["functions"][str(fid)] = {"share_of_evals": share, "reached": int(sum(b <= 1e-8 for b in best))}
    print(fid, {k: round(v, 3) for k, v in share.items()}, "reached", out["functions"][str(fid)]["reached"])
(Path(__file__).resolve().parent.parent / "figs" / "data" / "ea4eig_cma_share.json").write_text(json.dumps(out, indent=1))
