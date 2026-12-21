"""A combination next to its components, in the format of the 2026-12-04 talk.

For each block of methods (the first one is the combination), over the BBOB
functions every method of the block has:

    Solved  functions whose median error (f - f*) is <= 1e-8
    Best    functions where the method's mean error is the lowest in the block
    Worst   functions where it is the highest (functions where the whole block
            ties are counted in neither)
    Rank    mean over functions of the CEC-style rank in the block (mean error
            with errors < 1e-8 counted as 0, ties averaged; lower is better)

as presentation/20261204/build/figs.py:combo_results() draws it. Runs are
pooled, so methods run separately with the same instances, seeds and budget can
sit in one block.

    python scripts/single/combo_table.py --runs results/<run_a>/dim10 results/<run_b>/dim10 \\
        --block "MC-ESO,v6_core,IPOP-CMA-ES,ctl_sepipop" --block "MC-ESO,v6_noscan,v6_nowave" \\
        [--json out.json]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.run_data import CEC_ZERO, cec_ranks  # noqa: E402


def per_run_errors(dim_dirs: list[Path]) -> dict[str, dict[str, list[float]]]:
    """{function: {method: [error per run, < 1e-8 as 0]}} pooled over runs."""
    out: dict[str, dict[str, list[float]]] = {}
    seen: dict[tuple[str, str], Path] = {}
    for d in dim_dirs:
        stats = d / "stats"
        if not stats.is_dir():
            raise SystemExit(f"no stats/ under {d}")
        for p in sorted(stats.iterdir()):
            name = p.name
            if not (name.endswith(".csv") or name.endswith(".csv.gz")):
                continue
            func = name[:-len(".csv.gz")] if name.endswith(".gz") else name[:-len(".csv")]
            opener = gzip.open if name.endswith(".gz") else open
            here: dict[str, list[float]] = {}
            with opener(p, "rt", newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        e = float(row["best_f"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    here.setdefault(row["method"], []).append(0.0 if e < CEC_ZERO else e)
            for m, v in here.items():
                if (func, m) in seen:
                    raise SystemExit(f"{m} on {func} is in both {seen[func, m]} and {d}")
                seen[func, m] = d
                out.setdefault(func, {})[m] = v
    return out


def block_table(errs: dict[str, dict[str, list[float]]], methods: list[str]) -> list[dict]:
    funcs = sorted(f for f in errs if all(m in errs[f] for m in methods))
    if not funcs:
        raise SystemExit(f"no function has all of {methods}")
    means = {f: {m: float(np.mean(errs[f][m])) for m in methods} for f in funcs}
    ranks = cec_ranks(means, methods)
    rows = []
    for m in methods:
        solved = sum(float(np.median(errs[f][m])) <= CEC_ZERO for f in funcs)
        best = worst = 0
        for f in funcs:
            v = means[f]
            lo, hi = min(v.values()), max(v.values())
            if lo == hi:
                continue
            best += v[m] == lo
            worst += v[m] == hi
        rows.append({"method": m, "solved": int(solved), "best": int(best), "worst": int(worst),
                     "rank": float(np.mean([ranks[f][m] for f in funcs])), "n_funcs": len(funcs)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True,
                    help="dim directories (…/dim10), pooled")
    ap.add_argument("--block", action="append", required=True,
                    help="comma list, the combination first; repeat for more blocks")
    ap.add_argument("--json", type=Path, help="write the blocks as combo_results.json does")
    args = ap.parse_args()

    errs = per_run_errors(args.runs)
    blocks = []
    for spec in args.block:
        methods = [m.strip() for m in spec.split(",") if m.strip()]
        rows = block_table(errs, methods)
        blocks.append(rows)
        print(f"block ({rows[0]['n_funcs']} functions): {', '.join(methods)}")
        print(f"  {'method':<16} {'Solved':>6} {'Best':>5} {'Worst':>6} {'Rank':>6}")
        for r in rows:
            print(f"  {r['method']:<16} {r['solved']:>6} {r['best']:>5} {r['worst']:>6} {r['rank']:>6.2f}")
        print()
    if args.json:
        args.json.write_text(json.dumps({"runs": [str(p) for p in args.runs], "blocks": blocks},
                                        indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
