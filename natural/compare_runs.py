"""Reproducibility check: compare two run_ckpts.py outputs for the same model at shared steps.

For every array key present in both checkpoint files (stats, eigs, behaviour), report the largest relative
difference max|a - b| / max(max|b|, tiny) and, for the spectral statistics, the largest difference at site ln_final.
Integer ranks are compared by the fraction of positions that differ. Exits 1 if any float key exceeds --tol.

Usage: OMP_NUM_THREADS=1 python compare_runs.py --a NEW/ckpts --b OLD/ckpts --steps 0,1000,4000 [--tol 1e-4]
"""
import argparse
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--steps", required=True)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--out")
    a = ap.parse_args()
    ok, res = True, {}
    for s in (int(x) for x in a.steps.split(",")):
        za, zb = (np.load(os.path.join(d, f"step{s:06d}.npz")) for d in (a.a, a.b))
        sites = json.loads(str(za["info"]))["sites"]
        si = sites.index("ln_final")
        res[s] = {}
        for k in sorted(set(za.files) & set(zb.files) - {"info"}):
            x, y = za[k], zb[k]
            if x.shape != y.shape:
                res[s][k] = f"shape {x.shape} vs {y.shape}"
                ok = False
                continue
            if np.issubdtype(x.dtype, np.integer):
                res[s][k] = dict(frac_differ=float((x != y).mean()))
                continue
            x, y = x.astype(np.float64), y.astype(np.float64)
            rel = float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-30))
            d = dict(max_rel=rel)
            if k.endswith(("stats", "stats_firstocc", "stats_samedoc")):
                d["max_rel_ln_final"] = float(np.abs(x[si] - y[si]).max() / max(np.abs(y[si]).max(), 1e-30))
            res[s][k] = d
            ok = ok and rel <= a.tol
            print(f"step {s:6d} {k:24s} max_rel {rel:.2e}" + (f"  ln_final {d['max_rel_ln_final']:.2e}"
                                                                 if "max_rel_ln_final" in d else ""))
        for k, v in res[s].items():
            if isinstance(v, dict) and "frac_differ" in v:
                print(f"step {s:6d} {k:24s} fraction of ranks differing {v['frac_differ']:.2e}")
    print("PASS" if ok else f"some float key exceeds tol {a.tol}")
    if a.out:
        json.dump(dict(tol=a.tol, ok=ok, results={str(k): v for k, v in res.items()}), open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
