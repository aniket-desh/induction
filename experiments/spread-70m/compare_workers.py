"""Compare one checkpoint run on two workers (amendment 1): D_g, Q, Qnull, V and I_act must agree.

    cd induction && ../.venv/bin/python experiments/spread-70m/compare_workers.py A/spread.npz B/spread.npz [--out f.json]

For every cell, with normalisation N (spread.analyze.cell_quantities, full sample): the five quantities
[D_m, D_c, D_n, Q, Qnull] and V_g at every site and every position from the source on, where A's value exceeds 1e-6
of its maximum over that quantity, must agree to within 1e-4 relative; positions before the source must be exactly 0
in both; I_act per family within check 3's tolerance, 1e-4 * (1 + max |logit_B|, |logit_C| of the family).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pythia import prompts as P  # noqa: E402
from spread.analyze import cell_quantities  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--out", default=None)
args = ap.parse_args()
za, zb = np.load(args.a), np.load(args.b)
design = {c.name: c for c in P.design()}
cells = sorted({k.rsplit("/", 1)[0] for k in za.files})
res, ok = {}, True
for c in cells:
    cell = design[c.split("/")[1]]
    s = cell.q - cell.d
    ra, rb = cell_quantities(za, c, s), cell_quantities(zb, c, s)
    xa = np.concatenate([ra["N"][0], za[f"{c}/V"][0]], 0)[..., s:]           # (8, S, T - s)
    xb = np.concatenate([rb["N"][0], zb[f"{c}/V"][0]], 0)[..., s:]
    big = np.abs(xa) > 1e-6 * np.abs(xa).reshape(len(xa), -1).max(1)[:, None, None]
    rel = float((np.abs(xa - xb)[big] / np.abs(xa)[big]).max())
    zero = bool((za[f"{c}/D2"][..., :s] == 0).all() and (zb[f"{c}/D2"][..., :s] == 0).all())
    lB, lC = za[f"{c}/logit_B"], za[f"{c}/logit_C"]
    tol = 1e-4 * (1 + np.maximum(np.abs(lB), np.abs(lC)).max(1))
    di = np.abs(za[f"{c}/I_act"] - zb[f"{c}/I_act"])
    res[c] = dict(max_rel=rel, zeros=zero, I_max_over_tol=float((di / tol).max()),
                  passes=bool(rel <= 1e-4 and zero and (di <= tol).all()))
    ok &= res[c]["passes"]
res["all_pass"] = bool(ok)
print(json.dumps(res, indent=1))
if args.out:
    json.dump(res, open(args.out, "w"), indent=1)
