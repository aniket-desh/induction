"""Usability criteria (a)-(d) of dense-main's definition, evaluated for every run (numpy only, small JSON inputs).

    python -m dense.usability --runs main,seed1,seed2,perm --compare DIR_OR_PATTERN --agreement DIR --out F.json

Inputs per run: `compare_<run>.json` (dense/validate.py compare against the released checkpoints) and
`agreement_<run>.json` (dense/agree.py against the released checkpoints' measurements). Criteria, on the primary
cell (random filler) at the released steps:

  (a) |held-out loss(run) - loss(released)| <= 0.05 nats at every released step >= 64
  (b) |I_run - I_rel| <= 0.2 * max_s I_rel(s) at every released step (max over released steps <= 4000)
  (c) the PLAN onset and half-rise brackets of I (pythia.analyze.onset on the released steps only) are equal for the
      run and for the released checkpoints
  (d) main only: param_rel(main) < 0.5 * param_rel(perm), overall and for gpt_neox.embed_in.weight, at steps 512 and
      1000; and sum_{s in 512, 1000} |I_main(s) - I_rel(s)| below the same sum for each of perm, seed1, seed2
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from pythia.analyze import onset

CELL = "random_decoy-first_q128_d32"


def load(path):
    return json.load(open(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="main,seed1,seed2,perm")
    ap.add_argument("--compare", required=True, help="format string with {run}, e.g. experiments/dense-{run}/compare_{run}.json")
    ap.add_argument("--agreement", required=True, help="format string with {run}")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = a.runs.split(",")
    res = {"cell": CELL, "runs": {}}
    Ierr = {}
    for r in runs:
        cp, ag = a.compare.format(run=r), a.agreement.format(run=r)
        if not (os.path.exists(cp) and os.path.exists(ag)):
            res["runs"][r] = {"missing": [p for p in (cp, ag) if not os.path.exists(p)]}
            continue
        C, A = load(cp)["steps"], load(ag)
        cellA = A["cells"][CELL]
        steps = sorted(int(s) for s in cellA)
        Irep = np.array([cellA[str(s)]["behaviour"]["I"]["rep"] for s in steps])     # (n, 3) mean, lo, hi
        Irel = np.array([cellA[str(s)]["behaviour"]["I"]["rel"] for s in steps])
        dI = np.array([cellA[str(s)]["behaviour"]["I"]["diff"] for s in steps])
        loss = {int(s): v["loss_diff"] for s, v in C.items()}
        tol = 0.2 * Irel[:, 0].max()
        crit_a = all(abs(loss[s]) <= 0.05 for s in loss if s >= 64)
        crit_b = bool((np.abs(dI[:, 0]) <= tol).all())
        br = {}
        for name, X in (("run", Irep), ("released", Irel)):
            br[name] = {lev: onset(steps, X[:, 0], X[:, 1], X[:, 2], f) for lev, f in (("onset", 0.1), ("half", 0.5))}
        crit_c = br["run"] == br["released"]
        Ierr[r] = float(sum(abs(dI[steps.index(s), 0]) for s in (512, 1000) if s in steps))
        res["runs"][r] = dict(
            a=crit_a, b=crit_b, c=crit_c, tol_b=float(tol),
            loss_diff={s: loss[s] for s in sorted(loss)},
            I_diff={s: dI[i].tolist() for i, s in enumerate(steps)},
            I_run={s: Irep[i].tolist() for i, s in enumerate(steps)},
            I_rel={s: Irel[i].tolist() for i, s in enumerate(steps)},
            brackets=br, I_err_512_1000=Ierr[r],
            param_rel={s: C[str(s)]["param_rel"] for s in (512, 1000) if str(s) in C},
            param_rel_embed={s: C[str(s)]["per_tensor"]["gpt_neox.embed_in.weight"]["rel"] for s in (512, 1000)
                             if str(s) in C})
    m, p = res["runs"].get("main", {}), res["runs"].get("perm", {})
    if "a" in m and "a" in p:
        dp = all(m["param_rel"][s] < 0.5 * p["param_rel"][s] and m["param_rel_embed"][s] < 0.5 * p["param_rel_embed"][s]
                 for s in (512, 1000))
        others = [r for r in ("perm", "seed1", "seed2") if r in Ierr]
        di = all(Ierr["main"] < Ierr[r] for r in others)
        res["d"] = dict(param=bool(dp), I=bool(di), I_compared_with=others, holds=bool(dp and di and len(others) == 3))
        m["usable"] = bool(m["a"] and m["b"] and m["c"] and res["d"]["holds"])
    json.dump(res, open(a.out, "w"), indent=1)
    for r, v in res["runs"].items():
        if "a" in v:
            print(f"{r:6s} a={v['a']} b={v['b']} (tol {v['tol_b']:.2f}) c={v['c']} I_err(512,1000)={v['I_err_512_1000']:.3f}"
                  f" param_rel={v['param_rel']} brackets={v['brackets']}")
        else:
            print(r, v)
    print("d:", res.get("d"), "main usable:", m.get("usable"))


if __name__ == "__main__":
    main()
