"""Agreement between a replica and the released checkpoints on the project's endpoints (numpy only; runs on a worker
or, from the small per-step files, anywhere).

    python -m dense.agree --rep MEAS_REPLICA --rel MEAS_RELEASED --manifest MANIFEST --out F.json

MEAS_* are `pythia.run` output folders (one `step{N}/` per checkpoint; produced by `pythia.run --ckpt_root`). At every
step present in both, for each primary cell, on the same families:

  behaviour   per-family Δmatch, Δcontrol, I = Δmatch − Δcontrol and two-way copy accuracy (pythia.analyze.
              family_stats). Each side's mean with a 95% paired-bootstrap interval over families (10 000 resamples,
              the resample weights of pythia.analyze), and the replica − released difference with its interval.
  spectra     PR, entropy rank and total variance per condition and the relative differences
              (PR_match − PR_x)/PR_x, x = control, norepeat, at every site; replica − released difference with a
              paired delete-one-block jackknife interval (both runs use the same 32 blocks of the same families, so
              the replicates pair up).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from pythia import prompts as P
from pythia.analyze import BEH_STATS, boot_weights, family_stats
from pythia.common import STATS, jackknife

K_BEH = ["D_match", "D_control", "D_norepeat", "I", "acc2_match", "acc2_control"]


def steps_of(d):
    return sorted(int(s[4:]) for s in os.listdir(d) if s.startswith("step") and os.path.exists(f"{d}/{s}/DONE"))


def ci(boot, point):
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return [float(point), float(lo), float(hi)]


def spec_quantities(z, cell, nsites):
    """(R, n_q) for every row (full, 32 jackknife, ...) of spectra.npz; quantity names alongside."""
    names, cols = [], []
    for si in range(nsites):
        pr = {c: z[f"{cell}/pr"][:, si * 3 + c] for c in range(3)}
        for st in ("pr", "erank", "totvar"):
            for c, cn in enumerate(("match", "control", "norepeat")):
                names.append(f"s{si}/{st}/{cn}")
                cols.append(z[f"{cell}/{st}"][:, si * 3 + c])
        for c, cn in ((1, "control"), (2, "norepeat")):
            names.append(f"s{si}/relpr/m-{cn[0]}")
            cols.append((pr[0] - pr[c]) / pr[c])
    return names, np.stack(cols, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", required=True)
    ap.add_argument("--rel", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n_primary", type=int, default=8192)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cells, fams, _ = P.load_manifest(a.manifest)
    prim = [c for c in cells if c.name in P.PRIMARY]
    steps = sorted(set(steps_of(a.rep)) & set(steps_of(a.rel)))
    sites = json.load(open(f"{a.rep}/step{steps[0]}/info.json"))["sites"]
    res = dict(rep=a.rep, rel=a.rel, steps=steps, sites=sites, cells={})
    for c in prim:
        F = min(c.n, a.n_primary)
        tok = fams[c.name]["tok"][:F].astype(np.int64)
        W = boot_weights(F)
        kidx = [BEH_STATS.index(k) for k in K_BEH]
        out = {}
        for s in steps:
            X = {}
            for side, d in (("rep", a.rep), ("rel", a.rel)):
                z = np.load(f"{d}/step{s}/behaviour.npz")
                read = {k.split("/")[1]: z[k] for k in z.files if k.startswith(c.name + "/")}
                X[side] = family_stats(read, tok)[:, kidx]
            Dx = X["rep"] - X["rel"]
            beh = {}
            for j, k in enumerate(K_BEH):
                beh[k] = dict(rep=ci(W @ X["rep"][:, j], X["rep"][:, j].mean()),
                              rel=ci(W @ X["rel"][:, j], X["rel"][:, j].mean()),
                              diff=ci(W @ Dx[:, j], Dx[:, j].mean()))
            spec = {}
            zr, zl = np.load(f"{a.rep}/step{s}/spectra.npz"), np.load(f"{a.rel}/step{s}/spectra.npz")
            names, qr = spec_quantities(zr, c.name, len(sites))
            _, ql = spec_quantities(zl, c.name, len(sites))
            if qr.shape[0] >= 33 and ql.shape[0] >= 33:
                for side, q in (("rep", qr), ("rel", ql), ("diff", qr - ql)):
                    jk = jackknife(q[0], q[1:33])
                    for i, n in enumerate(names):
                        spec.setdefault(n, {})[side] = [float(q[0, i]), float(jk["lo"][i]), float(jk["hi"][i])]
            out[s] = dict(behaviour=beh, spectra=spec)
            b = beh["I"]
            print(f"{c.name} step {s}: I rep {b['rep'][0]:+.3f} rel {b['rel'][0]:+.3f} diff {b['diff'][0]:+.3f} "
                  f"[{b['diff'][1]:+.3f}, {b['diff'][2]:+.3f}]", flush=True)
        res["cells"][c.name] = out
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
