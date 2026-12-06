"""Order of changes on dense checkpoints, with uncertainty (numpy only; runs on a worker or wherever the per-step files
are readable).

    python -m dense.order --meas MEAS_DIR --manifest MANIFEST --lstar L --out F.json [--cells primary]

MEAS_DIR is a `pythia.run` output folder (`step{N}/behaviour.npz, patch.npz, spectra.npz`). For each primary cell and
each measurement m below, the curve x_m(t) over the run's checkpoints is computed on all families and on each of the
32 delete-one-block jackknife replicates. The blocks are pythia.run's spectral blocks, block(i) = floor(32 i / F) over
family index i, so every measurement's replicate b leaves out the same families and differences between
measurements pair up.

Measurements (fixed in dense-main's definition):
    I, D_match, D_control, acc2_match          per-family behaviour (pythia.analyze.family_stats), all families
    relpr_mc@S, relpr_mn@S                     (PR_match - PR_x)/PR_x, x = control / norepeat, at sites
                                               S = ln_final (primary) and resid_post_3; from spectra.npz rows
                                               [full, 32 jackknife replicates]
    edge_mc@lstar                              source->query edge patch, match - control, at layer lstar, eval
                                               families only; replicates that delete a select-split block (0-7)
                                               equal the full estimate, which makes its SE slightly conservative

Crossing time at level f (0.1 onset, 0.5 half-rise) of a curve x over steps s_0 < ... < s_n: if the curve's
extreme is negative it is sign-flipped (decided on the full-sample curve, applied to every replicate); with
p = argmax x and thr = f * x[p], j = the last index before p with x_j < thr, the crossing is the linear
interpolation s_j + (thr - x_j) / (x_{j+1} - x_j) * (s_{j+1} - s_j). Undefined if no index before p is below thr or
x[p] <= 0. Each replicate uses its own x[p]. A measurement counts as rising only if the full-sample rise from
step 0 to the peak, x[p] - x[0], exceeds 5 jackknife standard errors of that difference; otherwise "no rise
detected" (this keeps a noise curve, whose maximum is itself noise, from being given a crossing).

Order: for the fixed pairs (I, m) for every other m, d = t_m - t_I on the full sample and on each replicate;
jackknife SE^2 = (K-1)/K * sum_b (d_b - mean d)^2; interval d +- z SE with z = 2.734 (two-sided 95% with a
Bonferroni correction over the 8 pairs of a cell and level). "I before m" if the interval is above 0 and
|d| >= the checkpoint spacing at the later crossing (16 steps up to 2048, 64 after), "m before I" likewise if it
is below 0, otherwise unordered: interpolation inside one checkpoint gap places a crossing with a shape-dependent
error that resampling families does not capture, so nothing finer than the spacing is claimed. A measurement whose full-sample crossing is undefined, or that is undefined in any
replicate, is not ordered: "no rise detected" if its rise is <= 5 SE, "raised baseline" if it rises but its
step-0 value is already at or above the threshold.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from pythia import prompts as P
from pythia.analyze import BEH_STATS, boot_weights, family_stats

K = 32
Z_PAIR = 2.734          # normal quantile 1 - 0.05 / (2 * 8)
BEH = ["I", "D_match", "D_control", "acc2_match"]


def crossing(steps, x, f):
    x = np.asarray(x, float)
    p = int(np.argmax(x))
    thr = f * x[p]
    if x[p] <= 0:
        return np.nan
    below = np.nonzero(x[:p] < thr)[0]
    if len(below) == 0:
        return np.nan
    j = below[-1]
    return steps[j] + (thr - x[j]) / (x[j + 1] - x[j]) * (steps[j + 1] - steps[j])


def jack_se(rep):
    rep = np.asarray(rep, float)
    return float(np.sqrt((K - 1) / K * ((rep - rep.mean()) ** 2).sum()))


def curves(meas, cell, F, tok, lstar, sites):
    """dict m -> (n_steps, 1 + K) curve: column 0 full sample, columns 1..K delete-one-block replicates."""
    steps = sorted(int(s[4:]) for s in os.listdir(meas) if s.startswith("step") and
                   os.path.exists(f"{meas}/{s}/DONE"))
    blk = np.arange(F) * K // F
    onehot = np.stack([blk == b for b in range(K)], 1).astype(float)          # (F, K)
    cnt = onehot.sum(0)
    sel, ev = P.split(F)
    evm = np.zeros(F, bool)
    evm[ev] = True
    kidx = [BEH_STATS.index(k) for k in BEH]
    out = {m: np.zeros((len(steps), 1 + K)) for m in BEH}
    S = {s: sites.index(s) for s in ("ln_final", "resid_post_3")}
    for s in S:
        out[f"relpr_mc@{s}"] = np.zeros((len(steps), 1 + K))
        out[f"relpr_mn@{s}"] = np.zeros((len(steps), 1 + K))
    out[f"edge_mc@{lstar}"] = np.zeros((len(steps), 1 + K))
    I_fam = np.zeros((F, len(steps)))

    def full_and_jack(x, mask=None):
        w = np.ones(F) if mask is None else mask.astype(float)
        tot, n = (w * x).sum(), w.sum()
        bs, bn = (onehot * (w * x)[:, None]).sum(0), (onehot * w[:, None]).sum(0)
        return np.concatenate([[tot / n], (tot - bs) / (n - bn)])

    for i, st in enumerate(steps):
        z = np.load(f"{meas}/step{st}/behaviour.npz")
        read = {k.split("/")[1]: z[k] for k in z.files if k.startswith(cell + "/")}
        X = family_stats(read, tok)[:, kidx]
        for j, m in enumerate(BEH):
            out[m][i] = full_and_jack(X[:, j])
        I_fam[:, i] = X[:, BEH.index("I")]
        sp = np.load(f"{meas}/step{st}/spectra.npz")
        pr = sp[f"{cell}/pr"]                                                  # (R, G), rows [full, 32 jack, ...]
        for s, si in S.items():
            pm, pc, pn = pr[:1 + K, si * 3], pr[:1 + K, si * 3 + 1], pr[:1 + K, si * 3 + 2]
            out[f"relpr_mc@{s}"][i] = (pm - pc) / pc
            out[f"relpr_mn@{s}"][i] = (pm - pn) / pn
        e = np.load(f"{meas}/step{st}/patch.npz")[cell]                        # (F, 6, 3, L+1)
        pc_ = e.reshape(F, 3, 2, 3, -1).mean(2)                               # (F, cond, kind, layer)
        out[f"edge_mc@{lstar}"][i] = full_and_jack(np.nan_to_num(pc_[:, 0, 2, lstar] - pc_[:, 1, 2, lstar]), evm)
    assert (cnt > 0).all()
    return np.array(steps), out, I_fam


def boot_crossing_se(steps, I_fam, n=2000):
    """Bootstrap SE (families resampled, pythia.analyze's seeded weights, first n replicates) of I's crossings, as a
    check of the jackknife SE on this non-smooth statistic."""
    W = boot_weights(I_fam.shape[0])[:n]
    curves = W @ I_fam                                                         # (n, steps)
    out = {}
    for lev, f in (("onset", 0.1), ("half", 0.5)):
        t = np.array([crossing(steps, c, f) for c in curves])
        out[lev] = dict(se=float(np.nanstd(t, ddof=1)), n_undefined=int(np.isnan(t).sum()))
    return out


def analyse(steps, cv):
    res = {"crossings": {}, "pairs": {}}
    for lev, f in (("onset", 0.1), ("half", 0.5)):
        t = {}
        for m, c in cv.items():
            sign = -1.0 if -c[:, 0].min() > c[:, 0].max() else 1.0
            tt = np.array([crossing(steps, sign * c[:, r], f) for r in range(1 + K)])
            p = int(np.argmax(sign * c[:, 0]))
            rise = sign * (c[p] - c[0])
            rise_z = float(rise[0] / max(jack_se(rise[1:]), 1e-300))
            if rise_z <= 5:
                tt[:] = np.nan
                status = "no rise detected"
            elif not np.isfinite(tt).all():
                status = "raised baseline"
            else:
                status = "rise"
            t[m] = tt
            ok = np.isfinite(tt).all()
            res["crossings"][f"{m}/{lev}"] = dict(t=float(tt[0]) if np.isfinite(tt[0]) else None,
                                                  se=jack_se(tt[1:]) if ok else None, sign=sign,
                                                  rise_z=rise_z, peak_step=int(steps[p]),
                                                  rise_detected=bool(ok), status=status)
        for m in cv:
            if m == "I":
                continue
            key = f"I_vs_{m}/{lev}"
            if not (np.isfinite(t["I"]).all() and np.isfinite(t[m]).all()):
                st = [res["crossings"][f"{x}/{lev}"]["status"] for x in ("I", m)]
                res["pairs"][key] = dict(order="not ordered: " + " / ".join(st), d=None)
                continue
            d = t[m] - t["I"]
            se = jack_se(d[1:])
            lo, hi = d[0] - Z_PAIR * se, d[0] + Z_PAIR * se
            spacing = 16.0 if max(t[m][0], t["I"][0]) <= 2048 else 64.0
            big = abs(d[0]) >= spacing
            order = "I first" if (lo > 0 and big) else (f"{m} first" if (hi < 0 and big) else "unordered")
            res["pairs"][key] = dict(d=float(d[0]), se=se, lo=float(lo), hi=float(hi), spacing=spacing, order=order)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meas", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--lstar", type=int, required=True)
    ap.add_argument("--n_primary", type=int, default=8192)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cells, fams, _ = P.load_manifest(a.manifest)
    steps0 = sorted(int(s[4:]) for s in os.listdir(a.meas) if s.startswith("step"))
    sites = json.load(open(f"{a.meas}/step{steps0[0]}/info.json"))["sites"]
    res = dict(meas=a.meas, lstar=a.lstar, z_pair=Z_PAIR, cells={})
    for c in cells:
        if c.name not in P.PRIMARY:
            continue
        F = min(c.n, a.n_primary)
        steps, cv, I_fam = curves(a.meas, c.name, F, fams[c.name]["tok"][:F].astype(np.int64), a.lstar, sites)
        r = analyse(steps, cv)
        r["I_crossing_boot_se"] = boot_crossing_se(steps, I_fam)
        r["steps"] = steps.tolist()
        r["curves"] = {m: dict(est=v[:, 0].tolist(), se=[jack_se(row[1:]) for row in v]) for m, v in cv.items()}
        res["cells"][c.name] = r
        for k, v in r["pairs"].items():
            print(c.name, k, v, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
