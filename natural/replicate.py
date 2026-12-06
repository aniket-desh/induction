"""Pre-registered test of the post-jump divergence (experiment natural-replicate), one model at a time.

For a model's checkpoint folder (run_ckpts.py output) and its analyze.py summary, at site ln_final and for the
relative difference rel(t) = (theta_repeat(t) - theta_first(t)) / theta_first(t) of a spectral statistic theta
(PR, and entropy effective rank as the second outcome) between repeated-trigram events and the first occurrence of
the same trigram, on the documents where the first occurrence exists:

    A = rel(t_a) - rel(0)                                 change from step 0 to the start of the half-rise interval
    J = rel(t_b) - rel(t_a)                               change across the half-rise interval (the jump)
    L = mean over checkpoints t in [5 t_b, 20 t_b] of rel(t), minus rel(0)    late change
    P = [late mean - rel(t_a)] for repeat vs first  minus  [late mean - rel(t_a)] for identical target vs first
        (placebo difference-in-differences: the identical-target group has no earlier copy in context either, so
        drift that is not about copying moves both terms; measured from t_a because step 0 is an unstable baseline)

(t_a, t_b) is the model's own half-rise interval of the accuracy difference repeat - identical target (analyze.py,
PLAN.md P2 rule at 0.5 of the maximum). The late window counts only checkpoints on the run's grid (every released
step up to 20000, every 10000th after, and 143000). Both quantities are computed inside each of the 32 delete-one-block
jackknife replicates, and the interval is the jackknife t interval of spectra.py.

Per model and statistic:  'replicates' if A's interval lies inside +-3 points, J's interval lies above -3 points
(J.lo > -3; PR only, since the entropy rank of pythia-70m already fell across the jump), and the intervals of L and P both lie entirely below -5 points; 'contradicts' if the interval of L or of
P includes 0 or lies above it, or A's interval lies entirely outside +-3, or (PR only) J's interval lies entirely below -3;
otherwise 'ambiguous'; 'not evaluable' if the half-rise interval is undefined, 20 t_b exceeds the last checkpoint, or
the late window holds fewer than 3 checkpoints.

Usage: python replicate.py --run_dir R/ckpts --summary S --tag L96 [--out decision.json]
"""
import argparse
import glob
import json
import os

import numpy as np

from spectra import STATS, jackknife_interval

GRID_MAX_DENSE = 20000
MARGIN_A, MARGIN_L = 0.03, 0.05


def on_grid(s):
    return s <= GRID_MAX_DENSE or s % 10000 == 0 or s == 143000


def decide(run_dir, summary_json, tag, site="ln_final"):
    r = json.load(open(summary_json))
    hr = r["windows"].get("half_rise")
    files = sorted(glob.glob(os.path.join(run_dir, "step*.npz")))
    steps = np.array([int(os.path.basename(f)[4:10]) for f in files])
    keep = [i for i, s in enumerate(steps) if on_grid(int(s))]
    steps, files = steps[keep], [files[i] for i in keep]
    out = dict(tag=tag, site=site, half_rise=hr, n_checkpoints=len(steps), stats={})
    if not hr or hr[0] is None:
        out["verdict"] = {st: "not evaluable" for st in ("pr", "erank")}
        return out
    ta, tb = hr
    win = [i for i, s in enumerate(steps) if 5 * tb <= s <= 20 * tb]
    out.update(late_window=[5 * tb, 20 * tb], late_steps=steps[win].tolist())
    if 20 * tb > steps.max() or len(win) < 3 or 0 not in steps or ta not in steps:
        out["verdict"] = {st: "not evaluable" for st in ("pr", "erank")}
        return out
    info = json.loads(str(np.load(files[0])["info"]))
    si = info["sites"].index(site)
    x = np.stack([np.load(f)[f"{tag}/stats_firstocc"][si] for f in files])   # (T, 4 groups, 33, 6)
    rel = (x[:, 0] - x[:, 3]) / x[:, 3]                                        # repeat vs first: (T, 33, 6)
    rel_id = (x[:, 2] - x[:, 3]) / x[:, 3]                                     # identical target vs first
    k = {int(s): i for i, s in enumerate(steps)}
    A = rel[k[ta]] - rel[k[0]]
    J = rel[k[tb]] - rel[k[ta]]
    L = rel[win].mean(0) - rel[k[0]]
    P = (rel[win].mean(0) - rel[k[ta]]) - (rel_id[win].mean(0) - rel_id[k[ta]])
    out["verdict"] = {}
    for st in ("pr", "erank"):
        j = STATS.index(st)
        res = {}
        for name, v in (("A", A[:, j]), ("J", J[:, j]), ("L", L[:, j]), ("P", P[:, j]),
                        ("placebo_late", rel_id[win].mean(0)[:, j] - rel_id[k[ta], :, j])):
            e, se, lo, hi = jackknife_interval(v[0], v[1:], axis=0)
            res[name] = dict(est=float(e), lo=float(lo), hi=float(hi))
        res["rel0"] = float(rel[k[0], 0, j])
        a_in = -MARGIN_A < res["A"]["lo"] and res["A"]["hi"] < MARGIN_A
        a_out = res["A"]["lo"] > MARGIN_A or res["A"]["hi"] < -MARGIN_A
        # the jump condition applies to PR only: in pythia-70m the entropy rank already fell across the jump
        # (J = -4.4 [-4.8, -4.1]) while PR rose (+6.9), so J is a stated condition for PR and reported for erank
        j_ok = res["J"]["lo"] > -MARGIN_A if st == "pr" else True
        j_bad = res["J"]["hi"] < -MARGIN_A if st == "pr" else False
        lp_below = res["L"]["hi"] < -MARGIN_L and res["P"]["hi"] < -MARGIN_L
        lp_not_neg = res["L"]["hi"] >= 0 or res["P"]["hi"] >= 0
        out["verdict"][st] = ("replicates" if a_in and j_ok and lp_below else
                              "contradicts" if lp_not_neg or a_out or j_bad else "ambiguous")
        out["stats"][st] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--summary", required=True, help="analyze.py summary folder")
    ap.add_argument("--tag", default="L96")
    ap.add_argument("--out")
    a = ap.parse_args()
    d = decide(a.run_dir, os.path.join(a.summary, f"summary_{a.tag}.json"), a.tag)
    print(json.dumps(d, indent=1))
    if a.out:
        json.dump(d, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
