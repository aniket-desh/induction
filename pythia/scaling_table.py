"""Across-run tables for the P7 write-up, from analyze.py summaries (numpy only, coordinator-side).

    python -m pythia.scaling_table --summaries results/pythia/pythia-70m results/pythia/pythia-70m-deduped ... --out T.md

For each primary cell, one row per run with the fixed readouts (nothing here is a new decision rule):
  I onset / half-rise intervals (onset rule in analyze.py); I at steps 1000 and 143000 (mean [95% bootstrap]);
  l* (edge-patch argmax of select-split match - control at the last patched checkpoint) and the panel-D criterion
  (match - control >= 0.5 logits with eval interval excluding 0 from I's half-rise on; its minimum);
  primary rank readout at ln_final and secondary at resid_post_{l*}: the difference in differences of
  (PR_match - PR_x)/PR_x across I's onset interval, x = control (m-c) and x = norepeat (m-n), with its
  Bonferroni-over-two interval and whether it passes (interval excludes 0 and |DiD| >= 0.02).
Then the raw PR of the three conditions at ln_final at steps 512 and 1000, and the per-layer source->query value
patch (match - control, eval split) at a few steps. Run names are the summary folder names; deduplicated runs are
separate rows, never pooled. Runs measured on a checkpoint subset (budget cap) show "—" at steps they lack.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

CELLS = ["random_decoy-first_q128_d32", "natural_decoy-first_q128_d32"]
PATCH_COMPS = ["match", "control", "norepeat", "m-c", "m-n"]


def iv(v):
    return "—" if not v or v[1] is None else f"({v[0]}, {v[1]}]"


def did(r):
    sign = "+" if r["est"] > 0 else "−"
    return (f"{r['est'] * 100:+.2f}% [{r['lo_bonf2'] * 100:+.2f}, {r['hi_bonf2'] * 100:+.2f}] "
            f"{'**passes** (' + sign + ')' if r['distinguishes'] else 'no'}")


def load(d):
    return (json.load(open(f"{d}/onsets.json")), np.load(f"{d}/behaviour.npz", allow_pickle=True),
            np.load(f"{d}/spectra.npz", allow_pickle=True), np.load(f"{d}/patch.npz", allow_pickle=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer_steps", default="1000,2000,10000,50000,143000")
    ap.add_argument("--explore_steps", default="512,1000,2000,3000,4000,5000,10000")
    a = ap.parse_args()
    runs = [(os.path.basename(os.path.normpath(d)), *load(d)) for d in a.summaries]
    out = []
    for c in CELLS:
        out += [f"### {c}", "",
                "| run | I onset | I half-rise | I at 1000 | I at 143000 | ℓ* | value patch at ℓ* (min from half-rise) | "
                "ln_final m−c | ln_final m−n | resid_post_ℓ* m−c | resid_post_ℓ* m−n |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, o, B, S, P in runs:
            steps = list(B["steps"]); ci = list(B["cells"]).index(c); k = list(B["stats"]).index("I")
            Iv = lambda s: "—" if s not in steps else f"{B['mean'][steps.index(s), ci, k]:.2f} [{B['lo'][steps.index(s), ci, k]:.2f}, {B['hi'][steps.index(s), ci, k]:.2f}]"
            bI = o["behaviour"][f"{c}/I"]; pd = o["panel_d_criterion"][c]
            pr, sr = o["primary_rank_readout"][c], o["secondary_rank_readout"][c]
            out.append(f"| {name} | {iv(bI['onset'])} | {iv(bI['half'])} | {Iv(1000)} | {Iv(143000)} | {o['lstar'][c]} | "
                       f"{'passes' if pd['passes'] else 'fails'} ({pd['min_mean_from_half']:.2f}) | {did(pr['rel m-c'])} | "
                       f"{did(pr['rel m-n'])} | {did(sr['rel m-c'])} | {did(sr['rel m-n'])} |")
        out.append("")
    out += ["### Participation ratio at ln_final (match / control / norepeat, full-sample estimate)", "",
            "| run | cell | step 512 | step 1000 |", "|---|---|---|---|"]
    for name, o, B, S, P in runs:
        steps = list(S["steps"]); site = list(S["sites"]).index("ln_final")
        for c in CELLS:
            f = lambda s: "—" if s not in steps else " / ".join(f"{v:.1f}" for v in S[c][steps.index(s), site, :3, 0, 0])
            out.append(f"| {name} | {c.split('_')[0]} | {f(512)} | {f(1000)} |")
    out += ["", "### Source→query value patch per layer, match − control (logits, eval split), random cell", ""]
    ls = [int(s) for s in a.layer_steps.split(",")]
    for name, o, B, S, P in runs:
        e = P[f"{CELLS[0]}/eval"]; steps = list(P["steps"]); L = e.shape[2] - 1
        out += [f"{name} (ℓ* = {o['lstar'][CELLS[0]]})", "", "| step | " + " | ".join(f"l{l}" for l in range(L)) + " |",
                "|---" * (L + 1) + "|"]
        for s in ls:
            if s in steps and np.isfinite(e[steps.index(s), 2, 0, 0, 0]):
                out.append(f"| {s} | " + " | ".join(f"{v:.2f}" for v in e[steps.index(s), 2, :L, PATCH_COMPS.index('m-c'), 0]) + " |")
        out.append("")
    # exploratory, not a pre-registered readout: the relative PR differences at ln_final through the rise, to see
    # whether runs differ in the sign of the difference or only in when it changes sign
    es = [int(s) for s in a.explore_steps.split(",")]
    out += ["### Exploratory: relative PR differences at ln_final through the rise (random cell, full-sample "
            "estimate ± jackknife SE)", "", "| run | comparison | " + " | ".join(map(str, es)) + " |",
            "|---|---|" + "---|" * len(es)]
    for name, o, B, S, P in runs:
        steps = list(S["steps"]); site = list(S["sites"]).index("ln_final"); comps = list(S["comps"])
        for cc in ("rel m-c", "rel m-n"):
            v = S[CELLS[0]][:, site, comps.index(cc), list(S["stats"]).index("pr")]
            out.append(f"| {name} | {cc.replace('rel ', '')} | " + " | ".join(
                "—" if s not in steps else f"{v[steps.index(s), 0] * 100:+.1f}% ± {v[steps.index(s), 1] * 100:.1f}" for s in es) + " |")
    out.append("")
    open(a.out, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
