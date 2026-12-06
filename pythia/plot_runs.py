"""Compact across-run figure for the P7 write-up: I, and the relative PR differences at ln_final,
(match - control)/control and (match - norepeat)/norepeat, against training step, one line per run, random-filler
primary cell, with the (512, 1000] band where every run so far has I's onset. Numpy + matplotlib only.

    python -m pythia.plot_runs --summaries results/pythia/pythia-70m results/pythia/pythia-70m-deduped ... --out figures/fig_runs

Identity: one hue per model size, solid for the standard Pile run and dashed for its deduplicated twin; the 70m
seed runs are thin grey lines. Lines show the estimate only (the per-run intervals are in each run's figure 1 and
in the table); runs are never pooled. Lines break across gaps of more than 10000 steps between measured checkpoints
(pythia-1b has none between 4000 and 143000), and an isolated checkpoint is drawn as a dot.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .plot_fig1 import COL, setup_x, xpos

CELL = "random_decoy-first_q128_d32"
HUE = {"70m": "#0b0b0b", "160m": "#2a78d6", "410m": "#eb6834", "1b": "#1baf7a"}


def style(name):
    if "seed" in name:
        return dict(color="#9a9893", lw=0.9, ls="-", zorder=1)
    size = name.replace("pythia-", "").replace("-deduped", "")
    return dict(color=HUE.get(size, "#7a5cc4"), lw=1.7, ls="--" if "deduped" in name else "-", zorder=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    seed_labelled = False
    for d in a.summaries:
        name = os.path.basename(os.path.normpath(d))
        B = np.load(f"{d}/behaviour.npz", allow_pickle=True)
        S = np.load(f"{d}/spectra.npz", allow_pickle=True)
        x = xpos(B["steps"])
        I = B["mean"][:, list(B["cells"]).index(CELL), list(B["stats"]).index("I")]
        sp = S[CELL][:, list(S["sites"]).index("ln_final"), :, list(S["stats"]).index("pr"), 0]
        comps = list(S["comps"])
        st = style(name)
        lab = name
        if "seed" in name:
            lab = "pythia-70m seeds" if not seed_labelled else None
            seed_labelled = True
        # runs measured on a checkpoint subset (budget cap): break the line where consecutive measured checkpoints are
        # more than 10000 steps apart, so no unmeasured stretch is drawn, and mark checkpoints left isolated by a break
        s = np.asarray(B["steps"]); gap = np.diff(s) > 10000
        iso = ~np.r_[False, ~gap] & ~np.r_[~gap, False]
        for ax, y, l in ((axs[0], I, lab), (axs[1], sp[:, comps.index("rel m-c")], None),
                         (axs[2], sp[:, comps.index("rel m-n")], None)):
            xb = np.insert(np.asarray(x, float), np.flatnonzero(gap) + 1, np.nan)
            yb = np.insert(np.asarray(y, float), np.flatnonzero(gap) + 1, np.nan)
            ax.plot(xb, yb, label=l, **st)
            if iso.any():
                ax.plot(np.asarray(x)[iso], np.asarray(y)[iso], "o", ms=5, color=st["color"], zorder=st["zorder"])
    titles = ["I = Δmatch − Δcontrol (logits)", "(PR_match − PR_control) / PR_control at ln_final",
              "(PR_match − PR_norepeat) / PR_norepeat at ln_final"]
    for ax, t in zip(axs, titles):
        setup_x(ax, B["steps"])
        ax.axvspan(512, 1000, color="#d9d8d3", alpha=0.6, lw=0, zorder=0)
        ax.axhline(0, color=COL["ink2"], lw=0.8)
        ax.set_title(t, loc="left", fontsize=10)
        ax.set_xlabel("training step")
    axs[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle(f"Across runs, {CELL}; shaded: (512, 1000], the onset interval of I in every run shown "
                 "(dashed: deduplicated-data twin)", fontsize=11, x=0.01, ha="left")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out + ".png", dpi=160)
    fig.savefig(a.out + ".pdf")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
