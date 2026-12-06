"""Small-multiples figure for the post-jump divergence test: one column per model.

Rows: (1) accuracy of the repeated trigram, its first occurrence and the identical-target control, on the documents
where the first occurrence exists; (2) relative PR difference repeat - first occurrence at ln_final, with the
identical-target contrast on all documents for reference; (3) the same for entropy effective rank. Bands are the
summary's 95% intervals. Shading: the model's half-rise interval (grey) and late window [5 t_b, 20 t_b] (light blue).
The dashed horizontal line is the step-0 value of repeat - first occurrence; the pre-registered rule compares the
late window with it.

Usage: python plot_replicate.py --models NAME=SUMMARY_DIR ... --tag L96 --out ../figures/fig_natural_replicate
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="label=summary_folder")
    ap.add_argument("--tag", default="L96")
    ap.add_argument("--site", default="ln_final")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    M = [m.split("=", 1) for m in a.models]
    fig, ax = plt.subplots(3, len(M), figsize=(3.1 * len(M), 8.2), sharex=True, sharey="row", squeeze=False)
    for c, (label, folder) in enumerate(M):
        z = np.load(f"{folder}/summary_{a.tag}.npz")
        r = json.load(open(f"{folder}/summary_{a.tag}.json"))
        steps = z["steps"].astype(float)
        si = list(z["sites"]).index(a.site)
        hr = r["windows"].get("half_rise")
        n_first = r["subsets"]["firstocc"]["n"]
        for row in range(3):
            if hr and hr[0] is not None:
                ax[row, c].axvspan(*hr, color="0.85", lw=0)
                ax[row, c].axvspan(5 * hr[1], 20 * hr[1], color="#d6e6f7", lw=0)
        p = "sub/firstocc/beh/"
        acc_rep = z[p + "acc/repeat-first/mean"] + z[p + "acc/first/mean"]   # repeat accuracy on the same documents
        ax[0, c].plot(steps, acc_rep, color=BLUE, lw=2, label="repeated trigram")
        ax[0, c].plot(steps, z[p + "acc/first/mean"], color=VIOLET, lw=2, ls="-.", label="first occurrence")
        ax[0, c].plot(steps, acc_rep - z[p + "acc/repeat-ident_target/mean"], color=AQUA, lw=2, ls=":",
                      label="non-repeat, identical target")
        ax[0, c].set_title(f"{label}\n(n = {n_first} documents)", fontsize=10)
        for row, j in ((1, 0), (2, 1)):
            q = "sub/firstocc/contr/rel/repeat-first/"
            e, lo, hi = (100 * z[q + x][:, si, j] for x in ("est", "lo", "hi"))
            ax[row, c].fill_between(steps, lo, hi, color=VIOLET, alpha=0.25, lw=0)
            ax[row, c].plot(steps, e, color=VIOLET, lw=2, ls="-.", label="repeat − first occurrence")
            q2 = "contr/rel/repeat-ident_target/"
            e2, lo2, hi2 = (100 * z[q2 + x][:, si, j] for x in ("est", "lo", "hi"))
            ax[row, c].fill_between(steps, lo2, hi2, color=AQUA, alpha=0.2, lw=0)
            ax[row, c].plot(steps, e2, color=AQUA, lw=1.5, ls=":", label="repeat − identical target (all documents)")
            ax[row, c].axhline(e[0], color=VIOLET, lw=0.8, ls="--")
            ax[row, c].axhline(0, color="0.3", lw=0.6)
    for c in range(len(M)):
        ax[2, c].set_xscale("symlog", linthresh=1)
        ax[2, c].set_xlim(0, 1.6e5)
        ax[2, c].set_xlabel("training step (symlog)")
        for row in range(3):
            ax[row, c].grid(alpha=0.3)
            ax[row, c].spines[["top", "right"]].set_visible(False)
    ax[0, 0].set_ylabel("top-1 accuracy")
    ax[1, 0].set_ylabel(f"relative PR difference at {a.site} (%)")
    ax[2, 0].set_ylabel(f"relative entropy-rank\ndifference at {a.site} (%)")
    ax[0, 0].legend(fontsize=7, loc="upper left", frameon=False)
    ax[1, 0].legend(fontsize=7, loc="lower left", frameon=False)
    ctx = a.tag.lstrip("L")
    fig.suptitle(f"Post-jump divergence across Pythia runs, {ctx} tokens of context: repeated-trigram events against "
                 f"the first occurrence of the same trigram", fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Bands: 95% intervals (32-block document jackknife). Grey: each model's half-rise interval "
             "of the accuracy difference repeat − identical target; light blue: the late window [5 t_b, 20 t_b] of "
             "the pre-registered rule; dashed: step-0 value of repeat − first occurrence.", fontsize=7.5, color="0.3")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=150)


if __name__ == "__main__":
    main()
