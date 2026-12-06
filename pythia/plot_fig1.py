"""Figure 1 (four panels on a shared checkpoint axis) and the layer-by-checkpoint patching heatmaps, from the small
summary files written by analyze.py. Runs on the coordinator (numpy + matplotlib only).

    python -m pythia.plot_fig1 --summary results/pythia/pythia-70m --out figures/fig1_pythia70m --cell random_decoy-first_q128_d32

Choices fixed in PLAN.md and the experiment definition, not chosen from the plot:
  A  copy accuracy, top-1 over the vocabulary equals the source token (solid) and two-way sign(m) (dashed, chance 0.5)
  B  Delta_match, Delta_control, Delta_norepeat and I = Delta_match - Delta_control, mean over families, 95% bootstrap
  C  participation ratio at ln_final (after the final LayerNorm, what the unembedding reads; primary) and at
     resid_post_l* (residual after block l*, before any LayerNorm; beside it; resid_post_3 for pythia-70m) for match, control, norepeat, and below
     each the paired relative differences (PR_match - PR_x) / PR_x with 32-block jackknife intervals. Site fixed by
     the coordinator on 2026-12-02 after the three-checkpoint pilot, before the full curves existed.
A supplementary figure (<out>_sites) shows PR and the top-1 eigenvalue fraction at every site.
  D  source->query edge patch at layer l* (picked on the select split at the last checkpoint), eval split,
     match against control (the lag-matched distractor)
The x axis is log-scaled training step; step 0 is drawn at x = 0.5 and labelled 0. The shaded band is the onset
interval of I (onset rule in analyze.py).
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"match": "#2a78d6", "control": "#eb6834", "norepeat": "#1baf7a", "I": "#0b0b0b", "grid": "#e4e3df",
       "ink2": "#52514e"}
PATCH_COMPS = ["match", "control", "norepeat", "m-c", "m-n"]


def xpos(steps):
    s = np.asarray(steps, float)
    return np.where(s == 0, 0.5, s)


def setup_x(ax, steps):
    ax.set_xscale("log")
    ax.set_xlim(0.4, max(steps) * 1.3)
    ticks = [0.5, 1, 10, 100, 1000, 10000, 100000]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0", "1", "10", "100", "1k", "10k", "100k"])
    ax.grid(True, color=COL["grid"], lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def band(ax, iv):
    if iv and iv[0] is not None:
        ax.axvspan(xpos([iv[0]])[0], xpos([iv[1]])[0], color="#d9d8d3", alpha=0.6, lw=0, zorder=0)


def line(ax, x, mlh, color, label, ls="-", lw=1.8):
    ok = np.isfinite(mlh[:, 0])     # unpatched checkpoints are NaN in runs with a reduced patch set; join the rest
    x, mlh = np.asarray(x)[ok], mlh[ok]
    ax.plot(x, mlh[:, 0], color=color, ls=ls, lw=lw, label=label)
    ax.fill_between(x, mlh[:, 1], mlh[:, 2], color=color, alpha=0.18, lw=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--cell", default="random_decoy-first_q128_d32")
    ap.add_argument("--title", default="Pythia-70M")
    ap.add_argument("--site2", default="", help="second PR site of panel C; default resid_post_{l*} (resid_post_3 for 70m)")
    ap.add_argument("--families", type=int, default=8192, help="families per primary cell, for the title")
    a = ap.parse_args()
    B = np.load(f"{a.summary}/behaviour.npz")
    Sp = np.load(f"{a.summary}/spectra.npz")
    Pt = np.load(f"{a.summary}/patch.npz")
    on = json.load(open(f"{a.summary}/onsets.json"))
    steps = B["steps"]
    x = xpos(steps)
    cells = list(B["cells"])
    ci = cells.index(a.cell)
    stats = list(B["stats"])
    beh = np.stack([B["mean"], B["lo"], B["hi"]], -1)[:, ci]          # (steps, stat, 3)
    g = lambda k: beh[:, stats.index(k)]
    iv = on["behaviour"][f"{a.cell}/I"]["onset"]
    hv = on["behaviour"][f"{a.cell}/I"]["half"]
    sites = list(Sp["sites"])
    comps = list(Sp["comps"])
    sstats = list(Sp["stats"])
    lstar = json.loads(str(Pt["lstar"]))[a.cell]
    pe = Pt[f"{a.cell}/eval"]                                          # (steps, kind, layer, comp, 3)
    L = pe.shape[2] - 1
    site2 = a.site2 or f"resid_post_{lstar}"

    fig = plt.figure(figsize=(14, 10.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 0.62, 0.62], hspace=0.62, wspace=0.42)
    axA = fig.add_subplot(gs[0, 0:2])
    axB = fig.add_subplot(gs[0, 2:4])
    axC = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    axC2 = [fig.add_subplot(gs[2, 0], sharex=axC[0]), fig.add_subplot(gs[2, 1], sharex=axC[1])]
    axD = fig.add_subplot(gs[1:, 2:4])

    for c in ("match", "control", "norepeat"):
        line(axA, x, g(f"acc1_{c}"), COL[c], f"{c}, top-1")
        line(axA, x, g(f"acc2_{c}"), COL[c], f"{c}, two-way B vs C", ls="--", lw=1.1)
    axA.axhline(0.5, color=COL["ink2"], lw=0.8, ls=":")
    axA.set_ylim(-0.02, 1.02)
    axA.set_ylabel("copy accuracy")
    axA.set_title("A. Copy accuracy at the query", loc="left", fontsize=11)
    axA.legend(fontsize=7.5, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))

    line(axB, x, g("D_match"), COL["match"], "Δmatch")
    line(axB, x, g("D_control"), COL["control"], "Δcontrol")
    line(axB, x, g("D_norepeat"), COL["norepeat"], "Δnorepeat", lw=1.1)
    line(axB, x, g("I"), COL["I"], "I = Δmatch − Δcontrol", lw=2.4)
    axB.axhline(0, color=COL["ink2"], lw=0.8)
    axB.set_ylabel("logits  (m = logit C − logit B)")
    axB.set_title("B. Effect of the source token on m", loc="left", fontsize=11)
    axB.legend(fontsize=8, frameon=False, loc="upper left")

    for j, site in enumerate(("ln_final", site2)):
        sp = Sp[a.cell][:, sites.index(site), :, sstats.index("pr")]      # (steps, comp, [est, se, lo, hi])
        for c in ("match", "control", "norepeat"):
            k = comps.index(c)
            axC[j].plot(x, sp[:, k, 0], color=COL[c], lw=1.6, label=c)
            axC[j].fill_between(x, sp[:, k, 2], sp[:, k, 3], color=COL[c], alpha=0.18, lw=0)
        axC[j].set_title(("C. " if j == 0 else "") + f"PR at the query, {site}", loc="left", fontsize=10)
        if j == 0:
            axC[j].set_ylabel("participation ratio")
            axC[j].legend(fontsize=7.5, frameon=False)
        for cc, lab in (("rel m-c", "vs control"), ("rel m-n", "vs norepeat")):
            k = comps.index(cc)
            col = COL["control"] if cc == "rel m-c" else COL["norepeat"]
            axC2[j].plot(x, sp[:, k, 0], color=col, lw=1.6, label=f"(match − x)/x, x {lab}")
            axC2[j].fill_between(x, sp[:, k, 2], sp[:, k, 3], color=col, alpha=0.2, lw=0)
        axC2[j].axhline(0, color=COL["ink2"], lw=0.8)
        if j == 0:
            axC2[j].set_ylabel("relative PR difference")
            axC2[j].legend(fontsize=7, frameon=False)

    for c in ("match", "control", "norepeat"):
        line(axD, x, pe[:, 2, lstar, PATCH_COMPS.index(c)], COL[c], c, lw=1.8 if c != "norepeat" else 1.1)
    line(axD, x, pe[:, 2, lstar, PATCH_COMPS.index("m-c")], COL["I"], "match − control", lw=2.4)
    axD.axhline(0, color=COL["ink2"], lw=0.8)
    axD.set_ylabel("signed effect on m (logits), toward donor's source")
    axD.set_title(f"D. Source→query value patch at layer {lstar} (all heads), eval split", loc="left", fontsize=11)
    axD.legend(fontsize=8, frameon=False, loc="upper left")

    for ax in [axA, axB, axD] + axC + axC2:
        setup_x(ax, steps)
        band(ax, iv)
    for ax in axC + axC2:
        ax.set_xticks([0.5, 10, 1000, 100000])
        ax.set_xticklabels(["0", "10", "1k", "100k"])
    for ax in axC2 + [axD, axB]:
        ax.set_xlabel("training step")
    nfam = f"{a.families} families" if "q128_d32" in a.cell else ""
    ivs = lambda v: "none" if not v else f"({v[0]}, {v[1]}]"
    fig.suptitle(f"{a.title}, {a.cell} ({nfam}).\nShaded: onset interval of I {ivs(iv)}; half-rise interval {ivs(hv)}"
                 + (", both inside one gap between released checkpoints" if iv == hv and iv else ""),
                 fontsize=12, x=0.01, ha="left")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out + ".png", dpi=160, bbox_inches="tight")
    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------------- every site: PR and top-1 eigenvalue fraction per condition
    fig, axs = plt.subplots(2, len(sites), figsize=(2.6 * len(sites), 5.4), sharex=True, constrained_layout=True)
    for j, site in enumerate(sites):
        for r, st in enumerate(("pr", "top1")):
            v = Sp[a.cell][:, j, :, sstats.index(st)]
            for c in ("match", "control", "norepeat"):
                k = comps.index(c)
                axs[r, j].plot(x, v[:, k, 0], color=COL[c], lw=1.3, label=c)
                axs[r, j].fill_between(x, v[:, k, 2], v[:, k, 3], color=COL[c], alpha=0.18, lw=0)
            setup_x(axs[r, j], steps)
            axs[r, j].set_xticks([0.5, 10, 1000, 100000])
            axs[r, j].set_xticklabels(["0", "10", "1k", "100k"])
            band(axs[r, j], iv)
            if r == 0:
                axs[r, j].set_title(site, fontsize=9)
                axs[r, j].set_yscale("log")
            else:
                axs[r, j].set_ylim(0, 1)
                axs[r, j].set_xlabel("step")
        axs[0, 0].set_ylabel("participation ratio")
        axs[1, 0].set_ylabel("top-1 eigenvalue fraction")
    axs[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"{a.title}, {a.cell}: query-site spectra at every site (32-block jackknife intervals)", fontsize=11)
    fig.savefig(a.out + "_sites.png", dpi=150)
    fig.savefig(a.out + "_sites.pdf")
    plt.close(fig)

    # ---------------- heatmaps: kind x {match, control, match - control}, layer by checkpoint
    fig, axs = plt.subplots(3, 3, figsize=(15, 9), sharex=True, sharey=True, constrained_layout=True)
    kinds = [("src", "source residual patch, resid_pre.l at s"), ("query", "query residual patch, resid_pre.l at q"),
             ("edge", "source→query value patch, layer l")]
    # each checkpoint's cell runs from its own step to the next checkpoint; the (512, 1000] gap, where I rises and
    # nothing was measured, is hatched instead of being filled with step 512's value
    edges_x = np.concatenate([x, [x[-1] * 1.05]])
    for ki, (k, lab) in enumerate(kinds):
        nl = L + 1 if k != "edge" else L
        for j, comp in enumerate(("match", "control", "m-c")):
            Z = pe[:, ki, :nl, PATCH_COMPS.index(comp), 0].T
            vmax = np.nanmax(np.abs(pe[:, ki, :nl, :2, 0])) or 1
            ax = axs[ki, j]
            im = ax.pcolormesh(edges_x, np.arange(nl + 1) - 0.5, Z, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="flat")
            ax.set_xscale("log")
            ax.set_xticks([0.5, 1, 10, 100, 1000, 10000, 100000])
            ax.set_xticklabels(["0", "1", "10", "100", "1k", "10k", "100k"])
            ax.set_title(f"{lab}: {comp.replace('m-c', 'match − control')}", fontsize=9, loc="left")
            if j == 0:
                ax.set_ylabel("layer l")
            if ki == 2:
                ax.set_xlabel("training step")
            for i in range(len(x) - 1):
                if steps[i] == 512 and steps[i + 1] == 1000:
                    ax.add_patch(plt.Rectangle((x[i], -0.5), x[i + 1] - x[i], nl, facecolor="#d9d8d3", edgecolor="#8a8984",
                                               hatch="///", lw=0, zorder=3))
        fig.colorbar(im, ax=axs[ki], shrink=0.8, label="signed effect on m (logits)")
    fig.suptitle(f"{a.title}, {a.cell}: patch effects, eval split, mean of both directions.\nEach cell spans from its "
                 f"checkpoint to the next; hatched: (512, 1000], where nothing was measured (onset interval of I: ({iv[0]}, {iv[1]}])" if iv else "",
                 fontsize=10)
    fig.savefig(a.out + "_heatmaps.png", dpi=150)
    fig.savefig(a.out + "_heatmaps.pdf")
    plt.close(fig)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
