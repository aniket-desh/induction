"""Figures for the natural-text replication, from analyze.py summaries (numpy + matplotlib, runs on the coordinator).

Main figure (one context length): shared checkpoint axis (symlog in training step), behavioural onset and
half-rise intervals of the primary series (accuracy repeat - identical target) shaded grey in every panel.
  a  top-1 accuracy by group          b  target log-probability by group
  c  participation ratio by group     d  entropy effective rank by group     (at one site, default ln_final)
  e  relative PR difference (repeat - x) / x    f  same for entropy rank     (jackknife 95% bands)
Supplementary: relative PR difference at every site; PR against sample count.

Usage: python plot.py --summary ../results/natural --tag L96 --out ../figures/fig_natural_pythia70m
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"repeat": "#2a78d6", "random_nonrepeat": "#eb6834", "ident_target": "#1baf7a"}
LS = {"repeat": "-", "random_nonrepeat": "--", "ident_target": ":"}
LAB = {"repeat": "repeated trigram", "random_nonrepeat": "random non-repeat",
       "ident_target": "non-repeat, identical target"}
GROUPS = ["repeat", "random_nonrepeat", "ident_target"]
STATS = ["pr", "erank", "tv", "top1", "top5", "top10"]


def setup_ax(ax, steps):
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, steps.max() * 1.15)
    ax.grid(True, color="#e6e5e0", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def shade(ax, windows):
    for name, alpha in (("onset", 0.22), ("half_rise", 0.12)):
        if name in windows:
            a, b = windows[name]
            ax.axvspan(a, b, color="#8a8984", alpha=alpha, lw=0)


def band(ax, x, est, lo, hi, color, ls, label=None):
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(x, est, color=color, ls=ls, lw=2, label=label)


def main_figure(z, rep, tag, site, out):
    steps = z["steps"]
    sites = list(z["sites"])
    si = sites.index(site)
    win = rep["windows"]
    N = rep["N_docs"]
    fig, axes = plt.subplots(3, 2, figsize=(11, 10.5), sharex=True)
    (a, b), (c, d), (e, f) = axes
    for g in GROUPS:
        band(a, steps, z[f"beh/acc/{g}/mean"], z[f"beh/acc/{g}/lo"], z[f"beh/acc/{g}/hi"], COL[g], LS[g], LAB[g])
        band(b, steps, z[f"beh/lp/{g}/mean"], z[f"beh/lp/{g}/lo"], z[f"beh/lp/{g}/hi"], COL[g], LS[g])
        gi = GROUPS.index(g)
        for ax, k in ((c, 0), (d, 1)):
            band(ax, steps, z["spec/est"][:, si, gi, k], z["spec/lo"][:, si, gi, k], z["spec/hi"][:, si, gi, k],
                 COL[g], LS[g])
    for x in ("random_nonrepeat", "ident_target"):
        key = f"contr/rel/repeat-{x}"
        for ax, k in ((e, 0), (f, 1)):
            band(ax, steps, 100 * z[f"{key}/est"][:, si, k], 100 * z[f"{key}/lo"][:, si, k],
                 100 * z[f"{key}/hi"][:, si, k], COL[x], LS[x], f"repeat − {LAB[x]}")
    for ax in (e, f):
        ax.axhline(0, color="#52514e", lw=0.8)
    a.set_ylabel("top-1 accuracy on the target")
    b.set_ylabel("target log-probability (nats)")
    c.set_ylabel(f"participation ratio at {site}")
    d.set_ylabel(f"entropy effective rank at {site}")
    e.set_ylabel("relative PR difference (%)")
    f.set_ylabel("relative entropy-rank difference (%)")
    titles = ["a  Accuracy by group", "b  Log-probability by group", "c  Participation ratio",
              "d  Entropy effective rank (RankMe)", "e  Paired PR difference, (repeat − x) / x",
              "f  Paired entropy-rank difference"]
    for ax, t in zip(axes.flat, titles):
        setup_ax(ax, steps)
        shade(ax, win)
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold")
    for ax in (e, f):
        ax.set_xlabel("training step (symlog)")
    a.legend(frameon=False, fontsize=9, loc="upper left")
    e.legend(frameon=False, fontsize=9)
    ctx = tag.lstrip("L")
    onset = win.get("onset"); half = win.get("half_rise")
    fig.suptitle(f"Pythia-70M on held-out Pile text: repeated-trigram events and matched non-repeat controls, "
                 f"{ctx} tokens of context", fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.005,
             f"n = {N} documents, one position per group per document; {len(steps)} checkpoints. Bands: 95% intervals "
             f"(behaviour: document bootstrap, {rep['n_boot']} resamples; spectra: 32-block document jackknife). Grey: onset "
             f"interval {onset} (dark) and half-rise interval {half} (light, the primary window) of the accuracy "
             f"difference repeat − identical target.", fontsize=8, color="#52514e", wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=160)
    plt.close(fig)


def sites_figure(z, rep, tag, out, stat="pr"):
    steps, sites = z["steps"], list(z["sites"])
    k = STATS.index(stat)
    ncol = 4
    nrow = int(np.ceil(len(sites) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 3.2 * nrow), sharex=True)
    for si, (ax, s) in enumerate(zip(axes.flat, sites)):
        for x in ("random_nonrepeat", "ident_target"):
            key = f"contr/rel/repeat-{x}"
            band(ax, steps, 100 * z[f"{key}/est"][:, si, k], 100 * z[f"{key}/lo"][:, si, k],
                 100 * z[f"{key}/hi"][:, si, k], COL[x], LS[x], f"repeat − {LAB[x]}")
        ax.axhline(0, color="#52514e", lw=0.8)
        setup_ax(ax, steps); shade(ax, rep["windows"])
        ax.set_title(s, loc="left", fontsize=10, fontweight="bold")
    for ax in axes.flat[len(sites):]:
        ax.axis("off")
    axes.flat[0].set_ylabel(f"relative {stat} difference (%)")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Paired relative {stat.upper()} difference at every hook site, context {tag.lstrip('L')}, "
                 f"n = {rep['N_docs']} documents (32-block jackknife 95% bands)", x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=140)
    plt.close(fig)


def prn_figure(z, tag, out, site):
    keys = sorted([k for k in z.files if k.startswith("pr_vs_n/")], key=lambda k: int(k.split("step")[1]))
    if not keys:
        return
    si = list(z["sites"]).index(site)
    fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, keys):
        arr = z[key]                                   # (G, rows, 5): n, site, pr, erank, unbiased-moment pr
        for gi, g in enumerate(GROUPS):
            r = arr[gi][arr[gi][:, 1] == si]
            ax.plot(r[:, 0], r[:, 2], color=COL[g], ls=LS[g], marker="o", ms=5, lw=2, label=f"{LAB[g]} (plug-in)")
            ax.plot(r[:, 0], r[:, 4], color=COL[g], ls=LS[g], marker="x", ms=6, lw=1, alpha=0.7)
        ax.set_xscale("log", base=2)
        ax.set_title(f"step {key.split('step')[1]}", loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("documents used (N)")
        ax.grid(True, color="#e6e5e0", lw=0.6)
    axes[0].set_ylabel(f"participation ratio at {site}")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"PR against sample count, context {tag.lstrip('L')} (circles: plug-in; crosses: unbiased "
                 f"trace-moment estimate)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=140)
    plt.close(fig)


def firstocc_figure(z, rep, tag, site, out):
    """Documents with a first-occurrence control: accuracy of repeat vs first occurrence vs identical target, and
    the paired relative PR / entropy-rank differences restricted to those documents."""
    if "sub/firstocc/beh/acc/first/mean" not in z.files:
        return
    steps, sites = z["steps"], list(z["sites"])
    si = sites.index(site)
    n = rep["subsets"]["firstocc"]["n"]
    fo = "sub/firstocc/beh/"
    acc_first = (z[fo + "acc/first/mean"], z[fo + "acc/first/lo"], z[fo + "acc/first/hi"])
    # repeat and identical-target accuracy on the same documents follow from the stored paired differences
    rep_mean = z[fo + "acc/first/mean"] + z[fo + "acc/repeat-first/mean"]
    id_mean = rep_mean - z[fo + "acc/repeat-ident_target/mean"]
    colf = "#6250d6"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)
    a, b, c = axes
    a.plot(steps, rep_mean, color=COL["repeat"], ls=LS["repeat"], lw=2, label=LAB["repeat"])
    band(a, steps, *acc_first, colf, "-.", "first occurrence of the same trigram")
    a.plot(steps, id_mean, color=COL["ident_target"], ls=LS["ident_target"], lw=2, label=LAB["ident_target"])
    a.set_ylabel("top-1 accuracy")
    for ax, k, nm in ((b, 0, "PR"), (c, 1, "entropy rank")):
        for x, col, ls in (("first", colf, "-."), ("ident_target", COL["ident_target"], LS["ident_target"])):
            key = f"sub/firstocc/contr/rel/repeat-{x}"
            band(ax, steps, 100 * z[f"{key}/est"][:, si, k], 100 * z[f"{key}/lo"][:, si, k], 100 * z[f"{key}/hi"][:, si, k],
                 col, ls, f"repeat − {'first occurrence' if x == 'first' else LAB[x]}")
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_ylabel(f"relative {nm} difference at {site} (%)")
    for ax, t in zip(axes, ["a  Accuracy, documents with a first occurrence", "b  Paired PR difference",
                            "c  Paired entropy-rank difference"]):
        setup_ax(ax, steps); shade(ax, rep["windows"]); ax.set_xlabel("training step (symlog)")
        ax.set_title(t, loc="left", fontsize=11, fontweight="bold")
    a.legend(frameon=False, fontsize=8); b.legend(frameon=False, fontsize=8)
    fig.suptitle(f"First occurrence of the repeated trigram as control, context {tag.lstrip('L')}, n = {n} documents "
                 f"(bands: bootstrap / 32-block jackknife 95%)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--site", default="ln_final")
    ap.add_argument("--out", required=True, help="output path prefix of the main figure")
    a = ap.parse_args()
    z = np.load(os.path.join(a.summary, f"summary_{a.tag}.npz"))
    rep = json.load(open(os.path.join(a.summary, f"summary_{a.tag}.json")))
    main_figure(z, rep, a.tag, a.site, a.out)
    sites_figure(z, rep, a.tag, a.out + "_sites_pr", "pr")
    sites_figure(z, rep, a.tag, a.out + "_sites_erank", "erank")
    prn_figure(z, a.tag, a.out + "_pr_vs_n", a.site)
    firstocc_figure(z, rep, a.tag, a.site, a.out + "_firstocc")


if __name__ == "__main__":
    main()
