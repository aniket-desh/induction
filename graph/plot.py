"""Figure for graph-degree-pr, from summary.json (written by graph.analyze) and the per-graph files.

    python -m graph.plot --run runs/graph-degree-pr --summary experiments/graph-degree-pr/summary.json --out figures/fig_graph_degree_pr
"""
from __future__ import annotations

import argparse
import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {2: "#2a78d6", 4: "#1baf7a", 8: "#eb6834"}
ROLE_COL = {"pairs_first": "#0b0b0b", "pairs_second": "#8a5bd6", "walk": "#b0892a"}
ROLE_LAB = {"pairs_first": "first word of a pair", "pairs_second": "second word of a pair", "walk": "random walk"}


def pr(lam):
    lam = lam.astype(np.float64)
    return lam.sum(-1) ** 2 / (lam**2).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = json.load(open(a.summary))
    Z = [np.load(f) for f in sorted(glob.glob(f"{a.run}/graph[0-9][0-9].npz"))]
    L, lp = S["layers"], S["layers"].index(S["primary_layer"])
    pe, we = S["pair_edges"], S["walk_edges"]
    W = len(pe) - 1
    mid = [np.sqrt(max(pe[w], pe[1] / 2) * pe[w + 1]) for w in range(W)]       # window centres in pairs (log axis)
    degs = sorted(COL)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4))

    # a: behaviour by degree and window
    for k in degs:
        ax[0, 0].plot(mid, [S["behaviour"]["pairs"][f"w{w}"][f"deg{k}"] for w in range(W)], "o-", color=COL[k], label=f"degree {k}")
        ax[0, 0].plot(mid, [S["behaviour"]["pairs"][f"w{w}"][f"coverage_deg{k}"] for w in range(W)], ":", color=COL[k], lw=1.2)
    ax[0, 0].set(xscale="log", xlabel="pairs of context (window centre)", ylabel="p(next token is a neighbour)", ylim=(0, 1.02),
                 title="a  Rule following at the first word of a pair\n(dotted: share of the node's neighbours already shown)")
    ax[0, 0].legend(frameon=False, fontsize=8)

    # b: PR per node in the last window, primary readout, one dot per node, per-graph class means joined
    n_late = S["N_LATE"]["pairs_first"]
    for g, z in enumerate(Z):
        deg = z["A"].sum(1)
        p = pr(z["pairs_first/eig_late"][lp])
        jit = (np.random.default_rng(g).random(len(deg)) - 0.5) * 0.25
        ax[0, 1].scatter(np.log2(deg) + jit, p, s=7, color=[COL[int(k)] for k in deg], alpha=0.35, lw=0)
        ax[0, 1].plot(np.log2(degs), [np.exp(np.nanmean(np.log(p[deg == k]))) for k in degs], color="#52514e", lw=0.6, alpha=0.6)
    d = S["spectra"]["pairs_first"]["layers"][str(S["primary_layer"])]
    ax[0, 1].plot(np.log2(degs), [d["pr_late_by_degree"][str(k)] for k in degs], "o-", color="#0b0b0b", lw=2.2, label="mean over graphs")
    r = d["pr_late"]
    ttl = (f"ratio 8/2 = {r['ratio_8_over_2']:.3f} [{r['ratio_ci'][0]:.3f}, {r['ratio_ci'][1]:.3f}]" if "slope" in r else "missing")
    ax[0, 1].set(xticks=np.log2(degs), xticklabels=[str(k) for k in degs], xlabel="degree of the node", ylabel=f"PR (n = {n_late} rows per node)",
                 title=f"b  PR at the first word, block {S['primary_layer']}, last window\n{ttl}")
    ax[0, 1].legend(frameon=False, fontsize=8)

    # c: ratio by context window at n = N_SMALL, three roles
    for role in ROLE_COL:
        ws = S["spectra"][role]["layers"][str(S["primary_layer"])]["windows_n_small"]
        x = [m * (1 + 0.06 * (list(ROLE_COL).index(role) - 1)) for m in mid]
        ok = [i for i, w in enumerate(ws) if "slope" in w]
        y = np.array([ws[i]["ratio_8_over_2"] for i in ok])
        ci = np.array([ws[i]["ratio_ci"] for i in ok]).reshape(-1, 2)
        ax[0, 2].errorbar([x[i] for i in ok], y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt="o-", color=ROLE_COL[role], ms=4, capsize=2, label=ROLE_LAB[role])
    ax[0, 2].axhline(1, color="#52514e", lw=0.8)
    ax[0, 2].set(xscale="log", xlabel="pairs of context (window centre; walks: tokens / 3)", ylabel="PR ratio, degree 8 over degree 2",
                 title=f"c  Degree effect against context, n = {S['N_SMALL']} rows per node")
    ax[0, 2].legend(frameon=False, fontsize=8)

    # d: ratio by layer, last window, three roles, at n and by the moment estimate
    for role in ROLE_COL:
        for key, ls, lab in (("pr_late", "-", f"{ROLE_LAB[role]} (n = {S['N_LATE'][role]})"), ("pr_moment_late", "--", None)):
            pts = [(l, S["spectra"][role]["layers"][str(l)][key]) for l in L]
            pts = [(l, v) for l, v in pts if "slope" in v]
            if pts:
                y = np.array([v["ratio_8_over_2"] for _, v in pts])
                ci = np.array([v["ratio_ci"] for _, v in pts])
                ax[1, 0].errorbar([l for l, _ in pts], y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt="o" + ls, color=ROLE_COL[role], ms=4, capsize=2, label=lab)
    ax[1, 0].axhline(1, color="#52514e", lw=0.8)
    for m in (S["margin"], 1 / S["margin"]):
        ax[1, 0].axhline(m, color="#52514e", lw=0.6, ls=":")
    ax[1, 0].set(xlabel="block", ylabel="PR ratio, degree 8 over degree 2", xticks=L,
                 title="d  Degree effect by layer, last window\n(solid: fixed n; dashed: moment estimate; dotted: ±10%)")
    ax[1, 0].legend(frameon=False, fontsize=7.5)

    # e: PR against n by degree, last window, primary layer
    for role, ls in (("pairs_first", "-"), ("walk", "--")):
        d = S["spectra"][role]["layers"][str(S["primary_layer"])]
        ns = [int(n) for n in d["pr_curve_by_degree"]] + [S["N_LATE"][role]]
        for k in degs:
            y = np.array([d["pr_curve_by_degree"][str(n)][str(k)] for n in ns[:-1]] + [d["pr_late_by_degree"][str(k)]])
            ok = np.isfinite(y)                                                   # a missing group is left out, not drawn
            ax[1, 1].plot(np.array(ns)[ok], y[ok], "o" + ls, color=COL[k], ms=4, label=f"degree {k}, {ROLE_LAB[role]}")
    ax[1, 1].plot(ns, [n - 1 for n in ns], color="#b9b8b3", lw=0.8, label="cap, n − 1")
    ax[1, 1].set(xscale="log", yscale="log", xlabel="rows per node, n", ylabel="PR", title=f"e  PR against sample count, block {S['primary_layer']}, last window")
    ax[1, 1].legend(frameon=False, fontsize=7)

    # f: total variance and top eigenvalue share by degree, last window, primary layer
    for role in ROLE_COL:
        d = S["spectra"][role]["layers"][str(S["primary_layer"])]
        t = np.array([d["totvar_late_by_degree"][str(k)] for k in degs])
        ax[1, 2].plot(np.log2(degs), t / t[0], "o-", color=ROLE_COL[role], label=f"total variance, {ROLE_LAB[role]}")
        ax[1, 2].plot(np.log2(degs), [d["top1_late_by_degree"][str(k)] / d["top1_late_by_degree"][str(degs[0])] for k in degs], "s:", color=ROLE_COL[role], ms=4)
    ax[1, 2].axhline(1, color="#52514e", lw=0.8)
    ax[1, 2].set(xticks=np.log2(degs), xticklabels=[str(k) for k in degs], xlabel="degree of the node", ylabel="relative to degree 2",
                 title="f  Total variance (solid) and top-eigenvalue share (dotted)")
    ax[1, 2].legend(frameon=False, fontsize=7.5)

    from matplotlib.ticker import NullFormatter, ScalarFormatter
    for x, ticks in ((ax[0, 0], mid), (ax[0, 2], mid), (ax[1, 1], ns)):      # plain numbers on the log axes
        x.set_xticks([round(t) for t in ticks])
        x.xaxis.set_major_formatter(ScalarFormatter())
        x.xaxis.set_minor_formatter(NullFormatter())
    for x in ax.ravel():
        x.spines[["top", "right"]].set_visible(False)
        x.grid(True, color="#e4e3df", lw=0.6)
        x.title.set_fontsize(10)
        x.title.set_ha("left"); x.title.set_position((0, 1))
    fig.suptitle(f"{S['model']}, in-context graph tracing on {S['n_graphs']} random graphs (24 words: 8 each with 2, 4 and 8 neighbours). "
                 "Intervals: 95% bootstrap over graphs.", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(a.out + ".png", dpi=160)
    fig.savefig(a.out + ".pdf")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
