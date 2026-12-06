"""Figures for llama-demos, read straight from the raw readouts (no summary files), as PDF (vector) and PNG.

    cd induction && ../.venv/bin/python experiments/llama-demos/plot_figures.py

Encoding, fixed across figures: blue = the value B (in the single-source prompts, the source token S), orange = E,
grey = neither / reference. Error bars and bands are ±1 SE over the independent unit (families or prompts).

fig1_single_source   Does the preference follow the key? Per family, L_SE = z_S - z_E at the final A, averaged over
                     the family's S = B and S = C prompts; match (... D E ... A S ... A), control (keys swapped) and
                     norepeat (A new). Bottom: log p(S) and log p(E) by condition.
fig2_conflict        Frequency against recency. LD = z_B - z_E at the query after n_B `A B` and n_E `A E`
                     demonstrations (B is never the minority), with B last or E last; one column per n_E. Top: the
                     prompts as built. Bottom: the same prompts with every demonstration key A replaced by a fresh token
                     (no binding left; any remaining preference is not induction). Dotted: in-context counting,
                     log((n_B + 1)/(n_E + 1)).
fig3_influence       Leave-one-out influence of each demonstration: how far z_v - z_vbar (v its value) falls when only
                     that demonstration's key A is replaced, by rank from the end (1 = last).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "figures"
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]          # blue sequential steps 250, 400, 550, 700

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#e8e8e8",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "pdf.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False,
})


def mse(x, axis=0):
    x = np.asarray(x, float)
    return x.mean(axis), x.std(axis, ddof=1) / np.sqrt(x.shape[axis])


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def panel_label(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")


# ---------------------------------------------------------------------------------------------- single source
def single_source():
    """Per family f and condition c: L_SE = mean over S in {B, C} of (z_S - z_E); columns are CONDITIONS order."""
    out = {}
    for filler in ("natural", "random"):
        R = np.load(HERE / f"singlesrc/readouts_{filler}_decoy-first_q128_d32.npz")
        zS = np.where(np.arange(6) % 2 == 0, R["z_B"], R["z_C"]).astype(float)       # S = B in even columns, C in odd
        zE, lse = R["z_E"].astype(float), R["lse"].astype(float)
        pair = lambda x: x.reshape(len(x), 3, 2).mean(-1)                         # (F, 3): match, control, norepeat
        out[filler] = dict(L=pair(zS - zE), lpS=pair(zS - lse), lpE=pair(zE - lse))
    fig = plt.figure(figsize=(7.0, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.6, wspace=0.25, top=0.84)
    conds = [("match", "match  … D E … A S … A", BLUE), ("control", "control  … A E … D S … A", ORANGE),
             ("norepeat", "norepeat  … G E … D S … A", GREY)]
    for k, filler in enumerate(("natural", "random")):
        ax = fig.add_subplot(gs[0, k])
        L = out[filler]["L"]
        bins = np.linspace(-25, 25, 76)
        for ci, (_, lab, c) in enumerate(conds):
            ax.hist(L[:, ci], bins=bins, histtype="step", color=c, lw=1.4, label=lab)
            ax.axvline(L[:, ci].mean(), color=c, lw=1, ls=(0, (2, 1.5)))
        K, Kse = mse(L[:, 0] - L[:, 1])
        ax.axvline(0, color=INK2, lw=0.7)
        ax.set(xlabel=r"$z_S - z_E$ at the final A (logits)", ylabel="families" if k == 0 else None,
               title=f"{filler}-text filler" if filler == "natural" else "random-token filler", xlim=(-25, 25))
        ax.text(0.98, 0.96, f"K = {K:.1f} ± {Kse:.2f}\n2048 families", transform=ax.transAxes, ha="right", va="top",
                color=INK, fontsize=7.5)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)                                   # headroom for the K label
        panel_label(ax, "ab"[k])
        if k == 0:
            h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.955), fontsize=7.2, handlelength=1.4)
    ax = fig.add_subplot(gs[1, :])
    x = np.arange(3)
    for k, (filler, mk, off) in enumerate((("natural", "o", -0.09), ("random", "s", 0.09))):
        for key, c, lab in (("lpS", BLUE, "S (source token)"), ("lpE", ORANGE, "E (decoy value)")):
            m, s = mse(out[filler][key])
            ax.errorbar(x + off + (0.02 if key == "lpE" else -0.02), m, s, color=c, marker=mk, ls="none", ms=5,
                        mfc=c if filler == "natural" else "white", mew=1.3,
                        label=f"{lab}, {filler} filler")
    ax.set_xticks(x, [c[0] for c in conds])
    ax.set(ylabel="log-probability at the final A", xlim=(-0.5, 2.5))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7)
    panel_label(ax, "c")
    fig.suptitle("Llama-3.1-8B, one earlier source: the preference flips with the keys", x=0.06, ha="left",
                 fontsize=9.5, y=1.0)
    save(fig, "fig1_single_source")
    return out


# ---------------------------------------------------------------------------------------------- conflict
def conflict_arrays():
    """Per prompt: cell (n_B, n_E, last), LD for orig / none / drop_j, and the arrangement of A's values."""
    Z = np.load(HERE / "conflict/readouts.npz")
    cell, arr = Z["prompt_cell"].astype(int), Z["prompt_arr"].astype(int)
    N = len(cell)
    col = np.where(Z["kind"] == 2, 1 + Z["j"], Z["kind"]).astype(int)               # 0 orig, 1 none, 1 + j drop_j
    LD = np.full((N, 10), np.nan)
    LD[Z["prompt"], col] = Z["z_B"].astype(float) - Z["z_E"]
    sign = np.where(arr == 0, 1.0, np.where(arr == 1, -1.0, np.nan))               # +1 for an `A B` demo, -1 `A E`
    infl = sign * (LD[:, :1] - LD[:, 2:])                                          # (N, 8), j = 1..8 in position order
    return cell, arr, LD, infl


def conflict(cell, LD):
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.9), sharex=True, gridspec_kw=dict(hspace=0.35, wspace=0.32))
    for nE in range(5):
        for row, (vi, what) in enumerate(((0, "as built"), (1, "every demonstration key replaced"))):
            ax = axes[row, nE]
            for last, c, mfc, lab in ((0, BLUE, BLUE, "B last"), (1, ORANGE, "white", "E last")):
                nBs = [nB for nB in range(max(nE, 1), 5) if not (nE == 0 and last == 1)]
                if not nBs:
                    continue
                ms_ = [mse(LD[(cell[:, 0] == nB) & (cell[:, 1] == nE) & (cell[:, 2] == last), vi]) for nB in nBs]
                m, s = np.array(ms_).T
                ax.errorbar(nBs, m, s, color=c, marker="o", mfc=mfc, mew=1.3, capsize=0, label=lab)
                if row == 0 and nE == 1:
                    i = nBs.index(3)
                    ax.annotate(f"{m[i]:.2f}", (3, m[i]), xytext=(4, -9 if last else 4), textcoords="offset points",
                                fontsize=7, color=INK)
            if row == 0:
                nB = np.arange(max(nE, 1), 5)
                ax.plot(nB, np.log((nB + 1) / (nE + 1)), ls=":", color=GREY, lw=1.4, label="counting")
                ax.set_title(f"$n_E$ = {nE}" + ("  (no conflict)" if nE == 0 else ""))
            ax.axhline(0, color=INK2, lw=0.7)
            ax.set_xticks(range(1, 5))
            ax.set_xlim(0.6, 4.4)
            if row == 1:
                ax.set_xlabel("$n_B$")
        axes[0, 0].set_ylabel("$z_B - z_E$ (logits)\nprompts as built")
        axes[1, 0].set_ylabel("$z_B - z_E$ (logits)\nkeys replaced")
    for row in range(2):                                      # n_E >= 1 panels share a y range; n_E = 0 keeps its own
        lo = min(axes[row, k].get_ylim()[0] for k in range(1, 5))
        hi = max(axes[row, k].get_ylim()[1] for k in range(1, 5))
        for k in range(1, 5):
            axes[row, k].set_ylim(lo, hi)
    axes[0, 0].text(0.04, 0.97, "own scale", transform=axes[0, 0].transAxes, fontsize=6.8, color=INK2, va="top")
    axes[1, 0].text(0.04, 0.97, "own scale", transform=axes[1, 0].transAxes, fontsize=6.8, color=INK2, va="top")
    h, l = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Frequency against recency: the more frequent value wins; the last one adds 0.2–1.8 logits",
                 x=0.06, ha="left", y=1.0, fontsize=9.5)
    save(fig, "fig2_conflict")


def influence(cell, arr, infl):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.35))
    M = (arr >= 0).sum(1)
    rank = M[:, None] - np.arange(8)[None, :]                                       # 1 = last demonstration
    ax = axes[0]
    for nB in range(1, 5):
        sel = (cell[:, 0] == nB) & (cell[:, 1] == 0)
        m, s = mse(infl[sel, :nB])
        r = np.arange(nB, 0, -1)
        ax.errorbar(r, m, s, color=RAMP[nB - 1], marker="o", label=f"$n_B$ = {nB}")
    ax.set(xlabel="rank from the end (1 = last)", ylabel="influence (logits)", title="every demonstration is AB",
           xticks=range(1, 5), xlim=(4.4, 0.6), ylim=(0, None))
    ax.legend(loc="upper left", handlelength=1.2)
    for k, (last, name) in enumerate(((1, "three AB + one AE, E last"), (0, "three AB + one AE, B last"))):
        ax = axes[k + 1]
        sel = (cell[:, 0] == 3) & (cell[:, 1] == 1) & (cell[:, 2] == last)
        for v, c, lab, off in ((0, BLUE, "an AB", -0.06), (1, ORANGE, "the AE", 0.06)):
            pts = []
            for r in range(1, 5):
                x = infl[sel][(arr[sel] == v) & (rank[sel] == r)]
                if len(x) >= 2:
                    pts.append((r, *mse(x), len(x)))
            if pts:
                r, m, s, n = np.array(pts).T
                ax.errorbar(r + off, m, s, color=c, marker="o", ls="none", label=lab)
        ax.set(xlabel="rank from the end (1 = last)", title=name, xticks=range(1, 5), xlim=(4.4, 0.6), ylim=(0, 9.5))
        ax.legend(loc="upper left", handlelength=1.0)
    for k, ax in enumerate(axes):
        panel_label(ax, "abc"[k])
    fig.suptitle("Leave-one-out influence: the lone AE matters most, each redundant AB little",
                 x=0.06, ha="left", y=1.08, fontsize=9.5)
    save(fig, "fig3_influence")


if __name__ == "__main__":
    ss = single_source()
    cell, arr, LD, infl = conflict_arrays()
    conflict(cell, LD)
    influence(cell, arr, infl)
    # numbers the README quotes, recomputed here from the raw readouts
    for f in ("natural", "random"):
        L = ss[f]["L"]
        print(f, "L_SE match/control/norepeat", np.round(L.mean(0), 2), "K", round(float((L[:, 0] - L[:, 1]).mean()), 2))
    c31 = lambda last: (cell[:, 0] == 3) & (cell[:, 1] == 1) & (cell[:, 2] == last)
    print("(3,1) LD B last", np.round(mse(LD[c31(0), 0]), 2), "E last", np.round(mse(LD[c31(1), 0]), 2))
    print("(3,0) LD", np.round(mse(LD[(cell[:, 0] == 3) & (cell[:, 1] == 0), 0]), 2))
    print("(3,1) E last: influence of A E", np.round(mse(infl[c31(1)][arr[c31(1)] == 1]), 2),
          "sum of A B", np.round(mse(np.nansum(np.where(arr[c31(1)] == 0, infl[c31(1)], 0), 1)), 2))
    print("wrote", sorted(p.name for p in OUT.iterdir()))
