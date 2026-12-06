"""Figures of a spread run from its summary only (spread.analyze), as PNG and PDF.

    python -m spread.plot --summary experiments/spread-70m/summary --out experiments/spread-70m/figures --model pythia-70m

Colours as in experiments/llama-demos: match blue, control orange, grey for norepeat and for the null Qnull; Q (the
key-dependent response) is dark ink. Time axes are log with step 0 drawn at 0.5; the grey band marks steps 512-1000,
the interval with no released checkpoint inside it. Bands and bars are 95% delete-one-block jackknife intervals over
32 blocks of families. Unless a panel says otherwise the normalisation is 'N' (divide by N = E||e_C - e_B||^2, the
squared size of the swap at the embedding).

fig1_onset_<filler>   Q at the query as a heatmap over site and checkpoint, one column per source-query distance d
                      (1024 families), the logit index I underneath on the same time axis; right, Q and Qnull at the
                      query in the d = 32 primary cell (8192 families) at four sites (--sites; default resid_post_3 on), with
                      the step-0 value of Q dashed.
fig2_maps_<filler>    position x site maps of D_m, D_c and Q, d = 32 primary cell, log colour (white = 0; values at
                      or below 1e-12 of the panel's maximum, i.e. float64 rounding, are drawn as 0).
fig3_lag_<filler>     D at the query against d for match, control and norepeat, per site, at steps 512, 1000, 143000.
fig4_norm             the d = 32 line plots of fig1 under both normalisations, N and 2 V.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#8c8c8c", "#191919", "#666666"
LINE_SITES = ["resid_post_3", "resid_post_4", "resid_post_5", "ln_final"]     # --sites; the stage-A gate sites
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#e8e8e8",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.2, "pdf.fonttype": 42, "savefig.dpi": 250,
    "legend.frameon": False,
})


def site_label(s):
    if s == "resid_pre_0":
        return "embedding"
    if s == "ln_final":
        return "final LN"
    return "after L" + s.split("_")[-1]


def tx(steps):
    return np.where(steps == 0, 0.5, steps).astype(float)


def time_axis(ax, gap=True):
    ax.set_xscale("log")
    if gap:
        ax.axvspan(512, 1000, color="#e6e6e6", lw=0, zorder=0)
    ax.set_xticks([0.5, 10, 1000, 100000], ["0", "10", "1k", "100k"])
    ax.set_xlim(0.4, 2e5)


def edges(x):
    """Cell edges on a log axis for centres x (geometric midpoints)."""
    lx = np.log(x)
    m = (lx[1:] + lx[:-1]) / 2
    return np.exp(np.concatenate([[lx[0] - (m[0] - lx[0])], m, [lx[-1] + (lx[-1] - m[-1])]]))


def band(ax, x, y, color, label=None, ls="-"):
    ax.plot(x, y[:, 0], color=color, ls=ls, label=label)
    ax.fill_between(x, y[:, 1], y[:, 2], color=color, alpha=0.22, lw=0)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


class Summ:
    def __init__(self, path):
        z = np.load(Path(path) / "summary.npz")
        self.z = z
        self.steps, self.cells, self.sites = z["steps"], list(z["cells"]), list(z["sites"])
        self.d = dict(zip(self.cells, z["d"]))
        self.nfam = dict(zip(self.cells, z["nfam"]))
        self.x = tx(self.steps)

    def cell(self, filler, d, primary):
        """Index of 'prim/<cell>' (the d = 32 primary cell) or 'dist/<cell>' (the distance cell), None if absent."""
        c = f"{'prim' if primary else 'dist'}/{filler}_decoy-first_q128_d{d}"
        return self.cells.index(c) if c in self.cells else None


def q_lines(ax, S, k, ci, si):
    """Q at the query (ink, solid), Q at q - 1 and the mean of Q over the filler between s and q (ink, dashed and
    dotted: the part of Q every position after the source inherits from the key-by-value mixing at the source),
    Qnull at the query (grey), and Q at the query at step 0 (thin dashed)."""
    z = S.z[f"ser_{k}"]
    band(ax, S.x, z[ci, :, 0, si, 3], INK, "Q at q")
    if z.shape[2] > 2:
        band(ax, S.x, z[ci, :, 2, si, 3], INK, "Q at q-1", ls=(0, (4, 2)))
        ax.plot(S.x, z[ci, :, 3, si, 3, 0], color=INK, ls=":", lw=1, label="Q, filler mean (s, q)")
    band(ax, S.x, z[ci, :, 0, si, 4], GREY, "Qnull at q")
    ax.axhline(z[ci, 0, 0, si, 3, 0], color=INK, lw=0.5, ls=(0, (1, 3)), label="Q at q, step 0")


def fig1(S: Summ, filler, out, model):
    dists = sorted({S.d[c] for c in S.cells if c.startswith(f"dist/{filler}")})
    sites = S.sites[1:]                                           # Q is 0 at the embedding
    fig = plt.figure(figsize=(13.5, 4.4))
    gs = fig.add_gridspec(2, len(dists) + 4, width_ratios=[1] * len(dists) + [0.07, 0.9, 1.15, 1.15],
                          height_ratios=[1.5, 1], hspace=0.15, wspace=0.3)
    allQ = np.concatenate([S.z["ser_N"][S.cell(filler, d, False), :, 0, 1:, 3, 0].ravel() for d in dists])
    pos = allQ[allQ > 0]
    norm = LogNorm(vmin=np.percentile(pos, 1), vmax=pos.max())
    Imax = max(np.nanmax(S.z["I"][S.cell(filler, d, False), :, 2]) for d in dists)
    Imin = min(np.nanmin(S.z["I"][S.cell(filler, d, False), :, 1]) for d in dists)
    xe = edges(S.x)
    for k, d in enumerate(dists):
        ci = S.cell(filler, d, False)
        ax = fig.add_subplot(gs[0, k])
        Q = S.z["ser_N"][ci, :, 0, 1:, 3, 0].T                    # (site, step)
        im = ax.pcolormesh(xe, np.arange(len(sites) + 1), np.where(Q > 0, Q, np.nan), norm=norm, cmap="viridis",
                           shading="flat")
        ax.set_xscale("log")
        ax.set_xlim(xe[0], xe[-1])
        ax.axvline(512, color="w", lw=0.6, ls=":")
        ax.axvline(1000, color="w", lw=0.6, ls=":")
        ax.set_yticks(np.arange(len(sites)) + 0.5, [site_label(s) for s in sites] if k == 0 else [])
        ax.set_xticks([])
        ax.grid(False)
        ax.set_title(f"d = {d}")
        axI = fig.add_subplot(gs[1, k])
        band(axI, S.x, S.z["I"][ci], INK)
        axI.axhline(0, color=INK2, lw=0.5)
        time_axis(axI)
        axI.set_ylim(Imin - 0.5, Imax + 0.5)
        if k == 0:
            axI.set_ylabel("I (logits)")
        else:
            axI.set_yticklabels([])
        axI.set_xlabel("step" if k == len(dists) // 2 else None)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, len(dists)]))
    cb.set_label("Q at the query (÷ N)")
    ci = S.cell(filler, 32, True)
    for j, s in enumerate(LINE_SITES):
        ax = fig.add_subplot(gs[j // 2, len(dists) + 2 + j % 2])
        si = S.sites.index(s)
        q_lines(ax, S, "N", ci, si)
        time_axis(ax)
        ax.set_yscale("log")
        ax.set_title(f"{site_label(s)}, d = 32", fontsize=7)
        if j == 0:
            fig.legend(*ax.get_legend_handles_labels(), loc="lower right", ncol=5, fontsize=6,
                       bbox_to_anchor=(0.99, -0.04))
        if j < 2:
            ax.set_xticklabels([])
    fig.suptitle(f"{model}, {filler} filler: key-dependent response Q at the query (heatmaps and I: "
                 f"{S.nfam[S.cells[S.cell(filler, dists[0], False)]]} families per d; lines: d = 32 primary cell, "
                 f"{S.nfam[S.cells[ci]]} families)", y=0.99)
    save(fig, out, f"fig1_onset_{filler}")


def fig2(S: Summ, filler, out, model):
    mc = [str(c) for c in S.z["map_cells"]]
    name = f"prim/{filler}_decoy-first_q128_d32"
    if name not in mc:
        return
    k = mc.index(name)
    want = [0, 512, 1000, 4000, 143000]
    ms = list(S.z["map_steps"])
    cols = [st for st in want if st in ms and not np.isnan(S.z["map_N"][k, ms.index(st)]).all()]
    qty = [(0, "D_m (match)"), (1, "D_c (control)"), (3, "Q")]
    M = S.z["map_N"][k]                                           # (steps, 5, S, T)
    fig, axs = plt.subplots(3, len(cols), figsize=(2.4 * len(cols) + 0.8, 5.2), squeeze=False, sharex=True, sharey=True)
    T = M.shape[-1]
    q, s = T - 1, T - 1 - 32
    for r, (qi, lab) in enumerate(qty):
        vals = np.concatenate([M[ms.index(st), qi].ravel() for st in cols])
        pos = vals[vals > 0]
        norm = LogNorm(vmin=max(pos.min(), pos.max() * 1e-10), vmax=pos.max())
        for c, st in enumerate(cols):
            ax = axs[r, c]
            A = M[ms.index(st), qi]
            im = ax.pcolormesh(np.arange(T + 1) - 0.5, np.arange(len(S.sites) + 1), np.where(A > 1e-12 * np.nanmax(A), A, np.nan),
                               norm=norm, cmap="viridis", shading="flat")
            ax.grid(False)
            ax.set_xlim(s - 8, T - 0.5)
            for p in (s, q):
                ax.axvline(p, color="w", lw=0.4, ls=":")
            if r == 0:
                ax.set_title(f"step {st}")
            if c == 0:
                ax.set_yticks(np.arange(len(S.sites)) + 0.5, [site_label(x) for x in S.sites])
                ax.set_ylabel(lab)
            if r == 2:
                ax.set_xticks([s, q], ["s", "q"])
        fig.colorbar(im, ax=axs[r, :].tolist(), fraction=0.02, pad=0.01)
    fig.suptitle(f"{model}, {filler} filler, d = 32: spread of the source swap (÷ N; positions before s - 8 are all 0)",
                 y=0.995)
    save(fig, out, f"fig2_maps_{filler}")


def fig3(S: Summ, filler, out, model):
    dists = sorted({S.d[c] for c in S.cells if c.startswith(f"dist/{filler}")})
    want = [st for st in (512, 1000, 143000) if st in list(S.steps)]
    sites = S.sites[1:]
    fig, axs = plt.subplots(len(want), len(sites), figsize=(1.75 * len(sites), 1.6 * len(want) + 0.5), squeeze=False,
                            sharex=True)
    for r, st in enumerate(want):
        ti = list(S.steps).index(st)
        for c, s in enumerate(sites):
            ax = axs[r, c]
            si = S.sites.index(s)
            for g, (col, lab) in enumerate([(BLUE, "match"), (ORANGE, "control"), (GREY, "norepeat")]):
                y = np.array([S.z["ser_N"][S.cell(filler, d, False), ti, 0, si, g] for d in dists])
                ax.errorbar(dists, y[:, 0], yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], color=col, marker="o",
                            ms=2.5, lw=1, capsize=0, label=lab)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(dists, [str(d) for d in dists], fontsize=5.5)
            ax.minorticks_off()
            if r == 0:
                ax.set_title(site_label(s))
            if c == 0:
                ax.set_ylabel(f"step {st}\nD at the query (÷ N)")
            if r == len(want) - 1:
                ax.set_xlabel("d")
    axs[0, 0].legend(loc="lower left", fontsize=6)
    nf = S.nfam[S.cells[S.cell(filler, dists[0], False)]]
    fig.suptitle(f"{model}, {filler} filler: spread at the query against source distance ({nf} families per d)", y=1.0)
    fig.tight_layout()
    save(fig, out, f"fig3_lag_{filler}")


def fig4(S: Summ, out, model):
    rows = [(f, k) for f in ("random", "natural") for k in ("N", "V")]
    fig, axs = plt.subplots(len(rows), len(LINE_SITES), figsize=(9, 7), squeeze=False, sharex=True)
    for r, (f, k) in enumerate(rows):
        ci = S.cell(f, 32, True)
        if ci is None:
            continue
        for c, s in enumerate(LINE_SITES):
            ax = axs[r, c]
            si = S.sites.index(s)
            q_lines(ax, S, k, ci, si)
            time_axis(ax)
            ax.set_yscale("log")
            if r == 0:
                ax.set_title(site_label(s))
            if c == 0:
                ax.set_ylabel(f"{f}\nQ ÷ " + ("N" if k == "N" else "(V_m + V_c)"))
    fig.suptitle(f"{model}, d = 32 primary cells: Q at the query under both normalisations", y=0.995)
    fig.tight_layout()
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=6.5,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, out, "fig4_norm")


def fig5(S: Summ, out, model):
    """Jump layer of Q at the query (the layer whose output adds most to Q there) at every checkpoint, both primary
    cells, normalisations V (filled) and N (open); marker size = replicates agreeing (of 32)."""
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
    L = S.z["inc_V"].shape[2]
    for ax, f in zip(axs, ("random", "natural")):
        ci = S.cell(f, 32, True)
        if ci is None:
            continue
        for k, mfc in (("V", INK), ("N", "none")):
            ag = S.z[f"jump_agree_{k}"][ci].astype(float)
            ax.scatter(S.x, S.z[f"jump_{k}"][ci] + (0.12 if k == "N" else 0), s=2 + 14 * ag / 32,
                       facecolors=mfc, edgecolors=INK, lw=0.6, label=f"÷ {'(V_m + V_c)' if k == 'V' else 'N'}")
        time_axis(ax)
        ax.set_yticks(range(L))
        ax.set_title(f"{f} filler, d = 32, F = {S.nfam[S.cells[ci]]}")
        ax.set_xlabel("step")
    axs[0].set_ylabel("jump layer of Q at the query")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"{model}: layer whose output adds most to Q at the query (marker size = replicates agreeing, of 32)",
                 y=1.02)
    save(fig, out, "fig5_jump")


def llama(path, out, model):
    """Stage B figures from spread.llama's summary: position x layer maps of D_m, D_c, Q (fig_llama_maps) and Q, Qnull
    at the query against layer under both normalisations (fig_llama_query)."""
    z = np.load(Path(path) / "summary.npz")
    cells, sites = [str(c) for c in z["cells"]], [str(x) for x in z["sites"]]
    nf = dict(zip(cells, z["nfam"]))
    fig, axs = plt.subplots(3, len(cells), figsize=(5.2 * len(cells), 7.5), squeeze=False, sharey=True)
    for c, cell in enumerate(cells):
        M = z[f"{cell}/ser_N"][..., 0]                                # (5, S, T)
        T = M.shape[-1]
        q, s = T - 1, T - 1 - 32
        for r, (qi, lab) in enumerate([(0, "D_m (match)"), (1, "D_c (control)"), (3, "Q")]):
            A = M[qi]
            pos = A[A > 0]
            ax = axs[r, c]
            im = ax.pcolormesh(np.arange(T + 1) - 0.5, np.arange(len(sites) + 1), np.where(A > 1e-12 * np.nanmax(A), A, np.nan),
                               norm=LogNorm(vmin=max(pos.min(), pos.max() * 1e-10), vmax=pos.max()), cmap="viridis")
            ax.grid(False)
            ax.set_xlim(s - 8, T - 0.5)
            ax.set_xticks([s, q], ["s", "q"])
            ax.set_yticks([0.5, 8.5, 16.5, 24.5, 32.5], ["emb", "8", "16", "24", "final norm"])
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01)
            if r == 0:
                ax.set_title(f"{cell.split('/')[1].split('_')[0]} filler, F = {nf[cell]}")
            if c == 0:
                ax.set_ylabel(f"{lab}\nhidden state (after layer)")
    fig.suptitle(f"{model}, d = 32: spread of the source swap (÷ N; white = exactly 0)", y=0.995)
    fig.tight_layout()
    save(fig, out, "fig_llama_maps")
    fig, axs = plt.subplots(2, len(cells), figsize=(5 * len(cells), 5.5), squeeze=False, sharex=True)
    L = np.arange(len(sites))
    for c, cell in enumerate(cells):
        for r, k in enumerate(("N", "V")):
            ax = axs[r, c]
            X = z[f"{cell}/ser_{k}"][:, :, -1]                         # (5, S, 3) at the query
            Xp = z[f"{cell}/ser_{k}"][3, :, -2]                         # (S, 3) Q at q - 1 (inherited leakage)
            for x, col, ls, lab in [(X[3], INK, "-", "Q at q"), (Xp, INK, (0, (4, 2)), "Q at q-1"),
                                    (X[4], GREY, "-", "Qnull at q")]:
                ax.plot(L[1:], x[1:, 0], color=col, ls=ls, label=lab, marker="o", ms=2)
                ax.fill_between(L[1:], x[1:, 1], x[1:, 2], color=col, alpha=0.22, lw=0)
            ax.set_yscale("log")
            if r == 0:
                ax.set_title(f"{cell.split('/')[1].split('_')[0]} filler, F = {nf[cell]}")
            if c == 0:
                ax.set_ylabel("at the query, ÷ " + ("N" if k == "N" else "(V_m + V_c)"))
            if r == 1:
                ax.set_xlabel("hidden state (0 = embedding, 32 = final norm)")
    axs[0, 0].legend()
    fig.suptitle(f"{model}, d = 32: key-dependent response Q and the null Qnull at the query", y=0.995)
    fig.tight_layout()
    save(fig, out, "fig_llama_query")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="pythia-70m")
    ap.add_argument("--sites", default=",".join(LINE_SITES), help="four sites for the line panels of fig1 and fig4")
    ap.add_argument("--llama", action="store_true", help="the summary is spread.llama's")
    a = ap.parse_args()
    LINE_SITES[:] = a.sites.split(",")
    if a.llama:
        return llama(a.summary, Path(a.out), a.model)
    S, out = Summ(a.summary), Path(a.out)
    for f in ("random", "natural"):
        if S.cell(f, 32, True) is None:
            continue
        fig1(S, f, out, a.model)
        fig2(S, f, out, a.model)
        fig3(S, f, out, a.model)
    fig4(S, out, a.model)
    if "jump_V" in S.z.files:
        fig5(S, out, a.model)


if __name__ == "__main__":
    main()
