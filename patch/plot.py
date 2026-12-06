"""Figures for P5 and P6 from the summary files (numpy + matplotlib only; runs on the coordinator).

    python -m patch.plot --p5 SUMMARY_DIR --p6 SUMMARY_DIR --out ../figures [--cell random_decoy-first_q128_d32]

fig_patching_pythia70m: (a) residual patch, position x layer, match and control, before / during / after the rise;
(b) per-head effects (match - control) at the query and, for the source-position patch from the other key
condition, the transfer K; (c) pathway-specific patches over the P5 checkpoints.
fig_lag_vs_source_pythia70m: per distance band, over all checkpoints: behaviour I, the fixed-lag average, the
source-aligned dot product, the paired-difference alignment, the decoder, and the causal source->query patch.
All intervals are 95% (P5: paired bootstrap over eval families; P6: delete-one-block jackknife).
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"match": "#2a78d6", "control": "#eb6834", "norepeat": "#1baf7a", "m-c": "#0b0b0b"}
POS = ["pre", "dk", "dv", "sk", "s", "mid", "q"]
POS_LABEL = ["pre-decoy\nfiller", "decoy\nkey", "decoy\nvalue", "source\nkey", "source", "mid\nfiller", "query"]
BAND_LABEL = {"band_le8": "d ≤ 8", "band_16_32": "16 ≤ d ≤ 32", "band_ge64": "d ≥ 64"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8, "legend.frameon": False})


def band(ax, x, y, c, label=None, ls="-"):
    ax.plot(x, y[:, 0], color=c, lw=1.5, label=label, ls=ls)
    ax.fill_between(x, y[:, 1], y[:, 2], color=c, alpha=0.2, lw=0)


def heat(ax, M, vmax, xt=None, yt=None, title=""):
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", origin="lower")
    if xt is not None:
        ax.set_xticks(range(len(xt)), xt, fontsize=6)
    if yt is not None:
        ax.set_yticks(range(len(yt)), yt, fontsize=6)
    ax.set_title(title)
    return im


def fig_patching(p5dir, cell, out, sf_cell=None):
    z = np.load(f"{p5dir}/p5_summary.npz")
    sel = json.load(open(f"{p5dir}/p5_selection.json"))[cell]
    steps = list(z["steps"])
    ev = lambda g, c=cell: z[f"{c}/eval/{g}"]
    lstar = sel["lstar"]
    phases = [s for s in (512, 1000, steps[-1]) if s in steps]
    rows = [cell] + ([sf_cell] if sf_cell and f"{sf_cell}/eval/R" in z.files else [])
    fig = plt.figure(figsize=(11, 3.0 * (len(rows) + 3)))
    sub = fig.subfigures(len(rows) + 3, 1, hspace=0.05)
    # (a) residual patch, position x layer
    for ri, c in enumerate(rows):
        R = ev("R", c)
        L = R.shape[3] - 1
        vmax = np.nanmax(np.abs(R[:, :2, :, :, 0]))
        axs = sub[ri].subplots(1, 2 * len(phases))
        for j, s in enumerate(phases):
            for k, cond in enumerate(["match", "control"]):
                ax = axs[2 * j + k]
                im = heat(ax, R[steps.index(s), k, :, :, 0].T, vmax, xt=POS, yt=[str(l) for l in range(L + 1)],
                          title=f"{cond}, step {s}")
                if j + k == 0:
                    ax.set_ylabel("layer l (resid_pre.l)")
        sub[ri].colorbar(im, ax=axs, fraction=0.02, label="toward donor (logits)")
        sub[ri].suptitle(f"({'ab'[ri]}) residual patch at each position, {c}", x=0.02, ha="left", y=1.04)
    # (b) per-head maps at 1000 and the last step
    maps = [("HQ", 3, "head output at query, m − c"), ("HV", 3, "source→query value, m − c"),
            ("HK", 3, "source→query knockout ΔΔ, m − c"), ("KZS", 2, "head output at source, K")]
    for i, s in enumerate([s for s in (1000, steps[-1]) if s in steps]):
        sf = sub[len(rows) + i]
        axs = sf.subplots(1, 4)
        for j, (g, comp, ttl) in enumerate(maps):
            M = ev(g)[steps.index(s), comp, :, :, 0]
            M = M[:, :-1] if M.shape[1] > 8 else M
            v = max(np.nanmax(np.abs(M)), 1e-6)
            im = heat(axs[j], M, v, xt=[str(h) for h in range(M.shape[1])], yt=[str(l) for l in range(M.shape[0])],
                      title=ttl)
            axs[j].set_xlabel("head")
            if j == 0:
                axs[j].set_ylabel("layer")
            sf.colorbar(im, ax=axs[j], fraction=0.05, pad=0.08)
        sf.suptitle(f"({'abcd'[len(rows) + i]}) per-head effects at step {s} (logits), {cell}", x=0.02, ha="left", y=1.04)
    # (c) pathway-specific patches over checkpoints
    sf = sub[-1]
    axs = sf.subplots(1, 3)
    x = np.arange(len(steps))
    for ax, title in zip(axs, [f"all heads of layer {lstar}", "candidate heads, m − c", "transfer K of the key (match↔control)"]):
        ax.set_xticks(x, [str(s) for s in steps], rotation=90, fontsize=6)
        ax.axhline(0, color="#999", lw=0.5)
        ax.set_title(title)
        ax.set_xlabel("checkpoint step")
    axs[0].set_ylabel("logits")
    band(axs[0], x, ev("beh")[:, 0], COL["match"], "Δmatch")
    band(axs[0], x, ev("beh")[:, 1], COL["control"], "Δcontrol")
    band(axs[0], x, ev("HV")[:, 0, lstar, -1], COL["match"], "value patch, match", ls="--")
    band(axs[0], x, ev("HV")[:, 1, lstar, -1], COL["control"], "value patch, control", ls="--")
    hq = sel["heads_q"]                                    # all candidate heads (5 at most for pythia-70m)
    for i, (l, h) in enumerate(hq):
        c = plt.cm.tab10(i)
        band(axs[1], x, ev("HV")[:, 3, l, h], c, f"L{l}H{h} value patch")
        band(axs[1], x, ev("HK")[:, 3, l, h], c, f"L{l}H{h} knockout ΔΔ", ls=":")
    band(axs[2], x, ev("beh")[:, 3], "#52514e", "I")
    for l in range(1, lstar + 1):
        band(axs[2], x, ev("KEY")[:, 2, l], plt.cm.cividis(l / (lstar + 1)), f"source residual, l={l}", ls="--")
    for i, (l, h) in enumerate(sel["heads_prev"][:3]):
        band(axs[2], x, ev("KZS")[:, 2, l, h], plt.cm.Greens(0.5 + 0.2 * i), f"head L{l}H{h} at source")
    for ax in axs:                                    # legends below the axes, clear of the curves
        ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2)
    sf.suptitle(f"({'abcdef'[len(rows) + 2]}) pathway-specific patches over the released checkpoints, {cell}",
                x=0.02, ha="left", y=1.04)
    fig.suptitle("Activation patching in pythia-70m (eval families; 95% paired-bootstrap intervals)", y=1.03)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}/fig_patching_pythia70m.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_lag(p6dir, filler, lstar, out, suffix=""):
    z = np.load(f"{p6dir}/p6_series_{filler}.npz")
    z0 = np.load(f"{p6dir}/p6_series_since0_{filler}.npz")
    steps = z["steps"].astype(float)
    sites = list(z["sites"])
    lq = sites.index(f"resid_post_{lstar}")
    x = np.where(steps == 0, 0.5, steps)
    rows = [("beh", None, z, "behaviour Δ (logits)"),
            ("cpool", lq, z0, "fixed-lag average c(τ = d),\nall distance cells pooled\n(change since step 0)"),
            ("c_src", lq, z0, "source-aligned c(d)\n(change since step 0)"),
            ("a_src", lq, z0, "paired-difference alignment\nat the source (change since step 0)"),
            ("dec_WU", lq, z, "decoder two-way accuracy\n(unseen tokens)"),
            ("edge", lstar, z, f"source→query value patch,\nlayer {lstar} (logits)")]
    bands = list(BAND_LABEL)
    fig, axs = plt.subplots(len(rows), len(bands), figsize=(10, 12.5), sharex=True)
    for j, b in enumerate(bands):
        for i, (m, idx, src, lab) in enumerate(rows):
            ax = axs[i, j]
            A = src[f"{b}/{m}"]
            for k, cond in enumerate(["match", "control", "norepeat"]):
                y = A[:, k] if idx is None else A[:, k, idx]
                band(ax, x, y, COL[cond], cond)
            if m == "cpool":                              # dilution null: aligned (match - control) / 7, plus control
                al = z0[f"{b}/c_src"][:, 3, lq, 0] / 7 + A[:, 1, idx, 0]
                ax.plot(x, al, color=COL["match"], lw=1, ls=":", label="control + aligned (m − c) / 7")
                if j == 0:
                    ax.legend(fontsize=5.5, loc="upper left")
            ax.axhline(0.5 if m.startswith("dec") else 0, color="#999", lw=0.5)
            ax.set_xscale("log")
            if i == 0:
                ax.set_title(BAND_LABEL[b])
            if j == 0:
                ax.set_ylabel(lab, fontsize=7)
            if i == len(rows) - 1:
                ax.set_xlabel("checkpoint step (step 0 drawn at 0.5)")
    axs[0, 0].legend(fontsize=6)
    fig.suptitle(f"Lag-aligned against source-aligned measurements over training, pythia-70m, {filler} filler, "
                 f"query site {sites[lq]}\n(1024 families per distance cell; 95% block-jackknife intervals)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}/fig_lag_vs_source_pythia70m{suffix}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


ORDER_SERIES = [("I", "I (behaviour)"), ("attPT", "previous-token attention, top head"),
                ("c_src m-c prim @resid_post_2", "key at the source: c(d) m − c, resid_post_2 (since 0)"),
                ("K@3", "key transfer K at resid_pre.3"), ("prev", "top previous-token head (K)"),
                ("VP_all@3", "layer-3 value patch, all heads"), ("cop", "top copying head (value patch)"),
                ("decoder - 0.5", "decoder accuracy − 0.5"), ("a_src m-c prim", "paired-difference alignment (since 0)"),
                ("relPR m-n ln_final", "relative PR, m − n, ln_final")]


def fig_dense_order(curves_dir, order_json, out, x0=384, x1=1536):
    """Normalised curves (sign set by the extreme, divided by the full-sample peak) on the dense axis, with the
    interpolated half-rise (circle, +- jackknife SE) and onset (triangle) crossings; main random cell large, the
    natural cell and the other runs as small multiples."""
    from .dense_order import WINDOW, get, measures
    o = json.load(open(order_json))
    runs = [r for r in ("main", "seed1", "seed2", "perm") if r in o["runs"]]
    cR, cN = "random_decoy-first_q128_d32", "natural_decoy-first_q128_d32"
    panels = [("main", cR, True)] + [("main", cN, False)] + [(r, cR, False) for r in runs if r != "main"]
    fig = plt.figure(figsize=(11, 10))
    gs = fig.add_gridspec(2, len(panels) - 1, height_ratios=[1.6, 1], hspace=0.62)
    axes = [fig.add_subplot(gs[0, :])] + [fig.add_subplot(gs[1, i]) for i in range(len(panels) - 1)]
    for ax, (r, c, big) in zip(axes, panels):
        z = np.load(f"{curves_dir}/curves_{r}.npz")
        res = o["runs"][r][c]
        hd = res["heads"]
        ms = measures(z, c, hd)
        tp, tc = hd["top_prev"] or [-1, -1], hd["top_copying"] or [-1, -1]     # [-1, -1]: no candidate heads
        alias = {"prev": f"KZS L{tp[0]}H{tp[1]}", "cop": f"VP L{tc[0]}H{tc[1]}", "attPT": f"attPT L{tp[0]}H{tp[1]}"}
        for i, (k, lab) in enumerate(ORDER_SERIES):
            name = alias.get(k, k)
            if name not in ms:
                continue
            try:
                st, R = get(z, ms[name], WINDOW[r])
            except (ValueError, KeyError):
                continue
            m = res["measures"].get(name, {})
            if "sign" not in m:
                continue
            y = m["sign"] * (R[:, 0] - R[0, 0])                 # baseline-subtracted, as for the crossings
            pk = y[int(np.argmax(y))]
            keep = (st >= x0 - 64) & (st <= x1)
            col = plt.cm.tab10(i % 10) if i < 10 else "#000000"
            if k in ("prev", "cop", "attPT"):
                hh = tc if k == "cop" else tp
                lab = f"{lab}: L{hh[0]}H{hh[1]}"
            noisy = k in ("a_src m-c prim", "relPR m-n ln_final")     # step-to-step noise near the size of the rise
            ax.plot(st[keep], y[keep] / pk, color=col, lw=(1.0 if noisy else 1.6) if big else (0.7 if noisy else 1.0),
                    ls="--" if noisy else "-", alpha=0.7 if noisy else 1.0, label=lab if big else None)
            for lev, yy, mk in (("half", 0.5, "o"), ("onset", 0.1, "v")):
                t, se = m[f"t_{lev}"], m[f"se_{lev}"]
                if t is not None:
                    ax.errorbar([t], [yy], xerr=[[se or 0], [se or 0]], fmt=mk, color=col, ms=4 if big else 3,
                                capsize=2, lw=1)
        ax.axhline(0, color="#999", lw=0.5)
        for yy in (0.1, 0.5):
            ax.axhline(yy, color="#ccc", lw=0.5, ls=":")
        ax.set_xlim(x0, x1)
        ax.set_ylim(-0.3, 1.25)
        ax.set_title(f"replica {r}, {c.split('_')[0]} filler")
        ax.set_xlabel("training step")
        if big:
            ax.set_ylabel("fraction of own peak")
            ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
    fig.suptitle("Order of the copying-circuit measurements on the dense replicas (each curve minus its first value, over "
                 "its own peak;\ncircles: half-rise crossing ± jackknife SE; triangles: onset; crossings on each curve's own grid)",
                 y=0.97)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}/fig_dense_order.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p5", default=None)
    ap.add_argument("--p6", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", default="random_decoy-first_q128_d32")
    ap.add_argument("--lstar", type=int, default=None, help="default: from p5_selection.json")
    ap.add_argument("--dense_curves", default=None, help="folder with curves_<run>.npz (patch-dense)")
    ap.add_argument("--dense_order", default=None, help="dense_order.json")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lstar = a.lstar
    if a.p5:
        fig_patching(a.p5, a.cell, a.out, sf_cell=a.cell.replace("decoy-first", "source-first"))
        if lstar is None:
            lstar = json.load(open(f"{a.p5}/p5_selection.json"))[a.cell]["lstar"]
    if a.dense_curves:
        fig_dense_order(a.dense_curves, a.dense_order, a.out)
    if a.p6:
        fig_lag(a.p6, "random", lstar, a.out)
        fig_lag(a.p6, "natural", lstar, a.out, suffix="_natural")


if __name__ == "__main__":
    main()
