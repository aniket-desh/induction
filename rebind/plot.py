"""Figures, summary.json and tables.md for rebind-logits, from <run>/readouts.npz (written by rebind.run).

    python -m rebind.plot --run experiments/rebind-logits/pythia-70m [--out DIR]

Each readout row is one key occurrence; the logits there predict its value. For the row's key, old = the value bound in
phase 1, new = the value bound in phase 2; a, e = earlier old- and new-binding examples of the key, k = a + e.
    LD          = logit_new - logit_old        (counting with a symmetric prior: log((e+1)/(a+1)), zero at e = a)
    log p(x)    = logit_x - lse
    top-1 frac  = share of rows whose argmax is the old value, the new value, or another token
A cell is (n1, phase, a, e); the final key counts as phase 2 (it has a = n1, e = n2). Rows inside a prompt are correlated,
so every quantity is first averaged over that prompt's rows in the cell (its A and D rows), then mean ± SE across prompts,
SE = std(ddof=1) / sqrt(number of prompts with a row in the cell). Cells with fewer than 2 prompts are kept in
summary.json with se = null, listed under `excluded`, and left out of the figures and the crossover.
Crossover e*(n1): the e, linearly interpolated, at which mean phase-2 LD first goes from <= 0 to > 0; 0 if LD > 0 at the
first measured e; null if it never crosses in the measured range.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

PAL = ["#b0892a", "#1baf7a", "#2a78d6", "#8a5bd6", "#eb6834", "#0b0b0b"]
OLD, NEW, OTHER = "#eb6834", "#2a78d6", "#8a8a8a"
QS = ("ld", "logp_old", "logp_new", "top1_old", "top1_new", "top1_other")
TABLE_E = (0, 1, 2, 4, 8, 16)


def cell_stats(prompt, vals, m):
    """Per-prompt means of each quantity over rows m, then mean and SE across prompts."""
    p, inv = np.unique(prompt[m], return_inverse=True)
    cnt, n = np.bincount(inv), len(p)
    out = {"n_prompts": int(n)}
    for q in QS:
        pm = np.bincount(inv, vals[q][m]) / cnt
        out[q] = {"mean": float(pm.mean()), "se": float(pm.std(ddof=1) / np.sqrt(n)) if n > 1 else None}
    return out


def crossover(es, ld):
    if ld[0] > 0:
        return 0.0
    for i in range(1, len(es)):
        if ld[i - 1] <= 0 < ld[i]:
            return float(es[i - 1] + (es[i] - es[i - 1]) * (-ld[i - 1]) / (ld[i] - ld[i - 1]))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or args.run
    Z = np.load(f"{args.run}/readouts.npz")
    model = json.loads(Path(f"{args.run}/config.json").read_text()).get("model", "?")
    prompt, n1, a, e = Z["prompt"], Z["n1"].astype(int), Z["a"].astype(int), Z["e"].astype(int)
    phase = np.where(Z["final"], 2, Z["phase"]).astype(int)
    lo, ln, lse, top1 = (Z[k].astype(np.float64) for k in ("logit_old", "logit_new", "lse", "top1"))
    vals = {"ld": ln - lo, "logp_old": lo - lse, "logp_new": ln - lse,
            "top1_old": (top1 == 0) * 1.0, "top1_new": (top1 == 1) * 1.0, "top1_other": (top1 == 2) * 1.0}

    keys = np.unique(np.stack([n1, phase, a, e], 1), axis=0)
    cells = {tuple(int(x) for x in c): cell_stats(prompt, vals, (n1 == c[0]) & (phase == c[1]) & (a == c[2]) & (e == c[3])) for c in keys}
    excluded = [dict(zip(("n1", "phase", "a", "e"), c), n_prompts=s["n_prompts"]) for c, s in cells.items() if s["n_prompts"] < 2]
    ok = {c: s for c, s in cells.items() if s["n_prompts"] >= 2}
    N1 = sorted(set(n1.tolist()))
    col = {n: PAL[i] if len(N1) <= len(PAL) else plt.cm.viridis(i / (len(N1) - 1)) for i, n in enumerate(N1)}

    def series(n, q, phases=(1, 2)):   # cells of one n1, ordered by k = a + e
        cs = sorted((c for c in ok if c[0] == n and c[1] in phases), key=lambda c: c[2] + c[3])
        return (np.array([c[2] + c[3] for c in cs]), np.array([c[3] for c in cs]),
                np.array([ok[c][q]["mean"] for c in cs]), np.array([ok[c][q]["se"] for c in cs]))

    # trajectory: log p and top-1 against k, one column per n1
    fig, ax = plt.subplots(2, len(N1), figsize=(3.3 * len(N1), 6.4), sharey="row", squeeze=False)
    for j, n in enumerate(N1):
        for q, c, lab in (("logp_old", OLD, "old value"), ("logp_new", NEW, "new value")):
            k, _, m, s = series(n, q)
            ax[0, j].plot(k, m, "o-", ms=2.5, color=c, label=lab)
            ax[0, j].fill_between(k, m - s, m + s, color=c, alpha=0.25, lw=0)
        for q, c in (("top1_old", OLD), ("top1_new", NEW), ("top1_other", OTHER)):
            k, _, m, _ = series(n, q)
            ax[1, j].plot(k, m, "o-", ms=2.5, color=c, label="another token" if q == "top1_other" else None)
        for x in ax[:, j]:
            x.axvline(n - 0.5, color="#52514e", ls="--", lw=0.9)
            x.xaxis.set_major_locator(MaxNLocator(integer=True))
            x.grid(True, color="#e4e3df", lw=0.6)
        ax[0, j].set_title(f"n1 = {n}", fontsize=10)
        ax[1, j].set(xlabel="earlier examples of this key", ylim=(-0.03, 1.03))
    ax[0, 0].set_ylabel("log-probability")
    ax[1, 0].set_ylabel("fraction of top-1")
    h, l = ax[0, 0].get_legend_handles_labels()
    h2, l2 = ax[1, 0].get_legend_handles_labels()
    fig.legend(h + h2, l + l2, loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"{model}: old and new value at each key, switch at the dashed line (mean ± 1 SE over prompts)",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(f"{out}/fig_trajectory.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # switch: phase-2 LD against e, and the crossover against n1
    fig, (l, r) = plt.subplots(1, 2, figsize=(12, 4.6))
    xstar = {}
    for n in N1:
        _, es, m, s = series(n, "ld", phases=(2,))
        if len(es) == 0:
            xstar[n] = None
            continue
        l.plot(es, m, "o-", ms=3, color=col[n], label=f"n1 = {n}")
        l.fill_between(es, m - s, m + s, color=col[n], alpha=0.2, lw=0)
        if n in es:
            l.plot(n, m[list(es).index(n)], "D", ms=8, mfc="white", mec=col[n], mew=1.8, zorder=5)
        xstar[n] = crossover(es, m)
    l.axhline(0, color="#52514e", lw=0.8)
    l.xaxis.set_major_locator(MaxNLocator(integer=True))
    l.set(xlabel="earlier new-binding examples of this key, e", ylabel="logit(new) − logit(old)",
          title="Logit difference after the switch (◇: e = n1, where counting crosses 0)")
    l.legend(frameon=False, fontsize=8)
    pts = [(n, v) for n, v in xstar.items() if v is not None]
    clipped = any(v < 0.5 for _, v in pts)
    r.plot([n for n, _ in pts], [max(v, 0.5) for _, v in pts], "o-", color="#0b0b0b", label="measured")
    r.plot(N1, N1, "--", color="#52514e", lw=1, label="counting, e* = n1")
    r.plot(N1, [1] * len(N1), ":", color="#52514e", lw=1.2, label="latest binding wins, e* = 1")
    r.set_xscale("log", base=2); r.set_yscale("log", base=2)
    r.set(xticks=N1, xlabel="old-binding examples, n1",
          ylabel="crossover e*" + (" (values below 0.5 drawn at 0.5)" if clipped else ""), title="Crossover against n1")
    for ax_ in (r.xaxis, r.yaxis):
        ax_.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax_.set_minor_formatter(NullFormatter())
    r.legend(frameon=False, fontsize=8)
    for x in (l, r):
        x.spines[["top", "right"]].set_visible(False)
        x.grid(True, color="#e4e3df", lw=0.6)
        x.title.set_fontsize(10)
    fig.suptitle(f"{model}: when does the new binding win? (mean ± 1 SE over prompts)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{out}/fig_switch.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    notes = {n: "LD never crosses 0 in the measured range" for n, v in xstar.items() if v is None}
    S = {"model": model, "n1": N1, "n2": sorted(set(Z["n2"].astype(int).tolist())),
         "prompts_per_n1": {n: int(len(np.unique(prompt[n1 == n]))) for n in N1},
         "cells": [dict(zip(("n1", "phase", "a", "e"), c), **s) for c, s in cells.items()],
         "crossover": xstar, "crossover_notes": notes, "excluded": excluded}
    Path(f"{out}/summary.json").write_text(json.dumps(S, indent=1))

    def table(q, title):
        es = [x for x in TABLE_E if any(c[1] == 2 and c[3] == x for c in ok)]
        rows = [f"**{title}** (phase 2, mean ± SE over prompts)", "", "| n1 | " + " | ".join(f"e = {x}" for x in es) + " |",
                "|---" * (len(es) + 1) + "|"]
        for n in N1:
            v = [ok.get((n, 2, n, x)) for x in es]
            rows.append(f"| {n} | " + " | ".join(f"{s[q]['mean']:.2f} ± {s[q]['se']:.2f}" if s else "–" for s in v) + " |")
        return "\n".join(rows) + "\n"
    xs = " | ".join("null" if v is None else f"{v:.2f}" for v in xstar.values())
    md = [f"# rebind-logits, {model}\n", table("ld", "logit(new) − logit(old)"), table("logp_new", "log p(new)"),
          table("logp_old", "log p(old)"), "**Crossover e\\***\n", "| n1 | " + " | ".join(map(str, N1)) + " |",
          "|---" * (len(N1) + 1) + "|", f"| e* | {xs} |"]
    Path(f"{out}/tables.md").write_text("\n".join(md) + "\n")
    print("wrote", out, "| crossover", xstar, "| excluded", len(excluded))


if __name__ == "__main__":
    main()
