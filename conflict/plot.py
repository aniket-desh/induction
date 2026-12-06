"""summary.json, tables.md, fig_conflict.png and fig_influence.png from <run>/readouts.npz (conflict.run).

    python -m conflict.plot --run DIR [--out DIR]

A cell is (n_B, n_E, last). Rows are (prompt, variant); per prompt, with z the logits at the query:
    LD(x)      = z_B - z_E in variant x       (positive: the frequency-favoured value B is preferred)
    LD(orig) - LD(none)                       (the part of the preference that needs the A -> value bindings)
    log p(v)   = z_v - lse,  top-1 in {B, E, other}, all from orig
    infl_j     = s_j [LD(orig) - LD(drop_j)], s_j = +1 if demonstration j has value B, -1 if E
               = [z_{v_j} - z_{v-bar}](orig) - [z_{v_j} - z_{v-bar}](drop_j)   (positive: j pushed toward its value)
    rank r     = M - j + 1 among A's M = n_B + n_E demonstrations (1 = last)
Every prompt gives one number per quantity, so prompts are the independent unit: mean ± SE across the prompts of a
cell, SE = std(ddof=1) / sqrt(n). Influence by rank and value averages over the prompts whose rank-r demonstration
has that value (n varies: the arrangement is random); points with n < 2 are dropped from the figure.
References: counting LD = log((n_B + 1) / (n_E + 1)), order ignored; latest wins: sign(LD) set by `last`.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CB, CE, GREY = "#2a78d6", "#eb6834", "#52514e"
PAL = ["#b0892a", "#1baf7a", "#2a78d6", "#8a5bd6"]
LS = {0: "-", 1: "--"}                       # last = B, last = E
QS = ("ld_orig", "ld_none", "ld_diff", "logp_B", "logp_E", "top1_B", "top1_E", "top1_other",
      "infl_sum_B", "infl_sum_E", "infl_last", "infl_others")


def ms(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    n = len(x)
    return {"mean": float(x.mean()) if n else None, "se": float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else None, "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or args.run
    Z = np.load(f"{args.run}/readouts.npz")
    model = json.loads(Path(f"{args.run}/config.json").read_text()).get("model", "?")
    cell, arr = Z["prompt_cell"].astype(int), Z["prompt_arr"].astype(int)
    N = len(cell)
    col = np.where(Z["kind"] == 2, 1 + Z["j"], Z["kind"]).astype(int)         # 0 orig, 1 none, 1 + j drop_j
    LD = np.full((N, 10), np.nan)
    LD[Z["prompt"], col] = Z["z_B"].astype(np.float64) - Z["z_E"]
    o = (Z["kind"] == 0)
    po = Z["prompt"][o]
    lse, zB, zE, top1 = (np.empty(N) for _ in range(4))
    lse[po], zB[po], zE[po], top1[po] = Z["lse"][o], Z["z_B"][o], Z["z_E"][o], Z["top1"][o]
    M = (arr >= 0).sum(1)
    s = np.where(arr == 0, 1.0, np.where(arr == 1, -1.0, np.nan))              # (N, 8), nan past M
    infl = s * (LD[:, :1] - LD[:, 2:])                                         # (N, 8): infl_j, j = 1..8
    rank = np.where(arr >= 0, M[:, None] - np.arange(8), 0)                    # 1 = last
    with np.errstate(invalid="ignore"):
        others = np.where(rank >= 2, infl, np.nan)
        V = {"ld_orig": LD[:, 0], "ld_none": LD[:, 1], "ld_diff": LD[:, 0] - LD[:, 1],
             "logp_B": zB - lse, "logp_E": zE - lse,
             "top1_B": (top1 == 0) * 1.0, "top1_E": (top1 == 1) * 1.0, "top1_other": (top1 == 2) * 1.0,
             "infl_sum_B": np.nansum(np.where(arr == 0, infl, np.nan), 1),
             "infl_sum_E": np.where(cell[:, 1] > 0, np.nansum(np.where(arr == 1, infl, np.nan), 1), np.nan),
             "infl_last": infl[np.arange(N), M - 1],
             "infl_others": np.array([np.nanmean(r) if (~np.isnan(r)).any() else np.nan for r in others])}

    C = {}
    for c in sorted(set(map(tuple, cell.tolist()))):
        m = (cell == c).all(1)
        S = {q: ms(V[q][m]) for q in QS}
        S["counting"] = float(np.log((c[0] + 1) / (c[1] + 1)))
        S["by_rank"] = [dict(rank=r, value=vn, **ms(infl[m][(rank[m] == r) & (arr[m] == v)]))
                        for r in range(1, c[0] + c[1] + 1) for v, vn in ((0, "B"), (1, "E"))]
        C[c] = S
    Path(f"{out}/summary.json").write_text(json.dumps(
        {"model": model, "n_prompts": N, "last_code": {"0": "B", "1": "E"},
         "cells": [dict(n_B=c[0], n_E=c[1], last="BE"[c[2]], **S) for c, S in C.items()]}, indent=1))

    # fig_conflict: one panel per n_E, x = n_B - n_E
    nEs = sorted({c[1] for c in C})
    fig, ax = plt.subplots(2, len(nEs), figsize=(2.9 * len(nEs), 6.2), sharey="row", squeeze=False)
    for k, e in enumerate(nEs):
        for lv in (0, 1):
            cs = [c for c in C if c[1] == e and c[2] == lv]
            if not cs:
                continue
            x = np.array([c[0] - e for c in cs])
            for row, q in ((0, "ld_diff"), (1, "ld_none")):
                mu, se = (np.array([C[c][q][f] or 0.0 for c in cs]) for f in ("mean", "se"))
                ax[row, k].errorbar(x, mu, se, color=CB if lv == 0 else CE, ls=LS[lv], marker="o", ms=4,
                                    capsize=2, label=f"last = {'BE'[lv]}")
        cs = sorted(c for c in C if c[1] == e and c[2] == 0)
        ax[0, k].plot([c[0] - e for c in cs], [C[c]["counting"] for c in cs], ":", color=GREY, marker="x",
                      label="counting, log((n_B+1)/(n_E+1))")
        ax[0, k].set_title(f"n_E = {e}", fontsize=10)
        ax[1, k].set_xlabel("n_B − n_E")
        for a in ax[:, k]:
            a.axhline(0, color=GREY, lw=0.8)
            a.set_xticks(range(0, 5 - e))
            a.set_xlim(-0.4, max(4 - e, 0) + 0.4)
            a.grid(True, color="#e4e3df", lw=0.6)
            a.spines[["top", "right"]].set_visible(False)
    ax[0, 0].set_ylabel("LD(orig) − LD(none)")
    ax[1, 0].set_ylabel("LD(none), keys A removed")
    h, l = ax[0, 1 if len(nEs) > 1 else 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="none"))
    l.append("latest wins: LD > 0 iff last = B")
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"{model}: LD = z_B − z_E at the query; B has n_B ≥ n_E demonstrations (mean ± 1 SE over prompts)",
                 fontsize=10.5, x=0.01, y=0.995, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{out}/fig_conflict.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # fig_influence: n_B = 3 by n_E, then n_E = 0 across n_B
    e3 = sorted({c[1] for c in C if c[0] == 3})
    fig, ax = plt.subplots(1, len(e3) + 1, figsize=(3.1 * (len(e3) + 1), 3.9), sharey=True)
    for k, e in enumerate(e3):
        for lv in (0, 1):
            if (3, e, lv) not in C:
                continue
            for vn, cv in (("B", CB), ("E", CE)):
                pts = [d for d in C[(3, e, lv)]["by_rank"] if d["value"] == vn and d["n"] >= 2]
                if pts:
                    ax[k].errorbar([d["rank"] + (0.06 if lv else -0.06) for d in pts], [d["mean"] for d in pts],
                                   [d["se"] for d in pts], color=cv, ls=LS[lv], marker="o", ms=3.5, capsize=2,
                                   label=f"value {vn}, last = {'BE'[lv]}")
        ax[k].set_title(f"n_B = 3, n_E = {e}", fontsize=10)
        ax[k].set_xticks(range(1, 4 + e))
    for i, b in enumerate(sorted({c[0] for c in C if c[1] == 0})):
        pts = [d for d in C[(b, 0, 0)]["by_rank"] if d["value"] == "B" and d["n"] >= 2]
        ax[-1].errorbar([d["rank"] for d in pts], [d["mean"] for d in pts], [d["se"] for d in pts],
                        color=PAL[i % 4], marker="o", ms=3.5, capsize=2, label=f"n_B = {b}")
    ax[-1].set_title("n_E = 0 (all demonstrations B)", fontsize=10)
    ax[-1].set_xticks(range(1, 5))
    ax[-1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.axhline(0, color=GREY, lw=0.8)
        a.set_xlabel("rank from the end (1 = last)")
        a.set_xlim(0.6, a.get_xticks()[-1] + 0.4)
        a.grid(True, color="#e4e3df", lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("influence of demonstration j")
    h, l = ax[min(1, len(e3) - 1)].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.93), ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle(f"{model}: influence of demonstration j = [z_v − z_v̄](orig) − [z_v − z_v̄](key j removed), "
                 "v = its value (mean ± 1 SE over prompts)", fontsize=10.5, x=0.01, y=0.995, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(f"{out}/fig_influence.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    f = lambda d: "–" if d["mean"] is None else f"{d['mean']:.2f} ± {d['se']:.2f}" if d["se"] is not None else f"{d['mean']:.2f}"
    nBs, md = sorted({c[0] for c in C}), [f"# conflict, {model}\n", "Mean ± SE over prompts; LD = z_B − z_E at the "
                                          "query, B is the value with n_B ≥ n_E demonstrations.\n"]
    for lv in (0, 1):
        md.append(f"## last = {'BE'[lv]}\n")
        for q, t in (("ld_orig", "LD(orig)"), ("ld_none", "LD(none)"), ("ld_diff", "LD(orig) − LD(none)"),
                     ("logp_B", "log p(B)"), ("logp_E", "log p(E)"), ("top1", "top-1 fraction B / E / other")):
            md += [f"**{t}**\n", "| n_B | " + " | ".join(f"n_E = {e}" for e in nEs) + " |", "|---" * (len(nEs) + 1) + "|"]
            for b in nBs:
                cs = [C.get((b, e, lv)) for e in nEs]
                md.append(f"| {b} | " + " | ".join(
                    "" if S is None else (" / ".join(f"{S[k]['mean']:.2f}" for k in ("top1_B", "top1_E", "top1_other"))
                                          if q == "top1" else f(S[q])) for S in cs) + " |")
            md.append("")
    if (3, 1, 0) in C and (3, 1, 1) in C:
        a, b = C[(3, 1, 0)], C[(3, 1, 1)]
        md += ["## n_B = 3, n_E = 1: frequency against recency\n", "| | last = B | last = E |", "|---|---|---|"]
        for q, t in (("ld_orig", "LD(orig)"), ("ld_none", "LD(none)"), ("ld_diff", "LD(orig) − LD(none)"),
                     ("logp_B", "log p(B)"), ("logp_E", "log p(E)"), ("top1_B", "top-1 B"), ("top1_E", "top-1 E"),
                     ("top1_other", "top-1 other"), ("infl_sum_B", "Σ influence, B demonstrations"),
                     ("infl_sum_E", "Σ influence, E demonstration"), ("infl_last", "influence of the last demonstration"),
                     ("infl_others", "mean influence of the other three")):
            md.append(f"| {t} | {f(a[q])} | {f(b[q])} |")
        md.append(f"| counting reference | {a['counting']:.2f} | {b['counting']:.2f} |")
        md.append(f"| prompts | {a['ld_orig']['n']} | {b['ld_orig']['n']} |")
    Path(f"{out}/tables.md").write_text("\n".join(md) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
