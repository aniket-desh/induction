"""Family-level statistics, bootstrap intervals, tables and a figure for a singlesrc.run output folder.

    python -m singlesrc.analyze --run experiments/llama-demos/singlesrc

Per family and condition c in {match, control, norepeat}, averaging over the family's two prompts S = B and S = C
(z = raw logit at the query, lse = logsumexp over the vocabulary):

    L_SE(c)   = z_S - z_E               source token minus the decoy value E; induction says S in match, E in control
    lpS(c)    = z_S - lse,  lpE(c) = z_E - lse
    top1_S/E/other(c)                   fraction of the two prompts whose argmax is S, E, or anything else

Paired contrasts per family:

    K         = L_SE(match) - L_SE(control)    keys swapped, values fixed: how far the S-vs-E preference moves when
                                               S's preceding key (rather than E's) matches the query
    L_SE(match) - L_SE(norepeat),  L_SE(control) - L_SE(norepeat)
    Delta_c   = m(c-C) - m(c-B)  with m = z_C - z_B      (the Pythia project's per-condition contrast)
    I         = Delta_match - Delta_control              (the Pythia project's primary endpoint)

Families are the independent unit. Every number is the mean over families with a 95% percentile bootstrap interval
(10 000 resamples of families, fixed seed; pythia.analyze.boot_weights). Writes summary.json, tables.md and
fig_singlesrc.png into --run. For context, tables.md also lists pythia-70m's final-checkpoint I and Delta on the
same cells (a different model, tokenizer and manifest) from experiments/pythia70m-main/summary/behaviour.npz.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from pythia import prompts as P
from pythia.analyze import boot_weights, interval

CONDS = P.COND_NAMES
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHIA_REF = os.path.join(ROOT, "experiments/pythia70m-main/summary/behaviour.npz")


def family_stats(R: dict) -> dict:
    """(F,) per-family statistics from readouts R (arrays (F, 6) in CONDITIONS order). See module docstring."""
    tok = R["tok"]
    Sid = tok[:, np.tile([P.B, P.C], 3)]                                     # (F, 6) id of S per prompt
    zS = np.where(np.arange(6) % 2 == 0, R["z_B"], R["z_C"])
    zE, lse = R["z_E"], R["lse"]
    pair = lambda x: x.reshape(len(x), 3, 2).mean(-1)                         # (F, 3): mean over S = B, C
    L = pair(zS - zE)
    X = {}
    for j, c in enumerate(CONDS):
        X[f"L_SE_{c}"] = L[:, j]
        X[f"lpS_{c}"] = pair(zS - lse)[:, j]
        X[f"lpE_{c}"] = pair(zE - lse)[:, j]
        isS, isE = R["top1"] == Sid, R["top1"] == tok[:, [P.E]]
        X[f"top1S_{c}"] = pair(isS.astype(float))[:, j]
        X[f"top1E_{c}"] = pair(isE.astype(float))[:, j]
        X[f"top1other_{c}"] = pair((~isS & ~isE).astype(float))[:, j]
    X["K"] = L[:, 0] - L[:, 1]
    X["L_SE_match-norepeat"] = L[:, 0] - L[:, 2]
    X["L_SE_control-norepeat"] = L[:, 1] - L[:, 2]
    m = R["z_C"] - R["z_B"]
    for j, c in enumerate(CONDS):
        X[f"D_{c}"] = m[:, 2 * j + 1] - m[:, 2 * j]
    X["I"] = X["D_match"] - X["D_control"]
    return X


def summarize(X: dict) -> dict:
    """name -> [mean, lo, hi] over families."""
    names = list(X)
    M = np.stack([X[k] for k in names], 1).astype(np.float64)
    mlh = interval(boot_weights(len(M)).astype(np.float64) @ M, M.mean(0))
    return {k: [float(v) for v in mlh[i]] for i, k in enumerate(names)}


def pythia_ref(cells: list[str], path: str = PYTHIA_REF) -> dict:
    """pythia-70m step-143000 [mean, lo, hi] of I and D_* per cell (None if the file or cell is missing)."""
    if not os.path.exists(path):
        return {}
    z = np.load(path)
    stats, names, steps = list(z["stats"]), list(z["cells"]), list(z["steps"])
    si = steps.index(143000)
    out = {}
    for c in cells:
        if c in names:
            ci = names.index(c)
            out[c] = {k: [float(z[x][si, ci, stats.index(k)]) for x in ("mean", "lo", "hi")]
                      for k in ("I", "D_match", "D_control", "D_norepeat")}
    return out


def fmt(v, d=2):
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def tables(summ: dict, n: dict, ref: dict, cfg: dict) -> str:
    cells = list(summ)
    hdr = "| | " + " | ".join(f"{c} (n = {n[c]})" for c in cells) + " |\n|---|" + "---|" * len(cells) + "\n"
    row = lambda label, k, d=2: f"| {label} | " + " | ".join(fmt(summ[c][k], d) for c in cells) + " |\n"
    s = [f"# Single-source readouts: {cfg.get('model')}\n",
         "Mean over families [95% percentile bootstrap interval, 10 000 resamples of families]. Logits are raw "
         "logits at the query; log p uses logsumexp over the full vocabulary. Each family's value averages its "
         "S = B and S = C prompts. Definitions in singlesrc/analyze.py.\n",
         "## L_SE = z_S - z_E per condition and paired contrasts (logits)\n", hdr]
    for c in CONDS:
        s.append(row(f"L_SE {c}", f"L_SE_{c}"))
    s += [row("K = L_SE(match) - L_SE(control)", "K"), row("L_SE(match) - L_SE(norepeat)", "L_SE_match-norepeat"),
          row("L_SE(control) - L_SE(norepeat)", "L_SE_control-norepeat")]
    s += ["\n## log p(S) and log p(E) (nats)\n", hdr]
    for c in CONDS:
        s += [row(f"log p(S) {c}", f"lpS_{c}"), row(f"log p(E) {c}", f"lpE_{c}")]
    s += ["\n## Top-1 at the query (fraction of prompts)\n", hdr]
    for c in CONDS:
        for w in ("S", "E", "other"):
            s.append(row(f"top-1 = {w}, {c}", f"top1{w}_{c}", 3))
    s += ["\n## Pythia endpoint: Delta_c = m(c-C) - m(c-B), m = z_C - z_B; I = Delta_match - Delta_control (logits)\n",
          hdr]
    for k in ("D_match", "D_control", "D_norepeat", "I"):
        s.append(row(k.replace("D_", "Delta "), k))
    if ref:
        s += ["\n### Context: pythia-70m, final checkpoint (step 143000), same cell definitions\n",
              "A different model, tokenizer and manifest (Pythia token pool, 8192 families per primary cell, "
              "experiments/pythia70m-main); only the design is shared.\n",
              "| cell | stat | pythia-70m step 143000 | " + str(cfg.get("model")) + " |\n|---|---|---|---|\n"]
        for c in cells:
            for k in ("D_match", "D_control", "D_norepeat", "I"):
                p = fmt(ref[c][k]) if c in ref else "n/a"
                s.append(f"| {c} | {k.replace('D_', 'Delta ')} | {p} | {fmt(summ[c][k])} |\n")
    return "".join(s)


def label(cell: str) -> str:
    """Short panel label: random_decoy-first_q128_d32 -> random filler."""
    return f"{cell.split('_')[0]} filler"


def figure(path: str, summ: dict, X: dict, title: str):
    """Per cell: mean log p(S), log p(E) per condition with intervals; distribution of L_SE per condition."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = list(summ)
    colS, colE, ink, grid = "#257de0", "#f47230", "#333333", "#dddddd"
    fig, ax = plt.subplots(len(cells), 2, figsize=(10, 3.6 * len(cells)), squeeze=False)
    x = np.arange(3)
    for r, c in enumerate(cells):
        a = ax[r, 0]
        for k, col, dx, lab in (("lpS", colS, -0.1, "log p(S)"), ("lpE", colE, 0.1, "log p(E)")):
            v = np.array([summ[c][f"{k}_{cc}"] for cc in CONDS])
            a.errorbar(x + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=8, color=col,
                       lw=2, capsize=3, label=lab)
        a.set_xticks(x, CONDS)
        a.set_xlim(-0.5, 2.5)
        a.set_ylabel("mean log-prob at query (nats)")
        a.set_title(f"{label(c)}: log p of source S and decoy value E", fontsize=10)
        a.legend(frameon=False, fontsize=9)
        a.grid(axis="y", color=grid, lw=0.8)
        a = ax[r, 1]
        data = [X[c][f"L_SE_{cc}"] for cc in CONDS]
        vp = a.violinplot(data, positions=x, showextrema=False, widths=0.8)
        for b in vp["bodies"]:
            b.set_facecolor("#9dc8f7")
            b.set_edgecolor(colS)
            b.set_alpha(1)
        m = [summ[c][f"L_SE_{cc}"][0] for cc in CONDS]
        a.plot(x, m, "o", color=ink, ms=6, label="mean over families")
        for xi, mi in zip(x, m):
            a.annotate(f"{mi:.1f}", (xi, mi), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9,
                       color=ink)
        a.axhline(0, color="#888888", lw=1)
        a.set_xticks(x, CONDS)
        a.set_ylabel("L_SE = z_S - z_E (logits)")
        a.set_title(f"{label(c)}: per-family z_S − z_E", fontsize=10)
        a.legend(frameon=False, fontsize=9, loc="upper right")
        a.grid(axis="y", color=grid, lw=0.8)
    for a in ax.ravel():
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pythia_ref", default=PYTHIA_REF)
    a = ap.parse_args()
    cfg = json.load(open(f"{a.run}/config.json"))
    files = sorted(glob.glob(f"{a.run}/readouts_*.npz"))
    X, summ, n = {}, {}, {}
    for f in files:
        c = os.path.basename(f)[len("readouts_"):-4]
        R = dict(np.load(f))
        X[c] = family_stats(R)
        summ[c] = summarize(X[c])
        n[c] = len(R["tok"])
        print(f"{c}: n={n[c]}  I={fmt(summ[c]['I'])}  K={fmt(summ[c]['K'])}  "
              + "  ".join(f"L_SE {cc}={fmt(summ[c][f'L_SE_{cc}'])}" for cc in CONDS), flush=True)
    ref = pythia_ref(list(summ), a.pythia_ref)
    out = dict(model=cfg.get("model"), model_commit=cfg.get("model_commit"), n_families=n, n_boot=10_000,
               interval="95% percentile bootstrap over families", stats=summ, pythia70m_step143000=ref)
    json.dump(out, open(f"{a.run}/summary.json", "w"), indent=1)
    open(f"{a.run}/tables.md", "w").write(tables(summ, n, ref, cfg))
    figure(f"{a.run}/fig_singlesrc.png", summ, X, f"{cfg.get('model')}: single source, readout at the final A "
           f"({' and '.join(f'{v} families' for v in n.values())}; 95% bootstrap intervals over families)")
    print("wrote", a.run, flush=True)


if __name__ == "__main__":
    main()
