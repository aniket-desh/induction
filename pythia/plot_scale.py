"""P7 figure (one row per model on a shared checkpoint axis) and the onset table, from analyze.py summaries.
Coordinator-side: numpy + matplotlib only.

    python -m pythia.plot_scale --summaries results/pythia/pythia-70m results/pythia/pythia-70m-deduped ... \
        --out figures/fig_scale --table results/pythia/onsets_by_model.md

Columns: (1) Delta_match, Delta_control and I on the random-filler primary cell; (2) relative PR difference at
ln_final, (match - control)/control and (match - norepeat)/norepeat; (3) the same at resid_post_{l*}, the residual
after each model's panel-D layer; (4) source->query value patch at l*, match against control (eval split).
Deduplicated runs are labelled as such in every row title; nothing is pooled across models. Lines break across gaps
of more than 20000 steps between measured (or patched) checkpoints, and an isolated checkpoint is a dot.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .plot_fig1 import COL, PATCH_COMPS, band, line, setup_x, xpos

CELL = "random_decoy-first_q128_d32"


def label(path):
    name = os.path.basename(os.path.normpath(path))
    return name + ("  [deduplicated data]" if "deduped" in name else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--cell", default=CELL)
    a = ap.parse_args()

    def brk(steps, *ys):
        # drop NaN rows (unpatched checkpoints), then break the line where consecutive kept checkpoints are more than
        # 20000 steps apart (pythia-1b has none between 4000 and 143000), so no unmeasured stretch is drawn
        ok = np.isfinite(ys[0]); s = np.asarray(steps)[ok]; cut = np.flatnonzero(np.diff(s) > 20000) + 1
        return [np.insert(np.asarray(v, float)[ok], cut, np.nan) for v in (xpos(steps), *ys)]

    def lineb(ax, steps, mlh, color, label, lw=1.8):
        xb, m, lo, hi = brk(steps, mlh[:, 0], mlh[:, 1], mlh[:, 2])
        ax.plot(xb, m, color=color, lw=lw, label=label)
        ax.fill_between(xb, lo, hi, color=color, alpha=0.18, lw=0)
        iso = np.isfinite(m) & ~np.isfinite(np.r_[np.nan, m[:-1]]) & ~np.isfinite(np.r_[m[1:], np.nan])
        ax.plot(xb[iso], m[iso], "o", ms=4, color=color)

    n = len(a.summaries)
    fig, axs = plt.subplots(n, 4, figsize=(17, 2.7 * n + 0.8), squeeze=False, constrained_layout=True)
    rows = []
    for i, sdir in enumerate(a.summaries):
        B = np.load(f"{sdir}/behaviour.npz")
        Sp = np.load(f"{sdir}/spectra.npz")
        Pt = np.load(f"{sdir}/patch.npz")
        on = json.load(open(f"{sdir}/onsets.json"))
        steps = B["steps"]
        x = xpos(steps)
        ci = list(B["cells"]).index(a.cell)
        st = list(B["stats"])
        beh = np.stack([B["mean"], B["lo"], B["hi"]], -1)[:, ci]
        iv = on["behaviour"][f"{a.cell}/I"]["onset"]
        lstar = json.loads(str(Pt["lstar"]))[a.cell]
        sites, comps, sst = list(Sp["sites"]), list(Sp["comps"]), list(Sp["stats"])
        ax = axs[i]
        for k, c, lw in (("D_match", COL["match"], 1.6), ("D_control", COL["control"], 1.6), ("I", COL["I"], 2.2)):
            lineb(ax[0], steps, beh[:, st.index(k)], c, {"D_match": "Δmatch", "D_control": "Δcontrol", "I": "I"}[k], lw=lw)
        ax[0].axhline(0, color=COL["ink2"], lw=0.8)
        ax[0].set_ylabel(label(sdir).replace("  [", "\n["), fontsize=9)
        for j, site in ((1, "ln_final"), (2, f"resid_post_{lstar}")):
            sp = Sp[a.cell][:, sites.index(site), :, sst.index("pr")]
            for cc, col, lab in (("rel m-c", COL["control"], "vs control"), ("rel m-n", COL["norepeat"], "vs norepeat")):
                k = comps.index(cc)
                lineb(ax[j], steps, sp[:, k][:, [0, 2, 3]], col, f"(match − x)/x, x {lab}", lw=1.5)
            ax[j].axhline(0, color=COL["ink2"], lw=0.8)
            title = f"relative PR difference, {site}"
            if j == 2:
                # pre-norm residual: late in training the norepeat PR there can be small, and the ratio runs to +15..+40;
                # the y range is set by steps <= 4000 (the onset interval and the checkpoints just after it)
                w = np.asarray(steps) <= 4000
                v = sp[w][:, [comps.index("rel m-c"), comps.index("rel m-n")]][:, :, [0, 2, 3]]
                lo, hi = np.nanmin(v), np.nanmax(v); pad = 0.15 * (hi - lo)
                ax[j].set_ylim(lo - pad, hi + pad)
                title += " (y range: steps ≤ 4000)"
            ax[j].set_title(title, fontsize=9, loc="left")
        pe = Pt[f"{a.cell}/eval"]
        for c in ("match", "control"):
            lineb(ax[3], steps, pe[:, 2, lstar, PATCH_COMPS.index(c)], COL[c], c)
        ax[3].axhline(0, color=COL["ink2"], lw=0.8)
        ax[3].set_title(f"source→query value patch, layer {lstar}", fontsize=9, loc="left")
        for axx in ax:
            setup_x(axx, steps)
            band(axx, iv)
        if i == 0:
            for axx in ax:
                axx.legend(fontsize=7, frameon=False, loc="upper left")
        # table rows
        name = os.path.basename(os.path.normpath(sdir))
        for key, v in on["behaviour"].items():
            if key.startswith(a.cell + "/"):
                rows.append((name, key.split("/", 1)[1], v["onset"], v["half"]))
        for key, v in on["patch"].items():
            if key.startswith(a.cell + "/"):
                rows.append((name, "patch " + key.split("/", 1)[1], v["onset"], v["half"]))
        for key, v in on["spectra"].items():
            if key.startswith(a.cell + "/pr/") and (key.endswith("/ln_final") or key.endswith(f"/resid_post_{lstar}")):
                rows.append((name, "PR " + key.split("/", 2)[2], v["onset"], v["half"]))
        for kind in ("primary_rank_readout", "secondary_rank_readout"):
            rr = on.get(kind, {}).get(a.cell)
            if rr:
                for cc in ("rel m-c", "rel m-n"):
                    d = rr.get(cc)
                    if d:
                        rows.append((name, f"{kind.split('_')[0]} rank readout {rr['site']} {cc}: DiD {d['est']:+.4f} "
                                     f"[{d['lo_bonf2']:+.4f}, {d['hi_bonf2']:+.4f}] distinguishes={d['distinguishes']}",
                                     d["steps"], None))
    for axx in axs[-1]:
        axx.set_xlabel("training step")
    fig.suptitle(f"Pythia across sizes and seeds, {a.cell}; shaded: onset interval of I", fontsize=11)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out + ".png", dpi=140)
    fig.savefig(a.out + ".pdf")
    fmt = lambda iv: "—" if iv is None else f"({iv[0]}, {iv[1]}]"
    with open(a.table, "w") as f:
        f.write(f"| model | measurement ({a.cell}) | onset interval | half-rise interval |\n|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r[0]} | {r[1]} | {fmt(r[2])} | {fmt(r[3])} |\n")
    print("wrote", a.out, a.table)


if __name__ == "__main__":
    main()
