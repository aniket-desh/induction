"""Conditional source-query alignment across layers and checkpoints, pythia-70m, from saved summaries (no model run).

    ../.venv/bin/python experiments/srcq-alignment/plot.py            # from induction/; writes figures/ here

Prompts (pythia P1 manifest, primary cell decoy-first, q = 128, source at s = q - 32): per family, six prompts
match `... D E ... A S ... A`, control `... A E ... D S ... A`, norepeat, each with S = B or S = C. The B -> C swap at
the source is the edit; match and control put the source at the same position and lag (32), and differ only in
whether the key before it equals the query token.

Rows of the figure (columns: site resid_post_0..5 and ln_final; resid_pre_0 is left out because the query token is
the same in both prompts of a pair, so delta_q = 0 there and the alignment is undefined):
  1. paired-difference alignment  a_l = E[delta_s . delta_q] / sqrt(E||delta_s||^2 E||delta_q||^2),
     delta_p = h^l_p(S = C prompt) - h^l_p(S = B prompt), uncentred, same site l at source and query
     (patch.p6, item 2; 8192 families). This is the requested dot product, normalised so that it is comparable
     across layers and checkpoints, where the pre-LayerNorm residual norm changes by orders of magnitude.
  2. source-aligned autocorrelation  c_l(d) = cov(h_s, h_q) / sqrt(v_s v_q), positions centred over prompts (B and C
     prompts pooled), same 8192 families.
  3. ordinary fixed-lag autocorrelation  c_l(tau = 32) with the rows of the seven distance cells d = 2..120 pooled
     (1024 families each), so the lag lands on the source in one cell of seven (Cagnetta & Acevedo Eq. 1).
  4. match - control of rows 1-3.
  5. participation ratio PR = (sum lambda)^2 / sum lambda^2 of the query activations (pythia70m-main spectra).
Bands: 95% delete-one-block jackknife over 32 blocks of families (as stored). Grey band: steps 512-1000, where the
behavioural index I goes from 0.02 to 12.7 logits.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
SITES = slice(1, 8)                                   # resid_post_0..5, ln_final
COLS = [f"after layer {l}" for l in range(6)] + ["final LayerNorm"]

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.5,
    "axes.axisbelow": True, "lines.linewidth": 1.2, "pdf.fonttype": 42, "savefig.dpi": 300, "legend.frameon": False,
})


def load(filler):
    S = np.load(ROOT / f"experiments/patch70m-main/summary/p6_series_{filler}.npz")
    P = np.load(ROOT / "results/pythia/pythia-70m/spectra.npz")
    assert (S["steps"] == P["steps"]).all() and (S["sites"] == P["sites"]).all()
    pr = P[f"{filler}_decoy-first_q128_d32"][:, :, :, 0]               # stat pr: (steps, site, comp, [est, se, lo, hi])
    return dict(steps=S["steps"], a=S["prim/a_src"], c=S["prim/c_src"], f=S["d32/cpool"],
                pr=pr[..., [0, 2, 3]].transpose(0, 2, 1, 3))           # every series (steps, comp, site, [est, lo, hi])


def band(ax, x, y, color, label=None, ls="-"):
    ax.plot(x, y[:, 0], color=color, ls=ls, label=label)
    ax.fill_between(x, y[:, 1], y[:, 2], color=color, alpha=0.25, lw=0)


def figure(filler):
    D = load(filler)
    x = np.where(D["steps"] == 0, 0.5, D["steps"])
    rows = [("a", "paired-difference\nalignment a  (δ_s · δ_q)"), ("c", "source-aligned\nautocorrelation c(d = 32)"),
            ("f", "fixed-lag autocorrelation\nc(τ = 32), distances pooled"), (None, "match − control"),
            ("pr", "participation ratio\nof the query")]
    fig, axs = plt.subplots(len(rows), 7, figsize=(13, 9.2), sharex=True, sharey="row")
    for r, (key, ylab) in enumerate(rows):
        for j in range(7):
            ax = axs[r, j]
            ax.axvspan(512, 1000, color="#e6e6e6", lw=0, zorder=0)
            if key is None:                                               # match - control of the three dot products
                for k, ls, lab in (("a", "-", "paired-difference a"), ("c", "--", "source-aligned c(d)"),
                                   ("f", ":", "fixed-lag c(τ)")):
                    band(ax, x, D[k][:, 3, SITES][:, j], INK, lab, ls)
                ax.axhline(0, color=INK2, lw=0.6)
            else:
                pr = key == "pr"
                arr = D[key][:, :, SITES][:, :, j]                        # (steps, comp, 3)
                band(ax, x, arr[:, 0], BLUE, "match  … D E … A S … A")
                band(ax, x, arr[:, 1], ORANGE, "control  … A E … D S … A")
                if pr:
                    ax.set_yscale("log")
                else:
                    ax.axhline(0, color=INK2, lw=0.6)
            ax.set_xscale("log")
            if r == 0:
                ax.set_title(COLS[j])
            if j == 0:
                ax.set_ylabel(ylab)
            if r == len(rows) - 1:
                ax.set_xlabel("step")
        if r in (0, 3):
            axs[r, 0].legend(loc="upper left", fontsize=6.5, handlelength=1.6)
    axs[-1, 0].set_xticks([0.5, 10, 1000, 100000], ["0", "10", "1k", "100k"])
    fig.suptitle(f"pythia-70m, {"random-token" if filler == "random" else "natural-text"} filler: does the B→C edit at the source show up along the same direction "
                 f"at the final A?   (grey: steps 512–1000, I rises 0.02 → 12.7 logits; bands 95% jackknife)",
                 x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_srcq_{filler}.{ext}", bbox_inches="tight")
    plt.close(fig)

    st = list(D["steps"])
    print(f"== {filler}: match - control [est, lo, hi], columns = {COLS}")
    for k in ("a", "c", "f"):
        for t in (512, 1000, 143000):
            v = D[k][st.index(t), 3, SITES]
            print(f"  {k} step {t:>6}: " + "  ".join(f"{e:+.4f}[{lo:+.4f},{hi:+.4f}]" for e, lo, hi in v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--filler", nargs="+", default=["random", "natural"])
    for f in ap.parse_args().filler:
        figure(f)
