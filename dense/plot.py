"""Figure for the dense replica (numpy + matplotlib, small summary files only; runs on the coordinator).

    python -m dense.plot --res results/dense --out figures/fig_dense_replica [--cell random_decoy-first_q128_d32]

Reads, under --res: `<run>/summary/{behaviour,spectra,patch}.npz` (pythia.analyze outputs for each run),
`order_<run>.json` (dense/order.py), `usability.json` (dense/usability.py). Layout:

  top row     validation at the released steps: held-out loss difference run − released (nats), and
              I_run − I_released with 95% paired-bootstrap intervals, for every run
  rows 2-4    one column per run, steps 0-4096 on a shared linear axis:
              (B) I, Δmatch, Δcontrol (logits; mean and 95% bootstrap band; released checkpoints' I as black dots
                  in the replica's column)
              (C) relative PR differences (PR_match − PR_x)/PR_x at ln_final (solid) and resid_post_3 (dashed),
                  x = control (blue) and norepeat (orange), jackknife 95% bands
              (D) source→query edge patch at layer ℓ*, eval split: control and match − control
  row 5       (E) the transition, steps 300-1300: I, Δcontrol, the edge patch and the resid_post_3 PR difference vs
              norepeat, each divided by its own maximum over the run (dense/order.py's normalisation, so the dotted
              lines at 0.1 and 0.5 are the onset and half-rise thresholds); ticks along the bottom mark the dense
              checkpoints (every 16 steps)
  In every dense panel the released gap (512, 1000) is shaded; in E each curve's half-rise crossing (dense/order.py)
  is a dot (its jackknife SE, 0.4-3 steps, is smaller than the dot). In D the match patch is not drawn separately:
  the control patch is ~0, so it coincides with match − control.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = ["main", "seed1", "seed2", "perm"]
LABEL = {"main": "replica (released init,\npublished order)", "seed1": "new init, seed 1", "seed2": "new init, seed 2",
         "perm": "released init,\npermuted order"}
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # categorical slots 1-4, fixed order
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
SITES = ["resid_pre_0"] + [f"resid_post_{l}" for l in range(6)] + ["ln_final"]
SPEC_COMPS = ["match", "control", "norepeat", "m-c", "m-n", "rel m-c", "rel m-n"]
PATCH_COMPS = ["match", "control", "norepeat", "m-c", "m-n"]


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7)


def band(ax, x, m, lo, hi, color, ls="-", label=None):
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
    ax.plot(x, m, color=color, lw=1.6, ls=ls, label=label)


def gap(ax):
    ax.axvspan(512, 1000, color="#f1efe8", zorder=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/dense")
    ap.add_argument("--out", default="figures/fig_dense_replica")
    ap.add_argument("--cell", default="random_decoy-first_q128_d32")
    ap.add_argument("--runs", default=",".join(RUNS))
    a = ap.parse_args()
    runs = [r for r in a.runs.split(",") if os.path.exists(f"{a.res}/{r}/summary/behaviour.npz")]
    usab = json.load(open(f"{a.res}/usability.json")) if os.path.exists(f"{a.res}/usability.json") else {}
    fig = plt.figure(figsize=(3.1 * max(len(runs), 2), 14.5))
    gs = fig.add_gridspec(5, max(len(runs), 2), height_ratios=[1, 1.15, 1, 1, 1.15], hspace=0.75, wspace=0.28,
                          top=0.965, bottom=0.04)

    # ---------------- validation row
    axl = fig.add_subplot(gs[0, : max(len(runs), 2) // 2])
    axi = fig.add_subplot(gs[0, max(len(runs), 2) // 2:])
    for ax in (axl, axi):
        style(ax)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel("training step (released checkpoints)", fontsize=8, color=INK)
    for k, r in enumerate(RUNS):
        u = usab.get("runs", {}).get(r)
        if not u or "loss_diff" not in u:
            continue
        s = sorted(int(x) for x in u["loss_diff"])
        axl.plot(s, [u["loss_diff"][str(x)] for x in s], "o-", color=C[k], ms=4, lw=1.2, label=LABEL[r].replace("\n", " "))
        s = sorted(int(x) for x in u["I_diff"])
        d = np.array([u["I_diff"][str(x)] for x in s])
        axi.errorbar(np.array(s) * (1 + 0.03 * (k - 1.5)), d[:, 0], yerr=[d[:, 0] - d[:, 1], d[:, 2] - d[:, 0]],
                     fmt="o-", color=C[k], ms=4, lw=1.2, capsize=0)
        if r == "main":
            axi.axhspan(-u["tol_b"], u["tol_b"], color="#f1efe8", zorder=0, label="criterion (b) tolerance")
    axl.axhspan(-0.05, 0.05, color="#f1efe8", zorder=0)
    axl.set_ylabel("held-out loss, run − released\n(nats; band: criterion (a))", fontsize=8, color=INK)
    axi.set_ylabel("I run − I released (logits)", fontsize=8, color=INK)
    axl.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.28), ncol=2)
    axl.set_title("A  Validation against the released Pythia-70M checkpoints", fontsize=9, loc="left", color=INK)

    # ---------------- dense rows
    for j, r in enumerate(runs):
        S = f"{a.res}/{r}/summary"
        b = np.load(f"{S}/behaviour.npz")
        steps = b["steps"]
        ci = list(b["cells"]).index(a.cell)
        st = list(b["stats"])
        order_path = f"{a.res}/order_{r}.json"
        order = json.load(open(order_path))["cells"].get(a.cell) if os.path.exists(order_path) else None
        lstar = json.load(open(order_path))["lstar"] if os.path.exists(order_path) else None

        ax = fig.add_subplot(gs[1, j])
        style(ax)
        gap(ax)
        for k, (name, lab) in enumerate((("I", "I"), ("D_match", "Δmatch"), ("D_control", "Δcontrol"))):
            q = st.index(name)
            band(ax, steps, b["mean"][:, ci, q], b["lo"][:, ci, q], b["hi"][:, ci, q], C[k], label=lab)
        if r == "main" and "main" in usab.get("runs", {}):
            u = usab["runs"]["main"]
            s = sorted(int(x) for x in u["I_rel"])
            Ir = np.array([u["I_rel"][str(x)] for x in s])
            ax.errorbar(s, Ir[:, 0], yerr=[Ir[:, 0] - Ir[:, 1], Ir[:, 2] - Ir[:, 0]], fmt="o", color=INK, ms=3.5,
                        label="released I", zorder=6)
        ax.set_title(f"B  {LABEL[r]}", fontsize=8, loc="left", color=INK)
        ax.set_xlim(0, 4096)
        if j == 0:
            ax.set_ylabel("logit-margin effect", fontsize=8, color=INK)
            ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2)

        ax = fig.add_subplot(gs[2, j])
        style(ax)
        gap(ax)
        sp = np.load(f"{S}/spectra.npz")[a.cell]                     # (steps, site, comp, stat, [est, se, lo, hi])
        for site, ls in (("ln_final", "-"), ("resid_post_3", "--")):
            si = SITES.index(site)
            for k, comp in ((0, "rel m-c"), (1, "rel m-n")):
                v = sp[:, si, SPEC_COMPS.index(comp), 0]
                band(ax, steps, v[:, 0], v[:, 2], v[:, 3], C[k], ls=ls,
                     label=f"{'vs control' if k == 0 else 'vs norepeat'}, {site}")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title("C  relative PR difference, match vs x", fontsize=8, loc="left", color=INK)
        ax.set_xlim(0, 4096)
        if j == 0:
            ax.set_ylabel("(PR_match − PR_x) / PR_x", fontsize=8, color=INK)
            ax.legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2)

        ax = fig.add_subplot(gs[3, j])
        style(ax)
        gap(ax)
        P = np.load(f"{S}/patch.npz")
        ev = P[f"{a.cell}/eval"]                                      # (steps, kind, layer, comp, [m, lo, hi])
        ls_ = lstar if lstar is not None else int(json.loads(str(P["lstar"]))[a.cell])
        for k, comp in ((1, "control"), (2, "m-c")):
            v = ev[:, 2, ls_, PATCH_COMPS.index(comp)]
            band(ax, steps, v[:, 0], v[:, 1], v[:, 2], C[k], label=comp.replace("m-c", "match − control"))
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(f"D  source→query edge patch, layer {ls_}", fontsize=8, loc="left", color=INK)
        if j == 0:
            ax.set_ylabel("effect on margin (logits)", fontsize=8, color=INK)
            ax.legend(fontsize=6.5, frameon=False, loc="best")
        ax.set_xlim(0, 4096)

        if order is None:
            continue
        ax = fig.add_subplot(gs[4, j])
        style(ax)
        gap(ax)
        st_o = np.array(order["steps"])
        zoom = [("I", "I", C[0]), (f"edge_mc@{ls_}", f"edge patch m−c, layer {ls_}", C[1]),
                ("relpr_mn@resid_post_3", "rel. PR m−n, resid_post_3", C[3]), ("D_control", "Δcontrol", C[2])]
        for k, (m, lab, col) in enumerate(zoom):
            cv = order["curves"][m]
            e, se = np.array(cv["est"]), np.array(cv["se"])
            sign = order["crossings"][f"{m}/half"]["sign"]
            xm = (sign * e).max()
            band(ax, st_o, sign * e / xm, (sign * e - 1.96 * se) / xm, (sign * e + 1.96 * se) / xm, col, label=lab)
            c = order["crossings"][f"{m}/half"]
            if c["t"] is not None:
                ax.plot([c["t"]], [0.5], "o", ms=4, color=col, mec="white", mew=0.6, zorder=6)
        for f in (0.1, 0.5):
            ax.axhline(f, color=MUTED, lw=0.7, ls=":")
        ax.plot(st_o, np.full(len(st_o), -0.08), "|", color=MUTED, ms=3, mew=0.5)
        ax.set_xlim(300, 1300)
        ax.set_ylim(-0.12, 1.12)
        ax.set_title("E  transition, curve / run max.", fontsize=8, loc="left", color=INK)
        ax.set_xlabel("training step", fontsize=8, color=INK)
        if j == 0:
            ax.set_ylabel("fraction of run maximum", fontsize=8, color=INK)
            ax.legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.24), ncol=2)
    fig.suptitle(f"Dense-checkpoint replicas of Pythia-70M, steps 0–4096 ({a.cell}, 8192 families; shaded: the "
                 "released gap 512–1000; dots in E: half-rise crossings)", fontsize=9, color=INK, y=0.99)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out + ".png", dpi=170, bbox_inches="tight")
    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    print("wrote", a.out + ".png")


if __name__ == "__main__":
    main()
