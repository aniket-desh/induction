"""Figures for the hybrid-RHM study from pack files (runs/<experiment>/*.npz). Run with the project venv:
    /workspace/persistence/.venv/bin/python plot.py --runs '../runs/rhm-main/*.npz' --tag main --out ../figures
Each figure is regenerated from the pack files only; numbers quoted in the write-up come from report.py.
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import analyze as A

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "lines.linewidth": 1.2})
# Okabe-Ito colours, one per arm / condition, used in every figure
ARM = {"A": "#000000", "T": "#D55E00", "Ts": "#E69F00", "P": "#0072B2", "Ps": "#56B4E9", "Pp": "#009E73",
       "Y": "#CC79A7", "Ys": "#999999"}
COND = {"plain": "#000000", "attr": "#999999", "indep": "#0072B2", "indep07": "#56B4E9", "coupled05": "#F0B4A0",
        "coupled1": "#D55E00", "coupled2": "#8B2500"}
PART_COL = {"sym": "#0072B2", "attr": "#D55E00"}


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def select(runs, **kw):
    return [r for r in runs if all(r.get(k) == v for k, v in kw.items())]


def band(ax, t, Y, col, label=None, lw=1.4, ind=True):
    """Grammar/seed mean with individual runs faint. Y: list of curves on one grid (truncated to the shortest,
    which matters only for packs still running)."""
    n = min(len(y) for y in Y)
    Y = list([y[:n] for y in Y]); t = np.maximum(np.asarray(t)[:n], 1)
    if ind:
        for y in Y:
            ax.plot(t, y, color=col, lw=0.3, alpha=0.3)
    ax.plot(t, np.nanmean(Y, 0), color=col, lw=lw, label=label)


def fig_curves(runs, out, tag):
    """Excess loss over Bayes for the symbol and attribute parts, A arms of every condition, with stage floors."""
    conds = [c for c in COND if select(runs, cond=c, arm="A")]
    fig, axs = plt.subplots(2, len(conds), figsize=(2.0 * len(conds), 3.6), sharex=True, squeeze=False)
    for j, c in enumerate(conds):
        rs = select(runs, cond=c, arm="A")
        for i, part in enumerate(("sym", "attr")):
            ax = axs[i, j]
            k = A.PART[part]
            Y = list([r["loss"][:, k] - r["floors"][-1, k] for r in rs])
            band(ax, rs[0]["step"], Y, PART_COL[part])
            fl = np.mean([r["floors"][:, k] - r["floors"][-1, k] for r in rs], 0)
            for h in range(len(fl) - 1):
                if fl[h] > 1e-3:
                    ax.axhline(fl[h], color="0.6", lw=0.5, ls="--")
                    ax.text(1.1, fl[h], f"H$^{{({h})}}$", fontsize=5.5, va="bottom", color="0.4")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_ylim(1e-3, 3)
            if i == 0:
                ax.set_title(c)
            if j == 0:
                ax.set_ylabel(f"{part} part − Bayes (nats)")
            if i == 1:
                ax.set_xlabel("step")
    fig.suptitle("Excess loss over the exact Bayes value; dashed: subtree-restricted floors H$^{(h)}$ − Bayes", y=1.0)
    save(fig, out, f"fig_rhm_curves_{tag}")


def fig_order(runs, out, tag, cond="indep"):
    """Q1/Q2: context-benefit fractions G and probe information gains dF for both latents, one checkpoint axis."""
    rs = select(runs, cond=cond, arm="A")
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
    for part in ("sym", "attr"):
        band(axs[0], rs[0]["step"], list([A.G(r, part) for r in rs]), PART_COL[part], label=part)
        F = []
        for r in rs:
            pf = A.probe_F(r, part)
            if pf is not None:
                F.append(pf["F"] - pf["F"][0])
        if F:
            band(axs[1], rs[0]["pstep"], list(F), PART_COL[part], label=part)
    axs[0].set_ylabel("G (fraction of Bayes context benefit)"); axs[1].set_ylabel("ΔF (probe information gain)")
    for ax in axs:
        ax.set_xscale("log"); ax.set_xlabel("step"); ax.axhline(0, color="0.7", lw=0.5); ax.legend(frameon=False)
    axs[0].set_title(f"{cond}, arm A: prediction"); axs[1].set_title(f"{cond}, arm A: decodability")
    save(fig, out, f"fig_rhm_order_{tag}")


def fig_intervention(runs, out, tag):
    conds = [c for c in ("indep", "coupled1") if select(runs, cond=c, arm="A")]
    fig, axs = plt.subplots(2, len(conds), figsize=(3.4 * len(conds), 4.6), squeeze=False, sharex=True)
    for j, c in enumerate(conds):
        for i, part in enumerate(("sym", "attr")):
            ax = axs[i, j]
            k = A.PART[part]
            for arm, col in ARM.items():
                rs = [r for r in select(runs, cond=c, arm=arm) if abs(r["tau"] - 0.1) < 1e-9]
                if rs:
                    band(ax, rs[0]["step"], list([r["loss"][:, k] - r["floors"][-1, k] for r in rs]), col,
                         label=arm, ind=False)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-3, 3)
            ax.set_title(f"{c}: {part} part"); ax.set_ylabel("excess over Bayes (nats)")
            if i == 1:
                ax.set_xlabel("step")
        axs[0, j].legend(frameon=False, ncol=2)
    save(fig, out, f"fig_rhm_intervention_{tag}")


def fig_geometry(runs, out, tag, cond="indep"):
    rs = select(runs, cond=cond, arm="A")
    if "spec" not in rs[0]:
        return
    Ly = rs[0]["spec"].shape[1]
    fig, axs = plt.subplots(1, 3, figsize=(9, 2.6))
    cm = plt.get_cmap("viridis")
    for l in range(Ly):
        band(axs[0], rs[0]["pstep"], list([r["spec"][:, l, 0] for r in rs]), cm(l / max(Ly - 1, 1)),
             label=f"layer {l}", ind=False)
    axs[0].set_xscale("log"); axs[0].set_ylabel("participation ratio"); axs[0].legend(frameon=False, fontsize=5)
    axs[0].set_xlabel("step"); axs[0].set_title(f"{cond} A: residual-stream spectrum", fontsize=8)
    for l in (0, Ly - 1):
        band(axs[2], rs[0]["pstep"], list([A.heldout_acc(r)[:, l] for r in rs]), cm(l / max(Ly - 1, 1)),
             label=f"held-out-symbol decoding, layer {l}", ind=False)
        Y = [r["ana"][:, l, 1] for r in rs]; n = min(map(len, Y))
        axs[2].plot(np.maximum(rs[0]["pstep"][:n], 1), np.mean([y[:n] for y in Y], 0), color=cm(l / max(Ly - 1, 1)), ls="--",
                    label=f"offset analogy acc., layer {l}")
    axs[2].set_xscale("log"); axs[2].legend(frameon=False, fontsize=5); axs[2].set_ylim(0, 1)
    axs[2].set_xlabel("step"); axs[2].set_ylabel("accuracy"); axs[2].set_title("attribute geometry", fontsize=8)
    # lag-anchored autocorrelation at the last layer, initial vs final checkpoint
    for pi, ls in ((0, ":"), (-1, "-")):
        n = min(len(r["acf"]) for r in rs); pj = pi if pi >= 0 else n - 1
        C = np.mean([r["acf"][pj, Ly - 1] for r in rs], 0)
        axs[1].plot(np.arange(C.shape[0]), np.abs(C[::-1, -1]), ls=ls, color="k",
                    label=f"step {int(rs[0]['pstep'][pj])}")
    for x in (1.5, 3.5, 7.5, 15.5):
        axs[1].axvline(x, color="0.7", lw=0.5, ls=":")
    axs[1].set_xscale("symlog"); axs[1].set_xlabel("lag τ from the last input"); axs[1].set_ylabel("|c(τ)|")
    axs[1].legend(frameon=False); axs[1].set_title("lag-anchored autocorrelation, last layer", fontsize=8)
    save(fig, out, f"fig_rhm_geometry_{tag}")


CTRL_NAME = {"Pp": "Pσ"}          # run label Pp is DESIGN's Pσ (posterior of the pseudo-attribute)


def fig_q3(summary, out, tag):
    """Q3 forest plot from report.py's summary.json: per arm, the speedup over A (filled) and over each control
    (open), with bootstrap 95% intervals; the DESIGN section 6 thresholds 0.8 and 1.25 dotted."""
    S = json.load(open(summary))
    rows = []
    for c in ("indep", "coupled1"):
        q = S.get(f"q3_{c}", {})
        for arm, r in q.items():
            if isinstance(r, dict) and "verdict" in r:              # tau = 0.5 rows share their base arm's endpoint
                ep = r.get("endpoint", q.get(arm.split("@")[0], {}).get("endpoint", ""))
                cens = "  [arm censored]" if r["S"]["censored"] > 0.05 else ""
                rows.append((f"{c} {arm}  ({ep}){cens}", r))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.2, 0.42 * len(rows) + 0.8))
    for i, (lab, r) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.errorbar(r["S"]["S"], y, xerr=[[r["S"]["S"] - r["S"]["lo"]], [r["S"]["hi"] - r["S"]["S"]]], fmt="o",
                    color="k", ms=4, capsize=2)
        for k, (cn, cv) in enumerate(r["controls"].items()):
            if cv["S"] == cv["S"]:
                ax.errorbar(cv["S"], y - 0.18 * (k + 1), xerr=[[cv["S"] - cv["lo"]], [cv["hi"] - cv["S"]]], fmt="o",
                            mfc="white", color="0.45", ms=3.5, capsize=2)
                ax.annotate(f"vs {CTRL_NAME.get(cn, cn)}" + (" (cens.)" if cv["censored"] > 0.05 else ""), (cv["hi"], y - 0.18 * (k + 1)),
                            xytext=(3, 0), textcoords="offset points", fontsize=5.5, va="center", color="0.35")
        ax.text(1.02, y, r["verdict"], transform=ax.get_yaxis_transform(), fontsize=6, va="center")
    for x in (0.8, 1.25):
        ax.axvline(x, color="0.6", lw=0.6, ls=":")
    ax.axvline(1, color="0.8", lw=0.6)
    ax.set_xscale("log"); ax.set_xlim(0.35, 1.7); ax.set_yticks(range(len(rows)))
    ticks = [0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.6]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
    ax.set_yticklabels([l for l, _ in rows][::-1], fontsize=6.5)
    ax.set_xlabel("speedup S of arm X (stage-time ratio, geometric mean over the endpoint stages)")
    ax.set_title("Q3: filled, arm X against A; open, X against each control (>1: X faster)", fontsize=8)
    save(fig, out, f"fig_rhm_q3_{tag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--max_step", type=float, default=None); ap.add_argument("--tag", default="main")
    ap.add_argument("--out", default="../figures")
    ap.add_argument("--summary", default="../results/rhm/summary.json", help="report.py output, for the Q3 figure")
    a = ap.parse_args()
    runs = A.load(a.runs, a.max_step)
    fig_curves(runs, a.out, a.tag)
    fig_order(runs, a.out, a.tag)
    fig_intervention(runs, a.out, a.tag)
    fig_geometry(runs, a.out, a.tag)
    if os.path.exists(a.summary):
        fig_q3(a.summary, a.out, a.tag)
    print("figures written to", a.out)
