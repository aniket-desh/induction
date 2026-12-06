"""Degree dependence of the per-node participation ratio, from the per-graph files written by graph.run (CPU only).

    python -m graph.analyze --run runs/graph-degree-pr --out experiments/graph-degree-pr

Per graph g, b_g is the OLS slope of ln PR on log2(degree) over the graph's nodes, so exp(b) is the factor per
doubling of degree and exp(2b) the degree-8 to degree-2 ratio. Across graphs: mean of b_g, 95% percentile bootstrap
over graphs, and a permutation p-value from shuffling degree labels within each graph. The readings are those fixed
in the experiment definition. Writes summary.json and tables.md.
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np

ROLES = ("pairs_first", "pairs_second", "walk")
MARGIN = 1.10          # degree 8 against degree 2
N_BOOT = N_PERM = 10_000


def pr(lam: np.ndarray) -> np.ndarray:
    """PR over the last axis; NaN where the group was missing."""
    lam = lam.astype(np.float64)
    return lam.sum(-1) ** 2 / (lam**2).sum(-1)


def slopes(y: np.ndarray, deg: np.ndarray) -> np.ndarray:
    """OLS slope of y (G, V) on log2 deg (G, V) within each graph, over the finite entries; NaN if fewer than 3
    nodes or one degree class only."""
    x = np.log2(deg.astype(float))
    out = np.full(len(y), np.nan)
    for g in range(len(y)):
        ok = np.isfinite(y[g])
        if ok.sum() >= 3 and np.ptp(x[g][ok]) > 0:
            xc = x[g][ok] - x[g][ok].mean()
            out[g] = (xc * (y[g][ok] - y[g][ok].mean())).sum() / (xc**2).sum()
    return out


def across_graphs(y: np.ndarray, deg: np.ndarray, rng) -> dict:
    """y: (G, V) per-node values (already logged). Mean slope, bootstrap interval, ratio and permutation p."""
    b = slopes(y, deg)
    ok = np.isfinite(b)
    if ok.sum() < 3:
        return {"n_graphs": int(ok.sum())}
    bb = b[ok]
    boot = bb[rng.integers(0, len(bb), (N_BOOT, len(bb)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    null = np.array([slopes(y[ok], rng.permuted(deg[ok], axis=1)).mean() for _ in range(N_PERM)])
    m = bb.mean()
    R, Rlo, Rhi = np.exp(2 * m), np.exp(2 * lo), np.exp(2 * hi)
    if lo > 0 and R >= MARGIN:
        verdict = "supported"
    elif hi < 0 and R <= 1 / MARGIN:
        verdict = "opposite"
    elif Rlo >= 1 / MARGIN and Rhi <= MARGIN:
        verdict = "small effect" if (lo > 0 or hi < 0) else "no effect within the margin"
    else:
        verdict = "inconclusive"
    return {"n_graphs": int(ok.sum()), "slope": m, "slope_ci": [lo, hi], "ratio_8_over_2": R, "ratio_ci": [Rlo, Rhi],
            "n_graphs_positive": int((bb > 0).sum()), "perm_p": float((1 + (np.abs(null) >= abs(m)).sum()) / (1 + N_PERM)),
            "nodes_missing": int((~np.isfinite(y[ok])).sum()), "verdict": verdict}


def slope_change(y_last: np.ndarray, y_first: np.ndarray, deg: np.ndarray, rng) -> dict:
    """Mean over graphs of b_g(last window) - b_g(first window), paired by graph, with its bootstrap interval."""
    d = slopes(y_last, deg) - slopes(y_first, deg)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return {"n_graphs": int(len(d))}
    lo, hi = np.percentile(d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1), [2.5, 97.5])
    return {"n_graphs": int(len(d)), "change": float(d.mean()), "ci": [float(lo), float(hi)]}


def adjusted_slope(y: np.ndarray, deg: np.ndarray, rate: np.ndarray, rng) -> dict:
    """ln PR = graph intercept + b_deg log2(degree) + b_rate log2(rate), pooled over graphs after removing each
    graph's means; `rate` is how often the word occurs per pair in either position. Bootstrap over graphs."""
    XtX, Xty = [], []
    for g in range(len(y)):
        ok = np.isfinite(y[g])
        if ok.sum() < 4:
            continue
        X = np.stack([np.log2(deg[g][ok].astype(float)), np.log2(rate[g][ok])], 1)
        X = X - X.mean(0)
        XtX.append(X.T @ X)
        Xty.append(X.T @ (y[g][ok] - y[g][ok].mean()))
    XtX, Xty = np.array(XtX), np.array(Xty)
    if len(XtX) < 3:
        return {"n_graphs": int(len(XtX))}
    coef = np.linalg.solve(XtX.sum(0), Xty.sum(0))
    idx = rng.integers(0, len(XtX), (N_BOOT, len(XtX)))
    boot = np.linalg.solve(XtX[idx].sum(1), Xty[idx].sum(1)[..., None])[..., 0]
    ci = np.percentile(boot, [2.5, 97.5], axis=0)
    return {"n_graphs": int(len(XtX)), "b_degree": float(coef[0]), "b_degree_ci": ci[:, 0].tolist(),
            "b_rate": float(coef[1]), "b_rate_ci": ci[:, 1].tolist()}


def class_means(y: np.ndarray, deg: np.ndarray, degrees) -> dict:
    """Geometric mean of exp(y) per degree class: mean over a graph's nodes, then over graphs."""
    out = {}
    for k in degrees:
        per_graph = np.array([np.nanmean(np.where(deg[g] == k, y[g], np.nan)) for g in range(len(y))])
        out[int(k)] = float(np.exp(np.nanmean(per_graph)))
    return out


def coverage(first: np.ndarray, second: np.ndarray, A: np.ndarray) -> np.ndarray:
    """(S, P): at pair i, the fraction of first[i]'s neighbours already seen right after it earlier in the sequence."""
    S, P = first.shape
    deg = A.sum(1)
    cov = np.empty((S, P))
    for s in range(S):
        seen = np.zeros_like(A)
        n_seen = np.zeros(len(A))
        for i in range(P):
            a, b = first[s, i], second[s, i]
            cov[s, i] = n_seen[a] / deg[a]
            if not seen[a, b]:
                seen[a, b] = True
                n_seen[a] += 1
    return cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.load(open(f"{a.run}/config.json"))
    files = sorted(glob.glob(f"{a.run}/graph[0-9][0-9].npz"))
    Z = [np.load(f) for f in files]
    G = len(Z)
    layers = [int(x) for x in cfg["layers"].split(",")]
    lp = layers.index(cfg["primary_layer"])
    A = np.stack([z["A"] for z in Z])
    deg = A.sum(2)                                                   # (G, V)
    degrees = sorted(set(deg.ravel().tolist()))
    rng = np.random.default_rng(0)
    pair_edges, walk_edges = cfg["pair_edges"], cfg["walk_edges"]
    W = len(pair_edges) - 1
    S = {"n_graphs": G, "model": cfg["model"], "dtype": cfg["dtype"], "revision": cfg.get("revision"), "layers": layers,
         "primary_layer": cfg["primary_layer"], "N_LATE": cfg["N_LATE"], "N_SMALL": cfg["N_SMALL"], "margin": MARGIN,
         "pair_edges": pair_edges, "walk_edges": walk_edges}

    # ---- behaviour
    def mass(logp, cur, Ag):                                         # p(next is a neighbour of the current node)
        return (np.exp(logp.astype(np.float64)) * Ag[cur]).sum(-1)

    beh = {"pairs": {}, "walk": {}}
    pm = [mass(z["pairs_logp_first"], z["pairs_first"], A[g]) for g, z in enumerate(Z)]          # (S, P) each
    cv = [coverage(z["pairs_first"], z["pairs_second"], A[g]) for g, z in enumerate(Z)]
    wm = [mass(z["walk_logp"], z["walk"], A[g]) for g, z in enumerate(Z)]
    pnl = [np.exp(z["pairs_logp_nl_second"].astype(np.float64)) for z in Z]
    for w in range(W):
        ps, ws = slice(pair_edges[w], pair_edges[w + 1]), slice(walk_edges[w], walk_edges[w + 1])
        row = {"all": float(np.mean([m[:, ps].mean() for m in pm])), "p_newline_after_second": float(np.mean([p[:, ps].mean() for p in pnl]))}
        wrow = {"all": float(np.mean([m[:, ws].mean() for m in wm]))}
        for k in degrees:
            sel = [deg[g][Z[g]["pairs_first"][:, ps]] == k for g in range(G)]
            row[f"deg{k}"] = float(np.mean([pm[g][:, ps][sel[g]].mean() for g in range(G)]))
            row[f"coverage_deg{k}"] = float(np.mean([cv[g][:, ps][sel[g]].mean() for g in range(G)]))
            wrow[f"deg{k}"] = float(np.mean([wm[g][:, ws][deg[g][Z[g]["walk"][:, ws]] == k].mean() for g in range(G)]))
        beh["pairs"][f"w{w}"], beh["walk"][f"w{w}"] = row, wrow
    late_acc = np.array([m[:, pair_edges[-2]:].mean() for m in pm])
    beh["pairs_late_per_graph"] = {"mean": float(late_acc.mean()), "min": float(late_acc.min()), "max": float(late_acc.max())}
    late_by_deg = {int(k): beh["pairs"][f"w{W - 1}"][f"deg{k}"] for k in degrees}
    beh["classes_below_half"] = [k for k, v in late_by_deg.items() if v < 0.5]       # each class must be followed,
    beh["precondition_met"] = not beh["classes_below_half"]                          # not only their mean
    beh["uniform_floor"] = {int(k): k / A.shape[1] for k in degrees}                 # mass spread evenly over the words
    # how often each word occurs per pair, in either position (first is uniform; second rises with degree)
    rate = np.stack([(np.bincount(z["pairs_first"].ravel(), minlength=A.shape[1])
                      + np.bincount(z["pairs_second"].ravel(), minlength=A.shape[1])) / z["pairs_first"].size for z in Z])
    beh["occurrences_per_24_pairs"] = {int(k): float(24 * rate[deg == k].mean()) for k in degrees}
    S["behaviour"] = beh

    # ---- spectra
    spec = {}
    for role in ROLES:
        eig_late = np.stack([z[f"{role}/eig_late"] for z in Z])      # (G, L, V, n_late)
        eig_proj = np.stack([z[f"{role}/eig_late_proj"] for z in Z])  # (G, L, V, n_late), readout directions removed
        eig_small = np.stack([z[f"{role}/eig_small"] for z in Z])    # (G, L, W, V, 32)
        t1 = np.stack([z[f"{role}/t1"] for z in Z])                  # (G, L, W, V)
        t2 = np.stack([z[f"{role}/t2"] for z in Z])
        curve = np.stack([z[f"{role}/pr_curve"] for z in Z])         # (G, L, V, len(NS))
        count = np.stack([z[f"{role}/count"] for z in Z])            # (G, W, V)
        r = {"n_late": cfg["N_LATE"][role], "count_late": {int(k): float(count[:, -1][deg == k].mean()) for k in degrees},
             "count_late_min": int(count[:, -1].min()), "layers": {}}
        for li, l in enumerate(layers):
            lam = eig_late[:, li]
            y = np.log(pr(lam))
            tot = lam.astype(np.float64).sum(-1)
            d = {"pr_late": across_graphs(y, deg, rng), "pr_late_by_degree": class_means(y, deg, degrees),
                 "pr_late_proj": across_graphs(np.log(pr(eig_proj[:, li])), deg, rng),
                 "pr_late_proj_by_degree": class_means(np.log(pr(eig_proj[:, li])), deg, degrees),
                 "variance_kept_after_proj": class_means(np.log(eig_proj[:, li].astype(np.float64).sum(-1) / lam.astype(np.float64).sum(-1)), deg, degrees),
                 "pr_moment_late": across_graphs(np.log(t1[:, li, -1] ** 2 / t2[:, li, -1]), deg, rng),
                 "pr_moment_late_by_degree": class_means(np.log(t1[:, li, -1] ** 2 / t2[:, li, -1]), deg, degrees),
                 "totvar_late": across_graphs(np.log(tot), deg, rng), "totvar_late_by_degree": class_means(np.log(tot), deg, degrees),
                 "top1_late_by_degree": class_means(np.log(lam[..., 0].astype(np.float64) / tot), deg, degrees),
                 "pr_curve_by_degree": {str(n): class_means(np.log(curve[:, li, :, j]), deg, degrees) for j, n in enumerate(cfg["NS"])},
                 "windows_n_small": [], "windows_moment": []}
            for w in range(W):
                yw = np.log(pr(eig_small[:, li, w]))
                d["windows_n_small"].append({**across_graphs(yw, deg, rng), "by_degree": class_means(yw, deg, degrees)})
                d["windows_moment"].append(across_graphs(np.log(t1[:, li, w] ** 2 / t2[:, li, w]), deg, rng))
            ys = np.log(pr(eig_small[:, li]))                        # (G, W, V) at n = N_SMALL
            ym = np.log(t1[:, li] ** 2 / t2[:, li])                  # (G, W, V) moment estimate
            d["slope_change_last_minus_first"] = slope_change(ys[:, -1], ys[:, 0], deg, rng)
            d["slope_change_last_minus_first_moment"] = slope_change(ym[:, -1], ym[:, 0], deg, rng)
            if role == "pairs_first":
                d["adjusted_for_occurrence_rate"] = adjusted_slope(y, deg, rate, rng)
            r["layers"][str(l)] = d
        spec[role] = r
    S["spectra"] = spec
    prim = spec["pairs_first"]["layers"][str(cfg["primary_layer"])]["pr_late"]
    S["primary"] = prim
    pl = spec["pairs_first"]["layers"][str(cfg["primary_layer"])]
    verdict, notes = prim.get("verdict", "inconclusive"), []
    if not beh["precondition_met"]:
        verdict = f"inconclusive: degree-{beh['classes_below_half']} words are not followed (p(neighbour) < 0.5 in the last window)"
    elif verdict == "supported":                                     # the two qualifiers fixed in the definition
        ch, adj = pl["slope_change_last_minus_first"], pl["adjusted_for_occurrence_rate"]
        if not ("ci" in ch and ch["ci"][0] > 0):
            notes.append("not shown to depend on context (slope in the last window minus the first, n = 32, doesn't exclude 0)")
        if not ("b_degree_ci" in adj and adj["b_degree_ci"][0] > 0):
            notes.append("not separable from how often the word has occurred (degree coefficient adjusted for occurrence rate doesn't exclude 0)")
        if notes:
            verdict = "degree effect, " + "; ".join(notes)
    S["verdict"] = verdict
    S["primary_qualifiers"] = {"slope_change_last_minus_first": pl["slope_change_last_minus_first"],
                               "adjusted_for_occurrence_rate": pl["adjusted_for_occurrence_rate"],
                               "readout_directions_removed": pl["pr_late_proj"], "moment_estimate": pl["pr_moment_late"]}
    json.dump(S, open(f"{a.out}/summary.json", "w"), indent=1)

    # ---- tables
    def fmt_change(d):
        return "missing" if "change" not in d else f"{d['change']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}] ({d['n_graphs']} graphs)"

    def fmt_adj(d):
        if "b_degree" not in d:
            return "missing"
        return (f"degree coefficient {d['b_degree']:+.4f} [{d['b_degree_ci'][0]:+.4f}, {d['b_degree_ci'][1]:+.4f}] per doubling, "
                f"rate coefficient {d['b_rate']:+.4f} [{d['b_rate_ci'][0]:+.4f}, {d['b_rate_ci'][1]:+.4f}] per doubling")

    def cell(d):
        if "slope" not in d:
            return "missing"
        return (f"{d['ratio_8_over_2']:.3f} [{d['ratio_ci'][0]:.3f}, {d['ratio_ci'][1]:.3f}], "
                f"{d['n_graphs_positive']}/{d['n_graphs']} graphs up, p = {d['perm_p']:.4f}, {d['verdict']}")

    T = [f"# graph-degree-pr tables ({G} graphs, {cfg['model']}, {cfg['dtype']})", "",
         "Generated by `python -m graph.analyze`. Ratios are PR at degree 8 over PR at degree 2, exp(2 x mean slope), with",
         "95% bootstrap intervals over graphs; p is the within-graph label-permutation p-value.", "",
         f"**Verdict (primary readout): {S['verdict']}**", "",
         f"Primary readout, first word of a pair, block {cfg['primary_layer']}, last window, n = {cfg['N_LATE']['pairs_first']}:", "",
         f"- PR ratio 8/2: {cell(prim)}", f"- moment estimate (no cap): {cell(pl['pr_moment_late'])}",
         f"- readout directions of the 24 node tokens removed: {cell(pl['pr_late_proj'])}",
         "- slope in the last window minus the first (n = {}): {}".format(cfg["N_SMALL"], fmt_change(pl["slope_change_last_minus_first"])),
         "- same, moment estimate: {}".format(fmt_change(pl["slope_change_last_minus_first_moment"])),
         "- adjusted for occurrence rate: {}".format(fmt_adj(pl["adjusted_for_occurrence_rate"])),
         "- occurrences per 24 pairs (either position): " + ", ".join(f"degree {k}: {v:.2f}" for k, v in beh["occurrences_per_24_pairs"].items()),
         "", "## Behaviour: p(next token is a neighbour)", "",
         "Floor if the mass were spread evenly over the 24 words: " + ", ".join(f"degree {k}: {v:.2f}" for k, v in beh["uniform_floor"].items()) + ".", "",
         "| window (pairs) | pairs, all | " + " | ".join(f"deg {k}" for k in degrees) + " | "
         + " | ".join(f"coverage deg {k}" for k in degrees) + " | p(newline) after 2nd | walk, all | "
         + " | ".join(f"walk deg {k}" for k in degrees) + " |", "|" + "---|" * (4 + 3 * len(degrees))]
    for w in range(W):
        p, q = beh["pairs"][f"w{w}"], beh["walk"][f"w{w}"]
        T.append(f"| [{pair_edges[w]}, {pair_edges[w + 1]}) | {p['all']:.3f} | " + " | ".join(f"{p[f'deg{k}']:.3f}" for k in degrees)
                 + " | " + " | ".join(f"{p[f'coverage_deg{k}']:.3f}" for k in degrees) + f" | {p['p_newline_after_second']:.3f} | {q['all']:.3f} | "
                 + " | ".join(f"{q[f'deg{k}']:.3f}" for k in degrees) + " |")
    T += ["", "## PR in the last window, by role and layer", "",
          "| role (n) | block | " + " | ".join(f"PR deg {k}" for k in degrees) + " | ratio 8/2 at n | ratio 8/2, moment estimate | ratio 8/2, readout directions removed | total variance ratio 8/2 |",
          "|" + "---|" * (6 + len(degrees))]
    for role in ROLES:
        for l in layers:
            d = spec[role]["layers"][str(l)]
            star = " (primary)" if role == "pairs_first" and l == cfg["primary_layer"] else ""
            T.append(f"| {role} ({spec[role]['n_late']}){star} | {l} | " + " | ".join(f"{d['pr_late_by_degree'][k]:.1f}" for k in degrees)
                     + f" | {cell(d['pr_late'])} | {cell(d['pr_moment_late'])} | {cell(d['pr_late_proj'])} | {cell(d['totvar_late'])} |")
    T += ["", f"## PR by context window at n = {cfg['N_SMALL']}, block {cfg['primary_layer']}", "",
          "| role | window | " + " | ".join(f"PR deg {k}" for k in degrees) + " | ratio 8/2 | nodes missing |", "|" + "---|" * (4 + len(degrees))]
    for role in ROLES:
        e = pair_edges if role != "walk" else walk_edges
        for w, d in enumerate(spec[role]["layers"][str(cfg["primary_layer"])]["windows_n_small"]):
            T.append(f"| {role} | [{e[w]}, {e[w + 1]}) | " + " | ".join(f"{d['by_degree'][k]:.1f}" for k in degrees) + f" | {cell(d)} | {d.get('nodes_missing', 'all')} |")
    T += ["", f"## PR against n in the last window, block {cfg['primary_layer']}", "",
          "| role | n | " + " | ".join(f"PR deg {k}" for k in degrees) + " |", "|" + "---|" * (2 + len(degrees))]
    for role in ROLES:
        d = spec[role]["layers"][str(cfg["primary_layer"])]
        for n in cfg["NS"]:
            T.append(f"| {role} | {n} | " + " | ".join(f"{d['pr_curve_by_degree'][str(n)][k]:.1f}" for k in degrees) + " |")
        T.append(f"| {role} | moment estimate (no cap) | " + " | ".join(f"{d['pr_moment_late_by_degree'][k]:.1f}" for k in degrees) + " |")
    open(f"{a.out}/tables.md", "w").write("\n".join(T) + "\n")
    print("\n".join(T[:8]))


def checks():
    rng = np.random.default_rng(0)
    deg = np.stack([rng.permutation(np.repeat([2, 4, 8], 8)) for _ in range(20)])
    y = 0.1 * np.log2(deg) + 0.05 * rng.standard_normal(deg.shape)          # planted slope 0.1: ratio 8/2 = exp(0.2) = 1.221
    r = across_graphs(y, deg, rng)
    assert abs(r["slope"] - 0.1) < 0.01 and r["verdict"] == "supported" and r["perm_p"] < 0.001, r
    r0 = across_graphs(0.05 * rng.standard_normal(deg.shape), deg, rng)      # no slope
    assert r0["verdict"] == "no effect within the margin" and r0["perm_p"] > 0.01, r0
    assert np.allclose(slopes(3 * np.log2(deg) + 1.0, deg), 3)
    A = np.zeros((3, 3), bool); A[0, 1] = A[1, 0] = A[0, 2] = A[2, 0] = True
    c = coverage(np.array([[0, 0, 0, 1]]), np.array([[1, 1, 2, 0]]), A)
    assert np.allclose(c, [[0, 0.5, 0.5, 0]]), c
    assert abs(pr(np.array([2.0, 2.0, 0.0])) - 2) < 1e-12
    # an effect of occurrence rate alone must not be credited to degree: rate correlates with degree, y depends on rate only
    rate = deg * np.exp(0.5 * rng.standard_normal(deg.shape))
    adj = adjusted_slope(0.2 * np.log2(rate) + 0.02 * rng.standard_normal(deg.shape), deg, rate, rng)
    assert abs(adj["b_rate"] - 0.2) < 0.02 and adj["b_degree_ci"][0] < 0 < adj["b_degree_ci"][1], adj
    ch = slope_change(y, 0.05 * rng.standard_normal(deg.shape), deg, rng)      # slope 0.1 late, 0 early
    assert abs(ch["change"] - 0.1) < 0.02 and ch["ci"][0] > 0, ch
    print("graph.analyze checks pass")


if __name__ == "__main__":
    import sys
    checks() if len(sys.argv) == 1 else main()
