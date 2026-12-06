"""Analysis of hybrid-RHM packs (runs/<experiment>/*.npz written by train.py). Numpy only; runs on the coordinator.

Per run r (one model) and checkpoint t, with x in {sym, attr} and H_x^(h) the exact stage floors (h = 0 no context,
h = L full Bayes; DESIGN.md section 4.1), all pooled over the T positions:
  G_x(t)      = (H_x^(0) - L_x(t)) / (H_x^(0) - H_x^(L))          context-benefit fraction (0 marginal, 1 Bayes)
  r_{x,h}(t)  = (L_x(t) - H_x^(h)) / (H_x^(h-1) - H_x^(h))          stage progress; t_{x,h} = first crossing of 0.5
Probe information fraction for latent x at height h and layer l (DESIGN 4.4), on held-out sequences:
  F_{x,h,l}   = (CE_prior - CE_probe) / (CE_prior - CE_exact);  F_x pools heights: sum of numerators / sum of denominators
  the layer is chosen per checkpoint on the validation split, F reported on the test split; dF_x(t) = F_x(t) - F_x(0).
Crossings use log-linear interpolation between checkpoints (rhm-intervene/analyze.py estimator).
"""
import glob, json, math, os
from collections import defaultdict
import numpy as np


def load(pattern, max_step=None):
    """Returns a list of run dicts: label, cond, arm, tau, grammar, seed, pack file, curves and probe arrays.
    max_step: drop every evaluation and probe point after this step, so all packs share one horizon and any
    crossing after it reads as censored (the budget-cap cutoff of rhm-main, step 281838)."""
    runs = []
    for f in sorted(glob.glob(pattern)):
        z = np.load(f, allow_pickle=False)
        m = json.loads(str(z["meta"]))
        L = m["L"]
        step = z["step"].astype(float)
        loss = z["loss"]                                        # [E, R, T, 3] per position: joint, sym, attr
        pst = z["pstep"].astype(float) if "pstep" in z and len(z["pstep"]) else np.array([])
        ke = step <= max_step if max_step is not None else np.ones(len(step), bool)      # evaluation points kept
        kp = pst <= max_step if max_step is not None else np.ones(len(pst), bool)        # probe points kept
        step, loss, pst = step[ke], loss[ke], pst[kp]
        for j, r in enumerate(m["runs"]):
            fl = np.array(m["floors"][r["cond"]])               # [L+1 contexts, T, 3]
            ref = m["reference_ce"][r["cond"]]
            d = dict(label=r.get("label", f"{r['cond']}:{r['arm']}"), cond=r["cond"], arm=r["arm"],
                     tau=r.get("tau", m["tau"]), grammar=m["grammar"], seed=m["seed"], file=os.path.basename(f),
                     L=L, v=m["v"], m=m["m"], blocks=m["blocks"], step=step,
                     loss=loss[:, j].mean(1),                    # [E, 3] pooled over positions
                     loss_pos=loss[:, j], floors=fl.mean(1),      # [L+1, 3]
                     floors_pos=fl, excess=z["excess"][ke, j], excess_se=z["excess_se"][ke, j],
                     pstep=pst, meta=m)
            for k in ("ce_val", "ce_test", "ce_test2", "spec", "eig", "acf", "ana"):
                if k in z and len(z[k]):
                    d[k] = z[k][kp, j].astype(float)
            d["ref"] = ref
            runs.append(d)
    return runs


PART = {"joint": 0, "sym": 1, "attr": 2}


def G(run, part):
    k = PART[part]
    H0, HL = run["floors"][0, k], run["floors"][-1, k]
    return (H0 - run["loss"][:, k]) / (H0 - HL)


def stage_r(run, part, h):
    k = PART[part]
    return (run["loss"][:, k] - run["floors"][h, k]) / (run["floors"][h - 1, k] - run["floors"][h, k])


def probe_F(run, latent, split="test", heights=None, layer="select"):
    """dict with F [P] (pooled over heights at the selected layer), F_h [P, L] at that layer, F_layers [P, Ly]."""
    L = run["L"]
    ce = run["ce_" + split] if split != "val" else run["ce_val"]
    ce_val = run["ce_val"]
    sl = slice(0, L) if latent == "attr" else slice(L + 2, 2 * L + 2)
    key = "a" if latent == "attr" else "s"
    if f"exact_{key}" not in run["ref"]["test"]:
        return None
    def frac(cearr, refsplit):
        ex = np.array(run["ref"][refsplit][f"exact_{key}"]); pr = np.array(run["ref"][refsplit][f"prior_{key}"])
        hs = list(range(L)) if heights is None else [h - 1 for h in heights]
        num = (pr[hs] - cearr[..., sl][..., hs]).sum(-1)
        den = (pr[hs] - ex[hs]).sum()
        Fh = (pr - cearr[..., sl]) / np.where(np.abs(pr - ex) > 1e-9, pr - ex, np.nan)
        return num / den if den > 1e-9 else num * np.nan, Fh
    Fv, _ = frac(ce_val, "val")                                  # [P, Ly]
    Ft, Fth = frac(ce, "test" if split != "val" else "val")      # [P, Ly], [P, Ly, L]
    if layer == "select":
        li = np.nanargmax(np.where(np.isfinite(Fv), Fv, -np.inf), axis=1)
    else:
        li = np.full(len(Fv), layer)
    P = np.arange(len(Ft))
    return dict(F=Ft[P, li], F_h=Fth[P, li], F_layers=Ft, layer=li)


def heldout_acc(run, split="test"):
    """Held-out-symbol attribute decoding accuracy [P, Ly] (mean of the two directions)."""
    L = run["L"]
    return run["ce_" + split][..., L:L + 2].mean(-1)


def crossing(t, y, th, direction="down"):
    """First crossing of level th by y(t) (down: from above to below), log-linear interpolation in t.
    Returns (t*, censored). Steps t must be > 0 for the interpolation; t = 0 is replaced by 1."""
    t = np.maximum(np.asarray(t, float), 1.0)
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    hit = np.nonzero(y < th if direction == "down" else y > th)[0]
    if len(t) == 0 or len(hit) == 0:
        return (float(t[-1]) if len(t) else np.nan), True
    i = hit[0]
    if i == 0:
        return float(t[0]), False
    frac = (y[i - 1] - th) / (y[i - 1] - y[i])
    return math.exp(math.log(t[i - 1]) + frac * (math.log(t[i]) - math.log(t[i - 1]))), False


def onset_interval(t, mean, lo, hi, frac):
    """PLAN P2 rule on a grammar-mean curve with pointwise 95% interval [lo, hi]: x_max = largest mean; returns
    (last checkpoint with interval including 0 or mean < frac x_max before the rise, first later checkpoint with mean
    >= frac x_max and interval excluding 0)."""
    xmax = np.nanmax(mean)
    good = (mean >= frac * xmax) & (lo > 0)
    idx = np.nonzero(good)[0]
    if len(idx) == 0:
        return (np.nan, np.nan)
    # first index after which it stays good is not required by the rule; use the first good checkpoint
    i = idx[0]
    return (float(t[i - 1]) if i > 0 else np.nan, float(t[i]))


def boot_by_grammar(values, grammars, n_boot=10000, seed=0, stat=np.nanmean):
    """Percentile 95% interval of stat(values) resampling grammar draws with replacement (all seeds of a draw kept
    together). values [n_runs] (or [n_runs, ...]); grammars [n_runs]."""
    rng = np.random.default_rng(seed)
    gs = np.unique(grammars)
    groups = [np.nonzero(grammars == g)[0] for g in gs]
    est = stat(values, axis=0)
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(len(gs), size=len(gs))
        idx = np.concatenate([groups[k] for k in pick])
        bs.append(stat(values[idx], axis=0))
    bs = np.array(bs)
    return est, np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0), bs


# ----------------------------------------------------------------------------------------------- per-run summaries

def rel_cross(t, y, frac, base0=False):
    """First upward crossing of frac x max(y) (relative rule). y should start near or below 0."""
    ymax = np.nanmax(y)
    if not np.isfinite(ymax) or ymax <= 0:
        return np.nan, True
    return crossing(t, y, frac * ymax, "up")


def summarize(run):
    """Times (in steps) of every per-run event used by Q1-Q3. NaN where undefined; censored flags alongside."""
    t, L = run["step"], run["L"]
    out, cens = {}, {}
    for part in ("sym", "attr"):
        if run["floors"][0, PART[part]] - run["floors"][-1, PART[part]] < 1e-3:   # no context benefit (e.g. plain attr)
            continue
        g = G(run, part)
        for f in (0.1, 0.5):
            out[f"G_{part}_rel{f}"], cens[f"G_{part}_rel{f}"] = rel_cross(t, g, f)
            out[f"G_{part}_abs{f}"], cens[f"G_{part}_abs{f}"] = crossing(t, g, f, "up")
        for h in range(1, L + 1):
            out[f"t_{part}_{h}"], cens[f"t_{part}_{h}"] = crossing(t, stage_r(run, part, h), 0.5, "down")
    if "ce_test" in run:
        for lat in ("sym", "attr"):
            pf = probe_F(run, lat)
            if pf is None or not np.all(np.isfinite(pf["F"][:1])):
                continue
            dF = pf["F"] - pf["F"][0]
            for f in (0.1, 0.5):
                out[f"F_{lat}_rel{f}"], cens[f"F_{lat}_rel{f}"] = rel_cross(run["pstep"], dF, f)
            for lv in (0.05, 0.25):
                out[f"F_{lat}_abs{lv}"], cens[f"F_{lat}_abs{lv}"] = crossing(run["pstep"], dF, lv, "up")
            out[f"F_{lat}_max"] = float(np.nanmax(dF)); cens[f"F_{lat}_max"] = False
            out[f"F_{lat}_init"] = float(pf["F"][0]); cens[f"F_{lat}_init"] = False
            for lv in (0.25, 0.5):                                 # absolute F (DESIGN 11.6); step 0 counts as 1
                out[f"F_{lat}_absF{lv}"], cens[f"F_{lat}_absF{lv}"] = crossing(run["pstep"], pf["F"], lv, "up")
    return out, cens


def order_contrast(runs, key_sym, key_attr, n_boot=10000):
    """D = mean over runs of log10 t_sym - log10 t_attr (positive: attribute first), paired bootstrap over grammar
    draws. Returns dict with estimate, CI, the DESIGN section 6 verdict, and the censored-resample fraction."""
    S = [summarize(r) for r in runs]
    ts = np.array([s[0].get(key_sym, np.nan) for s in S]); ta = np.array([s[0].get(key_attr, np.nan) for s in S])
    cs = np.array([s[1].get(key_sym, True) for s in S]); ca = np.array([s[1].get(key_attr, True) for s in S])
    D = np.where(cs | ca, np.nan, np.log10(ts) - np.log10(ta))
    g = np.array([r["grammar"] for r in runs])
    est, lo, hi, bs = boot_by_grammar(D, g, n_boot)
    cens_frac = float(np.mean(cs | ca))
    if cens_frac > 0.05:
        verdict = "inconclusive (censored)"
    elif lo > 0.1:
        verdict = "attribute first"
    elif hi < -0.1:
        verdict = "symbol first"
    elif lo >= -0.1 and hi <= 0.1:
        verdict = "simultaneous within resolution"
    else:
        verdict = "unresolved"
    return dict(D=est, lo=lo, hi=hi, verdict=verdict, censored=cens_frac, n=len(runs),
                per_run=D.tolist(), t_sym=ts.tolist(), t_attr=ta.tolist())


def speedup(runsA, runsX, part, hs, n_boot=10000):
    """Paired speedup S = exp(mean_h ln(t^A_h / t^X_h)) per (grammar, seed) pair, bootstrap over grammar draws."""
    key = lambda r: (r["grammar"], r["seed"])
    A = {key(r): summarize(r) for r in runsA}; X = {key(r): summarize(r) for r in runsX}
    ks = sorted(set(A) & set(X))
    logS, cens = [], []
    for k in ks:
        ta = np.array([A[k][0].get(f"t_{part}_{h}", np.nan) for h in hs])
        tx = np.array([X[k][0].get(f"t_{part}_{h}", np.nan) for h in hs])
        c = any(A[k][1].get(f"t_{part}_{h}", True) or X[k][1].get(f"t_{part}_{h}", True) for h in hs)
        logS.append(np.nan if c else np.mean(np.log(ta / tx))); cens.append(c)
    logS = np.array(logS); g = np.array([k[0] for k in ks])
    est, lo, hi, _ = boot_by_grammar(logS, g, n_boot)
    return dict(S=float(np.exp(est)), lo=float(np.exp(lo)), hi=float(np.exp(hi)), censored=float(np.mean(cens)),
                n=len(ks), per_pair=np.exp(logS).tolist())


def q3_verdict(sX, controls):
    """DESIGN section 6 table for one arm: sX = speedup(A, X), controls = list of speedup(control, X)."""
    if sX["censored"] > 0.05 or any(c["censored"] > 0.05 for c in controls):
        return "inconclusive (censored)"
    if sX["lo"] > 1.25 and all(c["lo"] > 1.25 for c in controls):
        return "accelerates, specific to the supplied latent"
    if sX["lo"] > 1.25:
        return "speedup not specific to the supplied latent"
    if sX["hi"] < 0.8:
        return "slows"
    if sX["lo"] >= 0.8 and sX["hi"] <= 1.25:
        return "no measurable effect"
    return "inconclusive"
