"""Summaries, intervals and onset intervals from the per-checkpoint files of run_ckpts.py (numpy only).

Behaviour (per group g in repeat, random_nonrepeat, ident_target; one row per document):
    acc_g(t)  = mean over documents of [rank of target = 0]
    lp_g(t)   = mean target log-probability (nats); gain_g(t) = lp_g(t) - lp_g(step 0)
    paired differences repeat - random_nonrepeat and repeat - ident_target of acc and lp.
All are means of per-document values, so one document-clustered bootstrap (10 000 resamples of documents, the same
resamples at every checkpoint and for every quantity) gives percentile 95% intervals for all of them.

Onset rule (PLAN.md P2, applied identically to every series): x_max = largest checkpoint mean. A checkpoint is
"up" at fraction f when its mean >= f * x_max and its interval excludes 0. The interval is
(last checkpoint that is not up, the checkpoint after it); f = 0.1 gives the onset interval and f = 0.5 the
half-rise interval. If a series is up at some earlier checkpoint and falls back, the first up checkpoint is
reported too (key `first_up`).

Primary behavioural series, fixed before the run: the accuracy difference repeat - ident_target. Primary window for
the spectral change: its half-rise interval (amended before the full run on the reviewer's point that the 0.1 onset
can fire on n-gram learning, which already separates repeated trigrams from identical-target controls); the onset
interval and onset-start-to-half-rise-end are secondary. Every window's change is also given over the two adjacent
windows of equal checkpoint count, and as an excess over them (placebo for background drift).

Secondary control, when the manifest has it: the first occurrence of the event's trigram in the same document
(`first`), on the documents where it exists, for behaviour and spectra of all four groups on those documents.

Spectra (per checkpoint, site, group; replicate 0 is the full sample, 1..32 the jackknife replicates): estimates
with jackknife intervals, absolute differences repeat - x and relative differences (repeat - x) / x for
x in {random_nonrepeat, ident_target}, each computed per replicate so the document pairing is kept. Reported as P3
asks: the interval at every checkpoint; the largest |relative difference| over training (a maximum over 154
checkpoints, so selected); and the change of the relative difference across the behavioural onset interval
(t_a, t_b) and half-rise interval, rel(t_b) - rel(t_a), with its jackknife interval (blocks are the same documents
at every checkpoint, so the jackknife applies to the difference directly).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from spectra import STATS, jackknife_interval

GROUPS = ["repeat", "random_nonrepeat", "ident_target"]
CONTRASTS = [("repeat", "random_nonrepeat"), ("repeat", "ident_target")]


def onset(steps, mean, lo, hi, f):
    xmax = float(np.max(mean))
    up = (mean >= f * xmax) & ((lo > 0) | (hi < 0)) if xmax > 0 else np.zeros(len(mean), bool)
    if not up.any():
        return dict(x_max=xmax, interval=None, first_up=None)
    not_up = np.where(~up)[0]
    if len(not_up) == 0:
        iv = (None, int(steps[0]))
    elif not_up[-1] == len(steps) - 1:
        iv = None  # not up at the last checkpoint
    else:
        iv = (int(steps[not_up[-1]]), int(steps[not_up[-1] + 1]))
    return dict(x_max=xmax, interval=iv, first_up=int(steps[np.argmax(up)]))


def bootstrap(X, n_boot, seed, chunk=250):
    """X: (Q, N) per-document values. Returns means (Q,) and percentile 95% intervals (Q, 2)."""
    Q, N = X.shape
    rng = np.random.default_rng(seed)
    Xf = X.astype(np.float64)
    reps = np.empty((n_boot, Q), dtype=np.float32)
    for r0 in range(0, n_boot, chunk):
        idx = rng.integers(0, N, size=(min(chunk, n_boot - r0), N))
        W = np.stack([np.bincount(row, minlength=N) for row in idx]).astype(np.float64)
        reps[r0:r0 + len(W)] = W @ Xf.T / N
    return Xf.mean(1), np.percentile(reps, [2.5, 97.5], axis=0).T


def spectral_contrasts(stats, steps, windows, groups=GROUPS, contrasts=CONTRASTS):
    """Relative/absolute paired contrasts, their maximum over training and change across windows (see docstring).

    For each window (t_a, t_b) = (steps[ka], steps[kb]) the change D = rel(t_b) - rel(t_a) is also computed over the
    adjacent windows with the same number of checkpoint gaps, (ka - g, ka) and (kb, kb + g), g = kb - ka, as a
    placebo for background drift; `excess` = D - mean(D over the adjacent windows that exist), per replicate.
    """
    contr, maxrel, did = {}, {}, {}
    T = len(steps)

    def change(d, ka, kb):
        dd = d[kb] - d[ka]                                             # (S, B+1, 6)
        return dd

    def interval(dd):
        e, _, l, h = jackknife_interval(dd[:, 0], dd[:, 1:], axis=-2)
        return dict(est=e, lo=l, hi=h)

    for a, b in contrasts:
        ia, ib = groups.index(a), groups.index(b)
        sa, sb = stats[:, :, ia], stats[:, :, ib]                     # (T, S, B+1, 6)
        for kind, d in (("abs", sa - sb), ("rel", (sa - sb) / sb)):
            e, s_, l_, h_ = jackknife_interval(d[..., 0, :], d[..., 1:, :], axis=-2)   # (T, S, 6)
            contr[f"{kind}/{a}-{b}"] = dict(est=e, lo=l_, hi=h_)
            if kind == "rel":
                k = np.argmax(np.abs(e), axis=0)                       # (S, 6)
                maxrel[f"{a}-{b}"] = dict(step=steps[k], est=np.take_along_axis(e, k[None], 0)[0],
                                          lo=np.take_along_axis(l_, k[None], 0)[0],
                                          hi=np.take_along_axis(h_, k[None], 0)[0])
                for wn, (ta, tb) in windows.items():
                    ka, kb = int(np.where(steps == ta)[0][0]), int(np.where(steps == tb)[0][0])
                    D = change(d, ka, kb)
                    did[f"{a}-{b}/{wn}"] = dict(window=(ta, tb), **interval(D))
                    g = kb - ka
                    adj = [(ka - g, ka)] if ka - g >= 0 else []
                    adj += [(kb, kb + g)] if kb + g < T else []
                    for j, (xa, xb) in enumerate(adj):
                        did[f"{a}-{b}/{wn}/adjacent_{'before' if xb == ka else 'after'}"] = dict(
                            window=(int(steps[xa]), int(steps[xb])), **interval(change(d, xa, xb)))
                    if adj:
                        excess = D - np.mean([change(d, xa, xb) for xa, xb in adj], axis=0)
                        did[f"{a}-{b}/{wn}/excess"] = dict(window=(ta, tb), **interval(excess))
    # how much each group's own statistic moves across the same windows, relative: (θ(t_b) - θ(t_a)) / θ(t_a)
    for g_, gn in enumerate(groups):
        for wn, (ta, tb) in windows.items():
            ka, kb = int(np.where(steps == ta)[0][0]), int(np.where(steps == tb)[0][0])
            ch = (stats[kb, :, g_] - stats[ka, :, g_]) / stats[ka, :, g_]      # (S, B+1, 6)
            did[f"own_change/{gn}/{wn}"] = dict(window=(ta, tb), **interval(ch))
    return contr, maxrel, did


def analyze(run_dir, tag, n_boot, seed, manifest=None):
    files = sorted(glob.glob(os.path.join(run_dir, "step*.npz")))
    steps = np.array([int(os.path.basename(f)[4:10]) for f in files])
    order = np.argsort(steps)
    steps, files = steps[order], [files[i] for i in order]
    lp, top1, stats, stats_sd, eigs, prn, infos = [], [], [], [], [], {}, []
    flp, ftop1, stats_fo = [], [], []
    for s, f in zip(steps, files):
        z = np.load(f)
        lp.append(z[f"{tag}/logprob"]); top1.append(z[f"{tag}/rank"] == 0)
        stats.append(z[f"{tag}/stats"]); eigs.append(z[f"{tag}/eigs"])
        if f"{tag}/stats_samedoc" in z:
            stats_sd.append(z[f"{tag}/stats_samedoc"])
        if f"{tag}/stats_firstocc" in z:
            stats_fo.append(z[f"{tag}/stats_firstocc"])
            flp.append(z[f"{tag}/first_logprob"]); ftop1.append(z[f"{tag}/first_rank"] == 0)
        if f"{tag}/pr_vs_n" in z:
            prn[int(s)] = z[f"{tag}/pr_vs_n"]
        infos.append(json.loads(str(z["info"])))
    lp, top1 = np.stack(lp), np.stack(top1).astype(np.float64)    # (T, G, N)
    stats, eigs = np.stack(stats), np.stack(eigs)                   # (T, S, G, B+1, 6), (T, S, G, d)
    T, G, N = lp.shape
    sites = infos[0]["sites"]

    # ---- behaviour: build the per-document rows of every reported mean, bootstrap them together
    rows, names = [], []
    def add(name, x):
        rows.append(x); names.append(name)
    for g, gn in enumerate(GROUPS):
        add(f"acc/{gn}", top1[:, g]); add(f"lp/{gn}", lp[:, g]); add(f"gain/{gn}", lp[:, g] - lp[:1, g])
    for a, b in CONTRASTS:
        ia, ib = GROUPS.index(a), GROUPS.index(b)
        add(f"acc/{a}-{b}", top1[:, ia] - top1[:, ib]); add(f"lp/{a}-{b}", lp[:, ia] - lp[:, ib])
    X = np.concatenate(rows)                                          # (len(names) * T, N)
    mean, ci = bootstrap(X, n_boot, seed)
    beh = {n: dict(mean=mean[k * T:(k + 1) * T], lo=ci[k * T:(k + 1) * T, 0], hi=ci[k * T:(k + 1) * T, 1])
           for k, n in enumerate(names)}
    onsets = {}
    for n, v in beh.items():
        if n.startswith("lp/") and "-" not in n:
            continue  # raw log-probabilities are negative; the rule is applied to their gain from step 0
        onsets[n] = {f"f{f}": onset(steps, v["mean"], v["lo"], v["hi"], f) for f in (0.1, 0.5)}
    prim = onsets["acc/repeat-ident_target"]

    # ---- spectra
    est, se, lo, hi = jackknife_interval(stats[..., 0, :], stats[..., 1:, :], axis=-2)  # (T, S, G, 6)
    spec = dict(est=est, lo=lo, hi=hi)
    windows = {}
    if prim["f0.1"]["interval"] and prim["f0.1"]["interval"][0] is not None:
        windows["onset"] = prim["f0.1"]["interval"]
    if prim["f0.5"]["interval"] and prim["f0.5"]["interval"][0] is not None:
        windows["half_rise"] = prim["f0.5"]["interval"]
    if "onset" in windows and "half_rise" in windows:
        windows["onset_start_to_half_rise_end"] = (windows["onset"][0], windows["half_rise"][1])
    contr, maxrel, did = spectral_contrasts(stats, steps, windows)

    # ---- sensitivity subsets fixed before the full run (secondary): same-document identical-target controls
    # only, and events that are not token runs (a == b or b == c in the repeated trigram)
    subsets = {}
    if manifest is not None:
        m = np.load(manifest)
        tk, tg = m["tokens"][0].astype(np.int64), m["targets"][0]
        masks = {"samedoc": ~m["ident_other_doc"],
                 "no_runs": ~((tk[:, -2] == tk[:, -1]) | (tk[:, -1] == tg))}
        for sn, msk in masks.items():
            sub_names = ["acc/repeat-ident_target", "lp/repeat-ident_target", "acc/repeat-random_nonrepeat",
                         "lp/repeat-random_nonrepeat"]
            Xs = np.concatenate([np.stack([(top1 if n.startswith("acc") else lp)[t, 0, msk]
                                           - (top1 if n.startswith("acc") else lp)[t, GROUPS.index(n.split("-")[1]), msk]
                                           for t in range(T)]) for n in sub_names])
            mu, ci_s = bootstrap(Xs, n_boot, seed)
            sb = {n: dict(mean=mu[k * T:(k + 1) * T], lo=ci_s[k * T:(k + 1) * T, 0], hi=ci_s[k * T:(k + 1) * T, 1])
                  for k, n in enumerate(sub_names)}
            subsets[sn] = dict(n=int(msk.sum()), beh=sb,
                               onsets={n: {f"f{f}": onset(steps, v["mean"], v["lo"], v["hi"], f) for f in (0.1, 0.5)}
                                       for n, v in sb.items()})
    # ---- first-occurrence control (secondary, fixed before the full run): documents where it exists
    if stats_fo and manifest is not None and len(stats_fo) == T:
        fa = np.load(manifest)["first_avail"]
        flp, ftop1 = np.stack(flp), np.stack(ftop1).astype(np.float64)        # (T, n_first)
        rows_f = {"acc/first": ftop1, "lp/first": flp, "acc/repeat-first": top1[:, 0, fa] - ftop1,
                  "lp/repeat-first": lp[:, 0, fa] - flp,
                  "acc/repeat-ident_target": top1[:, 0, fa] - top1[:, 2, fa],
                  "acc/first-ident_target": ftop1 - top1[:, 2, fa]}
        mu, ci_f = bootstrap(np.concatenate(list(rows_f.values())), n_boot, seed)
        bf = {n: dict(mean=mu[k * T:(k + 1) * T], lo=ci_f[k * T:(k + 1) * T, 0], hi=ci_f[k * T:(k + 1) * T, 1])
              for k, n in enumerate(rows_f)}
        G4 = GROUPS + ["first"]
        c4, m4, d4 = spectral_contrasts(np.stack(stats_fo), steps, windows, G4,
                                        CONTRASTS + [("repeat", "first"), ("first", "ident_target")])
        est4, _, lo4, hi4 = jackknife_interval(np.stack(stats_fo)[..., 0, :], np.stack(stats_fo)[..., 1:, :], axis=-2)
        subsets["firstocc"] = dict(n=int(fa.sum()), beh=bf, spec=dict(est=est4, lo=lo4, hi=hi4),
                                   onsets={n: {f"f{f}": onset(steps, v["mean"], v["lo"], v["hi"], f) for f in (0.1, 0.5)}
                                           for n, v in bf.items() if n != "lp/first"},
                                   contr=c4, maxrel=m4, did=d4)
    if stats_sd:
        c2, m2, d2 = spectral_contrasts(np.stack(stats_sd), steps, windows)
        subsets.setdefault("samedoc", {}).update(contr=c2, maxrel=m2, did=d2)
    return dict(steps=steps, sites=sites, N=N, beh=beh, onsets=onsets, spec=spec, contr=contr, maxrel=maxrel,
                did=did, windows=windows, eigs=eigs, prn=prn, infos=infos, subsets=subsets)


def flatten(prefix, d, out):
    for k, v in d.items():
        key = f"{prefix}/{k}" if prefix else k
        if isinstance(v, dict):
            flatten(key, v, out)
        elif isinstance(v, np.ndarray):
            out[key] = v


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--tags", nargs="+", required=True, help="manifest names, e.g. L96 L512")
    ap.add_argument("--out", required=True, help="output folder for summary files")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest_dir", help="folder with <tag>.npz manifests, for the sensitivity subsets")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for tag in a.tags:
        man = os.path.join(a.manifest_dir, f"{tag}.npz") if a.manifest_dir else None
        r = analyze(a.run_dir, tag, a.n_boot, a.seed, man)
        arrs = dict(steps=r["steps"], sites=np.array(r["sites"]), stats_names=np.array(STATS),
                    groups=np.array(GROUPS))
        flatten("beh", r["beh"], arrs); flatten("spec", r["spec"], arrs); flatten("contr", r["contr"], arrs)
        flatten("maxrel", r["maxrel"], arrs); flatten("did", r["did"], arrs)
        arrs["eigs_full"] = r["eigs"].astype(np.float32)
        for sn, sv in r["subsets"].items():
            flatten(f"sub/{sn}", {k: v for k, v in sv.items() if k in ("beh", "contr", "maxrel", "did", "spec")}, arrs)
        for s, v in r["prn"].items():
            arrs[f"pr_vs_n/step{s}"] = v
        np.savez_compressed(os.path.join(a.out, f"summary_{tag}.npz"), **arrs)
        site_i = {s: i for i, s in enumerate(r["sites"])}
        report = dict(tag=tag, N_docs=r["N"], n_checkpoints=len(r["steps"]), n_boot=a.n_boot,
                      primary=dict(behaviour="acc/repeat-ident_target", window="half_rise", site="ln_final",
                                   contrast="repeat-ident_target", statistic="pr", margin=0.05),
                      onsets=r["onsets"], windows=r["windows"],
                      maxrel={c: {s: {st: dict(step=int(v["step"][i, j]), est=float(v["est"][i, j]),
                                                lo=float(v["lo"][i, j]), hi=float(v["hi"][i, j]))
                                      for j, st in enumerate(STATS)} for s, i in site_i.items()}
                              for c, v in r["maxrel"].items()},
                      did={c: dict(window=v["window"], **{s: {st: dict(est=float(v["est"][i, j]), lo=float(v["lo"][i, j]),
                                                                       hi=float(v["hi"][i, j]))
                                                              for j, st in enumerate(STATS)} for s, i in site_i.items()})
                           for c, v in r["did"].items()},
                      subsets={sn: dict(n=sv.get("n"), onsets=sv.get("onsets"),
                                        did={c: dict(window=v["window"], **{s: {st: dict(est=float(v["est"][i, j]),
                                                 lo=float(v["lo"][i, j]), hi=float(v["hi"][i, j]))
                                                 for j, st in enumerate(STATS)} for s, i in site_i.items()})
                                             for c, v in sv.get("did", {}).items()})
                               for sn, sv in r["subsets"].items()},
                      checks={str(i["revision"]): i["checks"] for i in r["infos"] if "checks" in i},
                      revisions={i["revision"]: i["commit"] for i in r["infos"]})
        json.dump(jsonable(report), open(os.path.join(a.out, f"summary_{tag}.json"), "w"), indent=1)
        print(tag, json.dumps(jsonable(dict(onsets=report["onsets"], windows=report["windows"])), indent=1))


if __name__ == "__main__":
    main()
