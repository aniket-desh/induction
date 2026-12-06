"""Reduce per-checkpoint outputs of `run.py` to small summary files (runs on the GPU worker; needs a few GB of RAM).

    python -m pythia.analyze --run runs/X --manifest MANIFEST_DIR --out SUMMARY_DIR [--n_primary 8192 --n_other 1024]

Inference (PLAN.md P2, P3):
  * Behaviour and patch effects: paired bootstrap over families, B = 10 000 resamples, 95% percentile intervals.
    The same resample indices are used at every checkpoint, so a difference between checkpoints is also paired.
  * Spectra: delete-one-block jackknife over 32 blocks of families (from run.py), estimate +- 1.96 SE.
  * Onset rule, identical for every measurement: with x_max the largest checkpoint mean and p the peak checkpoint,
    crit(t) = mean(t) >= f * x_max and the 95% interval excludes 0; the interval is (last checkpoint before p where
    crit fails, first later checkpoint), i.e. the start of the run of passing checkpoints that ends at the peak.
    f = 0.1 gives the onset, f = 0.5 the half-rise. A measurement whose extreme is negative is sign-flipped first.
    Two-way accuracy is measured from its chance level 0.5 (its natural zero) before the rule is applied.

Outputs in --out:
  revisions.json                 step -> Hub commit hash
  behaviour.npz                  'mean','lo','hi' (n_steps, n_cells, n_stats); 'stats', 'cells', 'steps';
                                 (bootstrap replicates of the key stats go to --boot_out/behaviour_boot.npz)
  patch.npz                      per primary cell '<cell>/<split>' (n_steps, kind, layer, comp, [mean, lo, hi]),
                                 comps [match, control, norepeat, match-control, match-norepeat]; 'lstar'
  spectra.npz                    primary cells: '<cell>' (n_steps, site, comp, stat, [est, se, lo, hi]) with comps
                                 [match, control, norepeat, m-c, m-n, rel m-c, rel m-n]; '<cell>/samplesize'
                                 (n_steps, site, cond, stat, 4) at 1/8, 1/4, 1/2, all families; '<cell>/pr_unb';
                                 '<cell>/rel_change_since_step0' (n_steps, site, [rel m-c, rel m-n], [pr, erank], 4)
  spectra_other.npz              other cells: '<cell>' (n_steps, site, comp, [pr, erank, totvar], [est, se])
  onsets.json                    onset and half-rise intervals; spectral 'flatness' numbers (max |rel diff|,
                                 envelope, difference in differences across I's onset and half-rise intervals);
                                 'primary_rank_readout' (the readout fixed in the definition)
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import prompts as P
from .common import STATS, jackknife

NB = 10_000
CONDS = ["match", "control", "norepeat"]
BEH_STATS = (["D_match", "D_control", "D_norepeat", "I", "I_norepeat"]
             + [f"{k}_{c}" for k in ("acc1", "acc2", "lpS", "lpE", "rankS") for c in CONDS])
KEY_STATS = ["D_match", "D_control", "D_norepeat", "I", "I_norepeat", "acc1_match", "acc1_control", "acc2_match", "acc2_control"]
SPEC_COMPS = ["match", "control", "norepeat", "m-c", "m-n", "rel m-c", "rel m-n"]
PATCH_COMPS = ["match", "control", "norepeat", "m-c", "m-n"]
Z_BONF2 = 2.2414     # two-sided 95% with a Bonferroni correction over two tests (normal quantile 0.9875)
MARGIN = 0.02        # relative-PR margin for "marginal rank distinguishes induction" (fixed in the definition)


def boot_weights(F: int, seed: int = 0) -> np.ndarray:
    """(NB, F) resample counts / F, float32, so that W @ x is the bootstrap mean of x."""
    rng = np.random.default_rng([seed, F])
    W = np.zeros((NB, F), np.float32)
    for b in range(NB):
        W[b] = np.bincount(rng.integers(0, F, F), minlength=F)
    return W / F


def interval(boot: np.ndarray, point: np.ndarray):
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return np.stack([point, lo, hi], -1)


def onset(steps, mean, lo, hi, frac):
    """Onset interval (PLAN.md P2) or None. See module docstring."""
    mean, lo, hi = map(np.asarray, (mean, lo, hi))
    if -mean.min() > mean.max():
        mean, lo, hi = -mean, -hi, -lo
    p = int(np.argmax(mean))
    xmax = mean[p]
    crit = (mean >= frac * xmax) & ((lo > 0) | (hi < 0))
    if xmax <= 0 or not crit[p]:
        return None
    j = p
    while j > 0 and crit[j - 1]:
        j -= 1
    return [int(steps[j - 1]) if j > 0 else None, int(steps[j])]


def family_stats(read: dict, tok: np.ndarray) -> np.ndarray:
    """(F, n_stats) per-family behaviour statistics in BEH_STATS order."""
    m = read["logit_C"] - read["logit_B"]
    S = np.tile([1, 2], 3)                                 # B, C column in tok per prompt
    tS = tok[:, S]                                         # (F, 6)
    acc1 = (read["top1"] == tS).astype(float)
    acc2 = np.where(S == 1, (m < 0) + 0.5 * (m == 0), (m > 0) + 0.5 * (m == 0)).astype(float)
    lpS = np.where(S == 1, read["lp_B"], read["lp_C"])
    pair = lambda x: x.reshape(len(x), 3, 2).mean(-1)       # mean over the B and C prompts of a condition
    cols = []
    D = [m[:, 2 * i + 1] - m[:, 2 * i] for i in range(3)]
    cols += D + [D[0] - D[1], D[0] - D[2]]
    for x in (acc1, acc2, lpS, read["lp_E"], read["rank_S"].astype(float)):
        cols += list(pair(x).T)
    return np.stack(cols, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_primary", type=int, default=8192)
    ap.add_argument("--n_other", type=int, default=1024)
    ap.add_argument("--boot_out", default=None, help="where to write bootstrap replicates (large; a data folder)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cells, fams, meta = P.load_manifest(a.manifest)
    pool = np.load(os.path.join(a.manifest, "pool.npz"))
    counts = pool["counts"]
    steps = sorted(int(d[4:]) for d in os.listdir(a.run) if d.startswith("step") and os.path.exists(f"{a.run}/{d}/DONE"))
    info = {s: json.load(open(f"{a.run}/step{s}/info.json")) for s in steps}
    json.dump({s: info[s]["commit"] if info[s].get("commit") else {k: info[s].get(k) for k in ("path", "weights_sha256")}
               for s in steps}, open(f"{a.out}/revisions.json", "w"), indent=1)
    sites = info[steps[0]]["sites"]
    L = len(sites) - 2
    have = np.load(f"{a.run}/step{steps[0]}/behaviour.npz")
    cells = [c for c in cells if f"{c.name}/logit_B" in have.files]
    nF = lambda c: min(c.n, a.n_primary if c.name in P.PRIMARY else a.n_other)
    prim = [c for c in cells if c.name in P.PRIMARY]
    Ws = {}
    W = lambda F: Ws.setdefault(F, boot_weights(F))

    # ---------------- behaviour
    beh = np.zeros((len(steps), len(cells), len(BEH_STATS) + 2, 3), np.float32)
    boots = {c.name: np.zeros((NB, len(steps), len(KEY_STATS)), np.float32) for c in prim}
    kidx = [BEH_STATS.index(k) for k in KEY_STATS]
    for si, s in enumerate(steps):
        z = np.load(f"{a.run}/step{s}/behaviour.npz")
        for cj, c in enumerate(cells):
            F = nF(c)
            tok = fams[c.name]["tok"][:F].astype(np.int64)
            read = {k.split("/")[1]: z[k] for k in z.files if k.startswith(c.name + "/")}
            X = family_stats(read, tok)
            Wc = W(F)
            bm = Wc @ X                                                       # (NB, n_stats)
            beh[si, cj, :len(BEH_STATS)] = interval(bm, X.mean(0))
            # frequency split check: I among families where C is the more frequent token, and where B is
            cf = (counts[tok[:, 2]] > counts[tok[:, 1]]).astype(np.float32)
            for j, mask in enumerate((cf, 1 - cf)):
                num, den = Wc @ (X[:, 3] * mask), Wc @ mask
                beh[si, cj, len(BEH_STATS) + j] = interval(num / den, np.array((X[:, 3] * mask).sum() / mask.sum()))
            if c.name in boots:
                boots[c.name][:, si] = bm[:, kidx]
    stat_names = BEH_STATS + ["I_Cmorefreq", "I_Bmorefreq"]
    np.savez_compressed(f"{a.out}/behaviour.npz", mean=beh[..., 0], lo=beh[..., 1], hi=beh[..., 2],
                        stats=np.array(stat_names), cells=np.array([c.name for c in cells]), steps=np.array(steps))
    if a.boot_out:
        os.makedirs(a.boot_out, exist_ok=True)
        np.savez(f"{a.boot_out}/behaviour_boot.npz", key_stats=np.array(KEY_STATS), steps=np.array(steps),
                 **{f"boot_{k}": v for k, v in boots.items()})

    onsets = {"rule": "see analyze.py docstring", "behaviour": {}, "patch": {}, "spectra": {}, "copying_criterion": {}}
    for cj, c in enumerate(cells):
        # copying (fixed in the definitions): I's interval excludes 0 from some checkpoint to the last one, and its
        # mean at the last checkpoint exceeds 1 logit
        mlh = beh[:, cj, stat_names.index("I")]
        pos = mlh[:, 1] > 0
        t0 = None
        for i in range(len(steps) - 1, -1, -1):
            if not pos[i]:
                break
            t0 = int(steps[i])
        onsets["copying_criterion"][c.name] = {"excludes_0_from_step": t0, "last_mean": float(mlh[-1, 0]),
                                               "last_step": int(steps[-1]),
                                               "passes": bool(t0 is not None and mlh[-1, 0] > 1.0)}
    for cj, c in enumerate(cells):
        for k in ("I", "D_match", "D_control", "I_norepeat", "acc1_match", "acc2_match", "acc1_control"):
            j = stat_names.index(k)
            mlh = beh[:, cj, j] - (0.5 if k.startswith("acc2") else 0.0)    # two-way accuracy: measured from chance
            onsets["behaviour"][f"{c.name}/{k}"] = {f: onset(steps, mlh[:, 0], mlh[:, 1], mlh[:, 2], fr)
                                                   for f, fr in (("onset", 0.1), ("half", 0.5))}

    # ---------------- patching (primary cells)
    pat_out = {}
    lstar = {}
    for c in prim:
        F = nF(c)
        sel, ev = P.split(F)
        npatch = info[steps[0]].get("n_patch") or F                 # families patched (the first n_patch)
        ev = slice(ev.start, min(F, npatch))
        res = {k: np.full((len(steps), 3, L + 1, len(PATCH_COMPS), 3), np.nan, np.float32) for k in ("select", "eval")}
        for si, s in enumerate(steps):
            zp = np.load(f"{a.run}/step{s}/patch.npz")
            if c.name not in zp.files:                                         # not a patching checkpoint
                continue
            e = zp[c.name]                                                     # (F, 6, 3, L+1)
            pc = e.reshape(F, 3, 2, 3, L + 1).mean(2)                         # (F, cond, kind, layer)
            X = np.concatenate([pc, (pc[:, 0] - pc[:, 1])[:, None], (pc[:, 0] - pc[:, 2])[:, None]], 1)  # (F, comp, kind, layer)
            X = np.nan_to_num(X.transpose(0, 2, 3, 1))                        # (F, kind, layer, comp); edge at L is 0
            for name, sl in (("select", sel), ("eval", ev)):
                Xs = X[sl].reshape(sl.stop - sl.start, -1)
                bm = W(sl.stop - sl.start) @ Xs
                res[name][si] = interval(bm, Xs.mean(0)).reshape(3, L + 1, len(PATCH_COMPS), 3)
        # panel D layer: edge patch, argmax of select-split (match - control) at the last checkpoint
        pst = [i for i in range(len(steps)) if np.isfinite(res["select"][i, 2, 0, 0, 0])]   # patched checkpoints
        last = res["select"][pst[-1], 2, :L, PATCH_COMPS.index("m-c"), 0]
        lstar[c.name] = int(np.argmax(last))
        for k, v in res.items():
            pat_out[f"{c.name}/{k}"] = v
        ls = lstar[c.name]
        # panel-D criterion (fixed in the definition): match - control >= 0.5 logits with the eval interval
        # excluding 0 at the last checkpoint and at every checkpoint from I's half-rise interval on
        half = onsets["behaviour"][f"{c.name}/I"]["half"]
        v = res["eval"][:, 2, ls, PATCH_COMPS.index("m-c")]
        if half:
            idx = [i for i in pst if steps[i] >= half[1]]
            j = pst[-1]
            ok = bool(all(v[i, 0] >= 0.5 and v[i, 1] > 0 for i in idx) and v[j, 0] >= 0.5 and v[j, 1] > 0)
            dm = beh[:, cells.index(c), stat_names.index("D_match"), 0]
            onsets.setdefault("panel_d_criterion", {})[c.name] = {
                "layer": ls, "from_step": half[1], "last_step": int(steps[j]), "passes": ok,
                "min_mean_from_half": float(min(v[i, 0] for i in idx)), "min_lo_from_half": float(min(v[i, 1] for i in idx)),
                "last": [float(x) for x in v[j]], "fraction_of_D_match_last": float(v[j, 0] / dm[j]),
                "patched_steps": [int(steps[i]) for i in pst]}
        for comp in ("match", "control", "m-c"):
            v = res["eval"][pst, 2, ls, PATCH_COMPS.index(comp)]
            onsets["patch"][f"{c.name}/edge_l{ls}/{comp}"] = {f: onset([steps[i] for i in pst], v[:, 0], v[:, 1], v[:, 2], fr)
                                                             for f, fr in (("onset", 0.1), ("half", 0.5))}
    pat_out["lstar"] = np.array(json.dumps(lstar))
    pat_out["steps"] = np.array(steps)
    np.savez_compressed(f"{a.out}/patch.npz", **pat_out)
    onsets["lstar"] = lstar
    if steps[-1] != 143000:
        onsets["lstar_note"] = f"last available checkpoint is step {steps[-1]}, not 143000"

    # ---------------- spectra
    spec_out, other = {}, {}
    z0 = np.load(f"{a.run}/step{steps[0]}/spectra.npz")
    for c in [c for c in cells if f"{c.name}/pr" in z0.files]:
        primary = c.name in P.PRIMARY
        arr = np.full((len(steps), len(sites), len(SPEC_COMPS), len(STATS), 4), np.nan, np.float32)
        ss = np.full((len(steps), len(sites), 3, len(STATS), 4), np.nan, np.float32) if primary else None
        pu = np.full((len(steps), len(sites), 3), np.nan, np.float32) if primary else None
        jrep = {}
        for si, s in enumerate(steps):
            z = np.load(f"{a.run}/step{s}/spectra.npz")
            for ti, st in enumerate(STATS):
                v = z[f"{c.name}/{st}"].reshape(-1, len(sites), 3)              # (R, site, cond)
                comps = [v[..., 0], v[..., 1], v[..., 2], v[..., 0] - v[..., 1], v[..., 0] - v[..., 2],
                         (v[..., 0] - v[..., 1]) / v[..., 1], (v[..., 0] - v[..., 2]) / v[..., 2]]
                comps = np.stack(comps, -1)                                      # (R, site, comp)
                if len(v) > 1:
                    j = jackknife(comps[0], comps[1:33])
                    arr[si, :, :, ti] = np.stack([j["est"], j["se"], j["lo"], j["hi"]], -1)
                    if primary:
                        jrep[(si, st)] = comps[:33]
                        ss[si, :, :, ti] = np.stack([v[33], v[34], v[35], v[0]], -1)
                else:
                    arr[si, :, :, ti, 0] = comps[0]
            if primary:
                pu[si] = z[f"{c.name}/pr_unb"].reshape(len(sites), 3)
        if primary:
            spec_out[c.name] = arr
        else:   # non-primary cells: est and se of pr, erank, totvar only (keeps the file small)
            other[c.name] = arr[:, :, :, :3, :2]
        if primary:
            spec_out[f"{c.name}/samplesize"] = ss
            spec_out[f"{c.name}/pr_unb"] = pu
            on_I = onsets["behaviour"][f"{c.name}/I"]
            # change of each relative difference since step 0: theta(t) - theta(0), block-paired jackknife
            rel_k = [SPEC_COMPS.index("rel m-c"), SPEC_COMPS.index("rel m-n")]
            vs0 = np.full((len(steps), len(sites), 2, 2, 4), np.nan, np.float32)
            if steps[0] == 0:
                for ti, st in enumerate(("pr", "erank")):
                    r0 = jrep[(0, st)]
                    for si in range(len(steps)):
                        r1 = jrep[(si, st)]
                        for kk, k in enumerate(rel_k):
                            j = jackknife(r1[0, :, k] - r0[0, :, k], r1[1:, :, k] - r0[1:, :, k])
                            vs0[si, :, kk, ti] = np.stack([j["est"], j["se"], j["lo"], j["hi"]], -1)
            spec_out[f"{c.name}/rel_change_since_step0"] = vs0
            fl = {}
            for st in ("pr", "erank"):
                ti = STATS.index(st)
                for comp in ("rel m-c", "rel m-n"):
                    k = SPEC_COMPS.index(comp)
                    for sidx, site in enumerate(sites):
                        est, lo, hi = arr[:, sidx, k, ti, 0], arr[:, sidx, k, ti, 2], arr[:, sidx, k, ti, 3]
                        jm = int(np.nanargmax(np.abs(est)))
                        d = {"max_abs": float(abs(est[jm])), "max_abs_step": steps[jm],
                             "max_abs_interval": [float(lo[jm]), float(hi[jm])],
                             "envelope_of_intervals": [float(np.nanmin(lo)), float(np.nanmax(hi))]}
                        for nm in ("onset", "half"):
                            iv = on_I[nm]
                            if iv and iv[0] is not None and iv[1] in steps:
                                i0, i1 = steps.index(iv[0]), steps.index(iv[1])
                                r0, r1 = jrep[(i0, st)][:, sidx, k], jrep[(i1, st)][:, sidx, k]
                                did = jackknife(r1[0] - r0[0], r1[1:] - r0[1:])
                                d[f"did_across_I_{nm}"] = {"steps": iv, "est": float(did["est"]), "se": float(did["se"]),
                                                           "lo": float(did["lo"]), "hi": float(did["hi"]),
                                                           "lo_bonf2": float(did["est"] - Z_BONF2 * did["se"]),
                                                           "hi_bonf2": float(did["est"] + Z_BONF2 * did["se"])}
                        fl[f"{st}/{comp}/{site}"] = d
                        v = arr[:, sidx, k, ti]
                        onsets["spectra"][f"{c.name}/{st}/{comp}/{site}"] = {
                            f: onset(steps, v[:, 0], v[:, 2], v[:, 3], fr) for f, fr in (("onset", 0.1), ("half", 0.5))}
            onsets.setdefault("flatness", {})[c.name] = fl
            # rank readout (fixed in the definition): PR at ln_final (primary) and resid_post_3 (secondary), DiD
            # across I's onset interval, per reference, Bonferroni over the two references, margin 0.02 relative PR
            sec = f"resid_post_{lstar[c.name]}"            # the residual after the panel-D layer (resid_post_3 for 70m)
            for key, site in (("primary_rank_readout", "ln_final"), ("secondary_rank_readout", sec)):
                if site not in sites:
                    continue
                pr = {}
                for comp in ("rel m-c", "rel m-n"):
                    dd = fl[f"pr/{comp}/{site}"].get("did_across_I_onset")
                    pr[comp] = None if dd is None else dict(dd, distinguishes=bool(
                        (dd["lo_bonf2"] > 0 or dd["hi_bonf2"] < 0) and abs(dd["est"]) >= MARGIN))
                onsets.setdefault(key, {})[c.name] = {"site": site, "margin": MARGIN, **pr}
    spec_out["sites"] = np.array(sites)
    spec_out["comps"] = np.array(SPEC_COMPS)
    spec_out["stats"] = np.array(STATS)
    spec_out["steps"] = np.array(steps)
    np.savez_compressed(f"{a.out}/spectra.npz", **spec_out)
    other.update(sites=np.array(sites), stats=np.array(STATS[:3]), comps=np.array(SPEC_COMPS),
                 steps=np.array(steps), fields=np.array(["est", "se"]))
    np.savez_compressed(f"{a.out}/spectra_other.npz", **other)
    json.dump(onsets, open(f"{a.out}/onsets.json", "w"), indent=1)
    for f in os.listdir(a.out):                    # summaries are merged through git: each must stay under 20 MB
        nb = os.path.getsize(f"{a.out}/{f}")
        assert nb < 19_000_000, f"{f} is {nb / 1e6:.1f} MB"
    print(json.dumps({k: onsets["behaviour"][k] for k in onsets["behaviour"] if k.endswith("/I")}, indent=1))
    print("lstar", lstar)


if __name__ == "__main__":
    main()
