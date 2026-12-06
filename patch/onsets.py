"""Onset table for P6 (and P5): the plan's onset rule applied identically to every series. numpy only (coordinator).

    python -m patch.onsets --p6 P6_SUMMARY --p5 P5_SUMMARY [--main MAIN_SUMMARY] --out results/patch/onsets.json

Series (each over checkpoints, as [estimate, lo, hi]):
  per filler and unit (distance bands, primary cell), at the query site resid_post_{l*} and source site
  resid_post_{l*-1}:  I; fixed-lag average c(tau = d) (pooled distance cells), integrated autocorrelation (own rows
  and pooled); source-aligned c(d); cross-layer c(source l*-1 -> query l*); paired-difference alignment (same and
  cross-layer); decoder accuracy; light source residual patch entering l* and source->query value patch at l*
  (distance units only). For each: match - control and match - norepeat; for the decoder also match - 0.5.
  From pythia70m-main (if given): I, the panel-D value patch and the relative PR differences at its panel-C sites.
Lag-based measures (LAG_MEASURES) are read as their change since step 0 (p6_series_since0_*), with the dilution
null for the pooled fixed-lag value (pooled m - c against aligned m - c / 7). Onset and half-rise intervals use `pythia.analyze.onset` (PLAN.md P2). The table also says, per series, whether the
interval excludes 0 at step 1000 and at the last step (success criterion 4 of patch70m-main).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from pythia.analyze import onset

UNITS = ["band_le8", "band_16_32", "band_ge64", "prim"]
LAG_MEASURES = ("c_src", "a_src", "chi", "cpool", "chipool", "cross", "dcross")   # read as change since step 0


def head_sets(p5dir, cell="random_decoy-first_q128_d32"):
    """Per P5 checkpoint (eval): the copying-head set H_t = heads whose source->query value patch (match - control)
    is >= 0.5 logits with an interval excluding 0 AND whose edge knockout changes Delta by match - control <= -0.5
    with an interval excluding 0 (patch70m-main criterion 1), with their summed share of the all-heads layer value
    patch and of Delta_match; and the previous-token set P_t = heads (layers < l*) whose source-position patch and
    source-key->source edge patch from the other key condition both transfer K >= 0.5 logits (interval excluding 0)
    (criterion 2), each with K and its interval."""
    z = np.load(f"{p5dir}/p5_summary.npz")
    sel = json.load(open(f"{p5dir}/p5_selection.json"))[cell]
    lstar = sel["lstar"]
    steps = list(z["steps"])
    HV, HK = z[f"{cell}/eval/HV"], z[f"{cell}/eval/HK"]           # (steps, comp, L, nh+1, 3)
    KZS, KES, KEY = z[f"{cell}/eval/KZS"], z[f"{cell}/eval/KES"], z[f"{cell}/eval/KEY"]
    beh = z[f"{cell}/eval/beh"]
    nh = HV.shape[3] - 1
    out = {}
    for i, st in enumerate(steps):
        H = []
        for l in range(HV.shape[2]):
            for h in range(nh):
                v, k = HV[i, 3, l, h], HK[i, 3, l, h]
                if v[0] >= 0.5 and v[1] > 0 and k[0] <= -0.5 and k[2] < 0:
                    H.append([l, h])
        vsum = float(sum(HV[i, 3, l, h, 0] for l, h in H))
        vsum_l = float(sum(HV[i, 3, l, h, 0] for l, h in H if l == lstar))     # heads of layer l* only
        P = []
        for l in range(lstar):
            for h in range(nh):
                a, b = KZS[i, 2, l, h], KES[i, 2, l, h]
                if a[0] >= 0.5 and a[1] > 0 and b[0] >= 0.5 and b[1] > 0:
                    P.append({"head": [l, h], "K": [round(float(x), 3) for x in a], "K_edge": [round(float(x), 3) for x in b]})
        out[str(st)] = {"H": H, "H_value_sum": round(vsum, 3),
                        "share_of_layer_value": round(vsum_l / float(HV[i, 3, lstar, nh, 0]), 3) if H else None,
                        "share_of_Dmatch": round(vsum / float(beh[i, 0, 0]), 3) if H else None,
                        "P": P, "key_resid_lstar_K": [round(float(x), 3) for x in KEY[i, 2, lstar]],
                        "key_resid_l0_K": [round(float(x), 3) for x in KEY[i, 2, 0]],
                        "I": [round(float(x), 3) for x in beh[i, 3]]}
    return out
COMP = {"m-c": 3, "m-n": 4}


def describe(steps, y):
    """y (n_steps, 3) -> dict with onset, half-rise and sign at step 1000 / the last step."""
    steps = list(steps)
    ok = np.isfinite(y[:, 0])
    st, y = [s for s, k in zip(steps, ok) if k], y[ok]
    if len(st) < 2:
        return None
    excl = lambda i: bool(y[i, 1] > 0 or y[i, 2] < 0)
    d = {"onset": onset(st, y[:, 0], y[:, 1], y[:, 2], 0.1), "half": onset(st, y[:, 0], y[:, 1], y[:, 2], 0.5),
         "max": float(np.max(np.abs(y[:, 0]))), "extreme_sign": int(np.sign(y[np.argmax(np.abs(y[:, 0])), 0])),
         "last": [round(float(v), 4) for v in y[-1]],
         "excl0_last": excl(len(st) - 1)}
    if 1000 in st:
        i = st.index(1000)
        d["at1000"] = [round(float(v), 4) for v in y[i]]
        d["excl0_1000"] = excl(i)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p6", required=True)
    ap.add_argument("--p5", required=True)
    ap.add_argument("--main", default=None, help="pythia70m-main summary dir (optional)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sel = json.load(open(f"{a.p5}/p5_selection.json"))
    lstar = sel["random_decoy-first_q128_d32"]["lstar"]
    table = {"lstar": lstar, "p5_selection": {c: {k: v for k, v in sel[c].items() if k != "onsets_p5_steps"}
                                             for c in sel if c.endswith("_d32")},
             "p5_onsets_coarse": {c: sel[c]["onsets_p5_steps"] for c in sel if c.endswith("_d32")},
             "head_sets": {c: head_sets(a.p5, c) for c in ("random_decoy-first_q128_d32", "natural_decoy-first_q128_d32")
                           if c in sel}, "p6": {}}
    for filler in ("random", "natural"):
        fn = f"{a.p6}/p6_series_{filler}.npz"
        if not os.path.exists(fn):
            continue
        z = np.load(fn)
        f0 = f"{a.p6}/p6_series_since0_{filler}.npz"
        if not os.path.exists(f0):                                   # needs P6 step 0
            print(f"warning: {f0} missing (P6 step 0 not done); lag measures read raw, no dilution test")
        z0 = np.load(f0) if os.path.exists(f0) else np.load(fn)
        steps, sites = list(z["steps"]), list(z["sites"])
        lq, ls = sites.index(f"resid_post_{lstar}"), sites.index(f"resid_post_{lstar - 1}")
        for u in UNITS:
            if f"{u}/beh" not in z.files:
                continue
            ser = {"I": z[f"{u}/beh"][:, 3], "I_norepeat": z[f"{u}/beh"][:, 4]}
            zz = z
            z = {k: (z0[k] if k.split("/")[-1] in LAG_MEASURES and k in z0.files else zz[k]) for k in zz.files}
            z["files"] = list(zz.files)
            for cn, ci in COMP.items():
                ser[f"c_src {cn}"] = z[f"{u}/c_src"][:, ci, lq]
                ser[f"a_src {cn}"] = z[f"{u}/a_src"][:, ci, lq]
                ser[f"chi {cn}"] = z[f"{u}/chi"][:, ci, lq]
                ser[f"dec_WU {cn}"] = z[f"{u}/dec_WU"][:, ci, lq]
                ser[f"dec_WE {cn}"] = z[f"{u}/dec_WE"][:, ci, lq]
                if f"{u}/cross" in z["files"]:
                    ser[f"cross {cn}"] = z[f"{u}/cross"][:, ci, ls, lq]
                    ser[f"dcross {cn}"] = z[f"{u}/dcross"][:, ci, ls, lq]
                if f"{u}/cpool" in z["files"]:
                    ser[f"cpool {cn}"] = z[f"{u}/cpool"][:, ci, lq]
                    ser[f"chipool {cn}"] = z[f"{u}/chipool"][:, ci, lq]
                if f"{u}/edge" in z["files"]:
                    ser[f"edge l{lstar} {cn}"] = z[f"{u}/edge"][:, ci, lstar]
                    ser[f"src l{lstar} {cn}"] = z[f"{u}/src"][:, ci, lstar]
            for t in ("WU", "WE"):
                ser[f"dec_{t} match-0.5"] = z[f"{u}/dec_{t}"][:, 0, lq] - np.array([0.5, 0.5, 0.5])
            table["p6"][f"{filler}/{u}"] = {k: describe(steps, v) for k, v in ser.items()}
            # dilution null: the pooled fixed-lag value at tau = d holds the source-aligned value in 1/7 of its rows
            if f"{u}/cpool" in z["files"]:
                dil = {}
                for st in (1000, steps[-1]):
                    if st in steps:
                        i = steps.index(st)
                        al, po = z[f"{u}/c_src"][i, 3, lq, 0], z[f"{u}/cpool"][i, 3, lq, 0]
                        dd = z0[f"{u}/dilution"][i, lq] if f"{u}/dilution" in z0.files else np.full(3, np.nan)
                        dil[str(st)] = {"pooled_m-c": round(float(po), 5), "aligned_m-c_over_7": round(float(al) / 7, 5),
                                        "difference [est, lo, hi]": [round(float(v), 5) for v in dd],
                                        "departs_from_dilution": bool(dd[1] > 0 or dd[2] < 0),
                                        "ratio (descriptive)": round(float(po / (al / 7)), 3) if al != 0 else None}
                table["p6"][f"{filler}/{u}"]["dilution (since step 0)"] = dil
            z = zz
    if a.main and os.path.exists(f"{a.main}/behaviour.npz"):
        b = np.load(f"{a.main}/behaviour.npz")
        st = list(b["steps"]); cells = list(b["cells"]); stats = list(b["stats"])
        mm = {}
        for c in cells:
            y = np.stack([b["mean"][:, cells.index(c), stats.index("I")], b["lo"][:, cells.index(c), stats.index("I")],
                          b["hi"][:, cells.index(c), stats.index("I")]], -1)
            mm[f"{c}/I"] = describe(st, y)
        p = np.load(f"{a.main}/patch.npz")
        ls_main = json.loads(str(p["lstar"]))
        for c, l in ls_main.items():
            mm[f"{c}/edge l{l} m-c"] = describe(list(p["steps"]), p[f"{c}/eval"][:, 2, l, 3])
        s = np.load(f"{a.main}/spectra.npz", allow_pickle=True)
        for c in ls_main:
            if c in s.files:
                for si, site in ((-1, "ln_final"), (1 + 3, "resid_post_3"), (1 + 5, "resid_post_5")):
                    for ci, cn in ((5, "rel m-c"), (6, "rel m-n")):
                        y = s[c][:, si, ci, 0][:, [0, 2, 3]]                 # pr: [est, lo, hi]
                        mm[f"{c}/PR {cn} {site}"] = describe(list(p["steps"]), y)
        table["main"] = mm
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(table, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
