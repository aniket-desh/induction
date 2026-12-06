"""Order of the measurements on the dense-replica axis (patch-dense). numpy only; runs on the coordinator.

    python -m patch.dense_order --curves SUMMARY_DIR --out results/patch/dense_order.json

Input: curves_<run>.npz from patch.dense_curves (every measurement per checkpoint as [full, 32 delete-one-block
jackknife replicates]). Per run and primary cell:

1. Measurements (fixed in patch-dense/EXPERIMENT.md). Lag-based alignment measures (c_src, a_src and their
   source-site versions, cpool, cross, dcross) are read as their change since step 0, replicate by replicate; the
   decoder as match accuracy - 0.5 ('decoder - 0.5') and as match - control.
2. Window: steps <= W, W = 2048 for main and 1536 for the other runs (the last step every measurement of the run
   has), for every peak search.
3. Plan onset rule (pythia.analyze.onset, PLAN.md P2) on [estimate, estimate -+ 1.96 jackknife SE] of the change
   since the measurement's first grid step, over its own grid inside the window: onset (0.1) and half-rise (0.5)
   intervals of checkpoints.
4. Interpolated crossings (dense.order.crossing) of the baseline-subtracted curve x - x(first grid step), per
   replicate; 'no rise detected' if the rise from the first grid step to the peak is <= 5 jackknife SE.
5. Pairs (A, B) are computed on the COMMON grid of the two measurements inside the window (baseline = the first
   common step), so both curves are sampled and peak-searched identically: d = t_B - t_A per replicate, jackknife
   SE, interval d +- z SE. Spacing s = the larger of the two grid spacings at the crossings, floored at 16 steps. "A first" if
   the interval is above 0 and |d| >= s; "B first" likewise; "together within s" if the whole interval lies inside
   (-s, s) (equivalence); otherwise "not resolved".
Primary pairs (6 per run and cell, at onset and half-rise: z = 2.865, Bonferroni over 12): see PRIMARY below.
Candidate heads: copying = HQ (match - control, select, step 4096) >= 0.2 x the largest head's; previous-token =
KZS transfer K (layers < 3, select, step 4096) >= 0.2 x the largest; 'top' = the largest. Tracked heads = every
head (layers 2-5) meeting the copying criterion (value patch >= 0.5 with lo > 0 and knockout <= -0.5 with hi < 0,
match - control, eval) at any P5 checkpoint inside the window, and every layer 0-3 head with K >= 0.5 (lo > 0).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from pythia.analyze import onset
from dense.order import crossing, jack_se

K = 32
RUNS = ["main", "seed1", "seed2", "perm"]
WINDOW = {"main": 2048, "seed1": 1536, "seed2": 1536, "perm": 1536}
CELLS = ["random_decoy-first_q128_d32", "natural_decoy-first_q128_d32"]
LAG = ("c_src", "a_src", "c_src_s2", "a_src_s2", "cpool", "cross", "dcross")
LEVELS = {"onset": 0.1, "half": 0.5}
Z_PRIMARY, Z_DESC = 2.865, 1.96
HEAD_FRAC = 0.2


def get(z, key, W):
    """(steps, R (n, 33)) for one curve key inside the window, with the since-step-0 and decoder conventions."""
    src = key.split("/")[0]
    st = np.asarray(z[f"{src}/steps"])
    R = z[key].astype(np.float64)
    name = key.split("/")[-1].split("@")[0]
    if src == "p6" and name in LAG:
        if st[0] != 0:
            raise ValueError("P6 step 0 missing: no since-step-0 reading")
        R = R - R[:1]
    if src == "p6" and name.startswith("dec") and key.endswith("@m"):
        R = R - 0.5
    keep = st <= W
    return st[keep], R[keep]


def se_rows(R):
    return np.array([jack_se(r[1:]) for r in R])


def cross_reps(st, R):
    """Crossings of the baseline-subtracted curve, per replicate and level, with status and local spacing."""
    R = R - R[:1]
    sign = -1.0 if -R[:, 0].min() > R[:, 0].max() else 1.0
    p = int(np.argmax(sign * R[:, 0]))
    rise = sign * R[p]
    rise_z = float(rise[0] / max(jack_se(rise[1:]), 1e-300))
    out = {}
    for lev, f in LEVELS.items():
        tt = np.array([crossing(st, sign * R[:, r], f) for r in range(1 + K)])
        if rise_z <= 5:
            tt[:], status = np.nan, "no rise detected"
        elif not np.isfinite(tt).all():
            status = "crossing undefined in a replicate"
        else:
            status = "rise"
        sp = None
        if np.isfinite(tt[0]):
            j = min(int(np.searchsorted(st, tt[0], side="right")) - 1, len(st) - 2)
            sp = float(st[j + 1] - st[j])
        out[lev] = dict(t=tt, status=status, spacing=sp)
    return dict(sign=sign, peak_step=int(st[p]), peak_at_edge=bool(p == len(st) - 1), rise_z=rise_z, levels=out)


def pair(z, ka, kb, W, floor, zq):
    """Order of measurement A (key ka) against B (kb) on their common grid inside the window."""
    try:
        sa, Ra = get(z, ka, W)
        sb, Rb = get(z, kb, W)
    except (ValueError, KeyError) as e:
        return {lev: dict(order=f"not available: {e}", d=None) for lev in LEVELS}
    com = np.intersect1d(sa, sb)
    if len(com) < 4:
        return {lev: dict(order="not available: fewer than 4 common checkpoints", d=None) for lev in LEVELS}
    ia, ib = np.searchsorted(sa, com), np.searchsorted(sb, com)
    ca, cb = cross_reps(com, Ra[ia]), cross_reps(com, Rb[ib])
    out = {}
    for lev in LEVELS:
        a, b = ca["levels"][lev], cb["levels"][lev]
        if not (np.isfinite(a["t"]).all() and np.isfinite(b["t"]).all()):
            out[lev] = dict(order="not ordered: " + a["status"] + " / " + b["status"], d=None)
            continue
        if min(a["t"][0], b["t"][0]) < com[1]:          # crossing inside the first common gap: rise may predate the grid
            out[lev] = dict(order="not ordered: crossing in the first common gap (raised at grid start)", d=None,
                            tA=float(a["t"][0]), tB=float(b["t"][0]))
            continue
        d = b["t"] - a["t"]
        se = jack_se(d[1:])
        lo, hi = d[0] - zq * se, d[0] + zq * se
        s = max(a["spacing"], b["spacing"], floor)
        if lo > 0 and abs(d[0]) >= s:
            order = "A first"
        elif hi < 0 and abs(d[0]) >= s:
            order = "B first"
        elif lo > -s and hi < s:
            order = f"together within {s:g} steps"
        else:
            order = "not resolved"
        out[lev] = dict(d=float(d[0]), se=float(se), lo=float(lo), hi=float(hi), spacing=s, z=zq, order=order,
                        tA=float(a["t"][0]), tB=float(b["t"][0]), n_common=int(len(com)),
                        peakA=ca["peak_step"], peakB=cb["peak_step"],
                        peak_at_edge=bool(ca["peak_at_edge"] or cb["peak_at_edge"]))
    return out


def heads(z, c, W):
    if f"sel/{c}/HQ_mc" not in z.files:
        return dict(status="no step-4096 select run: candidate heads unavailable", copying=[], prev=[],
                    top_copying=None, top_prev=None, tracked_copying=[], tracked_prev=[], tracked_prev_attention=[])
    hq, kz = z[f"sel/{c}/HQ_mc"], z[f"sel/{c}/KZS_K"][:3]                  # previous-token candidates: layers < 3
    cop = [[int(l), int(h)] for l, h in zip(*np.where(hq >= HEAD_FRAC * hq.max()))] if hq.max() > 0 else []
    prev = [[int(l), int(h)] for l, h in zip(*np.where(kz >= HEAD_FRAC * kz.max()))] if kz.max() > 0 else []
    top_c = [int(x) for x in np.unravel_index(np.argmax(hq), hq.shape)]
    top_p = [int(x) for x in np.unravel_index(np.argmax(kz), kz.shape)]
    tracked_c, tracked_p, tracked_att = [], [], []
    if "p5/steps" not in z.files or len(z["p5/steps"]) == 0:
        return dict(status="no P5 curves", copying=cop, prev=prev, top_copying=top_c, top_prev=top_p,
                    tracked_copying=[], tracked_prev=[], tracked_prev_attention=[])
    st = np.asarray(z["p5/steps"])
    win = st <= W
    for l in (2, 3, 4, 5):
        for h in range(8):
            v, k = z[f"p5/{c}/VP@{l}.{h}"], z[f"p5/{c}/KO@{l}.{h}"]
            sv, sk = se_rows(v), se_rows(k)
            ok = (v[:, 0] >= 0.5) & (v[:, 0] - 1.96 * sv > 0) & (k[:, 0] <= -0.5) & (k[:, 0] + 1.96 * sk < 0)
            if (ok & win).any():
                tracked_c.append([l, h])
    for l in (0, 1, 2, 3):
        for h in range(8):
            key = f"p5/{c}/KZS@{l}.{h}"
            if key not in z.files:
                continue
            v = z[key]
            ok = (v[:, 0] >= 0.5) & (v[:, 0] - 1.96 * se_rows(v) > 0)
            if (ok & win).any():
                tracked_p.append([l, h])
    if "att/steps" in z.files:                            # previous-token heads by attention alone (no reader needed)
        sa = np.asarray(z["att/steps"]) <= W
        for l in (0, 1, 2):
            for h in range(8):
                if (z[f"att/{c}/attPT@{l}.{h}"][sa, 0] >= 0.5).any():
                    tracked_att.append([l, h])
    status = "ok" if top_c[0] >= 2 else f"top copying head L{top_c[0]}H{top_c[1]} has no per-head value patch"
    return dict(status=status, copying=cop, prev=prev, top_copying=top_c, top_prev=top_p, tracked_copying=tracked_c,
                tracked_prev=tracked_p, tracked_prev_attention=tracked_att, HQ_mc=np.round(hq, 3).tolist(), KZS_K=np.round(z[f"sel/{c}/KZS_K"], 3).tolist())


def measures(z, c, hd, lstar=3):
    """Ordered dict name -> curve key for one run and cell (only keys present)."""
    f = c.split("_")[0]
    m = {"I": f"meas/{c}/I", "D_match": f"meas/{c}/D_match", f"VP_all@{lstar}": f"meas/{c}/edge_mc@{lstar}",
         f"VP_all@{lstar} (P5 grid)": f"p5/{c}/VP@{lstar}.all", f"K@{lstar}": f"p5/{c}/K@{lstar}",
         "c_src m-c prim @resid_post_2": f"p6/{f}/prim/c_src_s2@mc",
         "a_src m-c prim @resid_post_2": f"p6/{f}/prim/a_src_s2@mc",
         "VP_all@4": f"meas/{c}/edge_mc@4", "K@4": f"p5/{c}/K@4"}
    for l, h in sorted({tuple(x) for x in hd["copying"] + hd["tracked_copying"]}):
        if l >= 2:
            m[f"VP L{l}H{h}"] = f"p5/{c}/VP@{l}.{h}"
            m[f"attQS L{l}H{h} m-c"] = f"att/{c}/attQS@{l}.{h}"
    for l, h in sorted({tuple(x) for x in hd["prev"] + hd["tracked_prev"] + hd.get("tracked_prev_attention", [])}):
        m[f"KZS L{l}H{h}"] = f"p5/{c}/KZS@{l}.{h}"
        m[f"attPT L{l}H{h}"] = f"att/{c}/attPT@{l}.{h}"
    m["decoder - 0.5"] = f"p6/{f}/prim/dec_WU@m"
    m["decoder m-c"] = f"p6/{f}/prim/dec_WU@mc"
    for u in ("prim", "band_le8", "band_16_32", "band_ge64"):
        for name in ("a_src", "dcross", "c_src", "cross") + (("cpool",) if u != "prim" else ()):
            m[f"{name} m-c {u}"] = f"p6/{f}/{u}/{name}@mc"
    for s in ("ln_final", f"resid_post_{lstar}"):
        m[f"relPR m-n {s}"] = f"meas/{c}/relpr_mn@{s}"
        m[f"relPR m-c {s}"] = f"meas/{c}/relpr_mc@{s}"
    return {k: v for k, v in m.items() if v in z.files}


def primary_pairs(hd, lstar=3):
    """(A, B) names; 'A first' = A's crossing precedes B's."""
    tp, tc = hd["top_prev"], hd["top_copying"]
    P = f"L{tp[0]}H{tp[1]}" if tp else None
    C = f"L{tc[0]}H{tc[1]}" if tc else None
    return [(f"attPT {P}", f"VP_all@{lstar}"),              # previous-token attention before the read
            ("c_src m-c prim @resid_post_2", f"VP_all@{lstar}"),   # key at the source (representation) before the read
            (f"attPT {P}", "I"),                             # previous-token attention before the behaviour
            (f"K@{lstar}", f"VP_all@{lstar} (P5 grid)"),     # used key information before the read
            (f"VP_all@{lstar}", "I"),                        # the read before the behaviour
            (f"KZS {P}", f"VP {C}")]                         # head level: previous-token head before copying head


def floor_of(run, ka, kb):
    """Smallest spacing an order claim may rest on: every run's grids are 16 steps through the rise."""
    return 16.0


def analyse_run(run, z, W=None, primary_only=False):
    W = W or WINDOW[run]
    res = {"window": W}
    for c in CELLS:
        hd = heads(z, c, W)
        ms = measures(z, c, hd)
        tab = {}
        for name, key in ({} if primary_only else ms).items():
            try:
                st, R = get(z, key, W)
            except ValueError as e:
                tab[name] = dict(key=key, status=str(e))
                continue
            cr = cross_reps(st, R)
            Rb = R - R[:1]                                   # change since the first grid step, replicate-wise
            est, se = Rb[:, 0], se_rows(Rb)
            tab[name] = dict(key=key, plan_onset=onset(st, est, est - 1.96 * se, est + 1.96 * se, 0.1),
                             plan_half=onset(st, est, est - 1.96 * se, est + 1.96 * se, 0.5),
                             peak_step=cr["peak_step"], peak_at_edge=cr["peak_at_edge"], rise_z=round(cr["rise_z"], 1),
                             sign=cr["sign"], grid=f"{int(st[0])}-{int(st[-1])} ({len(st)} steps)")
            tab[name]["raised_at_grid_start"] = bool(tab[name]["plan_onset"] is not None
                                                     and tab[name]["plan_onset"][0] is None)
            for lev in LEVELS:
                t = cr["levels"][lev]["t"]
                tab[name][f"t_{lev}"] = round(float(t[0]), 1) if np.isfinite(t[0]) else None
                tab[name][f"se_{lev}"] = round(jack_se(t[1:]), 1) if np.isfinite(t).all() else None
                tab[name][f"status_{lev}"] = cr["levels"][lev]["status"]
        prim = {}
        for A, B in primary_pairs(hd):
            if A in ms and B in ms:
                prim[f"{A} vs {B}"] = pair(z, ms[A], ms[B], W, floor_of(run, ms[A], ms[B]), Z_PRIMARY)
            else:
                prim[f"{A} vs {B}"] = {lev: dict(order="not available: measurement missing", d=None) for lev in LEVELS}
        if primary_only:
            res[c] = dict(heads=hd, primary_pairs=prim)
            continue
        desc = {}
        for name in ms:
            if name != "I" and name in tab and "status" not in tab[name]:
                desc[f"{name} vs I"] = pair(z, ms[name], ms["I"], W, floor_of(run, ms[name], ms["I"]), Z_DESC)
        # controls: the layer-3 value patch by two code paths; the layers 0-2 all-heads screen; m0 identity
        ctl = {}
        if f"p5/{c}/VP@3.all" in z.files:
            s5, sm = np.asarray(z["p5/steps"]), np.asarray(z["meas/steps"])
            com = np.intersect1d(s5, sm)
            a5 = z[f"p5/{c}/VP@3.all"][np.searchsorted(s5, com), 0]
            am = z[f"meas/{c}/edge_mc@3"][np.searchsorted(sm, com), 0]
            se5 = se_rows(z[f"p5/{c}/VP@3.all"][np.searchsorted(s5, com)])
            ctl["VP_all@3 meas vs P5, max |diff|"] = float(np.abs(a5 - am).max())
            ctl["VP_all@3 meas vs P5, max |diff| / P5 SE"] = float((np.abs(a5 - am) / np.maximum(se5, 1e-12)).max())
            ctl["VP_all@3 meas vs P5 within 1e-3 (expected on main)"] = bool(np.abs(a5 - am).max() <= 1e-3)
        sm = np.asarray(z["meas/steps"])
        win = sm <= W
        ctl["layers 0-2 all-heads value patch, max m-c in window"] = {
            l: float(z[f"meas/{c}/edge_mc@{l}"][win, 0].max()) for l in (0, 1, 2)}
        ctl["layers 0-2 screen exceeds 0.5"] = any(v > 0.5 for v in ctl["layers 0-2 all-heads value patch, max m-c in window"].values())
        if f"check/{c}/m0_vs_meas" in z.files:
            ctl["P5 clean margin vs meas, max |diff|"] = float(np.max(z[f"check/{c}/m0_vs_meas"]))
            ctl["P5 clean margin vs meas within 1e-3"] = bool(np.max(z[f"check/{c}/m0_vs_meas"]) <= 1e-3)
        for lev in LEVELS:
            if f"check/{c}/I_boot_se_{lev}" in z.files:
                ctl[f"I crossing {lev}: bootstrap SE (meas grid, own baseline rule of dense.order)"] = \
                    float(z[f"check/{c}/I_boot_se_{lev}"])
        res[c] = dict(heads=hd, measures=tab, primary_pairs=prim, pairs_vs_I=desc, controls=ctl)
    return res


def _kind(order):
    if order is None:
        return None
    return "together" if order.startswith("together") else order


def consistency(runs):
    """Per primary pair (by position; heads differ per run) and level, with main's pairs at the common window
    (main_w1536): main must be resolved (A first or B first) for "same order in all runs"; that needs the same sign
    of d in every run and main's d inside every other run's interval; also counted: other runs resolved in main's
    direction. "Together in all runs" if every run is "together within s"."""
    cons = {}
    for c in CELLS:
        for i in range(6):
            for lev in LEVELS:
                rows = {}
                for r, rr in runs.items():
                    if c not in rr:
                        continue
                    ks = list(rr[c]["primary_pairs"])
                    if i < len(ks):
                        v = rr[c]["primary_pairs"][ks[i]].get(lev, {})
                        rows[r] = dict(pair=ks[i], order=v.get("order"), d=v.get("d"), lo=v.get("lo"), hi=v.get("hi"),
                                       peak_at_edge=v.get("peak_at_edge"))
                if not rows:
                    continue
                main = rows.get("main", {})
                mk = _kind(main.get("order"))
                others = {r: v for r, v in rows.items() if r != "main"}
                ds = [v["d"] for v in rows.values() if v["d"] is not None]
                same_sign = len(ds) == len(rows) == len(RUNS) and len({np.sign(x) for x in ds}) == 1
                cover = {r: (v["lo"] <= main["d"] <= v["hi"]) for r, v in others.items()
                         if v["d"] is not None and main.get("d") is not None}
                resolved_main = mk in ("A first", "B first")
                cons[f"{c}/pair{i + 1}/{lev}"] = dict(
                    runs=rows, main_order=mk, same_sign=same_sign, main_d_inside_other_intervals=cover,
                    others_resolved_same_direction=sum(_kind(v["order"]) == mk for v in others.values()) if resolved_main else 0,
                    same_order_all_runs=bool(resolved_main and same_sign and len(cover) == len(RUNS) - 1 and all(cover.values())),
                    together_all_runs=bool(len(rows) == len(RUNS) and all(_kind(v["order"]) == "together" for v in rows.values())),
                    not_resolved_any_run=bool(len(rows) == len(RUNS) and all(v["order"] == "not resolved" for v in rows.values())),
                    any_peak_at_edge=bool(any(v.get("peak_at_edge") for v in rows.values())))
    return cons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", required=True, help="folder with curves_<run>.npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"z_primary": Z_PRIMARY, "z_desc": Z_DESC, "window": WINDOW, "runs": {}}
    for r in RUNS:
        fn = f"{a.curves}/curves_{r}.npz"
        if os.path.exists(fn):
            out["runs"][r] = analyse_run(r, np.load(fn))
        else:
            out["runs"][r] = {"status": "curves file missing"}
    ok = {r: v for r, v in out["runs"].items() if "status" not in v}
    cmp = dict(ok)
    if "main" in ok:                                     # main at the other runs' window, for the cross-run comparison
        out["main_w1536"] = analyse_run("main", np.load(f"{a.curves}/curves_main.npz"), W=1536, primary_only=True)
        cmp["main"] = out["main_w1536"]
    out["consistency"] = consistency(cmp)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
