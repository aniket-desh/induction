"""Reduce P6 outputs (`p6.npz` per step) to small summary files. numpy only; runs on the worker or, for a few
steps, on the coordinator.

    python -m patch.analyze_p6 --run runs/X/p6 --out SUMMARY_DIR

Units: each decoy-first q = 128 distance cell (d = 2 .. 120, first 1024 families), the distance bands
d <= 8 = {2, 4, 8}, 16-32 = {16, 32}, >= 64 = {64, 120} (equal-weight means over their cells), and the primary
cell at 8192 families ('prim'), per filler.

Measures (cond axis -> comps [match, control, norepeat, match - control, match - norepeat]; S sites):
  c_src    (comp, S)      source-aligned centred dot product c_l(d) (patch.p6 item 2)
  a_src    (comp, S)      paired-difference version at the source
  cross    (comp, S, S)   cross-layer c(source at l1, query at l2)          [bands and prim only]
  dcross   (comp, S, S)   paired-difference cross-layer                      [bands and prim only]
  chi      (comp, S)      integrated autocorrelation sum_{tau=1}^{q-1} c_l(tau) of the unit's own rows
  dilution (S,)          (cpool m - c) - (c_src m - c) / 7: departure from the dilution null [dist and bands]
  cpool    (comp, S)      the fixed-lag average: c_l(tau = d) of the rows of all seven distance cells pooled
                          (a band averages it over its d); 'chipool' its integral
  beh      (5,)           Delta_match, Delta_control, Delta_norepeat, I, I_norepeat
  src      (comp, L+1)    light source residual patch (pythia.measure), signed, mean of the two directions [dist]
  edge     (comp, L)      light source->query value patch                                                  [dist]
  dec_WU, dec_WE, decshuf_WU, decshuf_WE  (comp, S)  decoder two-way accuracy on unseen eval families
Every measure is stored as (n_steps, ..., 3) = [estimate, lo, hi], a 95% interval estimate +- 1.96 SE from the
delete-one-block jackknife over 32 blocks of families (blocks = family index * 32 // F, the same in every cell and
condition, so band means and condition differences are jackknifed jointly; the decoder uses the 24 blocks that hold
eval families).

Outputs: p6_series_<filler>.npz ('<unit>/<measure>', 'steps', 'sites'), p6_series_since0_<filler>.npz (the
measures in D0_MEASURES as theta(t) - theta(step 0), jackknifed on the differenced replicates), p6_curves.npz (lag curves c_l(tau) and
paired-difference curves, estimate and SE, at CURVE_STEPS, per distance cell, pooled and prim).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

K = 32
DIST = [2, 4, 8, 16, 32, 64, 120]
BANDS = {"band_le8": [2, 4, 8], "band_16_32": [16, 32], "band_ge64": [64, 120]}
# lag-based measures are also stored as the change since step 0 (replicates differenced: the same families are used
# at every checkpoint), because the query token's position (source key in match, decoy key in control) makes fixed-lag
# curves differ between conditions already at random weights
D0_MEASURES = ["c_src", "a_src", "chi", "cpool", "chipool", "cross", "dcross", "dec_WU", "dec_WE", "dilution"]
CURVE_STEPS = {0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 8000, 16000, 64000, 143000}


def comps(x, axis):
    """Condition axis (3) -> [m, c, n, m - c, m - n] on the same axis."""
    x = np.moveaxis(x, axis, 0)
    return np.moveaxis(np.stack([x[0], x[1], x[2], x[0] - x[1], x[0] - x[2]]), 0, axis)


def fam_reps(x: np.ndarray, blocks: np.ndarray, use: list[int]) -> np.ndarray:
    """Per-family values (F, ...) -> (1 + len(use), ...): full nanmean, then the nanmean without each block."""
    full = np.nanmean(x, 0)
    reps = [full]
    for b in use:
        reps.append(np.nanmean(x[blocks != b], 0))
    return np.stack(reps)


def jk(reps: np.ndarray) -> np.ndarray:
    """(1 + K, ...) -> (..., 3) [estimate, lo, hi], 95% normal interval from the delete-one-block jackknife."""
    est, r = reps[0], reps[1:]
    k = len(r)
    se = np.sqrt((k - 1) / k * np.sum((r - r.mean(0)) ** 2, 0))
    return np.stack([est, est - 1.96 * se, est + 1.96 * se], -1)


def cell_measures(z, pre: str, d: int, q: int, light: bool) -> dict:
    """Replicate arrays (1 + K, ...) of every measure for one cell."""
    lag, dlag = z[pre + "lag"].astype(np.float64), z[pre + "dlag"].astype(np.float64)   # (K+1, 3, S, T)
    m = {"c_src": comps(lag[..., d], 1), "a_src": comps(dlag[..., d], 1),
         "chi": comps(np.nansum(lag[..., 1:q], -1), 1),
         "cross": comps(z[pre + "cross"].astype(np.float64), 1), "dcross": comps(z[pre + "dcross"].astype(np.float64), 1)}
    m0 = z[pre + "m0"] if pre + "m0" in z.files else z[pre + "logit_C"] - z[pre + "logit_B"]
    m0 = m0.astype(np.float64)
    F = len(m0)
    blocks = np.arange(F) * K // F
    D = m0[:, 1::2] - m0[:, 0::2]
    beh = np.stack([D[:, 0], D[:, 1], D[:, 2], D[:, 0] - D[:, 1], D[:, 0] - D[:, 2]], 1)
    m["beh"] = fam_reps(beh, blocks, list(range(K)))
    if light:
        e = z[pre + "patch"].astype(np.float64)    # (F, 6, 3, L+1), already signed by pythia.measure (toward donor)
        c = 0.5 * (e[:, 0::2] + e[:, 1::2])                              # (F, 3, kind, L+1)
        # identity: the source residual patch at layer 0 swaps the source token, so it equals Delta per family
        err = np.abs(c[:, :, 0, 0] - D).max()
        assert err <= 1e-3 * max(1.0, np.abs(D).max()), f"{pre}: src patch at l=0 != Delta (max err {err})"
        m["src"] = comps(fam_reps(c[:, :, 0], blocks, list(range(K))), 1)
        m["edge"] = comps(fam_reps(c[:, :, 2, :-1], blocks, list(range(K))), 1)
    ev = np.arange(F // 4, F)
    bev = ev * K // F
    use = sorted(set(bev.tolist()))
    for t in ("WU", "WE"):
        for kind, key in (("dec", "acc"), ("decshuf", "accshuf")):
            x = z[f"{pre}dec_{key}_{t}"].astype(np.float64)              # (F_ev, 3, S), NaN = seen tokens
            m[f"{kind}_{t}"] = comps(fam_reps(x, bev, use), 1)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fillers", default="random,natural")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    steps = sorted(int(x[4:]) for x in os.listdir(a.run) if x.startswith("step") and os.path.exists(f"{a.run}/{x}/DONE"))
    info0 = json.load(open(f"{a.run}/step{steps[0]}/info.json"))
    sites = info0["sites"]
    q = 128
    curves = {}
    for filler in a.fillers.split(","):
        series, series0, ref0 = {}, {}, None
        for si, step in enumerate(steps):
            z = np.load(f"{a.run}/step{step}/p6.npz")
            per = {}
            for d in DIST:
                pre = f"dist/{filler}_decoy-first_q128_d{d}/"
                per[f"d{d}"] = cell_measures(z, pre, d, q, light=True)
                if step in CURVE_STEPS:
                    for k in ("lag", "dlag"):
                        r = z[pre + k].astype(np.float64)
                        curves[f"step{step}/{filler}/d{d}/{k}"] = np.stack([r[0], _se(r)], -1).astype(np.float32)
            pl = z[f"pooled/{filler}/lag"].astype(np.float64)               # (K+1, 3, S, T)
            if step in CURVE_STEPS:
                curves[f"step{step}/{filler}/pooled/lag"] = np.stack([pl[0], _se(pl)], -1).astype(np.float32)
            for d in DIST:
                per[f"d{d}"]["cpool"] = comps(pl[..., d], 1)
                per[f"d{d}"]["chipool"] = comps(np.nansum(pl[..., 1:q], -1), 1)
                # dilution null: the pooled value at tau = d holds the aligned value in 1/7 of its rows, so under
                # pure dilution (pooled m - c) - (aligned m - c) / 7 is about 0 (approximately: the pooled rows are
                # centred and scaled with pooled moments). Jackknifed per unit on the same blocks.
                per[f"d{d}"]["dilution"] = per[f"d{d}"]["cpool"][:, 3] - per[f"d{d}"]["c_src"][:, 3] / 7
            for b, ds in BANDS.items():
                per[b] = {k: np.mean([per[f"d{d}"][k] for d in ds], 0) for k in per[f"d{ds[0]}"]}
            pp = f"prim/{filler}_decoy-first_q128_d32/"
            if pp + "lag" in z.files:
                per["prim"] = cell_measures(z, pp, 32, q, light=False)
                if step in CURVE_STEPS:
                    for k in ("lag", "dlag"):
                        r = z[pp + k].astype(np.float64)
                        curves[f"step{step}/{filler}/prim/{k}"] = np.stack([r[0], _se(r)], -1).astype(np.float32)
            if step == 0:
                ref0 = per
            for u, ms in per.items():
                for k, reps in ms.items():
                    if u.startswith("d") and k in ("cross", "dcross"):
                        continue
                    key = f"{u}/{k}"
                    v = jk(reps).astype(np.float32)
                    if key not in series:
                        series[key] = np.full((len(steps),) + v.shape, np.nan, np.float32)
                    series[key][si] = v
                    if ref0 is not None and k in D0_MEASURES:
                        v0 = jk(reps - ref0[u][k]).astype(np.float32)
                        if key not in series0:
                            series0[key] = np.full((len(steps),) + v0.shape, np.nan, np.float32)
                        series0[key][si] = v0
        for tag, ser in (("", series), ("since0_", series0)):
            if not ser:
                continue
            ser["steps"], ser["sites"] = np.array(steps), np.array(sites)
            fn = f"{a.out}/p6_series_{tag}{filler}.npz"
            np.savez_compressed(fn, **ser)
            print(f"{fn}: {os.path.getsize(fn) / 1e6:.1f} MB", flush=True)
            assert os.path.getsize(fn) < 20e6
    curves["sites"] = np.array(sites)
    np.savez_compressed(f"{a.out}/p6_curves.npz", **curves)
    print(f"p6_curves.npz: {os.path.getsize(f'{a.out}/p6_curves.npz') / 1e6:.1f} MB", flush=True)
    assert os.path.getsize(f"{a.out}/p6_curves.npz") < 20e6


def _se(r):
    k = len(r) - 1
    x = r[1:]
    return np.sqrt((k - 1) / k * np.sum((x - x.mean(0)) ** 2, 0))


if __name__ == "__main__":
    main()
