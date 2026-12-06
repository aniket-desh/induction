"""Reduce one dense-replica run (patch-dense) to replicate curves: every measurement at every checkpoint as
[full sample, 32 delete-one-block jackknife replicates]. numpy only; runs on the worker (or the coordinator).

    python -m patch.dense_curves --run runs/patch-dense/main --meas /workspace-global/induction-dense/meas/main \
        --manifest results/pythia/manifest --out SUMMARY/curves_main.npz

Blocks are block(i) = floor(32 i / F) over the family index i of a cell (F = 8192 for the primary cells, 1024 for the
distance cells): the same rule as pythia.run's spectra and patch.p6's moments, so replicate b of every measurement
of a primary cell leaves out the same families and differences between measurements pair up (dense.order).
Measurements on `eval` families only use their blocks 8..31; their replicates for blocks 0..7 equal the full
estimate (as in dense.order's edge patch).

Output keys (each (n_steps, 33) float64, with '<source>/steps' giving the steps of that source):
  meas/<cell>/{I, D_match, D_control, acc2_match, relpr_mc@S, relpr_mn@S, edge_mc@<lstar>}  dense.order.curves
  meas/<cell>/edge_mc@l, src_mc@l     all-heads source->query value patch (l = 0..5) and source residual patch
                                      (l = 0..6), match - control, eval families (pythia.run's patch.npz)
  p5/<cell>/VP@l.h, KO@l.h            per-head source->query value patch and edge knockout (change of Delta),
                                      match - control, l = 2..5, h = 0..7 or 'all'          (patch.p5 HV, HK)
  p5/<cell>/K@l                       key transfer: source residual at resid_pre.l from the other key condition,
                                      K = (dDelta_control - dDelta_match) / 2, l = 1..5      (patch.p5 KEY)
  p5/<cell>/KZS@l.h                   the same transfer through head h's output at the source, l = 0..3 (KZS)
  att/<cell>/attPT@l.h                previous-token attention A_h[s, sk] of the clean run, mean over the six
                                      prompts, l = 0..3 (does not need a reader of the source); grid = the P5 steps
                                      plus the clean-run steps in <run>/p5att/ (0, 64, ..., 320)
  att/<cell>/attQS@l.h                query->source attention A_h[q, s], match - control, l = 2..5
  p6/<filler>/<unit>/<m>@<comp>       unit in band_le8, band_16_32, band_ge64, prim; m in c_src, a_src, cpool
                                      (bands) at the query site resid_post_<lstar>, cross, dcross (source site
                                      resid_post_<lstar - 1> -> query site), dec_WU and dec_WE at the query site;
                                      comp in mc (match - control), mn (match - norepeat), m (match; decoder only);
                                      c_src_s2, a_src_s2: c_src and a_src at the source-side site
                                      resid_post_<lstar - 1> (before layer lstar reads the source)
  check/<cell>/m0_vs_meas             per P5 step, max |P5 clean margin - meas margin| over the same families
  check/<cell>/I_boot_se_{onset,half} bootstrap SE of I's crossing (dense.order.boot_crossing_se, steps <= window)
  sel/<cell>/HQ_mc (L, nh), sel/<cell>/KZS_K (3, nh), sel/<cell>/HV_all_mc (L,)   step-4096 `select` means, for the
                                      candidate-head rule (from the select-only P5 run in <run>/p5sel/)
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from pythia import prompts as P
from dense.order import boot_crossing_se, curves as meas_curves
from .analyze_p6 import BANDS, DIST, cell_measures, comps

K = 32
CELLS = ["random_decoy-first_q128_d32", "natural_decoy-first_q128_d32"]


def full_and_jack(x: np.ndarray, blocks: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """x (F, ...) per family -> (1 + K, ...): mean over the families in `mask`, then without each block in turn
    (a block with no masked family gives the full estimate)."""
    w = np.ones(len(x)) if mask is None else mask.astype(float)
    x = np.nan_to_num(x)
    wb = w.reshape(-1, *([1] * (x.ndim - 1)))
    tot, n = (wb * x).sum(0), w.sum()
    rows = [tot / n]
    for b in range(K):
        m = blocks == b
        rows.append((tot - (wb[m] * x[m]).sum(0)) / (n - w[m].sum()))
    return np.stack(rows)


def p5_effects(z) -> dict:
    """Per-family match - control effects (F, ...) of the reduced P5 groups (definitions as patch.analyze_p5)."""
    sign = np.tile([1.0, -1.0], 3)
    out = {}
    if "HV" in z.files:
        x = z["HV"].astype(np.float64) * sign.reshape(1, 6, 1, 1)
        c = 0.5 * (x[:, 0::2] + x[:, 1::2])                                # (F, 3, L, nh + 1), toward the donor
        out["HV"] = c[:, 0] - c[:, 1]
    if "HK" in z.files:
        x = z["HK"].astype(np.float64)
        c = x[:, 1::2] - x[:, 0::2]                                        # change of Delta per condition
        out["HK"] = c[:, 0] - c[:, 1]
    if "HQ" in z.files:
        x = z["HQ"].astype(np.float64) * sign.reshape(1, 6, 1, 1)
        c = 0.5 * (x[:, 0::2] + x[:, 1::2])
        out["HQ"] = c[:, 0] - c[:, 1]
    for g in ("KEY", "KZS"):
        if g in z.files:
            x = z[g].astype(np.float64)
            dd = x[:, 1:4:2] - x[:, 0:4:2]                                 # dDelta in [match, control]
            out[g] = 0.5 * (dd[:, 1] - dd[:, 0])                           # transfer K
    return out


def steps_of(d: str) -> list[int]:
    if not os.path.isdir(d):
        return []
    return sorted(int(s[4:]) for s in os.listdir(d) if s.startswith("step") and os.path.exists(f"{d}/{s}/DONE"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder with p5/ and p6/ step folders")
    ap.add_argument("--meas", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--lstar", type=int, default=3)
    ap.add_argument("--max_step", type=int, default=4096)
    ap.add_argument("--window", type=int, default=2048, help="last step for the bootstrap check of I's crossing")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cells, fams, _ = P.load_manifest(a.manifest)
    cells = {c.name: c for c in cells}
    res = {}
    # meas: behaviour, spectra, light patches at every replica checkpoint
    ms = [s for s in steps_of(a.meas) if s <= a.max_step]
    sites = json.load(open(f"{a.meas}/step{ms[0]}/info.json"))["sites"]
    for c in CELLS:
        F = min(cells[c].n, 8192)
        st, cv, I_fam = meas_curves(a.meas, c, F, fams[c]["tok"][:F].astype(np.int64), a.lstar, sites)
        keep = st <= a.max_step
        w = st <= a.window
        bs = boot_crossing_se(st[w], I_fam[:, w])
        for lev in ("onset", "half"):
            res[f"check/{c}/I_boot_se_{lev}"] = np.float64(bs[lev]["se"])
        for m, v in cv.items():
            res[f"meas/{c}/{m}"] = v[keep]
        blocks = np.arange(F) * K // F
        ev = np.zeros(F, bool)
        ev[F // 4:] = True
        E = {f"edge_mc@{l}": [] for l in range(6)} | {f"src_mc@{l}": [] for l in range(7)}
        for s in st[keep]:
            e = np.load(f"{a.meas}/step{s}/patch.npz")[c].astype(np.float64)     # (F, 6, 3, L+1), signed
            pc = 0.5 * (e[:, 0::2] + e[:, 1::2])                                  # (F, 3, kind, L+1)
            mc = pc[:, 0] - pc[:, 1]
            for l in range(6):
                E[f"edge_mc@{l}"].append(full_and_jack(mc[:, 2, l], blocks, ev))
            for l in range(7):
                E[f"src_mc@{l}"].append(full_and_jack(mc[:, 0, l], blocks, ev))
        for m, v in E.items():
            res[f"meas/{c}/{m}"] = np.stack(v)
    res["meas/steps"] = st[keep]
    # P5: per-head patches, key transfer, head output at the source
    for s in steps_of(f"{a.run}/p5sel"):                                         # select-only run: head rule
        assert s == a.max_step, f"select-only P5 at step {s}"
        for c in CELLS:
            z = np.load(f"{a.run}/p5sel/step{s}/p5_{c}.npz")
            assert (z["fam_idx"] < int(z["F_cell"]) // 4).all()
            eff = p5_effects(z)
            res[f"sel/{c}/HQ_mc"] = eff["HQ"].mean(0)
            res[f"sel/{c}/KZS_K"] = eff["KZS"][:, :3].mean(0)
            res[f"sel/{c}/HV_all_mc"] = eff["HV"][:, :, -1].mean(0)
    p5s = steps_of(f"{a.run}/p5")
    curve_steps, cur = [], {}
    for s in p5s:
        for c in CELLS:
            z = np.load(f"{a.run}/p5/step{s}/p5_{c}.npz")
            fi, F = z["fam_idx"], int(z["F_cell"])
            eff = p5_effects(z)
            blocks = fi * K // F
            ev = fi >= F // 4
            assert ev.any(), f"P5 step {s} has no eval family"
            if c == CELLS[0]:
                curve_steps.append(s)
            for l in (2, 3, 4, 5):
                for h in list(range(8)) + ["all"]:
                    col = 8 if h == "all" else h
                    cur.setdefault(f"p5/{c}/VP@{l}.{h}", []).append(full_and_jack(eff["HV"][:, l, col], blocks, ev))
                    cur.setdefault(f"p5/{c}/KO@{l}.{h}", []).append(full_and_jack(eff["HK"][:, l, col], blocks, ev))
            for l in (1, 2, 3, 4, 5):
                cur.setdefault(f"p5/{c}/K@{l}", []).append(full_and_jack(eff["KEY"][:, l], blocks, ev))
            for l in (0, 1, 2, 3):
                for h in range(8):
                    cur.setdefault(f"p5/{c}/KZS@{l}.{h}", []).append(full_and_jack(eff["KZS"][:, l, h], blocks, ev))
            mz = np.load(f"{a.meas}/step{s}/behaviour.npz")
            mm = (mz[f"{c}/logit_C"] - mz[f"{c}/logit_B"])[fi].astype(np.float64)
            cur.setdefault(f"check/{c}/m0_vs_meas", []).append(np.float64(np.abs(mm - z["m0"]).max()))
    res |= {k: np.stack(v) for k, v in cur.items()}
    res["p5/steps"] = np.array(curve_steps)
    # attention of the clean run on the P5 steps plus the early clean-run steps (p5att)
    early = [s for s in steps_of(f"{a.run}/p5att") if s not in curve_steps]
    att_steps = sorted(early + curve_steps)
    cur = {}
    for s in att_steps:
        d = "p5att" if s in early else "p5"
        for c in CELLS:
            z = np.load(f"{a.run}/{d}/step{s}/p5_{c}.npz")
            fi, F = z["fam_idx"], int(z["F_cell"])
            blocks, ev = fi * K // F, fi >= F // 4
            for l in (0, 1, 2, 3):
                for h in range(8):
                    cur.setdefault(f"att/{c}/attPT@{l}.{h}", []).append(
                        full_and_jack(z["att_ssk"][:, :, l, h].astype(np.float64).mean(1), blocks, ev))
            aq = z["att_qs"].astype(np.float64)
            aq = aq[:, 0:2].mean(1) - aq[:, 2:4].mean(1)                          # match - control, (F, L, nh)
            for l in (2, 3, 4, 5):
                for h in range(8):
                    cur.setdefault(f"att/{c}/attQS@{l}.{h}", []).append(full_and_jack(aq[:, l, h], blocks, ev))
    res |= {k: np.stack(v) for k, v in cur.items()}
    res["att/steps"] = np.array(att_steps)
    # P6: alignment measures and decoder in distance bands and the primary cells
    p6s = [s for s in steps_of(f"{a.run}/p6") if s <= a.max_step]
    lq, ls = 1 + a.lstar, a.lstar                       # site index: resid_post_l is index l + 1
    cur = {}
    for s in p6s:
        z = np.load(f"{a.run}/p6/step{s}/p6.npz")
        for filler in ("random", "natural"):
            per = {}
            for d in DIST:
                pre = f"dist/{filler}_decoy-first_q128_d{d}/"
                per[d] = cell_measures(z, pre, d, 128, light=False)
                pl = z[f"pooled/{filler}/lag"].astype(np.float64)
                per[d]["cpool"] = comps(pl[..., d], 1)
            units = {b: {k: np.mean([per[d][k] for d in ds], 0) for k in per[ds[0]]} for b, ds in BANDS.items()}
            units["prim"] = cell_measures(z, f"prim/{filler}_decoy-first_q128_d32/", 32, 128, light=False)
            for u, m in units.items():
                m = dict(m, c_src_s2=m["c_src"], a_src_s2=m["a_src"])
                for name in ("c_src", "a_src", "c_src_s2", "a_src_s2", "cpool", "cross", "dcross", "dec_WU", "dec_WE"):
                    if name not in m:
                        continue
                    r = m[name]
                    if r.shape[0] != 1 + K:                                       # decoder: eval blocks only
                        used = sorted(set((np.arange(1024 if u != "prim" else 8192) // (32 if u != "prim" else 256))
                                          [(1024 if u != "prim" else 8192) // 4:].tolist()))
                        full = np.repeat(r[:1], 1 + K, 0)
                        full[[1 + b for b in used]] = r[1:]
                        r = full
                    v = r[:, :, ls, lq] if name in ("cross", "dcross") else (r[:, :, ls] if name.endswith("_s2")
                                                                           else r[:, :, lq])
                    for cn, ci in (("mc", 3), ("mn", 4)) + ((("m", 0),) if name.startswith("dec") else ()):
                        cur.setdefault(f"p6/{filler}/{u}/{name}@{cn}", []).append(v[:, ci])
    res |= {k: np.stack(v) for k, v in cur.items()}
    res["p6/steps"] = np.array(p6s)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, **res)
    print(f"{a.out}: {os.path.getsize(a.out) / 1e6:.1f} MB; meas {len(st[keep])} steps, p5 {len(curve_steps)}, "
          f"p6 {len(p6s)}", flush=True)


if __name__ == "__main__":
    main()
