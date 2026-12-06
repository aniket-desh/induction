"""Reduce P5 outputs (`p5_<cell>.npz` per step) to small summary files. Runs on the worker (uses the GPU for the
bootstrap if there is one); also runs on the coordinator for a few families.

    python -m patch.analyze_p5 --run runs/X/p5 --out SUMMARY_DIR

Per-family effects (F families; conditions match, control, norepeat; see patch.p5 for the patch groups):
  * B<->C groups R, Rshuf, HQ, HV: per prompt eff = sign * (m_p - m0), sign +1 for a B recipient, -1 for C
    (positive = toward the donor's source token); per family the mean of the two directions.
  * HK (edge knockout, no donor): the change in Delta = m(C) - m(B) of the condition: raw_C - raw_B.
    Negative = the knockout removes part of the effect of the source token.
  * match<->control groups KEY, KEYsk, KZS, KES: the change in Delta of the recipient condition, for match and
    control, and the transfer  K = (dDelta_control - dDelta_match) / 2: the mean over the two directions of how
    much of the key-dependent effect moves with the patched activation (positive = the patched activation from the
    other key condition makes match behave like control and control like match). I itself for comparison.
Comparisons (comp axis): B<->C and HK groups [match, control, norepeat, match - control, match - norepeat];
match<->control groups [dDelta_match, dDelta_control, K].

Inference: paired bootstrap over families, 10 000 resamples, 95% percentile intervals; the same resample indices at
every step (pythia.analyze.boot_weights), separately on `select` (first 25%) and `eval` families. Recovery
fraction (effect / Delta of the condition) only where Delta's interval excludes 0 and its mean exceeds 0.5 logits
(PLAN.md P5), as a ratio of bootstrap means.

Selections fixed before the full run (on `select`, reported on `eval`):
  lstar      layer maximising the all-heads source->query value patch (match - control) at the last step (PLAN P4)
  heads_q    candidate copying heads: for each reference step (1000 and the last step), every head whose per-head
             query-output patch (match - control) is at least 20% of the largest head's; union over the two steps
  heads_prev candidate previous-token heads: same rule on the per-head source-position patch K (KZS), layers < lstar

Cells: the two decoy-first primary cells (8192 families) and the two source-first d = 32 cells (1024 families),
where the decoy pair lies between source and query so decoy patches are informative. Selections (lstar, heads) are
recorded per cell; the ones used in the write-up are those of the random decoy-first primary cell.

Outputs: p5_summary.npz ('<cell>/<split>/<group>' (n_steps, comp, ..., [mean, lo, hi]), '<cell>/<split>/beh'
(n_steps, [Dm, Dc, Dn, I, I_n], 3), '<cell>/<split>/frac_<group>' recovery fractions, '<cell>/att_qs',
'<cell>/att_ssk' (n_steps, cond, L, nh) means, 'headsum' check, 'steps'), p5_selection.json.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from pythia import prompts as P
from pythia.analyze import boot_weights, onset

BC_GROUPS = ["R", "Rshuf", "HQ", "HV"]
KEY_GROUPS = ["KEY", "KEYsk", "KZS", "KES"]
COMPS5 = ["match", "control", "norepeat", "m-c", "m-n"]
COMPS_KEY = ["dDelta_match", "dDelta_control", "K"]
REF_STEPS = (1000, 143000)
HEAD_FRAC = 0.2


def family_effects(z) -> dict:
    """Per-family effect arrays (F, comp, ...) for every group, from one p5_<cell>.npz."""
    sign = np.tile([1.0, -1.0], 3).reshape(1, 6, *([1] * 0))
    out = {}
    m0 = z["m0"].astype(np.float64)
    D = m0[:, 1::2] - m0[:, 0::2]                                         # (F, 3)
    beh = np.stack([D[:, 0], D[:, 1], D[:, 2], D[:, 0] - D[:, 1], D[:, 0] - D[:, 2]], 1)
    out["beh"] = beh
    for g in BC_GROUPS + ["HK"]:
        x = z[g].astype(np.float64)                                       # (F, 6, ...)
        if g == "Rshuf":
            x = np.where(z["shuf_collide"].reshape(*z["shuf_collide"].shape, *([1] * (x.ndim - 2))), np.nan, x)
        if g == "HK":
            c = x[:, 1::2] - x[:, 0::2]                                   # change in Delta per condition
        else:
            s = sign.reshape(1, 6, *([1] * (x.ndim - 2)))
            e = s * x
            c = 0.5 * (e[:, 0::2] + e[:, 1::2])                           # (F, 3, ...)
        out[g] = np.stack([c[:, 0], c[:, 1], c[:, 2], c[:, 0] - c[:, 1], c[:, 0] - c[:, 2]], 1)
    for g in KEY_GROUPS:
        x = z[g].astype(np.float64)
        dd = x[:, 1:4:2] - x[:, 0:4:2]                                    # (F, 2, ...) [match, control]
        out[g] = np.stack([dd[:, 0], dd[:, 1], 0.5 * (dd[:, 1] - dd[:, 0])], 1)
    return out


class Boot:
    """Bootstrap means with fixed resample weights; torch on GPU if available, else numpy."""

    def __init__(self, F: int, seed: int = 0, gpu: bool = False):
        self.W = boot_weights(F, seed)                                    # (NB, F)
        self.torch = None
        if gpu:                                                           # never import torch on the coordinator
            import torch
            self.torch = torch
        if self.torch is not None:
            self.Wt = self.torch.as_tensor(self.W, device="cuda", dtype=self.torch.float64)

    def means(self, X: np.ndarray):
        """X (F, M) -> point (M,), bootstrap means (NB, M). NaN rows are dropped per column by reweighting."""
        ok = np.isfinite(X)
        Xz = np.where(ok, X, 0.0)
        if self.torch is not None:
            t = self.torch
            Xt, Ot = t.as_tensor(Xz, device="cuda"), t.as_tensor(ok.astype(np.float64), device="cuda")
            bm = ((self.Wt @ Xt) / (self.Wt @ Ot)).cpu().numpy()
        else:
            bm = (self.W @ Xz) / (self.W @ ok)
        return Xz.sum(0) / ok.sum(0), bm


def summarise(eff: dict, idx: np.ndarray, boot: Boot) -> dict:
    """Mean and 95% interval of every effect over families `idx`, plus recovery fractions."""
    keys = list(eff)
    shapes = {k: eff[k].shape[1:] for k in keys}
    X = np.concatenate([eff[k][idx].reshape(len(idx), -1) for k in keys], 1)
    pt, bm = boot.means(X)
    lo, hi = np.nanpercentile(bm, [2.5, 97.5], axis=0)
    res, o = {}, 0
    for k in keys:
        n = int(np.prod(shapes[k]))
        res[k] = np.stack([pt[o:o + n], lo[o:o + n], hi[o:o + n]], -1).reshape(*shapes[k], 3)
        if k in BC_GROUPS:                                               # recovery fraction for match/control/norepeat
            fr = np.full(shapes[k] + (3,), np.nan)
            assert keys[0] == "beh"
            bD = bm[:, :5]                                                # beh comps are the first 5 columns
            for c in range(3):
                b = res["beh"][c]
                okD = (b[1] > 0 or b[2] < 0) and abs(b[0]) > 0.5
                if not okD:
                    continue
                num = bm[:, o:o + n].reshape(-1, *shapes[k])[:, c]
                f_b = num / bD[:, c].reshape(-1, *([1] * (num.ndim - 1)))
                f_pt = res[k][c, ..., 0] / res["beh"][c, 0]
                fr[c] = np.stack([f_pt, *np.nanpercentile(f_b, [2.5, 97.5], axis=0)], -1)
            res["frac_" + k] = fr
        o += n
    return res


def select_heads(sumsel: dict, steps: list[int], key: str, comp: int, layers=None) -> list[list[int]]:
    """Heads with effect >= HEAD_FRAC x the largest head's at each reference step (select split); union."""
    chosen = set()
    for rs in REF_STEPS:
        if rs not in steps:
            continue
        e = sumsel[key][steps.index(rs), comp, ..., 0]                   # (L, nh)
        if layers is not None:
            e = e[:layers]
        mx = np.nanmax(e)
        if mx <= 0:
            continue
        for l, h in zip(*np.where(e >= HEAD_FRAC * mx)):
            chosen.add((int(l), int(h)))
    return sorted([list(x) for x in chosen])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0, help="bootstrap on the GPU (worker only)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    steps = sorted(int(d[4:]) for d in os.listdir(a.run) if d.startswith("step") and os.path.exists(f"{a.run}/{d}/DONE"))
    info = {s: json.load(open(f"{a.run}/step{s}/info.json")) for s in steps}
    cells = [c for c in ("random_decoy-first_q128_d32", "natural_decoy-first_q128_d32",
                         "random_source-first_q128_d32", "natural_source-first_q128_d32")
             if os.path.exists(f"{a.run}/step{steps[-1]}/p5_{c}.npz")]
    out, sel_json = {"steps": np.array(steps)}, {"steps": steps, "revisions": {s: info[s].get("commit") or info[s].get("weights_sha256") for s in steps}}
    headsum = {}
    for cell in cells:
        per_split = {"select": [], "eval": []}
        att = {"att_qs": [], "att_ssk": []}
        boots = {}
        for s in steps:
            z = np.load(f"{a.run}/step{s}/p5_{cell}.npz")
            F = len(z["m0"])
            sl, ev = P.split(F)
            idx = {"select": np.arange(F)[sl], "eval": np.arange(F)[ev]}
            if not boots:
                boots = {k: Boot(len(v), seed=1 + i, gpu=bool(a.gpu)) for i, (k, v) in enumerate(idx.items())}
            eff = family_effects(z)
            for k in per_split:
                per_split[k].append(summarise(eff, idx[k], boots[k]))
            for k in att:
                x = z[k][idx["eval"]].astype(np.float64)
                att[k].append(0.5 * (x[:, 0::2] + x[:, 1::2]).mean(0))   # (3, L, nh)
            # head-sum check on eval: sum of per-head value patches vs the all-heads patch, per layer, match
            hv = eff["HV"][idx["eval"]]
            headsum[f"{cell}/step{s}"] = dict(sum_heads=hv[:, 0, :, :-1].sum(-1).mean(0).tolist(),
                                              all_heads=hv[:, 0, :, -1].mean(0).tolist())
        for k, lst in per_split.items():
            for g in lst[0]:
                out[f"{cell}/{k}/{g}"] = np.stack([d[g] for d in lst]).astype(np.float32)
        for k, lst in att.items():
            out[f"{cell}/{k}"] = np.stack(lst).astype(np.float32)
        sumsel = {g: out[f"{cell}/select/{g}"] for g in ("HV", "HQ", "KZS")}
        last = len(steps) - 1
        lstar = int(np.nanargmax(sumsel["HV"][last, 3, :, -1, 0]))
        heads_q = select_heads(sumsel, steps, "HQ", 3)
        heads_prev = select_heads(sumsel, steps, "KZS", 2, layers=lstar)
        # onsets over the P5 checkpoints (coarse) for the key eval series
        ev = {g: out[f"{cell}/eval/{g}"] for g in ("beh", "HV", "R", "KZS", "KEY")}
        ons = {}
        def add(name, x):
            ons[name] = {f: onset(steps, x[:, 0], x[:, 1], x[:, 2], f) for f in (0.1, 0.5)}
        add("I", ev["beh"][:, 3])
        add(f"edge_all_l{lstar}_m-c", ev["HV"][:, 3, lstar, -1])
        add(f"src_resid_l{lstar}_m-c", ev["R"][:, 3, P5_POS.index("s"), lstar])
        add(f"key_resid_s_l{lstar}_K", ev["KEY"][:, 2, lstar])
        for (l, h) in heads_q:
            add(f"edge_L{l}H{h}_m-c", ev["HV"][:, 3, l, h])
        for (l, h) in heads_prev:
            add(f"prevhead_L{l}H{h}_K", ev["KZS"][:, 2, l, h])
        sel_json[cell] = dict(lstar=lstar, heads_q=heads_q, heads_prev=heads_prev, onsets_p5_steps=ons)
    np.savez_compressed(f"{a.out}/p5_summary.npz", **out)
    sel_json["headsum"] = headsum
    json.dump(sel_json, open(f"{a.out}/p5_selection.json", "w"), indent=1)
    sz = os.path.getsize(f"{a.out}/p5_summary.npz") / 1e6
    print(f"p5_summary.npz {sz:.1f} MB; selection: " + json.dumps({c: {k: sel_json[c][k] for k in ('lstar', 'heads_q', 'heads_prev')} for c in cells}))
    assert sz < 20, "summary too large for git"


P5_POS = ["pre", "dk", "dv", "sk", "s", "mid", "q"]

if __name__ == "__main__":
    main()
