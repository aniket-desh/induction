"""Summary of a spread run (spread.run): every ratio with a delete-one-block jackknife, and the stage gate.

    python -m spread.analyze --run runs/spread-70m --out experiments/spread-70m/summary [--checks checks.json]

From the per-block sums of each step and cell (K = 32 blocks, paired across steps, conditions and cells because
block = family index * 32 // F everywhere), for the full sample and each delete-one-block replicate:

    D_g = sum ||delta_g||^2 / n,  X_mc = sum delta_m . delta_c / n,  X_cn likewise     (n = families)
    Qraw = (D_m + D_c - 2 X_mc) / 16 = E||delta_m - delta_c||^2 / 16,  Qnull_raw = (D_c + D_n - 2 X_cn) / 16
    N = D_m at resid_pre_0, position s (= E||e_C - e_B||^2, the same for every g; exact check 2)

Two normalisations, both stored ('N' and 'V'):
    'N':  D_g / N,       Qraw / N,              Qnull_raw / N
    'V':  D_g / (2 V_g), Qraw / (V_m + V_c),    Qnull_raw / (V_c + V_n)
2 V_g is E||h - h'||^2 for two independent rows of condition g at that site and position, so D_g / (2 V_g) is the
swap's squared displacement as a fraction of the spread between unrelated prompts; for Q the denominator is 2 times
the mean V of the two conditions involved.
Quantities, axis 'qty': [D_m, D_c, D_n, Q, Qnull]. Each stored as [estimate, lo, hi] with lo/hi the 95% normal
jackknife interval (pythia.common.jackknife). Differences, axis 'diff': [Q - Q(step 0), Q - Qnull,
Qnull - Qnull(step 0), D_m - D_c], jackknifed on the paired replicates, stored at the query and the source only. I = Delta_match - Delta_control from the
logits, mean over families, same blocks.

Jump layer: the layer l whose output adds most to Q at the query, inc_l = Q(resid_post_l) - Q(resid_post_{l-1})
(Q(resid_pre_0) = 0 for l = 0), under each normalisation; stored per cell and step as the argmax over l of the
full-sample increments ('jump_<k>', a layer index) and the number of the 32 delete-one-block replicates whose argmax
agrees ('jump_agree_<k>'), plus every increment with its interval ('inc_<k>', (cells, steps, L, 3)).

Second baseline for Q at the query (added after the definition, at the planning session's request; it does not change
the gate): Q at q - 1 and the mean of Q over the filler positions strictly between s and q. Those positions hold the
same tokens in match and control, so Q there is only what the key-by-value mixing at the source passes on to every
later position, which Q at the query also contains; Qnull (control vs norepeat, the same key D before the source) has
none of it. Series at POS = [q, s, q-1, filler mean]; 'ratio_<k>' = [Q(q)/Q(q-1), Q(q)/Q(filler mean)] per cell, step
and site, jackknifed.

Outputs: summary.npz (series at POS for every cell, step and site; position x site maps of
the d = 32 primary cells at MAP_STEPS), gate.json (the stage gate, below), and a short tables.md.

Gate ("solid", fixed in the definition): every exact check passes; in both d = 32 primary cells, at step 1000, at
some site from resid_post_3 on (resid_post_3..5, ln_final), Q at the query (normalisation 'N') exceeds both Q at
step 0 and Qnull at step 1000, with the jackknife intervals of both differences excluding 0; and the same holds in
at least five of the seven distance cells of each filler.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from pythia import prompts as P
from pythia.common import jackknife

QTY = ["D_m", "D_c", "D_n", "Q", "Qnull"]
DIFF = ["Q-Q0", "Q-Qnull", "Qnull-Qnull0", "Dm-Dc"]
MAP_STEPS = [0, 256, 512, 1000, 2000, 4000, 16000, 143000]
GATE_STEP, GATE_SITES = 1000, ["resid_post_3", "resid_post_4", "resid_post_5", "ln_final"]


def reps(t: np.ndarray, ax: int) -> np.ndarray:
    """Per-block sums with blocks on axis `ax` -> (K+1, ...): row 0 the total, row b+1 the total without block b."""
    t = np.moveaxis(t, ax, 0)
    tot = t.sum(0)
    return np.concatenate([tot[None], tot[None] - t], 0)


def cell_quantities(z, name: str, s: int) -> dict:
    """{'N': (K+1, 5, S, T), 'V': (K+1, 5, S, T), 'N_emb': (K+1,), 'I': (K+1,)} replicates for one cell."""
    nf = reps(z[f"{name}/nf"][0], 0)                                   # (K+1,)
    inv = 1.0 / nf[:, None, None]
    D2 = reps(z[f"{name}/D2"], 1)                                      # (K+1, 3, S, T) sums
    Xmc, Xcn = reps(z[f"{name}/Xmc"], 0), reps(z[f"{name}/Xcn"], 0)
    # combine the sums before dividing, so that Q = 0 exactly where delta_m = delta_c (embedding; exact check 2)
    Q = (D2[:, 0] + D2[:, 1] - 2 * Xmc) * inv / 16
    Qn = (D2[:, 1] + D2[:, 2] - 2 * Xcn) * inv / 16
    D = D2 * inv[:, None]
    raw = np.concatenate([D, Q[:, None], Qn[:, None]], 1)              # (K+1, 5, S, T)
    N = D[:, 0, 0, s]
    V = z[f"{name}/V"]                                                 # (K+1, 3, S, T)
    den_V = np.stack([2 * V[:, 0], 2 * V[:, 1], 2 * V[:, 2], V[:, 0] + V[:, 1], V[:, 1] + V[:, 2]], 1)
    F = len(z[f"{name}/I_act"])
    from .checks import logit_index
    I = logit_index(z[f"{name}/logit_B"], z[f"{name}/logit_C"])
    K = z[f"{name}/nf"].shape[1]                                       # 32 (1 in the Llama precision runs)
    blk = np.arange(F) * K // F
    Ib = np.bincount(blk, I, minlength=K)
    I_r = reps(Ib, 0) / nf
    return {"N": raw / N[:, None, None, None], "V": raw / den_V, "N_emb": N, "I": I_r, "raw": raw}


POS = ["q", "s", "q-1", "filler mean (s, q)"]


def at_positions(x: np.ndarray, q: int, s: int) -> np.ndarray:
    """(K+1, 5, S, T) -> (K+1, 4, S, 5) at POS: the query, the source, the position before the query, and the mean
    over the filler positions strictly between s and q (in decoy-first cells every one of them is filler)."""
    y = np.stack([x[..., q], x[..., s], x[..., q - 1], x[..., s + 1:q].mean(-1)], 1)        # (K+1, 4, 5, S)
    return y.transpose(0, 1, 3, 2)


def jk(r: np.ndarray) -> np.ndarray:
    """(K+1, ...) replicates -> (..., 3) [estimate, lo, hi]."""
    j = jackknife(r[0], r[1:])
    return np.stack([j["est"], j["lo"], j["hi"]], -1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checks", nargs="*", default=[], help="checks.json files from spread.checks")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    steps = sorted(int(d[4:]) for d in os.listdir(a.run) if d.startswith("step") and os.path.exists(f"{a.run}/{d}/DONE"))
    info0 = json.load(open(f"{a.run}/step{steps[0]}/info.json"))
    cells = [c for c, _ in info0["cells"]]
    nfam = dict(info0["cells"])
    sites = info0["sites"]
    design = {c.name: c for c in P.design()}
    cd = {c: design[c.split("/")[1]] for c in cells}
    pos = {c: [cd[c].q, cd[c].q - cd[c].d] for c in cells}                      # [query, source]
    nC, nT, nS = len(cells), len(steps), len(sites)
    P4 = len(POS)
    ser = {k: np.zeros((nC, nT, P4, nS, 5, 3), np.float32) for k in ("N", "V")}
    dif = {k: np.zeros((nC, nT, 2, nS, 4, 3), np.float32) for k in ("N", "V")}     # at [q, s] only (size)
    ratio = {k: np.zeros((nC, nT, 2, nS, 3), np.float32) for k in ("N", "V")}   # Q(q)/Q(q-1), Q(q)/Q(filler mean)
    raw_q = np.zeros((nC, nT, 2, nS, 5, 3), np.float32)                         # unnormalised, at [q, s]
    L = nS - 2                                                                    # sites: embedding, L layers, ln_final
    inc = {k: np.zeros((nC, nT, L, 3), np.float32) for k in ("N", "V")}
    jump = {k: np.zeros((nC, nT), np.int16) for k in ("N", "V")}
    agree = {k: np.zeros((nC, nT), np.int16) for k in ("N", "V")}
    Iser, Nser = np.zeros((nC, nT, 3), np.float32), np.zeros((nC, nT, 3), np.float32)
    prim = [c for c in cells if c.startswith("prim/")]
    maps = {k: np.full((len(prim), len(MAP_STEPS), 5, nS, cd[prim[0]].T), np.nan, np.float32) for k in ("N", "V")}
    base = {}                                                                     # step-0 replicates per cell
    assert steps[0] == 0, "step 0 is needed for every since-step-0 difference"
    for ti, step in enumerate(steps):
        z = np.load(f"{a.run}/step{step}/spread.npz")
        for ci, c in enumerate(cells):
            qs = pos[c]
            r = cell_quantities(z, c, qs[1])
            Iser[ci, ti], Nser[ci, ti] = jk(r["I"]), jk(r["N_emb"])
            raw_q[ci, ti] = jk(at_positions(r["raw"], *qs)[:, :2])
            for k in ("N", "V"):
                x = at_positions(r[k], *qs)                                       # (K+1, 4, S, 5)
                ratio[k][ci, ti] = jk(np.stack([x[:, 0, :, 3] / x[:, 2, :, 3], x[:, 0, :, 3] / x[:, 3, :, 3]], 1))
                if step == 0:
                    base[(c, k)] = x
                b = base[(c, k)]
                d = np.stack([x[:, :2, :, 3] - b[:, :2, :, 3], x[:, :2, :, 3] - x[:, :2, :, 4], x[:, :2, :, 4] - b[:, :2, :, 4],
                              x[:, :2, :, 0] - x[:, :2, :, 1]], -1)
                ser[k][ci, ti], dif[k][ci, ti] = jk(x), jk(d)
                Qq = r[k][:, 3, :, qs[0]]                                         # (K+1, S) Q at the query per site
                dl = Qq[:, 1:L + 1] - Qq[:, :L]                                   # (K+1, L) increment of layer l
                inc[k][ci, ti] = jk(dl)
                jump[k][ci, ti] = np.argmax(dl[0])
                agree[k][ci, ti] = (np.argmax(dl[1:], 1) == jump[k][ci, ti]).sum()
                if c in prim and step in MAP_STEPS:
                    maps[k][prim.index(c), MAP_STEPS.index(step)] = r[k][0]
        print(f"step {step} summarised", flush=True)
    np.savez_compressed(f"{a.out}/summary.npz", steps=np.array(steps), cells=np.array(cells), sites=np.array(sites),
                        nfam=np.array([nfam[c] for c in cells]), d=np.array([cd[c].d for c in cells]),
                        qty=np.array(QTY), diff=np.array(DIFF), map_steps=np.array(MAP_STEPS), map_cells=np.array(prim),
                        I=Iser, N_emb=Nser, raw=raw_q, positions=np.array(POS),
                        **{f"ratio_{k}": v for k, v in ratio.items()},
                        **{f"ser_{k}": v for k, v in ser.items()}, **{f"diff_{k}": v for k, v in dif.items()},
                        **{f"map_{k}": v for k, v in maps.items()}, **{f"inc_{k}": v for k, v in inc.items()},
                        **{f"jump_{k}": v for k, v in jump.items()}, **{f"jump_agree_{k}": v for k, v in agree.items()})
    gate(a, steps, cells, sites, nfam, dif, ser, Iser)


def gate(a, steps, cells, sites, nfam, dif, ser, Iser):
    """The stage-B/C gate, with the numbers behind it, to gate.json; and tables.md."""
    checks = [json.load(open(f)) for f in a.checks]
    checks_ok = bool(checks) and all(c.get("all_pass") for c in checks)
    out = {"checks_files": a.checks, "checks_pass": checks_ok, "step": GATE_STEP, "sites": GATE_SITES,
           "normalisation": "N", "cells": {}}
    if GATE_STEP not in steps:
        out["gate"] = False
        out["reason"] = f"step {GATE_STEP} missing"
        json.dump(out, open(f"{a.out}/gate.json", "w"), indent=1)
        return
    ti = steps.index(GATE_STEP)
    si = [sites.index(s) for s in GATE_SITES]
    for ci, c in enumerate(cells):
        d = dif["N"][ci, ti, 0]                                                  # query: (S, 4, 3)
        per = {sites[j]: dict(Q=ser["N"][ci, ti, 0, j, 3].tolist(), Qnull=ser["N"][ci, ti, 0, j, 4].tolist(),
                              Q_minus_Q0=d[j, 0].tolist(), Q_minus_Qnull=d[j, 1].tolist(),
                              passes=bool(d[j, 0, 1] > 0 and d[j, 1, 1] > 0)) for j in si}
        out["cells"][c] = dict(n_families=int(nfam[c]), passes=any(v["passes"] for v in per.values()), sites=per,
                               I=Iser[ci, ti].tolist())
    prim_ok = all(out["cells"][c]["passes"] for c in cells if c.startswith("prim/"))
    lag = {}
    for filler in ("random", "natural"):
        dc = [c for c in cells if c.startswith(f"dist/{filler}")]
        lag[filler] = dict(n_pass=sum(out["cells"][c]["passes"] for c in dc), n_cells=len(dc))
    lag_ok = all(v["n_pass"] >= 5 for v in lag.values())
    out.update(primary_pass=prim_ok, lag_cells=lag, lag_pass=lag_ok, gate=bool(checks_ok and prim_ok and lag_ok))
    json.dump(out, open(f"{a.out}/gate.json", "w"), indent=1)
    lines = [f"# Gate at step {GATE_STEP} (Q at the query, normalisation N; [lo, hi] = 95% jackknife)", "",
             f"checks pass: {checks_ok}; primary cells pass: {prim_ok}; lag cells: {lag}; **gate: {out['gate']}**", "",
             "| cell | F | site | Q | Q - Q(0) | Q - Qnull | pass |", "|---|---|---|---|---|---|---|"]
    f = lambda v: f"{v[0]:.4g} [{v[1]:.3g}, {v[2]:.3g}]"
    for c, v in out["cells"].items():
        for s, w in v["sites"].items():
            lines.append(f"| {c} | {v['n_families']} | {s} | {f(w['Q'])} | {f(w['Q_minus_Q0'])} | {f(w['Q_minus_Qnull'])} | {w['passes']} |")
    open(f"{a.out}/tables.md", "w").write("\n".join(lines) + "\n")
    print(f"gate: {out['gate']} (checks {checks_ok}, primary {prim_ok}, lag {lag})", flush=True)


if __name__ == "__main__":
    main()
