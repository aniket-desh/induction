"""Exact checks of the spread runner (spread.run). Exits nonzero if any check fails; tolerances are fixed here.

    python -m spread.checks --run runs/spread-70m --steps 0,1000,143000 --out checks.json \
        [--ref experiments/spread-70m/ref_p6_dnorm.npz] [--direct --source EleutherAI/pythia-70m --device cuda]

On the stored sums of each step (all cells):
 1. delta_g = 0 exactly at every position before the source, every site: sum ||delta_g||^2 == 0 there (and the
    cross sums X_mc, X_cn == 0).
 2. At resid_pre_0 (the token embedding): sum ||delta_g||^2 at the source is the same for g = m, c, n (so D_g = 1
    there after dividing by N), exactly 0 at every other position, and Q = Qnull = 0 at every position, i.e.
    |D_m + D_c - 2 X_mc| and |D_c + D_n - 2 X_cn| <= 1e-12 * D_m(s) (float64 rounding).
 3. At ln_final, query: I_act = (u_C - u_B) . (delta_m - delta_c) equals the family's logit index
    I = Delta_match - Delta_control, Delta_g = m(g-C) - m(g-B), m = logit_C - logit_B, within
    1e-4 * (1 + max |logit_B|, |logit_C| over the family's six prompts) (float32 logits; I_act is float64 from the
    float32 activations).
 5. (--ref, steps in it) E||delta_g||^2 on the two primary cells equals the old P6 run's `dnorm` (8192 families,
    H100): exactly 0 where the old value is 0 (positions before the source), relative difference <= 1e-3 elsewhere
    (different GPU, float32 forward).
With --direct, on one small batch per step (16 families of the d = 32 random-filler primary cell, blocks
idx * 32 // 16):
 4. D_g, Q, Qnull and V_g computed directly in float64 from the cached activations (Q as E||delta_m - delta_c||^2,
    not through X_mc; V by explicit centring, full sample and delete-one-block) equal the accumulated sums,
    relative difference <= 1e-9.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from pythia import prompts as P

PRIM_D32 = ["random_decoy-first_q128_d32", "natural_decoy-first_q128_d32"]


def logit_index(lB: np.ndarray, lC: np.ndarray) -> np.ndarray:
    """(F, 6) readouts -> I = Delta_match - Delta_control per family (float64)."""
    m = lC.astype(np.float64) - lB.astype(np.float64)
    return (m[:, 1] - m[:, 0]) - (m[:, 3] - m[:, 2])


def check_step(z, info: dict, ref=None, step=None) -> dict:
    cells = {c.name: c for c in P.design()}
    out = {}
    for name, F in info["cells"]:
        cell = cells[name.split("/")[1]]
        s = cell.q - cell.d
        D2, Xmc, Xcn = z[f"{name}/D2"].sum(1), z[f"{name}/Xmc"].sum(0), z[f"{name}/Xcn"].sum(0)   # (3,S,T),(S,T)
        r = {}
        r["1_zero_before_source"] = bool((D2[:, :, :s] == 0).all() and (Xmc[:, :s] == 0).all() and (Xcn[:, :s] == 0).all())
        e = D2[:, 0, s]
        q0 = np.abs(D2[0, 0] + D2[1, 0] - 2 * Xmc[0]).max()
        qn0 = np.abs(D2[1, 0] + D2[2, 0] - 2 * Xcn[0]).max()
        r["2_embedding"] = bool(np.abs(e - e[0]).max() <= 1e-12 * e[0] and (np.delete(D2[:, 0], s, -1) == 0).all()
                                and max(q0, qn0) <= 1e-12 * e[0])
        r["2_detail"] = dict(D_at_s=e.tolist(), max_abs_Q_raw=float(q0), max_abs_Qnull_raw=float(qn0))
        lB, lC = z[f"{name}/logit_B"], z[f"{name}/logit_C"]
        I = logit_index(lB, lC)
        err = np.abs(z[f"{name}/I_act"] - I)
        tol = 1e-4 * (1 + np.maximum(np.abs(lB), np.abs(lC)).max(1))
        r["3_index"] = bool((err <= tol).all())
        r["3_detail"] = dict(max_err=float(err.max()), max_err_over_tol=float((err / tol).max()), mean_I=float(I.mean()))
        rk = f"step{step}/{name.split('/')[1]}"
        if ref is not None and name.startswith("prim/") and rk in ref.files:
            old = ref[rk].astype(np.float64)
            new = D2 / z[f"{name}/nf"].sum(1)[:, None, None]
            zero = old == 0
            rel = np.abs(new[~zero] - old[~zero]) / old[~zero]
            r["5_reproduce_p6"] = bool((new[zero] == 0).all() and rel.max() <= 1e-3)
            r["5_detail"] = dict(max_rel=float(rel.max()), median_rel=float(np.median(rel)),
                                 zeros_match=bool((new[zero] == 0).all() and (zero == (new == 0)).all()))
        out[name] = r
    return out


def direct_check(model, cell, fam, n: int = 16) -> dict:
    """Check 4 on one batch: SpreadMoments sums against a direct float64 computation from the same activations."""
    import torch

    from patch.run import allpos
    from .run import SpreadMoments

    idx = np.arange(n)
    blocks = idx * 32 // n
    toks, pos = P.render(cell, fam, idx)
    X, _ = allpos(model, toks, pos["q"], fam["tok"][idx].astype(np.int64))
    S, T, d, s = X.shape[2], X.shape[3], X.shape[4], cell.q - cell.d
    mom = SpreadMoments(S, T, d, cell.q, s, device=model.device)
    mom.update(X, torch.as_tensor(blocks, device=model.device))
    got = {k: v.cpu().numpy() for k, v in mom.raw().items()}
    H = X.double().cpu().numpy()                                           # (n, 6, S, T, d)
    dl = H[:, 1::2] - H[:, 0::2]                                           # (n, 3, S, T, d) delta_m, delta_c, delta_n
    keep = [np.flatnonzero(blocks != b) for b in range(32)]
    rel = lambda a, b: float(np.abs(a - b).max() / np.abs(b).max())
    res = {}
    for k, sel in enumerate([idx] + keep):                                 # full sample, then without block b
        nn = len(sel)
        D = (dl[sel] ** 2).sum(-1).sum(0) / nn                             # (3, S, T)
        Q = ((dl[sel, 0] - dl[sel, 1]) ** 2).sum(-1).sum(0) / (16 * nn)
        Qn = ((dl[sel, 1] - dl[sel, 2]) ** 2).sum(-1).sum(0) / (16 * nn)
        rows = H[sel].reshape(nn, 3, 2, S, T, d).transpose(1, 0, 2, 3, 4, 5).reshape(3, 2 * nn, S, T, d)
        V = ((rows - rows.mean(1, keepdims=True)) ** 2).sum(-1).mean(1)    # (3, S, T)
        bm = np.ones(32, bool) if k == 0 else (np.arange(32) != k - 1)
        nf = got["nf"][0, bm].sum()
        gD = got["D2"][:, bm].sum(1) / nf
        gX = got["Xmc"][bm].sum(0) / nf
        gXn = got["Xcn"][bm].sum(0) / nf
        gQ, gQn = (gD[0] + gD[1] - 2 * gX) / 16, (gD[1] + gD[2] - 2 * gXn) / 16
        r = dict(D=rel(gD, D), Q=rel(gQ, Q), Qnull=rel(gQn, Qn), V=rel(got["V"][k], V), nf=float(nf - nn))
        for key, v in r.items():
            res[key] = max(res.get(key, 0.0), abs(v))
    res["4_direct"] = bool(max(res["D"], res["Q"], res["Qnull"], res["V"]) <= 1e-9 and res["nf"] == 0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", required=True, help="comma list of checkpoint steps (folders step<N>) or folder names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--source", default="EleutherAI/pythia-70m")
    ap.add_argument("--manifest", default="results/pythia/manifest")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    ref = np.load(a.ref) if a.ref else None
    res, ok = {}, True
    for step in a.steps.split(","):                       # checkpoint steps, or folder names (spread.llama runs)
        d = f"{a.run}/step{step}" if step.isdigit() else f"{a.run}/{step}"
        info = json.load(open(f"{d}/info.json"))
        r = check_step(np.load(f"{d}/spread.npz"), info, ref, step)
        if a.direct:
            import torch

            from patch import ckpt
            from pythia.model import Pythia
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            cl, fams, _ = P.load_manifest(a.manifest)
            cell = {c.name: c for c in cl}[PRIM_D32[0]]
            sd, cfg, _ = ckpt.fetch(a.source, int(step))
            r["direct"] = direct_check(Pythia(sd, cfg, a.device), cell, fams[cell.name])
        res[f"step{step}" if step.isdigit() else step] = r
        flags = [v for c in r.values() for k, v in c.items() if k[0].isdigit() and not k.endswith("detail")]
        ok &= all(flags)
        print(f"step {step}: {sum(flags)}/{len(flags)} checks pass", flush=True)
        for c, v in r.items():
            bad = [k for k, x in v.items() if k[0].isdigit() and not k.endswith("detail") and not x]
            if bad:
                print(f"  FAIL {c}: {bad} {json.dumps({k: x for k, x in v.items() if k.endswith('detail') or k in ('D', 'Q', 'Qnull', 'V')})}", flush=True)
    res["all_pass"] = bool(ok)
    json.dump(res, open(a.out, "w"), indent=1)
    print("ALL PASS" if ok else "SOME CHECK FAILED", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
