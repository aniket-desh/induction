"""Exact checks for P5 and P6, run on a GPU worker. One line per check; exits nonzero on any failure.

    python -m patch.checks --manifest MANIFEST --out DIR --steps 0,1000,143000 [--source EleutherAI/pythia-70m]

P5 (per step, first n families of each primary cell):
  self-patch     every patch group with donor = recipient changes nothing (all groups but the knockout HK); this
                 catches a hook that writes the wrong prompt's values, not a consistently wrong position or head
  W_O identity   per-head patches HQ (query) and KZS (source) equal a residual patch at resid_pre.{l+1} of
                 W_O[:, head] dz (exact for parallel-residual blocks; checks the head and position indexing)
  src l=0        residual patch at the source at l = 0, signed, equals Delta of the condition per prompt
  query l=L      residual patch at the query at l = L, signed, equals Delta (positive control)
  pre-source     residual patches at positions before the source (pre, dk, dv, sk in decoy-first cells; pre, sk in
                 source-first cells), identical in the B and C prompts, are 0 at every layer
  key l=0        match<->control patch of the source position at l = 0 is 0 (same token S in both)
  edge = measure the all-heads source->query value patch (HV column nh) equals pythia.measure's 'edge' patch
  head sum       sum over heads of the per-head value patches against the all-heads patch: reported, not tested
                 (it is exact only to first order, because later layers respond nonlinearly)
P6:
  synthetic autocorrelation: rows x_p = a_p z + e_p with known a_p give c(tau) = a_p a_q / sqrt((a_p^2+s^2)(a_q^2+s^2))
  pooling        Moments.add of two halves equals Moments over all rows
  identities     c(0) = 1; cross(l,l) = c_l(d); dcross(l,l) = dlag_l(d); delta = 0 before the source
  decoder        synthetic data with a linear code of U[S] decodes unseen tokens (accuracy > 0.95); with permuted
                 targets accuracy is 0.5 within 4 SE; on the real query activations the label-shuffled decoder is
                 0.5 within 4 SE at every step and site (step-0 accuracies are printed for the leak question)
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

from pythia import prompts as P
from pythia.measure import run_batch as light_batch
from pythia.model import Pythia
from . import ckpt, p5, p6
from .run import PRIMARY, P5_CELLS, allpos, targets

results = []
# Amendment (patch-pilot, 2026-12-02): the W_O identity in float32 missed by 0.012-0.021 logits at step 143000
# (3e-6 at step 0, 4e-5 at step 1000), where the network amplifies float32 round-off (see pythia70m-pilot P0). The
# identity is tested exactly in float64; in float32 the tolerance is 2e-3 x max|m0| (0.05 logits at max|m0| = 25).
WO_TOL32 = 2e-3


def report(name, ok, **kw):
    results.append(dict(check=name, ok=bool(ok), **kw))
    print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(kw, default=float), flush=True)


def synthetic_p6(dev):
    g = torch.Generator(device="cpu").manual_seed(1)
    nf, T, d, S = 4096, 9, 16, 1
    q, s = T - 1, 3
    a = torch.linspace(0.2, 1.5, T, dtype=torch.float64)
    sn = 0.7
    z = torch.randn(nf, 6, 1, 1, d, generator=g, dtype=torch.float64)
    e = torch.randn(nf, 6, S, T, d, generator=g, dtype=torch.float64) * sn
    X = (a.view(1, 1, 1, T, 1) * z + e + 3.0).float().to(dev)           # constant offset tests the centring
    blk = torch.arange(nf, device=dev) * p6.K_BLOCKS // nf
    m = p6.Moments(S, T, d, q, s, device=dev)
    m.update(X, blk)
    co = m.coefficients()
    tau = np.arange(q + 1)
    an = (a[q - tau] * a[q] / torch.sqrt((a[q - tau] ** 2 + sn**2) * (a[q] ** 2 + sn**2))).numpy()
    an[0] = 1.0                                         # tau = 0: the noise term is shared, c(0) = 1 by definition
    err = np.abs(co["lag"][0, :, 0] - an[None]).max()
    report("P6 synthetic autocorrelation", err < 0.03, max_abs_err=err, n=2 * nf)
    half = nf // 2
    m1 = p6.Moments(S, T, d, q, None, ref=m.ref, device=dev)
    m2 = p6.Moments(S, T, d, q, None, ref=m.ref, device=dev)
    m1.update(X[:half], blk[:half])
    m2.update(X[half:], blk[half:])
    m1.add(m2)
    err = np.abs(m1.coefficients()["lag"] - co["lag"]).max()
    report("P6 pooling equals joint moments", err < 1e-5, max_abs_err=err)
    # decoder on synthetic data: query activation = M U[S] + noise
    V, F = 2000, 2048
    U = torch.randn(V, d, generator=g).to(dev)
    tok = torch.stack([torch.randperm(V, generator=g)[:6] for _ in range(F)]).to(dev)
    M = torch.randn(d, d, generator=g).to(dev)
    act = torch.zeros(F, 6, 1, d, device=dev)
    for ci in range(6):
        Sx = tok[:, 1 if ci % 2 == 0 else 2]
        act[:, ci, 0] = U[Sx] @ M + 0.5 * torch.randn(F, d, generator=g).to(dev)
    sel, ev = P.split(F)
    dec = p6.decode(act, tok, {"U": U}, np.arange(F)[sel], np.arange(F)[ev])
    acc = np.nanmean(dec["acc_U"], 0)[:, 0]
    sh = np.nanmean(dec["accshuf_U"], 0)[:, 0]
    nok = int(dec["unseen_eval"].sum())
    se = 0.5 / np.sqrt(nok)
    report("P6 decoder synthetic signal", bool((acc > 0.95).all()), acc=acc.tolist(), n_unseen=nok)
    report("P6 decoder synthetic shuffled", bool((np.abs(sh - 0.5) < 4 * se).all()), acc=sh.tolist(), se=se)


def to_double(model):
    """A float64 copy of a Pythia model (for checking identities that are exact in exact arithmetic)."""
    import copy
    m = copy.copy(model)
    dbl = lambda t: t.double() if torch.is_tensor(t) else t
    m.W_E, m.W_U = dbl(model.W_E), dbl(model.W_U)
    m.lnf = tuple(dbl(t) for t in model.lnf)
    m.blocks = [{k: (tuple(dbl(t) for t in v) if isinstance(v, tuple) else dbl(v)) for k, v in b.items()}
                for b in model.blocks]
    m._rot = {}
    return m


@torch.no_grad()
def wo_check(model, toks, pos, tok, o):
    """Pythia's blocks are parallel-residual (x_{l+1} = x_l + attn(LN1 x_l) + mlp(LN2 x_l)), so replacing head h's
    z at one position p changes resid_pre.{l+1} at p by exactly W_O[:, h] dz and nothing else. HQ (p = q, B<->C
    partner) and KZS (p = s, match<->control donor) must therefore equal a residual patch of that vector."""
    dev = model.device
    n, Pn, T = toks.shape
    N = n * Pn
    L, nh, hs = model.L, model.nh, model.hs
    rep = lambda x: torch.as_tensor(np.repeat(np.asarray(x), Pn, axis=0), device=dev)
    q, s = rep(pos["q"]), rep(pos["s"])
    tk = rep(tok).long()
    r = torch.arange(N, device=dev)
    ci = r % Pn
    partner = r - ci + (ci ^ 1)
    cpart = torch.where(ci < 4, r - ci + (ci ^ 2), r)
    cache = {f"resid_pre.{l}": None for l in range(L + 1)} | {f"z.{l}": None for l in range(L)}
    lg = model.forward(torch.as_tensor(toks.reshape(N, T), device=dev), readout_pos=q, cache=cache)
    m0 = lg[r, tk[:, 2]] - lg[r, tk[:, 1]]
    worst = 0.0
    for l in range(L):
        Z = cache[f"z.{l}"]
        for h in range(nh):
            WOh = model.blocks[l]["WO"][:, h * hs:(h + 1) * hs]                 # (d, hs)
            for g, p, donor in (("HQ", q, partner), ("KZS", s, cpart)):
                xr = cache[f"resid_pre.{l + 1}"].clone()
                xr[r, p] = xr[r, p] + (Z[donor, h, p] - Z[r, h, p]) @ WOh.T
                lp = model.forward(resid=xr, start_layer=l + 1, readout_pos=q)
                dm = (lp[r, tk[:, 2]] - lp[r, tk[:, 1]] - m0).cpu().numpy().reshape(n, Pn)
                worst = max(worst, float(np.abs(dm - o[g][:, :, l, h]).max()))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="EleutherAI/pythia-70m")
    ap.add_argument("--steps", default="0,1000,143000")
    ap.add_argument("--n", type=int, default=32, help="families per primary cell for the P5 checks")
    ap.add_argument("--n_dec", type=int, default=1024, help="families for the decoder checks on real activations")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda"
    synthetic_p6(dev)
    cl, fams, meta = P.load_manifest(a.manifest)
    cells = {c.name: c for c in cl}
    pool = np.load(f"{a.manifest}/pool.npz")["pool"]
    for step in map(int, a.steps.split(",")):
        sd, cfg, info = ckpt.fetch(a.source, step)
        model = Pythia(sd, cfg, dev)
        L, nh = model.L, model.nh
        for name in P5_CELLS:
            cell = cells[name]
            idx = np.arange(a.n)
            fam = fams[name]
            toks, pos = P.render(cell, fam, idx)
            tok = fam["tok"][idx].astype(np.int64)
            tag = f"step{step} {name}"
            o = p5.run_batch(model, toks, pos, tok)
            oi = p5.run_batch(model, toks, pos, tok, identity=True)
            scale = max(1.0, float(np.abs(o["m0"]).max()))
            worst = max(float(np.nanmax(np.abs(oi[g]))) for g in p5.GROUPS if g != "HK")
            report(f"P5 self-patch {tag}", worst <= 1e-4 * scale, max_abs=worst, scale=scale)
            m0 = o["m0"]
            Dl = np.repeat(m0[:, 1::2] - m0[:, 0::2], 2, axis=1)              # Delta of each prompt's condition
            sign = np.tile([1.0, -1.0], 3)
            j = p5.POS_NAMES.index
            err = np.abs(sign * o["R"][:, :, j("s"), 0] - Dl).max()
            report(f"P5 src l=0 equals Delta {tag}", err <= 1e-4 * scale, max_abs_err=err)
            err = np.abs(sign * o["R"][:, :, j("q"), L] - Dl).max()
            report(f"P5 query l=L equals Delta {tag}", err <= 1e-4 * scale, max_abs_err=err)
            before = ["pre", "dk", "dv", "sk"] if cell.order == "decoy-first" else ["pre", "sk"]
            err = float(np.abs(o["R"][:, :, [j(k) for k in before]]).max())
            report(f"P5 pre-source patches are 0 {tag}", err <= 1e-4 * scale, max_abs=err)
            err = float(np.abs(o["KEY"][:, :4, 0]).max())
            report(f"P5 key patch at l=0 is 0 {tag}", err <= 1e-4 * scale, max_abs=err)
            lp = light_batch(model, toks, pos, tok, patch=True)["patch"]          # (n, 6, 3, L+1), signed
            err = np.abs(sign[None, :, None] * o["HV"][:, :, :, nh] - lp[:, :, 2, :L]).max()
            report(f"P5 all-heads value patch equals measure.edge {tag}", err <= 1e-4 * scale, max_abs_err=err)
            hs = (sign[None, :, None] * o["HV"][:, :, :, :nh].sum(-1)).mean((0, 1))
            al = (sign[None, :, None] * o["HV"][:, :, :, nh]).mean((0, 1))
            report(f"P5 head-sum vs all-heads value patch {tag} (report)", True, sum_heads=hs.tolist(), all_heads=al.tolist())
            err = wo_check(model, toks, pos, tok, o)
            report(f"P5 per-head patches equal W_O residual patches {tag} (float32)", err <= WO_TOL32 * scale,
                   max_abs_err=err, tol=WO_TOL32 * scale)
            if name == PRIMARY[0]:
                md = to_double(model)
                od = p5.run_batch(md, toks, pos, tok)
                err64 = wo_check(md, toks, pos, tok, od)
                report(f"P5 per-head patches equal W_O residual patches {tag} (float64)", err64 <= 1e-5 * scale,
                       max_abs_err=err64)
                del md
            # P6 identities on a small batch
            q, s, dd = cell.q, cell.q - cell.d, cell.d
            X, _ = allpos(model, toks, pos["q"], tok)
            m = p6.Moments(len(X[0, 0]), cell.T, model.d, q, s, device=dev)
            m.update(X, torch.arange(a.n, device=dev) * p6.K_BLOCKS // a.n)
            co = m.coefficients()
            ok0 = np.nanmax(np.abs(co["lag"][:, :, :, 0] - 1))
            dg = np.diagonal(co["cross"], axis1=2, axis2=3)
            e1 = np.nanmax(np.abs(dg - co["lag"][:, :, :, dd]))
            dgd = np.diagonal(co["dcross"], axis1=2, axis2=3)
            e2 = np.nanmax(np.abs(dgd - co["dlag"][:, :, :, dd]))
            e3 = float(np.abs(co["dnorm"][:, :, :s]).max())
            e3_ok = e3 <= 1e-10 * float(np.abs(co["dnorm"]).max())    # 0 unless batched kernels differ per row
            report(f"P6 identities {tag}", max(ok0, e1, e2) < 1e-4 and e3_ok, c0_err=ok0, cross_diag_err=e1,
                   dcross_diag_err=e2, delta_before_source=e3)
        # decoder on real activations, random primary cell, first n_dec families
        cell = cells[PRIMARY[0]]
        F = a.n_dec
        fam = {k: v[:F] for k, v in fams[cell.name].items()}
        act = torch.zeros(F, 6, L + 2, model.d, device=dev)
        for i0 in range(0, F, 128):
            idx = np.arange(i0, min(F, i0 + 128))
            toks, pos = P.render(cell, fam, idx)
            X, _ = allpos(model, toks, pos["q"], fam["tok"][idx].astype(np.int64))
            act[torch.as_tensor(idx, device=dev)] = X[:, :, :, cell.q]
        sel, ev = P.split(F)
        dec = p6.decode(act, torch.as_tensor(fam["tok"].astype(np.int64), device=dev), targets(model, pool),
                        np.arange(F)[sel], np.arange(F)[ev])
        nok = int(dec["unseen_eval"].sum())
        se = 0.5 / np.sqrt(nok)
        for t in ("WU", "WE"):
            sh = np.nanmean(dec[f"accshuf_{t}"], 0)
            report(f"P6 decoder label-shuffled step{step} {t}", bool((np.abs(sh - 0.5) < 4 * se).all()),
                   max_dev=float(np.abs(sh - 0.5).max()), se=se, n_unseen=nok)
            report(f"P6 decoder accuracy step{step} {t} (report: cond x site)", True,
                   acc=np.round(np.nanmean(dec[f"acc_{t}"], 0), 3).tolist())
        del model
        torch.cuda.empty_cache()
    json.dump(results, open(f"{a.out}/checks_patch.json", "w"), indent=1, default=float)
    bad = [r["check"] for r in results if not r["ok"]]
    print(f"{len(results) - len(bad)}/{len(results)} checks pass", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
