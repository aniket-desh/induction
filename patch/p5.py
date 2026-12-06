"""P5: full activation patching on one batch of prompt families (PLAN.md P5, brief §3).

Notation. Prompts of a family in `pythia.prompts.CONDITIONS` order, index ci = 0..5: match-B, match-C, control-B,
control-C, norepeat-B, norepeat-C. At the query q the readout is the margin m = logit_C - logit_B. Every prompt is a
recipient once; a patched run gives m_p and the raw change m_p - m0 is saved. Three kinds of donor:

    partner   the same condition with the other source token (ci ^ 1): the B<->C patches of brief §3. The analysis
              signs them, eff = sign * (m_p - m0) with sign = +1 for a B recipient and -1 for a C recipient, so
              positive = "moved toward the donor's source token", and averages the two directions.
    cpart     the same source token in the other key condition (match <-> control, ci ^ 2; norepeat prompts are
              patched with themselves, i.e. not at all). These test what the source position must know about the
              token *before* it: in match the source key is A (= the query token), in control it is D. Read out
              per family as the change in Delta = m(C prompt) - m(B prompt) of the recipient condition.
    shuf      the same prompt slot ci of the next family in the batch (cyclic): another family's source token in
              place of this one's (shuffled-donor control).

Groups (positions: pre = a filler position before the decoy key, dk/dv = decoy key/value, sk = source key,
s = source, mid = filler midway between s and q, q = query; resid patches replace resid_pre.l at one position,
l = 0..L; head patches act on z = pattern @ v of one head of layer l, before W_O):

    R      (7, L+1)  partner, residual at [pre, dk, dv, sk, s, mid, q]. In decoy-first cells every position before
                     s is identical in the B and C prompts, so pre/dk/dv/sk are exact nulls (built-in check);
                     s at l = 0 swaps the source token itself (= Delta); q at l = L transfers the answer (positive
                     control).
    Rshuf  (L+1,)    shuf, residual at s.
    KEY    (L+1,)    cpart, residual at s: the source position's state from the other key condition. l = 0 is
                     the token embedding of S, identical in both, so exactly 0.
    KEYsk  (L+1,)    cpart, residual at sk (l = 0 swaps the source-key token A <-> D).
    HQ     (L, nh)   partner, head output at the query: z_h[q] <- z_h^donor[q].
    HV     (L, nh+1) partner, source->query value (edge) patch: z_h[q] += A_h[q,s] (v_h^donor[s] - v_h[s]); the
                     query reads the donor's value at s through its own attention. Column nh = all heads of the
                     layer at once (equals pythia.measure's 'edge' patch).
    HK     (L, nh+1) no donor, source->query edge knockout: z_h[q] -= A_h[q,s] v_h[s] (the edge's contribution is
                     removed, attention not renormalised). Column nh = all heads. Read out as a change in Delta.
    KZS    (L, nh)   cpart, head output at the source: z_h[s] <- z_h^cpart[s] (which head writes "my previous token
                     is A" into the source position).
    KES    (L, nh)   cpart, source-key->source edge: z_h[s] += A_h[s,sk] (v_h^cpart[sk] - v_h[sk]) (what the source
                     reads from its own key position, from the other key condition).

Also saved: attention probabilities A_h[q, s] and A_h[s, sk] of the clean run (descriptive only; attention weights
alone are not evidence of a pathway), the readouts of the clean run, and a flag for shuffled donors whose source
token happens to equal the recipient's B or C.

A patch at resid_pre.l or inside block l leaves layers < l untouched, so each patched run resumes from the clean
cached resid_pre.l (exact; see pythia.model.Pythia.forward).
"""
from __future__ import annotations

import numpy as np
import torch

from pythia.model import Pythia
from pythia.prompts import B, C
from pythia.measure import readouts

POS_NAMES = ["pre", "dk", "dv", "sk", "s", "mid", "q"]
GROUPS = ["R", "Rshuf", "KEY", "KEYsk", "HQ", "HV", "HK", "KZS", "KES"]


def pre_position(pos: dict) -> np.ndarray:
    """A filler position before the decoy pair and the source key (decoy-first cells only)."""
    dk = np.asarray(pos["dk"])
    pre = np.where(dk > 2, 1, dk + 2)
    assert np.all(pre < pos["sk"]) and np.all(pre != dk) and np.all(pre != dk + 1)
    return pre


@torch.no_grad()
def run_batch(model: Pythia, toks: np.ndarray, pos: dict, tok: np.ndarray, identity: bool = False,
              spec: dict | None = None) -> dict:
    """toks (n, 6, T) from prompts.render; pos slot positions (n,); tok (n, 6) [A..G] ids.

    Returns numpy arrays with leading dims (n, 6): m0 and, per group, the patched margin minus m0. With
    identity=True every donor is the recipient itself (partner = cpart = shuf = self): all groups except HK must
    then be 0 up to float error (the self-patch check). `spec` = {group: layers} restricts the work to those groups
    and layers (others are not returned; unlisted layers of a listed group are NaN); None = every group and layer.
    """
    dev = model.device
    n, P, T = toks.shape
    L, nh = model.L, model.nh
    N = n * P
    x = torch.as_tensor(toks.reshape(N, T), device=dev)
    rep = lambda a: torch.as_tensor(np.repeat(np.asarray(a), P, axis=0), device=dev)
    posd = {k: rep(pos[k]) for k in ("dk", "dv", "sk", "s", "mid", "q")}
    posd["pre"] = rep(pre_position(pos))
    q, s, sk = posd["q"], posd["s"], posd["sk"]
    tk = rep(tok).long()
    r = torch.arange(N, device=dev)
    ci = r % P
    assert C == B + 1
    Sidx = B + ci % 2                               # source token column: B for even prompts, C for odd
    S = tk[r, Sidx]
    if identity:
        partner = cpart = shuf = r
    else:
        partner = r - ci + (ci ^ 1)
        cpart = torch.where(ci < 4, r - ci + (ci ^ 2), r)
        shuf = (r + P) % N

    att_qs = torch.zeros(N, L, nh, device=dev)
    att_ssk = torch.zeros(N, L, nh, device=dev)

    def rec(p, ctx):
        l = ctx["layer"]
        att_qs[:, l] = p[r, :, q, s]
        att_ssk[:, l] = p[r, :, s, sk]

    cache = {f"resid_pre.{l}": None for l in range(L + 1)} | {f"v.{l}": None for l in range(L)} \
        | {f"z.{l}": None for l in range(L)}
    logits = model.forward(x, readout_pos=q, cache=cache, hooks={f"pattern.{l}": rec for l in range(L)})
    rd = readouts(logits, tk, S)
    m0 = rd["logit_C"] - rd["logit_B"]
    Rc = [cache[f"resid_pre.{l}"] for l in range(L + 1)]
    tB, tC = tk[:, B], tk[:, C]
    dm = lambda lg: (lg[r, tC] - lg[r, tB]) - m0

    def resid(l, p, donor):
        xr = Rc[l].clone()
        xr[r, p] = Rc[l][donor, p]
        return dm(model.forward(resid=xr, start_layer=l, readout_pos=q))

    def zhook(l, fn):
        return dm(model.forward(resid=Rc[l], start_layer=l, readout_pos=q, hooks={f"z.{l}": fn}))

    if spec is None:
        spec = {g: list(range(L + 1)) for g in GROUPS}
    want = lambda g, l: g in spec and l in spec[g]
    out = {k: torch.full(sh, float("nan"), device=dev) for k, sh in dict(
        R=(N, len(POS_NAMES), L + 1), Rshuf=(N, L + 1), KEY=(N, L + 1), KEYsk=(N, L + 1),
        HQ=(N, L, nh), HV=(N, L, nh + 1), HK=(N, L, nh + 1), KZS=(N, L, nh), KES=(N, L, nh)).items() if k in spec}

    for l in range(L + 1):
        if want("R", l):
            for j, k in enumerate(POS_NAMES):
                out["R"][:, j, l] = resid(l, posd[k], partner)
        if want("Rshuf", l):
            out["Rshuf"][:, l] = resid(l, s, shuf)
        if want("KEY", l):
            out["KEY"][:, l] = resid(l, s, cpart)
        if want("KEYsk", l):
            out["KEYsk"][:, l] = resid(l, sk, cpart)
        if l == L:
            break
        Z, V = cache[f"z.{l}"], cache[f"v.{l}"]
        for h in list(range(nh)) + [None]:
            hh = slice(None) if h is None else h
            col = nh if h is None else h

            def hv(z, ctx, hh=hh):
                z = z.clone()
                a = ctx["pattern"][r, hh, q, s].unsqueeze(-1)
                z[r, hh, q] = z[r, hh, q] + a * (V[partner, hh, s] - ctx["v"][r, hh, s])
                return z

            def hk(z, ctx, hh=hh):
                z = z.clone()
                a = ctx["pattern"][r, hh, q, s].unsqueeze(-1)
                z[r, hh, q] = z[r, hh, q] - a * ctx["v"][r, hh, s]
                return z

            if want("HV", l):
                out["HV"][:, l, col] = zhook(l, hv)
            if want("HK", l):
                out["HK"][:, l, col] = zhook(l, hk)
            if h is None:
                continue

            def hq(z, ctx, h=h):
                z = z.clone()
                z[r, h, q] = Z[partner, h, q]
                return z

            def kzs(z, ctx, h=h):
                z = z.clone()
                z[r, h, s] = Z[cpart, h, s]
                return z

            def kes(z, ctx, h=h):
                z = z.clone()
                a = ctx["pattern"][r, h, s, sk].unsqueeze(-1)
                z[r, h, s] = z[r, h, s] + a * (V[cpart, h, sk] - ctx["v"][r, h, sk])
                return z

            if want("HQ", l):
                out["HQ"][:, l, h] = zhook(l, hq)
            if want("KZS", l):
                out["KZS"][:, l, h] = zhook(l, kzs)
            if want("KES", l):
                out["KES"][:, l, h] = zhook(l, kes)

    res = {k: v.reshape(n, P, *v.shape[1:]).cpu().numpy() for k, v in out.items()}
    res["m0"] = m0.reshape(n, P).cpu().numpy()
    res["att_qs"] = att_qs.reshape(n, P, L, nh).cpu().numpy()
    res["att_ssk"] = att_ssk.reshape(n, P, L, nh).cpu().numpy()
    for k in ("logit_B", "logit_C", "logit_E", "top1"):
        res[k] = rd[k].reshape(n, P).cpu().numpy()
    Sd = S[shuf]
    res["shuf_collide"] = ((Sd == tB) | (Sd == tC)).reshape(n, P).cpu().numpy()
    return res
