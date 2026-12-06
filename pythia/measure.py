"""Behaviour (P2) and light patching (P4) on one batch of families.

Behaviour. At the query, m(x) = logit_C(x) - logit_B(x). Per family
    Delta_cond = m(cond-C) - m(cond-B)   for cond in match, control, norepeat
    I = Delta_match - Delta_control      (primary endpoint)
Per prompt we keep the logits and log-probabilities of B, C, E, the rank of the source token S among all tokens
(0 = top), and the top-1 token.

Patching. Every prompt is a recipient once, with its partner (the same condition, other source token) as donor.
The signed effect is
    eff = sign * (m(recipient with patch) - m(recipient)),   sign = +1 if the recipient's S is B, -1 if C,
so positive always means "moved toward the donor's source token", and the mean of the two directions is
reported per condition. Patches, all at one position of every recipient:
    src    resid_pre.l at the source position s, l = 0..L. At l = 0 this swaps the source token itself, so the
           mean of the two directions equals Delta exactly; at l = L nothing downstream reads it, so it is 0.
    query  resid_pre.l at the query, l = 0..L. At l = 0 both prompts have the same token (0); at l = L the
           whole answer is transferred (= Delta): a positive control.
    edge   layer l, all heads, query row only: z_q += sum_h A_h[q, s] (v_donor_h[s] - v_h[s]), i.e. the query reads
           the donor's value vector from the source position with the recipient's own attention pattern.
A patch at resid_pre.l or inside block l leaves layers < l untouched, so each patched run resumes from the
recipient's cached resid_pre.l. It also leaves every position before the patched one untouched (causal attention),
so by default (mode='rows') only positions s..q (source patch) or q alone (query and edge patches) are recomputed,
reading the recipient's cached keys and values for earlier positions; mode='full' recomputes every position and is
the reference that checks.py compares against.
"""
from __future__ import annotations

import numpy as np
import torch

from .model import Pythia, site_names, site_to_hook
from .prompts import CONDITIONS, A, B, C, E

PATCH_KINDS = ["src", "query", "edge"]


def readouts(logits: torch.Tensor, tok: torch.Tensor, S: torch.Tensor) -> dict:
    """logits (N, V); tok (N, 6) [A,B,C,D,E,G]; S (N,) source token id."""
    r = torch.arange(len(logits), device=logits.device)
    lp = logits.log_softmax(-1)
    lS = logits[r, S]
    return {
        "logit_B": logits[r, tok[:, B]], "logit_C": logits[r, tok[:, C]], "logit_E": logits[r, tok[:, E]],
        "lp_B": lp[r, tok[:, B]], "lp_C": lp[r, tok[:, C]], "lp_E": lp[r, tok[:, E]],
        "rank_S": (logits > lS[:, None]).sum(-1), "top1": logits.argmax(-1),
    }


def family_deltas(m: np.ndarray) -> dict:
    """m (F, 6) in CONDITIONS order -> Delta per condition and I."""
    d = {c: m[:, 2 * i + 1] - m[:, 2 * i] for i, c in enumerate(["match", "control", "norepeat"])}
    d["I"] = d["match"] - d["control"]
    d["I_norepeat"] = d["match"] - d["norepeat"]
    return d


def run_batch(model: Pythia, toks: np.ndarray, pos: dict, tok: np.ndarray, *, patch: bool,
              save_slots: bool = False, save_allpos: bool = False, mode: str = "rows"):
    """toks (n, 6, T) from prompts.render; pos slot positions (n,); tok (n, 6) special tokens.

    Returns a dict of numpy arrays:
      read[k] (n, 6)                 behaviour readouts
      act_q (n, 6, S, d) float32     query activations at the fixed sites (resid_pre_0, resid_post_l, ln_final)
      patch (n, 6, 3, L+1) float32   signed effects per recipient prompt (edge has L entries, last is NaN)
      slots (n, 6, 6, S, d) float16  activations at [dk, dv, sk, s, mid, q] (if save_slots)
      allpos (n, 6, T, L+1, d) f16   every-position residual sites resid_pre_0..resid_post_{L-1} (if save_allpos)
    """
    dev = model.device
    n, P, T = toks.shape
    L = model.L
    N = n * P
    x = torch.as_tensor(toks.reshape(N, T), device=dev)
    rep = lambda a: torch.as_tensor(np.repeat(np.asarray(a), P, axis=0), device=dev)
    q, s = rep(pos["q"]), rep(pos["s"])
    tk = rep(tok).long()
    Sidx = torch.as_tensor(np.tile([B, C] * 3, n), device=dev)
    S = tk[torch.arange(N, device=dev), Sidx]
    r = torch.arange(N, device=dev)

    cache = {f"resid_pre.{l}": None for l in range(L + 1)}
    cache["ln_final"] = None
    if patch:
        cache.update({f"v.{l}": None for l in range(L)} | {f"k.{l}": None for l in range(L)})
    logits = model.forward(x, readout_pos=q, cache=cache)
    rd = readouts(logits, tk, S)
    m0 = rd["logit_C"] - rd["logit_B"]
    out = {"read": {k: v.reshape(n, P).cpu().numpy() for k, v in rd.items()}}

    sites = site_names(L)
    R = [cache[f"resid_pre.{l}"] for l in range(L + 1)]
    act = [R[l][r, q] for l in range(L + 1)] + [cache["ln_final"]]
    out["act_q"] = torch.stack(act, 1).reshape(n, P, len(sites), -1).float().cpu().numpy()

    if save_slots:
        sl = torch.stack([rep(pos[k]) for k in ("dk", "dv", "sk", "s", "mid", "q")], 1)     # (N, 6)
        # ln_final is only computed at the query; recompute it at every slot from resid_pre.L
        lnf = model._ln(R[L][r[:, None], sl], model.lnf)
        a = torch.stack([R[l][r[:, None], sl] for l in range(L + 1)] + [lnf], 2)          # (N, 6, S, d)
        out["slots"] = a.reshape(n, P, 6, len(sites), -1).half().cpu().numpy()
    if save_allpos:
        a = torch.stack(R, 2)                                    # (N, T, L+1, d): resid_pre_0, resid_post_0..L-1
        out["allpos"] = a.reshape(n, P, T, L + 1, -1).half().cpu().numpy()

    if patch:
        partner = (r // P) * P + ((r % P) ^ 1)          # same family, same condition, other source token
        sign = torch.where((r % P) % 2 == 0, 1.0, -1.0).to(dev)
        eff = torch.full((N, 3, L + 1), float("nan"), device=dev)
        q0, s0 = int(pos["q"][0]), int(pos["s"][0])
        assert np.all(pos["q"] == q0) and np.all(pos["s"] == s0)          # fixed per cell
        kv = {l: (cache[f"k.{l}"], cache[f"v.{l}"]) for l in range(L)}
        margin = lambda lg: sign * ((lg[r, tk[:, C]] - lg[r, tk[:, B]]) - m0)
        for l in range(L + 1):
            if mode == "rows":       # recompute only the positions a patch can change (exact; see forward_rows)
                # baselines from the same row-restricted path, so float rounding cancels in the difference
                # (at late checkpoints the network amplifies rounding to ~1e-3 of an effect; see checks.py)
                ms = model.forward_rows(R[l][:, s0:q0 + 1], s0, l, kv)
                mq = model.forward_rows(R[l][:, q0:q0 + 1], q0, l, kv)
                d_ = lambda lg, base: sign * ((lg[r, tk[:, C]] - lg[r, tk[:, B]]) - (base[r, tk[:, C]] - base[r, tk[:, B]]))
                xr = R[l][:, s0:q0 + 1].clone()
                xr[:, 0] = R[l][partner, s0]
                eff[:, 0, l] = d_(model.forward_rows(xr, s0, l, kv), ms)
                eff[:, 1, l] = d_(model.forward_rows(R[l][partner, q0:q0 + 1], q0, l, kv), mq)
            else:                    # full recompute from resid_pre.l (reference)
                for k, p in ((0, s), (1, q)):
                    xr = R[l].clone()
                    xr[r, p] = R[l][partner, p]
                    eff[:, k, l] = margin(model.forward(resid=xr, start_layer=l, readout_pos=q))
            if l < L:
                vd = cache[f"v.{l}"][partner, :, s0]           # (N, nh, hs) donor value at the source

                if mode == "rows":
                    def edge(z, ctx, vd=vd):
                        return z + (ctx["pattern"][:, :, -1:, s0] * 1.0)[..., None] * (vd - ctx["v"][:, :, s0])[:, :, None]
                    eff[:, 2, l] = d_(model.forward_rows(R[l][:, q0:q0 + 1], q0, l, kv, hooks={f"z.{l}": edge}), mq)
                else:
                    def edge(z, ctx, vd=vd):
                        v, A_ = ctx["v"], ctx["pattern"]
                        z = z.clone()
                        z[r, :, q] = z[r, :, q] + A_[r, :, q, s][..., None] * (vd - v[r, :, s])
                        return z
                    eff[:, 2, l] = margin(model.forward(resid=R[l], start_layer=l, readout_pos=q, hooks={f"z.{l}": edge}))
        out["patch"] = eff.reshape(n, P, 3, L + 1).cpu().numpy()
    return out


def identity_patch_max(model: Pythia, toks: np.ndarray, pos: dict, tok: np.ndarray) -> float:
    """Patch every prompt with itself at every site used above; returns max |effect| (should be ~0)."""
    dev = model.device
    n, P, T = toks.shape
    N = n * P
    L = model.L
    x = torch.as_tensor(toks.reshape(N, T), device=dev)
    rep = lambda a: torch.as_tensor(np.repeat(np.asarray(a), P, axis=0), device=dev)
    q, s = rep(pos["q"]), rep(pos["s"])
    r = torch.arange(N, device=dev)
    cache = {f"resid_pre.{l}": None for l in range(L + 1)} | {f"v.{l}": None for l in range(L)}
    lg0 = model.forward(x, readout_pos=q, cache=cache)
    worst = 0.0
    for l in range(L + 1):
        for p in (s, q):
            xr = cache[f"resid_pre.{l}"].clone()
            xr[r, p] = cache[f"resid_pre.{l}"][r, p]
            worst = max(worst, (model.forward(resid=xr, start_layer=l, readout_pos=q) - lg0).abs().max().item())
        if l < L:
            vd = cache[f"v.{l}"][r, :, s]

            def edge(z, ctx, vd=vd):
                z = z.clone()
                z[r, :, q] = z[r, :, q] + ctx["pattern"][r, :, q, s][..., None] * (vd - ctx["v"][r, :, s])
                return z

            lg = model.forward(resid=cache[f"resid_pre.{l}"], start_layer=l, readout_pos=q, hooks={f"z.{l}": edge})
            worst = max(worst, (lg - lg0).abs().max().item())
    return worst
