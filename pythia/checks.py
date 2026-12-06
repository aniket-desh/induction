"""Exact checks for P0-P4, run on a GPU worker. Prints one line per check and exits nonzero on any failure.

    python -m pythia.checks --manifest MANIFEST_DIR --out DIR

P0  each block of `model.Pythia`, fed HF's input, reproduces plain HF GPTNeoXForCausalLM (eager attention) to
    1e-5 relative per position, as do LN_f and the unembedding, at steps 0, 1000, 143000 on 16 prompts; full-chain
    logits are reported against HF (and HF SDPA against HF eager) with a loose 1e-3 bound;
    resid_pre.l equals HF hidden_states[l] for l < L, and LN_f(resid_pre.L) equals HF hidden_states[L]
    (HF's last hidden state is after the final LayerNorm); resuming from any resid_pre.l reproduces the logits.
P1  every family of every cell passes prompts.check_cell; a few families are printed as decoded text.
P2  swapping the B and C labels leaves Delta unchanged.
P3  PR and entropy rank of samples with k equal eigenvalues approach k as N grows.
P4  source patch at l=0 equals Delta, source patch at l=L is 0, query patch at l=0 is 0, query patch at l=L
    equals Delta, and patching every prompt with itself changes nothing.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

from . import prompts as P
from .measure import family_deltas, identity_patch_max, run_batch
from .model import load
from .spectra import BlockMoments, spectra, spectra_from_acts

results = []


def report(name, ok, **kw):
    results.append(dict(check=name, ok=bool(ok), **kw))
    print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(kw, default=float), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="EleutherAI/pythia-70m")
    ap.add_argument("--steps", default="0,1000,143000")
    ap.add_argument("--skip_structure", type=int, default=0, help="skip the P1 manifest and P3 synthetic checks")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from transformers import AutoTokenizer

    tokzr = AutoTokenizer.from_pretrained(a.model)
    cells, fams, meta = P.load_manifest(a.manifest)
    byname = {c.name: c for c in cells}
    prim = [byname[n] for n in sorted(P.PRIMARY)]

    # ---------------- P1
    for c in ([] if a.skip_structure else cells):
        try:
            P.check_cell(c, fams[c.name])
            report(f"P1 structure {c.name}", True, n=c.n)
        except AssertionError as e:
            report(f"P1 structure {c.name}", False, err=str(e))
    with open(f"{a.out}/decoded_families.txt", "w") if not a.skip_structure else open(os.devnull, "w") as f:
        for name in sorted(P.PRIMARY) + ["random_source-first_q32_d16", "natural_source-first_q128_d8", "random_decoy-first_q128_d2"]:
            for i in (0, 1):
                s = P.decode_family(byname[name], fams[name], i, tokzr.decode)
                print(s, flush=True)
                f.write(s + "\n\n")

    # ---------------- P3 synthetic spectrum
    rng = np.random.default_rng(0)
    k, d = 20, 512
    rows = []
    for N in (() if a.skip_structure else (1000, 4000, 16000, 64000)):
        X = np.zeros((N, d))
        X[:, :k] = rng.standard_normal((N, k))
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        X = X @ Q.T + 3.0                                       # random rotation and an offset
        bm = BlockMoments(1, d)
        Xt = torch.as_tensor(X, device="cuda")[:, None]
        bm.update(Xt, torch.as_tensor(np.arange(N) * 32 // N, device="cuda"))
        sp = spectra(bm)
        rows.append((N, float(sp["stats"]["pr"][0, 0]), float(sp["stats"]["erank"][0, 0])))
    print("synthetic k=20:", rows, flush=True)
    # the per-site host-memory path used by P7 (spectra_from_acts) equals the in-loop BlockMoments accumulation
    act = rng.standard_normal((256, 6, 2, 64)) @ rng.standard_normal((64, 64)) + 1.0
    sa = spectra_from_acts(act.astype(np.float32), jack=True, jack_eig=True)
    sb = spectra_from_acts(act.astype(np.float32), jack=True, jack_eig=False)
    bm = BlockMoments(6, 64)
    X = torch.as_tensor(act.astype(np.float32), device="cuda").view(256, 3, 2, 2, 64).permute(0, 2, 3, 1, 4).reshape(512, 6, 64)
    bm.update(X, torch.as_tensor(np.repeat(np.arange(256) * 32 // 256, 2), device="cuda"))
    so = spectra(bm)
    dd = max(np.abs(sa["stats"][k] - so["stats"][k]).max() / np.abs(so["stats"][k]).max() for k in so["stats"])
    dt = max(np.abs(sb["stats"][k] - so["stats"][k]).max() / np.abs(so["stats"][k]).max() for k in ("pr", "totvar"))
    report("P3 spectra_from_acts == in-loop accumulation", dd < 1e-6 and dt < 1e-6, max_rel_diff=dd, trace_path_rel_diff=dt)
    if a.skip_structure:
        rows = None
    if rows is not None:
        report("P3 synthetic PR/erank -> k", abs(rows[-1][1] - k) / k < 0.01 and abs(rows[-1][2] - k) / k < 0.01
               and abs(rows[-1][1] - k) < abs(rows[0][1] - k), rows=rows)

    # ---------------- P0, P2, P4 at three revisions
    for step in [int(s) for s in a.steps.split(",")]:
        model, info, hf = load(a.model, step, keep_hf=True)
        report(f"P0 config step{step}", True, d_model=model.d, layers=model.L, heads=model.nh, rotary_dims=model.rd,
               parallel_residual=bool(model.cfg.use_parallel_residual))
        hf = hf.cuda()
        report(f"P0 loaded step{step}", True, commit=info["commit"])
        toks = []
        for c in prim:
            t, _ = P.render(c, fams[c.name], np.arange(4))
            toks.append(t[:, [0, 2]].reshape(-1, c.T))            # match-B and control-B of 4 families
        x = torch.as_tensor(np.concatenate(toks), device="cuda")  # 16 prompts, T = 129
        with torch.no_grad():
            ho = hf(x, output_hidden_states=True)            # eager attention: the reference
            # HF's default SDPA kernel on the same weights, reported for information
            from transformers import GPTNeoXForCausalLM
            hs = GPTNeoXForCausalLM._from_config(copy.deepcopy(hf.config), attn_implementation="sdpa",
                                                 torch_dtype=torch.float32).cuda().eval()
            hs.load_state_dict(hf.state_dict())
            ho_sdpa = hs(x, output_hidden_states=True)
            del hs
        cache = {f"resid_pre.{l}": None for l in range(model.L + 1)}
        lg = model.forward(x, cache=cache)
        # per-position relative error ||ours - HF|| / ||HF|| (logits reach ~1e3 at late steps)
        rel = lambda a, b: ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6)).max().item()
        dl = (lg - ho.logits).abs().max().item()
        scale = ho.logits.abs().max().item()
        rl = rel(lg, ho.logits)
        dq = (lg[:, -1] - ho.logits[:, -1]).abs().max().item()
        rs = rel(ho_sdpa.logits, ho.logits)
        # Gate: every block, fed HF's own input, reproduces HF's output, and so does LN_f + unembedding. The full
        # chain is reported against a loose bound only: at late checkpoints the network itself is ill-conditioned
        # at a few positions (sharp attention, large scores), so a ~1e-6 input difference can grow to ~1e-3, and any
        # two float32 implementations differ there (HF's SDPA and eager kernels share q/k bitwise, so they differ less).
        hsd = ho.hidden_states
        rb = [rel(model.block(l, hsd[l]), hsd[l + 1]) for l in range(model.L - 1)]
        rb.append(rel(model._ln(model.block(model.L - 1, hsd[model.L - 1]), model.lnf), hsd[model.L]))
        ru = rel(hsd[model.L] @ model.W_U.T, ho.logits)
        report(f"P0 each block == HF block step{step}", max(rb) < 1e-5 and ru < 1e-5, per_block_max_rel_err=rb,
               unembed_rel_err=ru)
        report(f"P0 full-chain logits vs HF step{step}", rl < 1e-3, max_rel_err_per_position=rl, max_abs_diff=dl,
               max_abs_logit=scale, max_abs_diff_at_query=dq, max_abs_logit_at_query=ho.logits[:, -1].abs().max().item(),
               hf_sdpa_vs_eager=rs, ours_vs_sdpa=rel(lg, ho_sdpa.logits))
        rh = max(rel(cache[f"resid_pre.{l}"], hsd[l]) for l in range(model.L))
        rlast = rel(model._ln(cache[f"resid_pre.{model.L}"], model.lnf), hsd[model.L])
        report(f"P0 hook sites vs HF hidden_states step{step}", rh < 1e-2 and rlast < 1e-2,
               resid_max_rel_err=rh, last_after_lnf_max_rel_err=rlast,
               note="site identity: resid_pre.l = hidden_states[l], LN_f(resid_pre.L) = hidden_states[L]")
        dres = max((model.forward(resid=cache[f"resid_pre.{l}"], start_layer=l) - lg).abs().max().item() for l in range(model.L + 1))
        report(f"P0 resume-from-layer step{step}", dres < 1e-4 * max(1.0, scale), max_abs_diff=dres)
        del hf

        for c in prim:
            idx = np.arange(64)
            t, pos = P.render(c, fams[c.name], idx)
            tok = fams[c.name]["tok"][idx].astype(np.int64)
            o = run_batch(model, t, pos, tok, patch=True)
            m = o["read"]["logit_C"] - o["read"]["logit_B"]
            dd = family_deltas(m)
            # P2: relabel B<->C: m' = -m and the C-prompt becomes the B-prompt
            m_sw = -(o["read"]["logit_C"] - o["read"]["logit_B"])[:, [1, 0, 3, 2, 5, 4]]
            dsw = family_deltas(m_sw)
            err = max(np.abs(dsw[k] - dd[k]).max() for k in ("match", "control", "norepeat"))
            report(f"P2 B/C label swap step{step} {c.name}", err < 1e-5, max_abs_diff=err)
            eff = o["patch"]                                           # (n, 6, 3, L+1)
            per_cond = eff.reshape(64, 3, 2, 3, model.L + 1).mean(2)   # mean of the two directions
            L = model.L
            errs = {}
            for ci, cn in enumerate(["match", "control", "norepeat"]):
                errs[f"src0-Delta_{cn}"] = np.abs(per_cond[:, ci, 0, 0] - dd[cn]).max()
                errs[f"queryL-Delta_{cn}"] = np.abs(per_cond[:, ci, 1, L] - dd[cn]).max()
            errs["srcL"] = np.abs(eff[:, :, 0, L]).max()
            errs["query0"] = np.abs(eff[:, :, 1, 0]).max()
            # zero identities exact; identities against Delta (from the full clean run) relative, as for rows vs full
            tol = {k: (max(1e-3, 3e-3 * float(np.abs(dd["match"]).max())) if "Delta" in k else 1e-5) for k in errs}
            report(f"P4 patch identities step{step} {c.name}", all(v < tol[k] for k, v in errs.items()),
                   **{k: float(v) for k, v in errs.items()}, mean_abs_Delta_match=float(np.abs(dd["match"]).mean()))
            of = run_batch(model, t[:16], {k: v[:16] for k, v in pos.items()}, tok[:16], patch=True, mode="full")
            drf = float(np.nanmax(np.abs(of["patch"] - eff[:16])))
            # steps 0 and 1000 agree to ~3e-5 logits; at late checkpoints the network amplifies float32 rounding
            # (P0: ~1e-3 relative full-chain), so the gate is relative to the largest effect
            report(f"P4 row-restricted patching == full recompute step{step} {c.name}",
                   drf < max(1e-3, 3e-3 * float(np.nanmax(np.abs(eff[:16])))),
                   max_abs_diff=drf, max_abs_effect=float(np.nanmax(np.abs(eff[:16]))))
            idm = identity_patch_max(model, t[:16], {k: v[:16] for k, v in pos.items()}, tok[:16])
            report(f"P4 self-patch is a no-op step{step} {c.name}", idm < 1e-5, max_abs_diff=idm)
        del model
        torch.cuda.empty_cache()

    with open(f"{a.out}/checks.json", "w") as f:
        json.dump(results, f, indent=1, default=float)
    bad = [r["check"] for r in results if not r["ok"]]
    print(f"{len(results) - len(bad)} of {len(results)} checks passed", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
