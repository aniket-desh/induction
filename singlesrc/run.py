"""Single-source readouts at the query: raw logits of B, C, E in the six prompts of each family (pythia/prompts.py).

    match-S     [bos] f .. D E .. f .. A S .. f .. A        S in {B, C}
    control-S   [bos] f .. A E .. f .. D S .. f .. A
    norepeat-S  [bos] f .. G E .. f .. D S .. f .. A

At the final A, induction predicts S in match and E in control; in norepeat the query A is new in context. Only the
logits at the query are computed, h = base_model(ids).last_hidden_state[:, -1], z = W_U h (the output embedding),
with h and W_U cast to float32 for the product. Once, on the first family's six prompts, z is compared with model(ids).logits[:, -1].

    python -m singlesrc.run --model meta-llama/Llama-3.1-8B --manifest experiments/llama-demos/manifest \
        --out experiments/llama-demos/singlesrc --device cuda --dtype bfloat16

Outputs in --out, per manifest cell:
  readouts_<cell>.npz   z_B, z_C, z_E (raw logits of the family's B, C, E ids), lse (logsumexp over the vocabulary),
                        rank_S (number of vocabulary logits strictly above z_S, 0 = top), top1 (argmax id), each
                        (n_families, 6) in prompts.CONDITIONS order; tok (n_families, 6) = [A, B, C, D, E, G] ids
  config.json           arguments, model commit, library versions, the logit check, wall time
The first --n families of each cell are used, so a smaller --n reproduces the first n families of a larger run.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch

from pythia import prompts as P
from pythia.build_manifests import load_tokenizer


def model_commit(model: str):
    """Hub commit of the cached snapshot: the cached config.json sits at .../snapshots/<commit>/config.json."""
    if os.path.isdir(model):
        return None
    try:
        from huggingface_hub import hf_hub_download

        return os.path.basename(os.path.dirname(hf_hub_download(model, "config.json", local_files_only=True)))
    except Exception:
        return None


@torch.inference_mode()
def query_logits(model, ids: torch.Tensor) -> torch.Tensor:
    """(N, V) float32 logits at the last position, without the (N, T, V) logits of every position."""
    h = model.base_model(ids).last_hidden_state[:, -1]
    W = model.get_output_embeddings().weight                    # (V, d); Llama and Pythia heads have no bias
    return h.float() @ W.float().T                              # float32: bf16 logits near 20 are rounded to 0.125


@torch.inference_mode()
def check_logits(model, ids: torch.Tensor, z: torch.Tensor) -> dict:
    """max |z - model(ids).logits[:, -1]|. Tolerance 1e-3 in float32; in a 16-bit dtype the two paths may round the
    output matmul differently, so the tolerance is 1e-3 plus 2 ulps of the largest |logit| (a wrong position or a
    missing final norm moves logits by whole units, far above either)."""
    ref = model(ids).logits[:, -1].float()
    diff = float((z - ref).abs().max())
    eps = torch.finfo(next(model.parameters()).dtype).eps
    tol = 1e-3 + (0.0 if eps < 1e-6 else 2 * eps * float(ref.abs().max()))
    out = dict(max_abs_diff=diff, tol=tol, max_abs_logit=float(ref.abs().max()), passed=diff < tol)
    assert out["passed"], out
    return out


@torch.inference_mode()
def readouts(z: torch.Tensor, tok: np.ndarray) -> dict:
    """Per-prompt readouts from query logits z (n*6, V) and family tokens tok (n, 6) [A..G], CONDITIONS order."""
    n = len(tok)
    t = torch.as_tensor(tok, device=z.device).repeat_interleave(6, 0)                    # (n*6, 6), row per prompt
    S = torch.as_tensor([P.B if c.endswith("B") else P.C for c in P.CONDITIONS], device=z.device).repeat(n)
    zz = lambda k: z.gather(1, k[:, None])[:, 0]
    tS = t[torch.arange(len(t), device=z.device), S]
    zS = zz(tS)
    out = dict(z_B=zz(t[:, P.B]), z_C=zz(t[:, P.C]), z_E=zz(t[:, P.E]), lse=torch.logsumexp(z, 1),
               rank_S=(z > zS[:, None]).sum(1), top1=z.argmax(1))
    return {k: v.reshape(n, 6).cpu().numpy() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None, help="families per cell (first n; default all)")
    ap.add_argument("--batch", type=int, default=8, help="families per batch (x6 prompts)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--tokenizer", default=None, help="default: --model")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)

    cells, fams, meta = P.load_manifest(a.manifest)
    bos = int(meta.get("bos_id", P.BOS))
    tokzr = load_tokenizer(a.tokenizer or a.model)
    assert tokzr.bos_token_id == bos, (tokzr.bos_token_id, bos)

    from transformers import AutoModelForCausalLM

    dtype = getattr(torch, a.dtype)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype="auto").to(a.device).to(dtype).eval()
    V = model.get_output_embeddings().weight.shape[0]
    print(f"loaded {a.model} ({V} logits) on {a.device} {a.dtype}, {time.time() - t0:.0f}s", flush=True)

    check, n_used = None, {}
    for cell in cells:
        fam = fams[cell.name]
        n = len(fam["dk"]) if a.n is None else min(a.n, len(fam["dk"]))
        tok = fam["tok"][:n].astype(np.int64)
        assert tok.max() < V
        parts = []
        for i in range(0, n, a.batch):
            idx = np.arange(i, min(i + a.batch, n))
            toks, _ = P.render(cell, fam, idx, bos)                                   # (b, 6, T)
            ids = torch.as_tensor(toks.reshape(-1, cell.T), device=a.device)
            z = query_logits(model, ids)
            if check is None:
                # the first family's six prompts, unembedded alone: in bfloat16 the same prompts inside the batch round
                # differently through every layer (0.46 logits on the natural cell, llama-demos amendment 1)
                check = check_logits(model, ids[:6], query_logits(model, ids[:6]))
                print("logit check", check, flush=True)
            parts.append(readouts(z, tok[idx]))
        R = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        np.savez_compressed(f"{a.out}/readouts_{cell.name}.npz", tok=tok, **R)
        n_used[cell.name] = n
        acc = (R["top1"] == tok[:, np.tile([P.B, P.C], 3)]).mean(0)
        print(f"cell {cell.name}: {n} families, top-1 = S per condition "
              + " ".join(f"{c}={x:.2f}" for c, x in zip(P.CONDITIONS, acc)) + f", {time.time() - t0:.0f}s", flush=True)

    import transformers

    cfg = dict(vars(a), model_commit=model_commit(a.model), n_families=n_used, conditions=P.CONDITIONS, bos_id=bos,
               vocab_logits=V, logit_check=check, manifest_meta={k: meta.get(k) for k in
                                                                 ("tokenizer", "seed", "dataset_commit", "pool_info")},
               torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
               python=sys.version.split()[0], host=platform.node(),
               gpu=torch.cuda.get_device_name() if a.device.startswith("cuda") else None, wall_s=time.time() - t0)
    json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=1)
    print(f"saved {a.out}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
