"""Logits of B and E at the query A for every prompt and variant of conflict/data.py.

    python -m conflict.run --model openai-community/gpt2 --out DIR --n 40
    python -m conflict.run --model meta-llama/Llama-3.1-8B --out DIR \
        --pool experiments/llama-demos/manifest/pool.npz --device cuda --dtype bfloat16

All sequences have T = 161 tokens and the readout is the last position, so each batch computes
h = base_model(ids).last_hidden_state[:, -1] (final norm included) and unembeds that row only,
in float32: z = h W^T with W = get_output_embeddings().weight cast to float32 (no bias). The first
batch compares z with model(ids).logits[:, -1]; in float32 the max |diff| must be < 1e-3, in
bfloat16 the diff (rounding of the model's own bf16 logits) is only recorded.

Per (prompt, variant) row: z_B, z_E, lse = logsumexp_v z_v, top1 in {0: B, 1: E, 2: other}.
Each cell's readouts are also written to DIR/cells/; a rerun into the same DIR reuses a cell only if its
regenerated token ids are identical, so a killed run resumes where it stopped.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from conflict import data
from rebind.data import pool as default_pool

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pool", default=None, help=".npz with key `pool`; default rebind.data.pool(tok)")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--device", default="cpu")
ap.add_argument("--dtype", default="float32")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tokenizer", default=None, help="tokenizer repo or path if not the model's")
args = ap.parse_args()

t0 = time.time()
if args.device == "cpu":
    torch.set_num_threads(2)
os.makedirs(args.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
# stored dtype first, then move, then cast: an 8B bf16 checkpoint never needs 32 GB of host RAM
model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto")
model = model.to(args.device).to(getattr(torch, args.dtype)).eval()
head = model.get_output_embeddings()
assert getattr(head, "bias", None) is None
W = head.weight.float()                                                      # (V, d) float32
bos = tok.bos_token_id
P = np.load(args.pool)["pool"].astype(np.int64) if args.pool else default_pool(tok)
assert bos is not None and bos not in set(P.tolist())
print(f"model {args.model}  bos={bos}  pool={len(P)}  ids {P.min()}..{P.max()}  "
      f"device {args.device} {args.dtype}", flush=True)

FIELDS = dict(n_B=np.int8, n_E=np.int8, last=np.int8, prompt=np.int32, kind=np.int8, j=np.int8,
              z_B=np.float32, z_E=np.float32, lse=np.float32, top1=np.int8)
rows = {k: [] for k in FIELDS}
per = {k: [] for k in ("cell", "ids", "arr", "apos", "fresh", "tok4")}
checks, offset, n_seq, n_tok = {"data_check_cells": 0, "cells_from_cache": 0}, 0, 0, 0
os.makedirs(os.path.join(args.out, "cells"), exist_ok=True)


def readout(X, Bid, Eid):
    """X (N, T) ids; B, E ids per row -> z_B, z_E, lse, top1 at the last position."""
    r = {k: [] for k in ("z_B", "z_E", "lse", "top1")}
    for s in range(0, len(X), args.batch):
        ids = torch.from_numpy(X[s:s + args.batch]).to(args.device)
        h = model.base_model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        z = (h.float() @ W.T).cpu()                                            # (b, V) float32
        if "unembed_maxdiff" not in checks:
            full = model(input_ids=ids[:4], use_cache=False).logits[:, -1].float().cpu()
            checks["unembed_maxdiff"] = (full - z[:4]).abs().max().item()
            print(f"unembed check: max|z - model(ids).logits[:, -1]| = {checks['unembed_maxdiff']:.2e}", flush=True)
            if args.dtype == "float32":
                assert checks["unembed_maxdiff"] < 1e-3
        b, e = torch.from_numpy(Bid[s:s + args.batch]), torch.from_numpy(Eid[s:s + args.batch])
        am = z.argmax(1)
        r["z_B"].append(z.gather(1, b[:, None])[:, 0].numpy())
        r["z_E"].append(z.gather(1, e[:, None])[:, 0].numpy())
        r["lse"].append(z.logsumexp(1).numpy())
        r["top1"].append(torch.where(am == b, 0, torch.where(am == e, 1, 2)).numpy())
    return {k: np.concatenate(v) for k, v in r.items()}


with torch.inference_mode():
    for n_B, n_E, last in data.cells():
        out = data.generate(n_B, n_E, last, args.n, P, np.random.default_rng(
            [args.seed, n_B, n_E, int(last == "E")]), bos)
        data.check(out, n_B, n_E, last)
        checks["data_check_cells"] += 1
        M = n_B + n_E
        X = data.variants(out).reshape(-1, out["ids"].shape[1])               # (n V, T), prompt-major
        kind, j = (np.tile(x, args.n) for x in data.variant_kinds(M))
        p = np.repeat(np.arange(args.n), M + 2)
        # per-cell results are cached so a killed run (OOM, preemption) resumes; reused only if the ids match
        cf = os.path.join(args.out, "cells", f"{n_B}_{n_E}_{last}.npz")
        if os.path.exists(cf) and np.array_equal(np.load(cf)["X"], X):
            zc = {k: v for k, v in np.load(cf).items() if k != "X"}
            checks["cells_from_cache"] += 1
        else:
            zc = readout(X, out["tok4"][p, 1], out["tok4"][p, 3])
            np.savez(cf, X=X, **zc)
        for k in zc:
            rows[k].append(zc[k])
        L = len(X)
        for k, v in (("n_B", n_B), ("n_E", n_E), ("last", int(last == "E"))):
            rows[k].append(np.full(L, v))
        rows["prompt"].append(p + offset); rows["kind"].append(kind); rows["j"].append(j)
        pad = lambda a: np.pad(a, ((0, 0), (0, 8 - M)), constant_values=-1)    # M <= 8
        per["cell"].append(np.tile([n_B, n_E, int(last == "E")], (args.n, 1)))
        per["ids"].append(out["ids"]); per["tok4"].append(out["tok4"])
        per["arr"].append(pad(out["arr"])); per["apos"].append(pad(out["apos"])); per["fresh"].append(pad(out["fresh"]))
        offset += args.n
        n_seq, n_tok = n_seq + L, n_tok + X.size
        print(f"n_B={n_B} n_E={n_E} last={last}  prompts {args.n}  sequences {L}  "
              f"elapsed {time.time() - t0:.0f}s", flush=True)

    if "unembed_maxdiff" not in checks:                                         # every cell came from the cache
        readout(X[:4], out["tok4"][p[:4], 1], out["tok4"][p[:4], 3])

R = {k: np.concatenate(rows[k]).astype(dt) for k, dt in FIELDS.items()}
Pp = {f"prompt_{k}": np.concatenate(v).astype(np.int32) for k, v in per.items()}
np.savez_compressed(os.path.join(args.out, "readouts.npz"), **R, **Pp)
commit = getattr(model.config, "_commit_hash", None)
if commit is None and not os.path.isdir(args.model):  # transformers 5 dropped _commit_hash: the cached config.json
    from huggingface_hub import hf_hub_download         # sits at .../snapshots/<commit>/config.json
    commit = os.path.basename(os.path.dirname(hf_hub_download(args.model, "config.json", local_files_only=True)))
cfg = dict(vars(args), commit=commit, torch=torch.__version__, transformers=transformers.__version__,
           numpy=np.__version__, bos=bos, pool_size=len(P), n_prompts=offset, n_sequences=n_seq,
           n_tokens=n_tok, checks=checks, wall_s=time.time() - t0)
with open(os.path.join(args.out, "config.json"), "w") as f:
    json.dump(cfg, f, indent=1)
print(f"wrote {args.out}  prompts {offset}  sequences {n_seq}  tokens {n_tok}  wall {cfg['wall_s']:.0f}s")
