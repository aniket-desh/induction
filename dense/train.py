"""Dense-checkpoint replica of Pythia-70M's early training: plain PyTorch + DDP on HF `GPTNeoXForCausalLM`.

    torchrun --nproc_per_node 8 -m dense.train --out DIR --data ROWS.bin --init released:STEP0_DIR \
        --order pythia --updates 4096

Recipe (common.py, sources in RECIPE.md): Adam (decoupled weight decay 0.1 on weight matrices and embeddings, none on
biases and LayerNorm parameters), betas (0.9, 0.95), eps 1e-8, global batch 1024 rows of 2048 inputs, loss = mean
next-token cross-entropy over all 2048 x 1024 positions (no masking of end-of-document tokens, no attention reset at
document boundaries), gradient clipping at global norm 1.0, lr warmup over 1430 updates from 0 then cosine
(gpt-neox v1.0 AnnealingLR), fp16 mixed precision with DeepSpeed-style dynamic loss scaling. An update whose
gradient overflows is skipped and does not advance the learning-rate schedule, as in DeepSpeed; it still counts as
a training iteration for checkpoint names, as in gpt-neox.

Precision differs from the original in one way that is not avoidable here: gpt-neox ran the whole model in fp16
(DeepSpeed fp16 engine with fp32 master weights); this runs fp32 weights under `torch.autocast(float16)`, so matmuls
are fp16 and LayerNorm, softmax and the loss are fp32.

Outputs in --out: `step{N}/` (HF format; float32 weights by default, like the released `model.safetensors` files, `train_state.json`, `DONE`
last) at every save step, `train_log.jsonl` (one line per iteration: loss, lr, grad norm, loss scale, overflow),
`resume.pt` (fp32 weights, Adam state, scaler, counters; every --resume_every iterations) and `run.json`.

Init modes: `released:DIR` loads the released step-0 weights from an HF folder; `seed:N` draws Pythia's initialisation
(gpt-neox v1.0 init_functions.py) with torch seed N: small_init N(0, 2/(5 d)) for the embedding, the fused QKV, the
MLP input and the unembedding; wang_init N(0, (2 / (L sqrt d))^2) for the attention output and MLP output
projections; biases 0; LayerNorm weight 1, bias 0.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import queue
import subprocess
import threading
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .common import (BATCH_ROWS, BETAS, EPS, GRAD_CLIP, SEQ, WEIGHT_DECAY, LossScaler, RowReader, lr_at,
                     row_order, save_steps)


def pythia_init_(model, seed: int):
    """Pythia's initialisation scheme, in place (see module docstring)."""
    cfg = model.config
    d, L = cfg.hidden_size, cfg.num_hidden_layers
    small, wang = math.sqrt(2 / (5 * d)), 2 / L / math.sqrt(d)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "layernorm" in name or "layer_norm" in name:
                p.fill_(1.0 if name.endswith("weight") else 0.0)
            elif name.endswith("bias"):
                p.zero_()
            elif name.endswith("attention.dense.weight") or name.endswith("mlp.dense_4h_to_h.weight"):
                p.copy_(torch.randn(p.shape, generator=g) * wang)
            else:      # embed_in, query_key_value, dense_h_to_4h, embed_out
                p.copy_(torch.randn(p.shape, generator=g) * small)
    return model


def build_model(init: str, config_dir: str):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    kind, arg = init.split(":", 1)
    if kind == "released":
        m = GPTNeoXForCausalLM.from_pretrained(arg, torch_dtype=torch.float32, attn_implementation="sdpa")
    elif kind == "seed":
        cfg = GPTNeoXConfig.from_pretrained(config_dir)
        cfg._attn_implementation = "sdpa"
        m = pythia_init_(GPTNeoXForCausalLM(cfg).float(), int(arg))
    else:
        raise ValueError(init)
    return m


def param_groups(model):
    """gpt-neox get_params_for_weight_decay_optimization: no decay for LayerNorm parameters and biases."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if (name.endswith("bias") or "layernorm" in name or "layer_norm" in name) else decay).append(p)
    return [dict(params=decay, weight_decay=WEIGHT_DECAY), dict(params=no_decay, weight_decay=0.0)]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True, help="local copy of the preshuffled rows (fetch.py data)")
    ap.add_argument("--init", required=True, help="released:DIR or seed:N")
    ap.add_argument("--config_dir", default=None, help="HF folder whose config.json is used for seed:N init")
    ap.add_argument("--order", default="pythia", help="pythia | perm:SEED | offset:K (common.row_order)")
    ap.add_argument("--updates", type=int, default=4096)
    ap.add_argument("--save", default="default", help="'default' (common.save_steps) or comma-separated steps")
    ap.add_argument("--micro", type=int, default=32, help="rows per micro-batch per GPU")
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--match_grad_scale", type=int, default=0,
                    help="1: each micro-batch backward is of (its own mean loss) x loss scale, as in gpt-neox with "
                         "gas 1, so fp16 activation gradients have the original's magnitudes when --micro 32")
    ap.add_argument("--resume_every", type=int, default=256)
    ap.add_argument("--save_dtype", default="float32", help="float32 (like the released model.safetensors) or float16")
    ap.add_argument("--no_save_after", type=int, default=10 ** 9, help="timing runs: save nothing after this step")
    a = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    assert BATCH_ROWS % (world * a.micro) == 0
    per_rank = BATCH_ROWS // world
    accum = per_rank // a.micro
    os.makedirs(a.out, exist_ok=True)

    model = build_model(a.init, a.config_dir or a.init.split(":", 1)[1]).to(dev)
    opt = torch.optim.AdamW(param_groups(model), lr=0.0, betas=BETAS, eps=EPS, fused=True)
    scaler = LossScaler()
    it, applied, skipped = 0, 0, 0
    resume = os.path.join(a.out, "resume.pt")
    if os.path.exists(resume):
        st = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load(st["scaler"])
        it, applied, skipped = st["it"], st["applied"], st["skipped"]
        if rank == 0:
            print(f"resumed at iteration {it}", flush=True)
    raw = model
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], gradient_as_bucket_view=True)
    fwd = torch.compile(ddp) if a.compile else ddp

    saves = set(save_steps(a.updates)) if a.save == "default" else {int(s) for s in a.save.split(",")}
    order = row_order(a.order, a.updates)
    reader = RowReader(a.data)
    if rank == 0:
        json.dump(dict(args=vars(a), world=world, per_rank=per_rank, accum=accum, saves=sorted(saves),
                       code_commit=git_commit(), torch=torch.__version__,
                       gpu=torch.cuda.get_device_name(dev)), open(os.path.join(a.out, "run.json"), "w"), indent=1)

    def rows_for(u):     # rows of update u (1-based) for this rank
        lo = (u - 1) * BATCH_ROWS + rank * per_rank
        idx = np.arange(lo, lo + per_rank) if order is None else order[lo: lo + per_rank]
        return torch.from_numpy(reader.rows(idx).astype(np.int64)).pin_memory()

    gmul = accum if a.match_grad_scale else 1      # backward of (micro mean / accum) * scale * gmul
    q: queue.Queue = queue.Queue(maxsize=3)

    def producer():
        for u in range(it + 1, a.updates + 1):
            q.put(rows_for(u))
    threading.Thread(target=producer, daemon=True).start()

    saver = cf.ThreadPoolExecutor(1)
    pending = []

    def save(step):
        if rank != 0 or step > a.no_save_after:
            return
        sdt = getattr(torch, a.save_dtype)
        sd16 = {k: v.detach().to("cpu", sdt, copy=True) for k, v in raw.state_dict().items()}
        state = dict(step=step, applied_updates=applied, skipped_updates=skipped, loss_scale=scaler.scale,
                     next_lr=lr_at(applied), init=a.init, order=a.order)

        def write():
            d = os.path.join(a.out, f"step{step}")
            raw.config.torch_dtype = sdt
            raw.save_pretrained(d, state_dict=sd16, safe_serialization=True)
            json.dump(state, open(os.path.join(d, "train_state.json"), "w"))
            open(os.path.join(d, "DONE"), "w").close()
        pending.append(saver.submit(write))

    if it == 0 and 0 in saves:
        save(0)
    log = open(os.path.join(a.out, "train_log.jsonl"), "a") if rank == 0 else None
    t_last = time.time()
    while it < a.updates:
        u = it + 1
        batch = q.get().to(dev, non_blocking=True)
        loss_sum = torch.zeros((), device=dev)
        for k in range(accum):
            mb = batch[k * a.micro:(k + 1) * a.micro]
            x, y = mb[:, :SEQ], mb[:, 1:]
            sync = k == accum - 1
            ctx = torch.autocast("cuda", dtype=torch.float16)
            with ctx, (ddp.no_sync() if not sync else torch.enable_grad()):
                logits = fwd(input_ids=x).logits
                loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), y.reshape(-1)) / accum
                (loss * scaler.scale * gmul).backward()
            loss_sum += loss.detach()
        # DDP averaged the scaled gradients over ranks; unscale, then check for overflow on the global gradient
        for p in raw.parameters():
            p.grad.div_(scaler.scale * gmul)
        gnorm = torch.nn.utils.clip_grad_norm_(raw.parameters(), GRAD_CLIP, foreach=True)
        overflow = not torch.isfinite(gnorm).item()
        lr = lr_at(applied)
        if overflow:
            skipped += 1
        else:
            for g in opt.param_groups:
                g["lr"] = lr
            opt.step()
            applied += 1
        opt.zero_grad(set_to_none=True)
        scaler_before = scaler.scale
        scaler.update(overflow)
        it = u
        dist.all_reduce(loss_sum)
        if rank == 0:
            now = time.time()
            log.write(json.dumps(dict(step=u, loss=loss_sum.item() / world, lr=lr if not overflow else None,
                                      gnorm=gnorm.item() if not overflow else None, scale=scaler_before,
                                      overflow=overflow, applied=applied, secs=round(now - t_last, 3))) + "\n")
            log.flush()
            if u % 16 == 0 or u <= 4:
                print(f"it {u} loss {loss_sum.item() / world:.4f} lr {lr:.3g} gnorm {gnorm.item():.3g} "
                      f"scale {scaler_before:g} skipped {skipped} {BATCH_ROWS * SEQ / (now - t_last) / world:.0f} "
                      f"tok/s/gpu", flush=True)
            t_last = now
        if u in saves:
            save(u)
        if rank == 0 and (u % a.resume_every == 0 or u == a.updates) and u <= a.no_save_after:
            for f in pending:
                f.result()
            torch.save(dict(model=raw.state_dict(), opt=opt.state_dict(), scaler=scaler.state(), it=it,
                            applied=applied, skipped=skipped), resume + ".tmp")
            os.replace(resume + ".tmp", resume)
            json.dump(dict(it=it), open(os.path.join(a.out, "resume_it.json"), "w"))   # checkpoints <= it are final
    for f in pending:
        f.result()
    if rank == 0:
        open(os.path.join(a.out, "TRAIN_DONE"), "w").write(json.dumps(dict(updates=it, applied=applied,
                                                                          skipped=skipped)))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
