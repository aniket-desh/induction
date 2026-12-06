"""Checks of the recipe and comparison of replica checkpoints with the released ones (run on a worker).

    python -m dense.validate weights --released DIR --out F.json
        Released checkpoints alone: fraction of values exactly representable in fp16; whether step1 equals step0 (the recipe predicts it: the first
        update has lr = 0); size of each later step's change; per-tensor std of step0 against Pythia's init formulas.

    python -m dense.validate order --released DIR --data ROWS.bin --steps 1000,2000,3000 --out F.json
        Data-order check, paired across checkpoints so batch content cancels. Released checkpoint step N was saved
        right after the update on rows [(N-1)*1024, N*1024) if the mapping in common.py is right. For each batch u
        in a window N-4 .. N+4 and 8 later batches, d_u = mean over its first 512 rows of
        loss_{step N}(row) - loss_{step N+1000}(row). Under step N+1000 every one of these batches is ~1000 updates
        old, so d_u removes how hard the batch is; under step N the batches u <= N were just trained on and the
        batches u > N never seen, so d_u should step down between u = N+1 and u = N. Statistic:
        z = (d_N - mean of d_u over u > N) / sd of d_u over u > N (12 batches). Fixed reading: mapping confirmed if
        z < -3 and d_N is below every d_u with u > N; an offset is indicated if the step instead falls between
        another pair of neighbours with z < -3 there; otherwise inconclusive (the check is then not used).

    python -m dense.validate compare --replica DIR --released DIR --val VAL.npy --steps 1,2,4,... --out F.json
        Replica against released at each step: held-out loss per val row for both (paired), and parameter distance:
        rel = ||theta_rep - theta_rel|| / ||theta_rel - theta_0||, and the cosine between the two updates
        theta_rep - theta_0 and theta_rel - theta_0, overall and per tensor. If the reference run's step0 holds
        fp16 values (released checkpoints: float32 files of fp16-exact values) and the replica's doesn't, the
        replica's weights are rounded through fp16 for the parameter metrics, so both sides carry the same rounding.

All forwards run in float32 with TF32 off.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .common import BATCH_ROWS, SEQ, RowReader

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def sd_of(d):
    return load_file(os.path.join(d, "model.safetensors"))


def model_of(d, dev="cuda"):
    from transformers import GPTNeoXForCausalLM
    return GPTNeoXForCausalLM.from_pretrained(d, torch_dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()


@torch.no_grad()
def row_losses(model, rows: np.ndarray, bs=16, dev="cuda") -> np.ndarray:
    """Mean next-token cross-entropy of each row (2048 predictions per row)."""
    out = []
    for i in range(0, len(rows), bs):
        t = torch.from_numpy(rows[i:i + bs].astype(np.int64)).to(dev)
        lg = model(input_ids=t[:, :SEQ]).logits.float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t[:, 1:].reshape(-1), reduction="none")
        out.append(ce.view(len(t), SEQ).mean(1).cpu().numpy())
    return np.concatenate(out)


def check_weights(released, out):
    steps = sorted(int(s[4:]) for s in os.listdir(released) if s.startswith("step") and
                   os.path.exists(os.path.join(released, s, "DONE")))
    sds = {s: sd_of(os.path.join(released, f"step{s}")) for s in steps}
    s0 = sds[0]
    cfg = json.load(open(os.path.join(released, "step0", "config.json")))
    d, L = cfg["hidden_size"], cfg["num_hidden_layers"]
    small, wang = math.sqrt(2 / (5 * d)), 2 / L / math.sqrt(d)
    init = {}
    for k, v in s0.items():
        v = v.double()
        if "norm" in k:                     # LayerNorm: predicted constant value (weight 1, bias 0)
            pred = 1.0 if k.endswith("weight") else 0.0
        elif k.endswith("bias"):
            pred = 0.0
        elif k.endswith("attention.dense.weight") or k.endswith("dense_4h_to_h.weight"):
            pred = wang
        else:
            pred = small
        init[k] = dict(dtype=str(s0[k].dtype), shape=list(v.shape), mean=v.mean().item(), std=v.std().item(),
                       predicted_std_or_value=pred,
                       frac_fp16_exact=(s0[k].float() == s0[k].half().float()).double().mean().item())
    changes = {}
    prev = 0
    for s in steps[1:]:
        diff = {k: (sds[s][k].double() - sds[prev][k].double()) for k in s0}
        changes[f"{prev}->{s}"] = dict(
            identical=all(bool((dv == 0).all()) for dv in diff.values()),
            n_changed=int(sum((dv != 0).sum().item() for dv in diff.values())),
            n_total=int(sum(dv.numel() for dv in diff.values())),
            max_abs=max(dv.abs().max().item() for dv in diff.values()),
            bias_max_abs=max((dv.abs().max().item() for k, dv in diff.items() if k.endswith("bias")), default=0))
        prev = s
    fp16 = {s: float(sum((t.float() == t.half().float()).sum().item() for t in sds[s].values())
                     / sum(t.numel() for t in sds[s].values())) for s in steps}
    res = dict(steps=steps, init=init, changes=changes, frac_fp16_representable=fp16)
    print("fraction of weights exactly representable in fp16:", fp16, flush=True)
    json.dump(res, open(out, "w"), indent=1)
    for k, v in changes.items():
        print(k, v, flush=True)
    for k, v in init.items():
        print(f"{k:55s} {v['dtype']:14s} std {v['std']:.5f} pred {v['predicted_std_or_value']:.5f} "
              f"mean {v['mean']:+.5f}", flush=True)


def check_order(released, data, steps, out, nrows=512, gap=1000):
    reader = RowReader(data)
    rng = np.random.default_rng(0)
    res = {}
    for N in steps:
        later = sorted(rng.choice(np.arange(N + 10, min(N + 400, reader.n // BATCH_ROWS) + 1), 8, replace=False))
        us = list(range(max(1, N - 4), N + 5)) + [int(u) for u in later]
        rows = {u: reader.rows(np.arange((u - 1) * BATCH_ROWS, (u - 1) * BATCH_ROWS + nrows)) for u in us}
        L = {}
        for M in (N, N + gap):
            m = model_of(os.path.join(released, f"step{M}"))
            L[M] = {u: row_losses(m, rows[u], bs=32) for u in us}
            del m
            torch.cuda.empty_cache()
        per = {}
        for u in us:
            dd = L[N][u] - L[N + gap][u]
            per[u] = dict(d=float(dd.mean()), se=float(dd.std(ddof=1) / math.sqrt(len(dd))),
                          loss_N=float(L[N][u].mean()), loss_N_gap=float(L[N + gap][u].mean()))
            print(f"step{N} vs step{N + gap}, batch of update {u}: d = {per[u]['d']:+.5f} +- {per[u]['se']:.5f} "
                  f"(loss {per[u]['loss_N']:.4f} / {per[u]['loss_N_gap']:.4f})", flush=True)
        unseen = np.array([per[u]["d"] for u in us if u > N])
        z = (per[N]["d"] - unseen.mean()) / unseen.std(ddof=1)
        # z of every candidate boundary b (batches <= b trained, > b unseen) within the window, for the offset reading
        zb = {}
        for b in range(max(1, N - 4), N + 4):
            un = np.array([per[u]["d"] for u in us if u > b])
            zb[b] = float((per[b]["d"] - un.mean()) / un.std(ddof=1))
        confirmed = bool(z < -3 and per[N]["d"] < unseen.min())
        res[N] = dict(per_update=per, z_last_trained=float(z), z_by_boundary=zb, confirmed=confirmed)
        print(f"step{N}: z = {z:.2f}, confirmed = {confirmed}; z by boundary {zb}", flush=True)
    json.dump(res, open(out, "w"), indent=1)


def compare(replica, released, val, steps, out, n_boot=10000):
    rows = np.load(val)
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(rows), size=(n_boot, len(rows)))
    th0_raw = sd_of(os.path.join(released, "step0"))
    th0 = {k: v.double() for k, v in th0_raw.items()}
    fp16_exact = lambda sd: sum((t == t.half().float()).sum().item() for t in sd.values()) / sum(
        t.numel() for t in sd.values())
    round_rep = (fp16_exact(sd_of(os.path.join(released, f"step{max(steps)}"))) > 0.999
                 and fp16_exact(sd_of(os.path.join(replica, f"step{max(steps)}"))) < 0.999)
    print(f"rounding replica through fp16 for parameter metrics: {round_rep}", flush=True)
    res = {}
    for s in steps:
        dr, dl = os.path.join(replica, f"step{s}"), os.path.join(released, f"step{s}")
        a, b = sd_of(dr), sd_of(dl)
        if round_rep:
            a = {k: v.half().float() for k, v in a.items()}
        num = den = dot = na = 0.0
        per = {}
        for k in th0:
            ua, ub = a[k].double() - th0[k], b[k].double() - th0[k]
            n_ = (ua - ub).pow(2).sum().item(); d_ = ub.pow(2).sum().item(); dt = (ua * ub).sum().item()
            na_ = ua.pow(2).sum().item()
            num += n_; den += d_; dot += dt; na += na_
            per[k] = dict(rel=math.sqrt(n_ / d_) if d_ > 0 else None,
                          cos=dt / math.sqrt(na_ * d_) if na_ > 0 and d_ > 0 else None)
        la = row_losses(model_of(dr), rows)
        lb = row_losses(model_of(dl), rows)
        diff = la - lb
        bd = diff[boot].mean(1)
        res[s] = dict(loss_replica=float(la.mean()), loss_released=float(lb.mean()), loss_diff=float(diff.mean()),
                      loss_diff_ci=[float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
                      param_rel=math.sqrt(num / den) if den > 0 else None,
                      update_cos=dot / math.sqrt(na * den) if na > 0 and den > 0 else None,
                      update_norm_replica=math.sqrt(na), update_norm_released=math.sqrt(den), per_tensor=per)
        r = res[s]
        print(f"step {s}: loss rep {r['loss_replica']:.4f} rel {r['loss_released']:.4f} diff {r['loss_diff']:+.4f} "
              f"[{r['loss_diff_ci'][0]:+.4f}, {r['loss_diff_ci'][1]:+.4f}]  param rel {r['param_rel']}  "
              f"update cos {r['update_cos']}  |du| {r['update_norm_replica']:.4g} vs {r['update_norm_released']:.4g}",
              flush=True)
        json.dump(dict(replica=replica, released=released, val=val, n_val_rows=len(rows),
                       replica_rounded_fp16=round_rep, steps=res),
                  open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["weights", "order", "compare"])
    ap.add_argument("--released", required=True)
    ap.add_argument("--replica")
    ap.add_argument("--data")
    ap.add_argument("--val")
    ap.add_argument("--steps", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    steps = [int(s) for s in a.steps.split(",") if s]
    if a.what == "weights":
        check_weights(a.released, a.out)
    elif a.what == "order":
        check_order(a.released, a.data, steps, a.out)
    else:
        compare(a.replica, a.released, a.val, steps, a.out)


if __name__ == "__main__":
    main()
