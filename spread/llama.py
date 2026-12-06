"""Stage B: perturbation spread of a source-token swap in Llama-3.1-8B (final weights), every hidden state and position.

    python -m spread.llama run --model meta-llama/Llama-3.1-8B --manifest experiments/llama-demos/manifest \
        --out runs/spread-llama/bf16 --dtype bfloat16 [--n 32 --K 1]
    python -m spread.llama summarize --run runs/spread-llama/bf16 --out experiments/spread-llama/summary \
        [--fp32 runs/spread-llama/fp32_n32 --bf16_small runs/spread-llama/bf16_n32]

Observables and storage as in spread.run (D_g, Q, Qnull, V_g, I; per-block sums over K blocks, block = family
index * K // F; `<out>/spread.npz` under 'prim/<cell>/...', plus info.json). Sites are the 33 hidden states the HF
model returns: hs_0 = token embedding, hs_l = output of decoder layer l - 1 for l = 1..31, hs_32 = the final RMSNorm
of layer 31's output (the unembedding's input; HF does not return layer 31's un-normed output).

Batching: each batch holds whole families, so the B and C prompts of a pair, and all six prompts of a family, go
through the model together. In bfloat16 a prompt's activations depend on the batch it is in (llama-demos amendment 1),
and exact check 1 is computed on exactly the activations that were run. Logits of B and C at the query are the final
hidden state, cast to float32, times the float32 unembedding rows (no bias), so I_act and I see the same h.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from pythia import prompts as P
from pythia.common import jackknife  # noqa: F401  (used through spread.analyze)
from .run import SpreadMoments


@torch.inference_mode()
def hidden(model, toks: np.ndarray, device) -> torch.Tensor:
    """toks (n, 6, T) -> X (n, 6, 33, T, d) float32 (the computed dtype, cast without rounding)."""
    n, Pn, T = toks.shape
    ids = torch.as_tensor(toks.reshape(n * Pn, T), device=device)
    out = model.base_model(ids, output_hidden_states=True)
    assert torch.equal(out.hidden_states[-1], out.last_hidden_state)
    H = torch.stack(out.hidden_states, 1)
    return H.float().view(n, Pn, H.shape[1], T, H.shape[-1])


@torch.inference_mode()
def run_cell(model, cell, fam, F, bs, K, device, check: dict) -> dict:
    W = model.get_output_embeddings().weight                                # (V, d)
    S = model.config.num_hidden_layers + 1
    s = cell.q - cell.d
    mom = SpreadMoments(S, cell.T, model.config.hidden_size, cell.q, s, K=K, device=device)
    read = {k: np.zeros((F, 6), np.float32) for k in ("logit_B", "logit_C")}
    I_act = np.zeros(F)
    for i0 in range(0, F, bs):
        idx = np.arange(i0, min(F, i0 + bs))
        toks, _ = P.render(cell, fam, idx, check["bos"])
        tok = torch.as_tensor(fam["tok"][idx].astype(np.int64), device=device)
        X = hidden(model, toks, device)
        mom.update(X, torch.as_tensor(idx * K // F, device=device))
        h = X[:, :, -1, cell.q]                                             # (n, 6, d) final norm at the query
        uB, uC = W[tok[:, P.B]].float(), W[tok[:, P.C]].float()             # (n, d)
        read["logit_B"][idx] = (h * uB[:, None]).sum(-1).cpu().numpy()
        read["logit_C"][idx] = (h * uC[:, None]).sum(-1).cpu().numpy()
        hd, u = h.double(), (uC - uB).double()
        I_act[idx] = (((hd[:, 1] - hd[:, 0]) - (hd[:, 3] - hd[:, 2])) * u).sum(-1).cpu().numpy()
        if "logit_check" not in check:
            # right position and final norm: the first family's six prompts, the same batch shape, against the model's
            # own logits (tolerance as in singlesrc.run.check_logits)
            from singlesrc.run import check_logits, query_logits
            ids = torch.as_tensor(toks[0], device=device)
            check["logit_check"] = check_logits(model, ids, query_logits(model, ids))
            print("logit check", check["logit_check"], flush=True)
        del X
    out = {k: v.cpu().numpy() for k, v in mom.raw().items()}
    return dict(out, **read, I_act=I_act)


def run(a):
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    cells, fams, meta = P.load_manifest(a.manifest)
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype="auto").to(a.device).to(getattr(torch, a.dtype)).eval()
    print(f"loaded {a.model} on {a.device} {a.dtype}, {time.time() - t0:.0f}s", flush=True)
    check = {"bos": int(meta.get("bos_id", P.BOS))}
    res, timing, run_cells = {}, {}, []
    for cell in cells:
        n_all = len(fams[cell.name]["dk"])
        F = n_all if a.n is None else min(a.n, n_all)
        fam ={k: v[:F] for k, v in fams[cell.name].items()}
        t1 = time.time()
        r = run_cell(model, cell, fam, F, a.batch, a.K, a.device, check)
        res.update({f"prim/{cell.name}/{k}": v for k, v in r.items()})
        timing[cell.name] = round(time.time() - t1, 1)
        run_cells.append([f"prim/{cell.name}", F])
        print(f"cell {cell.name}: {F} families in {timing[cell.name]} s", flush=True)
    np.savez_compressed(f"{a.out}/spread.npz", **res)
    import transformers

    from singlesrc.run import model_commit
    S = model.config.num_hidden_layers + 1
    info = dict(vars(a), model_commit=model_commit(a.model), cells=run_cells, timing_s=timing, K=a.K,
                sites=[f"hs_{l}" for l in range(S)], conditions=P.CONDITIONS, logit_check=check.get("logit_check"),
                torch=torch.__version__, transformers=transformers.__version__, python=sys.version.split()[0],
                gpu=torch.cuda.get_device_name() if a.device.startswith("cuda") else None, wall_s=time.time() - t0)
    json.dump(info, open(f"{a.out}/info.json", "w"), indent=1)
    open(f"{a.out}/DONE", "w").close()


def summarize(a):
    """summary.npz: per cell, full position x site maps of [D_m, D_c, D_n, Q, Qnull] under both normalisations with
    [est, lo, hi] (32-block jackknife), the differences Q - Qnull and D_m - D_c, N and I; precision.json: the
    bfloat16 and float32 runs on the same first families compared at the query."""
    from .analyze import QTY, cell_quantities, jk

    os.makedirs(a.out, exist_ok=True)
    info = json.load(open(f"{a.run}/info.json"))
    z = np.load(f"{a.run}/spread.npz")
    design = {c.name: c for c in P.load_manifest(info["manifest"])[0]}
    out = dict(cells=np.array([c for c, _ in info["cells"]]), nfam=np.array([F for _, F in info["cells"]]),
               sites=np.array(info["sites"]), qty=np.array(QTY))
    for c, _ in info["cells"]:
        cell = design[c.split("/")[1]]
        r = cell_quantities(z, c, cell.q - cell.d)
        for k in ("N", "V"):
            x = r[k]                                                      # (K+1, 5, S, T)
            out[f"{c}/ser_{k}"] = jk(x)
            out[f"{c}/diff_{k}"] = jk(np.stack([x[:, 3] - x[:, 4], x[:, 0] - x[:, 1]], 1))   # [Q - Qnull, Dm - Dc]
        out[f"{c}/N_emb"], out[f"{c}/I"] = jk(r["N_emb"]), jk(r["I"])
        q = cell.q                                                        # Q(q)/Q(q-1) and Q(q)/mean Q over (s, q)
        out[f"{c}/ratio_N"] = jk(np.stack([r["N"][:, 3, :, q] / r["N"][:, 3, :, q - 1],
                                           r["N"][:, 3, :, q] / r["N"][:, 3, :, cell.q - cell.d + 1:q].mean(-1)], 1))
    np.savez_compressed(f"{a.out}/summary.npz", **out)
    if a.fp32:
        prec = {}
        zs, zf = np.load(f"{a.bf16_small}/spread.npz"), np.load(f"{a.fp32}/spread.npz")
        for c, _ in json.load(open(f"{a.fp32}/info.json"))["cells"]:
            cell = design[c.split("/")[1]]
            rb, rf = (cell_quantities(zz, c, cell.q - cell.d)["N"][0][..., cell.q] for zz in (zs, zf))   # (5, S)
            Ib, If = (cell_quantities(zz, c, cell.q - cell.d)["I"][0] for zz in (zs, zf))
            rel = np.abs(rb - rf) / np.maximum(np.abs(rf), 1e-12)
            prec[c] = dict(n_families=int(len(zf[f"{c}/I_act"])), I_bf16=float(Ib), I_fp32=float(If),
                           max_rel_diff_at_query={q: float(rel[i, 1:].max()) for i, q in enumerate(QTY)},
                           median_rel_diff_at_query={q: float(np.median(rel[i, 1:])) for i, q in enumerate(QTY)},
                           max_abs_diff_at_query={q: float(np.abs(rb - rf)[i, 1:].max()) for i, q in enumerate(QTY)},
                           Q_at_query_bf16=rb[3].tolist(), Q_at_query_fp32=rf[3].tolist(),
                           Qnull_at_query_bf16=rb[4].tolist(), Qnull_at_query_fp32=rf[4].tolist())
        json.dump(prec, open(f"{a.out}/precision.json", "w"), indent=1)
        print(json.dumps({c: {k: v for k, v in p.items() if "rel" in k or k.startswith("I_")} for c, p in prec.items()},
                         indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    r.add_argument("--manifest", default="experiments/llama-demos/manifest")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=None, help="first n families per cell (default all)")
    r.add_argument("--K", type=int, default=32, help="jackknife blocks")
    r.add_argument("--batch", type=int, default=1, help="families per batch (x6 prompts)")
    r.add_argument("--device", default="cuda")
    r.add_argument("--dtype", default="bfloat16")
    s = sub.add_parser("summarize")
    s.add_argument("--run", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--fp32", default=None)
    s.add_argument("--bf16_small", default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
