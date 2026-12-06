"""Run P5 (full patching) or P6 (lag versus source alignment) at a list of checkpoints, one folder per step.

    python -m patch.run --what p5 --source EleutherAI/pythia-70m --manifest MANIFEST --out runs/X \
        --steps 0,1000,143000 --shard 0/4
    python -m patch.run --what p6 --source /workspace-global/induction-dense/runs/r0 ...   (local HF folders)

`--source` is a Hub repo (branches step{N}) or a local root holding step{N}/ folders (patch.ckpt). Each step's
folder gets its .npz files, info.json (model, revision, commit or weights hash, code commit, timings) and DONE last;
a step with DONE is skipped on rerun.

P5 output, `p5_<cell>.npz` per primary cell and per source-first d = 32 cell (F families, 6 prompts; see patch.p5 for every group):
    m0, logit_B, logit_C, logit_E, top1, shuf_collide (F, 6); R (F, 6, 7, L+1); Rshuf, KEY, KEYsk (F, 6, L+1);
    HQ, KZS, KES (F, 6, L, nh); HV, HK (F, 6, L, nh+1); att_qs, att_ssk (F, 6, L, nh).
P6 output, `p6.npz` with keys '<group>/<cell>/<name>':
    group 'dist' = the seven decoy-first q = 128 distance cells of each filler, first n_dist families each (the
    d = 32 cell is the primary cell's first n_dist families), group 'prim' = the primary cells at n_primary;
    names: lag, cross, dlag, dcross (K+1 jackknife rows first), var, dnorm (patch.p6.Moments.coefficients);
    m0, logit_B, logit_C, logit_E, top1 (F, 6); dec_* (patch.p6.decode, per eval family); 'dist' also has patch
    (F, 6, 3, L+1) = pythia.measure light patches [src, query, edge].
    'pooled/<filler>/lag' (K+1, 3, S, T): the fixed-lag average over the seven distance cells.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time

import numpy as np
import torch

from pythia import prompts as P
from pythia.common import site_names, checkpoint_steps
from pythia.measure import run_batch as light_batch, readouts
from pythia.model import Pythia
from pythia.run import coarse_to_fine, code_commit, P5_STEPS
from . import ckpt, p5, p6

PRIMARY = ["random_decoy-first_q128_d32", "natural_decoy-first_q128_d32"]
# P5 also runs on the source-first d = 32 cells (1024 families each): there the decoy pair sits between the source and
# the query, so the decoy-key and decoy-value patches are informative (in decoy-first cells they are exact nulls).
P5_CELLS = PRIMARY + ["random_source-first_q128_d32", "natural_source-first_q128_d32"]
# Reduced P5 specs for the dense-replica runs (patch-dense; {group: layers}, see patch.p5). The all-heads layer
# patches and the source residual patch per layer come from the replicas' pythia.run outputs (meas), so P5 adds the
# per-head source->query value patch and edge knockout (layers 2-5, plus the all-heads knockout), the key transfer
# K per layer (KEY; l = 0 is exactly 0 and l = L reads nothing, so 1-5) and the per-head output at the source
# (KZS, layers 0-3: below l* = 3 in every replica, plus layer 3 for a layer-4 read). 'dense_sel' adds the head
# output at the query (HQ, all layers) for the candidate-head rule at step 4096 on `select`.
SPECS = {"full": None, "clean": {},           # 'clean': no patch, only m0 and the clean run's attention probabilities
         "dense": {"HV": [2, 3, 4, 5], "HK": [2, 3, 4, 5], "KEY": [1, 2, 3, 4, 5], "KZS": [0, 1, 2, 3]},
         "dense_sel": {"HV": [2, 3, 4, 5], "HK": [2, 3, 4, 5], "KEY": [1, 2, 3, 4, 5], "KZS": [0, 1, 2, 3],
                       "HQ": [0, 1, 2, 3, 4, 5]}}


def p5_families(n_cell: int, a) -> np.ndarray:
    """Family indices for P5: the first min(n, n_primary), optionally only `select` (first quarter) or only `eval`
    (the rest), and every `fam_stride`-th family. Indices are kept so the analysis puts each family in its block (index * 32 // F)."""
    F = min(n_cell, a.n_primary)
    idx = np.arange(F)
    assert not (a.p5_select_only and a.p5_eval_only)
    if a.p5_select_only:
        idx = idx[: F // 4]
    if a.p5_eval_only:
        idx = idx[F // 4:]
    return idx[:: a.fam_stride]


def dist_cells(filler):
    return [f"{filler}_decoy-first_q128_d{d}" for d in P.DISTANCES]


@torch.no_grad()
def allpos(model: Pythia, toks: np.ndarray, q: np.ndarray, tok: np.ndarray):
    """Clean forward. Returns X (n, 6, S, T, d) float32 on GPU at every position and site (resid_pre_0,
    resid_post_0..L-1, ln_final) and the behaviour readouts at the query."""
    n, Pn, T = toks.shape
    N = n * Pn
    dev = model.device
    x = torch.as_tensor(toks.reshape(N, T), device=dev)
    qq = torch.as_tensor(np.repeat(q, Pn), device=dev)
    tk = torch.as_tensor(np.repeat(tok, Pn, axis=0), device=dev).long()
    r = torch.arange(N, device=dev)
    S = tk[r, P.B + r % 2]                      # B for even prompt index, C for odd (C = B + 1)
    cache = {f"resid_pre.{l}": None for l in range(model.L + 1)}
    lg = model.forward(x, readout_pos=qq, cache=cache)
    R = [cache[f"resid_pre.{l}"] for l in range(model.L + 1)]
    R.append(model._ln(R[-1], model.lnf))
    X = torch.stack(R, 1).view(n, Pn, len(R), T, -1)
    rd = readouts(lg, tk, S)
    return X, {k: v.view(n, Pn).cpu().numpy() for k, v in rd.items() if k in ("logit_B", "logit_C", "logit_E", "top1")}


def run_p5(model, cells, fams, a, out, timing):
    spec = SPECS[a.p5_spec]
    for name in (PRIMARY if a.p5_cells == "primary" else P5_CELLS):
        cell = cells[name]
        t0 = time.time()
        F = min(cell.n, a.n_primary)
        fam = {k: v[:F] for k, v in fams[name].items()}
        use = p5_families(cell.n, a)
        res = {}
        for i0 in range(0, len(use), a.bs_p5):
            j = np.arange(i0, min(len(use), i0 + a.bs_p5))
            idx = use[j]
            toks, pos = P.render(cell, fam, idx)
            o = p5.run_batch(model, toks, pos, fam["tok"][idx].astype(np.int64), spec=spec)
            for k, v in o.items():
                if k not in res:
                    res[k] = np.zeros((len(use),) + v.shape[1:], v.dtype)
                res[k][j] = v
        res["fam_idx"], res["F_cell"] = use, np.int64(F)
        np.savez(f"{out}/p5_{name}.npz", **res)
        timing[name] = round(time.time() - t0, 1)
        print(f"  p5 {name}: {timing[name]} s", flush=True)


def targets(model: Pythia, pool: np.ndarray) -> dict:
    pt = torch.as_tensor(pool, device=model.device).long()
    return {"WU": model.W_U - model.W_U[pt].mean(0), "WE": model.W_E - model.W_E[pt].mean(0)}


def run_p6(model, cells, fams, a, out, timing, pool):
    sites = site_names(model.L)
    S, d = len(sites), model.d
    U = targets(model, pool)
    res = {}

    def one_cell(group, name, F, ref, light):
        cell = cells[name]
        t0 = time.time()
        fam = {k: v[:F] for k, v in fams[name].items()}
        s = cell.q - cell.d
        mom = p6.Moments(S, cell.T, d, cell.q, s, ref=ref, device=model.device)
        act = torch.zeros(F, 6, S, d, device=model.device)
        read, patch = {}, (np.zeros((F, 6, 3, model.L + 1), np.float32) if light else None)
        for i0 in range(0, F, a.bs_p6):
            idx = np.arange(i0, min(F, i0 + a.bs_p6))
            toks, pos = P.render(cell, fam, idx)
            tok = fam["tok"][idx].astype(np.int64)
            X, rd = allpos(model, toks, pos["q"], tok)
            mom.update(X, torch.as_tensor(idx * p6.K_BLOCKS // F, device=model.device))
            act[torch.as_tensor(idx, device=model.device)] = X[:, :, :, cell.q]
            for k, v in rd.items():
                read.setdefault(k, np.zeros((F, 6), v.dtype))[idx] = v
            del X
            if light:
                patch[idx] = light_batch(model, toks, pos, tok, patch=True)["patch"]
        co = mom.coefficients()
        sel, ev = P.split(F)
        dec = p6.decode(act, torch.as_tensor(fam["tok"].astype(np.int64), device=model.device), U,
                        np.arange(F)[sel], np.arange(F)[ev])
        pre = f"{group}/{name}/"
        res.update({pre + k: v for k, v in co.items()})
        res.update({pre + k: v for k, v in read.items()})
        res.update({pre + "dec_" + k: v for k, v in dec.items()})
        if light:
            res[pre + "patch"] = patch
        timing[pre] = round(time.time() - t0, 1)
        return mom

    for filler in a.fillers.split(","):
        pooled, ref = None, None
        for name in dist_cells(filler):
            mom = one_cell("dist", name, min(cells[name].n, a.n_dist), ref, light=bool(a.p6_light))
            ref = mom.ref
            if pooled is None:
                c0 = cells[name]
                pooled = p6.Moments(S, c0.T, d, c0.q, None, ref=ref, device=model.device)
            pooled.add(mom)
            del mom
        res[f"pooled/{filler}/lag"] = pooled.coefficients()["lag"]
        del pooled
        print(f"  p6 dist {filler} done", flush=True)
    if a.n_primary > 0:
        for name in PRIMARY:
            if name.split("_")[0] in a.fillers.split(","):
                one_cell("prim", name, min(cells[name].n, a.n_primary), None, light=False)
    np.savez(f"{out}/p6.npz", **res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["p5", "p6"], required=True)
    ap.add_argument("--source", default="EleutherAI/pythia-70m", help="Hub repo or local root of step{N}/ folders")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default="default", help="'default' (P5: plan list; P6: all), 'all', or comma list")
    ap.add_argument("--n_primary", type=int, default=8192)
    ap.add_argument("--n_dist", type=int, default=1024)
    ap.add_argument("--fillers", default="random,natural")
    ap.add_argument("--bs_p5", type=int, default=256, help="families per batch in P5")
    ap.add_argument("--bs_p6", type=int, default=128, help="families per batch in P6")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--p5_spec", choices=list(SPECS), default="full", help="P5 groups and layers (SPECS)")
    ap.add_argument("--p5_cells", choices=["all", "primary"], default="all")
    ap.add_argument("--p5_select_only", type=int, default=0, help="P5 on the select quarter of families only")
    ap.add_argument("--p5_eval_only", type=int, default=0, help="P5 on the eval families only")
    ap.add_argument("--fam_stride", type=int, default=1, help="P5 on every k-th family (blocks are kept)")
    ap.add_argument("--p6_light", type=int, default=1, help="P6 light patches in the distance cells")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cl, fams, meta = P.load_manifest(a.manifest)
    cells = {c.name: c for c in cl}
    pool = np.load(os.path.join(a.manifest, "pool.npz"))["pool"]
    if ckpt.is_local(a.source):
        avail = ckpt.local_steps(a.source)
    else:
        avail = checkpoint_steps()
    if a.steps == "default":
        steps = [s for s in P5_STEPS if s in avail] if a.what == "p5" else avail
    elif a.steps == "all":
        steps = avail
    else:
        steps = [int(s) for s in a.steps.split(",")]
    i, k = map(int, a.shard.split("/"))
    mine = coarse_to_fine(steps[i::k])
    first = [s for s in mine if s <= 10000 or s == max(steps)]
    mine = first + [s for s in mine if s not in first]
    todo = [s for s in mine if not os.path.exists(f"{a.out}/step{s}/DONE")]
    print(f"{a.what} shard {i}/{k}: {len(todo)} of {len(mine)} steps to do", flush=True)
    prog = os.environ.get("ORCH_PROGRESS")
    ex = cf.ThreadPoolExecutor(1)
    nxt = ex.submit(ckpt.fetch, a.source, todo[0]) if todo else None
    failed = []
    for j, step in enumerate(todo):
        t0 = time.time()
        try:
            sd, cfg, info = nxt.result()
            err = None
        except Exception as e:
            sd, err = None, e
        if j + 1 < len(todo):
            nxt = ex.submit(ckpt.fetch, a.source, todo[j + 1])
        try:
            if sd is None:
                raise err
            model = Pythia(sd, cfg, "cuda")
            del sd
            out = f"{a.out}/step{step}"
            os.makedirs(out, exist_ok=True)
            timing = {}
            if a.what == "p5":
                run_p5(model, cells, fams, a, out, timing)
            else:
                run_p6(model, cells, fams, a, out, timing, pool)
            info = dict(info, what=a.what, timing_s=timing, code_commit=code_commit(), manifest=a.manifest,
                        n_primary=a.n_primary, n_dist=a.n_dist, p5_spec=a.p5_spec, p5_cells=a.p5_cells,
                        p5_select_only=a.p5_select_only, p5_eval_only=a.p5_eval_only, fam_stride=a.fam_stride, p6_light=a.p6_light, sites=site_names(model.L), L=model.L, nh=model.nh,
                        conditions=P.CONDITIONS, tf32=False, torch=torch.__version__,
                        gpu=torch.cuda.get_device_name())
            json.dump(info, open(f"{out}/info.json", "w"), indent=1)
            open(f"{out}/DONE", "w").close()
            del model
        except Exception as e:
            import traceback
            traceback.print_exc()
            failed.append(step)
            print(f"step {step} FAILED: {e!r}", flush=True)
        torch.cuda.empty_cache()
        msg = f"{a.what} shard {i}/{k}: step {step} in {time.time() - t0:.0f}s ({j + 1} of {len(todo)}, {len(failed)} failed)"
        print(msg, flush=True)
        if prog:
            with open(prog, "w") as f:
                f.write(msg + "\n")
    if failed:
        print(f"failed steps {failed}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
