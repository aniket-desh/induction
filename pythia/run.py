"""Run P2 (behaviour), P3 (spectra) and P4 (light patching) at a list of checkpoints, one output folder per step.

    python -m pythia.run --model EleutherAI/pythia-70m --manifest MANIFEST_DIR --out runs/X --steps all \
        --n_primary 8192 --n_other 1024 --shard 0/4

Per checkpoint, `<out>/step<N>/` holds (written as each part finishes; DONE is written last, and a step with DONE
is skipped on rerun):
  info.json            model, revision, Hub commit, step, code commit, family counts, timings
  behaviour.npz        '<cell>/<readout>' (F, 6) per prompt, CONDITIONS order
  spectra.npz          '<cell>/eig' (G, d) full-sample eigenvalues, '<cell>/<stat>' (R, G) for R weightings
                       [full, 32 delete-one-block, first 1/8, 1/4, 1/2 of families] (R = 1 if not jackknifed);
                       G = site-major x condition: g = site_index * 3 + condition_index; '<cell>/pr_unb' (G,) for
                       primary cells: (tr C)^2 / tr C^2 from unbiased disjoint-quadruple moment estimators
  patch.npz            '<cell>' (F, 6, 3, L+1) signed effects per recipient prompt, kinds [src, query, edge],
                       all families (select and eval) of the primary cells
  act_q_<cell>.npy     (n_actq, 6, S, d) float16 query activations at the S fixed sites for the first n_actq (256)
                       families of each primary cell, an audit sample (float32 if float16 would overflow)
  slots_<cell>.npy     (F, 6, 6, S, d) float16 at [dk, dv, sk, s, mid, q] (only at --slot_steps; none by default)
  allpos_<cell>.npy    (n_allpos, 6, T, L+1, d) float16 every position, residual sites (only at --slot_steps)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np
import torch

from . import prompts as P
from .measure import run_batch
from .model import Pythia, checkpoint_steps, site_names
from .common import claim_next, moment_estimators_meanfree, weights_sha256
from .spectra import spectra_from_acts

P5_STEPS = [0, 128, 256, 512, 1000, 2000, 3000, 4000, 8000, 16000, 64000, 143000]


def fetch(model_name: str, step: int, tries: int = 4, ckpt_root: str | None = None):
    """Return (CPU state dict, config, provenance dict) for one checkpoint.

    Hub (default): download branch `step{step}` to a temp dir, record its commit hash, delete the files; retries with a
    growing wait. Local (`ckpt_root`): load `<ckpt_root>/step{step}/` (an HF `save_pretrained` folder) and record its
    path and the SHA-256 of its weight files in place of a commit."""
    from transformers import GPTNeoXForCausalLM

    if ckpt_root:
        path = os.path.join(ckpt_root, f"step{step}")
        hf = GPTNeoXForCausalLM.from_pretrained(path, torch_dtype=torch.float32, attn_implementation="eager")
        sd = {k: v.clone() for k, v in hf.state_dict().items()}
        return sd, hf.config, dict(commit=None, path=os.path.abspath(path), weights_sha256=weights_sha256(path))
    for t in range(tries):
        tmp = tempfile.mkdtemp(prefix="pythia_ckpt_")
        try:
            hf = GPTNeoXForCausalLM.from_pretrained(model_name, revision=f"step{step}", torch_dtype=torch.float32,
                                                    cache_dir=tmp, attn_implementation="eager")
            sd = {k: v.clone() for k, v in hf.state_dict().items()}
            return sd, hf.config, dict(commit=getattr(hf.config, "_commit_hash", None))
        except Exception as e:
            if t == tries - 1:
                raise
            print(f"download of step{step} failed ({e!r}); retry {t + 1}", flush=True)
            time.sleep(30 * (t + 1))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def coarse_to_fine(xs):
    """Reorder so any prefix covers the list roughly evenly (van der Corput order of indices)."""
    n = len(xs)
    if n == 0:
        return []
    bits = max(1, (n - 1).bit_length())
    idx = sorted(range(2**bits), key=lambda i: int(format(i, f"0{bits}b")[::-1], 2))
    return [xs[i] for i in idx if i < n]


def code_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def cell_families(cell: P.Cell, a) -> int:
    return min(cell.n, a.n_primary if cell.name in P.PRIMARY else a.n_other)


def run_step(model: Pythia, info: dict, cells, fams, a, out: str, slot_cells: set):
    os.makedirs(out, exist_ok=True)
    L, d = model.L, model.d
    sites = site_names(L)
    G = len(sites) * 3
    timing = {}
    beh, spec, pat = {}, {}, {}
    slot_step = info["step"] in a.slot_steps
    patch_step = a.patch_steps is None or info["step"] in a.patch_steps
    for cell in cells:
        t0 = time.time()
        F = cell_families(cell, a)
        fam = {k: v[:F] for k, v in fams[cell.name].items()}
        primary = cell.name in P.PRIMARY
        bs = max(1, a.batch_tokens // (6 * cell.T))
        want_spec = primary or a.spectra_cells == "all"
        n_patch = min(F, a.n_patch) if a.n_patch else F
        read = {}
        patch = np.full((F, 6, 3, L + 1), np.nan, np.float32) if primary else None
        # query activations of every family in host memory (float32): spectra, pr_unb; saved: first n_actq (primary)
        act_q = np.zeros((F, 6, len(sites), d), np.float32) if want_spec else None
        save_slots = slot_step and cell.name in slot_cells
        slots = np.zeros((F, 6, 6, len(sites), d), np.float16) if save_slots else None
        n_all = min(a.n_allpos, F) if save_slots else 0
        allpos = np.zeros((n_all, 6, cell.T, L + 1, d), np.float16) if n_all else None
        for i0 in range(0, F, bs):
            idx = np.arange(i0, min(F, i0 + bs))
            toks, pos = P.render(cell, fam, idx)
            do_patch = patch_step and primary and idx[0] < n_patch   # first n_patch families: select picks l*, eval reports it
            o = run_batch(model, toks, pos, fam["tok"][idx].astype(np.int64), patch=do_patch,
                          save_slots=save_slots, save_allpos=bool(n_all) and i0 < n_all)
            for k, v in o["read"].items():
                read.setdefault(k, []).append(v)
            if want_spec:
                act_q[idx] = o["act_q"]
            if do_patch:
                keep = idx < n_patch
                patch[idx[keep]] = o["patch"][keep]
            if save_slots:
                slots[idx] = o["slots"]
            if "allpos" in o:
                k = idx < n_all
                allpos[idx[k]] = o["allpos"][k]
        beh.update({f"{cell.name}/{k}": np.concatenate(v) for k, v in read.items()})
        if want_spec:
            t1 = time.time()
            sp = spectra_from_acts(act_q, jack=primary or bool(a.jack_all), jack_eig=bool(a.jack_eig), device=model.device)
            timing[cell.name + "/spectra"] = round(time.time() - t1, 2)
            spec[f"{cell.name}/eig"] = sp["eig"].astype(np.float32)
            for k, v in sp["stats"].items():
                spec[f"{cell.name}/{k}"] = v
        if primary:
            pu = np.zeros(G)
            for si in range(len(sites)):
                for ci in range(3):
                    H = act_q[:, 2 * ci:2 * ci + 2, si].astype(np.float64)              # (F, 2, d), from float32
                    H = np.concatenate([H[:, 0], H[:, 1]])                              # B rows then C rows
                    t1, t2 = moment_estimators_meanfree(H)
                    pu[si * 3 + ci] = t1**2 / t2
            spec[f"{cell.name}/pr_unb"] = pu
            if patch_step:
                pat[cell.name] = patch
            a16 = act_q[:a.n_actq].astype(np.float16)
            if not np.isfinite(a16).all():
                print(f"warning: float16 overflow in act_q of {cell.name}; saving float32", flush=True)
                a16 = act_q[:a.n_actq]
            np.save(f"{out}/act_q_{cell.name}.npy", a16)
        if save_slots:
            np.save(f"{out}/slots_{cell.name}.npy", slots)
        if n_all:
            np.save(f"{out}/allpos_{cell.name}.npy", allpos)
        del act_q
        timing[cell.name] = round(time.time() - t0, 2)
    np.savez(f"{out}/behaviour.npz", **beh)
    np.savez(f"{out}/spectra.npz", **spec)
    np.savez(f"{out}/patch.npz", **pat)
    info = dict(info, timing_s=timing, sites=sites, conditions=P.CONDITIONS, code_commit=code_commit(),
                n_primary=a.n_primary, n_other=a.n_other, n_allpos=a.n_allpos, slot_step=slot_step,
                manifest=a.manifest, batch_tokens=a.batch_tokens, tf32=bool(a.tf32), n_actq=a.n_actq, ckpt_root=a.ckpt_root,
                spectra_cells=a.spectra_cells, jack_eig=a.jack_eig, jack_all=a.jack_all, n_patch=a.n_patch, patch_step=patch_step,
                torch=torch.__version__, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    with open(f"{out}/info.json", "w") as f:
        json.dump(info, f, indent=1)
    open(f"{out}/DONE", "w").close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-70m")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default="all", help="'all' or comma-separated steps")
    ap.add_argument("--n_primary", type=int, default=8192)
    ap.add_argument("--n_other", type=int, default=1024)
    ap.add_argument("--cells", default="all", help="'all', 'primary' or comma-separated cell names")
    ap.add_argument("--slot_steps", default="", help=f"steps with slot/every-position saves, e.g. {','.join(map(str, P5_STEPS))}")
    ap.add_argument("--n_actq", type=int, default=256, help="query activations saved for the first n families of each primary cell")
    ap.add_argument("--ckpt_root", default=None, help="local root of HF checkpoint folders <root>/step{N}/ instead of the Hub")
    ap.add_argument("--n_allpos", type=int, default=64)
    ap.add_argument("--batch_tokens", type=int, default=0,
                    help="tokens per batch; 0 = scale 6*256*129 for pythia-70m by 512*19 / (d_model * (3L+1))")
    ap.add_argument("--spectra_cells", default="all", choices=["all", "primary"])
    ap.add_argument("--jack_eig", type=int, default=1, help="0: jackknife PR and total variance from traces only")
    ap.add_argument("--n_patch", type=int, default=0, help="patch only the first n families of each primary cell (0 = all)")
    ap.add_argument("--patch_steps", default="all", help="'all', 'reduced' (steps <= 10000 and every 10000th after, plus "
                    "143000), 'reduced20k' (<= 4000, every 20000th, 143000) or comma-separated steps at which to patch")
    ap.add_argument("--jack_all", type=int, default=1, help="jackknife spectra for non-primary cells too")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--claim", action="store_true", help="take steps from the whole list by claim files (common.claim_next) "
                    "instead of the static every-k-th split; --shard then only labels the process")
    ap.add_argument("--tf32", type=int, default=0, help="1: allow TF32 matmuls (faster on large models, ~1e-3 rel. error)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = bool(a.tf32)
    torch.backends.cudnn.allow_tf32 = bool(a.tf32)
    a.slot_steps = {int(s) for s in a.slot_steps.split(",") if s}
    if a.patch_steps == "all":
        a.patch_steps = None
    elif a.patch_steps == "reduced":
        a.patch_steps = {s for s in checkpoint_steps() if s <= 10000 or s % 10000 == 0 or s == 143000}
    elif a.patch_steps == "reduced20k":      # coordinator note 004 (pythia-1b): <= 4000, every 20000th, 143000
        a.patch_steps = {s for s in checkpoint_steps() if s <= 4000 or s % 20000 == 0 or s == 143000}
    else:
        a.patch_steps = {int(s) for s in a.patch_steps.split(",") if s}

    cells, fams, meta = P.load_manifest(a.manifest)
    if a.cells == "primary":
        cells = [c for c in cells if c.name in P.PRIMARY]
    elif a.cells != "all":
        keep = set(a.cells.split(","))
        cells = [c for c in cells if c.name in keep]
    slot_cells = {c.name for c in cells if c.order == "decoy-first" and c.q == 128}   # primary + distance sweep
    steps = checkpoint_steps() if a.steps == "all" else [int(s) for s in a.steps.split(",")]
    i, k = map(int, a.shard.split("/"))
    mine = coarse_to_fine(steps if a.claim else steps[i::k])
    first = [s for s in mine if s <= 4000 or s == 143000]       # steps 0-4000 (the rise) and the panel-D reference first
    mine = first + [s for s in mine if s not in first]
    if a.claim:
        take = lambda: claim_next(a.out, mine)                  # the next free step, claimed (one step ahead, for prefetch)
        print(f"shard {i}/{k}: claiming from {sum(not os.path.exists(f'{a.out}/step{s}/DONE') for s in mine)} steps to do", flush=True)
    else:
        todo = iter([s for s in mine if not os.path.exists(f"{a.out}/step{s}/DONE")])
        take = lambda: next(todo, None)
        print(f"shard {i}/{k}: {len(mine) - sum(os.path.exists(f'{a.out}/step{s}/DONE') for s in mine)} of {len(mine)} steps to do", flush=True)
    prog = os.environ.get("ORCH_PROGRESS")
    ex = cf.ThreadPoolExecutor(1)
    step = take()
    nxt = ex.submit(fetch, a.model, step, ckpt_root=a.ckpt_root) if step is not None else None
    failed = []
    j = 0
    while step is not None:
        t0 = time.time()
        try:
            sd, cfg, prov = nxt.result()
        except Exception as e:
            sd = None
            err = e
        nstep = take()
        if nstep is not None:
            nxt = ex.submit(fetch, a.model, nstep, ckpt_root=a.ckpt_root)        # fetch the next one meanwhile
        try:
            if sd is None:
                raise err
            model = Pythia(sd, cfg, "cuda")
            if a.batch_tokens == 0:
                # caches resid_pre (L+1), k and v (L each) per position: scale pythia-70m's 6*256*129 by 512*19 / (d*(3L+1))
                a.batch_tokens = max(6 * 513, int(6 * 256 * 129 * 512 * 19 / (model.d * (3 * model.L + 1))))
            del sd
            info = dict(model=a.model, revision=f"step{step}", step=step, **prov)
            run_step(model, info, cells, fams, a, f"{a.out}/step{step}", slot_cells)
            del model
        except Exception as e:                                     # log, keep going with the shard's other steps
            import traceback
            traceback.print_exc()
            failed.append(step)
            print(f"shard {i}/{k}: step {step} FAILED: {e!r}", flush=True)
        torch.cuda.empty_cache()
        ndone = sum(os.path.exists(f"{a.out}/step{s}/DONE") for s in mine)
        msg = (f"shard {i}/{k}: step {step} finished in {time.time() - t0:.0f}s ({j + 1} by this process, {ndone} of "
               f"{len(mine)} DONE, {len(failed)} failed)")
        print(msg, flush=True)
        if prog:
            with open(prog, "w") as f:
                f.write(msg + "\n")
        step, j = nstep, j + 1
    if failed:
        print(f"shard {i}/{k}: failed steps {failed}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
