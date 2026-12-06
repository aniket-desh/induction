"""Perturbation spread of a source-token swap, per site and position, at every checkpoint of a Pythia model.

    python -m spread.run --source EleutherAI/pythia-70m --manifest results/pythia/manifest --out runs/spread-70m \
        --steps all            # or a comma list; a step whose folder has DONE is skipped

Prompts: the P1 manifest (pythia.prompts). A family is six prompts in CONDITIONS order, match-B, match-C, control-B,
control-C, norepeat-B, norepeat-C; the B and C prompts of a condition differ only in the source token at s = q - d.
At site l (pythia.common.site_names) and position r, per family

    delta_g(r) = h_r(g-C) - h_r(g-B),    g in {m, c, n} (match, control, norepeat)

and the observables (E over families; N = E||e_C - e_B||^2 is D_g at resid_pre_0, position s, the same for all g)

    D_g(r)   = E||delta_g||^2 / N                                    perturbation spread
    Q(r)     = E||delta_m - delta_c||^2 / (16 N) = (D_m + D_c - 2 X_mc) / 16,    X_mc = E[delta_m . delta_c] / N
    Qnull(r) = E||delta_c - delta_n||^2 / (16 N) = (D_c + D_n - 2 X_cn) / 16      (neither prompt retrieves S)
    V_g(r)   = position-centred variance of h over the condition's 2F rows (v_p of patch.p6)

This runner stores only per-block sums (K = 32 blocks, block = family index * 32 // F, as in patch.p6), so every
normalisation and every delete-one-block jackknife is done afterwards (spread.analyze). Per cell, in `spread.npz`
under '<group>/<cell>/<name>' (group 'dist' = the seven distance cells of each filler at n_dist families, 'prim' =
the two primary d = 32 cells at n_primary):

    nf  (3, K)        families per block (the same for the three conditions)
    D2  (3, K, S, T)  sum ||delta_g||^2                               (float64)
    Xmc (K, S, T)     sum delta_m . delta_c
    Xcn (K, S, T)     sum delta_c . delta_n
    V   (K+1, 3, S, T) V_g for the full sample (row 0) and without block b (row b+1)
    logit_B, logit_C (F, 6)   readouts at the query (float32, from the forward pass)
    I_act (F,)        (u_C - u_B) . (delta_m - delta_c) at ln_final, query, in float64 (u = unembedding rows);
                      equals the logit index I = Delta_match - Delta_control (exact check 3)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time

import numpy as np
import torch

from patch import ckpt
from patch.p6 import K_BLOCKS, Moments
from patch.run import PRIMARY, allpos, dist_cells
from pythia import prompts as P
from pythia.common import checkpoint_steps, site_names
from pythia.model import Pythia
from pythia.run import code_commit, coarse_to_fine


class SpreadMoments(Moments):
    """patch.p6.Moments plus the two cross-condition sums X_mc and X_cn (its own update is unchanged)."""

    def __init__(self, S, T, d, q, s, K=K_BLOCKS, device="cuda"):
        super().__init__(S, T, d, q, s, ref=None, K=K, device=device)
        self.Xmc = torch.zeros(self.K, S, T, dtype=torch.float64, device=device)
        self.Xcn = torch.zeros_like(self.Xmc)

    def update(self, X: torch.Tensor, block: torch.Tensor):
        """X (nf, 6, S, T, d) in CONDITIONS order; block (nf,) block index of each family."""
        super().update(X, block)
        delta = lambda c: X[:, 2 * c + 1].double() - X[:, 2 * c].double()  # (nf, S, T, d), C prompt minus B prompt
        Dc = delta(1)
        self.Xmc.index_add_(0, block, (delta(0) * Dc).sum(-1))
        self.Xcn.index_add_(0, block, (Dc * delta(2)).sum(-1))

    def var_reps(self) -> torch.Tensor:
        """(K+1, 3, S, T): V_g = E||x - mu||^2 over the condition's rows, full sample and delete-one-block."""
        n, S2 = self._reps(self.n), self._reps(self.S2)
        S1tot = self.S1.sum(1)
        V = torch.empty_like(S2)
        for k in range(self.K + 1):
            mu = (S1tot if k == 0 else S1tot - self.S1[:, k - 1]) / n[k][:, None, None, None]
            V[k] = S2[k] / n[k][:, None, None] - (mu * mu).sum(-1)
        return V

    def raw(self) -> dict:
        return {"nf": self.nf, "D2": self.D2, "Xmc": self.Xmc, "Xcn": self.Xcn, "V": self.var_reps()}


def index_act(model: Pythia, X: torch.Tensor, tok: np.ndarray, q: int) -> torch.Tensor:
    """(u_C - u_B) . (delta_m - delta_c) at ln_final (the last site), query position, float64. (nf,)"""
    h = X[:, :, -1, q].double()                                            # (nf, 6, d)
    t = torch.as_tensor(tok, device=X.device)
    u = model.W_U[t[:, P.C]].double() - model.W_U[t[:, P.B]].double()      # (nf, d)
    dm, dc = h[:, 1] - h[:, 0], h[:, 3] - h[:, 2]
    return ((dm - dc) * u).sum(-1)


def run_cell(model: Pythia, cell: P.Cell, fam: dict, F: int, bs: int) -> dict:
    """Accumulate one cell's sums over its first F families."""
    S, s = len(site_names(model.L)), cell.q - cell.d
    mom = SpreadMoments(S, cell.T, model.d, cell.q, s, device=model.device)
    read = {k: np.zeros((F, 6), np.float32) for k in ("logit_B", "logit_C")}
    I_act = np.zeros(F)
    for i0 in range(0, F, bs):
        idx = np.arange(i0, min(F, i0 + bs))
        toks, pos = P.render(cell, fam, idx)
        tok = fam["tok"][idx].astype(np.int64)
        X, rd = allpos(model, toks, pos["q"], tok)
        mom.update(X, torch.as_tensor(idx * K_BLOCKS // F, device=model.device))
        I_act[idx] = index_act(model, X, tok, cell.q).cpu().numpy()
        for k in read:
            read[k][idx] = rd[k]
        del X
    out = {k: v.cpu().numpy() for k, v in mom.raw().items()}
    return dict(out, **read, I_act=I_act)


def cell_list(cells: dict, a) -> list[tuple[str, int]]:
    """(key, families) in run order: 'dist/<cell>' for the seven distance cells of each filler (first n_dist families;
    the d = 32 one is the primary cell's first n_dist families), then 'prim/<cell>' for the primary cells."""
    out = []
    for filler in a.fillers.split(","):
        out += [(f"dist/{n}", min(cells[n].n, a.n_dist)) for n in dist_cells(filler)]
    out += [(f"prim/{n}", min(cells[n].n, a.n_primary)) for n in PRIMARY if n.split("_")[0] in a.fillers.split(",")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="EleutherAI/pythia-70m", help="Hub repo or local root of step{N}/ folders")
    ap.add_argument("--manifest", default="results/pythia/manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default="all", help="'all' or a comma list")
    ap.add_argument("--n_primary", type=int, default=8192)
    ap.add_argument("--n_dist", type=int, default=1024)
    ap.add_argument("--fillers", default="random,natural")
    ap.add_argument("--bs", type=int, default=128, help="families per batch")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--order", choices=["coarse", "given"], default="coarse",
                    help="coarse: steps <= 10000 first, each group coarse-to-fine; given: as listed in --steps")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cl, fams, _ = P.load_manifest(a.manifest)
    cells = {c.name: c for c in cl}
    run = cell_list(cells, a)
    avail = ckpt.local_steps(a.source) if ckpt.is_local(a.source) else checkpoint_steps()
    steps = avail if a.steps == "all" else [int(s) for s in a.steps.split(",")]
    if a.order == "coarse":
        first = [s for s in steps if s <= 10000 or s == max(steps)]
        steps = coarse_to_fine(first) + coarse_to_fine([s for s in steps if s not in first])
    todo = [s for s in steps if not os.path.exists(f"{a.out}/step{s}/DONE")]
    print(f"{len(todo)} of {len(steps)} steps to do; cells {[(n, F) for n, F in run]}", flush=True)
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
        t_load = time.time() - t0
        try:
            if sd is None:
                raise err
            model = Pythia(sd, cfg, a.device)
            del sd
            out = f"{a.out}/step{step}"
            os.makedirs(out, exist_ok=True)
            res, timing = {}, {}
            for key, F in run:
                t1 = time.time()
                name = key.split("/")[1]
                fam = {k: v[:F] for k, v in fams[name].items()}
                r = run_cell(model, cells[name], fam, F, a.bs)
                res.update({f"{key}/{k}": v for k, v in r.items()})
                timing[key] = round(time.time() - t1, 1)
            np.savez_compressed(f"{out}/spread.npz", **res)
            info = dict(info, timing_s=timing, wait_for_checkpoint_s=round(t_load, 1), code_commit=code_commit(),
                        manifest=a.manifest, cells=run, sites=site_names(model.L), L=model.L, d=model.d,
                        conditions=P.CONDITIONS, K=K_BLOCKS, tf32=False, torch=torch.__version__,
                        device=torch.cuda.get_device_name() if a.device == "cuda" else a.device)
            json.dump(info, open(f"{out}/info.json", "w"), indent=1)
            open(f"{out}/DONE", "w").close()
            del model
        except Exception as e:
            import traceback
            traceback.print_exc()
            failed.append(step)
            print(f"step {step} FAILED: {e!r}", flush=True)
        if a.device == "cuda":
            torch.cuda.empty_cache()
        msg = (f"step {step} in {time.time() - t0:.0f}s (waited {t_load:.0f}s for the checkpoint; "
               f"{j + 1} of {len(todo)}, {len(failed)} failed)")
        print(msg, flush=True)
        if prog:
            with open(prog, "w") as f:
                f.write(msg + "\n")
    if failed:
        print(f"failed steps {failed}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
