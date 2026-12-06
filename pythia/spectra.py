"""Marginal covariance spectra with a delete-one-block jackknife (PLAN.md P3).

For activations x_i (one row per prompt, centred over examples) the covariance is C = (1/(n-1)) sum_i (x_i - mu)(x_i - mu)^T,
accumulated in float64. With eigenvalues lambda_i and p_i = lambda_i / sum_j lambda_j:

    participation ratio  PR   = (sum lambda)^2 / sum lambda^2
    entropy eff. rank    erank = exp(-sum p_i ln p_i)
    total variance             sum lambda = tr C
    top-k fraction             sum_{i<=k} lambda_i / sum lambda,  k = 1, 5, 10

Uncertainty: families are split into K = 32 contiguous blocks; theta_(b) is the statistic with block b deleted, and
SE^2 = (K-1)/K sum_b (theta_(b) - mean_b theta_(b))^2. A bootstrap would duplicate rows and bias a spectrum; this
doesn't. Differences between conditions use the same blocks, so they are paired over families.

`BlockMoments` keeps per-block sums sum x and sum x x^T (shifted by the first batch mean to avoid cancellation), so
the full-sample, delete-one-block and first-k-blocks covariances all come from the same accumulators.
"""
from __future__ import annotations

import numpy as np
import torch

from .common import STATS, jackknife, moment_estimators_meanfree  # noqa: F401 (re-exported)

K_BLOCKS = 32


class BlockMoments:
    """Per-block first and second moments for G groups (sites x conditions) of d-dimensional rows, on the GPU."""

    def __init__(self, G: int, d: int, K: int = K_BLOCKS, device="cuda"):
        self.K, self.G, self.d = K, G, d
        self.n = torch.zeros(K, dtype=torch.float64, device=device)
        self.s1 = torch.zeros(K, G, d, dtype=torch.float64, device=device)
        self.s2 = torch.zeros(K, G, d, d, dtype=torch.float64, device=device)
        self.shift = None

    def update(self, X: torch.Tensor, block: torch.Tensor):
        """X: (n, G, d) rows; block: (n,) block index of each row."""
        X = X.to(torch.float64)
        if self.shift is None:
            self.shift = X.mean(0)
        X = X - self.shift
        for b in block.unique().tolist():
            Xb = X[block == b]
            self.n[b] += len(Xb)
            self.s1[b] += Xb.sum(0)
            self.s2[b] += torch.einsum("ngi,ngj->gij", Xb, Xb)

    def cov(self, w: torch.Tensor) -> torch.Tensor:
        """Covariances (R, G, d, d) for R block weightings w (R, K) in {0, 1}."""
        w = w.to(torch.float64)
        n = w @ self.n
        s1 = torch.einsum("rk,kgd->rgd", w, self.s1)
        s2 = torch.einsum("rk,kgij->rgij", w, self.s2)
        mu = s1 / n[:, None, None]
        return (s2 - n[:, None, None, None] * mu[..., :, None] * mu[..., None, :]) / (n[:, None, None, None] - 1)

    def weightings(self) -> dict:
        """Row 0: all blocks; rows 1..K: delete block b; then first K/8, K/4, K/2 blocks (sample-size curve)."""
        K = self.K
        full = torch.ones(1, K)
        jack = 1 - torch.eye(K)
        sub = torch.stack([(torch.arange(K) < K // f).float() for f in (8, 4, 2)])
        return {"full": slice(0, 1), "jack": slice(1, K + 1), "sub": slice(K + 1, K + 4), "w": torch.cat([full, jack, sub])}


def eig_stats(lam: torch.Tensor) -> dict:
    """Statistics from descending eigenvalues lam (..., d), negative round-off clipped at 0."""
    lam = lam.clamp_min(0)
    tot = lam.sum(-1)
    p = lam / tot[..., None]
    plogp = torch.where(p > 0, p * torch.log(p.clamp_min(1e-300)), torch.zeros_like(p))
    cs = torch.cumsum(p, -1)
    return {"pr": tot**2 / (lam**2).sum(-1), "erank": torch.exp(-plogp.sum(-1)), "totvar": tot,
            "top1": cs[..., 0], "top5": cs[..., 4], "top10": cs[..., 9]}


def spectra(bm: BlockMoments, with_jackknife: bool = True) -> dict:
    """Eigenvalues of the full-sample covariance and statistics for full / jackknife / subsample weightings.

    Returns numpy arrays: eig (G, d) descending; stats[name] (R, G) with R rows as in `weightings()`
    (only row 0 if with_jackknife is False).
    """
    W = bm.weightings()
    w = W["w"] if with_jackknife else W["w"][:1]
    out = {"eig": None, "stats": {}}
    lams = []
    for r in range(len(w)):          # one weighting at a time keeps memory at G d^2
        C = bm.cov(w[r:r + 1].to(bm.n.device))[0]
        lam = torch.linalg.eigvalsh(0.5 * (C + C.transpose(-1, -2))).flip(-1)
        lams.append(lam)
    lams = torch.stack(lams)                                        # (R, G, d)
    out["eig"] = lams[0].cpu().numpy()
    out["stats"] = {k: v.cpu().numpy() for k, v in eig_stats(lams).items()}
    return out


def spectra_from_acts(act, K: int = K_BLOCKS, jack: bool = True, jack_eig: bool = True, device="cuda",
                      rows_per_update: int = 4096) -> dict:
    """Spectra of query activations held in host memory, one site at a time (bounded GPU memory for wide models).

    act: (F, 6, S, d) float32, prompts in CONDITIONS order. Groups g = site * 3 + condition, B and C prompts pooled,
    blocks = contiguous family ranges, as in run.py's original accumulation. Returns the same structure as `spectra`:
    eig (G, d) and stats[name] (R, G) with R = 1 + K + 3 weightings (R = 1 if jack is False). With jack_eig False, only the full-sample row
    has eigen statistics; the jackknife and subsample rows carry PR = (tr C)^2 / ||C||_F^2 and tr C (computed from
    the same covariances without an eigendecomposition) and NaN for erank and top-k fractions.
    """
    F, P, S, d = act.shape
    blocks = np.arange(F) * K // F
    eig, stats = [], {k: [] for k in STATS}
    for si in range(S):
        bm = BlockMoments(3, d, K=K, device=device)
        for i0 in range(0, F, rows_per_update):
            sl = slice(i0, min(F, i0 + rows_per_update))
            X = torch.as_tensor(act[sl, :, si], device=device)                  # (n, 6, d)
            X = X.view(-1, 3, 2, d).permute(0, 2, 1, 3).reshape(-1, 3, d)        # (2n, 3, d): rows (family, B/C)
            bm.update(X, torch.as_tensor(np.repeat(blocks[sl], 2), device=device))
        if jack_eig or not jack:
            sp = spectra(bm, with_jackknife=jack)
            eig.append(sp["eig"])
            for k in STATS:
                stats[k].append(sp["stats"][k])
        else:
            W = bm.weightings()["w"]
            lam = None
            st = {k: np.full((len(W), 3), np.nan) for k in STATS}
            for r in range(len(W)):
                C = bm.cov(W[r:r + 1].to(bm.n.device))[0]                          # (3, d, d)
                tr = torch.diagonal(C, dim1=-2, dim2=-1).sum(-1)
                st["pr"][r] = (tr**2 / (C * C).sum((-1, -2))).cpu().numpy()
                st["totvar"][r] = tr.cpu().numpy()
                if r == 0:
                    lam = torch.linalg.eigvalsh(0.5 * (C + C.transpose(-1, -2))).flip(-1)
                    full = eig_stats(lam)
                    for k in STATS:
                        st[k][0] = full[k].cpu().numpy()
            eig.append(lam.cpu().numpy())
            for k in STATS:
                stats[k].append(st[k])
        del bm
    return {"eig": np.concatenate(eig), "stats": {k: np.concatenate(v, axis=1) for k, v in stats.items()}}
