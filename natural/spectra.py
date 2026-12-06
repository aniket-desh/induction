"""Spectral statistics of prediction-site activations, with a document-clustered delete-one-block jackknife.

For centred activations x_k in R^d (k = 1..N, one per document) the covariance is C = (1/N) sum_k x_k x_k^T
(population normalisation, float64), with eigenvalues λ_1 >= ... >= λ_d >= 0 and p_i = λ_i / Σ_j λ_j:

    participation ratio   PR    = (Σ λ)^2 / Σ λ^2
    entropy effective rank erank = exp(-Σ p_i ln p_i)            (RankMe of Li et al., Eq. 1)
    total variance        tv    = Σ λ = tr C
    leading fractions     top_k = Σ_{i<=k} p_i,  k = 1, 5, 10

Jackknife: documents are split into B = 32 fixed blocks. Replicate b recomputes C without block b (from block
sums of x and x x^T, so nothing is recomputed per row). For any statistic θ (or a difference/ratio of
statistics computed on the same replicate, which keeps the pairing of groups that share documents):

    se² = (B-1)/B Σ_b (θ_(b) - θ̄)²,   95% interval θ̂ ± t_{B-1, 0.975} se.

Delete-one jackknife avoids the duplicated rows a bootstrap would put into a covariance (which bias its spectrum).
"""
from __future__ import annotations

import numpy as np

STATS = ("pr", "erank", "tv", "top1", "top5", "top10")
T_31 = 2.0395134463964077  # Student t quantile, 0.975, 31 degrees of freedom (B = 32 blocks)


def stats_from_eigs(lam: np.ndarray) -> np.ndarray:
    """lam: (..., d) eigenvalues in any order. Returns (..., 6) in the order of STATS."""
    lam = np.clip(np.asarray(lam, dtype=np.float64), 0.0, None)
    lam = -np.sort(-lam, axis=-1)
    s = lam.sum(-1, keepdims=True)
    p = lam / s
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(p > 0, p * np.log(p), 0.0).sum(-1)
    cp = np.cumsum(p, -1)
    pr = s[..., 0] ** 2 / (lam**2).sum(-1)
    return np.stack([pr, np.exp(ent), s[..., 0], cp[..., 0], cp[..., 4], cp[..., 9]], -1)


def block_moments(X: np.ndarray, block: np.ndarray, B: int = 32):
    """Per-block counts, sums and outer-product sums of the rows of X (float64)."""
    X = np.asarray(X, dtype=np.float64)
    d = X.shape[1]
    n = np.zeros(B)
    s1 = np.zeros((B, d))
    s2 = np.zeros((B, d, d))
    for b in range(B):
        Xb = X[block == b]
        n[b], s1[b], s2[b] = len(Xb), Xb.sum(0), Xb.T @ Xb
    return n, s1, s2


def jackknife_covs(n, s1, s2):
    """Full-sample covariance and the B delete-one-block covariances: array (B+1, d, d), index 0 = full."""
    N, S1, S2 = n.sum(), s1.sum(0), s2.sum(0)
    nn = np.concatenate([[N], N - n])
    S1s = np.concatenate([S1[None], S1[None] - s1])
    S2s = np.concatenate([S2[None], S2[None] - s2])
    mu = S1s / nn[:, None]
    return S2s / nn[:, None, None] - mu[:, :, None] * mu[:, None, :]


def jackknife_interval(theta_full, theta_reps, axis=-1):
    """theta_reps along `axis` (B replicates). Returns (estimate, se, lo, hi) using the full-sample estimate."""
    reps = np.moveaxis(np.asarray(theta_reps, dtype=np.float64), axis, -1)
    B = reps.shape[-1]
    se = np.sqrt((B - 1) / B * ((reps - reps.mean(-1, keepdims=True)) ** 2).sum(-1))
    return theta_full, se, theta_full - T_31 * se, theta_full + T_31 * se


def unbiased_trace_moments(H: np.ndarray, seed: int = 0):
    """Unbiased tr C and tr C² from disjoint quadruples of independent rows (after
    /workspace/participation-ratios/prt/spectra.py: tr C = E||h1-h2||²/2, tr C² = E[((h1-h2)·(h3-h4))²]/4)."""
    H = np.asarray(H, dtype=np.float64)[np.random.default_rng(seed).permutation(len(H))]
    n = (len(H) // 4) * 4
    h1, h2, h3, h4 = (H[i:n:4] for i in range(4))
    D12, D34 = h1 - h2, h3 - h4
    t1 = 0.25 * (np.sum(D12**2, 1).mean() + np.sum(D34**2, 1).mean())
    t2 = 0.25 * np.mean(np.sum(D12 * D34, 1) ** 2)
    return float(t1), float(t2)
