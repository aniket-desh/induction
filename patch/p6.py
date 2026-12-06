"""P6: lag-aligned versus source-aligned measurements on the query activations (PLAN.md P6, brief §4).

Rows. For a cell and condition (match, control, norepeat) the rows are its prompts, the B and C prompts pooled
(2F rows for F families). x^l_p is the activation at site l (pythia.common.site_names: resid_pre_0,
resid_post_0..L-1, ln_final) and position p; the query is q, the source s = q - d.

1. Position-centred autocorrelation, after Cagnetta & Acevedo Eq. 1. Each position is centred over rows and
   scaled to unit mean squared norm, phi_p = (x_p - mu_p) / sqrt(v_p), v_p = E||x_p - mu_p||^2, so that
       c_l(tau) = E[phi_{q-tau} . phi_q] = cov(q-tau, q) / sqrt(v_{q-tau} v_q),   cov(p, q) = E[(x_p-mu_p).(x_q-mu_q)]
   anchored at the query, tau = 0..q (c(0) = 1; position 0 is <|endoftext|> in every row, so tau = q is undefined).
   The *fixed-lag average* pools the rows of the seven distance cells (same q, sources at seven different lags):
   centring is then over the pooled rows, so a lag mixes source and non-source positions.
2. Source-aligned: c_l(d), i.e. the same quantity at the source, compared between match, control (the
   lag-matched distractor: same position, same lag, a key that does not match) and norepeat; and the cross-layer
   version  X(l1, l2) = cov(x^{l1}_s, x^{l2}_q) / sqrt(v^{l1}_s v^{l2}_q).
   Paired-difference version (rows = families): delta_p = x_p(C prompt) - x_p(B prompt) removes everything the
   two prompts share (in particular the key token before the source, A in match and D in control, which a
   previous-token head copies into s and which matches the query token in match only), leaving the part caused by
   the source token's identity. a(l1, l2) = E[delta^{l1}_s . delta^{l2}_q] / sqrt(E||delta^{l1}_s||^2 E||delta^{l2}_q||^2),
   uncentred (E delta = 0 by the exchangeability of B and C). delta_p = 0 exactly for p < s.
3. Decoder (in `decode`): ridge regression from the query activation to the source token's unembedding vector.

Uncertainty: per-block sums over K = 32 blocks of families (block = family index * K // F, so blocks are paired
across conditions and across cells); every coefficient is returned for the full sample (row 0) and the K
delete-one-block replicates (rows 1..K) for a jackknife. Moments are accumulated in float64 after subtracting a
fixed reference per (condition, site, position) (shift-invariant; avoids cancellation from the large mean
directions of the pre-LayerNorm residual at late checkpoints).
"""
from __future__ import annotations

import numpy as np
import torch

K_BLOCKS = 32


class Moments:
    """Per-block raw moments for one cell (or a pool of cells sharing q and `ref`). Conditions on axis 0."""

    def __init__(self, S: int, T: int, d: int, q: int, s: int | None, ref: torch.Tensor | None = None,
                 K: int = K_BLOCKS, device="cuda"):
        z = lambda *sh: torch.zeros(*sh, dtype=torch.float64, device=device)
        self.S, self.T, self.d, self.q, self.s, self.K = S, T, d, q, s, K
        self.ref = ref                              # (3, S, T, d) float64, set from the first rows if None
        self.n = z(3, K)
        self.S1 = z(3, K, S, T, d)                  # sum (x_p - ref_p)
        self.S2 = z(3, K, S, T)                     # sum ||x_p - ref_p||^2
        self.Sq = z(3, K, S, T)                     # sum (x_p - ref_p).(x_q - ref_q), same site
        if s is not None:
            self.Sx = z(3, K, S, S)                 # sum (x^a_s - ref).(x^b_q - ref)
            self.nf = z(3, K)
            self.D2 = z(3, K, S, T)                 # sum ||delta_p||^2
            self.Dq = z(3, K, S, T)                 # sum delta_p . delta_q
            self.Dx = z(3, K, S, S)                 # sum delta^a_s . delta^b_q

    def update(self, X: torch.Tensor, block: torch.Tensor):
        """X (nf, 6, S, T, d) activations of nf families in CONDITIONS order; block (nf,) block index."""
        nf = X.shape[0]
        q, s = self.q, self.s
        if self.ref is None:
            self.ref = X.double().view(nf, 3, 2, *X.shape[2:]).mean((0, 2))
        for c in range(3):
            Xc = X[:, 2 * c:2 * c + 2].double()                               # (nf, 2, S, T, d)
            Y = (Xc - self.ref[c]).reshape(2 * nf, self.S, self.T, self.d)
            b2 = block.repeat_interleave(2)
            self.n[c].index_add_(0, b2, torch.ones(2 * nf, dtype=torch.float64, device=X.device))
            self.S1[c].index_add_(0, b2, Y)
            self.S2[c].index_add_(0, b2, (Y * Y).sum(-1))
            self.Sq[c].index_add_(0, b2, (Y * Y[:, :, q:q + 1]).sum(-1))
            if s is None:
                continue
            self.Sx[c].index_add_(0, b2, torch.einsum("nad,nbd->nab", Y[:, :, s], Y[:, :, q]))
            D = Xc[:, 1] - Xc[:, 0]                                            # (nf, S, T, d) C minus B
            self.nf[c].index_add_(0, block, torch.ones(nf, dtype=torch.float64, device=X.device))
            self.D2[c].index_add_(0, block, (D * D).sum(-1))
            self.Dq[c].index_add_(0, block, (D * D[:, :, q:q + 1]).sum(-1))
            self.Dx[c].index_add_(0, block, torch.einsum("nad,nbd->nab", D[:, :, s], D[:, :, q]))

    def add(self, other: "Moments"):
        """Pool another cell's lag moments (same q, same ref)."""
        assert torch.equal(self.ref, other.ref)
        for k in ("n", "S1", "S2", "Sq"):
            getattr(self, k).add_(getattr(other, k))

    @staticmethod
    def _reps(t: torch.Tensor) -> torch.Tensor:
        """(3, K, ...) per-block sums -> (K+1, 3, ...): row 0 the total, row b+1 the total without block b."""
        tot = t.sum(1)
        return torch.cat([tot[None], tot[None] - t.transpose(0, 1)], 0)

    def coefficients(self) -> dict:
        """Full-sample and delete-one-block values of every coefficient, as float32 numpy arrays."""
        q, s = self.q, self.s
        n = self._reps(self.n)                                     # (K+1, 3)
        S2, Sq = self._reps(self.S2), self._reps(self.Sq)          # (K+1, 3, S, T)
        tau = torch.arange(q + 1, device=n.device)
        lag = torch.zeros(self.K + 1, 3, self.S, q + 1, dtype=torch.float64, device=n.device)
        cross = torch.zeros(self.K + 1, 3, self.S, self.S, dtype=torch.float64, device=n.device) if s is not None else None
        var_full = None
        S1tot = self.S1.sum(1)                                     # (3, S, T, d)
        Sx = self._reps(self.Sx) if s is not None else None
        for k in range(self.K + 1):
            S1 = S1tot if k == 0 else S1tot - self.S1[:, k - 1]
            nn = n[k][:, None, None]                               # (3, 1, 1)
            mu = S1 / nn[..., None]                                # (3, S, T, d)
            var = S2[k] / nn - (mu * mu).sum(-1)                   # (3, S, T)
            cov = Sq[k] / nn - (mu * mu[:, :, q:q + 1]).sum(-1)    # (3, S, T)
            lag[k] = cov[:, :, q - tau] / torch.sqrt(var[:, :, q - tau] * var[:, :, q:q + 1])
            if k == 0:
                var_full = var
            if s is not None:
                cx = Sx[k] / nn - torch.einsum("cad,cbd->cab", mu[:, :, s], mu[:, :, q])
                cross[k] = cx / torch.sqrt(var[:, :, s, None] * var[:, None, :, q])
        out = {"lag": lag, "var": var_full}
        if s is not None:
            out["cross"] = cross
            D2, Dq, Dx = self._reps(self.D2), self._reps(self.Dq), self._reps(self.Dx)
            out["dlag"] = Dq[..., q - tau] / torch.sqrt(D2[..., q - tau] * D2[..., q:q + 1])
            out["dcross"] = Dx / torch.sqrt(D2[..., s, None] * D2[..., None, :, q])
            out["dnorm"] = (D2[0] / self._reps(self.nf)[0][:, None, None])      # (3, S, T) E||delta_p||^2
        return {k: v.float().cpu().numpy() for k, v in out.items()}


# --------------------------------------------------------------------------------------------- decoder
def ridge_path(X: torch.Tensor, Y: torch.Tensor, alphas):
    """Centred ridge solutions W_a = (Xc^T Xc + lam_a I)^-1 Xc^T Yc, lam_a = alpha * tr(Xc^T Xc) / d.
    Returns (list of W (d, k), x mean, y mean)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    G = Xc.T @ Xc
    e, Q = torch.linalg.eigh(G)
    QtXY = Q.T @ (Xc.T @ Yc)
    scale = G.diagonal().sum() / G.shape[0]
    Ws = [Q @ (QtXY / (e + a * scale)[:, None]) for a in alphas]
    return Ws, mx, my


def two_way(pred: torch.Tensor, U: torch.Tensor, tB: torch.Tensor, tC: torch.Tensor, isC: torch.Tensor):
    """Two-way B-versus-C decision: score = pred . (U[C] - U[B]); correct if score > 0 for a C prompt, < 0 for B.
    Returns (correct (n,) float, signed score toward the true source (n,))."""
    sc = (pred * (U[tC] - U[tB])).sum(-1)
    signed = torch.where(isC, sc, -sc)
    return (signed > 0).double() + 0.5 * (signed == 0).double(), signed


ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def decode(act: torch.Tensor, tok: torch.Tensor, targets: dict, sel: np.ndarray, ev: np.ndarray,
           seed: int = 0) -> dict:
    """Held-out decoder of the source token from the query activation.

    act (F, 6, S, d) float32 query activations; tok (F, 6) [A..G] ids; targets {name: U (V, d)} target vectors per
    token (centred over the pool); sel, ev family indices (select, eval).
    For each condition c and site l: rows = the B and C prompts of `sel` families of condition c, target U[S];
    alpha chosen by 2-fold cross-validation over `sel` families (two-way accuracy on families whose B and C are
    absent from that fold's fit set); refit on all `sel`; scored on `ev` families whose B and C never occur as a
    fit target ("unseen"). The label-shuffled control refits with the fit targets permuted across rows.
    Returns per eval family (F_ev, 3, S) correctness and signed score per target, NaN for families with seen tokens.
    """
    dev = act.device
    F, P, S, d = act.shape
    g = torch.Generator(device="cpu").manual_seed(seed)
    tB, tC = tok[:, 1], tok[:, 2]

    def rows(fi, c, l):
        Xr = act[fi, 2 * c:2 * c + 2, l].reshape(-1, d).double()           # [B row, C row] per family
        Sr = torch.stack([tB[fi], tC[fi]], 1).reshape(-1)
        isC = torch.tensor([False, True], device=dev).repeat(len(fi))
        return Xr, Sr, isC

    def unseen(fit_f, test_f):
        seen = torch.zeros(int(tok.max()) + 1, dtype=torch.bool, device=dev)
        seen[tB[fit_f]] = True
        seen[tC[fit_f]] = True
        return ~(seen[tB[test_f]] | seen[tC[test_f]])

    sel_t, ev_t = torch.as_tensor(sel, device=dev), torch.as_tensor(ev, device=dev)
    perm = torch.randperm(len(sel), generator=g).to(dev)
    folds = [sel_t[perm[: len(sel) // 2]], sel_t[perm[len(sel) // 2:]]]
    ok_ev = unseen(sel_t, ev_t)
    res = {"unseen_eval": ok_ev.cpu().numpy()}
    for name, U in targets.items():
        U = U.double()
        acc = torch.full((len(ev), 3, S), float("nan"), dtype=torch.float64, device=dev)
        score = acc.clone()
        acc_shuf = acc.clone()
        alpha = np.zeros((3, S))
        for c in range(3):
            for l in range(S):
                cv = np.zeros(len(ALPHAS))
                for i in range(2):
                    fit, val = folds[i], folds[1 - i]
                    Xf, Sf, _ = rows(fit, c, l)
                    Ws, mx, my = ridge_path(Xf, U[Sf], ALPHAS)
                    keep = unseen(fit, val)
                    Xv, _, isC = rows(val[keep], c, l)
                    for j, W in enumerate(Ws):
                        cor, _ = two_way((Xv - mx) @ W + my, U, tB[val[keep]].repeat_interleave(2),
                                         tC[val[keep]].repeat_interleave(2), isC)
                        cv[j] += cor.mean().item() / 2
                j = int(np.argmax(cv))
                alpha[c, l] = ALPHAS[j]
                Xf, Sf, _ = rows(sel_t, c, l)
                Xe, _, isC = rows(ev_t, c, l)
                eB, eC = tB[ev_t].repeat_interleave(2), tC[ev_t].repeat_interleave(2)
                for shuffled in (False, True):
                    Yf = U[Sf]
                    if shuffled:
                        Yf = Yf[torch.randperm(len(Yf), generator=g).to(dev)]
                    (W,), mx, my = ridge_path(Xf, Yf, [ALPHAS[j]])
                    cor, sg = two_way((Xe - mx) @ W + my, U, eB, eC, isC)
                    cor, sg = cor.view(-1, 2).mean(1), sg.view(-1, 2).mean(1)
                    cor[~ok_ev] = float("nan")
                    sg[~ok_ev] = float("nan")
                    if shuffled:
                        acc_shuf[:, c, l] = cor
                    else:
                        acc[:, c, l], score[:, c, l] = cor, sg
        res[f"acc_{name}"] = acc.float().cpu().numpy()
        res[f"score_{name}"] = score.float().cpu().numpy()
        res[f"accshuf_{name}"] = acc_shuf.float().cpu().numpy()
        res[f"alpha_{name}"] = alpha
    return res
